#!/usr/bin/env python3
"""Phase S-v4: scale-OE DSE WITH the PD-split + hybrid-parallelism strategy axis.

Un-collapses the @N>=512 inter-vs-tgs front (Phase S-v3c found it collapses to
~4 switched points because interactivity = 99.9% prefill-AR-over-full-N, so
bisection dominates both axes and switched wins both). PD-split makes the
prefill AR run at the P-pool / sharded by tp_p, NOT full N -> interactivity
decouples from the full-N bisection -> the front spreads across strategies.

Grid: scales {128,256,512,1024} x parametric_specs x VC_BUFFER_BYTES x BATCHES
x scale_strategies(N) (~18 strategies/scale, 10 core).

Metrics (per G4 compute_point, adapted to the scale-OE honest-A2A standard):
  interactivity_us = P_prefill(surrogate@tp_p) + KV(bisection@N) + hop@N
  tgs_tok_s        = replicas * batch * 128 / (D_decode@D / 1e6)
  D_decode         = (AR_surrogate@D + 2*A2A@D) * layers * 128 + dist@D * layers * 128
  cost_usd         = scale_cost(spec@N, phys, voq, vc_buf)

P-prefill: ALWAYS surrogate (large AR deadlocks ns-3; G3.4 0.17% MAPE).
A2A@D: REAL ns-3 for CORE strategies (full-pool TP: tp_full + PD-ratios + PD+DP);
       surrogate (bisection) for non-core (EP/PP/internal-TP, per G4 convention).
       tp_full (D=N) REUSES the existing scale_oe_dse_sweep.csv real-A2A@N rows
       (zero new subsims for the anchor). New subsims only for core strats with
       D!=N, deduped by (spec_id@D, vc, batch).

Smoke prefilter + prior-viable skip + stuck guard + resume carried from the
scale-OE runner. O/E fixed reach_gated (mixed). Credits derived from buffer.
"""
import csv, json, os, signal, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, f"{REPO}/scripts")
from topo_grammar import parametric_specs, LINK_TECH_MAP, topo_feasible
import run_pdsplit_longctx_sweep as G4
from pdsplit_strategies import memory_feasible   # D-pool KV-memory feasibility gate
from scale_placement import compute_physics, scale_cost
import run_scale_oe_dse as OE      # reuse plumbing: smoke_one, run_one, build_collective_cli, constants
from scale_pdsplit_strategies import scale_strategies, core_strats

NS3_BIN = f"{REPO}/ns3"
OUT_DIR = f"{REPO}/configs/results/scale_oe_dse"
OUT_CSV = f"{OUT_DIR}/scale_oe_pdsplit_sweep.csv"   # legacy default (glm-5.2 @1m)
PRIOR_CSV = f"{OUT_DIR}/scale_oe_dse_sweep.csv"   # tp_full (D=N) real-A2A reused from here


def out_csv_path(model, ctx):
    """Per-(model,ctx) output CSV so a multi-model sweep does not overwrite
    the glm baseline. The pareto script globs scale_oe_pdsplit_sweep_*.csv."""
    return f"{OUT_DIR}/scale_oe_pdsplit_sweep_{model}_{ctx}.csv"


# spec cache so resume can rebuild the at-D spec_id from (N, at-N spec_id, D)
# (R-S12: subsim labels key on the at-D d_spec.spec_id, NOT the at-N spec_id
# stored in the CSV; resume must rebuild it or labels never match -> no resume).
_spec_cache = {}


def at_d_spec_id(N, spec_id_at_N, D):
    spec_map = _spec_cache.get(N)
    if spec_map is None:
        spec_map = {s.spec_id: s for s in parametric_specs(N)}
        _spec_cache[N] = spec_map
    spec = spec_map.get(spec_id_at_N)
    if spec is None:
        return spec_id_at_N
    d_spec = spec.rebuild_at(D) or spec
    return d_spec.spec_id

SCALES = OE.SCALES                      # [128,256,512,1024]
OE_POLICY = OE.OE_POLICY
SPRAY_CHUNK = OE.SPRAY_CHUNK
STUCK_CAP = OE.STUCK_CAP
MAX_WORKERS = OE.MAX_WORKERS
TIMEOUT_S = OE.TIMEOUT_S
DECODE_TOKENS = OE.DECODE_TOKENS
DTYPE = OE.DTYPE
AR_PER_LAYER = OE.AR_PER_LAYER
FULLMESH_SKIP_AT = OE.FULLMESH_SKIP_AT

# Reduced buffer x batch grid for the NEW D-pool subsims (D!=N). The strategy
# axis is the new lever; the buffer/batch resolution needed to trace the
# un-collapse curve is modest. tp_full keeps the full 6-buf x 7-batch grid
# (reused from the prior CSV, no new subsims).
NEW_VCS = ["buf4M", "buf64M", "buf256M"]
NEW_BATCHES = [1, 32, 512]


def arch_of(model):
    a = G4.load_arch(model)
    a.setdefault("layers", OE.LAYERS_GLM52)
    return a


def prefill_phases(arch, ctx, batch, s):
    """Surrogate phases for the P-pool prefill (one layer unit). The surrogate
    treats data_size as the TOTAL collective size and divides by N internally
    (ring: chunk=size/N; tree: full-size serialization). So pass FULL sizes,
    NOT pre-sharded. EP alltoall is sharded by ep (per-expert-group); PP p2p is
    the full activation. Matches G4 _reconstruct_prefill_phases."""
    seq = G4.CONTEXTS[ctx]
    hidden = arch["hidden"]
    phases = [{"collective": "allreduce",
               "data_size": AR_PER_LAYER * batch * seq * hidden * DTYPE}]
    if s["ep"] > 1:
        phases.append({"collective": "alltoall",
                       "data_size": 2 * batch * seq * hidden * DTYPE // s["ep"]})
    if s["pp"] > 1:
        phases.append({"collective": "p2p",
                       "data_size": batch * seq * hidden * DTYPE})
    return phases


def prefill_latency_us(spec, arch, ctx, batch, s):
    """Aggregate-bandwidth prefill AR latency (TTFT term).

    The prefill AllReduce is bandwidth-bound: total bytes B reduced over tp_p
    ranks on a fabric whose aggregate bandwidth scales with pool size. The
    critical-path serialization is 2*B/agg_bw (reduce-scatter + all-gather
    halves each move ~B over the bisection), where agg_bw = min(tp_p*per_gpu,
    bisection@tp_p). This gives the physically-correct 1/P scaling on
    full-bisection fabrics (switched/fat-tree/leaf-spine -> larger P = lower
    TTFT) and stays FLAT on ring/mesh (small bisection -> a logical ring only
    ever uses ~2 links regardless of P).

    Replaces G4.surrogate_pool_us for the prefill path: the surrogate's
    concurrent (tree/nvls) branch used size/per_gpu_bw (no /P) and
    select_algorithm demoted switched->ring at N>8, whose (N-1)*hop*lat
    pipeline-fill term made TTFT GROW with P -- the exact inversion that
    collapsed the inter-vs-tgs front to ~2 small-P points. D-decode/A2A and
    the N=128 ring calibration are NOT touched (those use decode_ar_us /
    the cached real-A2A, not this helper).

    EP alltoall / PP p2p auxiliary phases still go through the surrogate
    (they already use bisection/per-link BW and scale correctly).
    """
    seq = G4.CONTEXTS[ctx]
    hidden = arch["hidden"]
    layers = arch["layers"]
    tp_p = s["tp_p"]
    p_spec = spec.rebuild_at(tp_p) or spec
    per_gpu = p_spec.bw_eff_gbps if p_spec.bw_eff_gbps > 0 else 1.0
    bis = max(p_spec.bisection_bw_gbps,
              LINK_TECH_MAP[p_spec.link_tech]["bw_gbps"])
    agg = min(tp_p * per_gpu, bis) if bis > 0 else tp_p * per_gpu
    ar_one = (2.0 * AR_PER_LAYER * batch * seq * hidden * DTYPE) / (agg * 1000.0)
    P_prefill = ar_one * layers
    aux = [p for p in prefill_phases(arch, ctx, batch, s)
           if p["collective"] != "allreduce"]
    if aux:
        P_prefill += G4.surrogate_pool_us(p_spec, aux, tp_p)
    return P_prefill


def decode_ar_us(spec_at_D, arch, batch, tp_d):
    """Decode AllReduce (seq=1) latency at the D-pool via surrogate. FULL decode
    AR, N=tp_d (surrogate divides by N internally). Topology-aware via
    spec_at_D.bisection_bw."""
    hidden = arch["hidden"]
    phases = [{"collective": "allreduce",
               "data_size": AR_PER_LAYER * batch * hidden * DTYPE}]
    return G4.surrogate_pool_us(spec_at_D, phases, tp_d)


def a2a_surrogate_us(spec_at_D, arch, batch, D):
    """Bisection-bound A2A fallback (non-core strategies, per G4). R-S8 notes
    this overestimates; used only for EP/PP/internal-TP where real ns-3 A2A at
    the sharded pool is not modeled."""
    hidden = arch["hidden"]
    bis = max(spec_at_D.bisection_bw_gbps,
              LINK_TECH_MAP[spec_at_D.link_tech]["bw_gbps"])
    a2a_bytes = (AR_PER_LAYER * batch * hidden * DTYPE // D) * D   # total = per-pair*D
    return a2a_bytes / (bis * 1e9 / 8) * 1e6


def compute_point(model, arch, ctx, N, spec, phys, vc_label, batch, strat_name,
                  a2a_D_us, a2a_D_st, decode_tokens=DECODE_TOKENS,
                  strategy_config=None):
    if decode_tokens <= 0:
        raise ValueError("decode_tokens must be positive")
    s = strategy_config if strategy_config is not None else scale_strategies(N)[strat_name]
    P, D = s["P"], s["D"]
    tp_p, tp_d = s["tp_p"], s["tp_d"]
    replicas = s["replicas"]
    layers = arch["layers"]
    vc_bytes = OE.VC_BUFFER_BYTES[vc_label]
    vc_credits = vc_bytes // SPRAY_CHUNK

    # --- physical-topology feasibility gate (R-S17) ---
    # Mirrors topo_grammar.topo_feasible (S-v5): kills impossible fabrics (>72-GPU
    # NVLink domain, >18 links/GPU direct-connect, >576-port Clos). Applied here
    # (not only in redo/derive post-proc) so the LIVE CSV's ok rows are all
    # physically buildable -- a topo-infeasible config whose subsim we never
    # launch (pre-filtered below) would otherwise fall through to the surrogate
    # and score as ok, sneaking an impossible point onto the Pareto front.
    ok_topo, _why = topo_feasible(spec, P, D, N)
    if not ok_topo:
        return {
            "model": model, "N": N, "family": spec.family, "spec_id": spec.spec_id,
            "oe": phys.policy, "vc_buffer": vc_label, "vc_buf_bytes": vc_bytes,
            "vc_credits": vc_credits, "context": ctx, "batch": batch,
            "strategy": strat_name, "P": P, "D": D, "tp_p": tp_p, "tp_d": tp_d,
            "ep": s["ep"], "pp": s["pp"], "replicas": replicas,
            "ar_one_us": 0, "p_prefill_us": 0, "kv_us": 0, "a2a_one_us": 0,
            "a2a_status": "topo_infeasible", "p_status": "topo_infeasible",
            "d_decode_us": 0, "interactivity_us": 0, "tgs_tok_s": 0,
            "cost_usd": round(scale_cost(spec, phys, voq_depth=10000,
                                         vc_buf_bytes=vc_bytes)["total"], 0),
            "switch_cost": 0, "link_cost": 0, "voq_buf_cost": 0,
            "mem_needs_gb": 0, "status": "topo_infeasible",
        }

    # --- P-prefill (aggregate-BW, 1/P scaling on bisection fabrics; R-S20).
    #     Interactivity/TTFT is batch=1 (first token, single sequence) -- matches
    #     the scale-OE b1-fixed interactivity so tp_full reproduces the baseline.
    p_spec = spec.rebuild_at(tp_p) or spec
    P_prefill = prefill_latency_us(spec, arch, ctx, 1, s)
    p_status = "surrogate"

    # --- KV migration (analytical, full-cluster bisection@N) ---
    kv_total = arch["kv_per_token"] * G4.CONTEXTS[ctx]
    bis_N = max(spec.bisection_bw_gbps, LINK_TECH_MAP[spec.link_tech]["bw_gbps"])
    KV_us = kv_total / (bis_N * 1e9 / 8) * 1e6

    # --- D-decode: AR(surrogate@D) + 2*A2A(real@D for core, surrogate for non) ---
    d_spec = spec.rebuild_at(D) or spec
    ar_D = decode_ar_us(d_spec, arch, batch, tp_d)
    if a2a_D_st == "ok" and a2a_D_us > 0:
        a2a_D, a2a_status = a2a_D_us, "real"
    else:
        a2a_D = a2a_surrogate_us(d_spec, arch, batch, D)
        a2a_status = f"surrogate-fallback({a2a_D_st})"
    D_one = ar_D + 2 * a2a_D
    d_phys = compute_physics(d_spec, OE_POLICY) if d_spec is not spec else phys
    D_decode = D_one * layers * decode_tokens
    D_decode += d_spec.hop_count * d_phys.mean_latency_ns / 1e3 * layers * decode_tokens

    # interactivity (TTFT @ b1): prefill + KV + hop (hop on the P-pool prefill)
    inter = P_prefill + KV_us + p_spec.hop_count * phys.mean_latency_ns / 1e3 \
            + spec.hop_count * phys.mean_latency_ns / 1e3

    tgs = replicas * batch * decode_tokens / (D_decode / 1e6)
    cost = scale_cost(spec, phys, voq_depth=10000, vc_buf_bytes=vc_bytes)

    # --- D-pool KV-memory feasibility gate (mirrors apply_pool_overflow_tax +
    #     pdsplit_strategies.memory_feasible). The decode pool must hold its share
    #     of model weights + the persistent KV cache (batch concurrent decodes
    #     of ctx tokens). Without this gate, KV-infeasible configs (e.g.
    #     pddp_8_8 @batch=512 @1m = 48TB KV on a 1.1TB 8-GPU pool, 42.8x overflow)
    #     score an unphysical high TGS and Pareto-dominate the whole front,
    #     collapsing inter-vs-tgs to a single infeasible point. Zero the
    #     performance metrics so they drop out of the Pareto front (load() keeps
    #     only status=="ok"); cost is capex (real regardless) so it stays.
    mem_ok, mem_needs_gb, _cap_gb = memory_feasible(P, D, model, G4.CONTEXTS[ctx],
                                                    batch, tp_p, tp_d)
    if not mem_ok:
        return {
            "model": model, "N": N, "family": spec.family, "spec_id": spec.spec_id,
            "oe": phys.policy, "vc_buffer": vc_label, "vc_buf_bytes": vc_bytes,
            "vc_credits": vc_credits, "context": ctx, "batch": batch,
            "strategy": strat_name, "P": P, "D": D, "tp_p": tp_p, "tp_d": tp_d,
            "ep": s["ep"], "pp": s["pp"], "replicas": replicas,
            "ar_one_us": round(ar_D, 2), "p_prefill_us": round(P_prefill, 1),
            "kv_us": round(KV_us, 1), "a2a_one_us": round(a2a_D, 2),
            "a2a_status": a2a_status, "p_status": p_status,
            "d_decode_us": round(D_decode, 1), "interactivity_us": 0,
            "tgs_tok_s": 0, "cost_usd": round(cost["total"], 0),
            "switch_cost": round(cost["switch_cost"], 0),
            "link_cost": round(cost["link_cost"], 0),
            "voq_buf_cost": round(cost["voq_buf_cost"], 0),
            "mem_needs_gb": round(mem_needs_gb, 1), "status": "mem_infeasible",
        }
    return {
        "model": model, "N": N, "family": spec.family, "spec_id": spec.spec_id,
        "oe": phys.policy, "vc_buffer": vc_label, "vc_buf_bytes": vc_bytes,
        "vc_credits": vc_credits, "context": ctx, "batch": batch,
        "strategy": strat_name, "P": P, "D": D, "tp_p": tp_p, "tp_d": tp_d,
        "ep": s["ep"], "pp": s["pp"], "replicas": replicas,
        "ar_one_us": round(ar_D, 2), "p_prefill_us": round(P_prefill, 1),
        "kv_us": round(KV_us, 1), "a2a_one_us": round(a2a_D, 2),
        "a2a_status": a2a_status, "p_status": p_status,
        "d_decode_us": round(D_decode, 1), "interactivity_us": round(inter, 1),
        "tgs_tok_s": round(tgs, 1), "cost_usd": round(cost["total"], 0),
        "switch_cost": round(cost["switch_cost"], 0),
        "link_cost": round(cost["link_cost"], 0),
        "voq_buf_cost": round(cost["voq_buf_cost"], 0),
        "mem_needs_gb": round(mem_needs_gb, 1), "status": "ok",
    }


def run_one(task):
    # reuse the scale-OE run_one (Popen + start_new_session + killpg + stuck guard)
    return OE.run_one(task)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model", default="glm-5.2")
    ap.add_argument("--ctx", default="1m")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    # R-S17 leak guard: reap any in-flight ns-3 subsims + pool workers on exit
    # (normal or signal) so an external kill does not orphan ns-3 procs that
    # would starve the box across sessions. PR_SET_PDEATHSIG (OE.run_one via
    # _pdeath_preexec) is the primary defense for SIGKILL; this SIGTERM/SIGINT
    # -> SystemExit -> atexit path catches graceful kills + stragglers.
    import atexit

    def _reap_children():
        for pat in ("ns3.47-gpu-cluster-sim", "run_scale_oe_pdsplit_dse.py"):
            try:
                subprocess.run(["pkill", "-9", "-f", pat],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                pass

    def _exit_on_signal(signum, _frame):
        raise SystemExit(128 + signum)

    atexit.register(_reap_children)
    for _s in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(_s, _exit_on_signal)
        except Exception:
            pass

    arch = arch_of(args.model)
    hidden = arch["hidden"]

    if args.smoke:
        scales = [1024]
        strats_limit = {"tp_full", "pd_8_1016", "pd_512_512", "tp8_full"}
    else:
        scales = SCALES
        strats_limit = None
    # Default buffer x batch grid = the REDUCED new-subsim grid (NEW_VCS x
    # NEW_BATCHES). tp_full overrides to the full 6-buf x 7-batch grid below
    # (it reuses the prior CSV's real-A2A@N rows, so no new subsims anyway).
    # This keeps the new D-pool subsim count bounded (~8.5k, not ~40k).
    vcs = NEW_VCS
    batches = NEW_BATCHES

    # ---- load tp_full (D=N) real-A2A from the prior scale-OE CSV (reuse) ----
    # key: (model, N, spec_id, vc, batch) -> (a2a_us, "ok")  [D=N, only real rows,
    # SAME model -- A2A message size depends on hidden, so glm latencies cannot
    # be reused for qwen3/dsv3. tp_full is dominated anyway; a missing same-model
    # row falls through to surrogate and is filtered from the front.]
    tp_full_a2a = {}
    if os.path.exists(PRIOR_CSV):
        for r in csv.DictReader(open(PRIOR_CSV)):
            if r.get("model") == args.model and r.get("a2a_status") == "real" \
                    and r.get("a2a_one_us"):
                tp_full_a2a[(r["model"], int(r["N"]), r["spec_id"],
                             r["vc_buffer"], int(r["batch"]))] = \
                             (float(r["a2a_one_us"]), "ok")
        print(f"[S-v4] reused {len(tp_full_a2a)} {args.model} tp_full (D=N) "
              f"real-A2A rows from {PRIOR_CSV}")

    # ---- enumerate core-strat D-pool subsims (D!=N) that need REAL ns-3 ----
    # dedup by (spec_id@D, D, vc, batch). A core strat with D==N reuses tp_full.
    subsim_tasks = {}
    points = []     # (N, spec, vc, batch, strat_name)
    viable = set()
    # carry prior-viable from the scale-OE CSV (specs known to build at N)
    if os.path.exists(PRIOR_CSV):
        for r in csv.DictReader(open(PRIOR_CSV)):
            if r.get("a2a_status") == "real":
                viable.add((int(r["N"]), r["spec_id"]))

    for N in scales:
        core = core_strats(N)
        for spec in parametric_specs(N):
            if spec.family == "fullmesh" and N >= FULLMESH_SKIP_AT:
                continue
            if (N, spec.spec_id) not in viable:
                continue   # smoke-prefiltered out in the scale-OE run
            phys = compute_physics(spec, OE_POLICY)
            S = scale_strategies(N)
            for strat_name, s in S.items():
                vcs_i = vcs
                batches_i = batches
                if strat_name == "tp_full":
                    vcs_i = list(OE.VC_BUFFER_BYTES); batches_i = OE.BATCHES
                if strats_limit is not None and strat_name not in strats_limit:
                    continue
                for vc in vcs_i:
                    for batch in batches_i:
                        points.append((N, spec, vc, batch, strat_name))
                        # real-A2A@D only for core strats; tp_full reuses CSV.
                        # R-S17: never LAUNCH a subsim for a topo-infeasible
                        # (spec,P,D,N) -- those fabrics cannot be built in ns-3
                        # (multiplane 32-link, switched/nvl72 >72, fullmesh >18
                        # links), so the subsim hangs to TIMEOUT_S=150s and, if
                        # the runner is killed mid-timeout, the orphaned ns-3
                        # child (own session via start_new_session) leaks across
                        # sessions. The point is still emitted (topo_infeasible,
                        # zero metrics) by compute_point's gate, so the front
                        # stays honest without burning a 150s timeout per dud.
                        if strat_name in core and s["D"] != N:
                            ok_topo, _ = topo_feasible(spec, s["P"], s["D"], N)
                            if not ok_topo:
                                continue
                            d_spec = spec.rebuild_at(s["D"]) or spec
                            key = (d_spec.spec_id, s["D"], vc, batch)
                            if key in subsim_tasks:
                                continue
                            sz = AR_PER_LAYER * batch * hidden * DTYPE // s["D"]
                            lbl = f"A2A|{d_spec.spec_id}|D{s['D']}|{OE_POLICY}|{vc}|b{batch}"
                            subsim_tasks[lbl] = OE.build_collective_cli(
                                d_spec, s["D"], "alltoall", sz, vc, "auto")

    print(f"[S-v4] {len(points)} points; {len(subsim_tasks)} NEW ns-3 A2A@D "
          f"subsims (core strats, D!=N; tp_full reuses prior CSV)")

    # ---- resume ----
    out_csv = out_csv_path(args.model, args.ctx)
    partial_json = out_csv + ".partial.json"
    done = {}
    if os.path.exists(out_csv) and not args.smoke:
        for r in csv.DictReader(open(out_csv)):
            if r.get("a2a_status") in ("real",) and r.get("a2a_one_us") and \
               r.get("strategy") in core_strats(int(r["N"])) and \
               int(r["D"]) != int(r["N"]):
                # R-S12: rebuild the at-D spec_id to match subsim_task labels.
                d_id = at_d_spec_id(int(r["N"]), r["spec_id"], int(r["D"]))
                lbl = f"A2A|{d_id}|D{r['D']}|{r['oe']}|{r['vc_buffer']}|b{r['batch']}"
                done[lbl] = (float(r["a2a_one_us"]), "ok")
    # R-S18: also restore from the incremental sidecar (a prior run that crashed
    # mid-sweep before writing the final CSV). The CSV is only written at the END,
    # so without this a crash loses every completed subsim (lost 3904/7920 on the
    # qwen3 @1m run when the timeout deadlocked). The sidecar is dumped every 64
    # completions inside the as_completed loop.
    if os.path.exists(partial_json) and not args.smoke:
        try:
            pj = json.load(open(partial_json))
            for lbl, v in pj.items():
                if lbl not in done and v[1] == "ok":
                    done[lbl] = (v[0], "ok")
        except Exception:
            pass
    if args.smoke and os.path.exists(out_csv):
        os.remove(out_csv)
    todo = {l: c for l, c in subsim_tasks.items() if l not in done}
    print(f"[S-v4] {len(todo)} A2A@D subsims remaining ({len(done)} restored)")

    results = dict(done)
    t0 = time.time()
    rl = list(todo.items())
    if rl:
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = {ex.submit(run_one, t): t for t in rl}
            n_ok_since_flush = 0
            for fut in as_completed(futs):
                lbl, sim, status = fut.result()
                results[lbl] = (sim, status)
                tag = f"{sim:.1f}us" if status == "ok" else status
                n = len([f for f in futs if f.done()])
                if status == "ok":
                    n_ok_since_flush += 1
                # R-S18: checkpoint every 64 NEW real results so a crash/hang
                # never loses more than ~64 subsims. Sidecar is loaded by resume.
                if n_ok_since_flush >= 64:
                    try:
                        tmp = partial_json + ".tmp"
                        with open(tmp, "w") as f:
                            json.dump({k: v for k, v in results.items()
                                       if v[1] == "ok"}, f)
                        os.replace(tmp, partial_json)
                        n_ok_since_flush = 0
                    except Exception:
                        pass
                if n % 32 == 0 or n == len(futs):
                    print(f"  [{n}/{len(futs)}] {lbl} {tag} ({time.time()-t0:.0f}s)")
            # final flush of the sidecar
            try:
                tmp = partial_json + ".tmp"
                with open(tmp, "w") as f:
                    json.dump({k: v for k, v in results.items() if v[1] == "ok"}, f)
                os.replace(tmp, partial_json)
            except Exception:
                pass

    # ---- assemble points ----
    rows = []
    for (N, spec, vc, batch, strat_name) in points:
        s = scale_strategies(N)[strat_name]
        phys = compute_physics(spec, OE_POLICY)
        if strat_name == "tp_full":
            # D=N -> reuse prior CSV real-A2A@N (SAME model only)
            a2a_sim, a2a_st = tp_full_a2a.get(
                (args.model, N, spec.spec_id, vc, batch), (-1.0, "missing"))
        elif s["tp_p"] == s["P"] and s["tp_d"] == s["D"] and s["ep"] == 1 \
                and s["pp"] == 1:   # core, D!=N
            d_spec = spec.rebuild_at(s["D"]) or spec
            lbl = f"A2A|{d_spec.spec_id}|D{s['D']}|{OE_POLICY}|{vc}|b{batch}"
            a2a_sim, a2a_st = results.get(lbl, (-1.0, "missing"))
        else:   # non-core: surrogate
            a2a_sim, a2a_st = -1.0, "surrogate"
        row = compute_point(args.model, arch, args.ctx, N, spec, phys, vc,
                           batch, strat_name, a2a_sim, a2a_st)
        rows.append(row)

    fields = ["model", "N", "family", "spec_id", "oe", "vc_buffer",
              "vc_buf_bytes", "vc_credits", "context", "batch", "strategy",
              "P", "D", "tp_p", "tp_d", "ep", "pp", "replicas",
              "ar_one_us", "p_prefill_us", "kv_us", "a2a_one_us", "a2a_status",
              "p_status", "d_decode_us", "interactivity_us", "tgs_tok_s",
              "cost_usd", "switch_cost", "link_cost", "voq_buf_cost",
              "mem_needs_gb", "status"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    # final CSV written -- the sidecar is now redundant (CSV carries all real
    # A2A rows, which resume reads directly). Remove it so a stale sidecar
    # doesn't shadow a later re-run.
    try:
        os.remove(partial_json)
    except OSError:
        pass
    print(f"[S-v4] wrote {len(rows)} points -> {out_csv}")

    # headline: @1024 inter-vs-tgs front span across strategies (the un-collapse)
    print("\n=== @1024: per-strategy best-interactivity & best-TGS (real-A2A) ===")
    r1024 = [r for r in rows if r["N"] == 1024 and r["a2a_status"] in ("real",)]
    bystrat = {}
    for r in r1024:
        bystrat.setdefault(r["strategy"], []).append(r)
    print(f"{'strategy':22} {'best_inter':>10} {'best_tgs':>9} {'#pts':>5}")
    for st, fr in sorted(bystrat.items(), key=lambda kv: min(float(r["interactivity_us"]) for r in kv[1])):
        if not fr: continue
        bi = min(float(r["interactivity_us"]) for r in fr)
        bt = max(float(r["tgs_tok_s"]) for r in fr)
        print(f"{st:22} {bi:>10.0f} {bt:>9.0f} {len(fr):>5}")
    nreal = sum(1 for r in rows if r["a2a_status"] == "real")
    print(f"\nreal-A2A rows: {nreal}/{len(rows)}")


if __name__ == "__main__":
    main()
