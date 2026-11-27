#!/usr/bin/env python3
"""G4.2: PD-split long-context 3-metric full-topology sweep.

Grid: 47 feasible TopoSpecs x 3 models (deepseek-v3, glm-5.2, qwen3-235b)
x {128k, 1m} context x batch {1, 8, 32} x 7 hybrid-parallelism strategies.

Three metrics, each sourced from a DIFFERENT pool so each has a distinct
topology lever (the cure for the prior degenerate single-point Pareto where
batch-1 seq=512 ARs were latency-bound and topology-invariant):
  interactivity_us = P_prefill_us + KV_migration_us     (TTFT, lower better)
  tgs_tok_s        = replicas * batch * TOKENS_PER_ITER / (D_decode_e2e_us/1e6)
  cost_usd         = spec.to_cost()['total']            (capex, lower better)

Subsim sizing (verified empirically this session):
  * P-prefill: the per-rank AllReduce is the FULL activation (Megatron-TP
    output-projection allreduce sums each rank's full (batch,seq,hidden)
    partial). b1/128k = 3.5 GB/rank, b32/1m = 550 GB/rank. These LARGE ARs
    DEADLOCK in ns-3 (0% CPU, flow-control stall on multi-MB chunks) -- the
    smallest prefill AR (3.5 GB) is already infeasible. So ALL prefill uses
    the topology-aware surrogate (dse_topo_surrogate, 0.17% MAPE), which is
    closed-form and handles any size. Per the user's "real ns-3 where
    feasible": prefill is NOT feasible -> surrogate.
  * D-decode: per-rank AR = 2*batch*hidden*dtype (seq=1 for decode) = 28 KB
    to 917 KB -- tiny, latency-bound (tree), runs in ~0.26 s/subsim in real
    ns-3. Core strategies (tp_p=P, tp_d=D -> allreduce spans the whole pool,
    no partial-rank) run in REAL ns-3 at N=D (spec.rebuild_at(D)). EP/PP
    disaggregate within the pool (tp_d<D) + alltoall/p2p -> surrogate.
  * KV migration: analytical, bounded by the full-cluster bisection bandwidth
    (conservative: P ranks NodeId-contiguous -> P<->D cut ~ full bisection).

Decode is context-independent (seq=1), so the D subsim is deduped across
{128k,1m} (the 128k D trace is canonical; the 1m D trace is byte-identical).

Reuses run_topo_full_sweep.py's run_one (Popen + start_new_session + killpg,
sig/rc labeling) and COMMON_FLAGS, and dse_topo_surrogate.collective_latency_us.
"""
import csv, json, os, signal, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, f"{REPO}/scripts")
from generate_allreduce_only_traces import generate_traces
from topo_grammar import enumerate_128gpu_specs, LINK_TECH_MAP
from pdsplit_strategies import STRATEGIES, CORE_STRATS   # 48 strats, 27 core

NS3_BIN = f"{REPO}/ns3"
CFG_DIR = f"{REPO}/configs/ns3_configs/pdsplit_longctx"
OUT_DIR = f"{REPO}/configs/results/pdsplit_longctx"
TIMEOUT_S = 300
MAX_WORKERS = 8

MODELS = ["deepseek-v3", "glm-5.2", "qwen3-235b"]
CONTEXTS = {"128k": 131072, "1m": 1048576}
BATCHES = [1, 8, 32, 64, 128, 256, 512]
DECODE_TOKENS = 128          # TOKENS_PER_ITER (matches G2)
DTYPE = 2
AR_PER_LAYER = 2

COMMON_FLAGS = [
    "--algorithm=auto", "--RngRun=1", "--latency=400",
    "--startupLL=15000", "--startupLL128=15000", "--startupSIMPLE=15000",
    "--startupNVLS=23000", "--llThreshold=8192", "--ll128Threshold=2097152",
    "--numLanes=18", "--sprayChunkSize=131072", "--forceProtocol=1",
    "--switchVoqDepth=10000", "--switchArbInterval=100",
    "--vcBufferSizeBytes=104857600",
    "--llrEnabled=0", "--fecEnabled=true",
    "--berIntraNodeElectrical=1e-15", "--berIntraRackElectrical=1e-13",
    "--berInterRackOptical=1e-9", "--fecN=544", "--fecK=514", "--fecT=15",
]


def load_arch(model):
    cfg = json.load(open(f"{REPO}/configs/model_configs/{model}/config.json"))
    layers = cfg["num_hidden_layers"]
    hidden = cfg["hidden_size"]
    if "kv_lora_rank" in cfg:  # MLA
        kv_per_token = layers * (cfg["kv_lora_rank"] + cfg.get("qk_rope_head_dim", 0)) * DTYPE
    else:  # GQA
        kv_per_token = 2 * layers * cfg["num_key_value_heads"] * cfg["head_dim"] * DTYPE
    return {"layers": layers, "hidden": hidden, "kv_per_token": kv_per_token}


# ---- surrogate (all prefill + EP/PP decode) ----------------------------------
_SUR = None
def _sur():
    global _SUR
    if _SUR is None:
        import dse_topo_surrogate as S
        fit = json.load(open(f"{REPO}/configs/results/parallelism_e2e128/topo_surrogate_fit.json"))
        _SUR = (S, fit)
    return _SUR

_DIRECT = {"ring", "fullmesh", "hypercube", "3d_torus", "mesh2d", "2dfullmesh"}
def _spec_group(spec):
    if spec.family in _DIRECT:
        return "direct"
    if spec.family == "fattree":
        return "fat_tree"
    return "switched"

def surrogate_pool_us(spec, phases, N):
    """Sum surrogate latency over a trace's phases at rank-group N.

    allreduce -> surrogate (auto algo); alltoall/p2p -> analytical bandwidth.
    `spec` should be the pool-size rebuilt spec (correct hop_count/bw at N)
    when available, else the 128-spec (approximation).
    """
    S, fit = _sur()
    proto = S.FORCE_PROTO
    g = _spec_group(spec)
    sw_ring = fit["fit_ring"][g]["sw_ring_us"]
    sw_flat = fit["fit_flat"][g]
    bw_gbps = spec.bw_eff_gbps if spec.bw_eff_gbps > 0 else 1.0
    per_link_gbps = LINK_TECH_MAP[spec.link_tech]["bw_gbps"]
    bisection_gbps = max(spec.bisection_bw_gbps, per_link_gbps)
    total = 0.0
    for ph in phases:
        coll = ph["collective"]
        size = int(ph["data_size"])
        if coll == "allreduce":
            algo = S.select_algorithm(spec, size, N, "allreduce")
            total += S.collective_latency_us(spec, algo, size, N, proto, sw_ring, sw_flat)
        elif coll == "alltoall":
            total += size / (bisection_gbps * 1e9 / 8) * 1e6
        elif coll == "p2p":
            total += size / (per_link_gbps * 1e9 / 8) * 1e6
    return total


def prefill_latency_us(spec, phases, tp_p, arch, ctx, batch, s):
    """Aggregate-bandwidth prefill AR latency (R-S20 fix, ported to G4).

    The prefill AllReduce is bandwidth-bound; its critical-path serialization is
    2*total_AR/agg_bw (reduce-scatter + all-gather each move ~total over the
    bisection), where agg_bw = min(tp_p*per_gpu, bisection@tp_p). This gives the
    physically-correct 1/P scaling on full-bisection fabrics (switched/fat-tree/
    leaf-spine -> larger P = lower TTFT) and stays FLAT on ring/mesh (a 2-link
    logical ring can't use more bw with more ranks). Replaces surrogate_pool_us
    for the AR phase: the surrogate's concurrent branch used size/per_gpu_bw
    (no /P) and select_algorithm demoted switched->ring at N>8, whose
    (N-1)*hop*lat pipeline-fill term made TTFT GROW with P (the inversion that
    collapsed the inter-vs-tgs front). D-decode (real-ns3 cached) + A2A + the
    N=128 ring calibration are NOT touched.

    EP alltoall / PP p2p phases (if present in `phases`) still use the
    surrogate's bisection/per-link BW (already scales correctly).
    """
    p_spec = spec.rebuild_at(tp_p) or spec
    per_gpu = p_spec.bw_eff_gbps if p_spec.bw_eff_gbps > 0 else 1.0
    bis = max(p_spec.bisection_bw_gbps,
              LINK_TECH_MAP[p_spec.link_tech]["bw_gbps"])
    agg = min(tp_p * per_gpu, bis) if bis > 0 else tp_p * per_gpu
    total = 0.0
    for ph in phases:
        coll = ph["collective"]
        size = int(ph["data_size"])
        if coll == "allreduce":
            total += (2.0 * size) / (agg * 1000.0) if agg > 0 else 1e9
        else:
            # alltoall / p2p: defer to the surrogate (bisection/per-link, scales).
            total += surrogate_pool_us(p_spec, [ph], tp_p)
    return total


def _reconstruct_prefill_phases(arch, ctx, batch, s):
    """Reconstruct P-prefill phases for the infeasible-AR case (b8/b32/1m
    where the generator skipped the trace). Surrogate is closed-form."""
    seq = CONTEXTS[ctx]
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


# ---- real ns-3 decode subsim -------------------------------------------------
def build_subsim_cli(trace_path, pool_spec, N):
    cli = list(pool_spec.to_ns3_cli(N)) + [
        f"--traceFile={os.path.relpath(trace_path, REPO)}", "--traceIterations=1"] + COMMON_FLAGS
    return cli

def run_one(task):
    label, cli = task
    cmd = [NS3_BIN, "run", "gpu-cluster-sim", "--cwd", REPO, "--", *cli]
    t0 = time.time()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                start_new_session=True, text=True)
        try:
            stdout, _ = proc.communicate(timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL); proc.wait()
            return label, -1.0, time.time() - t0, "timeout"
        sim = -1.0
        for line in stdout.splitlines():
            if line.startswith("simTimeUs="):
                sim = float(line.split("=")[1]); break
        if sim > 0:
            return label, sim, time.time() - t0, "ok"
        rc = proc.returncode
        if rc < 0:
            return label, -1.0, time.time() - t0, f"sig{-rc}"
        return label, -1.0, time.time() - t0, f"rc{rc}"
    except Exception as e:
        return label, -1.0, time.time() - t0, f"exc:{e}"


def trace_path(model, ctx, batch, strat, pool):
    return f"{CFG_DIR}/{model}_{ctx}_b{batch}_{strat}_{pool}.json"

def phases_of(path):
    if not os.path.exists(path):
        return None
    return json.load(open(path)).get("workload_phases")


def ar_trace_path(model, batch, strat_name):
    """Allreduce-only D-trace path for the real-ns-3 decode subsim.

    Core strats' existing D-trace is already allreduce-only (used directly).
    Non-core strats (EP/PP) use the _Dar.json variant (generated by
    generate_allreduce_only_traces.py) which strips the alltoall/p2p phases.
    Those phases span the EP/PP dimension (>= tp_d) and stay analytical in
    compute_point (bisection/per-link BW); a flat ns-3 trace at N=tp_d cannot
    faithfully model a cross-group alltoall and would undermodel EP/PP comm.
    """
    full = trace_path(model, "128k", batch, strat_name, "D")
    if strat_name in CORE_STRATS:
        return full
    p = f"{CFG_DIR}/{model}_128k_b{batch}_{strat_name}_Dar.json"
    if not os.path.exists(p):
        return full  # graceful: fall back to full trace (surrogate handles non-ar)
    return p


# ---- checkpoint: raw subsim results, survives mid-run crashes -------------
CKPT = f"{OUT_DIR}/pdsplit_longctx_subsim_ckpt.json"


def load_ckpt():
    if os.path.exists(CKPT):
        try:
            return json.load(open(CKPT))
        except Exception:
            return {}
    return {}


def save_ckpt(d):
    tmp = CKPT + ".tmp"
    json.dump(d, open(tmp, "w"))
    os.replace(tmp, CKPT)


def compute_point(model, arch, ctx, batch, strat_name, spec, subsim_results):
    s = STRATEGIES[strat_name]
    P, D = s["P"], s["D"]
    tp_p, tp_d = s["tp_p"], s["tp_d"]
    replicas = s["replicas"]
    layers = arch["layers"]

    # --- P-prefill (one layer unit; scale x layers). ALL surrogate (large AR
    # deadlocks in ns-3). ---
    p_trace = trace_path(model, ctx, batch, strat_name, "P")
    p_phases = phases_of(p_trace)
    if p_phases is None:
        p_phases = _reconstruct_prefill_phases(arch, ctx, batch, s)
    p_spec = spec.rebuild_at(tp_p) or spec        # rebuilt = correct hop/bw at N
    P_one = prefill_latency_us(spec, p_phases, tp_p, arch, ctx, batch, s)
    p_status = "surrogate"
    P_prefill_us = P_one * layers

    # --- KV migration (analytical, full-cluster bisection) ---
    kv_total = arch["kv_per_token"] * CONTEXTS[ctx]
    bisection_gbps = max(spec.bisection_bw_gbps, LINK_TECH_MAP[spec.link_tech]["bw_gbps"])
    KV_us = kv_total / (bisection_gbps * 1e9 / 8) * 1e6

    # --- D-decode (one step unit; scale x layers x DECODE_TOKENS) ---
    # Decode is ctx-independent -> use the 128k D trace as canonical for both ctx.
    # ALLREDUCE phase runs in real ns-3 at N=tp_d (intra-TP-group; the well-defined
    # decode collective, topology-aware). ALLTOALL/P2P phases (EP/PP) span the
    # EP/PP dimension (>= tp_d) and stay analytical (bisection/per-link BW): a
    # flat ns-3 trace at N=tp_d would undermodel a cross-group alltoall and
    # inflate TGS. So D_one = ns3_allreduce + surrogate(non-ar phases).
    d_trace = trace_path(model, "128k", batch, strat_name, "D")
    d_phases = phases_of(d_trace)
    if d_phases is None:
        d_phases = phases_of(trace_path(model, ctx, batch, strat_name, "D"))
    if d_phases is None:
        return None
    ar_phases = [ph for ph in d_phases if ph["collective"] == "allreduce"]
    non_ar_phases = [ph for ph in d_phases if ph["collective"] != "allreduce"]
    d_spec_tp = spec.rebuild_at(tp_d) or spec
    non_ar_us = surrogate_pool_us(d_spec_tp, non_ar_phases, tp_d)
    label = f"D|{model}|b{batch}|{strat_name}|{spec.spec_id}"
    sim, st = subsim_results.get(label, (-1.0, "missing"))
    if st == "ok" and sim > 0:
        D_one = sim + non_ar_us
        d_status = "real" if not non_ar_phases else "real-ar"
    else:
        ar_us = surrogate_pool_us(d_spec_tp, ar_phases, tp_d)
        D_one = ar_us + non_ar_us
        d_status = f"surrogate-fallback({st})"
    D_decode_e2e_us = D_one * layers * DECODE_TOKENS

    interactivity_us = P_prefill_us + KV_us
    tgs_tok_s = replicas * batch * DECODE_TOKENS / (D_decode_e2e_us / 1e6)
    cost_usd = spec.to_cost()["total"]

    return {
        "model": model, "spec_id": spec.spec_id, "family": spec.family,
        "link_tech": spec.link_tech, "context": ctx, "batch": batch,
        "strategy": strat_name, "P": P, "D": D, "replicas": replicas,
        "p_prefill_us": round(P_prefill_us, 1), "kv_us": round(KV_us, 1),
        "d_decode_us": round(D_decode_e2e_us, 1), "p_status": p_status,
        "d_status": d_status, "interactivity_us": round(interactivity_us, 1),
        "tgs_tok_s": round(tgs_tok_s, 1), "cost_usd": round(cost_usd, 1),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                   help="1 model, 3 specs, b1/128k+b8/128k, 2 strategies (fast verify)")
    args = ap.parse_args()
    generate_traces()

    os.makedirs(OUT_DIR, exist_ok=True)
    all_feasible = [s for s in enumerate_128gpu_specs(128) if s.feasible]
    if args.smoke:
        specs = [s for s in all_feasible if s.family in ("ring", "fullmesh", "switched")][:3]
        models = ["deepseek-v3"]
        ctxs = ["128k"]
        batches = [1, 8]
        strats = ["tp_full", "pd_64_64", "ep8_tp8"]
    else:
        models = MODELS
        ctxs = list(CONTEXTS)
        batches = BATCHES
        strats = list(STRATEGIES)
        # Pin to the exact spec set of the committed 94,752-point CSV. The topo
        # grammar has since added 6 feasible topos (topo055-060); re-running with
        # all_feasible would grow the space to 106,848. The user named "the whole
        # 94752 search space", so we preserve the committed 47-spec grid.
        out_csv_pre = f"{OUT_DIR}/pdsplit_longctx_sweep.csv"
        if os.path.exists(out_csv_pre):
            keep = {r["spec_id"] for r in csv.DictReader(open(out_csv_pre))}
            specs = [s for s in all_feasible if s.spec_id in keep]
        else:
            specs = all_feasible

    out_csv = f"{OUT_DIR}/pdsplit_longctx_sweep.csv"
    if args.smoke:
        out_csv = f"{OUT_DIR}/pdsplit_longctx_sweep_smoke.csv"   # don't clobber real
    fieldnames = ["model", "spec_id", "family", "link_tech", "context", "batch",
                  "strategy", "P", "D", "replicas", "p_prefill_us", "kv_us",
                  "d_decode_us", "p_status", "d_status", "interactivity_us",
                  "tgs_tok_s", "cost_usd", "status"]

    archs = {m: load_arch(m) for m in models}

    # ---- enumerate real-ns-3 D subsims for ALL 48 strats at N=tp_d (ctx-deduped).
    # Core strats: tp_d==D, allreduce-only trace -> identical to the prior run
    # (the 24,632 cached real subsims round-trip unchanged). Non-core strats
    # (EP/PP, tp_d<D): allreduce-only _Dar trace at N=tp_d; their alltoall/p2p
    # phases stay analytical in compute_point. ----
    subsim_tasks = {}
    points = []
    for model in models:
        arch = archs[model]
        for ctx in ctxs:
            for batch in batches:
                for strat in strats:
                    for spec in specs:
                        s = STRATEGIES[strat]
                        pool = spec.rebuild_at(s["tp_d"])
                        if pool is not None:
                            tp = ar_trace_path(model, batch, strat)
                            if os.path.exists(tp):
                                lbl = f"D|{model}|b{batch}|{strat}|{spec.spec_id}"
                                subsim_tasks.setdefault(lbl, build_subsim_cli(tp, pool, s["tp_d"]))
                        points.append((model, arch, ctx, batch, strat, spec))

    print(f"[G4.2] {len(specs)} specs x {len(models)} models x {len(ctxs)} ctx "
          f"x {len(batches)} batch x {len(strats)} strat = {len(points)} points")
    print(f"[G4.2] {len(subsim_tasks)} real-ns-3 D subsims (ctx-deduped, all 48 strats)")

    # resume: (1) load raw subsim checkpoint (survives mid-run crashes); (2) load
    # the committed CSV and restore the 24,632 real subsims' sim values
    # (back-computed: d_decode_us = D_one*L*DECODE_TOKENS = sim*L*128 since core
    # non_ar_us==0 -> sim = d_decode/(L*128) round-trips byte-identical). Fallback
    # subsims are NOT restored -> re-attempted (R-S22: run the whole space). The
    # prior "skip" mark that suppressed re-runs is removed.
    done_sub = dict(load_ckpt())   # {lbl: [sim, status]}
    restored_real = 0
    if os.path.exists(out_csv) and not args.smoke:
        for r in csv.DictReader(open(out_csv)):
            lbl = f"D|{r['model']}|b{r['batch']}|{r['strategy']}|{r['spec_id']}"
            if lbl in done_sub:
                continue  # checkpoint takes precedence
            if r.get("d_status") == "real":
                layers = archs[r["model"]]["layers"]
                done_sub[lbl] = (float(r["d_decode_us"]) / (layers * DECODE_TOKENS),
                                 "ok")
                restored_real += 1
    if args.smoke and os.path.exists(out_csv):
        os.remove(out_csv)
    if args.smoke and os.path.exists(CKPT):
        os.remove(CKPT)
    todo = {lbl: cli for lbl, cli in subsim_tasks.items()
            if lbl not in done_sub or done_sub[lbl][1] != "ok"}
    n_real = sum(1 for v in done_sub.values() if v[1] == "ok")
    print(f"[G4.2] {len(todo)} D subsims to run ({n_real} cached real "
          f"[{restored_real} from CSV + {n_real-restored_real} from ckpt])")

    subsim_results = dict(done_sub)   # restored (sim, status) for completed subsims
    t0 = time.time()
    run_list = [(lbl, cli) for lbl, cli in todo.items()]
    done_count = 0
    if run_list:
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = {ex.submit(run_one, rl): rl for rl in run_list}
            for fut in as_completed(futs):
                lbl, sim, wall, status = fut.result()
                subsim_results[lbl] = (sim, status)
                done_count += 1
                tag = f"sim={sim:.1f}us" if status == "ok" else status
                print(f"  [subsim] {lbl} {tag} ({time.time()-t0:.0f}s, "
                      f"{done_count}/{len(futs)})")
                if done_count % 250 == 0:
                    save_ckpt({k: list(v) for k, v in subsim_results.items()})
        save_ckpt({k: list(v) for k, v in subsim_results.items()})
        print(f"[G4.2] checkpoint saved ({len(subsim_results)} subsims) -> {CKPT}")

    # ---- assemble points + write CSV (fresh full overwrite) ----
    rows = []
    for (model, arch, ctx, batch, strat, spec) in points:
        row = compute_point(model, arch, ctx, batch, strat, spec, subsim_results)
        if row is not None:
            row["status"] = "ok"
            rows.append(row)
    # dedup identical rows (ctx-dedup of decode can create dup point rows only
    # if a spec/strat repeats; points are unique by (model,ctx,batch,strat,spec))
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[G4.2] wrote {len(rows)} points -> {out_csv}")


if __name__ == "__main__":
    main()
