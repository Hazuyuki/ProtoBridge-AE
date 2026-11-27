#!/usr/bin/env python3
"""Pool-DSE: storage-tier-attached scale-up sweep.

Explores attaching LPDDR/SSD/HBF pool nodes to the NVSwitch fabric so KV /
MoE-experts live in shared memory and some fabric collectives become pool
reads (the user's "some communications can be avoided by using this shared
memory").

Design space:
  pool_tier    : {none, lpddr5x, nvme_ssd, hbf}
  pool_nodes   : {1, 2, 4}
  pool_content: {none, kv, experts, both}   (strategy-gated, see generate_pool_traces)
  pool_fanout  : {sidecar, leaf}            (sidecar = media-bound, leaf = 1 NVLink)
  cluster topo : 6 representative specs (ring/switched/leafspine/nvl72/fattree/fullmesh)
  strategy     : 6 (tp_full, pd_64_64, pd_32_96, pddp_32_32_x2, ep8_tp8, ep8_pd32_96)
  model x ctx  : 3 models x {128k, 1m} x batch {1, 8}

Three metrics (the G4 cure for the degenerate Pareto):
  interactivity_us = P_prefill_us + kv_us        (TTFT, lower better)
  tgs_tok_s        = replicas*batch*128/(D_decode_e2e/1e6)  (higher better)
  cost_usd         = TCO (pool_params.tco_cluster_usd)      (lower better)

Reuse strategy (faithful + tractable):
  * P_prefill (surrogate AR) and D_decode (real ns-3) are POOL-INDEPENDENT
    (decode reads KV from HBM after the one-time kvload; expert-pool's
    decode read is tiny). So reuse the G4 baseline values per
    (model,ctx,batch,strat,spec) -- no re-run of prefill/decode subsims.
  * NEW subsims: kvload (real ns-3) for kv-pooled pdsplit points only --
    the one-time KV pool read that REPLACES the analytical P->D migration.
  * Expert-pool PREFILL read = analytical bandwidth term added to
    P_prefill (expert weights in pool; read every MoE prefill layer).
  * cost recomputed as TCO (GPU+switch+pool capex + 4y opex + facility).

Tier/fanout -> ns-3 pool CLI flags via pool_params.STORAGE_TIERS:
  --memServiceBandwidth (GB/s media)  --memServiceLatency (ns)
  --memNodeBandwidth (Gbps fabric fanout: sidecar=media*8, leaf=400)
  --numMemoryNodes
"""
import csv, json, os, signal, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{REPO}/scripts")
from generate_pool_traces import generate_traces
from topo_grammar import enumerate_128gpu_specs
from pdsplit_strategies import STRATEGIES
import pool_params as PP

NS3_BIN = f"{REPO}/ns3"
POOL_CFG_DIR = f"{REPO}/configs/ns3_configs/pool_dse"
OUT_DIR = f"{REPO}/configs/results/pool_dse"
TIMEOUT_S = 600
# R-Pool-10: 127-core box; saturation sweep validated 8-way. The HBF-sidecar
# only re-run (2688 subsims) is ~17 min at 24-way vs ~50 min at 8-way.
MAX_WORKERS = 24

MODELS = ["deepseek-v3", "glm-5.2", "qwen3-235b"]
CONTEXTS = ["128k", "1m"]
BATCHES = [1, 8, 32, 64, 128, 256, 512]
# Full 48-strategy grid (was 6). Per user: the pool cloud must span the SAME
# parallelism-strategy space as the former (no-pool) DSE -- the new memory
# dimensions (tier/nodes/fanout/content) multiply ON TOP of the full strategy
# grid so the pool cloud is >= the no-pool cloud, not a ~4% slice.
STRAT_LIST = list(STRATEGIES.keys())
# Pool-capable topologies ONLY (pool nodes attach to switched/nvl72/leafspine
# in gpu-cluster-sim.cc; leafspine is incompatible with 18 NVLinks at non-128
# D -- links%leaf != 0 aborts). switched + nvl72 span the NVSwitch families
# and work at all D; the no-pool baseline still spans all 47 topos via the
# G4 merge (merge_g4_pool.py), so the topo axis is covered there.
TOPO_IDS = ["topo024", "topo027"]
# R-Pool-10: HBF sidecar is the ONLY on-front pool tier -- memory findings
# (pool-dse-storage-tiers) record "LPDDR/SSD/leaf dominated; 0 pool wins on
# TCO-vs-TGS/interactivity". HBF sidecar has the highest media BW (1 TB/s/node)
# AND lowest $/GB for the capacity regime, so it dominates both the TGS axis
# (decode tax) and the cost axis. Dropping the dominated tiers cuts the kvload
# re-run 6x (16128 -> 2688 subsims) with zero front loss; the analytical
# synthesizer in apply_pool_overflow_tax.py still generates LPDDR/SSD non-
# pdsplit points (cheap, no ns-3) for cloud density behind the front.
TIERS = ["none", "hbf"]
FANOUTS = ["sidecar"]
# R-Pool-10: extend past the 4-node cap. The H200 NVLink per-GPU cap (900 GB/s,
# gpu-cluster-sim.cc) puts the fabric-bisection saturation knee at n ~= D*900/
# media = ceil(0.9*D) for HBF (1 TB/s/node) -> n=22 for D=24. Nodes 8/16 reach
# the knee; 22 is the BW saturation point; 32/46 are PAST BW saturation (add
# CAPACITY only, capturing the b256/b512 capacity-gated wins: b256 needs n>=22,
# b512 needs n>=46 to hold the aggregate overflow).
POOL_NODES = [1, 2, 4, 8, 16, 22, 32, 46]
CONTENTS = ["none", "kv", "experts", "both"]
KV_BYTES_PER_CTX = {"128k": 131072, "1m": 1048576}

G4_CSV = f"{REPO}/configs/results/pdsplit_longctx/pdsplit_longctx_sweep.csv"

# ns-3 reliability/protocol flags (G4 COMMON_FLAGS, minus trace/iter which we add)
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


def load_g4_baseline():
    """Key G4 rows by (model, ctx, batch, strat, spec_id) -> dict."""
    base = {}
    for r in csv.DictReader(open(G4_CSV)):
        k = (r["model"], r["context"], r["batch"], r["strategy"], r["spec_id"])
        base[k] = {
            "p_prefill_us": float(r["p_prefill_us"]),
            "d_decode_us": float(r["d_decode_us"]),
            "kv_us_g4": float(r["kv_us"]),
            "replicas": int(r["replicas"]),
            "P": int(r["P"]), "D": int(r["D"]),
        }
    return base


def pool_flags(tier, nodes, fanout):
    """ns-3 CLI flags for a pool config. Empty for tier=none."""
    if tier == "none":
        return []
    t = PP.STORAGE_TIERS[tier]
    media_gbps = t["read_bw_gbps"]            # GB/s (memServiceBandwidth unit)
    lat_ns = int(t["read_latency_ns"])
    # memNodeBandwidth in Gbps. sidecar = full fanout (media*8 Gbps >= media),
    # so the pool is media-bound (the design point of a sidecar). leaf = one
    # NVLink = 400 Gbps (fabric-bound, the design point of leaf-limited).
    if fanout == "sidecar":
        node_bw_gbps = int(media_gbps * 8)     # GB/s -> Gbps
    else:  # leaf
        node_bw_gbps = 400                     # one H200 NVLink (50 GB/s)
    return [f"--numMemoryNodes={nodes}",
            f"--memServiceBandwidth={media_gbps}",
            f"--memServiceLatency={lat_ns}",
            f"--memNodeBandwidth={node_bw_gbps}",
            "--remoteMemFraction=1.0"]


def kvload_trace_path(model, ctx, strat):
    return f"{POOL_CFG_DIR}/{model}_{ctx}_b0_{strat}_kvload.json"


def build_kvload_cli(model, ctx, strat, spec, tier, nodes, fanout):
    """Real ns-3 CLI for the one-time KV pool read at N=D."""
    s = STRATEGIES[strat]
    D = s["D"]
    pool_spec = spec.rebuild_at(D) or spec
    cli = list(pool_spec.to_ns3_cli(D)) + [
        f"--traceFile={os.path.relpath(kvload_trace_path(model, ctx, strat), REPO)}",
        "--traceIterations=1"] + COMMON_FLAGS + pool_flags(tier, nodes, fanout)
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


def is_pdsplit(strat):
    s = STRATEGIES[strat]
    return s["P"] != s["D"]


def has_ep(strat):
    return STRATEGIES[strat]["ep"] > 1


def expert_prefill_read_us(arch, ctx, batch, strat, tier, nodes, fanout):
    """Analytical per-request expert-pool prefill read (replaces EP all-toall).
    expert_total_bytes = 2*batch*seq*hidden*DTYPE (full alltoall volume).
    Served by pool aggregate BW = min(media*nodes, fanout)."""
    if tier == "none":
        return 0.0
    s = STRATEGIES[strat]
    if s["ep"] <= 1:
        return 0.0
    seq = KV_BYTES_PER_CTX[ctx]
    expert_bytes = 2 * batch * seq * arch["hidden"] * 2  # DTYPE=2
    media_gbps = PP.STORAGE_TIERS[tier]["read_bw_gbps"] * nodes  # aggregate GB/s
    if fanout == "leaf":
        fab_gbps = 50.0 * nodes   # one NVLink per pool node (50 GB/s)
    else:
        fab_gbps = media_gbps     # sidecar: fanout >= media
    bw_gbps = min(media_gbps, fab_gbps)
    return expert_bytes / (bw_gbps * 1e9 / 8) * 1e6  # bytes/(GB/s) -> us


def compute_point(model, arch, ctx, batch, strat, spec, tier, nodes,
                  content, fanout, g4, kvload_us):
    s = STRATEGIES[strat]
    base = g4[(model, ctx, str(batch), strat, spec.spec_id)]

    # ---- P_prefill: G4 surrogate AR (pool-indep) + expert-pool prefill read ----
    expert_us = 0.0
    if content in ("experts", "both"):
        expert_us = expert_prefill_read_us(arch, ctx, batch, strat, tier, nodes, fanout)
    p_prefill_us = base["p_prefill_us"] + expert_us

    # ---- kv_us: kvload (real ns-3) if kv-pooled pdsplit, else G4 analytical ----
    if content in ("kv", "both") and is_pdsplit(strat) and tier != "none":
        kv_us = kvload_us if kvload_us > 0 else base["kv_us_g4"]
        kv_status = "real" if kvload_us > 0 else "kvload-failed"
    else:
        kv_us = base["kv_us_g4"]
        kv_status = "g4-analytical"

    d_decode_us = base["d_decode_us"]   # pool-indep (HBM-local decode reads)
    interactivity_us = p_prefill_us + kv_us
    tgs = base["replicas"] * batch * 128 / (d_decode_us / 1e6)

    # ---- TCO cost (the user's "use TCO" directive) ----
    link_cost = spec.to_cost()["link_cost"]
    tco = PP.tco_cluster_usd(spec.N, spec.switch_count, nodes if tier != "none" else 0,
                             tier if tier != "none" else "none", link_cost, years=4)

    return {
        "model": model, "spec_id": spec.spec_id, "family": spec.family,
        "link_tech": spec.link_tech, "context": ctx, "batch": batch,
        "strategy": strat, "P": s["P"], "D": s["D"], "replicas": s["replicas"],
        "pool_tier": tier, "pool_nodes": nodes if tier != "none" else 0,
        "pool_content": content, "pool_fanout": fanout,
        "p_prefill_us": round(p_prefill_us, 1),
        "expert_pool_us": round(expert_us, 1),
        "kv_us": round(kv_us, 1), "kv_status": kv_status,
        "d_decode_us": round(d_decode_us, 1),
        "interactivity_us": round(interactivity_us, 1),
        "tgs_tok_s": round(tgs, 1),
        "tco_usd": round(tco["tco_usd"], 1),
        "cost_capex": round(tco["capex_total"], 1),
        "status": "ok",
    }


FIELDNAMES = ["model", "spec_id", "family", "link_tech", "context", "batch",
              "strategy", "P", "D", "replicas", "pool_tier", "pool_nodes",
              "pool_content", "pool_fanout", "p_prefill_us", "expert_pool_us",
              "kv_us", "kv_status", "d_decode_us", "interactivity_us",
              "tgs_tok_s", "tco_usd", "cost_capex", "status"]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                   help="1 model, 2 topos, b1/128k+b1/1m, 2 strats, 2 tiers (fast verify)")
    args = ap.parse_args()
    generate_traces()

    os.makedirs(OUT_DIR, exist_ok=True)
    archs = {m: __import__("pdsplit_strategies").load_arch(m) for m in MODELS}
    g4 = load_g4_baseline()

    all_specs = {s.spec_id: s for s in enumerate_128gpu_specs(128) if s.feasible}
    specs = [all_specs[t] for t in TOPO_IDS]

    if args.smoke:
        models = ["deepseek-v3"]
        ctxs = ["128k", "1m"]
        batches = [1]
        strats = ["pd_32_96", "ep8_pd32_96"]
        tiers = ["lpddr5x", "nvme_ssd"]
        nodes_list = [2]
        contents = ["kv", "experts"]
        fanouts = ["sidecar"]
    else:
        models, ctxs, batches = MODELS, CONTEXTS, BATCHES
        strats, tiers = STRAT_LIST, TIERS
        nodes_list, contents, fanouts = POOL_NODES, CONTENTS, FANOUTS

    # ---- enumerate kvload subsims (kv-pooled pdsplit only) ----
    kv_tasks = {}
    for model in models:
        for ctx in ctxs:
            for strat in strats:
                if not (is_pdsplit(strat)):
                    continue
                for spec in specs:
                    for tier in tiers:
                        if tier == "none":
                            continue
                        for nodes in nodes_list:
                            for fanout in fanouts:
                                lbl = f"KV|{model}|{ctx}|{strat}|{spec.spec_id}|{tier}|{nodes}|{fanout}"
                                if not os.path.exists(kvload_trace_path(model, ctx, strat)):
                                    continue
                                kv_tasks[lbl] = build_kvload_cli(model, ctx, strat, spec, tier, nodes, fanout)

    out_csv = f"{OUT_DIR}/pool_dse_sweep.csv"
    done_kv = {}   # label -> kv_us value (restored from CSV for resume)
    if os.path.exists(out_csv) and not args.smoke:
        for r in csv.DictReader(open(out_csv)):
            if r.get("kv_status") == "real" and float(r.get("kv_us", -1)) > 0:
                lbl = f"KV|{r['model']}|{r['context']}|{r['strategy']}|{r['spec_id']}|{r['pool_tier']}|{r['pool_nodes']}|{r['pool_fanout']}"
                done_kv[lbl] = float(r["kv_us"])
    if args.smoke and os.path.exists(out_csv):
        os.remove(out_csv)
    todo = {lbl: cli for lbl, cli in kv_tasks.items() if lbl not in done_kv}
    print(f"[pool-dse] grid: {len(models)}m x {len(ctxs)}ctx x {len(batches)}b x "
          f"{len(strats)}strat x {len(specs)}topo x {len(tiers)}tier x {len(nodes_list)}n "
          f"x {len(contents)}cont x {len(fanouts)}fanout")
    print(f"[pool-dse] {len(kv_tasks)} kvload subsims ({len(done_kv)} done, {len(todo)} todo)")

    kv_results = dict(done_kv)   # restore actual kv_us values for done subsims
    t0 = time.time()
    run_list = [(lbl, cli) for lbl, cli in todo.items()]
    if run_list:
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = {ex.submit(run_one, rl): rl for rl in run_list}
            for fut in as_completed(futs):
                lbl, sim, wall, status = fut.result()
                kv_results[lbl] = sim
                tag = f"{sim:.1f}us" if status == "ok" else status
                print(f"  [kvload] {lbl} {tag} ({time.time()-t0:.0f}s, "
                      f"{len([f for f in futs if f.done()])}/{len(futs)})")

    # ---- assemble all points + write CSV ----
    rows = []
    for model in models:
        arch = archs[model]
        for ctx in ctxs:
            for batch in batches:
                for strat in strats:
                    for spec in specs:
                        for tier in tiers:
                            for nodes in nodes_list:
                                for content in contents:
                                    for fanout in fanouts:
                                        # strategy-gate content (faithfulness):
                                        # kv only meaningful for pdsplit; experts only for ep>1.
                                        kv_wanted = content in ("kv", "both")
                                        exp_wanted = content in ("experts", "both")
                                        if kv_wanted and not is_pdsplit(strat):
                                            continue
                                        if exp_wanted and not has_ep(strat):
                                            continue
                                        lbl = f"KV|{model}|{ctx}|{strat}|{spec.spec_id}|{tier}|{nodes}|{fanout}"
                                        kv_us = kv_results.get(lbl, -1.0) if (kv_wanted and tier != "none") else -1.0
                                        row = compute_point(model, arch, ctx, batch, strat, spec,
                                                            tier, nodes, content, fanout, g4, kv_us)
                                        rows.append(row)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[pool-dse] wrote {len(rows)} points -> {out_csv}")


if __name__ == "__main__":
    main()
