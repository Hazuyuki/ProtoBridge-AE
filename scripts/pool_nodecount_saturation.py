#!/usr/bin/env python3
"""Empirical pool-node-count saturation sweep (R-Pool-10).

Runs the REAL ns-3 one-time kvload (the pool read that replaces the analytical
P->D migration) across pool-node counts {1,2,4,8,16,22,32,46} for HBF sidecar,
to answer the user's "why max 22 not 32" empirically: does the sim's pool-drain
bandwidth SATURATE at the D-GPU NVLink ingress (the fabric bisection cap), and
at which node count?

Two ceilings are in play (see scratch/gpu-cluster-sim.cc:559-564):
  perGpuTimeNs = remotePerGpu / perGpuLinkGBps     # GPU recv-link cap (node-indep)
  perNodeTimeNs= total / (media*nodes)             # pool-node service (scales w/ nodes)
  serDelayNs   = max(perGpuTimeNs, perNodeTimeNs)  # the saturation floor

`perGpuLinkGBps = bandwidthGbps/8` where bandwidthGbps = LINK_TECH_MAP[direct_electrical].bw_gbps
=100 (Gbps). This script measures the REAL simTimeUs curve so the saturation knee and cap
are observed, not theorized. The analytical `bytes/pool_bw` (media*nodes, uncapped) is
printed alongside for comparison; the divergence point = where the fabric cap bites.

Usage: python3 scripts/pool_nodecount_saturation.py
Output: configs/results/pool_dse/nodecount_saturation.csv + stdout table.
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

# node counts spanning the expected fabric-bisection knee (~22 HBF nodes for
# D=24: 24*900=21.6 TB/s aggregate D-GPU ingress) and well past it (32, 46) to
# observe saturation + the capacity regime.
NODES = [1, 2, 4, 8, 16, 22, 32, 46]
TIER = "hbf"
FANOUT = "sidecar"
TOPO_ID = "topo024"
# pdsplit strats whose kvload traces exist (P!=D). pddp_8_24_x4 is the committed
# 1m KV-win config; pddp_24_8_x4 + pd_32_96 span D=8/24/32 for knee-vs-D sensitivity.
STRATS = ["pddp_8_24_x4", "pddp_24_8_x4", "pd_32_96"]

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


def pool_flags(tier, nodes, fanout):
    t = PP.STORAGE_TIERS[tier]
    media_gbps = t["read_bw_gbps"]
    lat_ns = int(t["read_latency_ns"])
    node_bw_gbps = int(media_gbps * 8) if fanout == "sidecar" else 400
    return [f"--numMemoryNodes={nodes}",
            f"--memServiceBandwidth={media_gbps}",
            f"--memServiceLatency={lat_ns}",
            f"--memNodeBandwidth={node_bw_gbps}",
            "--remoteMemFraction=1.0"]


def kvload_trace_path(model, ctx, strat):
    return f"{POOL_CFG_DIR}/{model}_{ctx}_b0_{strat}_kvload.json"


def build_cli(model, ctx, strat, spec, tier, nodes, fanout):
    D = STRATEGIES[strat]["D"]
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
        bw_line = ""
        for line in stdout.splitlines():
            if line.startswith("simTimeUs="):
                sim = float(line.split("=")[1])
            if line.startswith("bandwidthGbps="):
                bw_line = line.strip()
        if sim > 0:
            return label, sim, time.time() - t0, bw_line
        rc = proc.returncode
        tag = f"sig{-rc}" if rc < 0 else f"rc{rc}"
        return label, -1.0, time.time() - t0, tag
    except Exception as e:
        return label, -1.0, time.time() - t0, f"exc:{e}"


def analytical_us(total_bytes, D, nodes):
    """bytes/pool_bw (media*nodes, UNCAPPED) -- the committed tax formula."""
    media = PP.STORAGE_TIERS[TIER]["read_bw_gbps"]
    agg_gbs = media * nodes
    return total_bytes / agg_gbs * 1e6


def main():
    generate_traces()
    os.makedirs(OUT_DIR, exist_ok=True)
    all_specs = {s.spec_id: s for s in enumerate_128gpu_specs(128) if s.feasible}
    spec = all_specs[TOPO_ID]
    model, ctx = "glm-5.2", "1m"

    tasks = {}
    for strat in STRATS:
        tp = kvload_trace_path(model, ctx, strat)
        if not os.path.exists(tp):
            print(f"[skip] no kvload trace: {tp}")
            continue
        total = json.load(open(tp))["workload_phases"][0]["data_size"]
        D = STRATEGIES[strat]["D"]
        for nodes in NODES:
            lbl = f"{strat}|n{nodes}"
            tasks[lbl] = (lbl, build_cli(model, ctx, strat, spec, TIER, nodes, FANOUT))

    print(f"[saturation] {len(tasks)} kvload subsims "
          f"({len(STRATS)} strat x {len(NODES)} nodes), {NS3_BIN}")
    t0 = time.time()
    results = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(run_one, t): t[0] for t in tasks.values()}
        for fut in as_completed(futs):
            lbl, sim, wall, note = fut.result()
            results[lbl] = (sim, wall, note)
            tag = f"{sim:.1f}us" if sim > 0 else note
            print(f"  [kvload] {lbl} {tag} ({time.time()-t0:.0f}s)")

    out_csv = f"{OUT_DIR}/nodecount_saturation.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "D", "total_bytes", "nodes", "sim_time_us",
                    "wall_s", "analytical_uncapped_us", "bw_note"])
        for strat in STRATS:
            tp = kvload_trace_path(model, ctx, strat)
            if not os.path.exists(tp):
                continue
            total = json.load(open(tp))["workload_phases"][0]["data_size"]
            D = STRATEGIES[strat]["D"]
            for nodes in NODES:
                lbl = f"{strat}|n{nodes}"
                sim, wall, note = results.get(lbl, (-1.0, 0.0, ""))
                ana = analytical_us(total, D, nodes)
                w.writerow([strat, D, total, nodes, f"{sim:.1f}", f"{wall:.1f}",
                            f"{ana:.1f}", note])
    print(f"[saturation] wrote {out_csv}")

    # ---- stdout table: sim vs analytical, observe the saturation knee ----
    print(f"\n{'strat':<16}{'D':>3} | per-node-count (sim_us / analyt_uncapped_us)")
    print("-" * 90)
    hdr = f"{'':<16}{'':>3} | " + " ".join(f"n{nd:<5}" for nd in NODES)
    print(hdr)
    for strat in STRATS:
        tp = kvload_trace_path(model, ctx, strat)
        if not os.path.exists(tp):
            continue
        total = json.load(open(tp))["workload_phases"][0]["data_size"]
        D = STRATEGIES[strat]["D"]
        cells = []
        for nodes in NODES:
            lbl = f"{strat}|n{nodes}"
            sim, _, _ = results.get(lbl, (-1.0, 0.0, ""))
            ana = analytical_us(total, D, nodes)
            s = f"{sim/1e3:.1f}k" if sim > 0 else "FAIL"
            cells.append(f"{s}/{ana/1e3:.1f}k")
        print(f"{strat:<16}{D:>3} | " + " ".join(f"{c:<11}" for c in cells))
    print("\nFormat: sim_us / analytical_uncapped_us (both in k=ms). "
          "Where sim >> analytical => fabric cap has bitten (saturation).")


if __name__ == "__main__":
    main()
