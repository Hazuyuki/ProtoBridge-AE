#!/usr/bin/env python3
"""R-Pool-11: ns-3-verify the per-decode-token overflow pool fetch.

Replaces the ANALYTICAL decode-overflow tax (apply_pool_overflow_tax.py:223,
`kv_read*D/pool_bw`) with a real ns-3 measurement of the SAME transfer for
the front-row configs (glm-5.2 1m pddp_8_24_x4 across batch x nodes), so the
b512@n46 TGS headline (144,485, 11x no-pool) turns from an analytical
extrapolation into an ns-3-verified number.

For each config:
  1. Run the decodefetch trace (one is_memory phase = per-token aggregate
     overflow read) at N=D with the pool CLI flags, traceIterations=1.
  2. simTimeUs = per-token fetch time (bandwidth term + per-phase rtt floor).
  3. ns3_decode_tax = simTimeUs * 128   (DECODE_TOKENS, matching G4 D_one*scale)
  4. ns3_d_decode  = G4_base_d_decode + ns3_decode_tax
  5. ns3_TGS      = replicas * batch * 128 / (ns3_d_decode / 1e6)
Side-by-side with the analytical overflow_tax for the same config.

Output: configs/results/pool_dse/decodefetch_verification.csv
"""
import csv, json, os, signal, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{REPO}/scripts")
from generate_decodefetch_traces import generate_traces
from topo_grammar import enumerate_128gpu_specs
from pdsplit_strategies import STRATEGIES
import pool_params as PP
from apply_pool_overflow_tax import (overflow_tax, pool_bw_gbps, CONTEXTS,
                                      DECODE_TOKENS)

NS3_BIN = f"{REPO}/ns3"
POOL_CFG_DIR = f"{REPO}/configs/ns3_configs/pool_dse"
OUT_CSV = f"{REPO}/configs/results/pool_dse/decodefetch_verification.csv"
G4_CSV = f"{REPO}/configs/results/pdsplit_longctx/pdsplit_longctx_sweep.csv"
TIMEOUT_S = 600
MAX_WORKERS = 16

# Same reliability/protocol flags as run_pool_dse.py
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
    node_bw_gbps = int(media_gbps * 8) if fanout == "sidecar" else 400
    return [f"--numMemoryNodes={nodes}",
            f"--memServiceBandwidth={media_gbps}",
            f"--memServiceLatency={int(t['read_latency_ns'])}",
            f"--memNodeBandwidth={node_bw_gbps}",
            "--remoteMemFraction=1.0"]


def decodefetch_trace_path(model, ctx, batch, strat):
    return f"{POOL_CFG_DIR}/{model}_{ctx}_b{batch}_{strat}_decodefetch.json"


def build_cli(model, ctx, batch, strat, spec, tier, nodes, fanout):
    s = STRATEGIES[strat]
    D = s["D"]
    pool_spec = spec.rebuild_at(D) or spec
    cli = list(pool_spec.to_ns3_cli(D)) + [
        f"--traceFile={os.path.relpath(decodefetch_trace_path(model, ctx, batch, strat), REPO)}",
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
        tail = stderr[-200:].replace("\n", " ") if stderr else ""
        if rc < 0:
            return label, -1.0, time.time() - t0, f"sig{-rc}|{tail}"
        return label, -1.0, time.time() - t0, f"rc{rc}|{tail}"
    except Exception as e:
        return label, -1.0, time.time() - t0, f"exc:{e}"


def load_g4_base():
    base = {}
    for r in csv.DictReader(open(G4_CSV)):
        if r.get("status") != "ok":
            continue
        k = (r["model"], r["context"], int(r["batch"]), r["strategy"], r["spec_id"])
        base[k] = {"d_decode_us": float(r["d_decode_us"]),
                   "replicas": int(r["replicas"])}
    return base


def main():
    generate_traces()
    all_specs = {s.spec_id: s for s in enumerate_128gpu_specs(128) if s.feasible}
    g4 = load_g4_base()
    # Front-row configs: the glm-5.2 1m win model + dsv3/qwen3 contrast (frac=1.0)
    # across batch x nodes. pddp_8_24_x4 (D=24, n22 knee) is the headline.
    grid = [
        ("glm-5.2", "1m", "pddp_8_24_x4", "topo024", "hbf", "sidecar"),
        ("deepseek-v3", "1m", "pddp_8_24_x4", "topo024", "hbf", "sidecar"),
        ("glm-5.2", "1m", "pd_32_96", "topo024", "hbf", "sidecar"),   # D=96, deeper overflow
    ]
    batches = [8, 32, 64, 128, 256, 512]
    nodes_list = [8, 16, 22, 32, 46]

    tasks, meta = {}, {}
    for (model, ctx, strat, sid, tier, fanout) in grid:
        spec = all_specs[sid]
        s = STRATEGIES[strat]
        D, tp_d = s["D"], s.get("tp_d", s["D"])
        for batch in batches:
            for nodes in nodes_list:
                tr = decodefetch_trace_path(model, ctx, batch, strat)
                if not os.path.exists(tr):
                    continue
                # capacity gate (mirror overflow_tax): infeasible -> skip ns-3
                ov, dtax_a, ttax_a, feas, rfrac, efrac = overflow_tax(
                    model, CONTEXTS[ctx], batch, D, tp_d, tier, nodes, fanout, "kv")
                lbl = f"{model}|{ctx}|b{batch}|{strat}|{sid}|{tier}|n{nodes}|{fanout}"
                meta[lbl] = {"D": D, "tp_d": tp_d, "batch": batch,
                             "feas": feas, "ov_gb": ov, "ana_decode_tax_us": dtax_a,
                             "ana_ttft_tax_us": ttax_a, "rfrac": rfrac, "efrac": efrac,
                             "pool_bw_gbps": pool_bw_gbps(tier, nodes, fanout, D) if feas else 0,
                             "spec_id": sid, "strat": strat, "model": model, "ctx": ctx,
                             "tier": tier, "nodes": nodes, "fanout": fanout,
                             "replicas": s["replicas"]}
                if not feas:
                    continue                # capacity-infeasible: no ns-3 run
                tasks[lbl] = build_cli(model, ctx, batch, strat, spec, tier, nodes, fanout)

    print(f"[decodefetch-verify] {len(tasks)} ns-3 subsims "
          f"({len(meta)-len(tasks)} capacity-infeasible skipped)")
    results = {}
    t0 = time.time()
    run_list = [(lbl, cli) for lbl, cli in tasks.items()]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(run_one, rl): rl for rl in run_list}
        for fut in as_completed(futs):
            lbl, sim, wall, status = fut.result()
            results[lbl] = (sim, status)
            tag = f"{sim:.1f}us" if status == "ok" else status
            print(f"  [{lbl}] per_token={tag} ({time.time()-t0:.0f}s, "
                  f"{len([f for f in futs if f.done()])}/{len(futs)})")

    # ---- assemble comparison ----
    rows = []
    for lbl, m in meta.items():
        r = dict(m)
        r["label"] = lbl
        sim, status = results.get(lbl, (-1.0, "infeasible"))
        r["ns3_per_token_us"] = round(sim, 2) if sim > 0 else -1.0
        r["ns3_status"] = status
        base_d = g4.get((m["model"], m["ctx"], m["batch"], m["strat"], m["spec_id"]))
        base_d_decode = base_d["d_decode_us"] if base_d else 0.0
        r["g4_base_d_decode_us"] = round(base_d_decode, 1)
        if status == "ok" and sim > 0:
            ns3_tax = sim * DECODE_TOKENS
            ns3_d = base_d_decode + ns3_tax
            r["ns3_decode_tax_us"] = round(ns3_tax, 1)
            r["ns3_d_decode_us"] = round(ns3_d, 1)
            r["ns3_tgs"] = round(m["replicas"] * m["batch"] * DECODE_TOKENS / (ns3_d / 1e6), 1)
        else:
            r["ns3_decode_tax_us"] = -1.0
            r["ns3_d_decode_us"] = -1.0
            r["ns3_tgs"] = -1.0
        # analytical TGS for the same config (the R-Pool-10 committed number)
        if m["feas"]:
            ana_d = base_d_decode + m["ana_decode_tax_us"]
            r["ana_decode_tax_us"] = round(m["ana_decode_tax_us"], 1)
            r["ana_d_decode_us"] = round(ana_d, 1)
            r["ana_tgs"] = round(m["replicas"] * m["batch"] * DECODE_TOKENS / (ana_d / 1e6), 1)
        else:
            r["ana_decode_tax_us"] = float("inf")
            r["ana_d_decode_us"] = float("inf")
            r["ana_tgs"] = 0.0
        r["tgs_ratio_ns3_over_ana"] = (round(r["ns3_tgs"] / r["ana_tgs"], 3)
                                       if r["ana_tgs"] > 0 and r["ns3_tgs"] > 0 else "")
        rows.append(r)

    fields = ["label", "model", "ctx", "batch", "strat", "spec_id", "D", "tp_d",
              "tier", "nodes", "fanout", "replicas", "ov_gb", "rfrac", "efrac",
              "pool_bw_gbps", "feas", "g4_base_d_decode_us",
              "ns3_per_token_us", "ns3_decode_tax_us", "ns3_d_decode_us", "ns3_tgs",
              "ns3_status",
              "ana_decode_tax_us", "ana_ttft_tax_us", "ana_d_decode_us", "ana_tgs", "tgs_ratio_ns3_over_ana"]
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\n[decodefetch-verify] wrote {len(rows)} rows -> {OUT_CSV}")

    # ---- headline print ----
    print("\n=== R-Pool-11 verification: ns-3 vs analytical (glm-5.2 1m pddp_8_24_x4) ===")
    print(f"{'batch':>5} {'nodes':>5} {'feas':>5} {'pool_bw':>8} {'ns3_tax':>10} "
          f"{'ana_tax':>10} {'ns3_TGS':>10} {'ana_TGS':>10} {'ratio':>7}")
    for r in rows:
        if r["model"] != "glm-5.2" or r["strat"] != "pddp_8_24_x4":
            continue
        feas = "Y" if r["feas"] else "N"
        print(f"{r['batch']:>5} {r['nodes']:>5} {feas:>5} {r['pool_bw_gbps']:>8.0f} "
              f"{r['ns3_decode_tax_us']:>10.1f} {r['ana_decode_tax_us']:>10.1f} "
              f"{r['ns3_tgs']:>10.1f} {r['ana_tgs']:>10.1f} "
              f"{str(r['tgs_ratio_ns3_over_ana']):>7}")


if __name__ == "__main__":
    main()
