#!/usr/bin/env python3
"""Phase G1: place the 128-GPU e2e points on the cost-goodput Pareto plane.

For each (model, topology) e2e result in e2e_summary.csv, compute:
  cost_usd  = dse_cost_model.config_cost(topo, link_tech, ..., bufferless=True)
  goodput   = BATCH * TOKENS_PER_ITER / (sim_time_us + compute_us)
using each model's real Roofline compute_us (from the ns-3 trace config) and
the Phase D workload constants (BATCH=16, TOKENS_PER_ITER=128) so the points
are directly comparable to the Phase D 128-GPU Pareto (d5_actual_pareto.csv).

Emits configs/results/parallelism_e2e128/e2e_pareto.csv.
"""
from pathlib import Path
import csv, json, os, sys

REPO = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, f"{REPO}/scripts")
from dse_cost_model import config_cost
from dse_parallelism import load_trace_stats, TOPO_GROUP

E2E_CSV = f"{REPO}/configs/results/parallelism_e2e128/e2e_summary.csv"
CFG_DIR = f"{REPO}/configs/ns3_configs/parallelism_e2e128"
OUT_CSV = f"{REPO}/configs/results/parallelism_e2e128/e2e_pareto.csv"

# Phase D workload constants (dse_surrogate_enumerate.py) — keep consistent so
# the e2e points sit on the same goodput axis as the Phase D Pareto.
BATCH = 16
TOKENS_PER_ITER = 128

# link_tech string per topology (matches run_parallelism_e2e128.LINK_TECH and
# dse_cost_model's link_tech enum).
LINK_TECH = {
    "hypercube": "direct_electrical",
    "hier_2level": "xccl_optical", "hier_3level": "xccl_optical",
    "leaf_spine": "xccl_optical", "dragonfly_plus": "xccl_optical",
    "fat_tree_k8": "xccl_optical",
}
# Fixed reliability/BER axis matching the F5 sweep (fec_only, no LLR, BER vec
# from the ns-3 CLI). pd_pct=0 for the tp strategy.
REL_POLICY = "fec_only"
BER_VEC = (1e-15, 1e-13, 1e-9)


def main():
    rows = []
    stats = {}
    for r in csv.DictReader(open(E2E_CSV)):
        if r["status"] != "ok" or float(r["sim_time_us"]) <= 0:
            continue
        model, topo = r["model"], r["topology"]
        if model not in stats:
            stats[model] = load_trace_stats(model)  # (sizes, compute_us)
        _sizes, compute_us = stats[model]
        sim_us = float(r["sim_time_us"])
        # cost: bufferless (no LLR), VC buf 16MB (16384 KB), pd_pct=0, gpu_hbm
        cost = config_cost(topo, LINK_TECH[topo], 16384, 0, REL_POLICY, 0,
                           BER_VEC, pd_mem_tier=None, bufferless=True)
        # goodput: sim_time_us already INCLUDES compute phases (the sim
        # schedules is_compute phases into g_traceTotalTimeNs at
        # gpu-cluster-sim.cc:397, and simTimeUs = g_traceTotalTimeNs/1000).
        # So we must NOT add compute_us again (earlier formula double-counted;
        # for dsv3/hypercube: comm 41302us + compute 2605us == sim 43907us).
        goodput = BATCH * TOKENS_PER_ITER / (sim_us / 1e6)
        rows.append({
            "model": model, "topology": topo, "strategy": "tp",
            "sim_time_us": sim_us, "compute_us": round(compute_us, 1),
            "cost_usd": round(cost["total"], 0),
            "goodput_tok_s": round(goodput, 1),
            "group": TOPO_GROUP.get(topo, "?"),
        })

    rows.sort(key=lambda r: (r["model"], r["topology"]))
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "topology", "strategy",
                          "sim_time_us", "compute_us", "cost_usd",
                          "goodput_tok_s", "group"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT_CSV} ({len(rows)} points)")
    print(f"{'model':14s} {'topology':16s} {'sim_us':>10s} {'cost$':>10s} {'gp_tok/s':>10s}")
    for r in rows:
        print(f"{r['model']:14s} {r['topology']:16s} {r['sim_time_us']:10.0f} "
              f"{r['cost_usd']:10.0f} {r['goodput_tok_s']:10.1f}")


if __name__ == "__main__":
    main()
