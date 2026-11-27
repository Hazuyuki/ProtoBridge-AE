#!/usr/bin/env python3
"""Phase G2: assemble the pdsplit vs tp-full strategy Pareto (dsv3, 128-GPU, H200+NVLink).

Reads configs/results/pdsplit_e2e128/pdsplit_e2e.csv (pdsplit + tp_full e2e latency
per (model, topology) from run_pdsplit_e2e128.py) and emits a Pareto CSV with
cost + goodput for both strategies, directly comparable to the Phase D / G1
128-GPU cost-goodput plane.

Both strategies use the SAME 128-GPU physical fabric (pdsplit = 64 P + 64 D
disaggregated; tp_full = 128 collocated), so cost is identical per topology.
The goodput axis is a full prefill+decode iteration (option C, R-F6):
  goodput = BATCH * TOKENS_PER_ITER / e2e_latency_us
where e2e_latency includes prefill + (KV transfer for pdsplit) + 128 decode steps,
all from ns-3 sims (P-pool/D-pool split workaround for the SPMD schema, R-F6).
"""
import csv, os, sys

REPO = "/share_data/zhuyu/ns-3.47"
sys.path.insert(0, f"{REPO}/scripts")
from dse_cost_model import config_cost
from dse_parallelism import TOPO_GROUP

IN_CSV = f"{REPO}/configs/results/pdsplit_e2e128/pdsplit_e2e.csv"
OUT_CSV = f"{REPO}/configs/results/pdsplit_e2e128/pdsplit_pareto.csv"

BATCH = 16
TOKENS_PER_ITER = 128

LINK_TECH = {
    "hypercube": "direct_electrical",
    "hier_2level": "xccl_optical", "hier_3level": "xccl_optical",
    "fat_tree_k8": "xccl_optical", "dragonfly_plus": "xccl_optical",
    "leaf_spine": "xccl_optical",
}
REL_POLICY = "fec_only"
BER_VEC = (1e-15, 1e-13, 1e-9)


def main():
    if not os.path.exists(IN_CSV):
        print(f"missing {IN_CSV}; run run_pdsplit_e2e128.py first"); return
    rows = []
    for r in csv.DictReader(open(IN_CSV)):
        model, topo = r["model"], r["topology"]
        strategy = r["strategy"]  # pdsplit/tp_full/dp/ep/ep_dp/pdsplit_dp
        ratio = r.get("ratio", "")  # e.g. 64p64d, 96p32d, 128p0d, dp4_tp32, ep_dp4_ep32
        replicas = int(r.get("replicas") or 1)  # aggregate goodput multiplier
        cost = config_cost(topo, LINK_TECH[topo], 16384, 0, REL_POLICY, 0,
                           BER_VEC, pd_mem_tier=None, bufferless=True)
        cost_usd = round(cost["total"], 0)
        group = TOPO_GROUP.get(topo, "?")
        e2e_us = float(r["pdsplit_e2e_us"])  # PER-REPLICA e2e latency
        # AGGREGATE goodput = replicas * per-replica throughput (cost-goodput
        # Pareto: 128 GPUs serve `replicas` concurrent batched streams).
        gp = replicas * BATCH * TOKENS_PER_ITER / (e2e_us / 1e6)
        rows.append({"model": model, "topology": topo, "strategy": strategy,
                     "ratio": ratio, "replicas": replicas,
                     "e2e_us": round(e2e_us, 0), "cost_usd": cost_usd,
                     "goodput_tok_s": round(gp, 1), "group": group})
    rows.sort(key=lambda r: (r["model"], r["strategy"], r["ratio"], r["topology"]))
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model","topology","strategy","ratio",
                          "replicas","e2e_us","cost_usd","goodput_tok_s","group"])
        w.writeheader(); w.writerows(rows)
    from collections import Counter
    sc = Counter(r["strategy"] for r in rows)
    print(f"wrote {OUT_CSV} ({len(rows)} points = "
          + " + ".join(f"{c} {s}" for s, c in sc.most_common()) + ")")
    print(f"{'model':14s} {'topology':16s} {'strategy':11s} {'ratio':14s} "
          f"{'repl':>4s} {'e2e_us':>10s} {'cost$':>10s} {'gp_tok/s':>10s}")
    for r in rows:
        print(f"{r['model']:14s} {r['topology']:16s} {r['strategy']:11s} "
              f"{r['ratio']:14s} {r['replicas']:4d} {r['e2e_us']:10.0f} "
              f"{r['cost_usd']:10.0f} {r['goodput_tok_s']:10.1f}")


if __name__ == "__main__":
    main()
