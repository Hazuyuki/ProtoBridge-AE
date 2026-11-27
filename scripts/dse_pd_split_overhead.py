#!/usr/bin/env python3
"""DSE PD-split overhead: add analytical KV-transfer overhead to base ns-3 latency.

For configs with pd_pct>0, the ns-3 base run (pd_pct=0) measures pure collective
latency. The PD-split overhead is the KV cache transfer time:
  overhead_us = kv_size_bytes * (pd_pct/100) / bw_bytes_per_us

This is added to the base latency to get the final config latency.

KV sizes (per-GPU, bf16, Llama-70B at 4k context):
  - 2 layers × 64 heads × 128 dim × 4096 tokens × 2 bytes = 256 MB/layer/GPU
  - Total KV per GPU (tp=8): 8GB (Llama-70B 80B params, 64 layers, tp=8)

Link tech bandwidth (effective per-GPU, GB/s):
  direct_electrical: 100
  direct_optical:    200
  roce_optical:      400
  ici_electrical:    100
  xccl_optical:      600

Input:  ns3_base_results.csv (base_key, sim_time_us)
        ns3_cli_args.csv (config_id, base_key, pd_pct, ...)
Output: ns3_config_latencies.csv (config_id, latency_us)
"""
from pathlib import Path
import csv, os, sys

KV_SIZE_BYTES = 8 * 1024 * 1024 * 1024  # 8GB per GPU

LINK_TECH_BW = {
    "direct_electrical": 100,  # GB/s
    "direct_optical":    200,
    "roce_optical":      400,
    "ici_electrical":    100,
    "xccl_optical":      600,
}


def pd_split_overhead_us(pd_pct, link_tech):
    """KV transfer overhead in microseconds."""
    if pd_pct == 0:
        return 0.0
    bw_gbps = LINK_TECH_BW.get(link_tech, 100)
    bw_bytes_per_us = bw_gbps * 1e9 / 1e6  # GB/s -> bytes/us
    kv_bytes = KV_SIZE_BYTES * (pd_pct / 100.0)
    return kv_bytes / bw_bytes_per_us


REPO_ROOT = Path(__file__).resolve().parents[1]

def main():
    base_csv = sys.argv[1] if len(sys.argv) > 1 else \
        str(REPO_ROOT / 'doc/paper/experiments/exp4_dse/ns3_base_results.csv')
    cli_csv = sys.argv[2] if len(sys.argv) > 2 else \
        str(REPO_ROOT / 'doc/paper/experiments/exp4_dse/ns3_cli_args.csv')
    out_csv = sys.argv[3] if len(sys.argv) > 3 else \
        str(REPO_ROOT / 'doc/paper/experiments/exp4_dse/ns3_config_latencies.csv')

    # Load base results
    base_times = {}
    if os.path.exists(base_csv):
        for row in csv.DictReader(open(base_csv)):
            base_times[row["base_key"]] = float(row["sim_time_us"])
    print(f"Loaded {len(base_times)} base run results")

    # Load config → base mapping
    cli_rows = list(csv.DictReader(open(cli_csv)))
    print(f"Loaded {len(cli_rows)} config mappings")

    fields = ["config_id", "base_key", "pd_pct", "base_sim_time_us",
              "pd_overhead_us", "total_latency_us", "feasible"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in cli_rows:
            base_key = row["base_key"]
            pd_pct = int(row["pd_pct"])
            feasible = row["feasible"] == "True"
            if not feasible:
                w.writerow({
                    "config_id": row["config_id"],
                    "base_key": base_key,
                    "pd_pct": pd_pct,
                    "base_sim_time_us": "",
                    "pd_overhead_us": "",
                    "total_latency_us": "",
                    "feasible": False,
                })
                continue

            base_time = base_times.get(base_key, 0.0)
            # Extract link_tech from base_key
            parts = base_key.split("_")
            # link_tech is the second field after topology (which may contain underscores)
            # base_key format: {topo}_{link_tech}_vc{vc}_llr{llr}_{rel}_ber{...}
            # Find link_tech by matching against known names
            link_tech = None
            for lt in ["direct_electrical", "direct_optical", "roce_optical",
                       "ici_electrical", "xccl_optical"]:
                if f"_{lt}_" in base_key:
                    link_tech = lt
                    break
            if link_tech is None:
                link_tech = "direct_electrical"  # fallback

            overhead = pd_split_overhead_us(pd_pct, link_tech)
            total = base_time + overhead

            w.writerow({
                "config_id": row["config_id"],
                "base_key": base_key,
                "pd_pct": pd_pct,
                "base_sim_time_us": round(base_time, 1),
                "pd_overhead_us": round(overhead, 1),
                "total_latency_us": round(total, 1),
                "feasible": True,
            })

    print(f"Saved config latencies to {out_csv}")


if __name__ == "__main__":
    main()
