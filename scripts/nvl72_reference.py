#!/usr/bin/env python3
"""NVL72 reference point: cost + actual latency + goodput.

For fair apples-to-apples comparison with the DSE configs, the cost uses the
SAME unit costs as dse_cost_model.py ($8K/NVSwitch, $200/elec link, $1/MB VC
SRAM, $0.02/MB LLR DRAM, $2.5K PD-split endpoint). Topology params reflect
the actual GB200 NVL72:
  - 72 B200 GPUs (single rack)
  - 18 NVSwitch ASICs (3rd-gen)
  - 18 NVLinks/GPU, all electrical, all intra-rack (no inter-rack)

Latency is the actual ns-3 72-GPU NVL72 simulation result at 256MB allreduce
hierarchical, ber=0, no FEC, no LLR (median of 3 seeds) = 1489.6us.

Goodput uses the SAME formula as dse_surrogate_enumerate.predict_config():
  goodput = BATCH * TOKENS_PER_ITER / (latency + COMPUTE_TIME_US) * 1e6

Output: nvl72_reference.json with cost, latency, goodput.
"""
from pathlib import Path
import json, os, sys, statistics
sys.path.insert(0, os.path.dirname(__file__))
from dse_cost_model import SWITCH_COST, LINK_COST, VC_BUF_COST_PER_MB, LLR_BUF_COST_PER_MB

NUM_GPUS = 72
NUM_NVSWITCH = 18
LINKS_PER_GPU = 18  # all electrical, all intra-rack

# Reference config (a representative NVL72 operating point)
VC_BUF_KB = 1024
LLR_BUF_MB = 64
REL_POLICY = "no_fec_no_retry"  # baseline; matches the actual sim ber=0
PD_PCT = 0

# Workload (same as surrogate)
BATCH = 16
TOKENS_PER_ITER = 128
COMPUTE_TIME_US = 50000  # 50ms

# Actual ns-3 latency (median of 3 seeds, 256MB AR hierarchical, ber=0, no FEC)
ACTUAL_LATENCY_US = 1489.6


def nvl72_cost(vc_buf_kb=VC_BUF_KB, llr_buf_mb=LLR_BUF_MB, rel_policy=REL_POLICY, pd_pct=PD_PCT):
    """Compute NVL72 marginal hardware cost using same unit costs as DSE."""
    # Switch cost: 18 NVSwitch ASICs
    sw_cost = NUM_NVSWITCH * SWITCH_COST["nvsw"]

    # Link cost: all electrical, intra-rack
    total_links = NUM_GPUS * LINKS_PER_GPU // 2  # undirected
    link_cost = total_links * LINK_COST["electrical"]

    # VC buffer
    vc_buf_mb = vc_buf_kb / 1024.0
    vc_cost = NUM_GPUS * vc_buf_mb * VC_BUF_COST_PER_MB

    # LLR buffer (only if retry policy)
    if "retry" in rel_policy:
        llr_cost = NUM_NVSWITCH * llr_buf_mb * LLR_BUF_COST_PER_MB
    else:
        llr_cost = 0.0

    # PD-split endpoint
    pd_cost = pd_pct / 100.0 * 2500.0

    total = sw_cost + link_cost + vc_cost + llr_cost + pd_cost
    return {
        "switch_cost": sw_cost,
        "link_cost": link_cost,
        "vc_buf_cost": vc_cost,
        "llr_buf_cost": llr_cost,
        "pd_mem_cost": pd_cost,
        "total": total,
    }


def main():
    cost = nvl72_cost()
    latency = ACTUAL_LATENCY_US
    goodput = BATCH * TOKENS_PER_ITER / ((latency + COMPUTE_TIME_US) / 1e6)

    out = {
        "name": "NVL72 (GB200, actual ns-3)",
        "num_gpus": NUM_GPUS,
        "topology": "nvl72",
        "config": {
            "vc_buf_kb": VC_BUF_KB,
            "llr_buf_mb": LLR_BUF_MB,
            "rel_policy": REL_POLICY,
            "pd_pct": PD_PCT,
        },
        "cost_usd": round(cost["total"], 0),
        "cost_breakdown": {k: round(v, 0) for k, v in cost.items() if k != "total"},
        "actual_latency_us": latency,
        "goodput_tok_s": round(goodput, 2),
        "workload": {
            "batch": BATCH,
            "tokens_per_iter": TOKENS_PER_ITER,
            "compute_time_us": COMPUTE_TIME_US,
            "data_size_bytes": 256 * 1024 * 1024,
            "collective": "allreduce",
            "algorithm": "hierarchical",
        },
        "note": ("Cost computed with same unit costs as dse_cost_model.py. "
                 "Latency is actual ns-3 72-GPU NVL72 sim (median of 3 seeds, "
                 "256MB AR hierarchical, ber=0, no FEC). Goodput uses same "
                 "formula as dse_surrogate_enumerate.predict_config()."),
    }

    out_path = str(Path(__file__).resolve().parents[1] / 'doc/paper/experiments/exp4_dse/nvl72_reference.json')
    json.dump(out, open(out_path, "w"), indent=2)
    print(f"NVL72 reference point:")
    print(f"  Cost:    ${cost['total']:,.0f}")
    print(f"    switches=${cost['switch_cost']:.0f}  links=${cost['link_cost']:.0f}  "
          f"vc=${cost['vc_buf_cost']:.0f}  llr=${cost['llr_buf_cost']:.0f}  pd=${cost['pd_mem_cost']:.0f}")
    print(f"  Latency: {latency:.1f} us (actual 72-GPU ns-3)")
    print(f"  Goodput: {goodput:.2f} tok/s")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
