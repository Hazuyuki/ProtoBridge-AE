#!/usr/bin/env python3
"""Memory-hierarchy tax model for the PD-split long-ctx DSE.

Extends the comm-only fabric model with the GPU HBM capacity constraint it
previously lacked (G4 design-rule-5 limitation). When a decode pool's working
set (model weights + KV cache) exceeds per-GPU HBM, the overflow spills to
host-DRAM / SSD over PCIe -- a SEPARATE path that does NOT traverse the
scale-up fabric. The offloaded KV must be read back each decode token (dense /
MLA attention attends over the full KV), so the overflow imposes a per-token
PCIe read tax that collapses TGS for capacity-oversubscribed (small-D +
long-ctx + large-batch) configs. This corrects G4 insight C4's perverse
"smaller D is faster" incentive: smaller D is faster ONLY while KV fits in HBM.

Hardware values (grounded):
  HBM         141 GB/GPU                   H200 SXM
  Host-DRAM    64 GB/s, 2us, 256 GB/GPU    GPU<->CPU over PCIe Gen5 x16
                                           (64 GB/s per direction); 2 TB node
                                           DRAM / 8 GPUs = 256 GB/GPU
  SSD         7 GB/s, 100us, 4096 GB/GPU  NVMe Gen4 x4 (~unbounded at our scale)

Weight residency assumes FP8 (WEIGHT_DTYPE_FACTOR=0.5): standard for H200
serving of 671B/753B-class MoE models (bf16 does not fit a small D-pool, and
FP8 is the production norm). Activations and KV remain bf16 (trace DTYPE=2).

Conservative assumptions (documented):
  - No PCIe/fabric overlap; overflow read is added serially per token.
  - Full offloaded KV read each decode token (dense/MLA causal attention).
  - Weights are resident in HBM; if weights/tp_d alone > HBM, the config is
    REJECTED (cannot load the model on that few GPUs).
  - Scale-up LPDDR pool is GATED OFF in the current DSE (per design); only the
    PCIe host-DRAM/SSD cascade is modeled here.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdsplit_strategies import (memory_feasible, model_weights_gb, load_arch,
                                STRATEGIES)

HBM_GB = 141.0
WEIGHT_DTYPE_FACTOR = 0.5            # FP8 weights (bf16 * 0.5)

HOST_DRAM_BW_GBPS = 64.0             # PCIe Gen5 x16 GPU<->CPU
HOST_DRAM_LAT_US = 2.0
HOST_DRAM_CAP_GB = 256.0             # 2 TB node DRAM / 8 GPUs

SSD_BW_GBPS = 7.0                    # NVMe Gen4 x4
SSD_LAT_US = 100.0
SSD_CAP_GB = 4096.0                  # ~unbounded at our overflow scale


def _cascade_read_us(overflow_gb):
    """Time (us) to read `overflow_gb` over the host-DRAM -> SSD cascade."""
    if overflow_gb <= 0:
        return 0.0, "hbm"  # no overflow -> tax-free HBM residency
    host = min(overflow_gb, HOST_DRAM_CAP_GB)
    ssd = max(0.0, overflow_gb - HOST_DRAM_CAP_GB)
    t = 0.0
    tier = "hbm"  # no overflow
    if host > 0:
        t += host / HOST_DRAM_BW_GBPS * 1e6 + HOST_DRAM_LAT_US
        tier = "host_dram"
    if ssd > 0:
        if ssd > SSD_CAP_GB:
            return None, "reject"   # exceeds both pools -> admission reject
        t += ssd / SSD_BW_GBPS * 1e6 + SSD_LAT_US
        tier = "ssd"
    return t, tier


def per_gpu_residency(model, ctx, batch, tp_d):
    """Per-GPU (weights_gb, kv_gb, needs_gb, overflow_gb, weights_fit)."""
    arch = load_arch(model)
    weights_gb = model_weights_gb(model) * WEIGHT_DTYPE_FACTOR / tp_d
    kv_gb = arch["kv_per_token"] * ctx * batch / tp_d / 1e9
    needs = weights_gb + kv_gb
    overflow = max(0.0, needs - HBM_GB)
    weights_fit = weights_gb <= HBM_GB
    return weights_gb, kv_gb, needs, overflow, weights_fit


def memory_tax(model, ctx, batch, D, tp_d=None):
    """Memory-hierarchy tax for a (model, ctx, batch, D, tp_d) decode pool.

    Returns dict:
      weights_gb, kv_gb, needs_gb, overflow_gb, weights_fit, tier,
      decode_tax_per_token_us, decode_tax_total_us (x DECODE_TOKENS),
      ttft_tax_us (one-time overflow write during P->D KV migration),
      feasible (False if weights don't fit or both pools exhausted).
    DECODE_TOKENS matches the sweep runner (128).
    """
    if tp_d is None:
        tp_d = D
    DECODE_TOKENS = 128
    w, kv, needs, overflow, wfit = per_gpu_residency(model, ctx, batch, tp_d)
    if not wfit:
        return {"weights_gb": w, "kv_gb": kv, "needs_gb": needs,
                "overflow_gb": overflow, "weights_fit": False, "tier": "reject",
                "decode_tax_per_token_us": float("inf"),
                "decode_tax_total_us": float("inf"),
                "ttft_tax_us": float("inf"), "feasible": False}
    read_us, tier = _cascade_read_us(overflow)
    if read_us is None:
        return {"weights_gb": w, "kv_gb": kv, "needs_gb": needs,
                "overflow_gb": overflow, "weights_fit": True, "tier": "reject",
                "decode_tax_per_token_us": float("inf"),
                "decode_tax_total_us": float("inf"),
                "ttft_tax_us": float("inf"), "feasible": False}
    # TTFT: one-time overflow WRITE to host-DRAM/SSD during KV migration
    # (the overflow portion cannot be absorbed by HBM at fabric speed; it is
    # throttled by the PCIe write). Same cascade as the read.
    ttft_us, _ = _cascade_read_us(overflow)
    return {"weights_gb": w, "kv_gb": kv, "needs_gb": needs,
            "overflow_gb": overflow, "weights_fit": True, "tier": tier,
            "decode_tax_per_token_us": read_us,
            "decode_tax_total_us": read_us * DECODE_TOKENS,
            "ttft_tax_us": ttft_us if ttft_us else 0.0,
            "feasible": True}


if __name__ == "__main__":
    # Spot-check the tax across the D sweep for each model at 1m / b32.
    print(f"HBM={HBM_GB}GB host_dram={HOST_DRAM_BW_GBPS}GB/s/{HOST_DRAM_CAP_GB}GB "
          f"ssd={SSD_BW_GBPS}GB/s weight_factor=FP8({WEIGHT_DTYPE_FACTOR})")
    for model in ["deepseek-v3", "glm-5.2", "qwen3-235b"]:
        print(f"\n{model}  ctx=1m batch=32:")
        for D in [8, 16, 32, 64, 128]:
            s = STRATEGIES.get(f"pd_{128-D}_{D}") or {"tp_d": D}
            tp_d = s.get("tp_d", D) if isinstance(s, dict) else D
            t = memory_tax(model, 1048576, 32, D, tp_d)
            tag = t["tier"] if t["feasible"] else "REJECT"
            print(f"  D={D:>3} tp_d={tp_d:>3}: needs={t['needs_gb']:6.1f}GB "
                  f"overflow={t['overflow_gb']:6.1f}GB {tag:9s} "
                  f"tax/tok={t['decode_tax_per_token_us']:10.1f}us "
                  f"tax_total={t['decode_tax_total_us']:12.1f}us")
