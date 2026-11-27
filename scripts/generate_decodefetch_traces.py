#!/usr/bin/env python3
"""R-Pool-11: per-decode-token HBM-overflow pool-fetch traces.

The b512@n46 TGS capacity win (R-Pool-10) was an ANALYTICAL extrapolation:
the per-token decode overflow read time was computed by the formula
`kv_read*D/pool_bw` (apply_pool_overflow_tax.py:223), validated only on the
one-time kvload (= bytes/pool_bw). This generator emits the SAME transfer as
an ns-3 `is_memory` phase so the runner can MEASURE it directly -- turning the
TGS win from "analytical" into "ns-3-verified".

Trace semantics (mirror generate_pool_traces.build_kvload, which was
validated byte-for-byte against bytes/pool_bw):
  data_size = kv_ov_per_gpu * sparse_read_frac * D * 1e9   (BYTES, aggregate)
The sim divides by N=D -> per-D-GPU shard = kv_ov*sparse_frac (the per-GPU
per-token read). remoteMemFraction=1.0 -> the whole shard crosses to the pool.
serDelayNs = max(perGpuTimeNs=data/900, perNodeTimeNs=data/(nodes*media)) +
            rtt(1us link + media first-word)
which is byte-identical to the analytical pool_bw cap PLUS a per-phase latency
floor the formula omits. The runner runs ONE phase (traceIterations=1) and
multiplies by DECODE_TOKENS=128 (matching G4's D_one*scale decode convention),
so the per-token latency floor is paid per-token (realistic: each decode
token's attention triggers a fresh sparse KV fetch).

kv_ov scales with batch (kv_gb = kv_per_token*ctx*batch/tp_d in
memory_hierarchy.per_gpu_residency), so the trace is batch-dependent.
Only emitted for pdsplit strats (P!=D) with kv_ov>0 (the kv-pool configs the
analytical tax already gates). Expert-weight overflow is folded in as a
second phase when w_ov>0 (small tp_d; for the headline glm tp_d=24, w_ov=0).
"""
import os, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{REPO}/scripts")
from generate_pdsplit_longctx_traces import write_trace
from pdsplit_strategies import STRATEGIES, load_arch
from memory_hierarchy import per_gpu_residency
from apply_pool_overflow_tax import sparse_read_fraction, expert_read_fraction

OUT_DIR = f"{REPO}/configs/ns3_configs/pool_dse"
CONTEXTS = {"128k": 131072, "1m": 1048576}
DECODE_TOKENS = 128


def _phase(coll, size, mem_type):
    return {"is_compute": "false", "is_memory": "true",
            "collective": coll, "data_size": int(max(1, size)),
            "memory_type": mem_type}


def build_decodefetch(model, arch, ctx_name, batch, strat):
    """Per-decode-token overflow pool-read trace. Returns (trace, meta) or
    (None, reason). data_size is the AGGREGATE per-token read across D GPUs
    (bytes); sim /N=D -> per-GPU shard."""
    s = STRATEGIES[strat]
    D, tp_d = s["D"], s.get("tp_d", s["D"])
    w, kv, needs, overflow, wfit = per_gpu_residency(model, CONTEXTS[ctx_name],
                                                      batch, tp_d)
    if overflow <= 0:
        return None, {"reason": "no HBM overflow (kv fits HBM) -> tax=0, no fetch"}
    kv_frac = sparse_read_fraction(model, CONTEXTS[ctx_name])
    exp_frac = expert_read_fraction(model)
    # weights fill HBM first; KV overflows next (mirror overflow_tax split)
    w_hbm = min(w, 141.0)
    kv_hbm = min(kv, 141.0 - w_hbm)
    w_ov = w - w_hbm
    kv_ov = kv - kv_hbm
    phases = []
    if kv_ov > 0 and kv_frac > 0:
        # per-GPU KV read * D = aggregate; sparse_frac reduces bytes read/token
        sz = kv_ov * kv_frac * D * 1e9
        phases.append(_phase("memory", sz, "kv"))
    if w_ov > 0 and exp_frac > 0:
        sz = w_ov * exp_frac * D * 1e9
        phases.append(_phase("memory", sz, "experts"))
    if not phases:
        return None, {"reason": "overflow>0 but no readable fraction (kv_frac=exp_frac=0)"}
    trace = {
        "model_name": model,
        "phase": f"pool_dse_decodefetch_{strat}_{ctx_name}_b{batch}",
        "description": (f"R-Pool-11 per-decode-token overflow pool-fetch {strat} "
                        f"{model} {ctx_name} b{batch}; D={D} tp_d={tp_d}; "
                        f"kv_ov={kv_ov:.2f}GB w_ov={w_ov:.2f}GB kv_frac={kv_frac:.4f} "
                        f"exp_frac={exp_frac:.4f}; data_size=per-token aggregate, "
                        f"sim /N=D -> per-GPU shard; runner x{DECODE_TOKENS}"),
        "workload_phases": phases,
    }
    return trace, {"kv_ov": kv_ov, "w_ov": w_ov, "kv_frac": kv_frac,
                   "exp_frac": exp_frac, "D": D, "tp_d": tp_d, "overflow": overflow}


def generate_traces():
    os.makedirs(OUT_DIR, exist_ok=True)
    n_emit, n_skip = 0, 0
    for model in ["deepseek-v3", "glm-5.2", "qwen3-235b"]:
        arch = load_arch(model)
        for ctx in CONTEXTS:
            for batch in [1, 8, 32, 64, 128, 256, 512]:
                for strat, s in STRATEGIES.items():
                    if s["P"] == s["D"]:
                        continue                # pdsplit only (kv-pool gated)
                    tr, meta = build_decodefetch(model, arch, ctx, batch, strat)
                    if tr is None:
                        n_skip += 1
                        continue
                    fn = f"{model}_{ctx}_b{batch}_{strat}_decodefetch.json"
                    write_trace(os.path.join(OUT_DIR, fn), tr)
                    n_emit += 1
    print(f"Generated {n_emit} decodefetch traces ({n_skip} skipped: no overflow) -> {OUT_DIR}")


if __name__ == "__main__":
    generate_traces()
