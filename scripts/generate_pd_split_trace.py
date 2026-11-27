#!/usr/bin/env python3
"""
Generate realistic PD-split serving trace for ns-3 simulation.

Grounded in Llama-70B model parameters from sglang KV cache layout:
  bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * dtype_size
  With TP=8: bytes_per_token_per_gpu = bytes_per_token / TP

PD-split serving traffic patterns:
1. Per-decode-step: AllReduce (weight sync) + tiny KV update (~40 KB)
2. New request arrival: full KV cache transfer from prefill to decode GPU
3. Context extension: partial KV transfer for extended prefix

The trace specifies:
- Collective operations (AllReduce per decode step)
- Memory operations (KV transfer per new request / context extension)
- Timing (decode step interval, request arrival interval)
"""

import argparse
import json
import math
import os

# ============================================================
# Model parameters (Llama-3.1-70B)
# ============================================================
NUM_LAYERS = 80
NUM_KV_HEADS = 8      # GQA: 64 query heads, 8 KV heads
HEAD_DIM = 128
DTYPE_SIZE = 2         # fp16
TP_SIZE = 8            # tensor parallelism

BYTES_PER_TOKEN = 2 * NUM_LAYERS * NUM_KV_HEADS * HEAD_DIM * DTYPE_SIZE
BYTES_PER_TOKEN_PER_GPU = BYTES_PER_TOKEN // TP_SIZE  # 40960 = 40 KB

# ============================================================
# Serving parameters
# ============================================================
DECODE_STEP_INTERVAL_US = 50     # decode step takes ~50 µs per token
ALLREDUCE_SIZE_MB = 1            # small AllReduce for weight sync per decode step
KV_UPDATE_SIZE = BYTES_PER_TOKEN_PER_GPU * 1  # 1 new token per decode step = 40 KB

# Prefill KV transfer sizes for different context lengths
CONTEXT_CONFIGS = {
    "4k":   {"tokens": 4096,    "kv_per_gpu_mb": BYTES_PER_TOKEN_PER_GPU * 4096 / 1024 / 1024},
    "32k":  {"tokens": 32768,   "kv_per_gpu_mb": BYTES_PER_TOKEN_PER_GPU * 32768 / 1024 / 1024},
    "128k": {"tokens": 131072,  "kv_per_gpu_mb": BYTES_PER_TOKEN_PER_GPU * 131072 / 1024 / 1024},
    "1m":   {"tokens": 1048576, "kv_per_gpu_mb": BYTES_PER_TOKEN_PER_GPU * 1048576 / 1024 / 1024},
}

RESULTS_DIR = "configs/traces"
os.makedirs(RESULTS_DIR, exist_ok=True)


def generate_pd_split_trace(ctx_name, num_decode_steps=200, request_arrival_interval_steps=20,
                            kv_remote_pct=100):
    """
    Generate a trace for PD-split serving with concurrent KV transfers + decode AllReduce.

    The trace models a decode cluster where:
    - Every decode step: AllReduce (weight sync, small) + tiny KV update
    - Every request_arrival_interval_steps: a new request's full KV arrives from prefill

    kv_remote_pct: percentage of KV cache resident in remote (prefill) memory.
        100 = full KV transfer (classic PD-split). 0 = no KV transfer (no PD-split).
        25/50/75 = partial disaggregation.

    This is the realistic concurrent traffic pattern.
    """
    ctx = CONTEXT_CONFIGS[ctx_name]
    kv_per_gpu_bytes = int(BYTES_PER_TOKEN_PER_GPU * ctx["tokens"])
    # Scale KV transfer by remote percentage. Per-step KV update is NOT scaled
    # (it is the decode-side increment, always local).
    kv_transfer_bytes = int(kv_per_gpu_bytes * kv_remote_pct / 100)

    phases = []
    cumulative_time_us = 0

    for step in range(num_decode_steps):
        # Every decode step: AllReduce for weight sync
        ar_size = ALLREDUCE_SIZE_MB * 1024 * 1024  # bytes
        phases.append({
            "name": f"decode_step_{step}_allreduce",
            "type": "allreduce",
            "data_size": ar_size,
            "start_time_us": cumulative_time_us,
        })

        # Per-step KV update (negligible)
        phases.append({
            "name": f"decode_step_{step}_kv_update",
            "type": "memory_read",
            "data_size": KV_UPDATE_SIZE,
            "start_time_us": cumulative_time_us,
        })

        # New request arrival: full KV cache transfer from prefill
        if step % request_arrival_interval_steps == 0 and step > 0:
            if kv_transfer_bytes > 0:
                # KV transfer is chunked during prefill, not a single burst
                # In reality: prefill generates ~1K tokens per step, sending KV incrementally
                # For trace: we model the total KV arriving at once (worst case for contention)
                phases.append({
                    "name": f"new_request_kv_transfer_step_{step}",
                    "type": "memory_read",
                    "data_size": kv_transfer_bytes,
                    "start_time_us": cumulative_time_us,
                })

        cumulative_time_us += DECODE_STEP_INTERVAL_US

    trace = {
        "model": "Llama-3.1-70B",
        "context_length": ctx["tokens"],
        "context_name": ctx_name,
        "tp_size": TP_SIZE,
        "bytes_per_token_per_gpu": BYTES_PER_TOKEN_PER_GPU,
        "kv_per_gpu_bytes": kv_per_gpu_bytes,
        "kv_per_gpu_mb": ctx["kv_per_gpu_mb"],
        "kv_remote_pct": kv_remote_pct,
        "kv_transfer_bytes": kv_transfer_bytes,
        "num_decode_steps": num_decode_steps,
        "decode_step_interval_us": DECODE_STEP_INTERVAL_US,
        "allreduce_size_per_step_mb": ALLREDUCE_SIZE_MB,
        "kv_update_per_step_kb": KV_UPDATE_SIZE / 1024,
        "request_arrival_interval_steps": request_arrival_interval_steps,
        "description": f"PD-split decode serving: {ctx_name} context, AllReduce every {DECODE_STEP_INTERVAL_US}µs, "
                       f"new request KV ({ctx['kv_per_gpu_mb']:.0f} MB) every {request_arrival_interval_steps} steps",
        "phases": phases,
    }

    suffix = f"_pct{kv_remote_pct}" if kv_remote_pct != 100 else ""
    fname = f"pd_split_llama70b_{ctx_name}_ar{suffix}.json"
    fpath = os.path.join(RESULTS_DIR, fname)
    with open(fpath, "w") as f:
        json.dump(trace, f, indent=2)
    print(f"Generated {fname}: {len(phases)} phases, KV={ctx['kv_per_gpu_mb']:.0f} MB/GPU")
    return fpath


def generate_concurrent_sweep_trace():
    """
    Generate traces for concurrent request scaling: B requests arriving simultaneously.
    This models the worst contention case: multiple KV transfers + AllReduce at same time.
    """
    ctx_name = "4k"  # Use 4K context for concurrent sweep (smaller, more realistic)
    ctx = CONTEXT_CONFIGS[ctx_name]
    kv_per_gpu_bytes = int(BYTES_PER_TOKEN_PER_GPU * ctx["tokens"])

    for B in [1, 2, 4, 8]:
        phases = []
        cumulative_time_us = 0

        # B concurrent KV transfers arriving at t=0
        for req_idx in range(B):
            phases.append({
                "name": f"kv_transfer_request_{req_idx}",
                "type": "memory_read",
                "data_size": kv_per_gpu_bytes,
                "start_time_us": 0,  # all arrive simultaneously
            })

        # AllReduce starting at t=0 (concurrent with KV transfers)
        ar_size = 256 * 1024 * 1024  # 256 MB AllReduce
        phases.append({
            "name": "allreduce_256mb",
            "type": "allreduce",
            "data_size": ar_size,
            "start_time_us": 0,
        })

        trace = {
            "model": "Llama-3.1-70B",
            "context_length": ctx["tokens"],
            "context_name": ctx_name,
            "tp_size": TP_SIZE,
            "bytes_per_token_per_gpu": BYTES_PER_TOKEN_PER_GPU,
            "kv_per_gpu_bytes": kv_per_gpu_bytes,
            "kv_per_gpu_mb": ctx["kv_per_gpu_mb"],
            "concurrent_requests": B,
            "description": f"Concurrent B={B} KV transfers + 256MB AllReduce",
            "phases": phases,
        }

        fname = f"pd_split_llama70b_concurrent_B{B}.json"
        fpath = os.path.join(RESULTS_DIR, fname)
        with open(fpath, "w") as f:
            json.dump(trace, f, indent=2)
        print(f"Generated {fname}: B={B}, KV={ctx['kv_per_gpu_mb']:.0f} MB/GPU × {B} requests")


def main():
    parser = argparse.ArgumentParser(description="Generate PD-split serving traces")
    parser.add_argument("--kvRemotePct", type=int, default=100,
                        help="%% of KV cache in remote memory (0-100, default 100=full PD-split)")
    args = parser.parse_args()
    kv_remote_pct = max(0, min(100, args.kvRemotePct))

    print("=" * 70)
    print("Generating Realistic PD-Split Memory Traces")
    print("=" * 70)
    print(f"\nModel: Llama-3.1-70B")
    print(f"  bytes_per_token = {BYTES_PER_TOKEN} ({BYTES_PER_TOKEN/1024:.0f} KB)")
    print(f"  bytes_per_token_per_gpu (TP={TP_SIZE}) = {BYTES_PER_TOKEN_PER_GPU} ({BYTES_PER_TOKEN_PER_GPU/1024:.0f} KB)")
    print(f"  kv_remote_pct = {kv_remote_pct}")

    # Single-context traces
    for ctx_name in ["4k", "32k", "128k"]:
        generate_pd_split_trace(ctx_name, num_decode_steps=200,
                                request_arrival_interval_steps=20,
                                kv_remote_pct=kv_remote_pct)

    # 1M context (very large, only 10 steps to keep sim manageable)
    generate_pd_split_trace("1m", num_decode_steps=10, request_arrival_interval_steps=5,
                            kv_remote_pct=kv_remote_pct)

    # Concurrent scaling sweep (only for 100% — partial disaggregation scaling is
    # covered by the single-context sweep above)
    if kv_remote_pct == 100:
        generate_concurrent_sweep_trace()


if __name__ == "__main__":
    main()