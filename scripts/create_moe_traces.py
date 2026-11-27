#!/usr/bin/env python3
"""
Generate MoE workload traces for AlltoAll dispatch+combine (AC-9, task31).

Creates traces for DeepSeek-V3-style large EP MoE:
- 256 experts, top-8 routing (each token sent to 8 of 256 experts)
- AlltoAll dispatch: send tokens to target expert GPUs
- Expert computation: each expert processes received tokens
- AlltoAll combine: return processed tokens to original GPU

Also creates smaller MoE traces for testing:
- 64 experts, top-4 routing (8 GPUs, 8 experts per GPU)

Output format matches existing ns-3 trace format.
"""

import json
import os
import sys
import math

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRACE_DIR = os.path.join(REPO_ROOT, "src/gpu-cluster/configs/traces")


def make_moe_trace(num_gpus, num_experts, top_k, hidden_dim, num_layers,
                   batch_size, seq_len, dtype_bytes=2, trace_name=None):
    """Generate a MoE workload trace with AlltoAll dispatch+combine phases.

    Parameters:
    - num_gpus: number of GPUs
    - num_experts: total number of MoE experts
    - top_k: number of experts each token is routed to
    - hidden_dim: model hidden dimension
    - num_layers: number of MoE layers
    - batch_size: inference batch size
    - seq_len: sequence length
    - dtype_bytes: bytes per element (bfloat16=2)
    """
    experts_per_gpu = num_experts // num_gpus
    tokens_per_gpu = batch_size * seq_len // num_gpus

    # AlltoAll dispatch data size:
    # Each GPU sends top_k fractions of its tokens to other GPUs
    # Data per token: hidden_dim * dtype_bytes
    # Dispatch sends: tokens_per_gpu * top_k * hidden_dim * dtype_bytes / num_gpus
    # But more accurately: alltoall size = (tokens_per_gpu * top_k * hidden_dim * dtype_bytes)
    # Each GPU receives (tokens_per_gpu * top_k / num_gpus) * hidden_dim * dtype_bytes
    # from each other GPU, total received = tokens_per_gpu * top_k * hidden_dim * dtype_bytes
    # The alltoall data size per GPU is: tokens_per_gpu * top_k * hidden_dim * dtype_bytes
    alltoall_dispatch_bytes = tokens_per_gpu * top_k * hidden_dim * dtype_bytes
    alltoall_combine_bytes = alltoall_dispatch_bytes  # symmetric

    # Expert computation: each expert processes tokens_per_gpu * top_k / num_gpus tokens
    # Expert compute time: proportional to (tokens / expert) * hidden_dim
    expert_tokens = tokens_per_gpu * top_k // num_gpus
    expert_compute_us = 5 + expert_tokens * hidden_dim * dtype_bytes / 1000  # rough estimate

    # Attention compute (before MoE): small
    attn_compute_us = 10
    attn_allreduce_bytes = hidden_dim * dtype_bytes * seq_len * batch_size // num_gpus

    phases = []

    for layer_idx in range(num_layers):
        # Attention sub-layer
        phases.append({
            "is_compute": True,
            "is_memory": False,
            "duration_us": attn_compute_us,
            "description": f"compute_layers.{layer_idx}.attn"
        })

        if num_gpus > 1:
            phases.append({
                "is_compute": False,
                "is_memory": False,
                "collective": "allreduce",
                "data_size": attn_allreduce_bytes,
                "algorithm": "ring",
                "num_gpus": num_gpus,
                "description": f"allreduce_layers.{layer_idx}.attn"
            })

        # MoE sub-layer: AlltoAll dispatch
        phases.append({
            "is_compute": True,
            "is_memory": False,
            "duration_us": 2,  # token routing computation (gate+top-k selection)
            "description": f"compute_layers.{layer_idx}.moe_router"
        })

        # AlltoAll dispatch: send tokens to target expert GPUs
        phases.append({
            "is_compute": False,
            "is_memory": False,
            "collective": "alltoall",
            "data_size": alltoall_dispatch_bytes,
            "algorithm": "ring",
            "num_gpus": num_gpus,
            "description": f"alltoall_dispatch_layers.{layer_idx}.moe"
        })

        # Expert computation: each GPU processes its assigned experts
        phases.append({
            "is_compute": True,
            "is_memory": False,
            "duration_us": expert_compute_us,
            "description": f"compute_layers.{layer_idx}.moe_experts"
        })

        # AlltoAll combine: return processed tokens to original GPUs
        phases.append({
            "is_compute": False,
            "is_memory": False,
            "collective": "alltoall",
            "data_size": alltoall_combine_bytes,
            "algorithm": "ring",
            "num_gpus": num_gpus,
            "description": f"alltoall_combine_layers.{layer_idx}.moe"
        })

        # KV cache memory write (decode phase)
        phases.append({
            "is_compute": False,
            "is_memory": True,
            "memory_type": "memory_write",
            "data_size": hidden_dim * dtype_bytes * seq_len // num_gpus,
            "layer_name": f"layer_{layer_idx}",
            "description": f"memory_write_layer_{layer_idx}"
        })

    trace = {
        "trace_source": trace_name or f"moe_ep{num_experts}_top{top_k}_ngpu{num_gpus}",
        "source": "synthetic",
        "model_name": f"MoE-EP{num_experts}-Top{top_k}",
        "phase": "decode",
        "hardware": "generic",
        "topology": "switched",
        "num_gpus": num_gpus,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "metadata": {
            "num_experts": num_experts,
            "experts_per_gpu": experts_per_gpu,
            "top_k": top_k,
            "hidden_dim": hidden_dim,
            "num_moe_layers": num_layers,
            "alltoall_dispatch_bytes": alltoall_dispatch_bytes,
            "alltoall_combine_bytes": alltoall_combine_bytes,
            "alltoall_dispatch_mb": alltoall_dispatch_bytes / (1 << 20),
            "dtype": "bfloat16",
            "generation_type": "synthetic_moe_trace",
        },
        "workload_phases": phases,
    }

    return trace


def main():
    os.makedirs(TRACE_DIR, exist_ok=True)

    traces = []

    # Trace 1: DeepSeek-V3-style 256-expert, top-8, 72 GPUs
    # 256 experts / 72 GPUs ≈ 3.5 experts per GPU (use 4 per GPU = 288 experts total)
    # Actually, DeepSeek-V3 uses 256 experts with 8-GPU groups.
    # For 72 GPUs: each GPU hosts 256/8=32 experts, with 8 GPUs per node
    # We use 8 GPUs for a manageable test trace
    t1 = make_moe_trace(
        num_gpus=8,
        num_experts=64,
        top_k=4,
        hidden_dim=7168,  # DeepSeek-V3 hidden dim
        num_layers=2,  # 2 MoE layers for trace brevity
        batch_size=1,
        seq_len=4096,
        trace_name="moe_64experts_top4_8gpu",
    )
    traces.append(("moe_64experts_top4_8gpu_ns3.json", t1))

    # Trace 2: DeepSeek-V3-style 256-expert, top-8, 8 GPUs
    # 256 experts, top-8 routing, 8 GPUs (32 experts per GPU)
    t2 = make_moe_trace(
        num_gpus=8,
        num_experts=256,
        top_k=8,
        hidden_dim=7168,
        num_layers=2,
        batch_size=1,
        seq_len=4096,
        trace_name="moe_256experts_top8_8gpu",
    )
    traces.append(("moe_256experts_top8_8gpu_ns3.json", t2))

    # Trace 3: Large scale 72-GPU MoE (for topology search simulations)
    # 256 experts, top-8, 72 GPUs
    t3 = make_moe_trace(
        num_gpus=72,
        num_experts=256,
        top_k=8,
        hidden_dim=7168,
        num_layers=1,  # single layer for faster simulation
        batch_size=1,
        seq_len=4096,
        trace_name="moe_256experts_top8_72gpu",
    )
    traces.append(("moe_256experts_top8_72gpu_ns3.json", t3))

    # Trace 4: MoE with KV cache disaggregation (remoteFrac=0.5)
    # Same as Trace 1 but with explicit remote memory reads
    t4 = make_moe_trace(
        num_gpus=8,
        num_experts=64,
        top_k=4,
        hidden_dim=7168,
        num_layers=2,
        batch_size=1,
        seq_len=4096,
        trace_name="moe_64experts_top4_8gpu_kvdisagg",
    )
    # Add memory read phases (remote KV cache)
    for i in range(len(t4["workload_phases"])):
        if t4["workload_phases"][i].get("memory_type") == "memory_write":
            # After each write, add a remote read
            t4["workload_phases"].insert(i + 1, {
                "is_compute": False,
                "is_memory": True,
                "memory_type": "memory_read",
                "data_size": t4["workload_phases"][i]["data_size"],
                "layer_name": t4["workload_phases"][i]["layer_name"],
                "remote_fraction": 0.5,
                "description": f"memory_read_remote_{t4['workload_phases'][i]['layer_name']}"
            })
            break  # only modify first occurrence for simplicity

    t4["metadata"]["remote_fraction"] = 0.5
    traces.append(("moe_64experts_top4_8gpu_kvdisagg_ns3.json", t4))

    # Write all traces
    for filename, trace in traces:
        path = os.path.join(TRACE_DIR, filename)
        with open(path, "w") as f:
            json.dump(trace, f, indent=2)
        print(f"Written: {path}")
        print(f"  Model: {trace['model_name']}, GPUs: {trace['num_gpus']}")
        print(f"  Experts: {trace['metadata']['num_experts']}, "
              f"Top-k: {trace['metadata']['top_k']}, "
              f"Experts/GPU: {trace['metadata']['experts_per_gpu']}")
        print(f"  AlltoAll dispatch: {trace['metadata']['alltoall_dispatch_mb']:.2f} MB")
        print(f"  Num phases: {len(trace['workload_phases'])}")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())