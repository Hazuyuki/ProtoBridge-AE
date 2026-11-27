"""
Trace-to-ns3 converter: takes a trace JSON file and generates ns-3
simulation configuration. Supports three trace formats:

1. Analytical trace (from trace_capture.py):
   - Only collective ops (ALLREDUCE, ALLGATHER, etc.)
   - Compute phases estimated from model config
   - Source: "trace_capture"

2. SGLang trace (from sglang_trace_extractor.py):
   - All ops: collective, memory, compute
   - Real operator sequence from SGLang execution
   - Source: "sglang_trace_extractor"

3. LD_PRELOAD emulator trace (from cuda_emulator):
   - GPU_KERNEL ops with exact GEMM dimensions (m/n/k) in kernel_name
   - NCCL collective ops captured from NCCL API interception
   - Source: "emulator_ldpreload"

The converter maps ops to ns-3 WorkloadPhase objects:
  - Collective ops → communication phases
  - Memory ops → memory access phases (MEMORY_READ/WRITE)
  - Compute ops → compute phases (delay)

Usage:
    python3 trace_tools/trace_to_ns3.py \
        --trace configs/traces/llama-3-8b_sglang_trace.json \
        --hardware a800
"""

import argparse
import json
import os
import sys

COLLECTIVE_TYPE_MAP = {
    "ALLREDUCE": "allreduce",
    "ALL_REDUCE": "allreduce",
    "ALLGATHER": "allgather",
    "ALL_GATHER": "allgather",
    "REDUCESCATTER": "reducescatter",
    "REDUCE_SCATTER": "reducescatter",
    "ALLTOALL": "alltoall",
    "ALL_TO_ALL": "alltoall",
    "BROADCAST": "broadcast",
    "FUSED_ALLREDUCE_RMSNORM": "allreduce",
    "SEND": "p2p",
    "RECV": "p2p",
}

MEMORY_TYPE_MAP = {
    "KV_CACHE_WRITE": "memory_write",
    "KV_CACHE_READ": "memory_read",
    "TOKEN_POOL_WRITE": "memory_write",
}

TOPOLOGY_MAP = {
    "a800": "switched", "h100": "switched", "nvl72": "leafspine",
    "ascend-910b": "fullmesh", "ascend-ub-superpod": "2dfullmesh",
    "mi300x": "hypercube", "gaudi3": "fullmesh", "tpu-v4": "torus",
}

COMPUTE_PER_LAYER_US = {
    "decode": {4096: 50, 8192: 150},
    "prefill": {4096: 500, 8192: 1500},
}

# A800 bf16 TFLOPS for GEMM compute duration estimation
A800_BF16_TFLOPS = 312  # theoretical peak
A800_BF16_EFFECTIVE_TFLOPS = 156  # ~50% utilization for small GEMMs

# GEMM layer name mapping based on dimensions (m, n, k)
# Maps (k, n) → layer component name for common transformer architectures
GEMM_DIM_TO_LAYER = {
    # Attention projections: q_proj, k_proj, v_proj, o_proj
    # hidden_size × hidden_size → q/k/v_proj (or o_proj when transposed)
    # hidden_size × kv_dim → k/v_proj (GQA)
}


def parse_gemm_dims(kernel_name):
    """Parse m/n/k/dtype from emulator kernel_name.

    Two formats:
      (1) Synthetic cuBLAS kernel name with __dims suffix (current emulator):
          "ampere_bf16_s16816gemm_... __dims_m3072_n1024_k4096_dt3"
      (2) Legacy cublasGemmEx_m1024_n1_k1024_dtype14 (kept for old traces).
    """
    if not kernel_name:
        return None
    import re
    m = re.search(r"__dims_m(\d+)_n(\d+)_k(\d+)_dt(\d+)", kernel_name)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)))
    m = re.match(r"cublasGemmEx_m(\d+)_n(\d+)_k(\d+)_dtype(\d+)", kernel_name)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)))
    return None


# Hardware presets: (peak BF16 TFLOPS, effective compute fraction, HBM BW GB/s,
# NVLink per-GPU GB/s, NVLink links). Effective compute ~50-60% of peak for
# realistic GEMM utilization.
HARDWARE_PRESETS = {
    "a800": {"peak_tflops": 312,  "eff_frac": 0.50, "hbm_bw_gbps": 2000, "nvlink_gbps": 400, "nvlink_links": 8},
    "h200": {"peak_tflops": 989,  "eff_frac": 0.55, "hbm_bw_gbps": 4800, "nvlink_gbps": 900, "nvlink_links": 18},
    "h100": {"peak_tflops": 989,  "eff_frac": 0.55, "hbm_bw_gbps": 3350, "nvlink_gbps": 900, "nvlink_links": 18},
}

# cuBLAS / CUDA runtime dtype -> bytes per element
_DTYPE_BYTES = {0: 4, 1: 8, 2: 2, 3: 2, 14: 2, 4: 1, 5: 1, 6: 4, 7: 4}


def gemm_compute_duration_us(m, n, k, dtype=3, hardware="h200"):
    """Roofline compute duration for a GEMM.

    duration = max(flops / peak_flops, bytes_moved / peak_hbm_bw)
      flops       = 2*m*n*k
      bytes_moved = (m*k + k*n + m*n) * dtype_bytes   (A + B + C)
      peak_flops  = peak_tflops * eff_frac
      peak_hbm_bw = hbm_bw_gbps (GB/s)

    Large-k GEMMs (MLP FC1/FC2, attention projections) are compute-bound and hit
    the flops ceiling; tiny-k / logits / norm GEMMs are memory-bound and hit the
    BW ceiling. Roofline captures this automatically from the shapes.
    """
    db = _DTYPE_BYTES.get(dtype, 2)
    flops = 2 * m * n * k
    bytes_moved = (m * k + k * n + m * n) * db
    hw = HARDWARE_PRESETS.get(hardware, HARDWARE_PRESETS["a800"])
    peak_flops = hw["peak_tflops"] * 1e12 * hw["eff_frac"]      # FLOP/s
    peak_bw = hw["hbm_bw_gbps"] * 1e9                           # bytes/s
    t_compute_s = flops / peak_flops if peak_flops > 0 else float("inf")
    t_memory_s = bytes_moved / peak_bw if peak_bw > 0 else float("inf")
    duration_us = max(t_compute_s, t_memory_s) * 1e6
    return max(1, int(round(duration_us)))


def choose_algorithm(topology, data_size_bytes, num_gpus):
    if topology in ("switched", "leafspine"):
        if num_gpus > 4 and data_size_bytes > 2 * 1024 * 1024:
            return "sharp"
    return "ring"


def detect_trace_source(trace):
    """Detect whether trace is from trace_capture, sglang_trace_extractor, or emulator."""
    source = trace.get("metadata", {}).get("source", "")
    if source == "sglang_trace_extractor":
        return "sglang"
    if source == "emulator_ldpreload":
        return "emulator"
    # Check if operations have GPU_KERNEL op_type (emulator format)
    ops = trace.get("operations", [])
    if ops and ops[0].get("op_type") == "GPU_KERNEL":
        return "emulator"
    # Check if operations have "category" field (SGLang format)
    if ops and "category" in ops[0]:
        return "sglang"
    return "analytical"


def convert_sglang_trace(trace, hardware, topology, output_dir, algorithm, phase):
    """Convert SGLang trace (with collective, memory, compute ops) to ns-3 config."""
    meta = trace["metadata"]
    ops = trace["operations"]
    tp_size = meta.get("tp_size", 4)

    # Filter by phase if specified
    if phase:
        phase_ops = [op for op in ops if op.get("phase") == phase]
    else:
        phase_ops = ops

    if not phase_ops:
        print(f"No ops found for phase '{phase}'")
        sys.exit(1)

    # Convert each SGLang op to ns-3 WorkloadPhase
    workload_phases = []
    for op in phase_ops:
        category = op.get("category", "unknown")
        op_type = op.get("op_type", "")

        if category == "collective":
            collective = COLLECTIVE_TYPE_MAP.get(op_type, "allreduce")
            data_bytes = op.get("data_size_bytes", 0)
            algo = algorithm or choose_algorithm(
                topology, data_bytes, tp_size)
            phase_entry = {
                "is_compute": False,
                "is_memory": False,
                "collective": collective,
                "data_size": data_bytes,
                "algorithm": algo,
                "num_gpus": tp_size,
                "description": f"{collective}_{op.get('layer_name', '')}",
            }
            # P2P (PD-split KV transfer): compute peer global rank.
            # Symmetric PD-split assumed: P ranks 0..tp/2-1, D ranks tp/2..tp-1.
            # P rank i ↔ D rank i. Pool field ("P"/"D") distinguishes sides.
            # `rank` is the GLOBAL rank (merge stores global, not local).
            if collective == "p2p":
                pool = op.get("pool", "P")
                local_rank = op.get("rank", 0)
                half = tp_size // 2
                if pool == "P":
                    peer_global = half + local_rank
                else:  # "D" — global rank in [half, tp); peer is P rank (global - half)
                    peer_global = local_rank - half
                phase_entry["root_rank"] = peer_global
            workload_phases.append(phase_entry)

        elif category == "memory":
            mem_type = MEMORY_TYPE_MAP.get(op_type, "memory_write")
            data_bytes = op.get("data_size_bytes", 0)
            workload_phases.append({
                "is_compute": False,
                "is_memory": True,
                "memory_type": mem_type,
                "data_size": data_bytes,
                "layer_name": op.get("layer_name", ""),
                "description": f"{mem_type}_{op.get('layer_name', '')}",
            })

        elif category == "compute":
            data_bytes = op.get("data_size_bytes", 0)
            # For compute ops from SGLang hooks, we estimate duration
            # based on data size (rough: 1us per 256KB output)
            duration_us = max(10, data_bytes / (256 * 1024))
            workload_phases.append({
                "is_compute": True,
                "is_memory": False,
                "duration_us": int(duration_us),
                "description": f"compute_{op.get('layer_name', '')}",
            })
        else:
            # Unknown category — treat as compute with small delay
            workload_phases.append({
                "is_compute": True,
                "is_memory": False,
                "duration_us": 1,
                "description": f"unknown_{op_type}",
            })

    # Build config
    if topology is None:
        topology = TOPOLOGY_MAP.get(hardware, "switched")

    config = {
        "trace_source": os.path.basename(args.trace),
        "source": "sglang",
        "model_name": meta.get("model_name", ""),
        "phase": phase or "all",
        "hardware": hardware,
        "topology": topology,
        "num_gpus": tp_size,
        "batch_size": meta.get("batch_size", 1),
        "seq_len": meta.get("seq_len", 1),
        "workload_phases": workload_phases,
        "metadata": {
            "total_phases": len(workload_phases),
            "compute_phases": sum(1 for p in workload_phases if p["is_compute"]),
            "comm_phases": sum(1 for p in workload_phases
                              if not p["is_compute"] and not p["is_memory"]),
            "memory_phases": sum(1 for p in workload_phases if p.get("is_memory")),
            "total_comm_bytes": sum(
                p["data_size"] for p in workload_phases
                if not p["is_compute"] and not p.get("is_memory")),
            "total_memory_bytes": sum(
                p["data_size"] for p in workload_phases if p.get("is_memory")),
            "total_compute_us": sum(
                p.get("duration_us", 0) for p in workload_phases if p["is_compute"]),
        },
    }

    return config


def convert_emulator_trace(trace, hardware, topology, output_dir, algorithm, phase):
    """Convert LD_PRELOAD emulator trace to ns-3 config.

    Emulator trace has GPU_KERNEL ops with exact GEMM dimensions.
    Groups consecutive GEMMs per layer into compute phases with
    duration estimated from FLOPs. NCCL collective ops become
    communication phases.
    """
    meta = trace.get("metadata", {})
    ops = trace.get("operations", [])
    tp_size = meta.get("tp_size", 1)
    num_gpus = tp_size

    # Categorize ops
    gemm_ops = []
    runtime_ops = []
    collective_ops = []

    for op in ops:
        op_type = op.get("op_type", "")
        kernel_name = op.get("kernel_name", "")
        if op_type in ("ALL_REDUCE", "ALL_GATHER", "REDUCE_SCATTER",
                        "ALL_TO_ALL", "BROADCAST", "SEND", "RECV"):
            collective_ops.append(op)
        elif parse_gemm_dims(kernel_name) is not None:
            # GEMM op: carries __dims_m{n}_n{n}_k{k}_dt{dtype} suffix (emulator
            # trace_gemm_kernel) or legacy cublasGemmEx_m{n}_n{n}_k{k}_dtype{d}.
            gemm_ops.append(op)
        else:
            runtime_ops.append(op)

    workload_phases = []

    # Collective ops → communication phases
    for op in collective_ops:
        op_type = op.get("op_type", "")
        collective = COLLECTIVE_TYPE_MAP.get(op_type, "allreduce")
        data_bytes = op.get("data_size_bytes", 0)
        algo = algorithm or choose_algorithm(topology, data_bytes, num_gpus)
        phase_entry = {
            "is_compute": False,
            "is_memory": False,
            "collective": collective,
            "data_size": data_bytes,
            "algorithm": algo,
            "num_gpus": num_gpus,
            "description": f"{collective}_{op.get('layer_name', op_type)}",
        }
        # P2P (PD-split KV transfer): compute peer global rank.
        # Symmetric PD-split: P ranks 0..tp/2-1, D ranks tp/2..tp-1.
        # `rank` is GLOBAL (merge stores global, not local).
        if collective == "p2p":
            pool = op.get("pool", "P")
            local_rank = op.get("rank", 0)
            half = num_gpus // 2 if num_gpus >= 2 else 1
            if pool == "P":
                peer_global = half + local_rank
            else:  # "D" — global rank in [half, num_gpus); peer is P rank (global - half)
                peer_global = local_rank - half
            phase_entry["root_rank"] = peer_global
        workload_phases.append(phase_entry)

    # GEMM ops → compute phases with FLOPs-based duration
    # Group GEMMs by layer (7 per transformer layer: q/k/v/o + gate/up/down)
    # For tp=1, assign layer names sequentially
    n_layers = len(gemm_ops) // 7 if len(gemm_ops) % 7 == 0 else 0
    for i, op in enumerate(gemm_ops):
        dims = parse_gemm_dims(op["kernel_name"])
        if dims:
            m, n, k, dtype = dims
            duration_us = gemm_compute_duration_us(m, n, k, hardware)
        else:
            duration_us = max(1, op.get("data_size_bytes", 0) // (256 * 1024))

        layer_idx = i // 7 if n_layers > 0 else -1
        layer_name = f"layers.{layer_idx}" if layer_idx >= 0 else ""

        workload_phases.append({
            "is_compute": True,
            "is_memory": False,
            "duration_us": duration_us,
            "gemm_dims": f"{dims[0]}x{dims[1]}x{dims[2]}" if dims else "",
            "description": f"gemm_{op['kernel_name']}_{layer_name}",
        })

    # Runtime kernels → small compute phases
    for op in runtime_ops:
        data_bytes = op.get("data_size_bytes", 0)
        duration_us = max(1, data_bytes // (256 * 1024) if data_bytes else 1)
        workload_phases.append({
            "is_compute": True,
            "is_memory": False,
            "duration_us": duration_us,
            "description": f"runtime_{op['kernel_name']}",
        })

    if topology is None:
        topology = TOPOLOGY_MAP.get(hardware, "switched")

    config = {
        "trace_source": os.path.basename(args.trace),
        "source": "emulator",
        "model_name": meta.get("model", meta.get("model_name", "")),
        "phase": phase or "decode",
        "hardware": hardware,
        "topology": topology,
        "num_gpus": num_gpus,
        "batch_size": meta.get("batch_size", 1),
        "seq_len": meta.get("seq_len", 1),
        "workload_phases": workload_phases,
        "metadata": {
            "total_phases": len(workload_phases),
            "gemm_ops": len(gemm_ops),
            "runtime_ops": len(runtime_ops),
            "collective_ops": len(collective_ops),
            "total_comm_bytes": sum(
                p["data_size"] for p in workload_phases
                if not p["is_compute"] and not p.get("is_memory")),
            "total_compute_us": sum(
                p.get("duration_us", 0) for p in workload_phases if p["is_compute"]),
        },
    }

    return config
    """Convert analytical trace (from trace_capture.py) to ns-3 config."""
    meta = trace["metadata"]
    ops = trace["operations"]
    tp_size = meta["tp_size"]
    num_layers = meta["num_layers"]
    hidden_size = meta["hidden_size"]
    batch = meta["batch_size"]
    num_kv_heads = meta.get("num_kv_heads", tp_size)
    head_dim = meta.get("head_dim", 128)

    phase_ops = [op for op in ops if op["phase"] == phase]
    if not phase_ops:
        print(f"No ops found for phase '{phase}'")
        sys.exit(1)

    compute_us = COMPUTE_PER_LAYER_US.get(phase, {}).get(hidden_size, 100)
    step_size = meta.get("ops_per_decode_step", 0) if phase == "decode" \
        else meta.get("ops_per_prefill_step", 0)
    step_ops = phase_ops[:step_size] if step_size else phase_ops

    # KV cache size per layer for decode: batch * kv_heads * head_dim * 2 (K+V)
    kv_bytes = batch * num_kv_heads * head_dim * 2 if phase == "decode" else 0

    workload_phases = []
    current_layer = None

    for op in step_ops:
        layer = op["layer_name"]
        collective = COLLECTIVE_TYPE_MAP.get(op["op_type"], "allreduce")
        data_bytes = op["data_size_bytes"]
        algo = algorithm or choose_algorithm(topology, data_bytes, tp_size)

        if layer != current_layer:
            if current_layer is not None:
                # End previous layer: compute + KV cache write
                workload_phases.append({
                    "is_compute": True, "is_memory": False,
                    "duration_us": compute_us,
                    "description": f"compute_{current_layer}",
                })
                if kv_bytes > 0:
                    workload_phases.append({
                        "is_compute": False, "is_memory": True,
                        "memory_type": "memory_write",
                        "data_size": kv_bytes,
                        "layer_name": current_layer,
                        "description": f"memory_write_{current_layer}",
                    })
            current_layer = layer

        workload_phases.append({
            "is_compute": False, "is_memory": False,
            "collective": collective,
            "data_size": data_bytes,
            "algorithm": algo,
            "num_gpus": tp_size,
            "description": f"{collective}_{layer}",
        })

    if current_layer is not None:
        workload_phases.append({
            "is_compute": True, "is_memory": False,
            "duration_us": compute_us,
            "description": f"compute_{current_layer}",
        })
        if kv_bytes > 0:
            workload_phases.append({
                "is_compute": False, "is_memory": True,
                "memory_type": "memory_write",
                "data_size": kv_bytes,
                "layer_name": current_layer,
                "description": f"memory_write_{current_layer}",
            })

    if topology is None:
        topology = TOPOLOGY_MAP.get(hardware, "switched")

    config = {
        "trace_source": os.path.basename(args.trace),
        "source": "analytical",
        "model_name": meta["model_name"],
        "phase": phase,
        "hardware": hardware,
        "topology": topology,
        "num_gpus": tp_size,
        "batch_size": batch,
        "seq_len": meta["seq_len"] if phase == "prefill" else 1,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "workload_phases": workload_phases,
        "metadata": {
            "total_phases": len(workload_phases),
            "compute_phases": sum(1 for p in workload_phases if p["is_compute"]),
            "comm_phases": sum(1 for p in workload_phases
                              if not p["is_compute"] and not p.get("is_memory")),
            "memory_phases": sum(1 for p in workload_phases if p.get("is_memory")),
            "total_comm_bytes": sum(
                p["data_size"] for p in workload_phases
                if not p["is_compute"] and not p.get("is_memory")),
            "total_memory_bytes": sum(
                p["data_size"] for p in workload_phases if p.get("is_memory")),
            "total_compute_us": sum(
                p.get("duration_us", 0) for p in workload_phases if p["is_compute"]),
        },
    }

    return config


def save_config(config, output_dir, tp_size, phase, hardware, algorithm, model_name):
    """Save ns-3 config to JSON file."""
    os.makedirs(output_dir, exist_ok=True)
    model_tag = model_name.split("/")[-1].lower()
    algo_tag = algorithm or "auto"
    source_tag = config.get("source", "analytical")
    config_file = os.path.join(
        output_dir,
        f"{model_tag}_tp{tp_size}_{phase}_{hardware}_{algo_tag}_{source_tag}_ns3.json"
    )
    with open(config_file, "w") as f:
        json.dump(config, f, indent=2)

    commands = []
    for p in config["workload_phases"]:
        if not p["is_compute"]:
            if p.get("is_memory"):
                commands.append(
                    f"# Memory: {p['memory_type']} {p['data_size']}B {p['layer_name']}")
            else:
                commands.append(
                    f"python3 src/gpu-cluster/tools/simulate.py"
                    f" --hardware {hardware}"
                    f" --topology {config['topology']}"
                    f" --collective {p['collective']}"
                    f" --dataSize {p['data_size']}"
                    f" --numGpus {p['num_gpus']}"
                    f" --algorithm {p['algorithm']}"
                )

    print(f"Config saved to: {config_file}")
    metadata = config.get("metadata", {})
    phases = config.get("workload_phases", [])
    print(f"  Total phases: {metadata.get('total_phases', len(phases))}")
    print(f"  Compute: {metadata.get('compute_phases', metadata.get('gemm_ops', 0) + metadata.get('runtime_ops', 0))}")
    print(f"  Comm: {metadata.get('comm_phases', metadata.get('collective_ops', 0))}")
    print(f"  Memory: {metadata.get('memory_phases', 0)}")
    comm_bytes = metadata.get('total_comm_bytes', 0)
    print(f"  Comm volume: {comm_bytes/1e6:.1f} MB")
    mem_bytes = metadata.get('total_memory_bytes', 0)
    print(f"  Memory volume: {mem_bytes/1e6:.1f} MB")
    print(f"  Compute time: {metadata.get('total_compute_us', 0):.0f} us")
    print()
    print("Commands (first 10):")
    for cmd in commands[:10]:
        print(f"  {cmd}")

    return config_file


args = None  # Global for config file naming convenience

def main():
    global args
    parser = argparse.ArgumentParser(
        description="Convert trace JSON to ns-3 simulation config")
    parser.add_argument("--trace", required=True)
    parser.add_argument("--hardware", default="h200")
    parser.add_argument("--topology", default=None)
    parser.add_argument("--algorithm", default=None,
                        choices=["ring", "sharp", "auto"])
    parser.add_argument("--phase", default="decode",
                        choices=["prefill", "decode", "all"])
    parser.add_argument("--output-dir",
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             "..", "configs", "traces"))
    parser.add_argument("--kvRemotePct", type=float, default=-1,
                        help="Override %% of KV in remote memory (0-100). "
                             "-1 = use the ratio recorded in the trace. "
                             "Scales memory_read phases tagged as KV transfers.")
    args = parser.parse_args()

    with open(args.trace) as f:
        trace = json.load(f)

    # Phase A.3: override KV remote percentage at conversion time. Scales
    # memory_read phases whose name contains 'kv_transfer' or 'kv_update'
    # (the PD-split KV transfer phases) by kvRemotePct/100.
    if args.kvRemotePct >= 0:
        pct = max(0.0, min(100.0, args.kvRemotePct))
        for ph in trace.get("phases", []):
            if ph.get("type") == "memory_read" and (
                "kv_transfer" in ph.get("name", "") or "kv_update" in ph.get("name", "")
            ):
                ph["data_size"] = int(ph["data_size"] * pct / 100)
        trace["kv_remote_pct"] = pct
        print(f"  override kvRemotePct={pct:.0f}%")

    source = detect_trace_source(trace)
    phase = args.phase if args.phase != "all" else None

    if source == "sglang":
        config = convert_sglang_trace(
            trace, args.hardware, args.topology,
            args.output_dir, args.algorithm, phase)
    elif source == "emulator":
        config = convert_emulator_trace(
            trace, args.hardware, args.topology,
            args.output_dir, args.algorithm, phase)
    else:
        config = convert_analytical_trace(
            trace, args.hardware, args.topology,
            args.output_dir, args.algorithm, phase or "decode")

    save_config(config, args.output_dir,
                config.get("num_gpus", 4),
                phase or "all",
                args.hardware, args.algorithm,
                config.get("model_name", "unknown"))


if __name__ == "__main__":
    main()