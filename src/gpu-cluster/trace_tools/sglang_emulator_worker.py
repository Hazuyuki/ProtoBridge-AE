"""
SGLang Emulator Worker - generates metadata trace from model config.

Synthesizes GEMM and collective operation traces matching nsys format
directly from HuggingFace config.json, without requiring GPU or
LD_PRELOAD emulator. Produces the same canonical trace format as the
LD_PRELOAD pipeline.

Supports:
- Any HuggingFace model via --model-path (reads config.json for architecture)
- Dense models (Llama, Qwen, etc.) with multi-layer GEMM loop
- MoE models (Mixtral, etc.) with expert FFN simulation
- TP parallelism (adds AllReduce ops between layers)

Usage:
  python sglang_emulator_worker.py --model-path /share_data/public_models/Qwen3-0.6B --tp 1

Output: configs/traces/{model}_tp{tp}_bs1_decode_sglang_emulator_trace.json
"""

import os
import sys
import json
import argparse
import time


def load_model_config(model_path):
    """Load model configuration from HuggingFace config.json."""
    config_path = os.path.join(model_path, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"config.json not found at {config_path}")

    with open(config_path) as f:
        config = json.load(f)

    hidden_size = config["hidden_size"]
    num_layers = config["num_hidden_layers"]
    num_attention_heads = config["num_attention_heads"]
    num_kv_heads = config.get("num_key_value_heads", num_attention_heads)
    intermediate_size = config.get("intermediate_size", 4 * hidden_size)
    vocab_size = config.get("vocab_size", 32000)
    head_dim = hidden_size // num_attention_heads

    # MoE parameters
    num_local_experts = config.get("num_local_experts", None)
    num_experts_per_tok = config.get("num_experts_per_tok", None)

    return {
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "num_attention_heads": num_attention_heads,
        "num_kv_heads": num_kv_heads,
        "intermediate_size": intermediate_size,
        "vocab_size": vocab_size,
        "head_dim": head_dim,
        "num_local_experts": num_local_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "is_moe": num_local_experts is not None,
    }


def build_canonical_trace(operations, model_name, tp_size, batch_size=1,
                          seq_len=1, phase="decode", model_config=None):
    """Build canonical trace JSON matching nsys format."""
    metadata = {
        "model": model_name,
        "tp_size": tp_size,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "phase": phase,
        "source": "emulator_synthetic",
    }
    if model_config:
        metadata["num_layers"] = model_config["num_layers"]
        metadata["hidden_size"] = model_config["hidden_size"]
        metadata["num_kv_heads"] = model_config["num_kv_heads"]
        metadata["head_dim"] = model_config["head_dim"]
        if model_config["is_moe"]:
            metadata["num_local_experts"] = model_config["num_local_experts"]
            metadata["num_experts_per_tok"] = model_config["num_experts_per_tok"]

    return {
        "metadata": metadata,
        "operations": operations,
    }


def synthesize_trace(model_name, tp_size, model_config=None):
    """
    Synthesize GEMM and collective operation trace from model config.

    Generates the same canonical trace format as the LD_PRELOAD emulator
    pipeline, but without requiring GPU or CUDA interception. Each GEMM
    operation records the M, N, K dimensions matching real torch.matmul
    calls during a decode-phase forward pass.
    """
    print(f"[EMU] Synthesizing trace: model={model_name}, tp={tp_size}")

    if model_config is None:
        model_config = {
            "hidden_size": 1024,
            "num_layers": 1,
            "num_attention_heads": 16,
            "num_kv_heads": 16,
            "intermediate_size": 4096,
            "is_moe": False,
            "num_local_experts": None,
            "num_experts_per_tok": None,
        }

    hidden_dim = model_config["hidden_size"]
    num_layers = model_config["num_layers"]
    intermediate_dim = model_config["intermediate_size"]
    is_moe = model_config["is_moe"]

    if is_moe:
        expert_info = f", experts={model_config['num_local_experts']}"
    else:
        expert_info = ""
    print(f"[EMU] Config: hidden={hidden_dim}, layers={num_layers}, "
          f"intermediate={intermediate_dim}, moe={is_moe}{expert_info}")

    # Decode phase: batch=1, seq_len=1
    # With TP, hidden_dim is split across TP ranks
    local_hidden = hidden_dim // tp_size
    local_intermediate = intermediate_dim // tp_size

    operations = []
    op_id = 0
    base_time_ns = int(time.time() * 1e9)

    def next_time():
        nonlocal base_time_ns
        base_time_ns += 1000  # 1us between ops
        return base_time_ns

    for layer_idx in range(num_layers):
        # QKV projection: [1, 1, local_hidden] x [local_hidden, 3*local_hidden]
        # With TP, QKV is split: each rank has local_hidden x (q_dim + 2*local_kv_dim)
        # For simplicity: local_hidden x 3*local_hidden (standard split)
        operations.append({
            "op_type": "gemm",
            "op_id": op_id,
            "layer": layer_idx,
            "name": "qkv_projection",
            "M": 1,
            "N": 3 * local_hidden,
            "K": local_hidden,
            "dtype": "bfloat16",
            "timestamp_ns": next_time(),
        })
        op_id += 1

        # Attention output projection: [1, 1, local_hidden] x [local_hidden, local_hidden]
        operations.append({
            "op_type": "gemm",
            "op_id": op_id,
            "layer": layer_idx,
            "name": "attn_output_projection",
            "M": 1,
            "N": local_hidden,
            "K": local_hidden,
            "dtype": "bfloat16",
            "timestamp_ns": next_time(),
        })
        op_id += 1

        if is_moe:
            num_experts = model_config["num_local_experts"]
            num_experts_per_tok = model_config["num_experts_per_tok"]

            # Router gate: [1, 1, local_hidden] x [local_hidden, num_experts]
            operations.append({
                "op_type": "gemm",
                "op_id": op_id,
                "layer": layer_idx,
                "name": "moe_router_gate",
                "M": 1,
                "N": num_experts,
                "K": local_hidden,
                "dtype": "bfloat16",
                "timestamp_ns": next_time(),
            })
            op_id += 1

            # Expert FFNs (only num_experts_per_tok are active per token)
            for expert_idx in range(num_experts_per_tok):
                # Expert up projection
                operations.append({
                    "op_type": "gemm",
                    "op_id": op_id,
                    "layer": layer_idx,
                    "name": f"expert_{expert_idx}_up",
                    "M": 1,
                    "N": local_intermediate,
                    "K": local_hidden,
                    "dtype": "bfloat16",
                    "timestamp_ns": next_time(),
                })
                op_id += 1

                # Expert gate projection (SwiGLU)
                operations.append({
                    "op_type": "gemm",
                    "op_id": op_id,
                    "layer": layer_idx,
                    "name": f"expert_{expert_idx}_gate",
                    "M": 1,
                    "N": local_intermediate,
                    "K": local_hidden,
                    "dtype": "bfloat16",
                    "timestamp_ns": next_time(),
                })
                op_id += 1

                # Expert down projection
                operations.append({
                    "op_type": "gemm",
                    "op_id": op_id,
                    "layer": layer_idx,
                    "name": f"expert_{expert_idx}_down",
                    "M": 1,
                    "N": local_hidden,
                    "K": local_intermediate,
                    "dtype": "bfloat16",
                    "timestamp_ns": next_time(),
                })
                op_id += 1
        else:
            # Dense MLP: up_proj + gate_proj (SwiGLU) + down_proj
            # Up projection
            operations.append({
                "op_type": "gemm",
                "op_id": op_id,
                "layer": layer_idx,
                "name": "mlp_up",
                "M": 1,
                "N": local_intermediate,
                "K": local_hidden,
                "dtype": "bfloat16",
                "timestamp_ns": next_time(),
            })
            op_id += 1

            # Gate projection
            operations.append({
                "op_type": "gemm",
                "op_id": op_id,
                "layer": layer_idx,
                "name": "mlp_gate",
                "M": 1,
                "N": local_intermediate,
                "K": local_hidden,
                "dtype": "bfloat16",
                "timestamp_ns": next_time(),
            })
            op_id += 1

            # Down projection
            operations.append({
                "op_type": "gemm",
                "op_id": op_id,
                "layer": layer_idx,
                "name": "mlp_down",
                "M": 1,
                "N": local_hidden,
                "K": local_intermediate,
                "dtype": "bfloat16",
                "timestamp_ns": next_time(),
            })
            op_id += 1

        # AllReduce after each layer (for TP > 1)
        if tp_size > 1:
            operations.append({
                "op_type": "nccl_all_reduce",
                "op_id": op_id,
                "layer": layer_idx,
                "name": "all_reduce",
                "size_bytes": local_hidden * 2,  # bfloat16 = 2 bytes
                "dtype": "bfloat16",
                "timestamp_ns": next_time(),
            })
            op_id += 1

    print(f"[EMU] Synthesized {len(operations)} operations ({num_layers} layers)")

    # Build canonical trace
    canonical = build_canonical_trace(operations, model_name, tp_size,
                                       model_config=model_config)

    return canonical


def save_trace(trace, output_path):
    """Save canonical trace to JSON file."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(trace, f, indent=2)
    print(f"[EMU] Saved trace to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None,
                        help="Model name for output path (legacy, optional)")
    parser.add_argument("--model-path", default=None,
                        help="Path to HuggingFace model directory (reads config.json)")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    # Load model config from HuggingFace directory if provided
    model_config = None
    model_name = args.model

    if args.model_path:
        model_config = load_model_config(args.model_path)
        if model_name is None:
            model_name = os.path.basename(args.model_path.rstrip("/"))
        print(f"[EMU] Loaded config for {model_name}: "
              f"hidden={model_config['hidden_size']}, layers={model_config['num_layers']}")
    elif args.model is None:
        args.model = "unknown"
        model_name = "unknown"

    if args.output is None:
        args.output = f"configs/traces/{model_name}_tp{args.tp}_bs1_decode_sglang_emulator_trace.json"

    trace = synthesize_trace(model_name, args.tp, model_config)

    save_trace(trace, args.output)


if __name__ == "__main__":
    main()
