"""
Trace capture tool: analytically computes the GPU communication pattern
for LLM inference with tensor parallelism.

This does NOT require real GPU execution or SGLang/vLLM installation.
The trace is computed from the model config (layer structure, hidden size,
TP size, batch size) following Megatron-LM / SGLang tensor parallel patterns.

Supports:
  - Built-in presets for popular models (Llama-2/3, Qwen2)
  - HuggingFace AutoConfig for any model
  - Both prefill and decode phases
  - GQA (grouped query attention) KV ALLGATHER

Usage:
    python3 trace_tools/trace_capture.py \
        --model-name meta-llama/Llama-3-8B \
        --tp-size 4 \
        --batch-size 32 \
        --seq-len 2048 \
        --output-dir configs/traces
"""

import argparse
import json
import os
import sys
import time


class TraceCapture:
    """Captures collective operation traces from LLM model config."""

    def __init__(self, model_name, tp_size, batch_size, seq_len,
                 output_dir, num_steps=1):
        self.model_name = model_name
        self.tp_size = tp_size
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.output_dir = output_dir
        self.num_steps = num_steps

    def run(self):
        """Run trace capture and save output."""
        config = self._load_model_config()
        trace = self._compute_trace(config)

        os.makedirs(self.output_dir, exist_ok=True)
        model_tag = self.model_name.split("/")[-1].lower()
        trace_file = os.path.join(
            self.output_dir,
            f"{model_tag}_tp{self.tp_size}_bs{self.batch_size}_seqlen{self.seq_len}.json"
        )
        with open(trace_file, "w") as f:
            json.dump(trace, f, indent=2)

        print(f"Trace saved to: {trace_file}")
        print(f"  Layers: {trace['metadata']['num_layers']}")
        print(f"  Ops per decode step: {trace['metadata']['ops_per_decode_step']}")
        print(f"  Total ops: {trace['metadata']['total_ops']}")
        print(f"  Prefill comm: {trace['metadata']['prefill_comm_mb']:.1f} MB")
        print(f"  Decode step comm: {trace['metadata']['decode_step_comm_mb']:.1f} MB")

        return trace_file

    def _load_model_config(self):
        """Load model config from built-in presets or HuggingFace."""
        model_tag = self.model_name.split("/")[-1].lower()

        presets = {
            "llama-3-8b": {
                "num_layers": 32, "hidden_size": 4096,
                "num_attention_heads": 32, "num_kv_heads": 8,
                "intermediate_size": 14336, "vocab_size": 128256,
                "head_dim": 128,
            },
            "llama-3-70b": {
                "num_layers": 80, "hidden_size": 8192,
                "num_attention_heads": 64, "num_kv_heads": 8,
                "intermediate_size": 28672, "vocab_size": 128256,
                "head_dim": 128,
            },
            "llama-2-7b": {
                "num_layers": 32, "hidden_size": 4096,
                "num_attention_heads": 32, "num_kv_heads": 32,
                "intermediate_size": 11008, "vocab_size": 32000,
                "head_dim": 128,
            },
            "llama-2-70b": {
                "num_layers": 80, "hidden_size": 8192,
                "num_attention_heads": 64, "num_kv_heads": 64,
                "intermediate_size": 28672, "vocab_size": 32000,
                "head_dim": 128,
            },
            "qwen2-72b": {
                "num_layers": 80, "hidden_size": 8192,
                "num_attention_heads": 64, "num_kv_heads": 8,
                "intermediate_size": 29568, "vocab_size": 151936,
                "head_dim": 128,
            },
            "qwen2-7b": {
                "num_layers": 28, "hidden_size": 4096,
                "num_attention_heads": 32, "num_kv_heads": 4,
                "intermediate_size": 11008, "vocab_size": 151936,
                "head_dim": 128,
            },
        }

        if model_tag in presets:
            return presets[model_tag]

        try:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(self.model_name)
            return {
                "num_layers": config.num_hidden_layers,
                "hidden_size": config.hidden_size,
                "num_attention_heads": config.num_attention_heads,
                "num_kv_heads": getattr(config, "num_key_value_heads",
                                         config.num_attention_heads),
                "intermediate_size": config.intermediate_size,
                "vocab_size": config.vocab_size,
                "head_dim": config.hidden_size // config.num_attention_heads,
            }
        except Exception as e:
            print(f"Cannot load config from HuggingFace: {e}")
            print("Available presets: " + ", ".join(presets.keys()))
            sys.exit(1)

    def _compute_trace(self, config):
        """
        Compute the communication trace from model config.

        Megatron-LM / SGLang tensor parallelism pattern:
        - Embedding: ColumnParallelLinear, replicated output → NO collective
        - Attention: RowParallelLinear output → ALLREDUCE [bs, seq, hidden]
        - GQA KV: ALLGATHER when num_kv_heads < tp_size (prefill only)
        - MLP: RowParallelLinear output → ALLREDUCE [bs, seq, hidden]
        - lm_head: ColumnParallelLinear → ALLGATHER [bs, seq, vocab/tp] for sampling
        """
        tp = self.tp_size
        bs = self.batch_size
        sl = self.seq_len
        L = config["num_layers"]
        H = config["hidden_size"]
        kv = config["num_kv_heads"]
        V = config["vocab_size"]
        D = config["head_dim"]

        kv_per_rank = kv // tp
        gqa_allgather = kv < tp and kv > 0

        ops = []

        # --- Prefill phase ---
        for i in range(L):
            # GQA KV ALLGATHER (prefill only — K and V separately)
            if gqa_allgather:
                kv_bytes = bs * sl * kv_per_rank * D * 2
                for t in ("K", "V"):
                    ops.append(self._op(
                        "ALLGATHER", [bs, sl, kv_per_rank * D], kv_bytes,
                        f"layers.{i}.attn.{t}", "prefill"))

            # Attention ALLREDUCE
            ops.append(self._op(
                "ALLREDUCE", [bs, sl, H], bs * sl * H * 2,
                f"layers.{i}.attn.o_proj", "prefill"))

            # MLP ALLREDUCE
            ops.append(self._op(
                "ALLREDUCE", [bs, sl, H], bs * sl * H * 2,
                f"layers.{i}.mlp.down_proj", "prefill"))

        # lm_head ALLGATHER
        ops.append(self._op(
            "ALLGATHER", [bs, sl, V // tp], bs * sl * (V // tp) * 2,
            "lm_head", "prefill"))

        prefill_ops = len(ops)

        # --- Decode phase (seq_len=1, per token) ---
        for step in range(self.num_steps):
            for i in range(L):
                # Attention ALLREDUCE
                ops.append(self._op(
                    "ALLREDUCE", [bs, 1, H], bs * H * 2,
                    f"layers.{i}.attn.o_proj", "decode"))

                # MLP ALLREDUCE
                ops.append(self._op(
                    "ALLREDUCE", [bs, 1, H], bs * H * 2,
                    f"layers.{i}.mlp.down_proj", "decode"))

            # lm_head ALLGATHER
            ops.append(self._op(
                "ALLGATHER", [bs, 1, V // tp], bs * (V // tp) * 2,
                "lm_head", "decode"))

        # --- Metadata ---
        kv_ops = 2 * L if gqa_allgather else 0
        ops_per_prefill = L * 2 + kv_ops + 1
        ops_per_decode = L * 2 + 1

        prefill_comm = sum(o["data_size_bytes"]
                           for o in ops[:prefill_ops])
        decode_one_step = sum(o["data_size_bytes"]
                              for o in ops[prefill_ops:prefill_ops + ops_per_decode])

        return {
            "metadata": {
                "model_name": self.model_name,
                "tp_size": tp, "batch_size": bs, "seq_len": sl,
                "num_layers": L, "hidden_size": H,
                "num_attention_heads": config["num_attention_heads"],
                "num_kv_heads": kv,
                "intermediate_size": config["intermediate_size"],
                "vocab_size": V, "head_dim": D,
                "gqa_allgather": gqa_allgather,
                "kv_per_rank": kv_per_rank,
                "num_steps": self.num_steps,
                "ops_per_prefill_step": ops_per_prefill,
                "ops_per_decode_step": ops_per_decode,
                "total_ops": len(ops),
                "prefill_comm_mb": prefill_comm / 1e6,
                "decode_step_comm_mb": decode_one_step / 1e6,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "operations": ops,
        }

    def _op(self, op_type, shape, data_bytes, layer, phase):
        """Create a trace operation entry."""
        return {
            "op_type": op_type,
            "tensor_shape": shape,
            "tensor_dtype": "float16",
            "data_size_bytes": data_bytes,
            "group_size": self.tp_size,
            "group_rank": 0,
            "layer_name": layer,
            "phase": phase,
            "step_index": 0,  # filled later
        }


def main():
    parser = argparse.ArgumentParser(
        description="Capture LLM inference communication trace")
    parser.add_argument("--model-name", default="meta-llama/Llama-3-8B")
    parser.add_argument("--tp-size", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--num-steps", type=int, default=5,
                        help="Number of decode steps to trace")
    parser.add_argument("--output-dir",
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             "..", "configs", "traces"))
    args = parser.parse_args()

    capture = TraceCapture(
        model_name=args.model_name, tp_size=args.tp_size,
        batch_size=args.batch_size, seq_len=args.seq_len,
        output_dir=args.output_dir, num_steps=args.num_steps,
    )
    trace_file = capture.run()
    print(f"\nDone. Trace file: {trace_file}")


if __name__ == "__main__":
    main()