"""
SGLang Operator Trace Extractor

Extracts the LLM inference communication pattern by running a real model
forward pass on CPU while injecting mock tensor-parallel collectives.
No GPU needed — the model runs on CPU and collectives are recorded but
not actually executed.

Three modes:
  1. --standalone (default): Create model with random weights on CPU,
     inject collectives via forward hooks, run prefill/decode pass.
  2. --model-path: Load a real model from a local directory on CPU.
  3. --install-patches-only: Monkey-patch SGLang's GroupCoordinator
     for use with a real SGLang server on GPU.

Usage:
    # Standalone mode (no GPU, no SGLang server, no network needed)
    python3 sglang_trace_extractor.py \
        --model-name llama-3-8b --tp-size 4 --batch-size 32 --seq-len 1

    # Load a local model
    python3 sglang_trace_extractor.py \
        --model-path /path/to/llama-3-8b --tp-size 4 --batch-size 1

    # SGLang monkey-patch mode (requires GPU server with SGLang)
    python3 sglang_trace_extractor.py \
        --install-patches-only --model-name meta-llama/Llama-3-8B
"""

import argparse
import json
import os
import sys
import time
import traceback
from typing import Dict, Any, List, Optional
from collections import OrderedDict

import torch

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Model architecture presets (same as trace_capture.py)
MODEL_PRESETS = {
    "llama-3-8b": {
        "num_layers": 32, "hidden_size": 4096, "num_attention_heads": 32,
        "num_kv_heads": 8, "intermediate_size": 14336, "vocab_size": 128256,
        "head_dim": 128, "arch": "llama",
    },
    "llama-3-70b": {
        "num_layers": 80, "hidden_size": 8192, "num_attention_heads": 64,
        "num_kv_heads": 8, "intermediate_size": 28672, "vocab_size": 128256,
        "head_dim": 128, "arch": "llama",
    },
    "llama-2-7b": {
        "num_layers": 32, "hidden_size": 4096, "num_attention_heads": 32,
        "num_kv_heads": 32, "intermediate_size": 11008, "vocab_size": 32000,
        "head_dim": 128, "arch": "llama",
    },
    "llama-2-70b": {
        "num_layers": 80, "hidden_size": 8192, "num_attention_heads": 64,
        "num_kv_heads": 64, "intermediate_size": 28672, "vocab_size": 32000,
        "head_dim": 128, "arch": "llama",
    },
    "qwen2-72b": {
        "num_layers": 80, "hidden_size": 8192, "num_attention_heads": 64,
        "num_kv_heads": 8, "intermediate_size": 29568, "vocab_size": 151936,
        "head_dim": 128, "arch": "llama",
    },
    "qwen2-7b": {
        "num_layers": 28, "hidden_size": 4096, "num_attention_heads": 32,
        "num_kv_heads": 4, "intermediate_size": 11008, "vocab_size": 151936,
        "head_dim": 128, "arch": "llama",
    },
    "qwen3-0.6b": {
        "num_layers": 28, "hidden_size": 1024, "num_attention_heads": 16,
        "num_kv_heads": 8, "intermediate_size": 3072, "vocab_size": 151936,
        "head_dim": 128, "arch": "llama",
    },
}


class SglangTraceExtractor:
    """
    Extracts operator traces from LLM inference.

    In standalone mode: creates a model on CPU with random weights, injects
    tensor-parallel collectives via forward hooks (o_proj→ALLREDUCE,
    down_proj→ALLREDUCE, lm_head→ALLGATHER), adds compute and KV cache
    memory ops, and records everything in SGLang trace format.

    In patch mode: monkey-patches SGLang's GroupCoordinator to intercept
    collectives from a real SGLang server on GPU.
    """

    def __init__(self, output_dir: str = ".", model_name: str = "",
                 tp_size: int = 1, batch_size: int = 1, seq_len: int = 1):
        self.output_dir = output_dir
        self.model_name = model_name
        self.tp_size = tp_size
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.operations: List[Dict[str, Any]] = []
        self._start_time_ns = int(time.time() * 1e9)
        self._phase = "unknown"
        self._step_index = 0
        self._patches_installed = False
        self._original_methods = {}

    def _elapsed_ns(self) -> int:
        return int(time.time() * 1e9) - self._start_time_ns

    def _record_op(self, op_type: str, category: str, tensor_info: Optional[Dict] = None,
                   layer_name: str = "", data_size_bytes: int = 0, extra: Optional[Dict] = None):
        """Record an operator trace entry."""
        entry = OrderedDict([
            ("op_type", op_type),
            ("category", category),
            ("layer_name", layer_name),
            ("data_size_bytes", data_size_bytes),
            ("phase", self._phase),
            ("step_index", self._step_index),
            ("timestamp_ns", self._elapsed_ns()),
        ])
        if tensor_info:
            entry["tensor_info"] = tensor_info
        if extra:
            entry["extra"] = extra

        self.operations.append(entry)
        self._step_index += 1

    def _tensor_info(self, tensor) -> Dict[str, Any]:
        """Extract tensor shape/dtype info."""
        if tensor is None:
            return {}
        try:
            return {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "numel": tensor.numel(),
                "element_size": tensor.element_size(),
                "data_size_bytes": tensor.numel() * tensor.element_size(),
                "device": str(tensor.device),
            }
        except Exception:
            return {}

    # ----------------------------------------------------------------
    # Standalone mode: CPU forward pass with injected collectives
    # ----------------------------------------------------------------

    def run_standalone(self, model_path: Optional[str] = None,
                       preset_name: Optional[str] = None):
        """
        Run a model forward pass on CPU, injecting tensor-parallel collectives
        via forward hooks. Records ALLREDUCE (attention + MLP) and ALLGATHER
        (lm_head) with real tensor shapes from the actual forward pass.

        Also records compute ops (attention, MLP) and KV cache memory ops
        (analytically computed from model config + batch size).
        """
        import torch.nn as nn
        from transformers import LlamaConfig, LlamaForCausalLM

        # Load or create model
        if model_path and os.path.isdir(model_path):
            print(f"Loading model from {model_path}...")
            model = LlamaForCausalLM.from_pretrained(
                model_path, torch_dtype=torch.float16, device_map="cpu")
        else:
            preset = self._resolve_preset(preset_name or self.model_name)
            print(f"Creating {preset.get('name', self.model_name)} model on CPU "
                  f"({preset['num_layers']} layers, hidden={preset['hidden_size']})...")
            config = LlamaConfig(
                num_hidden_layers=preset["num_layers"],
                hidden_size=preset["hidden_size"],
                intermediate_size=preset["intermediate_size"],
                num_attention_heads=preset["num_attention_heads"],
                num_key_value_heads=preset["num_kv_heads"],
                vocab_size=preset["vocab_size"],
                max_position_embeddings=8192,
                torch_dtype=torch.float16,
            )
            model = LlamaForCausalLM(config).eval().half()

        model.eval()
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Model ready: {total_params/1e9:.1f}B params, "
              f"{total_params*2/1e9:.1f} GB (fp16)")

        # Register hooks
        self._install_collective_hooks(model)
        self._install_compute_hooks(model)

        # Run forward passes
        bs = self.batch_size
        sl = self.seq_len
        vocab = model.config.vocab_size

        # Prefill
        self.set_phase("prefill")
        input_ids = torch.randint(0, vocab, (bs, sl))
        t0 = time.time()
        with torch.no_grad():
            model(input_ids)
        print(f"Prefill (bs={bs}, sl={sl}): {time.time()-t0:.1f}s, "
              f"{len(self.operations)} ops")

        # Decode
        self.set_phase("decode")
        input_ids = torch.randint(0, vocab, (bs, 1))
        t0 = time.time()
        with torch.no_grad():
            model(input_ids)
        print(f"Decode (bs={bs}): {time.time()-t0:.1f}s, "
              f"{len(self.operations)} total ops")

        # Add KV cache memory ops (analytically)
        self._add_kv_cache_ops(model.config)

        return self.save_trace()

    def _resolve_preset(self, name: str) -> Dict:
        """Resolve model name to architecture config."""
        tag = name.split("/")[-1].lower()
        if tag in MODEL_PRESETS:
            preset = dict(MODEL_PRESETS[tag])
            preset["name"] = tag
            return preset

        # Try loading from HuggingFace config
        try:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(name)
            return {
                "name": tag,
                "num_layers": config.num_hidden_layers,
                "hidden_size": config.hidden_size,
                "num_attention_heads": config.num_attention_heads,
                "num_kv_heads": getattr(config, "num_key_value_heads",
                                        config.num_attention_heads),
                "intermediate_size": config.intermediate_size,
                "vocab_size": config.vocab_size,
                "head_dim": config.hidden_size // config.num_attention_heads,
                "arch": "llama",
            }
        except Exception as e:
            print(f"Cannot load config for '{name}': {e}")
            print(f"Available presets: {', '.join(MODEL_PRESETS.keys())}")
            sys.exit(1)

    def _install_collective_hooks(self, model):
        """
        Install forward hooks that record TP collectives at the points where
        SGLang would issue them:
          - o_proj output → ALLREDUCE (RowParallelLinear)
          - down_proj output → ALLREDUCE (RowParallelLinear)
          - lm_head output → ALLGATHER (ColumnParallelLinear)

        The data sizes come from actual tensor shapes in the forward pass.
        """
        for name, module in model.named_modules():
            if name.endswith(".o_proj"):
                layer_idx = name.split(".")[2]
                layer_name = f"layers.{layer_idx}.self_attn"

                def make_hook(ln):
                    def hook(m, inp, out):
                        if isinstance(out, torch.Tensor):
                            self._record_op(
                                "ALLREDUCE", "collective",
                                data_size_bytes=out.numel() * out.element_size(),
                                layer_name=ln)
                    return hook
                module.register_forward_hook(make_hook(layer_name))

            elif name.endswith(".down_proj"):
                layer_idx = name.split(".")[2]
                layer_name = f"layers.{layer_idx}.mlp"

                def make_hook2(ln):
                    def hook(m, inp, out):
                        if isinstance(out, torch.Tensor):
                            self._record_op(
                                "ALLREDUCE", "collective",
                                data_size_bytes=out.numel() * out.element_size(),
                                layer_name=ln)
                    return hook
                module.register_forward_hook(make_hook2(layer_name))

            elif name == "lm_head":
                def lm_head_hook(m, inp, out):
                    if isinstance(out, torch.Tensor):
                        self._record_op(
                            "ALLGATHER", "collective",
                            data_size_bytes=out.numel() * out.element_size(),
                            layer_name="lm_head")
                module.register_forward_hook(lm_head_hook)

        print("  Installed collective hooks: o_proj→ALLREDUCE, "
              "down_proj→ALLREDUCE, lm_head→ALLGATHER")

    def _install_compute_hooks(self, model):
        """
        Install forward hooks on attention and MLP modules to record compute ops.
        These capture the real tensor shapes from the forward pass.
        """
        import torch.nn as nn

        for name, module in model.named_modules():
            if any(k in name.lower() for k in ("self_attn",)) and \
               not any(k in name for k in ("q_proj", "k_proj", "v_proj",
                                            "o_proj", "rotary_emb")):
                def make_compute_hook(ln):
                    def hook(m, inp, out):
                        data_bytes = 0
                        if isinstance(out, torch.Tensor):
                            data_bytes = out.numel() * out.element_size()
                        elif isinstance(out, (tuple, list)) and len(out) > 0:
                            try:
                                data_bytes = out[0].numel() * out[0].element_size()
                            except Exception:
                                pass
                        self._record_op(
                            "COMPUTE_ATTENTION", "compute",
                            data_size_bytes=data_bytes, layer_name=ln)
                    return hook
                module.register_forward_hook(make_compute_hook(name))

            elif name.endswith(".mlp"):
                def make_mlp_hook(ln):
                    def hook(m, inp, out):
                        data_bytes = 0
                        if isinstance(out, torch.Tensor):
                            data_bytes = out.numel() * out.element_size()
                        elif isinstance(out, (tuple, list)) and len(out) > 0:
                            try:
                                data_bytes = out[0].numel() * out[0].element_size()
                            except Exception:
                                pass
                        self._record_op(
                            "COMPUTE_MLP", "compute",
                            data_size_bytes=data_bytes, layer_name=ln)
                    return hook
                module.register_forward_hook(make_mlp_hook(name))

        print("  Installed compute hooks: self_attn→COMPUTE_ATTENTION, "
              "mlp→COMPUTE_MLP")

    def _add_kv_cache_ops(self, config):
        """
        Add KV cache memory ops analytically. These cannot be captured from
        the transformers forward pass (SGLang manages KV cache separately).

        For each layer in decode:
          - KV_CACHE_WRITE after attention compute
          - KV_CACHE_READ before next attention compute (decode only)

        KV size per layer = batch * num_kv_heads * head_dim * 2 (K+V) * 2 bytes (fp16)
        """
        num_layers = config.num_hidden_layers
        num_kv_heads = getattr(config, "num_key_value_heads",
                               config.num_attention_heads)
        head_dim = config.hidden_size // config.num_attention_heads
        bs = self.batch_size
        tp = self.tp_size

        kv_bytes = bs * num_kv_heads * head_dim * 2 * 2  # K+V, fp16

        # Insert KV cache ops into the existing operations list
        # Strategy: after each ALLREDUCE from self_attn, insert KV_CACHE_WRITE
        # Before each ALLREDUCE from self_attn in decode, insert KV_CACHE_READ
        new_ops = []
        seen_attn_layers_decode = set()

        for op in self.operations:
            new_ops.append(op)

            if op["category"] == "collective" and op["op_type"] == "ALLREDUCE" \
               and "self_attn" in op.get("layer_name", ""):
                layer_name = op["layer_name"]
                kv_write = OrderedDict([
                    ("op_type", "KV_CACHE_WRITE"),
                    ("category", "memory"),
                    ("layer_name", layer_name),
                    ("data_size_bytes", kv_bytes),
                    ("phase", op["phase"]),
                    ("step_index", self._step_index),
                    ("timestamp_ns", self._elapsed_ns()),
                ])
                new_ops.append(kv_write)
                self._step_index += 1

                if op["phase"] == "decode" and layer_name in seen_attn_layers_decode:
                    kv_read = OrderedDict([
                        ("op_type", "KV_CACHE_READ"),
                        ("category", "memory"),
                        ("layer_name", layer_name),
                        ("data_size_bytes", kv_bytes),
                        ("phase", op["phase"]),
                        ("step_index", self._step_index),
                        ("timestamp_ns", self._elapsed_ns()),
                    ])
                    new_ops.append(kv_read)
                    self._step_index += 1

                if op["phase"] == "decode":
                    seen_attn_layers_decode.add(layer_name)

        self.operations = new_ops
        mem_count = sum(1 for op in self.operations if op["category"] == "memory")
        print(f"  Added KV cache memory ops: {mem_count} "
              f"(kv_bytes={kv_bytes} per layer)")

    # ----------------------------------------------------------------
    # SGLang monkey-patch mode (for use with real GPU server)
    # ----------------------------------------------------------------

    def install_patches(self):
        """
        Monkey-patch SGLang internals to intercept all operators.
        Only works when SGLang is installed and running on GPU.
        """
        if self._patches_installed:
            return

        try:
            self._patch_group_coordinator()
            self._patches_installed = True
            print("SGLang trace extractor patches installed successfully")
        except Exception as e:
            print(f"Warning: Could not install patches: {e}")
            traceback.print_exc()

    def _patch_group_coordinator(self):
        """Patch GroupCoordinator's collective methods."""
        try:
            from sglang.srt.distributed.parallel_state import GroupCoordinator
        except ImportError:
            print("SGLang not installed — cannot patch GroupCoordinator")
            return

        original_all_reduce = GroupCoordinator.all_reduce
        self._original_methods["GroupCoordinator.all_reduce"] = original_all_reduce

        def patched_all_reduce(self_coord, input_tensor):
            info = self._tensor_info(input_tensor)
            self._record_op(
                "ALLREDUCE", "collective",
                tensor_info=info,
                data_size_bytes=info.get("data_size_bytes", 0),
                extra={"group_name": self_coord.unique_name,
                        "world_size": self_coord.world_size})
            if self.tp_size == 1:
                return input_tensor
            return original_all_reduce(self_coord, input_tensor)

        GroupCoordinator.all_reduce = patched_all_reduce

        original_all_gather = getattr(GroupCoordinator, "all_gather_into_tensor", None)
        if original_all_gather:
            self._original_methods["GroupCoordinator.all_gather_into_tensor"] = original_all_gather

            def patched_all_gather_into_tensor(self_coord, output, input_tensor):
                info = self._tensor_info(input_tensor)
                self._record_op(
                    "ALLGATHER", "collective",
                    tensor_info=info,
                    data_size_bytes=info.get("data_size_bytes", 0),
                    extra={"group_name": self_coord.unique_name,
                            "world_size": self_coord.world_size})
                return original_all_gather(self_coord, output, input_tensor)

            GroupCoordinator.all_gather_into_tensor = patched_all_gather_into_tensor

        original_reduce_scatter = getattr(GroupCoordinator, "reduce_scatter_tensor", None)
        if original_reduce_scatter:
            self._original_methods["GroupCoordinator.reduce_scatter_tensor"] = original_reduce_scatter

            def patched_reduce_scatter(self_coord, output, input_tensor):
                info = self._tensor_info(input_tensor)
                self._record_op(
                    "REDUCESCATTER", "collective",
                    tensor_info=info,
                    data_size_bytes=info.get("data_size_bytes", 0),
                    extra={"group_name": self_coord.unique_name,
                            "world_size": self_coord.world_size})
                return original_reduce_scatter(self_coord, output, input_tensor)

            GroupCoordinator.reduce_scatter_tensor = patched_reduce_scatter

        original_broadcast = getattr(GroupCoordinator, "broadcast", None)
        if original_broadcast:
            self._original_methods["GroupCoordinator.broadcast"] = original_broadcast

            def patched_broadcast(self_coord, input_tensor, src=0):
                info = self._tensor_info(input_tensor)
                self._record_op(
                    "BROADCAST", "collective",
                    tensor_info=info,
                    data_size_bytes=info.get("data_size_bytes", 0),
                    extra={"group_name": self_coord.unique_name,
                            "world_size": self_coord.world_size, "src": src})
                return original_broadcast(self_coord, input_tensor, src)

            GroupCoordinator.broadcast = patched_broadcast

        original_fused = getattr(GroupCoordinator, "fused_allreduce_rmsnorm", None)
        if original_fused:
            self._original_methods["GroupCoordinator.fused_alladd_rmsnorm"] = original_fused

            def patched_fused(self_coord, input_tensor, residual, weight, eps):
                info = self._tensor_info(input_tensor)
                self._record_op(
                    "FUSED_ALLREDUCE_RMSNORM", "collective",
                    tensor_info=info,
                    data_size_bytes=info.get("data_size_bytes", 0),
                    layer_name="rmsnorm",
                    extra={"group_name": self_coord.unique_name, "eps": eps})
                return original_fused(self_coord, input_tensor, residual, weight, eps)

            GroupCoordinator.fused_allreduce_rmsnorm = patched_fused

        print("  Patched GroupCoordinator: all_reduce, all_gather, "
              "reduce_scatter, broadcast, fused_allreduce_rmsnorm")

    def install_kv_cache_patches(self):
        """Patch KV cache pool methods (requires SGLang runtime)."""
        try:
            from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
        except ImportError:
            print("SGLang KV cache module not available — skipping KV patches")
            return

        original_set_kv = MHATokenToKVPool.set_kv_buffer
        self._original_methods["MHATokenToKVPool.set_kv_buffer"] = original_set_kv

        def patched_set_kv(self_pool, layer, loc, cache_k, cache_v,
                           k_scale=None, v_scale=None, layer_id_override=None):
            k_info = self._tensor_info(cache_k)
            v_info = self._tensor_info(cache_v)
            layer_id = layer_id_override if layer_id_override is not None else layer.layer_id
            self._record_op(
                "KV_CACHE_WRITE", "memory",
                tensor_info=k_info,
                layer_name=f"layer_{layer_id}",
                data_size_bytes=k_info.get("data_size_bytes", 0) + v_info.get("data_size_bytes", 0),
                extra={"num_tokens": loc.shape[0] if hasattr(loc, 'shape') else 0,
                        "layer_id": layer_id})
            return original_set_kv(self_pool, layer, loc, cache_k, cache_v,
                                    k_scale, v_scale, layer_id_override)

        MHATokenToKVPool.set_kv_buffer = patched_set_kv

        original_get_kv = MHATokenToKVPool.get_kv_buffer
        self._original_methods["MHATokenToKVPool.get_kv_buffer"] = original_get_kv

        def patched_get_kv(self_pool, layer_id):
            self._record_op(
                "KV_CACHE_READ", "memory",
                layer_name=f"layer_{layer_id}",
                data_size_bytes=0,
                extra={"layer_id": layer_id})
            return original_get_kv(self_pool, layer_id)

        MHATokenToKVPool.get_kv_buffer = patched_get_kv

        original_write = ReqToTokenPool.write
        self._original_methods["ReqToTokenPool.write"] = original_write

        def patched_write(self_pool, indices, values):
            self._record_op(
                "TOKEN_POOL_WRITE", "memory",
                data_size_bytes=values.numel() * values.element_size() if hasattr(values, 'numel') else 0,
                extra={"num_indices": len(indices) if hasattr(indices, '__len__') else 0})
            return original_write(self_pool, indices, values)

        ReqToTokenPool.write = patched_write

        print("  Patched KV cache: set_kv_buffer, get_kv_buffer, ReqToTokenPool.write")

    def install_forward_hooks(self, model):
        """Register per-layer forward hooks on the model (for SGLang GPU mode)."""
        for name, module in model.named_modules():
            if any(k in name.lower() for k in ("attn", "attention")):
                module.register_forward_hook(
                    self._make_forward_hook(name, "attention_compute"))
            elif any(k in name.lower() for k in ("mlp", "feed_forward")):
                module.register_forward_hook(
                    self._make_forward_hook(name, "mlp_compute"))
            elif "embed" in name.lower():
                module.register_forward_hook(
                    self._make_forward_hook(name, "embedding_compute"))
            elif "lm_head" in name.lower() or "output" in name.lower():
                module.register_forward_hook(
                    self._make_forward_hook(name, "output_compute"))

        print(f"  Registered forward hooks on model layers")

    def _make_forward_hook(self, layer_name: str, compute_type: str):
        """Create a forward hook that logs the compute operation."""
        def hook(module, input, output):
            data_bytes = 0
            if isinstance(output, torch.Tensor):
                data_bytes = output.numel() * output.element_size()
            elif isinstance(output, (tuple, list)) and len(output) > 0:
                try:
                    data_bytes = output[0].numel() * output[0].element_size()
                except Exception:
                    pass
            self._record_op(
                f"COMPUTE_{compute_type.upper()}", "compute",
                layer_name=layer_name,
                data_size_bytes=data_bytes)
        return hook

    # ----------------------------------------------------------------
    # Common
    # ----------------------------------------------------------------

    def set_phase(self, phase: str):
        """Set current phase label (prefill/decode/idle)."""
        self._phase = phase

    def save_trace(self) -> str:
        """Save collected trace to JSON file."""
        os.makedirs(self.output_dir, exist_ok=True)
        model_tag = self.model_name.split("/")[-1].lower() if self.model_name else "unknown"

        from collections import Counter
        cat_counts = Counter(op["category"] for op in self.operations)
        type_counts = Counter(op["op_type"] for op in self.operations)

        trace_data = {
            "metadata": {
                "model_name": self.model_name,
                "tp_size": self.tp_size,
                "batch_size": self.batch_size,
                "seq_len": self.seq_len,
                "total_ops": len(self.operations),
                "category_counts": dict(cat_counts),
                "type_counts": dict(type_counts),
                "total_comm_bytes": sum(
                    op["data_size_bytes"] for op in self.operations
                    if op["category"] == "collective"),
                "total_memory_bytes": sum(
                    op["data_size_bytes"] for op in self.operations
                    if op["category"] == "memory"),
                "source": "sglang_trace_extractor",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "operations": self.operations,
        }

        trace_file = os.path.join(
            self.output_dir,
            f"{model_tag}_tp{self.tp_size}_bs{self.batch_size}_sglang_trace.json"
        )
        with open(trace_file, "w") as f:
            json.dump(trace_data, f, indent=2)

        print(f"Trace saved to: {trace_file}")
        print(f"  Total ops: {len(self.operations)}")
        print(f"  Collective ops: {cat_counts.get('collective', 0)}")
        print(f"  Memory ops: {cat_counts.get('memory', 0)}")
        print(f"  Compute ops: {cat_counts.get('compute', 0)}")
        print(f"  Comm volume: {trace_data['metadata']['total_comm_bytes']/1e6:.1f} MB")
        print(f"  Memory volume: {trace_data['metadata']['total_memory_bytes']/1e6:.1f} MB")

        return trace_file

    def restore_patches(self):
        """Restore original methods (undo monkey-patches)."""
        try:
            from sglang.srt.distributed.parallel_state import GroupCoordinator
            for name, original in self._original_methods.items():
                if name.startswith("GroupCoordinator."):
                    method_name = name.split(".", 1)[1]
                    setattr(GroupCoordinator, method_name, original)
            self._patches_installed = False
            print("Patches restored")
        except ImportError:
            pass


def main():
    parser = argparse.ArgumentParser(
        description="Extract LLM inference operator traces. "
                    "By default runs standalone on CPU (no GPU needed).")
    parser.add_argument("--model-name", default="llama-3-8b",
                        help="Model preset name or HuggingFace model ID")
    parser.add_argument("--model-path", default=None,
                        help="Local model directory (overrides --model-name)")
    parser.add_argument("--tp-size", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=1,
                        help="Sequence length for prefill phase")
    parser.add_argument("--output-dir",
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             "..", "configs", "traces"))
    parser.add_argument("--install-patches-only", action="store_true",
                        help="Just install SGLang monkey-patches (for GPU server use)")
    args = parser.parse_args()

    extractor = SglangTraceExtractor(
        output_dir=args.output_dir,
        model_name=args.model_name,
        tp_size=args.tp_size,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
    )

    if args.install_patches_only:
        extractor.install_patches()
        print("Patches installed. Launch SGLang server normally, "
              "then call extractor.save_trace() to collect trace.")
        return

    # Standalone mode: run model on CPU with injected collectives
    extractor.run_standalone(
        model_path=args.model_path,
        preset_name=args.model_name,
    )


if __name__ == "__main__":
    main()
