"""
Test script for sglang_trace_extractor.py

Creates mock versions of SGLang's GroupCoordinator and KV pool classes
to verify monkey-patching works correctly without needing SGLang installed.
"""

import sys
import os
import json

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from trace_tools.sglang_trace_extractor import SglangTraceExtractor

import torch


class MockGroupCoordinator:
    """Mock of SGLang's GroupCoordinator for testing patches."""
    def __init__(self, world_size=4, unique_name="tp"):
        self.world_size = world_size
        self.unique_name = unique_name

    def all_reduce(self, input_tensor):
        return input_tensor

    def all_gather_into_tensor(self, output, input_tensor):
        return None

    def reduce_scatter_tensor(self, output, input_tensor):
        return None

    def broadcast(self, input_tensor, src=0):
        return input_tensor

    def fused_allreduce_rmsnorm(self, input_tensor, residual, weight, eps):
        return None


class MockMHATokenToKVPool:
    """Mock of SGLang's MHATokenToKVPool for testing KV patches."""
    def __init__(self):
        self.layer_id_counter = 0

    def get_kv_buffer(self, layer_id):
        return (torch.randn(1, 128), torch.randn(1, 128))

    def set_kv_buffer(self, layer, loc, cache_k, cache_v,
                      k_scale=None, v_scale=None, layer_id_override=None):
        return None


class MockReqToTokenPool:
    """Mock of SGLang's ReqToTokenPool."""
    def write(self, indices, values):
        pass


class MockRadixAttention:
    """Mock RadixAttention with layer_id."""
    def __init__(self, layer_id=0):
        self.layer_id = layer_id


def test_collective_patches():
    """Test that GroupCoordinator monkey-patches intercept collectives."""
    extractor = SglangTraceExtractor(
        output_dir="/tmp/test_trace",
        model_name="test-model",
        tp_size=4,
        batch_size=32,
        seq_len=2048,
    )

    # Inject mock class as GroupCoordinator
    import sglang.srt.distributed.parallel_state as ps_module
    ps_module.GroupCoordinator = MockGroupCoordinator

    # Install patches
    extractor.install_patches()

    # Create a coordinator and call collective ops
    coord = MockGroupCoordinator(world_size=4, unique_name="tp")

    extractor.set_phase("prefill")

    # Test all_reduce
    tensor = torch.randn(32, 2048, 4096, dtype=torch.float16)
    coord.all_reduce(tensor)

    # Test all_gather
    output = torch.randn(32, 2048, 4096 * 4, dtype=torch.float16)
    coord.all_gather_into_tensor(output, tensor)

    # Test reduce_scatter
    coord.reduce_scatter_tensor(tensor, tensor)

    # Test broadcast
    coord.broadcast(tensor, src=0)

    # Test fused_allreduce_rmsnorm
    residual = torch.randn_like(tensor)
    weight = torch.randn(4096, dtype=torch.float16)
    coord.fused_allreduce_rmsnorm(tensor, residual, weight, eps=1e-5)

    # Verify trace
    assert len(extractor.operations) == 5, f"Expected 5 ops, got {len(extractor.operations)}"
    assert extractor.operations[0]["op_type"] == "ALLREDUCE"
    assert extractor.operations[0]["category"] == "collective"
    assert extractor.operations[0]["data_size_bytes"] == 32 * 2048 * 4096 * 2
    assert extractor.operations[0]["phase"] == "prefill"

    assert extractor.operations[1]["op_type"] == "ALLGATHER"
    assert extractor.operations[2]["op_type"] == "REDUCESCATTER"
    assert extractor.operations[3]["op_type"] == "BROADCAST"
    assert extractor.operations[4]["op_type"] == "FUSED_ALLREDUCE_RMSNORM"

    print("Collective patches test: PASSED")


def test_kv_cache_patches():
    """Test that KV cache monkey-patches intercept memory operations."""
    extractor = SglangTraceExtractor(
        output_dir="/tmp/test_trace",
        model_name="test-model",
    )

    # Inject mock classes
    import sglang.srt.mem_cache.memory_pool as mp_module
    mp_module.MHATokenToKVPool = MockMHATokenToKVPool
    mp_module.ReqToTokenPool = MockReqToTokenPool

    extractor.install_kv_cache_patches()

    kv_pool = MockMHATokenToKVPool()
    token_pool = MockReqToTokenPool()
    layer = MockRadixAttention(layer_id=3)

    extractor.set_phase("prefill")

    # Test KV cache write
    cache_k = torch.randn(32, 2048, 128, dtype=torch.float16)
    cache_v = torch.randn(32, 2048, 128, dtype=torch.float16)
    loc = torch.arange(32 * 2048)
    kv_pool.set_kv_buffer(layer, loc, cache_k, cache_v)

    # Test KV cache read
    kv_pool.get_kv_buffer(layer_id=3)

    # Test token pool write
    indices = [0, 1, 2]
    values = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    token_pool.write(indices, values)

    # Verify
    assert len(extractor.operations) == 3
    assert extractor.operations[0]["op_type"] == "KV_CACHE_WRITE"
    assert extractor.operations[0]["category"] == "memory"
    assert extractor.operations[0]["layer_name"] == "layer_3"

    assert extractor.operations[1]["op_type"] == "KV_CACHE_READ"
    assert extractor.operations[1]["category"] == "memory"

    assert extractor.operations[2]["op_type"] == "TOKEN_POOL_WRITE"
    assert extractor.operations[2]["category"] == "memory"

    print("KV cache patches test: PASSED")


def test_save_trace():
    """Test trace saving to JSON."""
    extractor = SglangTraceExtractor(
        output_dir="/tmp/test_trace",
        model_name="test-model",
        tp_size=4,
    )

    extractor.set_phase("prefill")
    extractor._record_op("ALLREDUCE", "collective",
                          data_size_bytes=262144,
                          layer_name="layers.0.attn")

    extractor._record_op("KV_CACHE_WRITE", "memory",
                          data_size_bytes=65536,
                          layer_name="layer_0")

    extractor._record_op("COMPUTE_ATTENTION", "compute",
                          data_size_bytes=0,
                          layer_name="layers.0.attn")

    trace_file = extractor.save_trace()

    # Read back and verify
    with open(trace_file) as f:
        data = json.load(f)

    assert data["metadata"]["total_ops"] == 3
    assert data["metadata"]["category_counts"]["collective"] == 1
    assert data["metadata"]["category_counts"]["memory"] == 1
    assert data["metadata"]["category_counts"]["compute"] == 1
    assert data["metadata"]["total_comm_bytes"] == 262144
    assert data["metadata"]["total_memory_bytes"] == 65536

    print("Save trace test: PASSED")
    os.remove(trace_file)


if __name__ == "__main__":
    # Need to ensure sglang module exists for import
    # Create minimal mock structure
    import types
    try:
        import sglang
    except ImportError:
        sglang = types.ModuleType("sglang")
        sys.modules["sglang"] = sglang

    try:
        import sglang.srt
    except (ImportError, AttributeError):
        sglang.srt = types.ModuleType("sglang.srt")
        sys.modules["sglang.srt"] = sglang.srt
        setattr(sglang, "srt", sglang.srt)

    try:
        import sglang.srt.distributed
    except (ImportError, AttributeError):
        sglang.srt.distributed = types.ModuleType("sglang.srt.distributed")
        sys.modules["sglang.srt.distributed"] = sglang.srt.distributed
        setattr(sglang.srt, "distributed", sglang.srt.distributed)

    try:
        import sglang.srt.distributed.parallel_state as ps
    except (ImportError, AttributeError):
        ps = types.ModuleType("sglang.srt.distributed.parallel_state")
        ps.GroupCoordinator = MockGroupCoordinator
        sys.modules["sglang.srt.distributed.parallel_state"] = ps
        setattr(sglang.srt.distributed, "parallel_state", ps)

    try:
        import sglang.srt.mem_cache
    except (ImportError, AttributeError):
        sglang.srt.mem_cache = types.ModuleType("sglang.srt.mem_cache")
        sys.modules["sglang.srt.mem_cache"] = sglang.srt.mem_cache
        setattr(sglang.srt, "mem_cache", sglang.srt.mem_cache)

    try:
        import sglang.srt.mem_cache.memory_pool as mp
    except (ImportError, AttributeError):
        mp = types.ModuleType("sglang.srt.mem_cache.memory_pool")
        mp.MHATokenToKVPool = MockMHATokenToKVPool
        mp.ReqToTokenPool = MockReqToTokenPool
        sys.modules["sglang.srt.mem_cache.memory_pool"] = mp
        setattr(sglang.srt.mem_cache, "memory_pool", mp)

    test_collective_patches()
    test_kv_cache_patches()
    test_save_trace()
    print("\nAll tests PASSED")