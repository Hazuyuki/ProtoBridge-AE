#!/usr/bin/env python3
"""Focused invariants for the serving roofline and overlap model."""

import math

from serving_roofline import (
    HOST_DRAM_BW_GBPS,
    HOST_DRAM_CAPACITY_GB,
    HOST_DRAM_LATENCY_US,
    SSD_BW_GBPS,
    SSD_CAPACITY_GB,
    SSD_LATENCY_US,
    RemoteMemoryResult,
    couple_pool_and_communication,
    decode_roofline,
    chunked_prefill_roofline,
    kv_tensor_parallel_shards,
    load_model_profile,
    plan_pool_placement,
    pipelined_makespan_us,
    pipelined_progress_time_us,
    prefill_roofline,
    remote_memory_service,
    residency,
    sparse_layer_kv_read_fraction,
    sparse_overflow_read_fraction,
    strategy_resources,
)
from memory_hierarchy import (
    HOST_DRAM_BW_GBPS as LEGACY_HOST_DRAM_BW_GBPS,
    HOST_DRAM_CAP_GB as LEGACY_HOST_DRAM_CAP_GB,
    HOST_DRAM_LAT_US as LEGACY_HOST_DRAM_LAT_US,
    SSD_BW_GBPS as LEGACY_SSD_BW_GBPS,
    SSD_CAP_GB as LEGACY_SSD_CAP_GB,
    SSD_LAT_US as LEGACY_SSD_LAT_US,
)
from pool_params import STORAGE_TIERS
from serving_parallelism import (
    deepep_makespan_us,
    parallel_variants,
)
from pdsplit_strategies import STRATEGIES


def test_context_and_batch_scaling() -> None:
    profile = load_model_profile("deepseek-v3")
    short = prefill_roofline(profile, 131_072, 128)
    long = prefill_roofline(profile, 1_048_576, 128)
    assert long.latency_us > short.latency_us
    batch_64 = prefill_roofline(profile, 131_072, 128, batch=64)
    assert math.isclose(batch_64.flops, 64.0 * short.flops, rel_tol=1e-12)
    assert batch_64.latency_us > short.latency_us
    d1 = decode_roofline(profile, 131_072, 1, 32)
    d32 = decode_roofline(profile, 131_072, 32, 32)
    assert d32.latency_us > d1.latency_us


def test_chunked_prefill_accounts_for_the_full_batch() -> None:
    profile = load_model_profile("glm-5.2")
    full = prefill_roofline(profile, 1_048_576, 16, batch=32, pcp=8)
    chunked = chunked_prefill_roofline(
        profile, 1_048_576, 16, batch=32, pcp=8, chunk_tokens=8192
    )
    assert chunked.total_chunks == 32 * 128
    assert chunked.roofline.flops == full.flops
    assert chunked.roofline.latency_us >= full.latency_us


def test_prefill_can_query_a_resident_kv_prefix() -> None:
    profile = load_model_profile("qwen3-235b")
    input_tokens = 8192
    kv_context = 1_048_576
    isolated = prefill_roofline(profile, input_tokens, 32)
    prefixed = prefill_roofline(
        profile,
        input_tokens,
        32,
        history_context=kv_context - input_tokens,
    )
    full = prefill_roofline(profile, kv_context, 32)
    assert isolated.flops < prefixed.flops < full.flops

    chunked = chunked_prefill_roofline(
        profile,
        input_tokens,
        32,
        chunk_tokens=8192,
        history_context=kv_context - input_tokens,
    )
    assert chunked.chunks_per_request == 1
    assert chunked.roofline.flops == prefixed.flops


def test_pipeline_parallelism_uses_chunk_overlap() -> None:
    profile = load_model_profile("glm-5.2")
    serial = chunked_prefill_roofline(
        profile, 1_048_576, 16, pp=1, batch=32, chunk_tokens=8192
    )
    pipelined = chunked_prefill_roofline(
        profile, 1_048_576, 16, pp=4, batch=32, chunk_tokens=8192
    )
    assert pipelined.roofline.latency_us < serial.roofline.latency_us


def test_prefill_residency_counts_synchronous_batch() -> None:
    profile = load_model_profile("glm-5.2")
    batch_one = residency(profile, 1_048_576, 1, 16, kv_tp=1)
    batch_eight = residency(profile, 1_048_576, 8, 16, kv_tp=1)
    assert batch_eight.nonexpert_weight_gb == batch_one.nonexpert_weight_gb
    assert batch_eight.expert_weight_gb == batch_one.expert_weight_gb
    assert math.isclose(batch_eight.kv_gb, 8.0 * batch_one.kv_gb, rel_tol=1e-12)
    assert batch_eight.overflow_gb > batch_one.overflow_gb


def test_parallelism_and_memory() -> None:
    profile = load_model_profile("glm-5.2")
    # ``first_k_dense_replace`` describes MoE/FFN placement.  GLM-5.2 uses
    # DSA attention in every layer, with only the configured full indexers
    # running the indexer and TopK path.
    assert profile.dense_layers == 3
    assert profile.dense_attention_layers == 0
    assert profile.sparse_layers == 78
    assert profile.dsa_indexer_layers == 21
    assert profile.kv_per_token_bytes == 95_232.0
    tp8 = decode_roofline(profile, 1_048_576, 32, 8)
    tp32 = decode_roofline(profile, 1_048_576, 32, 32)
    assert tp32.latency_us < tp8.latency_us
    small = residency(profile, 131_072, 1, 32)
    large = residency(profile, 1_048_576, 512, 32)
    assert large.overflow_gb > small.overflow_gb


def test_overlap_bounds() -> None:
    stages = [100.0, 50.0, 20.0]
    pipelined = pipelined_makespan_us(stages, 10)
    assert max(stages) <= pipelined <= sum(stages)
    assert pipelined_makespan_us(stages, 1) == sum(stages)


def test_pipeline_progress_matches_mean_request_completion() -> None:
    stages = [100.0, 50.0]
    completions = [
        pipelined_progress_time_us(stages, 4, item)
        for item in range(1, 5)
    ]
    mean_completion = pipelined_progress_time_us(stages, 4, 2.5)
    assert math.isclose(
        mean_completion,
        sum(completions) / len(completions),
        rel_tol=1e-12,
    )
    assert mean_completion < pipelined_makespan_us(stages, 4)


def test_internal_replication() -> None:
    resources = strategy_resources("tp8_full", 128, 128, 8, 8, 1, 1, 1)
    assert resources["effective_replicas"] == 16
    pd = strategy_resources("pddp_8_8_x8", 8, 8, 8, 8, 1, 1, 8)
    assert pd["effective_replicas"] == 8
    assert pd["disaggregated"]


def test_disaggregated_phase_replica_counts_are_independent() -> None:
    resources = strategy_resources(
        "pd_ind_tp8x12_tp8x4",
        96,
        32,
        8,
        8,
        1,
        1,
        1,
    )
    assert resources["prefill_replicas"] == 12
    assert resources["decode_replicas"] == 4
    assert resources["active_p_gpus"] == 96
    assert resources["active_d_gpus"] == 32
    assert resources["unused_p_gpus"] == 0
    assert resources["unused_d_gpus"] == 0


def test_every_strategy_fits_the_128_gpu_budget() -> None:
    for name, strategy in STRATEGIES.items():
        group_p = strategy["tp_p"] * strategy["ep"] * strategy["pp"]
        group_d = strategy["tp_d"] * strategy["ep"] * strategy["pp"]
        if (strategy["P"] < group_p or strategy["D"] < group_d
                or strategy["P"] % group_p or strategy["D"] % group_d):
            # Legacy candidates may be enumerated, but partial groups must be
            # rejected before evaluation rather than counted as feasible.
            import pytest
            with pytest.raises(ValueError, match="partial TP"):
                strategy_resources(name, strategy["P"], strategy["D"],
                                   strategy["tp_p"], strategy["tp_d"], strategy["ep"],
                                   strategy["pp"], strategy["replicas"])
            continue
        resources = strategy_resources(
            name,
            strategy["P"],
            strategy["D"],
            strategy["tp_p"],
            strategy["tp_d"],
            strategy["ep"],
            strategy["pp"],
            strategy["replicas"],
        )
        used = (
            resources["active_p_gpus"] + resources["active_d_gpus"]
            if resources["disaggregated"]
            else resources["active_p_gpus"]
        )
        assert used <= 128, (name, strategy, resources)
        assert strategy["P"] % resources["group_p"] == 0
        assert strategy["D"] % resources["group_d"] == 0


def test_residency_overflow_is_component_consistent() -> None:
    for model_name in ("deepseek-v3", "glm-5.2", "qwen3-235b"):
        profile = load_model_profile(model_name)
        for strategy in STRATEGIES.values():
            for batch in (1, 32, 512):
                prefill = residency(
                    profile,
                    1_048_576,
                    batch,
                    strategy["tp_p"],
                    strategy["ep"],
                    strategy["pp"],
                )
                decode = residency(
                    profile,
                    1_048_576,
                    batch,
                    strategy["tp_d"],
                    strategy["ep"],
                    strategy["pp"],
                )
                for value in (prefill, decode):
                    expected = max(0.0, value.total_gb - 141.0)
                    assert math.isclose(
                        value.overflow_gb, expected, rel_tol=1e-12, abs_tol=1e-10
                    )


def test_pool_does_not_charge_an_unused_access_path() -> None:
    profile = load_model_profile("glm-5.2")
    placement = residency(profile, 131_072, 1, 128)
    no_pool = remote_memory_service(
        profile, placement, "decode", 131_072, 1, 128
    )
    unused_pool = remote_memory_service(
        profile,
        placement,
        "decode",
        131_072,
        1,
        128,
        "hbf",
        1,
        "sidecar",
        "kv",
    )
    assert unused_pool.pool_transfer_gb == 0.0
    assert unused_pool.pool_latency_us == 0.0
    assert math.isclose(unused_pool.latency_us, no_pool.latency_us)


def test_context_parallelism() -> None:
    profile = load_model_profile("deepseek-v3")
    pcp1 = prefill_roofline(profile, 131_072, 128, pcp=1)
    pcp4 = prefill_roofline(profile, 131_072, 128, pcp=4)
    assert pcp4.nonexpert_compute_us == pcp1.nonexpert_compute_us
    assert pcp4.nonexpert_hbm_us > pcp1.nonexpert_hbm_us
    base_prefill_mem = residency(profile, 131_072, 1, 128)
    pcp4_prefill_mem = residency(
        profile,
        131_072,
        1,
        128,
        weight_tp=128,
        attention_tp=32,
        kv_tp=32,
    )
    expected_attention_replication_gb = (
        profile.attention_weight_params * (1.0 / 32.0 - 1.0 / 128.0) / 1e9
    )
    assert math.isclose(
        pcp4_prefill_mem.nonexpert_weight_gb
        - base_prefill_mem.nonexpert_weight_gb,
        expected_attention_replication_gb,
        rel_tol=1e-12,
    )
    assert pcp4_prefill_mem.kv_gb == base_prefill_mem.kv_gb

    # PCP shortens the prefill attention query, but the external serving
    # model keeps the persistent KV cache at the original TP placement.
    qwen = load_model_profile("qwen3-235b")
    qwen_pcp1 = residency(
        qwen, 1_048_576, 32, 8, weight_tp=8, attention_tp=8, kv_tp=8
    )
    qwen_pcp4 = residency(
        qwen, 1_048_576, 32, 8, weight_tp=8, attention_tp=2, kv_tp=8
    )
    assert math.isclose(qwen_pcp4.kv_gb, qwen_pcp1.kv_gb, rel_tol=1e-12)

    dcp1 = decode_roofline(profile, 1_048_576, 32, 128, dcp=1)
    dcp8 = decode_roofline(profile, 1_048_576, 32, 128, dcp=8)
    assert dcp8.nonexpert_hbm_us < dcp1.nonexpert_hbm_us
    base_mem = residency(profile, 1_048_576, 32, 128, kv_shards=1)
    dcp_mem = residency(profile, 1_048_576, 32, 128, kv_shards=8)
    assert kv_tensor_parallel_shards(profile, 128) == 1
    assert dcp_mem.kv_gb == base_mem.kv_gb / 8

    qwen = load_model_profile("qwen3-235b")
    assert kv_tensor_parallel_shards(qwen, 2) == 2
    assert kv_tensor_parallel_shards(qwen, 16) == 4
    qwen_base = residency(qwen, 131_072, 32, 16)
    qwen_dcp = residency(qwen, 131_072, 32, 16, kv_shards=4)
    assert qwen_dcp.kv_gb == qwen_base.kv_gb / 4


def test_sparse_overflow_and_host_tiering() -> None:
    profile = load_model_profile("glm-5.2")
    context = 1_048_576
    placement = residency(
        profile,
        context,
        512,
        16,
        kv_tp=16,
        kv_shards=16,
    )
    assert math.isclose(
        sparse_overflow_read_fraction(profile, context),
        sparse_layer_kv_read_fraction(profile, context),
        rel_tol=1e-12,
    )
    service = remote_memory_service(
        profile,
        placement,
        "decode",
        context,
        512,
        16,
    )
    assert service.host_storage_gb_per_gpu > 256.0
    assert service.service == "host-dram+ssd"
    assert service.host_latency_us > 0


def test_controlled_pool_capacity_and_service() -> None:
    profile = load_model_profile("glm-5.2")
    context = 1_048_576
    per_replica_batch = 64
    replicas = 8
    assert per_replica_batch * replicas == 512
    placement = residency(
        profile,
        context,
        per_replica_batch,
        16,
        kv_tp=16,
        kv_shards=16,
    )
    no_pool = remote_memory_service(
        profile,
        placement,
        "decode",
        context,
        per_replica_batch,
        128,
    )
    undersized_pool = remote_memory_service(
        profile,
        placement,
        "decode",
        context,
        per_replica_batch,
        128,
        "hbf",
        32,
        "sidecar",
        "kv",
    )
    selected_pool = remote_memory_service(
        profile,
        placement,
        "decode",
        context,
        per_replica_batch,
        128,
        "hbf",
        46,
        "sidecar",
        "kv",
    )
    assert no_pool.service == "host-dram+ssd"
    assert undersized_pool.feasible
    assert undersized_pool.service == "hbf+host-dram"
    assert math.isclose(undersized_pool.pool_storage_gb, 32 * 1024)
    assert selected_pool.feasible
    assert selected_pool.service == "hbf"
    assert selected_pool.pool_storage_gb > 32 * 1024
    assert selected_pool.pool_storage_gb <= 46 * 1024
    assert selected_pool.latency_us < undersized_pool.latency_us
    assert selected_pool.latency_us < no_pool.latency_us


def test_shared_pool_counts_unique_glm_kv_shards() -> None:
    profile = load_model_profile("glm-5.2")
    context = 1_048_576
    batch = 32
    prefill = residency(
        profile,
        context,
        batch,
        16,
        weight_tp=16,
        attention_tp=1,
        kv_tp=1,
    )
    decode = residency(
        profile,
        context,
        batch,
        16,
        kv_tp=16,
        kv_shards=16,
    )
    placement = plan_pool_placement(
        profile,
        prefill,
        decode,
        context,
        batch,
        8,
        8,
        128,
        16,
        16,
        "hbf",
        46,
        "kv",
        1023,
    )
    assert 24_000 < placement.required_gb < 26_000
    assert placement.storage_gb == placement.required_gb
    assert placement.storage_gb < 46 * 1024
    assert 0.95 < placement.kv_handoff_fraction < 1.0


def test_pool_traffic_delays_shared_communication() -> None:
    memory = RemoteMemoryResult(
        latency_us=50.0,
        pool_latency_us=50.0,
        host_latency_us=0.0,
        pool_storage_gb=1.0,
        host_storage_gb_per_gpu=0.0,
        feasible=True,
        service="hbf",
        pool_transfer_gb=0.05,
        pool_bandwidth_gbps=1000.0,
    )
    communication, memory_completion = couple_pool_and_communication(
        100.0,
        memory,
        fabric_bandwidth_gbps=1000.0,
    )
    assert communication > 100.0
    assert memory_completion >= memory.latency_us
    assert math.isclose(communication, 128.57142857142858)
    assert math.isclose(memory_completion, 150.0)

    host_only = RemoteMemoryResult(
        latency_us=200.0,
        pool_latency_us=0.0,
        host_latency_us=200.0,
        pool_storage_gb=0.0,
        host_storage_gb_per_gpu=1.0,
        feasible=True,
        service="host-dram",
    )
    communication, _ = couple_pool_and_communication(
        100.0,
        host_only,
        fabric_bandwidth_gbps=1000.0,
    )
    assert communication == 100.0


def test_case1_memory_profile_provenance() -> None:
    assert (
        HOST_DRAM_BW_GBPS,
        HOST_DRAM_LATENCY_US,
        HOST_DRAM_CAPACITY_GB,
    ) == (
        LEGACY_HOST_DRAM_BW_GBPS,
        LEGACY_HOST_DRAM_LAT_US,
        LEGACY_HOST_DRAM_CAP_GB,
    )
    # The active model follows Table IV of the supplied paper; the old
    # memory_hierarchy SSD constants (7 GB/s, 100 us, 4096 GB) are historical.
    assert (SSD_BW_GBPS, SSD_LATENCY_US, SSD_CAPACITY_GB) == (6.8, 80.0, 3840.0)
    expected = {
        "lpddr5x": (480.0, 335.0, 1_000),
        "nvme_ssd": (30_720.0, 14.0, 60_000),
        "hbf": (1_024.0, 3_200.0, 20_000),
    }
    for name, (capacity, bandwidth, latency) in expected.items():
        tier = STORAGE_TIERS[name]
        assert (tier["capacity_gb"], tier["read_bw_gbps"], tier["read_latency_ns"]) == (
            capacity,
            bandwidth,
            latency,
        )
        for field in ("capacity_gb", "read_bw_gbps", "read_latency_ns"):
            reference = tier["refs"][field]
            assert isinstance(reference, dict)
            assert reference["source"] == (
                "Making Protocol Effects Explicit: LLM-to-Packet Simulation for Superpod Interconnect Exploration"
            )
            assert reference["table"] == "IV"
            assert reference["sha256"] == "899e9816854976a268caf8648f28bfeb6745625698240a26637d445ce68f1cb9"


def test_parallel_variants_and_deepep() -> None:
    profile = load_model_profile("deepseek-v3")
    variants = parallel_variants(STRATEGIES["tp_full"], profile)
    assert any(variant.pcp == 16 and variant.dcp == 16 for variant in variants)
    qwen = load_model_profile("qwen3-235b")
    qwen_variants = parallel_variants(STRATEGIES["tp_full"], qwen)
    assert max(variant.dcp for variant in qwen_variants) == 16
    tp8_qwen = parallel_variants(STRATEGIES["tp8_full"], qwen)
    assert max(variant.dcp for variant in tp8_qwen) == 2
    serial = deepep_makespan_us(100.0, 50.0, 30.0, 20.0, 1)
    overlapped = deepep_makespan_us(100.0, 50.0, 30.0, 20.0, 4)
    assert serial == 200.0
    assert max(100.0, 50.0, 30.0, 20.0) <= overlapped < serial


if __name__ == "__main__":
    test_context_and_batch_scaling()
    test_prefill_residency_counts_synchronous_batch()
    test_parallelism_and_memory()
    test_overlap_bounds()
    test_internal_replication()
    test_context_parallelism()
    test_sparse_overflow_and_host_tiering()
    test_controlled_pool_capacity_and_service()
    test_shared_pool_counts_unique_glm_kv_shards()
    test_pool_traffic_delays_shared_communication()
    test_case1_memory_profile_provenance()
    test_parallel_variants_and_deepep()
    print("serving roofline tests passed")
