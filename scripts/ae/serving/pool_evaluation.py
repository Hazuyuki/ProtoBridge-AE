"""Evaluate a serving configuration with its collective and remote-memory costs."""

from __future__ import annotations

from functools import lru_cache
import math

import pandas as pd

from .serving_roofline import (
    DECODE_TOKENS,
    couple_pool_and_communication,
    decode_roofline,
    interactivity_from_tpot_us,
    kv_tensor_parallel_shards,
    load_model_profile,
    plan_pool_placement,
    pipelined_makespan_us,
    pipelined_progress_time_us,
    chunked_prefill_roofline,
    prefill_roofline,
    remote_memory_service,
    residency,
    strategy_resources,
    time_per_output_token_us,
    token_generation_speed_per_gpu,
)
from .serving_parallelism import (
    ParallelVariant,
    deepep_makespan_us,
    deepep_microbatches,
)
from .topo_grammar import enumerate_128gpu_specs, parametric_specs


# Identical shapes recur at each point of the pool sensitivity sweep.
prefill_roofline = lru_cache(maxsize=None)(prefill_roofline)
chunked_prefill_roofline = lru_cache(maxsize=None)(chunked_prefill_roofline)
decode_roofline = lru_cache(maxsize=None)(decode_roofline)
residency = lru_cache(maxsize=None)(residency)
remote_memory_service = lru_cache(maxsize=None)(remote_memory_service)
strategy_resources = lru_cache(maxsize=None)(strategy_resources)

CONTEXTS = {"128k": 131_072, "1m": 1_048_576}


def _finite(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _strategy_fields(strategy: dict[str, int]) -> tuple[int, int, int, int, int, int, int]:
    return (
        int(strategy["P"]),
        int(strategy["D"]),
        int(strategy["tp_p"]),
        int(strategy["tp_d"]),
        int(strategy["ep"]),
        int(strategy["pp"]),
        int(strategy["replicas"]),
    )


@lru_cache(maxsize=None)
def _base_spec(fabric_gpus: int, spec_id: str):
    if spec_id.startswith("topo"):
        candidates = enumerate_128gpu_specs(128)
    else:
        candidates = parametric_specs(fabric_gpus)
    return next(spec for spec in candidates if spec.spec_id == spec_id)


def _pool_fabric_bandwidth_cap(row: pd.Series, active_gpus: int) -> float | None:
    """Return a topology-specific aggregate pool bandwidth cap in GB/s.

    Existing Case Study I pool paths use NVLink-style fabrics and retain the
    calibrated H200 ingress cap in ``remote_memory_service``. A rail fat tree
    exposes one scale-up link per GPU, so its aggregate pool service must also
    respect that narrower endpoint and bisection bandwidth.
    """
    if str(row.get("family", "")) != "railfattree":
        return None
    base = _base_spec(int(row.get("N", 128)), str(row["spec_id"]))
    active = base.rebuild_at(active_gpus)
    if active is None:
        return active_gpus * float(base.bw_eff_gbps) / 8.0
    return min(
        active_gpus * float(active.bw_eff_gbps),
        float(active.bisection_bw_gbps),
    ) / 8.0


def _evaluate(
    row: pd.Series,
    strategy: dict[str, int],
    variant: ParallelVariant,
    prefill_comm: dict[str, float | str],
    decode_comm: dict[str, float | str],
    kv_transfer_us: float,
    pool_tier: str,
    pool_nodes: int,
    pool_content: str,
    pool_fanout: str,
    parallelism_profile: dict[str, object],
    pool_bandwidth_cap_fn=None,
    decode_steps: int = DECODE_TOKENS,
    prefill_batch: int = 1,
    prefill_chunk_tokens: int | None = None,
    prefill_input_tokens: int | None = None,
    kv_context_tokens: int | None = None,
    prefill_kv_shards: int = 1,
) -> dict[str, object]:
    if decode_steps <= 0:
        raise ValueError("decode_steps must be positive")
    model = str(row["model"])
    configured_context = CONTEXTS[str(row["context"])]
    kv_context = int(kv_context_tokens or configured_context)
    prefill_tokens = int(prefill_input_tokens or kv_context)
    if kv_context <= 0 or prefill_tokens <= 0:
        raise ValueError("prefill and KV-context token counts must be positive")
    if prefill_tokens > kv_context:
        raise ValueError("prefill input cannot exceed the resident KV context")
    prefill_history_tokens = kv_context - prefill_tokens
    batch = int(row["batch"])
    prefill_batch = int(prefill_batch)
    if prefill_batch <= 0:
        raise ValueError("prefill_batch must be positive")
    strategy_name = str(row["strategy"])
    P, D, tp_p, tp_d, ep, pp, explicit_replicas = _strategy_fields(strategy)
    profile = load_model_profile(model)
    resources = strategy_resources(
        strategy_name, P, D, tp_p, tp_d, ep, pp, explicit_replicas
    )

    chunked = prefill_chunk_tokens is not None and int(prefill_chunk_tokens) > 0
    if chunked:
        chunked_result = chunked_prefill_roofline(
            profile,
            prefill_tokens,
            tp_p,
            ep,
            pp,
            batch=prefill_batch,
            pcp=variant.pcp,
            chunk_tokens=int(prefill_chunk_tokens),
            history_context=prefill_history_tokens,
        )
        prefill_compute = chunked_result.roofline
        prefill_chunks_per_request = chunked_result.chunks_per_request
        prefill_total_chunks = chunked_result.total_chunks
        # ``residency`` represents the persistent KV footprint, which remains
        # batch-sized even though activations are processed one chunk at a
        # time. The chunk model changes execution timing, not KV capacity.
        prefill_memory_context = kv_context
        prefill_memory_batch = prefill_batch
    else:
        prefill_compute = prefill_roofline(
            profile,
            prefill_tokens,
            tp_p,
            ep,
            pp,
            batch=prefill_batch,
            pcp=variant.pcp,
            history_context=prefill_history_tokens,
        )
        prefill_chunks_per_request = 1
        prefill_total_chunks = 1
        prefill_memory_context = kv_context
        prefill_memory_batch = prefill_batch
    decode_compute = decode_roofline(
        profile,
        kv_context,
        batch,
        tp_d,
        ep,
        pp,
        decode_steps,
        dcp=variant.dcp,
    )
    prefill_kv_shards = int(prefill_kv_shards)
    if prefill_kv_shards <= 0 or tp_p % prefill_kv_shards:
        raise ValueError("prefill KV context shards must be a positive divisor of TP")
    prefill_kv_tp = max(1, tp_p // prefill_kv_shards)
    prefill_residency = residency(
        profile,
        prefill_memory_context,
        prefill_memory_batch,
        tp_p,
        ep,
        pp,
        weight_tp=tp_p,
        attention_tp=max(1, tp_p // variant.pcp),
        # The serving schedule chooses the persistent layout. Case Study I
        # gathers context shards one layer at a time; that does not replicate
        # every layer's persistent prefix on every PCP rank.
        kv_tp=prefill_kv_tp,
        kv_shards=prefill_kv_shards,
    )
    decode_residency = residency(
        profile,
        kv_context,
        batch,
        tp_d,
        ep,
        pp,
        kv_tp=tp_d,
        kv_shards=variant.dcp,
    )
    effective_replicas = int(resources["effective_replicas"])
    prefill_replicas = int(resources["prefill_replicas"])
    decode_replicas = int(resources["decode_replicas"])
    prefill_kv_copies = (
        kv_tensor_parallel_shards(profile, prefill_kv_tp)
        * prefill_kv_shards
        * pp
        * prefill_replicas
    )
    decode_kv_copies = (
        kv_tensor_parallel_shards(profile, tp_d)
        * pp
        * variant.dcp
        * decode_replicas
    )
    pool_placement = plan_pool_placement(
        profile,
        prefill_residency,
        decode_residency,
        kv_context,
        batch,
        max(prefill_replicas, decode_replicas),
        prefill_kv_copies,
        decode_kv_copies,
        tp_p * ep * pp,
        tp_d * ep * pp,
        pool_tier,
        pool_nodes,
        pool_content,
        decode_steps,
    )
    kv_transfer_us *= 1.0 - pool_placement.kv_handoff_fraction

    bandwidth_cap = pool_bandwidth_cap_fn or (
        lambda active_gpus: _pool_fabric_bandwidth_cap(row, active_gpus)
    )
    prefill_memory = remote_memory_service(
        profile,
        prefill_residency,
        "prefill",
        prefill_memory_context,
        prefill_memory_batch,
        int(resources["active_p_gpus"]),
        pool_tier,
        pool_nodes,
        pool_fanout,
        pool_content,
        pool_bandwidth_cap_gbps=bandwidth_cap(
            int(resources["active_p_gpus"])
        ),
        pool_placement=pool_placement,
        kv_storage_copies=prefill_kv_copies,
    )
    decode_memory = remote_memory_service(
        profile,
        decode_residency,
        "decode",
        kv_context,
        batch,
        int(resources["active_d_gpus"]),
        pool_tier,
        pool_nodes,
        pool_fanout,
        pool_content,
        decode_tokens=decode_steps,
        pool_bandwidth_cap_gbps=bandwidth_cap(
            int(resources["active_d_gpus"])
        ),
        pool_placement=pool_placement,
        kv_storage_copies=decode_kv_copies,
    )
    feasible = prefill_memory.feasible and decode_memory.feasible

    prefill_ep_dispatch = float(prefill_comm["ep_dispatch_us"])
    prefill_ep_combine = float(prefill_comm["ep_combine_us"])
    decode_ep_dispatch = float(decode_comm["ep_dispatch_us"])
    decode_ep_combine = float(decode_comm["ep_combine_us"])
    use_deepep = variant.moe_backend == "deepep" and (
        prefill_ep_dispatch + prefill_ep_combine + decode_ep_dispatch + decode_ep_combine
    ) > 0
    if use_deepep and not chunked:
        prefill_microbatches = deepep_microbatches(
            "prefill",
            prefill_tokens * prefill_batch,
            prefill_batch,
            parallelism_profile,
        )
        decode_microbatches = deepep_microbatches(
            "decode", batch * decode_steps, batch, parallelism_profile
        )
        prefill_core = deepep_makespan_us(
            prefill_compute.nonexpert_latency_us,
            prefill_compute.expert_latency_us,
            prefill_ep_dispatch,
            prefill_ep_combine,
            prefill_microbatches,
        )
        decode_core = deepep_makespan_us(
            decode_compute.nonexpert_latency_us,
            decode_compute.expert_latency_us,
            decode_ep_dispatch,
            decode_ep_combine,
            decode_microbatches,
        )
    elif chunked:
        # The chunked roofline already accounts for the aggregate chunk
        # pipeline. Keep DeepEP dispatch and combine on that same path.
        prefill_microbatches = prefill_total_chunks
        decode_microbatches = (
            deepep_microbatches(
                "decode", batch * decode_steps, batch, parallelism_profile
            )
            if use_deepep
            else 1
        )
        prefill_core = (
            prefill_compute.latency_us
            + prefill_ep_dispatch
            + prefill_ep_combine
        )
        if use_deepep:
            decode_core = deepep_makespan_us(
                decode_compute.nonexpert_latency_us,
                decode_compute.expert_latency_us,
                decode_ep_dispatch,
                decode_ep_combine,
                decode_microbatches,
            )
        else:
            decode_core = (
                decode_compute.latency_us
                + decode_ep_dispatch
                + decode_ep_combine
            )
    else:
        prefill_microbatches = 1
        decode_microbatches = 1
        prefill_core = (
            prefill_compute.latency_us + prefill_ep_dispatch + prefill_ep_combine
        )
        decode_core = (
            decode_compute.latency_us + decode_ep_dispatch + decode_ep_combine
        )

    prefill_comm_base_us = float(prefill_comm["total_us"])
    decode_comm_base_us = float(decode_comm["total_us"])
    prefill_other_comm = float(prefill_comm["other_us"])
    decode_other_comm = float(decode_comm["other_us"])
    prefill_fabric_cap = bandwidth_cap(int(resources["active_p_gpus"]))
    decode_fabric_cap = bandwidth_cap(int(resources["active_d_gpus"]))
    prefill_comm_us, prefill_memory_completion_us = couple_pool_and_communication(
        prefill_comm_base_us,
        prefill_memory,
        float(prefill_fabric_cap or 0.0),
    )
    decode_comm_us, decode_memory_completion_us = couple_pool_and_communication(
        decode_comm_base_us,
        decode_memory,
        float(decode_fabric_cap or 0.0),
    )
    prefill_pool_contention = prefill_comm_us - prefill_comm_base_us
    decode_pool_contention = decode_comm_us - decode_comm_base_us
    prefill_other_comm += prefill_pool_contention
    decode_other_comm += decode_pool_contention
    prefill_pipeline_items = (
        prefill_total_chunks if chunked else profile.layers
    )
    prefill_stages_us = [
        prefill_core + prefill_other_comm,
        prefill_memory_completion_us,
        kv_transfer_us,
    ]
    prefill_phase_us = pipelined_makespan_us(
        prefill_stages_us[:2],
        prefill_pipeline_items,
    )
    prefill_total_us = pipelined_makespan_us(
        prefill_stages_us,
        prefill_pipeline_items,
    )
    if chunked:
        # Requests enter the offline chunk scheduler in request order. Their
        # final chunks therefore occupy positions k, 2k, ..., Bk, where k is
        # the number of chunks per request and B is the per-replica batch.
        mean_request_completion_item = (
            prefill_chunks_per_request * (prefill_batch + 1) / 2.0
        )
        ttft = pipelined_progress_time_us(
            prefill_stages_us,
            prefill_total_chunks,
            mean_request_completion_item,
        )
    else:
        ttft = pipelined_makespan_us(
            [
                prefill_core + prefill_other_comm,
                prefill_memory_completion_us,
                kv_transfer_us,
            ],
            profile.layers,
        )
        prefill_total_us = ttft
    ttft_serial = (
        prefill_compute.latency_us
        + prefill_comm_us
        + prefill_memory_completion_us
        + kv_transfer_us
    )
    decode_serial = (
        decode_compute.latency_us + decode_comm_us + decode_memory_completion_us
    )
    decode_e2e = decode_other_comm + pipelined_makespan_us(
        [decode_core, decode_memory_completion_us],
        profile.layers * decode_steps,
    )
    tpot_us = time_per_output_token_us(decode_e2e, decode_steps)
    interactivity_per_s = (
        interactivity_from_tpot_us(tpot_us) if feasible else 0.0
    )
    configured_gpus = _finite(row.get("N"), 0.0)
    if configured_gpus <= 0:
        configured_gpus = float(resources["configured_gpus"])
    tgs = (
        token_generation_speed_per_gpu(
            effective_replicas,
            batch,
            decode_steps,
            decode_e2e,
            configured_gpus,
        )
        if feasible
        else 0.0
    )

    return {
        "P": P,
        "D": D,
        "tp_p": tp_p,
        "tp_d": tp_d,
        "pcp": variant.pcp,
        "dcp": variant.dcp,
        "parallel_config": variant.label,
        "ep": ep,
        "pp": pp,
        "moe_backend": variant.moe_backend,
        "deepep_prefill_mode": (
            str(parallelism_profile["deepep"]["prefill_mode"])
            if use_deepep
            else "none"
        ),
        "deepep_decode_mode": (
            str(parallelism_profile["deepep"]["decode_mode"])
            if use_deepep
            else "none"
        ),
        "deepep_prefill_microbatches": prefill_microbatches,
        "deepep_decode_microbatches": decode_microbatches,
        "replicas": explicit_replicas,
        "effective_replicas": effective_replicas,
        "prefill_replicas": prefill_replicas,
        "decode_replicas": decode_replicas,
        "prefill_batch": prefill_batch,
        "decode_batch": batch,
        "prefill_input_tokens": prefill_tokens,
        "prefill_history_tokens": prefill_history_tokens,
        "kv_context_tokens": kv_context,
        "strategy_mode": "disaggregated" if resources["disaggregated"] else "monolithic",
        "active_p_gpus": int(resources["active_p_gpus"]),
        "active_d_gpus": int(resources["active_d_gpus"]),
        "configured_p_gpus": int(resources["configured_p_gpus"]),
        "configured_d_gpus": int(resources["configured_d_gpus"]),
        "unused_p_gpus": int(resources["unused_p_gpus"]),
        "unused_d_gpus": int(resources["unused_d_gpus"]),
        "prefill_compute_us": prefill_compute.latency_us,
        "prefill_chunk_tokens": (
            int(prefill_chunk_tokens) if chunked else 0
        ),
        "prefill_chunks_per_request": prefill_chunks_per_request,
        "prefill_total_chunks": prefill_total_chunks,
        "prefill_phase_us": prefill_phase_us,
        "prefill_total_us": prefill_total_us,
        "prefill_compute_floor_us": prefill_compute.compute_bound_us,
        "prefill_hbm_floor_us": prefill_compute.hbm_bound_us,
        "prefill_flops": prefill_compute.flops,
        "prefill_hbm_bytes": prefill_compute.hbm_bytes,
        "prefill_comm_us": prefill_comm_us,
        "prefill_pool_contention_us": prefill_pool_contention,
        "prefill_other_comm_us": prefill_other_comm,
        "prefill_bulk_us": float(prefill_comm["bulk_us"]),
        "prefill_aux_comm_us": float(prefill_comm["auxiliary_us"]),
        "prefill_pcp_comm_us": float(prefill_comm["pcp_us"]),
        "prefill_pcp_output_us": float(prefill_comm["pcp_output_us"]),
        "prefill_pcp_kv_us": float(prefill_comm["pcp_kv_us"]),
        "prefill_ep_dispatch_us": prefill_ep_dispatch,
        "prefill_ep_combine_us": prefill_ep_combine,
        "prefill_core_us": prefill_core,
        "prefill_comm_source": str(prefill_comm["source"]),
        "prefill_memory_us": prefill_memory.latency_us,
        "prefill_memory_completion_us": prefill_memory_completion_us,
        "prefill_pool_memory_us": prefill_memory.pool_latency_us,
        "prefill_pool_transfer_gb": prefill_memory.pool_transfer_gb,
        "prefill_pool_bandwidth_gbps": prefill_memory.pool_bandwidth_gbps,
        "prefill_host_memory_us": prefill_memory.host_latency_us,
        "kv_transfer_us": kv_transfer_us,
        "ttft_no_overlap_us": ttft_serial,
        "ttft_us": ttft if feasible else math.inf,
        "tpot_us": tpot_us if feasible else math.inf,
        "interactivity_per_s": interactivity_per_s,
        # Compatibility alias for older result readers. Interactivity is now
        # defined from TPOT, so this field no longer contains TTFT.
        "interactivity_us": tpot_us if feasible else math.inf,
        "decode_compute_us": decode_compute.latency_us,
        "decode_compute_floor_us": decode_compute.compute_bound_us,
        "decode_hbm_floor_us": decode_compute.hbm_bound_us,
        "decode_flops": decode_compute.flops,
        "decode_hbm_bytes": decode_compute.hbm_bytes,
        "decode_comm_us": decode_comm_us,
        "decode_pool_contention_us": decode_pool_contention,
        "decode_other_comm_us": decode_other_comm,
        "decode_dcp_comm_us": float(decode_comm["dcp_us"]),
        "decode_dcp_query_us": float(decode_comm["dcp_query_us"]),
        "decode_dcp_lse_us": float(decode_comm["dcp_lse_us"]),
        "decode_dcp_output_us": float(decode_comm["dcp_output_us"]),
        "decode_ep_dispatch_us": decode_ep_dispatch,
        "decode_ep_combine_us": decode_ep_combine,
        "decode_core_us": decode_core,
        "decode_comm_source": str(decode_comm["source"]),
        "decode_memory_us": decode_memory.latency_us,
        "decode_memory_completion_us": decode_memory_completion_us,
        "decode_pool_memory_us": decode_memory.pool_latency_us,
        "decode_pool_transfer_gb": decode_memory.pool_transfer_gb,
        "decode_pool_bandwidth_gbps": decode_memory.pool_bandwidth_gbps,
        "decode_host_memory_us": decode_memory.host_latency_us,
        "decode_no_overlap_us": decode_serial,
        "d_decode_us": decode_e2e if feasible else math.inf,
        "tgs_tok_s": tgs,
        "prefill_mem_needs_gb": prefill_residency.total_gb,
        "prefill_mem_overflow_gb": prefill_residency.overflow_gb,
        "decode_mem_needs_gb": decode_residency.total_gb,
        "mem_overflow_gb": decode_residency.overflow_gb,
        "pool_storage_gb": max(
            prefill_memory.pool_storage_gb, decode_memory.pool_storage_gb
        ),
        "pool_required_gb": pool_placement.required_gb,
        "pool_kv_handoff_fraction": pool_placement.kv_handoff_fraction,
        "host_storage_gb_per_gpu": max(
            prefill_memory.host_storage_gb_per_gpu,
            decode_memory.host_storage_gb_per_gpu,
        ),
        "memory_service": decode_memory.service,
        "overlap_policy": (
            "roofline+pcp+dcp+deepep+layer-prefetch+kv-pipeline"
            if use_deepep
            else "roofline+pcp+dcp+layer-prefetch+kv-pipeline"
        ),
        "status": "ok" if feasible else "mem_infeasible",
    }
