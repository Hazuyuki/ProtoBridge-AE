#!/usr/bin/env python3
"""Regenerate pool and reach-aware DSE metrics with end-to-end serving time."""

from __future__ import annotations

import argparse
from functools import lru_cache
import gc
import glob
import math
from pathlib import Path
import sys

import pandas as pd


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from pdsplit_strategies import STRATEGIES  # noqa: E402
from calibrate_decode_allreduce import (  # noqa: E402
    load_direct_results as load_decode_allreduce_results,
    task_for_config as decode_allreduce_task,
)
from prefill_bulk_model import load_profile as load_prefill_profile  # noqa: E402
from prefill_bulk_model import (  # noqa: E402
    predict_allreduce_us,
    predict_collective_us,
)
from scale_pdsplit_strategies import scale_strategies  # noqa: E402
from serving_roofline import (  # noqa: E402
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
from serving_parallelism import (  # noqa: E402
    ParallelVariant,
    deepep_makespan_us,
    deepep_microbatches,
    load_parallelism_profile,
    parallel_variants,
)
from topo_grammar import LINK_TECH_MAP, enumerate_128gpu_specs, parametric_specs  # noqa: E402


# The sweep reuses the same model, context, and parallel shapes across many
# pool and topology candidates. Cache the shape-only roofline calculations in
# this module as well as in the Case I driver.
prefill_roofline = lru_cache(maxsize=None)(prefill_roofline)
chunked_prefill_roofline = lru_cache(maxsize=None)(chunked_prefill_roofline)
decode_roofline = lru_cache(maxsize=None)(decode_roofline)
residency = lru_cache(maxsize=None)(residency)


CONTEXTS = {"128k": 131_072, "1m": 1_048_576}
POOL_INPUT = REPO / "configs/results/pool_dse/pool_dse_candidates_full.csv"
POOL_OUTPUT = REPO / "configs/results/pool_dse/pool_dse_sweep_e2e.csv"
G4_INPUT = REPO / "configs/results/pdsplit_longctx/pdsplit_longctx_sweep.csv"
SCALE_INPUT_GLOB = str(
    REPO / "configs/results/scale_oe_dse/scale_oe_pdsplit_sweep_*_*.csv"
)
SCALE_OUTPUT_DIR = REPO / "configs/results/scale_oe_dse"
EP_EXCHANGES_PER_LAYER = 2


def _finite(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _base_communication() -> tuple[dict[tuple[str, str, int, str, str], pd.Series], dict[tuple[str, str, str, str], pd.Series]]:
    frame = pd.read_csv(G4_INPUT)
    frame = frame[frame["status"] == "ok"].copy()
    exact: dict[tuple[str, str, int, str, str], pd.Series] = {}
    batch_one: dict[tuple[str, str, str, str], pd.Series] = {}
    for _, row in frame.iterrows():
        key = (
            str(row["model"]),
            str(row["context"]),
            int(row["batch"]),
            str(row["strategy"]),
            str(row["spec_id"]),
        )
        exact[key] = row
        if int(row["batch"]) == 1:
            batch_one[(key[0], key[1], key[3], key[4])] = row
    return exact, batch_one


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


def _prefill_communication(
    row: pd.Series,
    strategy: dict[str, int],
    raw_prefill_us: float,
    bulk_profile: dict[str, object],
    fabric_gpus: int,
    pcp: int,
) -> dict[str, float | str]:
    """Build the prefill communication schedule for one PCP choice."""
    model = load_model_profile(str(row["model"]))
    context = CONTEXTS[str(row["context"])]
    tp_p = int(strategy["tp_p"])
    ep = int(strategy["ep"])
    if tp_p % pcp:
        raise ValueError(f"PCP={pcp} must divide tp_p={tp_p}")
    attention_tp = max(1, tp_p // pcp)
    full_size = 2 * context * model.hidden * 2
    base = _base_spec(fabric_gpus, str(row["spec_id"]))
    source_spec = base.rebuild_at(tp_p) or base
    bulk_spec = base.rebuild_at(attention_tp) or base
    local_size = max(1, full_size // pcp)
    bulk_one = predict_allreduce_us(
        bulk_spec, local_size, attention_tp, bulk_profile
    )

    # Recover the auxiliary communication already present in the source sweep.
    # Both source DSEs used this aggregate-bandwidth expression for the prefill
    # AllReduce, so subtracting it leaves their AllToAll and P2P terms intact.
    per_gpu = float(source_spec.bw_eff_gbps) if source_spec.bw_eff_gbps > 0 else 1.0
    bisection = max(
        float(source_spec.bisection_bw_gbps),
        float(LINK_TECH_MAP[source_spec.link_tech]["bw_gbps"]),
    )
    aggregate = min(tp_p * per_gpu, bisection)
    old_bulk_one = 2.0 * full_size / (aggregate * 1_000.0)
    old_bulk_total = old_bulk_one * model.layers
    source_auxiliary = max(0.0, raw_prefill_us - old_bulk_total)

    ep_one = 0.0
    if ep > 1:
        ep_spec = base.rebuild_at(ep) or base
        ep_bytes = max(1, 2 * context * model.hidden * 2 // (ep * pcp))
        ep_bisection = max(
            float(ep_spec.bisection_bw_gbps),
            float(LINK_TECH_MAP[ep_spec.link_tech]["bw_gbps"]),
        )
        ep_one = ep_bytes * 8.0 / (ep_bisection * 1_000.0)

    # The original prefill trace contained one EP AllToAll. A complete MoE
    # layer has dispatch and combine, so remove that source term and add the two
    # explicit exchanges used by the DeepEP schedule.
    source_ep_total = 0.0
    if ep > 1:
        source_ep_bytes = max(1, 2 * context * model.hidden * 2 // ep)
        source_ep_spec = base.rebuild_at(ep) or base
        source_ep_bisection = max(
            float(source_ep_spec.bisection_bw_gbps),
            float(LINK_TECH_MAP[source_ep_spec.link_tech]["bw_gbps"]),
        )
        source_ep_total = (
            source_ep_bytes * 8.0 / (source_ep_bisection * 1_000.0)
        ) * model.layers
    auxiliary = max(0.0, source_auxiliary - source_ep_total) / pcp

    cp_total = 0.0
    cp_output = 0.0
    cp_kv = 0.0
    if pcp > 1:
        cp_spec = base.rebuild_at(pcp) or base
        hidden_local = max(1, context * model.hidden * 2 // pcp)
        kv_local = max(
            1,
            int(model.kv_per_token_bytes * context / model.layers / pcp),
        )
        cp_output = predict_collective_us(
            cp_spec, hidden_local, pcp, bulk_profile, "allgather"
        )
        cp_kv = (
            predict_collective_us(
                cp_spec, kv_local, pcp, bulk_profile, "allgather"
            )
            * model.layers
        )
        cp_total = cp_output + cp_kv

    bulk_total = bulk_one * model.layers
    dispatch_total = ep_one * model.layers
    combine_total = ep_one * model.layers
    return {
        "total_us": bulk_total
        + auxiliary
        + cp_total
        + dispatch_total
        + combine_total,
        "other_us": bulk_total + auxiliary + cp_total,
        "bulk_us": bulk_total,
        "auxiliary_us": auxiliary,
        "pcp_us": cp_total,
        "pcp_output_us": cp_output,
        "pcp_kv_us": cp_kv,
        "ep_dispatch_us": dispatch_total,
        "ep_combine_us": combine_total,
        "source": "calibrated-collectives+explicit-pcp+moe-dispatch-combine",
    }


def _decode_ep_exchange_us(
    row: pd.Series,
    strategy: dict[str, int],
    fabric_gpus: int,
) -> float:
    ep = int(strategy["ep"])
    if ep <= 1:
        return 0.0
    profile = load_model_profile(str(row["model"]))
    batch = int(row["batch"])
    base = _base_spec(fabric_gpus, str(row["spec_id"]))
    ep_spec = base.rebuild_at(ep) or base
    bisection = max(
        float(ep_spec.bisection_bw_gbps),
        float(LINK_TECH_MAP[ep_spec.link_tech]["bw_gbps"]),
    )
    size = max(1, 2 * batch * profile.hidden * 2 // ep)
    return size * 8.0 / (bisection * 1_000.0)


def _decode_cp_communication(
    row: pd.Series,
    strategy: dict[str, int],
    dcp: int,
    bulk_profile: dict[str, object],
    fabric_gpus: int,
    decode_steps: int = DECODE_TOKENS,
) -> dict[str, float]:
    if decode_steps <= 0:
        raise ValueError("decode_steps must be positive")
    if dcp <= 1:
        return {"total_us": 0.0, "query_us": 0.0, "lse_us": 0.0, "output_us": 0.0}
    profile = load_model_profile(str(row["model"]))
    batch = int(row["batch"])
    tp_d = int(strategy["tp_d"])
    if tp_d % dcp:
        raise ValueError(f"DCP={dcp} must divide tp_d={tp_d}")
    attention_tp = max(1, tp_d // dcp)
    base = _base_spec(fabric_gpus, str(row["spec_id"]))
    cp_spec = base.rebuild_at(dcp) or base

    query_bytes = max(1, batch * profile.hidden * 2 // tp_d)
    heads_per_attention_rank = max(
        1, math.ceil(profile.attention_heads / attention_tp)
    )
    lse_bytes = max(1, batch * heads_per_attention_rank * 4)
    output_bytes = max(1, batch * profile.hidden * 2 // attention_tp)
    query_one = predict_collective_us(
        cp_spec, query_bytes, dcp, bulk_profile, "allgather"
    )
    lse_one = predict_collective_us(
        cp_spec, lse_bytes, dcp, bulk_profile, "allgather"
    )
    output_collective = "reducescatter" if profile.uses_mla else "allreduce"
    output_one = predict_collective_us(
        cp_spec, output_bytes, dcp, bulk_profile, output_collective
    )
    multiplier = profile.layers * decode_steps
    return {
        "total_us": (query_one + lse_one + output_one) * multiplier,
        "query_us": query_one * multiplier,
        "lse_us": lse_one * multiplier,
        "output_us": output_one * multiplier,
    }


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


def regenerate_pool(
    source: Path = POOL_INPUT,
    destination: Path = POOL_OUTPUT,
) -> pd.DataFrame:
    exact, batch_one = _base_communication()
    bulk_profile = load_prefill_profile()
    parallelism_profile = load_parallelism_profile()
    if not source.exists():
        if source == POOL_INPUT:
            source = REPO / "configs/results/pool_dse/pool_dse_sweep_full_overflow.csv"
        else:
            raise FileNotFoundError(source)
    frame = pd.read_csv(source)
    outputs: list[dict[str, object]] = []
    missing = 0
    for row_index, (_, row) in enumerate(frame.iterrows(), start=1):
        if row_index % 10_000 == 0:
            print(
                f"[roofline] pool expanded {row_index:,}/{len(frame):,} base rows "
                f"to {len(outputs):,} candidates",
                flush=True,
            )
        strategy_name = str(row["strategy"])
        strategy = STRATEGIES.get(strategy_name)
        if strategy is None:
            missing += 1
            continue
        key = (
            str(row["model"]),
            str(row["context"]),
            int(row["batch"]),
            strategy_name,
            str(row["spec_id"]),
        )
        base = exact.get(key)
        base_b1 = batch_one.get((key[0], key[1], key[3], key[4]))
        if base is None or base_b1 is None:
            missing += 1
            continue

        resources = strategy_resources(
            strategy_name, *_strategy_fields(strategy)
        )
        tier = str(row.get("pool_tier", "none"))
        content = str(row.get("pool_content", "none"))
        if resources["disaggregated"]:
            kv_transfer = _finite(base["kv_us"])
        else:
            kv_transfer = 0.0

        profile = load_model_profile(str(row["model"]))
        variants = parallel_variants(strategy, profile, parallelism_profile)
        prefill_by_pcp = {
            pcp: _prefill_communication(
                row,
                strategy,
                _finite(base_b1["p_prefill_us"]),
                bulk_profile,
                128,
                pcp,
            )
            for pcp in {variant.pcp for variant in variants}
        }
        dcp_by_size = {
            dcp: _decode_cp_communication(
                row, strategy, dcp, bulk_profile, 128
            )
            for dcp in {variant.dcp for variant in variants}
        }
        multiplier = profile.layers * DECODE_TOKENS
        ep_one = _decode_ep_exchange_us(row, strategy, 128)
        source_decode = _finite(base["d_decode_us"])
        source_ep_total = ep_one * multiplier
        decode_base_other = max(0.0, source_decode - source_ep_total)
        base_output = row.to_dict()
        base_output.update(
            {
                "raw_p_prefill_us": _finite(row.get("p_prefill_us")),
                "raw_d_decode_us": source_decode,
                "raw_interactivity_us": _finite(row.get("interactivity_us")),
                "raw_tgs_tok_s": _finite(row.get("tgs_tok_s")),
            }
        )
        for variant in variants:
            dcp_comm = dcp_by_size[variant.dcp]
            decode_comm = {
                "total_us": decode_base_other
                + float(dcp_comm["total_us"])
                + EP_EXCHANGES_PER_LAYER * ep_one * multiplier,
                "other_us": decode_base_other + float(dcp_comm["total_us"]),
                "ep_dispatch_us": ep_one * multiplier,
                "ep_combine_us": ep_one * multiplier,
                "dcp_us": float(dcp_comm["total_us"]),
                "dcp_query_us": float(dcp_comm["query_us"]),
                "dcp_lse_us": float(dcp_comm["lse_us"]),
                "dcp_output_us": float(dcp_comm["output_us"]),
                "source": "direct-or-source-tp+explicit-dcp+moe-dispatch-combine",
            }
            result = _evaluate(
                row,
                strategy,
                variant,
                prefill_by_pcp[variant.pcp],
                decode_comm,
                kv_transfer,
                tier,
                int(row.get("pool_nodes", 0)),
                content,
                str(row.get("pool_fanout", "sidecar")),
                parallelism_profile,
            )
            output = dict(base_output)
            output.update(result)
            outputs.append(output)

    out = pd.DataFrame(outputs)
    destination.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(destination, index=False)
    print(
        f"[roofline] pool: {len(frame):,} candidates -> {len(out):,} rows "
        f"({(out.status == 'ok').sum():,} feasible, {missing:,} missing) -> "
        f"{destination}"
    )
    return out


def regenerate_scale(retain_outputs: bool = True) -> pd.DataFrame:
    bulk_profile = load_prefill_profile()
    parallelism_profile = load_parallelism_profile()
    decode_allreduce = load_decode_allreduce_results()
    outputs = []
    paths = sorted(glob.glob(SCALE_INPUT_GLOB))
    for path_string in paths:
        path = Path(path_string)
        frame = pd.read_csv(path)
        rows: list[dict[str, object]] = []
        for row_index, (_, row) in enumerate(frame.iterrows(), start=1):
            if row_index % 10_000 == 0:
                print(
                    f"[roofline] scale {path.name}: "
                    f"{row_index:,}/{len(frame):,} base rows, {len(rows):,} candidates",
                    flush=True,
                )
            if str(row.get("status")) == "topo_infeasible":
                output = row.to_dict()
                output["status"] = "topo_infeasible"
                rows.append(output)
                continue
            n = int(row["N"])
            strategy = scale_strategies(n).get(str(row["strategy"]))
            if strategy is None:
                continue
            resources = strategy_resources(
                str(row["strategy"]), *_strategy_fields(strategy)
            )
            kv_transfer = _finite(row["kv_us"]) if resources["disaggregated"] else 0.0
            decode_task = decode_allreduce_task(
                n,
                str(row["spec_id"]),
                str(row["strategy"]),
                str(row["model"]),
                int(row["batch"]),
                str(row["vc_buffer"]),
            )
            direct_ar = (
                decode_allreduce.get(str(decode_task["task_id"]))
                if decode_task is not None
                else None
            )
            source_ar = _finite(row["ar_one_us"])
            layers = load_model_profile(str(row["model"])).layers
            a2a_one = _finite(row["a2a_one_us"])
            raw_decode = _finite(row["d_decode_us"])
            raw_per_step = raw_decode / (layers * DECODE_TOKENS)
            extra_hop = max(0.0, raw_per_step - source_ar - 2.0 * a2a_one)
            if direct_ar is None:
                decode_other_one = max(0.0, raw_per_step - 2.0 * a2a_one)
                decode_source = "source-surrogate"
            else:
                # Direct collective runs already include route and link timing.
                # Keep the analytical hop term only when AllToAll used fallback.
                corrected_a2a = str(row["a2a_status"]) in {
                    "real", "surrogate-route-corrected"
                }
                retained_hop = 0.0 if corrected_a2a else extra_hop
                decode_other_one = direct_ar + retained_hop
                decode_source = (
                    "direct-allreduce+direct-alltoall"
                    if str(row["a2a_status"]) == "real"
                    else "direct-or-corrected-allreduce+route-corrected-alltoall"
                    if corrected_a2a
                    else "direct-allreduce+analytical-alltoall"
                )
            profile = load_model_profile(str(row["model"]))
            variants = parallel_variants(
                strategy,
                profile,
                parallelism_profile,
                has_moe_exchange=a2a_one > 0,
            )
            prefill_by_pcp = {
                pcp: _prefill_communication(
                    row,
                    strategy,
                    _finite(row["p_prefill_us"]),
                    bulk_profile,
                    n,
                    pcp,
                )
                for pcp in {variant.pcp for variant in variants}
            }
            dcp_by_size = {
                dcp: _decode_cp_communication(
                    row, strategy, dcp, bulk_profile, n
                )
                for dcp in {variant.dcp for variant in variants}
            }
            multiplier = layers * DECODE_TOKENS
            base_output = row.to_dict()
            base_output.update(
                {
                    "raw_p_prefill_us": _finite(row["p_prefill_us"]),
                    "raw_d_decode_us": raw_decode,
                    "raw_interactivity_us": _finite(row["interactivity_us"]),
                    "raw_tgs_tok_s": _finite(row["tgs_tok_s"]),
                    "decode_ar_direct_us": direct_ar,
                    "decode_ar_source_us": source_ar,
                    "decode_ar_task_id": (
                        str(decode_task["task_id"]) if direct_ar is not None else ""
                    ),
                }
            )
            for variant in variants:
                dcp_comm = dcp_by_size[variant.dcp]
                decode_comm = {
                    "total_us": (
                        decode_other_one + 2.0 * a2a_one
                    )
                    * multiplier
                    + float(dcp_comm["total_us"]),
                    "other_us": decode_other_one * multiplier
                    + float(dcp_comm["total_us"]),
                    "ep_dispatch_us": a2a_one * multiplier,
                    "ep_combine_us": a2a_one * multiplier,
                    "dcp_us": float(dcp_comm["total_us"]),
                    "dcp_query_us": float(dcp_comm["query_us"]),
                    "dcp_lse_us": float(dcp_comm["lse_us"]),
                    "dcp_output_us": float(dcp_comm["output_us"]),
                    "source": decode_source
                    + "+explicit-dcp+moe-dispatch-combine",
                }
                result = _evaluate(
                    row,
                    strategy,
                    variant,
                    prefill_by_pcp[variant.pcp],
                    decode_comm,
                    kv_transfer,
                    "none",
                    0,
                    "none",
                    "sidecar",
                    parallelism_profile,
                )
                output = dict(base_output)
                output.update(result)
                rows.append(output)
        out = pd.DataFrame(rows)
        suffix = path.name.removeprefix("scale_oe_pdsplit_sweep_")
        destination = SCALE_OUTPUT_DIR / f"scale_oe_pdsplit_e2e_{suffix}"
        out.to_csv(destination, index=False)
        if retain_outputs:
            outputs.append(out)
        print(
            f"[roofline] scale {path.name}: {len(frame):,} -> {len(out):,}; "
            f"{(out.status == 'ok').sum():,} feasible"
        )
        if not retain_outputs:
            del out, rows, frame
            gc.collect()
    return pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame()


def write_summary(pool: pd.DataFrame, scale: pd.DataFrame) -> None:
    rows = []
    for study, frame, cost in (
        ("pool", pool, "tco_usd"),
        ("scale", scale, "cost_usd"),
    ):
        feasible = frame[frame["status"] == "ok"]
        for (model, context), group in feasible.groupby(["model", "context"]):
            rows.append(
                {
                    "study": study,
                    "model": model,
                    "context": context,
                    "candidates": len(group),
                    "min_ttft_s": group["ttft_us"].min() / 1e6,
                    "min_tpot_ms": group["tpot_us"].min() / 1e3,
                    "max_interactivity_tok_s": group[
                        "interactivity_per_s"
                    ].max(),
                    "max_tgs_tok_s": group["tgs_tok_s"].max(),
                    "median_compute_share": (
                        group["decode_compute_us"] / group["d_decode_us"]
                    ).median(),
                    "median_overlap_gain": (
                        group["decode_no_overlap_us"] / group["d_decode_us"]
                    ).median(),
                    "min_cost": group[cost].min(),
                }
            )
    destination = REPO / "configs/results/dse_e2e_summary.csv"
    pd.DataFrame(rows).to_csv(destination, index=False)
    print(f"[roofline] summary -> {destination}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-only", action="store_true")
    parser.add_argument("--scale-only", action="store_true")
    parser.add_argument("--pool-input", type=Path, default=POOL_INPUT)
    parser.add_argument("--pool-output", type=Path, default=POOL_OUTPUT)
    args = parser.parse_args()
    pool = pd.DataFrame()
    scale = pd.DataFrame()
    if not args.scale_only:
        pool = regenerate_pool(args.pool_input, args.pool_output)
    if not args.pool_only:
        scale = regenerate_scale(retain_outputs=not args.scale_only)
    if not pool.empty and not scale.empty:
        write_summary(pool, scale)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
