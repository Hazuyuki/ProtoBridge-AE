#!/usr/bin/env python3
"""Run Case Study I with a fixed H200-scale endpoint interface.

Every GPU has 18 physical links.  Each link carries 200 Gb/s in one
direction, for 3.6 Tb/s (450 GB/s) of one-way endpoint bandwidth.  The sweep
uses only the calibrated analytical surrogate; it neither launches ns-3 nor
loads cached ns-3 timing results.
"""

from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import dataclass
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import sys
from typing import Iterable

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import apply_serving_roofline as roofline  # noqa: E402
from pdsplit_strategies import STRATEGIES  # noqa: E402
from prefill_bulk_model import (  # noqa: E402
    load_profile as load_surrogate_profile,
    predict_collective_us,
)
from case1_fair_budget import (  # noqa: E402
    ENDPOINT_BANDWIDTH_GBPS,
    LINK_RATE_GBPS,
    LINKS_PER_GPU,
    fair_topology_cli,
)
from serving_parallelism import load_parallelism_profile, parallel_variants  # noqa: E402
from serving_roofline import (  # noqa: E402
    GPU_EFFECTIVE_FLOPS,
    load_model_profile,
    strategy_resources,
)
from topo_grammar import LINK_TECH_MAP, TopoSpec, enumerate_128gpu_specs  # noqa: E402


CASE1_GPUS = 128
ENDPOINT_BANDWIDTH_GBPS_BYTES = ENDPOINT_BANDWIDTH_GBPS / 8.0
LINK_PROFILE = "case1_h200_200g"
CONTEXTS = {"128k": 131_072, "1m": 1_048_576}
AR_PER_LAYER = 2
EP_EXCHANGES_PER_LAYER = 2
DEFAULT_OUTPUT_TOKENS = 1024
DEFAULT_PREFILL_CHUNK_TOKENS = 8192
DEFAULT_PHASE_BATCHES = (1, 8, 32, 64, 128, 256, 512)

DEFAULT_INPUT = REPO / "configs/results/pool_dse/pool_dse_candidates_full.csv"
DEFAULT_OUTPUT = (
    REPO
    / "configs/results/pool_dse/case1_h200_18x200_surrogate.parquet"
)
DEFAULT_PLOT_POINTS = (
    REPO
    / "doc/paper/experiments/dse_results/case1_h200_18x200_plot_points.csv.gz"
)
DEFAULT_FRONTIER = (
    REPO
    / "doc/paper/experiments/dse_results/case1_h200_18x200_frontier.csv"
)
DEFAULT_SUMMARY = (
    REPO
    / "doc/paper/experiments/dse_results/case1_h200_18x200_summary.json"
)
DEFAULT_PROFILE = REPO / "configs/results/case1_fair_profile.json"

# ``bw_gbps`` is passed to the physical surrogate, which performs the bit-rate
# conversion explicitly.  No ns-3 command is emitted by this script.
LINK_TECH_MAP.setdefault(
    LINK_PROFILE,
    {
        "fabric": "NVLink",
        "bw_gbps": LINK_RATE_GBPS,
        "link_data_rate": LINK_RATE_GBPS,
    },
)

# A pool candidate changes placement, not transformer arithmetic.  Caching the
# pure roofline and residency functions avoids recomputing identical values for
# every pool technology, node count, and attachment choice.
roofline.prefill_roofline = lru_cache(maxsize=None)(roofline.prefill_roofline)
roofline.chunked_prefill_roofline = lru_cache(maxsize=None)(
    roofline.chunked_prefill_roofline
)
roofline.decode_roofline = lru_cache(maxsize=None)(roofline.decode_roofline)
roofline.residency = lru_cache(maxsize=None)(roofline.residency)
roofline.remote_memory_service = lru_cache(maxsize=None)(
    roofline.remote_memory_service
)
roofline.strategy_resources = lru_cache(maxsize=None)(roofline.strategy_resources)


DIRECT_FAMILIES = {
    "ring",
    "fullmesh",
    "hypercube",
    "3d_torus",
    "mesh2d",
    "2dfullmesh",
}
FULL_BISECTION_FAMILIES = {
    "switched",
    "nvl72",
    "multiplane",
    "railfattree",
}


def _direct_degree(spec: TopoSpec) -> int:
    if spec.family == "ring":
        return 2
    if spec.family == "fullmesh":
        return max(1, spec.N - 1)
    if spec.family == "hypercube":
        return max(1, spec.hypercube_dims or int(math.log2(max(2, spec.N))))
    if spec.family == "3d_torus":
        return 2 * max(1, len(spec.dims))
    if spec.family == "mesh2d":
        return 4
    if spec.family == "2dfullmesh":
        return max(1, sum(spec.dims) - len(spec.dims))
    return 1


def _normalized_bisection_gbps(spec: TopoSpec) -> float:
    """Estimate directional bisection after allocating all 18 GPU links."""
    n = max(1, int(spec.N))
    if n == 1:
        return ENDPOINT_BANDWIDTH_GBPS
    family = spec.family
    if family == "ring":
        edge_rate = ENDPOINT_BANDWIDTH_GBPS / 2.0
        return 2.0 * edge_rate
    if family == "fullmesh":
        degree = max(1, n - 1)
        edge_rate = ENDPOINT_BANDWIDTH_GBPS / degree
        return (n // 2) * (n - n // 2) * edge_rate
    if family == "hypercube":
        degree = max(1, spec.hypercube_dims or int(math.log2(max(2, n))))
        edge_rate = ENDPOINT_BANDWIDTH_GBPS / degree
        return (n / 2.0) * edge_rate
    if family == "3d_torus":
        dimensions = [value for value in spec.dims if value > 0] or [n]
        edge_rate = ENDPOINT_BANDWIDTH_GBPS / (2.0 * len(dimensions))
        return 2.0 * n / min(dimensions) * edge_rate
    if family == "mesh2d":
        dimensions = [value for value in spec.dims if value > 0] or [1, n]
        edge_rate = ENDPOINT_BANDWIDTH_GBPS / 4.0
        return min(dimensions) * edge_rate
    if family == "2dfullmesh":
        degree = max(1, sum(spec.dims) - len(spec.dims))
        edge_rate = ENDPOINT_BANDWIDTH_GBPS / degree
        return (n / 2.0) * edge_rate
    if family in FULL_BISECTION_FAMILIES:
        return n * ENDPOINT_BANDWIDTH_GBPS / 2.0
    # Preserve the grammar's four-to-one oversubscription for routed Clos and
    # dragonfly variants while fixing all endpoint-facing links at 200 Gb/s.
    return n * ENDPOINT_BANDWIDTH_GBPS / 8.0


@dataclass
class Case1Spec:
    """Surrogate view of a topology under the fixed H200 link budget."""

    source: TopoSpec

    def __post_init__(self) -> None:
        source = self.source
        self.source_spec_id = source.spec_id
        self.spec_id = f"{source.spec_id}_h200_18x200"
        self.family = source.family
        self.ns3_topology = source.ns3_topology
        self.link_tech = LINK_PROFILE
        self.N = source.N
        self.dims = source.dims
        self.hypercube_dims = source.hypercube_dims
        self.radix = source.radix
        self.num_leaf = source.num_leaf
        self.num_spine = source.num_spine
        self.num_mid = source.num_mid
        self.num_planes = source.num_planes
        self.num_racks = source.num_racks
        self.rack_rows = source.rack_rows
        self.rack_cols = source.rack_cols
        self.dfly_routers_per_group = source.dfly_routers_per_group
        self.nvl72_gpus_per_group = source.nvl72_gpus_per_group
        self.rail_count = source.rail_count
        self.rail_nodes_per_leaf = source.rail_nodes_per_leaf
        self.rail_links_per_spine = source.rail_links_per_spine
        self.rail_num_core = source.rail_num_core
        self.links_per_gpu = LINKS_PER_GPU
        self.is_switched = source.is_switched
        # Case Study I compares packet transport and does not select NVLS.
        self.supports_nvls = False
        self.switch_count = source.switch_count
        self.embedding = source.embedding
        self.hop_count = source.hop_count
        self.bisection_bw_gbps = _normalized_bisection_gbps(source)
        self.bw_eff_gbps = min(
            ENDPOINT_BANDWIDTH_GBPS,
            max(LINK_RATE_GBPS, self.bisection_bw_gbps),
        )
        self.feasible = not (
            self.family in DIRECT_FAMILIES
            and _direct_degree(source) > LINKS_PER_GPU
        )

    def rebuild_at(self, participants: int):
        rebuilt = self.source.rebuild_at(int(participants))
        if rebuilt is None:
            rebuilt = copy.copy(self.source)
            rebuilt.N = int(participants)
            rebuilt.spec_id = f"{self.source.spec_id}_n{participants}"
        return Case1Spec(rebuilt)

    def to_ns3_cli(self, num_gpus: int | None = None) -> list[str]:
        return fair_topology_cli(self, int(num_gpus or self.N))


def _structural_key(spec: TopoSpec) -> tuple[object, ...]:
    """Collapse old link-rate and link-count variants after normalization."""
    return (
        spec.family,
        spec.dims,
        spec.hypercube_dims,
        spec.radix,
        spec.num_leaf,
        spec.num_spine,
        spec.num_mid,
        spec.num_planes,
        spec.num_racks,
        spec.rack_rows,
        spec.rack_cols,
        spec.dfly_routers_per_group,
        spec.nvl72_gpus_per_group,
        spec.rail_count,
        spec.rail_nodes_per_leaf,
        spec.rail_links_per_spine,
        spec.rail_num_core,
    )


def canonical_specs(source_ids: Iterable[str]) -> dict[str, Case1Spec]:
    requested = set(source_ids)
    seen: set[tuple[object, ...]] = set()
    result: dict[str, Case1Spec] = {}
    for source in enumerate_128gpu_specs(128):
        if source.spec_id not in requested:
            continue
        if source.family == "switched":
            continue
        normalized = Case1Spec(source)
        key = _structural_key(source)
        if not normalized.feasible or key in seen:
            continue
        seen.add(key)
        result[source.spec_id] = normalized
    return result


def _strategy_fields(strategy: dict[str, int]) -> tuple[int, ...]:
    return (
        int(strategy["P"]),
        int(strategy["D"]),
        int(strategy["tp_p"]),
        int(strategy["tp_d"]),
        int(strategy["ep"]),
        int(strategy["pp"]),
        int(strategy["replicas"]),
    )


def _case1_strategies() -> tuple[dict[str, dict[str, int]], set[str]]:
    """Add independently replicated TP-only P/D allocations for Case I."""
    strategies = {}
    signatures: set[tuple[int, ...]] = set()
    for name, strategy in STRATEGIES.items():
        try:
            resources = strategy_resources(name, *_strategy_fields(strategy))
        except ValueError:
            # The legacy grid contains partial TP x EP x PP groups. They
            # cannot form executable replicas and must not enter the search.
            continue
        strategies[name] = strategy
        signatures.add(
            (
                int(resources["configured_p_gpus"]),
                int(resources["configured_d_gpus"]),
                int(strategy["tp_p"]),
                int(strategy["tp_d"]),
                int(strategy["ep"]),
                int(strategy["pp"]),
                int(resources["prefill_replicas"]),
                int(resources["decode_replicas"]),
            )
        )

    added: set[str] = set()
    for tp_p in (8, 16, 32, 64):
        for tp_d in (8, 16, 32, 64):
            for prefill_replicas in range(1, CASE1_GPUS // tp_p + 1):
                remaining = CASE1_GPUS - prefill_replicas * tp_p
                if remaining <= 0 or remaining % tp_d:
                    continue
                decode_replicas = remaining // tp_d
                signature = (
                    prefill_replicas * tp_p,
                    decode_replicas * tp_d,
                    tp_p,
                    tp_d,
                    1,
                    1,
                    prefill_replicas,
                    decode_replicas,
                )
                if signature in signatures:
                    continue
                name = (
                    f"pd_ind_tp{tp_p}x{prefill_replicas}_"
                    f"tp{tp_d}x{decode_replicas}"
                )
                strategies[name] = {
                    "P": prefill_replicas * tp_p,
                    "D": decode_replicas * tp_d,
                    "tp_p": tp_p,
                    "tp_d": tp_d,
                    "ep": 1,
                    "pp": 1,
                    "replicas": 1,
                }
                signatures.add(signature)
                added.add(name)
    return strategies, added


CASE1_STRATEGIES, CASE1_ADDED_STRATEGIES = _case1_strategies()


def _append_independent_pd_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Clone matching TP anchors for the added independent P/D allocations."""
    additions: list[pd.DataFrame] = []
    for name in sorted(CASE1_ADDED_STRATEGIES):
        strategy = CASE1_STRATEGIES[name]
        anchor = f"tp{int(strategy['tp_d'])}_full"
        templates = frame[frame["strategy"].eq(anchor)].copy()
        if templates.empty:
            continue
        templates["strategy"] = name
        for field in ("P", "D", "replicas"):
            if field in templates.columns:
                templates[field] = int(strategy[field])
        additions.append(templates)
    if not additions:
        return frame
    return pd.concat([frame, *additions], ignore_index=True)


def _exchange_us(
    base: Case1Spec,
    participants: int,
    size_bytes: int,
    collective: str,
    profile: dict[str, object],
) -> float:
    if participants <= 1 or size_bytes <= 0:
        return 0.0
    spec = base.rebuild_at(participants)
    return predict_collective_us(
        spec,
        max(1, int(size_bytes)),
        int(participants),
        profile,
        collective,
    )


def prefill_communication(
    row: pd.Series,
    strategy: dict[str, int],
    variant,
    spec: Case1Spec,
    profile: dict[str, object],
    chunk_tokens: int | None = None,
    prefill_batch: int | None = None,
    input_tokens: int | None = None,
    kv_context_tokens: int | None = None,
) -> dict[str, float | str]:
    model = load_model_profile(str(row["model"]))
    configured_context = CONTEXTS[str(row["context"])]
    kv_context = int(kv_context_tokens or configured_context)
    prefill_tokens = int(input_tokens or kv_context)
    if prefill_tokens <= 0 or kv_context <= 0 or prefill_tokens > kv_context:
        raise ValueError("invalid prefill input or KV-context token count")
    batch = int(row["batch"] if prefill_batch is None else prefill_batch)
    tp = int(strategy["tp_p"])
    ep = int(strategy["ep"])
    pp = int(strategy["pp"])
    pcp = int(variant.pcp)
    attention_tp = max(1, tp // pcp)

    def chunk_exchange(
        participants: int, total_bytes: int, collective: str
    ) -> float:
        if chunk_tokens is None or int(chunk_tokens) <= 0:
            return _exchange_us(spec, participants, total_bytes, collective, profile)
        chunk_tokens_int = max(1, int(chunk_tokens))
        chunks_per_request = max(1, math.ceil(prefill_tokens / chunk_tokens_int))
        per_request_bytes = total_bytes / max(1, batch)
        full_bytes = max(
            1,
            int(
                round(
                    per_request_bytes
                    * chunk_tokens_int
                    / max(1, prefill_tokens)
                )
            ),
        )
        remainder_tokens = (
            prefill_tokens - (chunks_per_request - 1) * chunk_tokens_int
        )
        remainder_bytes = max(
            1,
            int(
                round(
                    per_request_bytes
                    * remainder_tokens
                    / max(1, prefill_tokens)
                )
            ),
        )
        per_request = (
            (chunks_per_request - 1)
            * _exchange_us(spec, participants, full_bytes, collective, profile)
            + _exchange_us(spec, participants, remainder_bytes, collective, profile)
        )
        return batch * per_request

    activation = AR_PER_LAYER * batch * prefill_tokens * model.hidden * 2
    bulk = chunk_exchange(
        attention_tp,
        max(1, activation // pcp),
        "allreduce",
    ) * model.layers

    ep_one = 0.0
    if ep > 1:
        ep_bytes = max(
            1,
            2 * batch * prefill_tokens * model.hidden * 2 // (ep * pcp),
        )
        ep_one = chunk_exchange(ep, ep_bytes, "alltoall")
    ep_dispatch = ep_one * model.layers
    ep_combine = ep_one * model.layers

    pipeline = 0.0
    if pp > 1:
        pipeline_bytes = max(
            1, batch * prefill_tokens * model.hidden * 2 // pcp
        )
        pipeline = chunk_exchange(pp, pipeline_bytes, "p2p")
        pipeline *= model.layers

    cp_output = 0.0
    cp_kv = 0.0
    if pcp > 1:
        hidden_local = max(
            1, batch * prefill_tokens * model.hidden * 2 // pcp
        )
        kv_local = max(
            1,
            int(
                model.kv_per_token_bytes
                * batch
                * kv_context
                / model.layers
                / pcp
            ),
        )
        cp_output = chunk_exchange(
            pcp, hidden_local, "allgather"
        )
        cp_kv = chunk_exchange(pcp, kv_local, "allgather")
        cp_kv *= model.layers
    cp_total = cp_output + cp_kv
    other = bulk + pipeline + cp_total
    return {
        "total_us": other + ep_dispatch + ep_combine,
        "other_us": other,
        "bulk_us": bulk,
        "auxiliary_us": pipeline,
        "pcp_us": cp_total,
        "pcp_output_us": cp_output,
        "pcp_kv_us": cp_kv,
        "ep_dispatch_us": ep_dispatch,
        "ep_combine_us": ep_combine,
        "source": (
            "case1-h200-18x200-surrogate-only-chunked"
            if chunk_tokens is not None and int(chunk_tokens) > 0
            else "case1-h200-18x200-surrogate-only"
        ),
    }


def decode_communication(
    row: pd.Series,
    strategy: dict[str, int],
    variant,
    spec: Case1Spec,
    profile: dict[str, object],
    decode_steps: int,
) -> dict[str, float | str]:
    model = load_model_profile(str(row["model"]))
    batch = int(row["batch"])
    tp = int(strategy["tp_d"])
    ep = int(strategy["ep"])
    pp = int(strategy["pp"])
    multiplier = model.layers * decode_steps

    ar_bytes = AR_PER_LAYER * batch * model.hidden * 2
    allreduce = _exchange_us(spec, tp, ar_bytes, "allreduce", profile)
    allreduce *= multiplier

    ep_one = 0.0
    if ep > 1:
        ep_bytes = max(1, 2 * batch * model.hidden * 2 // ep)
        ep_one = _exchange_us(spec, ep, ep_bytes, "alltoall", profile)
    ep_dispatch = ep_one * multiplier
    ep_combine = ep_one * multiplier

    pipeline = 0.0
    if pp > 1:
        pipeline_bytes = max(1, batch * model.hidden * 2)
        pipeline = _exchange_us(spec, pp, pipeline_bytes, "p2p", profile)
        pipeline *= multiplier

    dcp = int(variant.dcp)
    dcp_query = 0.0
    dcp_lse = 0.0
    dcp_output = 0.0
    if dcp > 1:
        attention_tp = max(1, tp // dcp)
        query_bytes = max(1, batch * model.hidden * 2 // tp)
        heads = max(1, math.ceil(model.attention_heads / attention_tp))
        lse_bytes = max(1, batch * heads * 4)
        output_bytes = max(1, batch * model.hidden * 2 // attention_tp)
        dcp_query = _exchange_us(
            spec, dcp, query_bytes, "allgather", profile
        ) * multiplier
        dcp_lse = _exchange_us(
            spec, dcp, lse_bytes, "allgather", profile
        ) * multiplier
        output_collective = "reducescatter" if model.uses_mla else "allreduce"
        dcp_output = _exchange_us(
            spec, dcp, output_bytes, output_collective, profile
        ) * multiplier
    dcp_total = dcp_query + dcp_lse + dcp_output
    other = allreduce + pipeline + dcp_total
    return {
        "total_us": other + ep_dispatch + ep_combine,
        "other_us": other,
        "ep_dispatch_us": ep_dispatch,
        "ep_combine_us": ep_combine,
        "dcp_us": dcp_total,
        "dcp_query_us": dcp_query,
        "dcp_lse_us": dcp_lse,
        "dcp_output_us": dcp_output,
        "source": "case1-h200-18x200-surrogate-only",
    }


def kv_transfer_us(
    row: pd.Series,
    strategy: dict[str, int],
    spec: Case1Spec,
    transfer_batch: int | None = None,
    kv_context_tokens: int | None = None,
) -> float:
    resources = strategy_resources(
        str(row["strategy"]), *_strategy_fields(strategy)
    )
    if not bool(resources["disaggregated"]):
        return 0.0
    model = load_model_profile(str(row["model"]))
    batch = int(row["batch"] if transfer_batch is None else transfer_batch)
    context = int(
        kv_context_tokens or CONTEXTS[str(row["context"])]
    )
    size_bytes = (
        model.kv_per_token_bytes
        * context
        * batch
    )
    receivers = max(1, int(resources["active_d_gpus"]))
    aggregate = min(
        spec.bisection_bw_gbps,
        receivers * ENDPOINT_BANDWIDTH_GBPS,
    )
    return size_bytes * 8.0 / (max(aggregate, 1e-9) * 1_000.0)


def end_to_end_tgs_per_gpu(
    input_tokens: int,
    output_tokens: int,
    prefill_time_us: float,
    decode_time_us: float,
    gpus: int,
    replicas: int | None = None,
    batch: int | None = None,
    disaggregated: bool = False,
    prefill_replicas: int | None = None,
    decode_replicas: int | None = None,
    prefill_batch: int | None = None,
    decode_batch: int | None = None,
    kv_transfer_time_us: float = 0.0,
) -> float:
    """Return steady-state input-plus-output token goodput per GPU.

    Colocated execution serializes prefill and decode on the same GPU group.
    Disaggregated execution has independent phase pools. Its request rate is
    bounded by prefill, KV transfer, and decode capacity.
    """
    legacy_replicas = int(replicas or 0)
    legacy_batch = int(batch or 0)
    prefill_replicas = int(prefill_replicas or legacy_replicas)
    decode_replicas = int(decode_replicas or legacy_replicas)
    prefill_batch = int(prefill_batch or legacy_batch)
    decode_batch = int(decode_batch or legacy_batch)
    if (
        input_tokens < 0
        or output_tokens <= 0
        or prefill_time_us <= 0
        or decode_time_us <= 0
        or not math.isfinite(prefill_time_us)
        or not math.isfinite(decode_time_us)
        or prefill_replicas <= 0
        or decode_replicas <= 0
        or prefill_batch <= 0
        or decode_batch <= 0
        or gpus <= 0
    ):
        return 0.0
    if disaggregated:
        request_rate_per_us = min(
            prefill_replicas * prefill_batch / prefill_time_us,
            decode_replicas * decode_batch / decode_time_us,
        )
        if kv_transfer_time_us > 0:
            request_rate_per_us = min(
                request_rate_per_us,
                prefill_batch / kv_transfer_time_us,
            )
    else:
        if legacy_replicas <= 0 or legacy_batch <= 0:
            return 0.0
        request_rate_per_us = (
            legacy_replicas
            * legacy_batch
            / (prefill_time_us + decode_time_us)
        )
    return (
        request_rate_per_us
        * (input_tokens + output_tokens)
        * 1e6
        / gpus
    )


def colocated_tpot_with_prefill_us(
    decode_tpot_us: float,
    prefill_service_us: float,
    decode_steps: int,
) -> float:
    """Amortize saturated chunked-prefill service across decode steps."""
    if (
        decode_tpot_us <= 0
        or prefill_service_us < 0
        or decode_steps <= 0
        or not math.isfinite(decode_tpot_us)
        or not math.isfinite(prefill_service_us)
    ):
        return math.inf
    return decode_tpot_us + prefill_service_us / decode_steps


def compute_only_tgs_ceiling(model: str) -> float:
    """Conservative per-GPU ceiling from the model's linear token work."""
    profile = load_model_profile(model)
    minimum_flops_per_token = 2.0 * (
        profile.active_nonexpert_layer_params
        + profile.active_routed_expert_params
    )
    return GPU_EFFECTIVE_FLOPS / minimum_flops_per_token


def _upper_right_frontier(frame: pd.DataFrame) -> pd.DataFrame:
    tie_columns = [
        column
        for column in ("pool_nodes", "spec_id", "strategy", "pcp", "dcp")
        if column in frame.columns
    ]
    ranked = frame.sort_values(
        ["interactivity_per_s", "tgs_tok_s", *tie_columns],
        ascending=[False, False, *([True] * len(tie_columns))],
        kind="mergesort",
    )
    best = -math.inf
    keep = []
    for index, value in ranked["tgs_tok_s"].items():
        if float(value) > best + 1e-12:
            keep.append(index)
            best = float(value)
    return ranked.loc[keep].sort_values("interactivity_per_s")


def _retain_phase_batch_frontier(
    results: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Remove phase-batch choices dominated for the same design variant."""
    ranked = sorted(
        results,
        key=lambda result: (
            -float(result["interactivity_per_s"]),
            -float(result["tgs_tok_s"]),
            float(result["ttft_us"]),
        ),
    )
    best_tgs = -math.inf
    retained: list[dict[str, object]] = []
    for result in ranked:
        tgs = float(result["tgs_tok_s"])
        if tgs > best_tgs + 1e-12:
            retained.append(result)
            best_tgs = tgs
    return retained


PARALLELISM_OPTIMIZATION_KEYS = [
    "model",
    "spec_id",
    "context",
    "batch",
    "pool_tier",
    "pool_nodes",
    "pool_content",
    "pool_fanout",
]


def _optimize_parallelism(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep parallelism choices that can win at an interactivity target."""
    retained = [
        _upper_right_frontier(group)
        for _, group in frame.groupby(
            PARALLELISM_OPTIMIZATION_KEYS, sort=False, dropna=False
        )
    ]
    if not retained:
        return frame.iloc[0:0].copy()
    return pd.concat(retained, ignore_index=True)


def _valid_design_candidates(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove pool configurations that select no data or no storage."""
    no_pool = (
        frame["pool_tier"].eq("none")
        & frame["pool_content"].eq("none")
        & frame["pool_nodes"].eq(0)
    )
    active_pool = (
        frame["pool_tier"].ne("none")
        & frame["pool_content"].ne("none")
        & frame["pool_nodes"].gt(0)
    )
    return frame[no_pool | active_pool].copy()


def _controlled_gain(
    frame: pd.DataFrame,
    model: str,
) -> dict[str, object] | None:
    """Report the best matched active HBF/KV comparison in one model.

    The comparison is intentionally independent of the global Pareto frontier.
    A pool can improve a fixed serving configuration while another no-pool
    configuration dominates it globally.
    """
    data = frame[(frame["model"] == model) & (frame["context"] == "1m")].copy()
    baseline = data[data["pool_tier"] == "none"].copy()
    design = data[
        (data["pool_tier"] == "hbf")
        & (data["pool_content"] == "kv")
    ].copy()
    # A configured pool with no overflow is a valid control row, but it is
    # not evidence of a memory-pool benefit. Exclude such rows from the
    # active-pool comparison.
    for column in ("pool_storage_gb", "pool_required_gb"):
        if column in design:
            design = design[
                pd.to_numeric(design[column], errors="coerce")
                .fillna(0.0)
                .gt(0.0)
            ]
    if design.empty:
        return None
    keys = [
        "model",
        "spec_id",
        "batch",
        "strategy",
        "pcp",
        "dcp",
        "moe_backend",
    ]
    keys.extend(
        column
        for column in ("prefill_batch", "decode_batch")
        if column in frame.columns
    )
    baseline = baseline.sort_values("tgs_tok_s", ascending=False).drop_duplicates(keys)
    pairs = design.merge(
        baseline[
            keys
            + [
                "ttft_us",
                "tpot_us",
                "interactivity_per_s",
                "tgs_tok_s",
            ]
        ],
        on=keys,
        suffixes=("_pool", "_baseline"),
    )
    if pairs.empty:
        return None
    pairs["tgs_gain"] = pairs["tgs_tok_s_pool"] / pairs["tgs_tok_s_baseline"]
    pairs["interactivity_change"] = (
        pairs["interactivity_per_s_pool"]
        / pairs["interactivity_per_s_baseline"]
        - 1.0
    )
    # Select the best *matched* active-pool point. Selecting before the join
    # can choose a high-TGS pool row whose no-pool counterpart is absent.
    winner = pairs.sort_values(
        ["tgs_tok_s_pool", "interactivity_per_s_pool"],
        ascending=[False, False],
    ).iloc[0]
    return {
        key: (
            int(winner[key])
            if key in {"batch", "pcp", "dcp", "prefill_batch", "decode_batch"}
            else winner[key]
        )
        for key in keys
    } | {
        "pool_nodes": int(winner["pool_nodes"]),
        "pool_fanout": str(winner["pool_fanout"]),
        "pool_storage_gb": float(winner["pool_storage_gb"]),
        "pool_required_gb": float(winner["pool_required_gb"]),
        "pool_kv_handoff_fraction": float(winner["pool_kv_handoff_fraction"]),
        "baseline_ttft_us": float(winner["ttft_us_baseline"]),
        "pool_ttft_us": float(winner["ttft_us_pool"]),
        "baseline_tpot_us": float(winner["tpot_us_baseline"]),
        "pool_tpot_us": float(winner["tpot_us_pool"]),
        "baseline_interactivity_per_s": float(
            winner["interactivity_per_s_baseline"]
        ),
        "pool_interactivity_per_s": float(
            winner["interactivity_per_s_pool"]
        ),
        "baseline_tgs_tok_s": float(winner["tgs_tok_s_baseline"]),
        "pool_tgs_tok_s": float(winner["tgs_tok_s_pool"]),
        "tgs_gain": float(winner["tgs_gain"]),
        "interactivity_gain": float(
            winner["interactivity_per_s_pool"]
            / winner["interactivity_per_s_baseline"]
        ),
        "interactivity_change": float(winner["interactivity_change"]),
    }


def _reported_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


class ResultWriter:
    """Write the large raw sweep in bounded memory."""

    def __init__(self, path: Path, fieldnames: list[str], chunk_size: int = 50_000):
        self.path = path
        self.fieldnames = fieldnames
        self.chunk_size = chunk_size
        self.rows: list[dict[str, object]] = []
        self.parquet_writer: pq.ParquetWriter | None = None
        self.csv_handle = None
        self.csv_writer = None
        if path.suffix != ".parquet":
            if path.suffix == ".gz":
                self.csv_handle = gzip.open(
                    path, "wt", encoding="ascii", newline="", compresslevel=1
                )
            else:
                self.csv_handle = path.open("w", encoding="ascii", newline="")
            self.csv_writer = csv.DictWriter(
                self.csv_handle, fieldnames=self.fieldnames
            )
            self.csv_writer.writeheader()

    def write(self, row: dict[str, object]) -> None:
        ordered = {key: row[key] for key in self.fieldnames}
        if self.csv_writer is not None:
            self.csv_writer.writerow(ordered)
            return
        self.rows.append(ordered)
        if len(self.rows) >= self.chunk_size:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        if self.parquet_writer is None:
            table = pa.Table.from_pylist(self.rows)
            self.parquet_writer = pq.ParquetWriter(
                self.path,
                table.schema,
                compression="zstd",
                compression_level=1,
            )
        else:
            table = pa.Table.from_pylist(
                self.rows, schema=self.parquet_writer.schema
            )
        self.parquet_writer.write_table(table)
        self.rows.clear()

    def close(self) -> None:
        self.flush()
        if self.parquet_writer is not None:
            self.parquet_writer.close()
        if self.csv_handle is not None:
            self.csv_handle.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def run(
    input_path: Path,
    output_path: Path,
    plot_points_path: Path,
    frontier_path: Path,
    summary_path: Path,
    profile_path: Path = DEFAULT_PROFILE,
    smoke: bool = False,
    output_tokens: int = DEFAULT_OUTPUT_TOKENS,
    prefill_chunk_tokens: int = DEFAULT_PREFILL_CHUNK_TOKENS,
    phase_batches: tuple[int, ...] = DEFAULT_PHASE_BATCHES,
    input_tokens: int | None = None,
    kv_context_tokens: int | None = None,
) -> dict[str, object]:
    if output_tokens < 2:
        raise ValueError("output_tokens must be at least 2")
    if prefill_chunk_tokens <= 0:
        raise ValueError("prefill_chunk_tokens must be positive")
    resident_kv_tokens = int(kv_context_tokens or CONTEXTS["1m"])
    request_input_tokens = int(input_tokens or resident_kv_tokens)
    if resident_kv_tokens <= 0 or request_input_tokens <= 0:
        raise ValueError("input and KV-context token counts must be positive")
    if request_input_tokens > resident_kv_tokens:
        raise ValueError("input tokens cannot exceed the resident KV context")
    decode_steps = output_tokens - 1
    source = pd.read_csv(input_path)
    input_candidates = len(source)
    source = _valid_design_candidates(source)
    dropped_noop_pool_candidates = input_candidates - len(source)
    source = source[source["context"].eq("1m")].copy()
    source = _append_independent_pd_rows(source)
    specs = canonical_specs(source["spec_id"].astype(str).unique())
    source = source[source["spec_id"].isin(specs)].copy()
    if smoke:
        smoke_source = source[
            (source["model"] == "glm-5.2")
            & (source["context"] == "1m")
            & (source["batch"].isin([1, 64]))
            & (source["spec_id"].isin(["topo024", "topo027", "topo061"]))
        ]
        source = pd.concat(
            [
                smoke_source[smoke_source["pool_tier"] == "none"].head(20),
                smoke_source[smoke_source["pool_tier"] != "none"].head(60),
                smoke_source[
                    smoke_source["strategy"].isin(CASE1_ADDED_STRATEGIES)
                    & smoke_source["pool_tier"].eq("none")
                ].head(20),
                smoke_source[
                    smoke_source["strategy"].isin(CASE1_ADDED_STRATEGIES)
                    & smoke_source["pool_tier"].ne("none")
                ].head(20),
            ],
            ignore_index=True,
        )

    surrogate_profile = load_surrogate_profile(
        profile_path,
        context_path=None,
    )
    parallelism_profile = load_parallelism_profile()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_points_path.parent.mkdir(parents=True, exist_ok=True)
    frontier_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    result_keys = [
        "P", "D", "tp_p", "tp_d", "pcp", "dcp", "parallel_config",
        "ep", "pp", "moe_backend", "effective_replicas",
        "prefill_replicas", "decode_replicas", "prefill_batch", "decode_batch",
        "strategy_mode", "active_p_gpus", "active_d_gpus",
        "configured_p_gpus", "configured_d_gpus", "unused_p_gpus",
        "unused_d_gpus", "prefill_mem_needs_gb", "prefill_mem_overflow_gb",
        "decode_mem_needs_gb", "mem_overflow_gb",
        "prefill_comm_us", "decode_comm_us", "kv_transfer_us",
        "prefill_pool_contention_us", "decode_pool_contention_us",
        "prefill_memory_us", "prefill_memory_completion_us",
        "decode_memory_us", "decode_memory_completion_us",
        "prefill_pool_transfer_gb", "decode_pool_transfer_gb",
        "prefill_pool_bandwidth_gbps", "decode_pool_bandwidth_gbps",
        "pool_storage_gb", "pool_required_gb", "pool_kv_handoff_fraction",
        "memory_service", "prefill_chunk_tokens", "prefill_chunks_per_request",
        "prefill_total_chunks", "prefill_input_tokens",
        "prefill_history_tokens", "kv_context_tokens", "prefill_phase_us",
        "prefill_total_us",
        "ttft_us", "tpot_us", "interactivity_per_s",
        "interactivity_us", "d_decode_us", "tgs_tok_s",
        "e2e_time_us", "tgs_service_time_us", "tgs_execution_mode",
        "e2e_tokens_per_request", "colocated_prefill_interference_us_per_token",
        "prefill_comm_source", "decode_comm_source", "status",
    ]
    fieldnames = [
        "model", "spec_id", "source_spec_id", "family", "context", "batch",
        "strategy", "pool_tier", "pool_nodes", "pool_content", "pool_fanout",
        "physical_links_per_gpu", "link_rate_gbps_directional",
        "endpoint_bandwidth_gbps_directional", "timing_source",
        "output_tokens", "decode_steps",
    ] + result_keys
    plot_columns = [
        "model", "spec_id", "family", "context", "batch", "strategy",
        "prefill_batch", "decode_batch", "prefill_replicas", "decode_replicas",
        "strategy_mode", "pcp", "dcp", "moe_backend", "pool_tier", "pool_nodes",
        "pool_content", "pool_fanout", "ttft_us", "tpot_us",
        "interactivity_per_s", "tgs_tok_s", "status",
        "pool_storage_gb", "pool_required_gb", "pool_kv_handoff_fraction",
        "prefill_input_tokens", "kv_context_tokens", "output_tokens",
        "decode_steps",
    ]

    feasible = 0
    total = 0
    plot_rows: list[dict[str, object]] = []
    variants_cache: dict[tuple[str, str], list] = {}
    prefill_cache: dict[tuple[object, ...], dict[str, float | str]] = {}
    decode_cache: dict[tuple[object, ...], dict[str, float | str]] = {}
    transfer_cache: dict[tuple[object, ...], float] = {}
    with ResultWriter(output_path, fieldnames) as writer:
        for row_index, (_, row) in enumerate(source.iterrows(), start=1):
            strategy = CASE1_STRATEGIES.get(str(row["strategy"]))
            if strategy is None:
                continue
            spec = specs[str(row["spec_id"])]
            model = load_model_profile(str(row["model"]))
            variant_key = (str(row["model"]), str(row["strategy"]))
            if variant_key not in variants_cache:
                variants_cache[variant_key] = parallel_variants(
                    strategy, model, parallelism_profile
                )
            variants = variants_cache[variant_key]
            resources = strategy_resources(
                str(row["strategy"]), *_strategy_fields(strategy)
            )
            disaggregated = bool(resources["disaggregated"])
            prefill_batch_options = (
                tuple(sorted(set(int(value) for value in phase_batches)))
                if disaggregated
                else (int(row["batch"]),)
            )
            prefill_by_batch_pcp = {}
            for prefill_batch in prefill_batch_options:
                for pcp in {variant.pcp for variant in variants}:
                    key = (
                        str(row["model"]), str(row["context"]), prefill_batch,
                        int(strategy["tp_p"]), int(strategy["ep"]),
                        int(strategy["pp"]), spec.spec_id, pcp,
                        prefill_chunk_tokens, request_input_tokens,
                        resident_kv_tokens,
                    )
                    if key not in prefill_cache:
                        representative = next(
                            v for v in variants if v.pcp == pcp
                        )
                        prefill_cache[key] = prefill_communication(
                            row,
                            strategy,
                            representative,
                            spec,
                            surrogate_profile,
                            chunk_tokens=prefill_chunk_tokens,
                            prefill_batch=prefill_batch,
                            input_tokens=request_input_tokens,
                            kv_context_tokens=resident_kv_tokens,
                        )
                    prefill_by_batch_pcp[(prefill_batch, pcp)] = prefill_cache[key]
            decode_by_dcp = {}
            for dcp in {variant.dcp for variant in variants}:
                key = (
                    str(row["model"]), int(row["batch"]),
                    str(row["strategy"]), spec.spec_id, dcp, decode_steps,
                )
                if key not in decode_cache:
                    representative = next(v for v in variants if v.dcp == dcp)
                    decode_cache[key] = decode_communication(
                        row,
                        strategy,
                        representative,
                        spec,
                        surrogate_profile,
                        decode_steps,
                    )
                decode_by_dcp[dcp] = decode_cache[key]
            transfer_by_batch = {}
            for prefill_batch in prefill_batch_options:
                transfer_key = (
                    str(row["model"]), str(row["context"]), prefill_batch,
                    str(row["strategy"]), spec.spec_id, resident_kv_tokens,
                )
                if transfer_key not in transfer_cache:
                    transfer_cache[transfer_key] = kv_transfer_us(
                        row,
                        strategy,
                        spec,
                        transfer_batch=prefill_batch,
                        kv_context_tokens=resident_kv_tokens,
                    )
                transfer_by_batch[prefill_batch] = transfer_cache[transfer_key]

            def pool_cap(active_gpus: int) -> float:
                active = spec.rebuild_at(active_gpus)
                return min(
                    active_gpus * ENDPOINT_BANDWIDTH_GBPS_BYTES,
                    active.bisection_bw_gbps / 8.0,
                )

            for variant in variants:
                phase_batch_results: list[dict[str, object]] = []
                for prefill_batch in prefill_batch_options:
                    result = roofline._evaluate(
                        row,
                        strategy,
                        variant,
                        prefill_by_batch_pcp[(prefill_batch, variant.pcp)],
                        decode_by_dcp[variant.dcp],
                        transfer_by_batch[prefill_batch],
                        str(row.get("pool_tier", "none")),
                        int(row.get("pool_nodes", 0)),
                        str(row.get("pool_content", "none")),
                        str(row.get("pool_fanout", "sidecar")),
                        parallelism_profile,
                        pool_bandwidth_cap_fn=pool_cap,
                        decode_steps=decode_steps,
                        prefill_batch=prefill_batch,
                        prefill_chunk_tokens=prefill_chunk_tokens,
                        prefill_input_tokens=request_input_tokens,
                        kv_context_tokens=resident_kv_tokens,
                        prefill_kv_shards=variant.pcp,
                    )
                    result["e2e_time_us"] = (
                        float(result["prefill_total_us"])
                        + float(result["d_decode_us"])
                    )
                    if disaggregated:
                        result["colocated_prefill_interference_us_per_token"] = 0.0
                    else:
                        interference = (
                            float(result["prefill_phase_us"]) / decode_steps
                        )
                        result["colocated_prefill_interference_us_per_token"] = (
                            interference
                        )
                        if math.isfinite(float(result["tpot_us"])):
                            result["tpot_us"] = colocated_tpot_with_prefill_us(
                                float(result["tpot_us"]),
                                float(result["prefill_phase_us"]),
                                decode_steps,
                            )
                            result["interactivity_per_s"] = 1e6 / float(result["tpot_us"])
                            result["interactivity_us"] = float(result["tpot_us"])
                    result["tgs_execution_mode"] = (
                        "phase-rate-limited" if disaggregated else "serialized"
                    )
                    result["e2e_tokens_per_request"] = (
                        request_input_tokens + output_tokens
                    )
                    result["tgs_tok_s"] = end_to_end_tgs_per_gpu(
                        input_tokens=request_input_tokens,
                        output_tokens=output_tokens,
                        prefill_time_us=float(result["prefill_phase_us"]),
                        decode_time_us=float(result["d_decode_us"]),
                        replicas=int(result["effective_replicas"]),
                        batch=int(row["batch"]),
                        gpus=CASE1_GPUS,
                        disaggregated=disaggregated,
                        prefill_replicas=int(result["prefill_replicas"]),
                        decode_replicas=int(result["decode_replicas"]),
                        prefill_batch=int(result["prefill_batch"]),
                        decode_batch=int(result["decode_batch"]),
                        kv_transfer_time_us=(
                            float(result["kv_transfer_us"])
                            if disaggregated
                            else 0.0
                        ),
                    )
                    request_rate_per_us = (
                        float(result["tgs_tok_s"])
                        * CASE1_GPUS
                        / ((request_input_tokens + output_tokens) * 1e6)
                    )
                    result["tgs_service_time_us"] = (
                        1.0 / request_rate_per_us
                        if request_rate_per_us > 0
                        else math.inf
                    )
                    if not math.isfinite(float(result["tgs_tok_s"])):
                        raise RuntimeError(
                            f"non-finite TGS for {row['model']}"
                        )
                    phase_batch_results.append(result)

                feasible_phase_batches = [
                    result
                    for result in phase_batch_results
                    if result["status"] == "ok"
                ]
                retained_results = (
                    _retain_phase_batch_frontier(feasible_phase_batches)
                    if feasible_phase_batches
                    else phase_batch_results[:1]
                )
                for result in retained_results:
                    record = {
                        "model": str(row["model"]),
                        "spec_id": spec.spec_id,
                        "source_spec_id": spec.source_spec_id,
                        "family": spec.family,
                        "context": str(row["context"]),
                        "batch": int(row["batch"]),
                        "strategy": str(row["strategy"]),
                        "pool_tier": str(row.get("pool_tier", "none")),
                        "pool_nodes": int(row.get("pool_nodes", 0)),
                        "pool_content": str(row.get("pool_content", "none")),
                        "pool_fanout": str(row.get("pool_fanout", "sidecar")),
                        "physical_links_per_gpu": LINKS_PER_GPU,
                        "link_rate_gbps_directional": LINK_RATE_GBPS,
                        "endpoint_bandwidth_gbps_directional": ENDPOINT_BANDWIDTH_GBPS,
                        "timing_source": "surrogate-only",
                        "output_tokens": output_tokens,
                        "decode_steps": decode_steps,
                    }
                    record.update({key: result[key] for key in result_keys})
                    writer.write(record)
                    total += 1
                    if result["status"] == "ok":
                        feasible += 1
                        if str(row["context"]) == "1m":
                            plot_rows.append(
                                {key: record[key] for key in plot_columns}
                            )
            if row_index % 10_000 == 0:
                print(
                    f"[case1] {row_index:,}/{len(source):,} base rows, "
                    f"{total:,} expanded",
                    flush=True,
                )

    expanded_plot = pd.DataFrame(plot_rows)
    plot = _optimize_parallelism(expanded_plot)
    plot.to_csv(
        plot_points_path,
        index=False,
        compression={"method": "gzip", "compresslevel": 1},
    )
    fronts = []
    for model, group in plot.groupby("model"):
        front = _upper_right_frontier(group).copy()
        front["frontier_model"] = model
        fronts.append(front)
    frontier = pd.concat(fronts, ignore_index=True)
    frontier.to_csv(frontier_path, index=False)

    summary = {
        "profile": {
            "gpus": CASE1_GPUS,
            "physical_links_per_gpu": LINKS_PER_GPU,
            "link_rate_gbps_per_direction": LINK_RATE_GBPS,
            "endpoint_bandwidth_gbps_per_direction": ENDPOINT_BANDWIDTH_GBPS,
            "endpoint_bandwidth_GBps_per_direction": ENDPOINT_BANDWIDTH_GBPS_BYTES,
            "timing_source": "surrogate-only",
            "ns3_validation": False,
            "output_tokens": output_tokens,
            "decode_steps": decode_steps,
            "context": "1m",
            "input_tokens": request_input_tokens,
            "kv_context_tokens": resident_kv_tokens,
            "prefill_history_tokens": resident_kv_tokens - request_input_tokens,
            "prefill_chunk_tokens": prefill_chunk_tokens,
            "prefill_batch_values": list(phase_batches),
            "batch_policy": "phase-specific chunked prefill and decode batches",
            "bundle_model": (
                "18 physical 200-Gb/s links per GPU; logical topology edges "
                "may bundle those links"
            ),
            "profile": _reported_path(profile_path),
        },
        "input": _reported_path(input_path),
        "output": _reported_path(output_path),
        "input_candidates": int(input_candidates),
        "dropped_noop_pool_candidates": int(dropped_noop_pool_candidates),
        "canonical_topologies": len(specs),
        "canonical_spec_ids": sorted(specs),
        "independent_pd_strategies": len(CASE1_ADDED_STRATEGIES),
        "base_candidates": int(len(source)),
        "expanded_candidates": int(total),
        "feasible_candidates": int(feasible),
        "one_million_context_feasible": {
            model: int(len(group))
            for model, group in expanded_plot.groupby("model")
        },
        "parallelism_optimized_plot_points": {
            model: int(len(group)) for model, group in plot.groupby("model")
        },
        "frontier_points": {
            model: int(len(group))
            for model, group in frontier.groupby("frontier_model")
        },
        "tgs_unit": "tokens/GPU/s",
        "tgs_definition": (
            "request_rate * (input_tokens + output_tokens) / gpus; "
            "disaggregated request rate is the minimum of independent "
            "prefill, KV-transfer, and decode rates"
        ),
        "batch_policy": (
            "disaggregated prefill and decode batches are selected "
            "independently; colocated execution uses one shared batch"
        ),
        "interactivity_definition": (
            "1/TPOT; colocated TPOT includes chunked-prefill service time "
            "amortized across output steps"
        ),
        "interactivity_unit": "tokens/s",
        "global_frontier_pool_points": {
            model: int(
                len(group[
                    (group["pool_tier"] != "none")
                    & (group["pool_content"] != "none")
                ])
            )
            for model, group in frontier.groupby("frontier_model")
        },
        "matched_pool_gain": {
            model: _controlled_gain(expanded_plot, model)
            for model in sorted(plot["model"].unique())
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--plot-points", type=Path, default=DEFAULT_PLOT_POINTS)
    parser.add_argument("--frontier", type=Path, default=DEFAULT_FRONTIER)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--output-tokens",
        type=int,
        default=DEFAULT_OUTPUT_TOKENS,
        help="Total generated tokens, including the first token.",
    )
    parser.add_argument(
        "--input-tokens",
        type=int,
        default=0,
        help=(
            "New prefill tokens per request; zero uses the full KV context."
        ),
    )
    parser.add_argument(
        "--kv-context-tokens",
        type=int,
        default=0,
        help=(
            "Resident KV tokens used for capacity and decode; zero uses the "
            "configured context."
        ),
    )
    parser.add_argument(
        "--prefill-chunk-tokens",
        type=int,
        default=DEFAULT_PREFILL_CHUNK_TOKENS,
        help="Maximum tokens in one prefill chunk (default: 8192).",
    )
    parser.add_argument(
        "--phase-batches",
        default=",".join(str(value) for value in DEFAULT_PHASE_BATCHES),
        help="Comma-separated prefill batch choices for disaggregated execution.",
    )
    args = parser.parse_args()
    phase_batches = tuple(
        sorted(
            {
                int(value)
                for value in str(args.phase_batches).split(",")
                if value.strip()
            }
        )
    )
    if not phase_batches or min(phase_batches) <= 0:
        parser.error("--phase-batches must contain positive integers")
    run(
        input_path=args.input,
        output_path=args.output,
        plot_points_path=args.plot_points,
        frontier_path=args.frontier,
        summary_path=args.summary,
        profile_path=args.profile,
        smoke=args.smoke,
        output_tokens=args.output_tokens,
        prefill_chunk_tokens=args.prefill_chunk_tokens,
        phase_batches=phase_batches,
        input_tokens=args.input_tokens or None,
        kv_context_tokens=args.kv_context_tokens or None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
