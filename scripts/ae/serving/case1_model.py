"""Communication and serving-time calculations for the fixed H200 endpoint budget."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable

import pandas as pd

from .pdsplit_strategies import STRATEGIES
from .prefill_bulk_model import predict_collective_us
from .case1_fair_budget import (
    ENDPOINT_BANDWIDTH_GBPS,
    LINK_RATE_GBPS,
    LINKS_PER_GPU,
    fair_topology_cli,
)
from .serving_roofline import (
    load_model_profile,
    strategy_resources,
)
from .topo_grammar import LINK_TECH_MAP, TopoSpec, enumerate_128gpu_specs


REPO = Path(__file__).resolve().parents[3]
CASE1_GPUS = 128
ENDPOINT_BANDWIDTH_GBPS_BYTES = ENDPOINT_BANDWIDTH_GBPS / 8.0
LINK_PROFILE = "case1_h200_200g"
CONTEXTS = {"128k": 131_072, "1m": 1_048_576}
AR_PER_LAYER = 2
EP_EXCHANGES_PER_LAYER = 2
DEFAULT_OUTPUT_TOKENS = 1024
DEFAULT_PREFILL_CHUNK_TOKENS = 8192

DEFAULT_INPUT = REPO / "configs/results/pool_dse/pool_dse_candidates_full.csv"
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
            # The parallelism grid contains partial TP x EP x PP groups. They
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
    shared_replicas = int(replicas or 0)
    shared_batch = int(batch or 0)
    prefill_replicas = int(prefill_replicas or shared_replicas)
    decode_replicas = int(decode_replicas or shared_replicas)
    prefill_batch = int(prefill_batch or shared_batch)
    decode_batch = int(decode_batch or shared_batch)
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
        if shared_replicas <= 0 or shared_batch <= 0:
            return 0.0
        request_rate_per_us = (
            shared_replicas
            * shared_batch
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
