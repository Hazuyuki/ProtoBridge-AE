#!/usr/bin/env python3
"""Failure-aware routing terms for one permanent optical-link outage.

The model keeps transient BER on every surviving optical link.  It removes
one physical link from the topology, reroutes communication over the remaining
links, and recomputes path exposure and bottleneck load.  Parallel physical
links are represented as one edge bundle whose capacity decreases by one when
the selected member fails.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Iterable

import numpy as np

from optical_route_exposure import (
    communication_pairs,
    grouped_communication_pairs,
    grouped_pd_communication_pairs,
)
from scale_placement import (
    TIER_DISTANCE_M,
    placement_for,
    rail_fattree_shape,
    rail_leaf_id,
    resolve_medium,
)


@dataclass(frozen=True)
class GraphEdge:
    u: int
    v: int
    capacity: int
    optical: bool
    label: str


@dataclass(frozen=True)
class FabricGraph:
    node_count: int
    edges: tuple[GraphEdge, ...]
    endpoint_nodes: tuple[int, ...]
    family: str


@dataclass(frozen=True)
class RouteMetrics:
    reachable_fraction: float
    transfer_fraction: float
    optical_hops: float
    work_fraction: float
    mean_hops: float
    bottleneck_load: float
    edge_loads: tuple[float, ...]
    sampled_transfers: int


@dataclass(frozen=True)
class FailureImpact:
    failed_edge: int
    failed_link: str
    reachable_fraction: float
    affected_fraction: float
    path_stretch: float
    capacity_pressure: float
    raw_latency_scale: float
    transfer_fraction: float
    optical_hops: float
    work_fraction: float
    mean_hops: float
    sampled_transfers: int


class _GraphBuilder:
    def __init__(self) -> None:
        self._labels: dict[str, int] = {}
        self._edges: list[GraphEdge] = []

    def node(self, label: str) -> int:
        if label not in self._labels:
            self._labels[label] = len(self._labels)
        return self._labels[label]

    def edge(
        self,
        left: str,
        right: str,
        *,
        capacity: int = 1,
        optical: bool = False,
        label: str,
    ) -> int:
        if capacity <= 0:
            raise ValueError("edge capacity must be positive")
        edge = GraphEdge(
            self.node(left),
            self.node(right),
            int(capacity),
            bool(optical),
            label,
        )
        self._edges.append(edge)
        return len(self._edges) - 1

    def finish(self, endpoint_nodes: Iterable[int], family: str) -> FabricGraph:
        return FabricGraph(
            node_count=len(self._labels),
            edges=tuple(self._edges),
            endpoint_nodes=tuple(int(node) for node in endpoint_nodes),
            family=family,
        )


def _is_optical(tier: str) -> bool:
    return resolve_medium(tier, "reach_gated", TIER_DISTANCE_M[tier]) == "optical"


def _upper_tier(spec) -> str:
    return "inter_row" if placement_for(spec).num_rows > 1 else "inter_rack"


def build_fabric_graph(
    spec,
    force_inter_switch_optical: bool = False,
) -> FabricGraph:
    """Build the routed fabric graph used by the scale study."""
    builder = _GraphBuilder()
    family = spec.family

    if family == "hypercube":
        nodes = [builder.node(f"g{rank}") for rank in range(spec.N)]
        dimensions = spec.hypercube_dims or int(math.log2(spec.N))
        placement = placement_for(spec)
        for source in range(spec.N):
            for dimension in range(dimensions):
                destination = source ^ (1 << dimension)
                if source >= destination:
                    continue
                _, tier = placement.link_distance(source, destination)
                builder.edge(
                    f"g{source}",
                    f"g{destination}",
                    optical=_is_optical(tier),
                    label=f"g{source}<->g{destination}",
                )
        return builder.finish(nodes, family)

    if family == "fattree":
        radix = spec.radix or 8
        leaves = math.ceil(spec.N / radix)
        spines = radix
        endpoints = [builder.node(f"l{rank // radix}") for rank in range(spec.N)]
        optical = force_inter_switch_optical or _is_optical(_upper_tier(spec))
        for leaf in range(leaves):
            for spine in range(spines):
                builder.edge(
                    f"l{leaf}",
                    f"s{spine}",
                    optical=optical,
                    label=f"leaf{leaf}<->spine{spine}",
                )
        return builder.finish(endpoints, family)

    if family == "leafspine":
        leaves = spec.num_leaf or 8
        spines = spec.num_spine or 8
        gpus_per_leaf = max(spec.N // leaves, 1)
        endpoints = [
            builder.node(f"l{min(rank // gpus_per_leaf, leaves - 1)}")
            for rank in range(spec.N)
        ]
        optical = force_inter_switch_optical or _is_optical(_upper_tier(spec))
        for leaf in range(leaves):
            for spine in range(spines):
                builder.edge(
                    f"l{leaf}",
                    f"s{spine}",
                    optical=optical,
                    label=f"leaf{leaf}<->spine{spine}",
                )
        return builder.finish(endpoints, family)

    if family == "3levelhier":
        leaves = spec.num_leaf or 8
        mids = spec.num_mid or 4
        spines = spec.num_spine or 8
        gpus_per_leaf = max(spec.N // leaves, 1)
        leaves_per_mid = max(leaves // mids, 1)
        endpoints = [
            builder.node(f"l{min(rank // gpus_per_leaf, leaves - 1)}")
            for rank in range(spec.N)
        ]
        # The logical route uses each leaf's home mid.  The upper tier then
        # supplies alternate spines when one optical mid-spine link is down.
        for leaf in range(leaves):
            home_mid = min(leaf // leaves_per_mid, mids - 1)
            builder.edge(
                f"l{leaf}",
                f"m{home_mid}",
                optical=False,
                label=f"leaf{leaf}<->mid{home_mid}",
            )
        optical = force_inter_switch_optical or _is_optical(_upper_tier(spec))
        for mid in range(mids):
            for spine in range(spines):
                builder.edge(
                    f"m{mid}",
                    f"s{spine}",
                    optical=optical,
                    label=f"mid{mid}<->spine{spine}",
                )
        return builder.finish(endpoints, family)

    if family == "dragonflyplus":
        groups = spec.num_leaf or 8
        routers = spec.dfly_routers_per_group or 1
        total_routers = groups * routers
        gpus_per_router = max(spec.N // total_routers, 1)
        endpoints = [
            builder.node(
                f"r{min(rank // gpus_per_router, total_routers - 1)}"
            )
            for rank in range(spec.N)
        ]
        for group in range(groups):
            for left in range(routers):
                for right in range(left + 1, routers):
                    a = group * routers + left
                    b = group * routers + right
                    builder.edge(
                        f"r{a}",
                        f"r{b}",
                        optical=False,
                        label=f"router{a}<->router{b}",
                    )
        optical = force_inter_switch_optical or _is_optical(_upper_tier(spec))
        for left_group in range(groups):
            for right_group in range(left_group + 1, groups):
                left = left_group * routers
                right = right_group * routers
                builder.edge(
                    f"r{left}",
                    f"r{right}",
                    optical=optical,
                    label=f"gateway{left_group}<->gateway{right_group}",
                )
        return builder.finish(endpoints, family)

    if family == "railfattree":
        leaves_per_rail, leaves, spines, cores, links = rail_fattree_shape(spec)
        ranks = np.arange(spec.N, dtype=np.int64)
        endpoint_leaves = rail_leaf_id(spec, ranks)
        endpoints = [builder.node(f"l{int(leaf)}") for leaf in endpoint_leaves]
        optical = force_inter_switch_optical or _is_optical(_upper_tier(spec))
        if cores:
            switches_per_group = 32
            for leaf in range(leaves):
                first_spine = (leaf // switches_per_group) * switches_per_group
                for spine in range(first_spine, first_spine + switches_per_group):
                    builder.edge(
                        f"l{leaf}",
                        f"s{spine}",
                        optical=optical,
                        label=f"leaf{leaf}<->spine{spine}",
                    )
            planes = cores // switches_per_group
            for spine in range(spines):
                plane = (spine % switches_per_group) % planes
                first_core = plane * switches_per_group
                for core in range(first_core, first_core + switches_per_group):
                    builder.edge(
                        f"s{spine}",
                        f"c{core}",
                        optical=optical,
                        label=f"spine{spine}<->core{core}",
                    )
        else:
            for leaf in range(leaves):
                for spine in range(spines):
                    builder.edge(
                        f"l{leaf}",
                        f"s{spine}",
                        capacity=links,
                        optical=optical,
                        label=f"leaf{leaf}<->spine{spine}",
                    )
        return builder.finish(endpoints, family)

    raise ValueError(f"unsupported failure-aware topology family {family}")


def _pair_demands(
    graph: FabricGraph,
    source: np.ndarray,
    destination: np.ndarray,
) -> dict[int, dict[int, float]]:
    source_nodes = np.asarray(graph.endpoint_nodes, dtype=np.int64)[source]
    destination_nodes = np.asarray(graph.endpoint_nodes, dtype=np.int64)[destination]
    keys = source_nodes * graph.node_count + destination_nodes
    unique, counts = np.unique(keys, return_counts=True)
    demands: dict[int, dict[int, float]] = defaultdict(dict)
    for key, count in zip(unique, counts):
        src = int(key // graph.node_count)
        dst = int(key % graph.node_count)
        demands[src][dst] = float(count)
    return demands


def _capacities(graph: FabricGraph, failed_edge: int | None) -> np.ndarray:
    capacity = np.fromiter((edge.capacity for edge in graph.edges), dtype=np.int64)
    if failed_edge is not None:
        if failed_edge < 0 or failed_edge >= len(graph.edges):
            raise IndexError(f"failed edge {failed_edge} outside graph")
        if not graph.edges[failed_edge].optical:
            raise ValueError("the selected failed edge is not optical")
        capacity[failed_edge] -= 1
    return capacity


def _complete_bipartite_layout(
    graph: FabricGraph,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Return leaf/switch matrices when the graph is a complete bipartite fabric."""
    cache_key = id(graph)
    if cache_key in _BIPARTITE_LAYOUT_CACHE:
        return _BIPARTITE_LAYOUT_CACHE[cache_key]

    leaf_nodes = np.unique(np.asarray(graph.endpoint_nodes, dtype=np.int64))
    leaf_set = set(int(node) for node in leaf_nodes)
    switch_nodes = np.asarray(
        [node for node in range(graph.node_count) if node not in leaf_set],
        dtype=np.int64,
    )
    if not len(leaf_nodes) or not len(switch_nodes):
        _BIPARTITE_LAYOUT_CACHE[cache_key] = None
        return None

    leaf_index = {int(node): index for index, node in enumerate(leaf_nodes)}
    switch_index = {
        int(node): index for index, node in enumerate(switch_nodes)
    }
    edge_ids = np.full(
        (len(leaf_nodes), len(switch_nodes)), -1, dtype=np.int64
    )
    optical = np.zeros_like(edge_ids, dtype=bool)
    for edge_id, edge in enumerate(graph.edges):
        if edge.u in leaf_set and edge.v in switch_index:
            leaf, switch = edge.u, edge.v
        elif edge.v in leaf_set and edge.u in switch_index:
            leaf, switch = edge.v, edge.u
        else:
            _BIPARTITE_LAYOUT_CACHE[cache_key] = None
            return None
        row = leaf_index[leaf]
        column = switch_index[switch]
        if edge_ids[row, column] >= 0:
            _BIPARTITE_LAYOUT_CACHE[cache_key] = None
            return None
        edge_ids[row, column] = edge_id
        optical[row, column] = edge.optical

    if np.any(edge_ids < 0):
        _BIPARTITE_LAYOUT_CACHE[cache_key] = None
        return None

    node_to_leaf = np.full(graph.node_count, -1, dtype=np.int64)
    node_to_leaf[leaf_nodes] = np.arange(len(leaf_nodes), dtype=np.int64)
    layout = (leaf_nodes, node_to_leaf, edge_ids, optical)
    _BIPARTITE_LAYOUT_CACHE[cache_key] = layout
    return layout


def _complete_bipartite_route_metrics(
    graph: FabricGraph,
    source: np.ndarray,
    destination: np.ndarray,
    failed_edge: int | None,
    layout: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> RouteMetrics:
    """Evaluate exact ECMP loads without repeating equivalent graph searches."""
    _, node_to_leaf, edge_ids, optical = layout
    capacities = _capacities(graph, failed_edge)
    link_capacity = capacities[edge_ids]
    source_nodes = np.asarray(graph.endpoint_nodes, dtype=np.int64)[source]
    destination_nodes = np.asarray(graph.endpoint_nodes, dtype=np.int64)[
        destination
    ]
    source_leaves = node_to_leaf[source_nodes]
    destination_leaves = node_to_leaf[destination_nodes]
    pair_keys = source_leaves * edge_ids.shape[0] + destination_leaves
    unique, pair_counts = np.unique(pair_keys, return_counts=True)
    pair_source = unique // edge_ids.shape[0]
    pair_destination = unique % edge_ids.shape[0]
    demand = pair_counts.astype(float)

    edge_loads = np.zeros(len(graph.edges), dtype=float)
    total_transfers = float(len(source))
    reachable_transfers = float(demand[pair_source == pair_destination].sum())
    exposed_transfers = 0.0
    optical_work = 0.0
    # Each logical transfer also traverses its source and destination access
    # links.  The graph collapses those links into the endpoint switch.
    total_hop_work = 2.0 * total_transfers

    remote = pair_source != pair_destination
    pair_source = pair_source[remote]
    pair_destination = pair_destination[remote]
    demand = demand[remote]
    chunk_size = 8192
    for begin in range(0, len(demand), chunk_size):
        end = min(begin + chunk_size, len(demand))
        src = pair_source[begin:end]
        dst = pair_destination[begin:end]
        amount = demand[begin:end]
        weights = link_capacity[src] * link_capacity[dst]
        path_count = weights.sum(axis=1)
        valid = path_count > 0
        if not np.any(valid):
            continue
        src = src[valid]
        dst = dst[valid]
        amount = amount[valid]
        weights = weights[valid]
        shares = weights * (amount / path_count[valid])[:, None]

        np.add.at(edge_loads, edge_ids[src].ravel(), shares.ravel())
        np.add.at(edge_loads, edge_ids[dst].ravel(), shares.ravel())
        optical_edges = optical[src].astype(np.int8) + optical[dst]
        exposed_transfers += float(shares[optical_edges > 0].sum())
        optical_work += float((shares * optical_edges).sum())
        reachable_transfers += float(amount.sum())
        total_hop_work += float(2.0 * amount.sum())

    active = capacities > 0
    bottleneck = float(
        np.max(edge_loads[active] / capacities[active])
        if active.any()
        else 0.0
    )
    return RouteMetrics(
        reachable_fraction=(
            reachable_transfers / total_transfers if total_transfers else 1.0
        ),
        transfer_fraction=(
            exposed_transfers / total_transfers if total_transfers else 0.0
        ),
        optical_hops=(
            optical_work / exposed_transfers if exposed_transfers else 1.0
        ),
        work_fraction=(
            optical_work / total_hop_work if total_hop_work else 0.0
        ),
        mean_hops=(
            total_hop_work / total_transfers if total_transfers else 0.0
        ),
        bottleneck_load=bottleneck,
        edge_loads=tuple(float(value) for value in edge_loads),
        sampled_transfers=int(total_transfers),
    )


def _rail_tiered_layout(
    graph: FabricGraph,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
] | None:
    """Extract leaf-spine and spine-core matrices from a tiered rail fabric."""
    cache_key = id(graph)
    if cache_key in _RAIL_TIERED_LAYOUT_CACHE:
        return _RAIL_TIERED_LAYOUT_CACHE[cache_key]
    if graph.family != "railfattree":
        _RAIL_TIERED_LAYOUT_CACHE[cache_key] = None
        return None

    leaves = np.unique(np.asarray(graph.endpoint_nodes, dtype=np.int64))
    leaf_set = set(int(node) for node in leaves)
    spine_set: set[int] = set()
    for edge in graph.edges:
        if edge.u in leaf_set and edge.v not in leaf_set:
            spine_set.add(edge.v)
        elif edge.v in leaf_set and edge.u not in leaf_set:
            spine_set.add(edge.u)
    core_set = set(range(graph.node_count)) - leaf_set - spine_set
    if not spine_set or not core_set:
        _RAIL_TIERED_LAYOUT_CACHE[cache_key] = None
        return None

    spines = np.asarray(sorted(spine_set), dtype=np.int64)
    cores = np.asarray(sorted(core_set), dtype=np.int64)
    leaf_index = {int(node): index for index, node in enumerate(leaves)}
    spine_index = {int(node): index for index, node in enumerate(spines)}
    core_index = {int(node): index for index, node in enumerate(cores)}
    leaf_edges = np.full((len(leaves), len(spines)), -1, dtype=np.int64)
    core_edges = np.full((len(spines), len(cores)), -1, dtype=np.int64)
    leaf_optical = np.zeros_like(leaf_edges, dtype=bool)
    core_optical = np.zeros_like(core_edges, dtype=bool)

    for edge_id, edge in enumerate(graph.edges):
        if edge.u in leaf_set and edge.v in spine_set:
            leaf, spine = edge.u, edge.v
        elif edge.v in leaf_set and edge.u in spine_set:
            leaf, spine = edge.v, edge.u
        else:
            leaf = spine = -1
        if leaf >= 0:
            row, column = leaf_index[leaf], spine_index[spine]
            leaf_edges[row, column] = edge_id
            leaf_optical[row, column] = edge.optical
            continue

        if edge.u in spine_set and edge.v in core_set:
            spine, core = edge.u, edge.v
        elif edge.v in spine_set and edge.u in core_set:
            spine, core = edge.v, edge.u
        else:
            _RAIL_TIERED_LAYOUT_CACHE[cache_key] = None
            return None
        row, column = spine_index[spine], core_index[core]
        core_edges[row, column] = edge_id
        core_optical[row, column] = edge.optical

    node_to_leaf = np.full(graph.node_count, -1, dtype=np.int64)
    node_to_leaf[leaves] = np.arange(len(leaves), dtype=np.int64)
    layout = (
        node_to_leaf,
        leaf_edges,
        core_edges,
        leaf_optical,
        core_optical,
    )
    _RAIL_TIERED_LAYOUT_CACHE[cache_key] = layout
    return layout


def _rail_tiered_route_metrics(
    graph: FabricGraph,
    source: np.ndarray,
    destination: np.ndarray,
    failed_edge: int | None,
    layout: tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ],
) -> RouteMetrics:
    """Evaluate equal-cost paths through a regular leaf-spine-core fabric."""
    node_to_leaf, leaf_edges, core_edges, leaf_optical, core_optical = layout
    capacities = _capacities(graph, failed_edge)
    leaf_capacity = np.zeros_like(leaf_edges, dtype=float)
    core_capacity = np.zeros_like(core_edges, dtype=float)
    leaf_present = leaf_edges >= 0
    core_present = core_edges >= 0
    leaf_capacity[leaf_present] = capacities[leaf_edges[leaf_present]]
    core_capacity[core_present] = capacities[core_edges[core_present]]

    source_nodes = np.asarray(graph.endpoint_nodes, dtype=np.int64)[source]
    destination_nodes = np.asarray(graph.endpoint_nodes, dtype=np.int64)[
        destination
    ]
    source_leaves = node_to_leaf[source_nodes]
    destination_leaves = node_to_leaf[destination_nodes]
    leaf_count = leaf_edges.shape[0]
    demand = np.zeros((leaf_count, leaf_count), dtype=float)
    np.add.at(demand, (source_leaves, destination_leaves), 1.0)

    edge_loads = np.zeros(len(graph.edges), dtype=float)
    total_transfers = float(len(source))
    reachable_transfers = float(np.trace(demand))
    exposed_transfers = 0.0
    total_hop_work = 2.0 * total_transfers

    common_paths = leaf_capacity @ leaf_capacity.T
    local_mask = common_paths > 0
    np.fill_diagonal(local_mask, False)
    local_source, local_destination = np.nonzero(
        local_mask & (demand > 0)
    )
    if len(local_source):
        amount = demand[local_source, local_destination]
        weights = (
            leaf_capacity[local_source] * leaf_capacity[local_destination]
        )
        shares = weights * (
            amount / common_paths[local_source, local_destination]
        )[:, None]
        src_edges = leaf_edges[local_source]
        dst_edges = leaf_edges[local_destination]
        src_valid = src_edges >= 0
        dst_valid = dst_edges >= 0
        np.add.at(edge_loads, src_edges[src_valid], shares[src_valid])
        np.add.at(edge_loads, dst_edges[dst_valid], shares[dst_valid])
        optical_count = (
            leaf_optical[local_source].astype(np.int8)
            + leaf_optical[local_destination]
        )
        exposed_transfers += float(shares[optical_count > 0].sum())
        reachable_transfers += float(amount.sum())
        total_hop_work += float(2.0 * amount.sum())

    remote_demand = demand.copy()
    remote_demand[local_mask] = 0.0
    np.fill_diagonal(remote_demand, 0.0)
    half_paths = leaf_capacity @ core_capacity
    electrical_leaf = np.where(leaf_optical, 0.0, leaf_capacity)
    electrical_core = np.where(core_optical, 0.0, core_capacity)
    electrical_half_paths = electrical_leaf @ electrical_core
    profile_rows = np.concatenate(
        (half_paths, electrical_half_paths), axis=1
    )
    unique_profiles, profile_id = np.unique(
        profile_rows, axis=0, return_inverse=True
    )
    core_count = core_edges.shape[1]
    path_profiles = unique_profiles[:, :core_count]
    electrical_profiles = unique_profiles[:, core_count:]

    for leaf in range(leaf_count):
        for profile in range(len(unique_profiles)):
            members = profile_id == profile
            outgoing = float(remote_demand[leaf, members].sum())
            incoming = float(remote_demand[members, leaf].sum())
            if outgoing == 0.0 and incoming == 0.0:
                continue
            other_half = path_profiles[profile]
            path_count = float(half_paths[leaf] @ other_half)
            if path_count <= 0.0:
                continue

            reachable_transfers += outgoing
            total_hop_work += 4.0 * outgoing
            electrical_count = float(
                electrical_half_paths[leaf]
                @ electrical_profiles[profile]
            )
            exposed_transfers += outgoing * (
                1.0 - electrical_count / path_count
            )

            side_demand = outgoing + incoming
            via_spine = core_capacity @ other_half
            leaf_load = (
                side_demand
                * leaf_capacity[leaf]
                * via_spine
                / path_count
            )
            active_leaf_edges = leaf_edges[leaf] >= 0
            np.add.at(
                edge_loads,
                leaf_edges[leaf, active_leaf_edges],
                leaf_load[active_leaf_edges],
            )
            core_load = (
                side_demand
                * leaf_capacity[leaf, :, None]
                * core_capacity
                * other_half[None, :]
                / path_count
            )
            np.add.at(
                edge_loads,
                core_edges[core_present],
                core_load[core_present],
            )

    optical_mask = np.fromiter(
        (edge.optical for edge in graph.edges), dtype=bool
    )
    optical_work = float(edge_loads[optical_mask].sum())
    active = capacities > 0
    bottleneck = float(
        np.max(edge_loads[active] / capacities[active])
        if active.any()
        else 0.0
    )
    return RouteMetrics(
        reachable_fraction=(
            reachable_transfers / total_transfers if total_transfers else 1.0
        ),
        transfer_fraction=(
            exposed_transfers / total_transfers if total_transfers else 0.0
        ),
        optical_hops=(
            optical_work / exposed_transfers if exposed_transfers else 1.0
        ),
        work_fraction=(
            optical_work / total_hop_work if total_hop_work else 0.0
        ),
        mean_hops=(
            total_hop_work / total_transfers if total_transfers else 0.0
        ),
        bottleneck_load=bottleneck,
        edge_loads=tuple(float(value) for value in edge_loads),
        sampled_transfers=int(total_transfers),
    )


def _route_metrics(
    graph: FabricGraph,
    source: np.ndarray,
    destination: np.ndarray,
    failed_edge: int | None = None,
) -> RouteMetrics:
    if graph.family == "hypercube":
        return _hypercube_route_metrics(
            graph,
            source,
            destination,
            failed_edge,
        )
    bipartite_layout = _complete_bipartite_layout(graph)
    if bipartite_layout is not None:
        return _complete_bipartite_route_metrics(
            graph,
            source,
            destination,
            failed_edge,
            bipartite_layout,
        )
    rail_layout = _rail_tiered_layout(graph)
    if rail_layout is not None:
        return _rail_tiered_route_metrics(
            graph,
            source,
            destination,
            failed_edge,
            rail_layout,
        )
    capacities = _capacities(graph, failed_edge)
    adjacency: list[list[tuple[int, int]]] = [
        [] for _ in range(graph.node_count)
    ]
    for edge_id, edge in enumerate(graph.edges):
        if capacities[edge_id] <= 0:
            continue
        adjacency[edge.u].append((edge.v, edge_id))
        adjacency[edge.v].append((edge.u, edge_id))

    demands = _pair_demands(graph, source, destination)
    edge_loads = np.zeros(len(graph.edges), dtype=float)
    total_transfers = float(len(source))
    reachable_transfers = 0.0
    exposed_transfers = 0.0
    access_hops = 0.0 if graph.family == "hypercube" else 2.0
    total_hop_work = access_hops * total_transfers

    for src, destinations in demands.items():
        distance = np.full(graph.node_count, -1, dtype=np.int32)
        path_count = np.zeros(graph.node_count, dtype=float)
        electrical_path_count = np.zeros(graph.node_count, dtype=float)
        predecessors: list[list[tuple[int, int, int]]] = [
            [] for _ in range(graph.node_count)
        ]
        order: list[int] = []
        queue: deque[int] = deque([src])
        distance[src] = 0
        path_count[src] = 1.0
        electrical_path_count[src] = 1.0
        while queue:
            current = queue.popleft()
            order.append(current)
            for neighbor, edge_id in adjacency[current]:
                multiplicity = int(capacities[edge_id])
                if distance[neighbor] < 0:
                    distance[neighbor] = distance[current] + 1
                    queue.append(neighbor)
                if distance[neighbor] != distance[current] + 1:
                    continue
                predecessors[neighbor].append((current, edge_id, multiplicity))
                path_count[neighbor] += path_count[current] * multiplicity
                if not graph.edges[edge_id].optical:
                    electrical_path_count[neighbor] += (
                        electrical_path_count[current] * multiplicity
                    )

        flow = np.zeros(graph.node_count, dtype=float)
        for dst, demand in destinations.items():
            if distance[dst] < 0 or path_count[dst] <= 0:
                continue
            flow[dst] += demand
            reachable_transfers += demand
            total_hop_work += demand * float(distance[dst])
            exposed_transfers += demand * (
                1.0 - electrical_path_count[dst] / path_count[dst]
            )

        for node in reversed(order):
            if path_count[node] <= 0 or flow[node] <= 0:
                continue
            for predecessor, edge_id, multiplicity in predecessors[node]:
                share = (
                    flow[node]
                    * path_count[predecessor]
                    * multiplicity
                    / path_count[node]
                )
                edge_loads[edge_id] += share
                flow[predecessor] += share

    optical_work = float(
        sum(
            edge_loads[index]
            for index, edge in enumerate(graph.edges)
            if edge.optical
        )
    )
    reachable_fraction = (
        reachable_transfers / total_transfers if total_transfers else 1.0
    )
    transfer_fraction = (
        exposed_transfers / total_transfers if total_transfers else 0.0
    )
    optical_hops = (
        optical_work / exposed_transfers if exposed_transfers > 0 else 1.0
    )
    work_fraction = optical_work / total_hop_work if total_hop_work > 0 else 0.0
    mean_hops = total_hop_work / total_transfers if total_transfers else 0.0
    active = capacities > 0
    bottleneck = float(
        np.max(edge_loads[active] / capacities[active])
        if active.any()
        else 0.0
    )
    return RouteMetrics(
        reachable_fraction=reachable_fraction,
        transfer_fraction=transfer_fraction,
        optical_hops=optical_hops,
        work_fraction=work_fraction,
        mean_hops=mean_hops,
        bottleneck_load=bottleneck,
        edge_loads=tuple(float(value) for value in edge_loads),
        sampled_transfers=int(total_transfers),
    )


def _hypercube_route_metrics(
    graph: FabricGraph,
    source: np.ndarray,
    destination: np.ndarray,
    failed_edge: int | None,
) -> RouteMetrics:
    """Dimension-order routing with a shortest three-hop failure detour."""
    capacities = _capacities(graph, failed_edge)
    edge_by_nodes = {
        (min(edge.u, edge.v), max(edge.u, edge.v)): edge_id
        for edge_id, edge in enumerate(graph.edges)
    }
    edge_loads = np.zeros(len(graph.edges), dtype=float)
    reachable = 0
    exposed = 0
    total_hops = 0.0
    optical_work = 0.0
    dimensions = int(math.log2(graph.node_count))

    for source_rank, destination_rank in zip(source, destination):
        current = int(source_rank)
        target = int(destination_rank)
        path: list[int] = []
        valid = True
        while current != target:
            difference = current ^ target
            bit_mask = difference & -difference
            bit = bit_mask.bit_length() - 1
            next_node = current ^ bit_mask
            edge_id = edge_by_nodes[(min(current, next_node), max(current, next_node))]
            if edge_id == failed_edge and capacities[edge_id] == 0:
                if dimensions <= 1:
                    valid = False
                    break
                detour_bit = 0 if bit != 0 else 1
                detour_mask = 1 << detour_bit
                detour_a = current ^ detour_mask
                detour_b = detour_a ^ bit_mask
                detour_nodes = (current, detour_a, detour_b, next_node)
                for left, right in zip(detour_nodes, detour_nodes[1:]):
                    path.append(edge_by_nodes[(min(left, right), max(left, right))])
            else:
                path.append(edge_id)
            current = next_node
        if not valid:
            continue
        reachable += 1
        total_hops += len(path)
        optical_count = 0
        for edge_id in path:
            edge_loads[edge_id] += 1.0
            optical_count += int(graph.edges[edge_id].optical)
        optical_work += optical_count
        exposed += int(optical_count > 0)

    total_transfers = len(source)
    active = capacities > 0
    bottleneck = float(
        np.max(edge_loads[active] / capacities[active])
        if active.any()
        else 0.0
    )
    return RouteMetrics(
        reachable_fraction=reachable / total_transfers if total_transfers else 1.0,
        transfer_fraction=exposed / total_transfers if total_transfers else 0.0,
        optical_hops=optical_work / exposed if exposed else 1.0,
        work_fraction=optical_work / total_hops if total_hops else 0.0,
        mean_hops=total_hops / total_transfers if total_transfers else 0.0,
        bottleneck_load=bottleneck,
        edge_loads=tuple(float(value) for value in edge_loads),
        sampled_transfers=total_transfers,
    )


def _communication_pairs_for_phase(
    spec,
    pattern: str,
    participants: int,
    decode_ranks: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if pattern == "pd":
        if decode_ranks is None:
            raise ValueError("pd routing requires decode_ranks")
        return grouped_pd_communication_pairs(
            spec,
            int(participants),
            int(decode_ranks),
        )
    return grouped_communication_pairs(spec, pattern, int(participants))


_GRAPH_CACHE: dict[tuple[str, int, bool], FabricGraph] = {}
_FAILED_EDGE_CACHE: dict[tuple[str, int, bool], int] = {}
_IMPACT_CACHE: dict[tuple[object, ...], FailureImpact] = {}
_BIPARTITE_LAYOUT_CACHE: dict[
    int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
] = {}
_RAIL_TIERED_LAYOUT_CACHE: dict[
    int,
    tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]
    | None,
] = {}


def graph_for(spec, force_inter_switch_optical: bool = False) -> FabricGraph:
    key = (
        str(spec.spec_id),
        int(spec.N),
        bool(force_inter_switch_optical),
    )
    if key not in _GRAPH_CACHE:
        _GRAPH_CACHE[key] = build_fabric_graph(
            spec,
            force_inter_switch_optical=force_inter_switch_optical,
        )
    return _GRAPH_CACHE[key]


def select_loaded_optical_link(
    spec,
    force_inter_switch_optical: bool = False,
) -> int:
    """Select the most loaded optical link under a full-fabric tree exchange."""
    key = (
        str(spec.spec_id),
        int(spec.N),
        bool(force_inter_switch_optical),
    )
    if key in _FAILED_EDGE_CACHE:
        return _FAILED_EDGE_CACHE[key]
    graph = graph_for(spec, force_inter_switch_optical)
    source, destination = communication_pairs(spec, "tree")
    baseline = _route_metrics(graph, source, destination)
    candidates = [
        edge_id
        for edge_id, edge in enumerate(graph.edges)
        if edge.optical
    ]
    if not candidates:
        _FAILED_EDGE_CACHE[key] = -1
        return -1
    selected = max(
        candidates,
        key=lambda edge_id: (
            baseline.edge_loads[edge_id] / graph.edges[edge_id].capacity,
            -edge_id,
        ),
    )
    _FAILED_EDGE_CACHE[key] = selected
    return selected


def failure_impact(
    spec,
    pattern: str,
    participants: int,
    decode_ranks: int | None = None,
    force_inter_switch_optical: bool = False,
) -> FailureImpact:
    """Evaluate one fixed optical-link outage for a communication phase."""
    cache_key = (
        str(spec.spec_id),
        int(spec.N),
        str(pattern),
        int(participants),
        None if decode_ranks is None else int(decode_ranks),
        bool(force_inter_switch_optical),
    )
    if cache_key in _IMPACT_CACHE:
        return _IMPACT_CACHE[cache_key]
    graph = graph_for(spec, force_inter_switch_optical)
    failed_edge = select_loaded_optical_link(
        spec,
        force_inter_switch_optical,
    )
    source, destination = _communication_pairs_for_phase(
        spec,
        pattern,
        participants,
        decode_ranks,
    )
    baseline = _route_metrics(graph, source, destination)
    if failed_edge < 0:
        impact = FailureImpact(
            failed_edge=-1,
            failed_link="none",
            reachable_fraction=1.0,
            affected_fraction=0.0,
            path_stretch=1.0,
            capacity_pressure=1.0,
            raw_latency_scale=1.0,
            transfer_fraction=baseline.transfer_fraction,
            optical_hops=baseline.optical_hops,
            work_fraction=baseline.work_fraction,
            mean_hops=baseline.mean_hops,
            sampled_transfers=baseline.sampled_transfers,
        )
        _IMPACT_CACHE[cache_key] = impact
        return impact

    failed = _route_metrics(graph, source, destination, failed_edge)
    edge = graph.edges[failed_edge]
    affected_fraction = (
        baseline.edge_loads[failed_edge] / baseline.sampled_transfers
        if baseline.sampled_transfers
        else 0.0
    )
    path_stretch = (
        failed.mean_hops / baseline.mean_hops
        if baseline.mean_hops > 0
        else 1.0
    )
    capacity_pressure = (
        failed.bottleneck_load / baseline.bottleneck_load
        if baseline.bottleneck_load > 0
        else 1.0
    )
    if failed.reachable_fraction < 1.0 - 1e-12:
        raw_scale = math.inf
    else:
        raw_scale = max(1.0, path_stretch, capacity_pressure)
    impact = FailureImpact(
        failed_edge=failed_edge,
        failed_link=edge.label,
        reachable_fraction=failed.reachable_fraction,
        affected_fraction=affected_fraction,
        path_stretch=path_stretch,
        capacity_pressure=capacity_pressure,
        raw_latency_scale=raw_scale,
        transfer_fraction=failed.transfer_fraction,
        optical_hops=failed.optical_hops,
        work_fraction=failed.work_fraction,
        mean_hops=failed.mean_hops,
        sampled_transfers=failed.sampled_transfers,
    )
    _IMPACT_CACHE[cache_key] = impact
    return impact


class FailureAwareLookup:
    """Cache post-failure route terms for a set of topology specifications."""

    def __init__(
        self,
        specs: dict[str, object],
        force_inter_switch_optical: bool = False,
    ) -> None:
        self.specs = specs
        self.force_inter_switch_optical = force_inter_switch_optical
        self.cache: dict[tuple[object, ...], FailureImpact] = {}

    def one(
        self,
        spec_id: str,
        participants: int,
        pattern: str,
        decode_ranks: int | None = None,
    ) -> FailureImpact:
        key = (
            str(spec_id),
            max(1, int(participants)),
            str(pattern),
            None if decode_ranks is None else max(1, int(decode_ranks)),
        )
        if key not in self.cache:
            self.cache[key] = failure_impact(
                self.specs[str(spec_id)],
                str(pattern),
                int(participants),
                decode_ranks,
                self.force_inter_switch_optical,
            )
        return self.cache[key]

    def arrays(
        self,
        spec_ids: Iterable[str],
        participants: Iterable[float],
        pattern: str,
    ) -> list[FailureImpact]:
        return [
            self.one(str(spec_id), int(count), pattern)
            for spec_id, count in zip(spec_ids, participants)
        ]

    def pd_arrays(
        self,
        spec_ids: Iterable[str],
        prefill_ranks: Iterable[float],
        decode_ranks: Iterable[float],
    ) -> list[FailureImpact]:
        impacts = []
        for spec_id, prefill, decode in zip(
            spec_ids,
            prefill_ranks,
            decode_ranks,
        ):
            spec = self.specs[str(spec_id)]
            if int(prefill) == spec.N and int(decode) == spec.N:
                failed_edge = select_loaded_optical_link(
                    spec,
                    self.force_inter_switch_optical,
                )
                failed_link = (
                    graph_for(spec, self.force_inter_switch_optical)
                    .edges[failed_edge]
                    .label
                    if failed_edge >= 0
                    else "none"
                )
                impacts.append(
                    FailureImpact(
                        failed_edge=failed_edge,
                        failed_link=failed_link,
                        reachable_fraction=1.0,
                        affected_fraction=0.0,
                        path_stretch=1.0,
                        capacity_pressure=1.0,
                        raw_latency_scale=1.0,
                        transfer_fraction=0.0,
                        optical_hops=1.0,
                        work_fraction=0.0,
                        mean_hops=0.0,
                        sampled_transfers=0,
                    )
                )
            else:
                impacts.append(
                    self.one(str(spec_id), int(prefill), "pd", int(decode))
                )
        return impacts


def prepare_failure_candidates(
    frame,
    specs: dict[str, object],
    calibration_alpha: float | dict[str, float] = 1.0,
):
    """Add post-failure route exposure and latency terms to prepared rows."""
    frame = frame.copy()
    lookup = FailureAwareLookup(specs)
    phase_columns = (
        ("bulk", "_bulk_group", "ring"),
        ("aux", "_aux_group", "ring"),
        ("pcp", "_pcp_group", "allgather"),
        ("prefill_ep", "_prefill_ep_group", "alltoall"),
        ("decode_ep", "_decode_ep_group", "alltoall"),
        ("decode", "_decode_group", "tree"),
        ("dcp", "_dcp_group", "allgather"),
    )

    spec_ids = frame.spec_id.astype(str).to_numpy()
    for prefix, group_column, pattern in phase_columns:
        _preserve_healthy_exposure(frame, prefix)
        impacts = lookup.arrays(
            spec_ids,
            frame[group_column].to_numpy(float),
            pattern,
        )
        _store_impacts(frame, prefix, impacts)

    _preserve_healthy_exposure(frame, "full")
    full_impacts = lookup.pd_arrays(
        spec_ids,
        frame.P.to_numpy(float),
        frame.D.to_numpy(float),
    )
    _store_impacts(frame, "full", full_impacts)
    frame["_failed_optical_link"] = [impact.failed_link for impact in full_impacts]
    if isinstance(calibration_alpha, dict):
        frame["_failure_calibration_alpha"] = frame.family.map(
            lambda family: failure_alpha_for_family(
                calibration_alpha, str(family)
            )
        )
    else:
        frame["_failure_calibration_alpha"] = float(calibration_alpha)
    return frame


def failure_alpha_for_family(
    calibration_alpha: dict[str, float],
    family: str,
) -> float:
    """Return a family fit or the explicitly calibrated pooled fallback."""
    fallback = float(calibration_alpha.get("__default__", 1.0))
    return float(calibration_alpha.get(str(family), fallback))


def _preserve_healthy_exposure(frame, prefix: str) -> None:
    for suffix in ("opt", "hops", "opt_work"):
        source = f"_{prefix}_{suffix}"
        frame[f"_{prefix}_healthy_{suffix}"] = frame[source].to_numpy(float)


def _store_impacts(frame, prefix: str, impacts: list[FailureImpact]) -> None:
    frame[f"_{prefix}_failure_scale"] = [
        impact.raw_latency_scale for impact in impacts
    ]
    frame[f"_{prefix}_failure_reachable"] = [
        impact.reachable_fraction for impact in impacts
    ]
    frame[f"_{prefix}_failure_affected"] = [
        impact.affected_fraction for impact in impacts
    ]
    frame[f"_{prefix}_failure_path_stretch"] = [
        impact.path_stretch for impact in impacts
    ]
    frame[f"_{prefix}_failure_capacity_pressure"] = [
        impact.capacity_pressure for impact in impacts
    ]
    frame[f"_{prefix}_opt"] = [impact.transfer_fraction for impact in impacts]
    frame[f"_{prefix}_hops"] = [impact.optical_hops for impact in impacts]
    frame[f"_{prefix}_opt_work"] = [impact.work_fraction for impact in impacts]
