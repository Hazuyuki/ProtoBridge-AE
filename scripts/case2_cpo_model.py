#!/usr/bin/env python3
"""CPO hardware and media profiles for Case Study II.

The model keeps the serving and topology dimensions used by the scale study,
but replaces the fixed endpoint interface with a channel-count and SerDes-rate
sweep.  The reach-gated profile retains the repository's original copper,
AEC, and pluggable-optical link model.  The full-optical profile terminates
every modeled fabric edge at a CPO interface.
"""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np
import pandas as pd

import optical_reliability_cosearch as reliability_search
from optical_route_exposure import (
    grouped_pd_route_exposure,
    grouped_route_exposure,
)
from scale_placement import (
    BER,
    CONV_NS,
    COST_PER_LINK,
    PROP_NS_PER_M,
    TIER_DISTANCE_M,
    TopoPhysics,
    compute_physics as compute_original_physics,
    family_link_tiers,
    placement_for,
    resolve_medium,
)
import topo_grammar
from topo_grammar import LINK_TECH_MAP, TopoSpec, parametric_specs


MARVELL_ENGINE_CHANNELS = 32
MARVELL_ENGINE_RATE_GBPS = 200
CPO_ENDPOINT_CONVERSION_NS = 10.0
CPO_LINK_CONVERSION_NS = 2.0 * CPO_ENDPOINT_CONVERSION_NS
SWITCH_CHASSIS_MAX_PORTS = 576
CASE2_MODEL_VERSION = "cpo-physical-gbps-v8-controlled-tp-ep"

# Case Study I's graph families, excluding the single-domain NVL-style fabric
# that cannot span 1024 GPUs.  The 2-D full-mesh Clos family is retained as a
# routed counterpart to the direct 2-D row/column graph.
CASE2_FAMILIES = {
    "ring",
    "hypercube",
    "mesh2d",
    "2dfullmesh",
    "multiplane",
    "railfattree",
    "fattree",
    "leafspine",
    "3levelhier",
    "dragonflyplus",
    "2dfullmeshclos",
}

DIRECT_FAMILIES = {
    "ring",
    "fullmesh",
    "hypercube",
    "3d_torus",
    "mesh2d",
    "2dfullmesh",
}
FULL_BISECTION_FAMILIES = {"multiplane", "railfattree"}
CLOS_FAMILIES = {
    "leafspine",
    "3levelhier",
    "fattree",
    "railfattree",
    "dragonflyplus",
    "2dfullmeshclos",
}
MEDIA_POLICIES = ("oe_original", "cpo_full_optical")


@dataclass(frozen=True)
class CpoHardwareProfile:
    channels: int
    serdes_gbps: int
    media_policy: str

    def __post_init__(self) -> None:
        if self.channels <= 0 or self.serdes_gbps <= 0:
            raise ValueError("channels and SerDes rate must be positive")
        if self.media_policy not in MEDIA_POLICIES:
            raise ValueError(f"unsupported media policy {self.media_policy}")

    @property
    def endpoint_bandwidth_gbps(self) -> float:
        return float(self.channels * self.serdes_gbps)

    @property
    def endpoint_bandwidth_gbytes_per_s(self) -> float:
        return self.endpoint_bandwidth_gbps / 8.0

    @property
    def engine_count(self) -> float:
        return self.channels / MARVELL_ENGINE_CHANNELS

    @property
    def product_anchor(self) -> bool:
        return (
            self.media_policy == "cpo_full_optical"
            and self.channels == MARVELL_ENGINE_CHANNELS
            and self.serdes_gbps == MARVELL_ENGINE_RATE_GBPS
        )

    @property
    def key(self) -> str:
        return f"{self.media_policy}_{self.channels}x{self.serdes_gbps}g"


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
    return max(1, spec.links_per_gpu)


def logical_attachments(spec: TopoSpec) -> int:
    if spec.family in DIRECT_FAMILIES:
        return _direct_degree(spec)
    return max(1, int(spec.links_per_gpu))


def normalized_bisection_gbps(
    spec: TopoSpec,
    endpoint_bandwidth_gbps: float,
) -> float:
    """Directional bisection under a common endpoint channel budget."""
    n = max(1, int(spec.N))
    if n == 1:
        return endpoint_bandwidth_gbps
    family = spec.family
    if family == "ring":
        return endpoint_bandwidth_gbps
    if family == "fullmesh":
        degree = max(1, n - 1)
        edge_rate = endpoint_bandwidth_gbps / degree
        return (n // 2) * (n - n // 2) * edge_rate
    if family == "hypercube":
        degree = _direct_degree(spec)
        return (n / 2.0) * (endpoint_bandwidth_gbps / degree)
    if family == "3d_torus":
        dimensions = [value for value in spec.dims if value > 0] or [n]
        edge_rate = endpoint_bandwidth_gbps / (2.0 * len(dimensions))
        return 2.0 * n / min(dimensions) * edge_rate
    if family == "mesh2d":
        dimensions = [value for value in spec.dims if value > 0] or [1, n]
        return min(dimensions) * (endpoint_bandwidth_gbps / 4.0)
    if family == "2dfullmesh":
        degree = _direct_degree(spec)
        return (n / 2.0) * (endpoint_bandwidth_gbps / degree)
    if family in FULL_BISECTION_FAMILIES:
        return n * endpoint_bandwidth_gbps / 2.0
    # Match Case Study I's four-to-one routed-fabric oversubscription.
    return n * endpoint_bandwidth_gbps / 8.0


class CpoSpec:
    """Topology view under one CPO channel, rate, and media profile."""

    def __init__(self, source: TopoSpec, profile: CpoHardwareProfile) -> None:
        self.source = source
        self.profile = profile
        self.source_spec_id = str(source.spec_id)
        self.spec_id = f"{source.spec_id}_{profile.key}"
        self.family = source.family
        self.ns3_topology = source.ns3_topology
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
        self.is_switched = source.is_switched
        self.supports_nvls = False
        self.switch_count = source.switch_count
        self.embedding = source.embedding
        self.hop_count = source.hop_count

        self.physical_channels = int(profile.channels)
        self.serdes_gbps = float(profile.serdes_gbps)
        self.endpoint_bandwidth_gbps = profile.endpoint_bandwidth_gbps
        self.endpoint_bandwidth_gbytes_per_s = (
            profile.endpoint_bandwidth_gbytes_per_s
        )
        self.media_policy = profile.media_policy
        self.logical_attachments = logical_attachments(source)
        self.links_per_gpu = self.logical_attachments
        self.feasible = self.logical_attachments <= self.physical_channels

        # A logical topology edge can bundle several physical channels.  The
        # analytical surrogate uses the average bundle width; aggregate terms
        # retain the complete per-GPU channel budget.
        self.logical_link_gbps = (
            self.endpoint_bandwidth_gbps / self.logical_attachments
        )
        self.logical_link_gbytes_per_s = self.logical_link_gbps / 8.0
        self.link_tech = (
            f"case2_cpo_{profile.channels}x{profile.serdes_gbps}g_"
            f"a{self.logical_attachments}"
        )
        # The shared surrogate's legacy ``*_gbps`` fields carry GB/s. Keep
        # physical Gb/s in the explicit Case II fields above and convert only
        # at this interface.
        LINK_TECH_MAP.setdefault(
            self.link_tech,
            {
                "fabric": "CPO-scale-up",
                "bw_gbps": self.logical_link_gbytes_per_s,
                "link_data_rate": self.logical_link_gbytes_per_s,
            },
        )
        self.bisection_bandwidth_gbps = normalized_bisection_gbps(
            source, self.endpoint_bandwidth_gbps
        )
        self.bisection_bandwidth_gbytes_per_s = (
            self.bisection_bandwidth_gbps / 8.0
        )
        # These names are consumed by the existing surrogate and are GB/s.
        self.bisection_bw_gbps = self.bisection_bandwidth_gbytes_per_s
        self.bw_eff_gbps = min(
            self.endpoint_bandwidth_gbytes_per_s,
            max(self.logical_link_gbytes_per_s, self.bisection_bw_gbps),
        )

    def rebuild_at(self, participants: int):
        participants = int(participants)
        rebuilt = self.source.rebuild_at(participants)
        if rebuilt is None:
            if self.source.family in {"mesh2d", "2dfullmesh"}:
                rows = max(
                    (
                        divisor
                        for divisor in range(1, math.isqrt(participants) + 1)
                        if participants % divisor == 0
                    ),
                    default=1,
                )
                rebuilt = TopoSpec(
                    spec_id=f"{self.source_spec_id}_n{participants}",
                    family=self.source.family,
                    link_tech=self.source.link_tech,
                    N=participants,
                    dims=(rows, participants // rows),
                )
                rebuilt.finalize()
            else:
                rebuilt = copy.copy(self.source)
                rebuilt.N = participants
                rebuilt.spec_id = f"{self.source_spec_id}_n{participants}"
        return CpoSpec(rebuilt, self.profile)

    def to_ns3_cli(self, num_gpus: int | None = None) -> list[str]:
        """Return a stable, profile-specific key for surrogate calibration."""
        args = self.source.to_ns3_cli(int(num_gpus or self.N))
        replacements = {
            "--fabricType=": "--fabricType=CPO-scale-up",
            "--bandwidth=": f"--bandwidth={self.logical_link_gbps}",
            "--linkDataRate=": f"--linkDataRate={self.logical_link_gbps}",
        }
        rewritten = []
        for arg in args:
            replacement = next(
                (value for prefix, value in replacements.items() if arg.startswith(prefix)),
                None,
            )
            rewritten.append(replacement if replacement is not None else arg)
        rewritten.append(f"--case2CpoProfile={self.profile.key}")
        return rewritten


def case2_specs(
    num_gpus: int,
    profile: CpoHardwareProfile,
) -> list[CpoSpec]:
    specs: list[CpoSpec] = []
    seen: set[tuple[object, ...]] = set()
    for source in parametric_specs(num_gpus):
        if source.family not in CASE2_FAMILIES:
            continue
        key = (
            source.family,
            source.dims,
            source.hypercube_dims,
            source.radix,
            source.num_leaf,
            source.num_spine,
            source.num_mid,
            source.num_planes,
            source.num_racks,
            source.rack_rows,
            source.rack_cols,
            source.dfly_routers_per_group,
            source.rail_count,
            source.rail_nodes_per_leaf,
            source.rail_links_per_spine,
            source.rail_num_core,
        )
        wrapped = CpoSpec(source, profile)
        if key in seen or not wrapped.feasible:
            continue
        seen.add(key)
        specs.append(wrapped)
    return specs


def topo_feasible(spec: CpoSpec, _p: int, _d: int, n: int) -> tuple[bool, str]:
    if spec.logical_attachments > spec.physical_channels:
        return (
            False,
            f"{spec.logical_attachments} logical attachments exceed "
            f"{spec.physical_channels} endpoint channels",
        )
    source = spec.source
    if source.family in CLOS_FAMILIES:
        ports = topo_grammar._clos_max_ports_per_switch(source, n)
        if ports > SWITCH_CHASSIS_MAX_PORTS:
            return False, f"per-switch radix {ports}>{SWITCH_CHASSIS_MAX_PORTS}"
    if source.family == "railfattree":
        if n % (source.rail_count or 8):
            return False, "rail-optimized fat tree requires complete rails"
        _, leaves, spines, cores, links = topo_grammar._rail_fattree_shape(
            source, n
        )
        if cores and (
            leaves % 64 or spines != leaves or cores * 2 != leaves or links != 1
        ):
            return False, "invalid three-tier rail-optimized fat tree"
    return True, ""


def compute_cpo_physics(
    spec: CpoSpec,
    _policy: str | None = None,
) -> TopoPhysics:
    """Compute original O/E or full-optical CPO link latency."""
    placement = placement_for(spec)
    tiers = family_link_tiers(spec, placement)
    by_medium: Counter = Counter()
    total_links = 0
    weighted_latency = 0.0
    cost = 0.0
    worst_ber = 0.0

    for tier, link_count in tiers.items():
        if link_count <= 0:
            continue
        distance = TIER_DISTANCE_M[tier]
        if spec.media_policy == "cpo_full_optical":
            medium = "optical"
            conversion_ns = CPO_LINK_CONVERSION_NS
        else:
            medium = resolve_medium(tier, "reach_gated", distance)
            conversion_ns = CONV_NS[medium]
        by_medium[medium] += link_count
        total_links += link_count
        weighted_latency += link_count * (
            distance * PROP_NS_PER_M[medium] + conversion_ns
        )
        cost += link_count * COST_PER_LINK[medium]
        worst_ber = max(worst_ber, BER[medium])

    optical_links = int(by_medium.get("optical", 0))
    return TopoPhysics(
        spec_id=spec.spec_id,
        family=spec.family,
        N=spec.N,
        policy=spec.media_policy,
        placement=placement,
        tier_counts=tiers,
        link_count_by_medium=by_medium,
        mean_latency_ns=(weighted_latency / total_links if total_links else 0.0),
        optical_fraction=(optical_links / total_links if total_links else 0.0),
        transceiver_link_cost=cost,
        ber_representative=worst_ber,
        num_racks=placement.num_racks,
        num_rows=placement.num_rows,
    )


class CpoOpticalLookup:
    """Route-level optical exposure for one CPO hardware profile."""

    def __init__(self, specs: Iterable[CpoSpec], n: int) -> None:
        self.n = int(n)
        self.specs = {spec.spec_id: spec for spec in specs}
        self.cache: dict[tuple[object, ...], tuple[float, float, float]] = {}

    @staticmethod
    def _fallback(spec: CpoSpec) -> tuple[float, float, float]:
        if spec.media_policy == "cpo_full_optical":
            return 1.0, max(1.0, float(spec.hop_count)), 1.0
        physics = compute_original_physics(spec.source, "reach_gated")
        fraction = float(physics.optical_fraction)
        return fraction, max(1.0, float(spec.hop_count)), fraction

    def one(
        self,
        spec_id: str,
        participants: int,
        pattern: str = "alltoall",
    ) -> tuple[float, float, float]:
        count = max(1, int(participants))
        key = (spec_id, count, pattern)
        if key in self.cache:
            return self.cache[key]
        if count <= 1:
            self.cache[key] = (0.0, 1.0, 0.0)
            return self.cache[key]

        spec = self.specs[spec_id]
        try:
            exposure = grouped_route_exposure(spec.source, pattern, count)
            if spec.media_policy == "cpo_full_optical":
                value = (1.0, max(1.0, exposure.mean_total_hops), 1.0)
            else:
                value = (
                    exposure.transfer_fraction,
                    exposure.optical_hops,
                    exposure.work_fraction,
                )
        except ValueError:
            value = self._fallback(spec)
        self.cache[key] = value
        return value

    def arrays(
        self,
        frame: pd.DataFrame,
        participants: np.ndarray,
        pattern: str = "alltoall",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values = [
            self.one(spec_id, count, pattern)
            for spec_id, count in zip(
                frame.spec_id.astype(str), participants.astype(int)
            )
        ]
        return (
            np.fromiter((value[0] for value in values), dtype=float),
            np.fromiter((value[1] for value in values), dtype=float),
            np.fromiter((value[2] for value in values), dtype=float),
        )

    def pd_arrays(
        self,
        frame: pd.DataFrame,
        prefill_ranks: np.ndarray,
        decode_ranks: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values: list[tuple[float, float, float]] = []
        for spec_id, prefill, decode in zip(
            frame.spec_id.astype(str),
            prefill_ranks.astype(int),
            decode_ranks.astype(int),
        ):
            if prefill <= 0 or decode <= 0 or (
                prefill == self.n and decode == self.n
            ):
                values.append((0.0, 1.0, 0.0))
                continue
            if prefill + decode > self.n:
                raise ValueError(
                    f"P+D exceeds topology size: {prefill}+{decode}>{self.n}"
                )
            key = (spec_id, "pd", int(prefill), int(decode))
            if key not in self.cache:
                spec = self.specs[spec_id]
                try:
                    exposure = grouped_pd_route_exposure(
                        spec.source, int(prefill), int(decode)
                    )
                    if spec.media_policy == "cpo_full_optical":
                        value = (
                            1.0,
                            max(1.0, exposure.mean_total_hops),
                            1.0,
                        )
                    else:
                        value = (
                            exposure.transfer_fraction,
                            exposure.optical_hops,
                            exposure.work_fraction,
                        )
                except ValueError:
                    value = self._fallback(spec)
                self.cache[key] = value
            values.append(self.cache[key])
        return (
            np.fromiter((value[0] for value in values), dtype=float),
            np.fromiter((value[1] for value in values), dtype=float),
            np.fromiter((value[2] for value in values), dtype=float),
        )


def profile_metadata(specs: Iterable[CpoSpec]) -> pd.DataFrame:
    rows = []
    for spec in specs:
        physics = compute_cpo_physics(spec)
        rows.append(
            {
                "spec_id": spec.spec_id,
                "source_spec_id": spec.source_spec_id,
                "family": spec.family,
                "channels": spec.physical_channels,
                "serdes_gbps": spec.serdes_gbps,
                "endpoint_bandwidth_gbps": spec.endpoint_bandwidth_gbps,
                "surrogate_endpoint_bandwidth_gbytes_per_s": (
                    spec.endpoint_bandwidth_gbytes_per_s
                ),
                "media_policy": spec.media_policy,
                "logical_attachments": spec.logical_attachments,
                "logical_link_gbps": spec.logical_link_gbps,
                "surrogate_logical_link_gbytes_per_s": (
                    spec.logical_link_gbytes_per_s
                ),
                "bisection_bandwidth_gbps": spec.bisection_bandwidth_gbps,
                "surrogate_bisection_bandwidth_gbytes_per_s": (
                    spec.bisection_bandwidth_gbytes_per_s
                ),
                "mean_link_latency_ns": physics.mean_latency_ns,
                "optical_link_fraction": physics.optical_fraction,
                "logical_link_count": int(sum(physics.tier_counts.values())),
                "num_racks": physics.num_racks,
                "num_rows": physics.num_rows,
                "product_anchor": spec.profile.product_anchor,
                "marvell_engine_equivalents": spec.profile.engine_count,
                "cpo_endpoint_conversion_ns": (
                    CPO_ENDPOINT_CONVERSION_NS
                    if spec.media_policy == "cpo_full_optical"
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def assert_no_hard_fault(frame: pd.DataFrame) -> None:
    if "hard_link_failure" in frame.columns and frame.hard_link_failure.any():
        raise RuntimeError("Case Study II CPO sweep must not include hard faults")
