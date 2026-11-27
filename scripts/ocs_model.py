#!/usr/bin/env python3
"""Analytical model for a transparent optical-circuit-switched fabric.

The existing scale-up models represent electronic packet switches: packets
are forwarded independently and can queue at an output.  An optical circuit
switch (OCS) instead establishes a permutation of transparent optical paths.
Packets see no queue inside the OCS, but traffic can use only the installed
circuits and changing those circuits incurs a reconfiguration delay.

This module models the three quantities needed before integrating OCS into the
serving surrogate:

* circuit capacity from CPO lane rate and wavelength bundling;
* OCS count from switch radix, endpoint-group count, and ports per group; and
* collective latency from transferred bytes, sequential rounds, and circuit
  reconfigurations.

An ``R x R`` OCS has R ports on each side.  Multiple ports from every endpoint
group may enter one switch when the radix permits it, matching the organization
used by TPU v4's parallel OCS planes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math


FIBER_PROPAGATION_NS_PER_M = 5.0


@dataclass(frozen=True)
class OcsFabric:
    """One bank of parallel OCS planes connecting endpoint groups.

    ``ports_per_group`` is the number of independently switchable optical
    circuits exposed by each group.  ``lanes_per_port`` wavelengths are
    switched together as one circuit; the OCS cannot route those wavelengths
    to different destinations.
    """

    num_groups: int
    ports_per_group: int
    radix: int
    lanes_per_port: int = 1
    lane_rate_gbps: float = 200.0
    reconfiguration_us: float = 5.0
    path_length_m: float = 20.0
    endpoint_conversion_ns: float = 100.0
    ocs_pass_through_ns: float = 10.0
    ocs_passes: int = 1

    def __post_init__(self) -> None:
        if self.num_groups < 2:
            raise ValueError("an OCS fabric requires at least two groups")
        if self.ports_per_group < 1:
            raise ValueError("ports_per_group must be positive")
        if self.radix < self.num_groups:
            raise ValueError(
                f"radix {self.radix} cannot attach {self.num_groups} groups"
            )
        if self.lanes_per_port < 1:
            raise ValueError("lanes_per_port must be positive")
        if self.lane_rate_gbps <= 0:
            raise ValueError("lane_rate_gbps must be positive")
        if self.reconfiguration_us < 0:
            raise ValueError("reconfiguration_us cannot be negative")
        if self.path_length_m < 0:
            raise ValueError("path_length_m cannot be negative")
        if self.ocs_passes < 1:
            raise ValueError("ocs_passes must be positive")

    @property
    def ports_per_group_per_switch(self) -> int:
        """Ports contributed by one group to each parallel OCS."""
        return self.radix // self.num_groups

    @property
    def switch_count(self) -> int:
        """Parallel OCS devices required to expose all group ports."""
        return math.ceil(
            self.ports_per_group / self.ports_per_group_per_switch
        )

    @property
    def circuit_bandwidth_gbps(self) -> float:
        return self.lanes_per_port * self.lane_rate_gbps

    @property
    def group_bandwidth_gbps(self) -> float:
        return self.ports_per_group * self.circuit_bandwidth_gbps

    @property
    def path_latency_us(self) -> float:
        latency_ns = (
            2.0 * self.endpoint_conversion_ns
            + self.ocs_passes * self.ocs_pass_through_ns
            + self.path_length_m * FIBER_PROPAGATION_NS_PER_M
        )
        return latency_ns / 1000.0


@dataclass(frozen=True)
class CollectiveEstimate:
    collective: str
    mapping: str
    participants: int
    message_bytes: int
    algorithm_steps: int
    circuit_configurations: int
    reconfiguration_events: int
    active_bandwidth_gbps: float
    transferred_bytes_per_group: float
    transfer_us: float
    path_us: float
    reconfiguration_us: float
    total_us: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _wire_time_us(num_bytes: float, bandwidth_gbps: float) -> float:
    if num_bytes < 0:
        raise ValueError("num_bytes cannot be negative")
    if bandwidth_gbps <= 0:
        raise ValueError("bandwidth_gbps must be positive")
    return num_bytes * 8.0 / (bandwidth_gbps * 1000.0)


def _initial_event(charge_initial_reconfiguration: bool) -> int:
    return 1 if charge_initial_reconfiguration else 0


def estimate_ring_allreduce(
    fabric: OcsFabric,
    message_bytes: int,
    *,
    charge_initial_reconfiguration: bool = False,
) -> CollectiveEstimate:
    """Estimate a ring AllReduce on a static optical ring.

    Parallel circuits may be bonded between the same neighboring groups.  The
    ring configuration is reused across all reduce-scatter and all-gather
    steps, so reconfiguration is normally charged outside the operation.
    """

    groups = fabric.num_groups
    steps = 2 * (groups - 1)
    volume = 2.0 * (groups - 1) / groups * message_bytes
    transfer = _wire_time_us(volume, fabric.group_bandwidth_gbps)
    path = steps * fabric.path_latency_us
    events = _initial_event(charge_initial_reconfiguration)
    reconfiguration = events * fabric.reconfiguration_us
    return CollectiveEstimate(
        collective="allreduce",
        mapping="static_ring",
        participants=groups,
        message_bytes=message_bytes,
        algorithm_steps=steps,
        circuit_configurations=1,
        reconfiguration_events=events,
        active_bandwidth_gbps=fabric.group_bandwidth_gbps,
        transferred_bytes_per_group=volume,
        transfer_us=transfer,
        path_us=path,
        reconfiguration_us=reconfiguration,
        total_us=transfer + path + reconfiguration,
    )


def estimate_rhd_allreduce(
    fabric: OcsFabric,
    message_bytes: int,
    *,
    mapping: str = "round_matched",
    charge_initial_reconfiguration: bool = True,
) -> CollectiveEstimate:
    """Estimate recursive-halving/doubling AllReduce.

    ``round_matched`` bonds all available circuits to the active partner and
    changes the OCS permutation when the partner dimension changes.
    ``static_hypercube`` dedicates circuits to every partner dimension and
    avoids runtime reconfiguration, at the cost of lower active bandwidth.
    """

    groups = fabric.num_groups
    dimensions = int(math.log2(groups))
    if 2**dimensions != groups:
        raise ValueError("recursive halving/doubling requires a power of two")

    steps = 2 * dimensions
    volume = 2.0 * (groups - 1) / groups * message_bytes

    if mapping == "round_matched":
        configurations = dimensions
        events = 2 * dimensions - 1
        if not charge_initial_reconfiguration:
            events -= 1
        active_bw = fabric.group_bandwidth_gbps
    elif mapping == "static_hypercube":
        if fabric.ports_per_group < dimensions:
            raise ValueError(
                "static_hypercube needs one circuit per partner dimension"
            )
        ports_per_partner = fabric.ports_per_group // dimensions
        configurations = 1
        events = _initial_event(charge_initial_reconfiguration)
        active_bw = ports_per_partner * fabric.circuit_bandwidth_gbps
    else:
        raise ValueError(f"unsupported RHD mapping: {mapping}")

    transfer = _wire_time_us(volume, active_bw)
    path = steps * fabric.path_latency_us
    reconfiguration = events * fabric.reconfiguration_us
    return CollectiveEstimate(
        collective="allreduce",
        mapping=mapping,
        participants=groups,
        message_bytes=message_bytes,
        algorithm_steps=steps,
        circuit_configurations=configurations,
        reconfiguration_events=events,
        active_bandwidth_gbps=active_bw,
        transferred_bytes_per_group=volume,
        transfer_us=transfer,
        path_us=path,
        reconfiguration_us=reconfiguration,
        total_us=transfer + path + reconfiguration,
    )


def estimate_direct_alltoall(
    fabric: OcsFabric,
    message_bytes: int,
    *,
    charge_initial_reconfiguration: bool = True,
) -> CollectiveEstimate:
    """Estimate direct-exchange AllToAll using batched OCS matchings.

    ``message_bytes`` is the total data sent by each group.  Each OCS
    configuration connects a group directly to at most ``ports_per_group``
    peers.  The number of configurations is therefore the edge-coloring bound
    for the regular directed exchange.
    """

    groups = fabric.num_groups
    peers = groups - 1
    configurations = math.ceil(peers / fabric.ports_per_group)
    bytes_per_peer = message_bytes / peers
    transfer = configurations * _wire_time_us(
        bytes_per_peer, fabric.circuit_bandwidth_gbps
    )
    path = configurations * fabric.path_latency_us
    events = configurations
    if not charge_initial_reconfiguration:
        events = max(0, events - 1)
    reconfiguration = events * fabric.reconfiguration_us
    active_bw = min(peers, fabric.ports_per_group) * fabric.circuit_bandwidth_gbps
    return CollectiveEstimate(
        collective="alltoall",
        mapping="batched_direct_exchange",
        participants=groups,
        message_bytes=message_bytes,
        algorithm_steps=configurations,
        circuit_configurations=configurations,
        reconfiguration_events=events,
        active_bandwidth_gbps=active_bw,
        transferred_bytes_per_group=message_bytes,
        transfer_us=transfer,
        path_us=path,
        reconfiguration_us=reconfiguration,
        total_us=transfer + path + reconfiguration,
    )
