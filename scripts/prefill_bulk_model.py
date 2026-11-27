#!/usr/bin/env python3
"""Calibrated bulk-AllReduce model used for long-context prefill DSE."""

from __future__ import annotations

import json
import math
from pathlib import Path

from algo_selector import select_algorithm
from topo_grammar import LINK_TECH_MAP


REPO = Path(__file__).resolve().parents[1]
DEFAULT_PROFILE = REPO / "configs/results/prefill_bulk_profile.json"
CONTEXT_COLLECTIVE_PROFILE = (
    REPO / "configs/results/context_collective_profile.json"
)
MAX_ACTIVE_LANES = 18
STARTUP_US = 15.0
LINK_HOP_US = 0.4


def physical_collective_us(
    spec,
    size_bytes: int,
    participants: int,
    collective: str,
) -> float:
    """Return a topology-aware serialization floor for one collective."""
    participants = int(participants)
    if participants <= 1:
        return 0.0
    link_rate = float(LINK_TECH_MAP[spec.link_tech]["bw_gbps"])
    lane_bandwidth = min(max(1, int(spec.links_per_gpu)), MAX_ACTIVE_LANES) * link_rate
    cut_share = 2.0 * float(spec.bisection_bw_gbps) / participants
    bandwidth_gbps = max(
        1e-9,
        min(float(spec.bw_eff_gbps), lane_bandwidth, cut_share),
    )
    collective = collective.lower().replace("_", "")
    algorithm = select_algorithm(spec, int(size_bytes), participants, collective)
    # A ring uses every logical edge concurrently.  Its per-rank rate is the
    # endpoint bundle rate, rather than the participant-scaled cut share.
    if algorithm == "ring":
        bandwidth_gbps = max(
            1e-9,
            min(float(spec.bw_eff_gbps), lane_bandwidth),
        )
    if algorithm in {"nvls", "sharp"}:
        wire_factor = 1.0
    elif collective == "allreduce":
        wire_factor = 2.0 * (participants - 1) / participants
    elif collective in {"allgather", "reducescatter"}:
        wire_factor = (participants - 1) / participants
    else:
        wire_factor = (participants - 1) / participants
    serialization_us = wire_factor * float(size_bytes) * 8.0 / (
        bandwidth_gbps * 1_000.0
    )
    return STARTUP_US + float(spec.hop_count) * LINK_HOP_US + serialization_us


def physical_allreduce_us(spec, size_bytes: int, participants: int) -> float:
    """Backward-compatible AllReduce serialization floor."""
    return physical_collective_us(spec, size_bytes, participants, "allreduce")


def load_profile(
    path: Path = DEFAULT_PROFILE,
    context_path: Path | None = CONTEXT_COLLECTIVE_PROFILE,
) -> dict[str, object]:
    profile = json.loads(path.read_text(encoding="ascii"))
    if context_path is not None and context_path.exists():
        context_profile = json.loads(
            context_path.read_text(encoding="ascii")
        )
        profile.setdefault("collectives", {}).update(
            context_profile["collectives"]
        )
    return profile


def _nearest_scale_factor(family_profile: dict[str, object], participants: int) -> float:
    by_participants = family_profile.get("by_participants", {})
    if by_participants:
        nearest = min(
            by_participants,
            key=lambda value: abs(math.log2(int(value)) - math.log2(participants)),
        )
        return float(by_participants[nearest])
    return float(family_profile["median_factor"])


def _interpolate_factor(
    points: list[dict[str, object]], size_bytes: int, participants: int
) -> float:
    """Interpolate a measured correction in log message-size space."""
    nearest_distance = min(
        abs(math.log2(int(point["participants"])) - math.log2(participants))
        for point in points
    )
    scale_points = [
        point
        for point in points
        if abs(
            abs(math.log2(int(point["participants"])) - math.log2(participants))
            - nearest_distance
        )
        < 1e-12
    ]
    by_size: dict[int, list[float]] = {}
    for point in scale_points:
        by_size.setdefault(int(point["size_bytes"]), []).append(
            float(point["calibration_factor"])
        )
    samples = sorted(
        (size, sum(values) / len(values)) for size, values in by_size.items()
    )
    if size_bytes <= samples[0][0]:
        return samples[0][1]
    if size_bytes >= samples[-1][0]:
        return samples[-1][1]
    for (lower_size, lower_factor), (upper_size, upper_factor) in zip(
        samples, samples[1:]
    ):
        if lower_size <= size_bytes <= upper_size:
            lower_log = math.log2(lower_size)
            upper_log = math.log2(upper_size)
            weight = (math.log2(size_bytes) - lower_log) / (upper_log - lower_log)
            return lower_factor + weight * (upper_factor - lower_factor)
    raise RuntimeError("collective calibration interpolation failed")


def collective_runtime_key(spec, participants: int) -> str:
    """Stable key for the concrete ns-3 path used by a collective group."""
    return "|".join(spec.to_ns3_cli(int(participants)))


def _interpolate_direct_us(
    points: list[dict[str, object]], size_bytes: int
) -> float:
    """Interpolate measured latency; extrapolate only the terminal slope."""
    by_size: dict[int, list[float]] = {}
    for point in points:
        by_size.setdefault(int(point["size_bytes"]), []).append(
            float(point["direct_us"])
        )
    samples = sorted(
        (size, sum(values) / len(values)) for size, values in by_size.items()
    )
    if len(samples) == 1:
        return samples[0][1]
    if size_bytes <= samples[0][0]:
        return samples[0][1]
    if size_bytes >= samples[-1][0]:
        (lower_size, lower_us), (upper_size, upper_us) = samples[-2:]
        slope = max(0.0, (upper_us - lower_us) / (upper_size - lower_size))
        return upper_us + slope * (size_bytes - upper_size)
    for (lower_size, lower_us), (upper_size, upper_us) in zip(
        samples, samples[1:]
    ):
        if lower_size <= size_bytes <= upper_size:
            weight = (size_bytes - lower_size) / (upper_size - lower_size)
            return lower_us + weight * (upper_us - lower_us)
    raise RuntimeError("collective direct-latency interpolation failed")


def _context_collective_prediction(
    profile: dict[str, object],
    spec,
    size_bytes: int,
    participants: int,
    collective: str,
) -> tuple[float | None, float | None]:
    collective_profile = profile.get("collectives", {}).get(collective)
    if collective_profile is None:
        return None, None
    size_range = collective_profile.get("size_range_bytes")
    if size_range is not None:
        lower, upper = (int(value) for value in size_range)
        if size_bytes < lower or size_bytes > upper:
            return None, None
    runtime_points = collective_profile.get("runtime_specs", {}).get(
        collective_runtime_key(spec, participants)
    )
    if runtime_points is not None:
        return _interpolate_direct_us(runtime_points, max(1, size_bytes)), None
    by_spec = collective_profile.get("specs", {})
    points = by_spec.get(spec.spec_id)
    if points is None and "_n" in spec.spec_id:
        points = by_spec.get(spec.spec_id.rsplit("_n", 1)[0])
    if points is None:
        points = collective_profile.get("families", {}).get(spec.family)
    if points is None:
        points = collective_profile["fallback_points"]
    return None, _interpolate_factor(
        points, max(1, size_bytes), max(2, participants)
    )


def predict_collective_us(
    spec,
    size_bytes: int,
    participants: int,
    profile: dict[str, object],
    collective: str,
) -> float:
    collective = collective.lower().replace("_", "")
    direct_prediction, context_factor = _context_collective_prediction(
        profile, spec, size_bytes, participants, collective
    )
    if direct_prediction is not None:
        return direct_prediction
    if context_factor is not None:
        physical = physical_collective_us(
            spec, size_bytes, participants, collective
        )
        return _apply_calibration_factor(
            physical, spec, context_factor, profile
        )
    families = profile["families"]
    family_profile = families.get(spec.family)
    if family_profile is None:
        factor = float(profile["fallback_factor"])
    else:
        factor = _nearest_scale_factor(family_profile, max(2, int(participants)))
    physical = physical_collective_us(
        spec, size_bytes, participants, collective
    )
    return _apply_calibration_factor(physical, spec, factor, profile)


def _apply_calibration_factor(
    physical_us: float,
    spec,
    factor: float,
    profile: dict[str, object],
) -> float:
    """Apply a profile factor without scaling fixed startup and hop latency."""
    if profile.get("factor_applies_to") != "variable_transfer":
        return physical_us * factor
    fixed_us = STARTUP_US + float(spec.hop_count) * LINK_HOP_US
    variable_us = max(0.0, physical_us - fixed_us)
    return fixed_us + variable_us * max(0.0, float(factor))


def predict_allreduce_us(
    spec,
    size_bytes: int,
    participants: int,
    profile: dict[str, object],
) -> float:
    return predict_collective_us(
        spec, size_bytes, participants, profile, "allreduce"
    )
