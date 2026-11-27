#!/usr/bin/env python3
"""Joint reach-aware topology and optical error-handling search.

The input is the existing 1024-GPU serving DSE.  Each candidate already
contains the packet-derived communication decomposition and the end-to-end
compute/memory overlap model.  This script expands that candidate with FEC,
link-level retry, and retry-buffer choices, adjusts each communication
component at the topology scale where it executes, and recomputes
interactivity and token-generation speed (TGS).

Memory-pool candidates are intentionally absent.  The input glob points only
to the reach-aware scale-up study under configs/results/scale_oe_dse.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import hashlib
import math
from pathlib import Path
import sys
from typing import Iterable

import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "doc/paper/experiments"))

from optical_route_exposure import (  # noqa: E402
    grouped_pd_route_exposure,
    grouped_route_exposure,
)
from scale_placement import compute_physics  # noqa: E402
from serving_roofline import (  # noqa: E402
    DECODE_TOKENS,
    INTERACTIVITY_UNIT,
    decode_roofline,
    load_model_profile,
    prefill_roofline,
    TGS_UNIT,
)
from topo_grammar import parametric_specs  # noqa: E402
from whitebox_surrogate_v2 import make_1024_optical_fattree_theory  # noqa: E402


INPUT_GLOB = str(
    REPO / "configs/results/scale_oe_dse/scale_oe_pdsplit_e2e_*.csv"
)
OUTPUT_DIR = REPO / "configs/results/scale_oe_reliability_cosearch"
CALIBRATION_SURFACE = (
    REPO / "configs/results/optical_reliability_ns3/calibrated_surface.csv"
)
OPERATION_SCALE_SURFACE = (
    REPO / "configs/results/optical_reliability_ns3/operation_scale_surface.csv"
)
CALIBRATION_MESSAGE_BYTES = 256 * 1024 * 1024
CHUNK_BYTES = 128 * 1024
REFERENCE_PROFILE = "rs544"
REFERENCE_BER = 1e-9
RETRY_LIMIT = 16
FEC_PIPELINE_US = 0.130
RELOAD_LATENCY_US = 0.300
RELOAD_BW_BYTES_PER_US = 4_800_000.0
BDP_PACKETS = 66.0
PARETO_EPSILON = 1e-6
PLOT_SAMPLE_BER = 1e-3
FIXED_PLOT_SAMPLE_MODULO = 8
JOINT_PLOT_SAMPLE_MODULO = 256
BASELINE_FEC_PROFILE = "rs544"
BASELINE_RETRY_MODE = "gobackn"
BASELINE_RETRY_BUFFER = 128 * 1024
ROUTED_OPTICAL_FAMILIES = (
    "fattree",
    "leafspine",
    "3levelhier",
    "dragonflyplus",
)

DEFAULT_BERS = (1e-9, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3)
DEFAULT_RETRY_BUFFERS = (
    128 * 1024,
    256 * 1024,
    512 * 1024,
    768 * 1024,
    1024 * 1024,
    2 * 1024 * 1024,
    4 * 1024 * 1024,
    8 * 1024 * 1024,
)


@dataclass(frozen=True)
class FecProfile:
    name: str
    enabled: bool
    n: int
    k: int
    t: int

    @property
    def expansion(self) -> float:
        if not self.enabled or self.k <= 0:
            return 1.0
        return self.n / self.k


FEC_PROFILES = {
    "off": FecProfile("off", False, 0, 0, 0),
    "rs528": FecProfile("rs528", True, 528, 514, 7),
    "rs544": FecProfile("rs544", True, 544, 514, 15),
    "rs576": FecProfile("rs576", True, 576, 514, 31),
}


INPUT_COLUMNS = [
    "model", "N", "family", "spec_id", "vc_buffer", "vc_credits",
    "context", "batch", "strategy", "P", "D", "tp_p", "tp_d", "ep",
    "pp", "effective_replicas", "pcp", "dcp", "moe_backend", "status",
    "a2a_status", "prefill_compute_us", "prefill_other_comm_us",
    "prefill_bulk_us", "prefill_aux_comm_us", "prefill_pcp_comm_us",
    "prefill_ep_dispatch_us", "prefill_ep_combine_us", "prefill_core_us",
    "deepep_prefill_microbatches",
    "prefill_memory_us", "kv_transfer_us", "decode_compute_us",
    "decode_other_comm_us", "decode_dcp_comm_us", "decode_ep_dispatch_us",
    "decode_ep_combine_us", "decode_core_us", "decode_memory_us",
    "deepep_decode_microbatches",
    "ttft_us", "tpot_us", "interactivity_per_s", "interactivity_us",
    "d_decode_us", "tgs_tok_s",
]

IDENTITY_COLUMNS = [
    "model", "context", "N", "family", "spec_id", "vc_buffer", "batch",
    "strategy", "pcp", "dcp", "moe_backend",
]

OUTPUT_COLUMNS = [
    *IDENTITY_COLUMNS,
    "candidate_id", "ber", "fec_profile", "retry_mode",
    "retry_buffer_bytes", "retry_buffer_kb", "reliable",
    "expected_unrecovered_packets", "optical_fraction_full",
    "optical_fraction_prefill", "optical_fraction_decode",
    "optical_work_fraction_full", "optical_work_fraction_prefill",
    "optical_work_fraction_decode",
    "interactivity_per_s", "interactivity_unit", "tpot_us",
    "tgs_tok_s", "tgs_unit", "ttft_us", "decode_us",
    "base_interactivity_per_s", "base_tgs_tok_s", "prefill_comm_scale",
    "decode_comm_scale", "kv_comm_scale", "effective_replicas",
    "hard_link_failure", "failed_optical_link", "failure_reachable",
    "failure_raw_scale_prefill", "failure_raw_scale_decode",
    "failure_raw_scale_kv", "failure_calibration_alpha",
]


@dataclass
class ComponentResult:
    latency_us: np.ndarray
    expected_losses: np.ndarray


class ReliabilityModel:
    """Vectorized protection model normalized to the current RS(544,514)."""

    def __init__(self) -> None:
        self._theory = make_1024_optical_fattree_theory()
        self._packet_error_cache: dict[tuple[float, str], float] = {}

    def packet_error(self, ber: float, profile: FecProfile) -> float:
        key = (float(ber), profile.name)
        if key not in self._packet_error_cache:
            self._packet_error_cache[key] = float(
                self._theory._packet_failure_probability(
                    ber,
                    profile.enabled,
                    profile.n,
                    profile.k,
                    profile.t,
                )
            )
        return self._packet_error_cache[key]

    @staticmethod
    def _expected_retries(packet_error: np.ndarray) -> np.ndarray:
        clipped = np.clip(packet_error, 0.0, 1.0)
        normal = clipped < 1.0 - 1e-15
        result = np.full_like(clipped, float(RETRY_LIMIT), dtype=float)
        result[normal] = (
            clipped[normal]
            * (1.0 - np.power(clipped[normal], RETRY_LIMIT))
            / np.maximum(1.0 - clipped[normal], 1e-30)
        )
        return result

    @staticmethod
    def _wire_bytes_per_transfer(
        message_bytes: np.ndarray, participants: np.ndarray
    ) -> np.ndarray:
        transfer = message_bytes / np.maximum(participants, 1)
        wire = transfer.copy()
        tiny = transfer < 8192
        medium = (transfer >= 8192) & (transfer < 2 * 1024 * 1024)
        wire[tiny] = np.ceil(transfer[tiny] / 64.0) * 128.0
        wire[medium] = np.ceil(transfer[medium] / 120.0) * 128.0
        return wire

    def adjust(
        self,
        base_us: np.ndarray,
        message_bytes: np.ndarray,
        participants: np.ndarray,
        operation_count: np.ndarray,
        optical_fraction: np.ndarray,
        optical_hops: np.ndarray,
        credits: np.ndarray,
        collective: str,
        ber: float,
        profile: FecProfile,
        retry_mode: str,
        retry_buffer_bytes: int,
        spec_ids: np.ndarray | None = None,
        optical_work_fraction: np.ndarray | None = None,
    ) -> ComponentResult:
        base_us = np.asarray(base_us, dtype=float)
        message_bytes = np.maximum(np.asarray(message_bytes, dtype=float), 1.0)
        participants = np.maximum(np.asarray(participants, dtype=float), 1.0)
        operation_count = np.maximum(np.asarray(operation_count, dtype=float), 0.0)
        optical_fraction = np.clip(
            np.asarray(optical_fraction, dtype=float), 0.0, 1.0
        )
        if optical_work_fraction is None:
            optical_work_fraction = optical_fraction
        optical_work_fraction = np.clip(
            np.asarray(optical_work_fraction, dtype=float), 0.0, 1.0
        )
        optical_hops = np.maximum(np.asarray(optical_hops, dtype=float), 1.0)
        credits = np.maximum(np.asarray(credits, dtype=float), 1.0)

        active = (base_us > 0) & (operation_count > 0)
        if not active.any():
            return ComponentResult(base_us.copy(), np.zeros_like(base_us))

        conditional_packet_error = self.packet_error(ber, profile)
        conditional_path_error = 1.0 - np.power(
            1.0 - conditional_packet_error, optical_hops
        )
        retries = self._expected_retries(conditional_path_error)

        reference = FEC_PROFILES[REFERENCE_PROFILE]
        candidate_wire = 1.0 + optical_work_fraction * (profile.expansion - 1.0)
        reference_wire = 1.0 + optical_work_fraction * (reference.expansion - 1.0)

        wire_per_transfer = self._wire_bytes_per_transfer(
            message_bytes, participants
        )
        packets_per_transfer = np.maximum(
            1.0, np.ceil(wire_per_transfer / CHUNK_BYTES)
        )
        is_tree = collective == "tree"
        required_entries = packets_per_transfer * (2.0 if is_tree else 1.0)
        window = np.minimum(np.minimum(credits, BDP_PACKETS), packets_per_transfer)
        retry_chunks = (
            np.ones_like(window)
            if retry_mode == "sack"
            else (window + 1.0) / 2.0
        )
        retransmission_factor = (
            1.0 + optical_fraction * retries * retry_chunks
        )
        normalized_factor = (
            candidate_wire * retransmission_factor
            / np.maximum(reference_wire, 1e-30)
        )

        adjusted = base_us * normalized_factor
        candidate_fec_latency = (
            operation_count * optical_fraction * optical_hops * FEC_PIPELINE_US
            if profile.enabled
            else np.zeros_like(base_us)
        )
        reference_fec_latency = (
            operation_count * optical_fraction * optical_hops * FEC_PIPELINE_US
        )
        adjusted += candidate_fec_latency - reference_fec_latency

        available_entries = retry_buffer_bytes / CHUNK_BYTES
        active_entries = np.minimum(
            required_entries,
            window * (2.0 if is_tree else 1.0),
        )
        miss_fraction = np.maximum(
            0.0,
            1.0 - available_entries / np.maximum(active_entries, 1.0),
        )
        if collective in {"allgather", "alltoall"}:
            system_wire_factor = (participants - 1.0) / participants
            critical_wire_factor = system_wire_factor
        elif collective == "p2p":
            # ``message_bytes`` is the aggregate P-to-D movement.  Completion
            # depends on all bytes, while source reloads occur in parallel
            # across the participating devices and expose only one device's
            # share on the critical path.
            system_wire_factor = np.ones_like(participants)
            critical_wire_factor = 1.0 / participants
        else:
            system_wire_factor = 2.0 * (participants - 1.0) / participants
            critical_wire_factor = system_wire_factor
        critical_packets_per_operation = np.maximum(
            1.0,
            np.ceil(message_bytes * np.maximum(
                critical_wire_factor, 1.0 / participants)
                    / CHUNK_BYTES),
        )
        system_packets_per_operation = np.maximum(
            1.0,
            np.ceil(message_bytes * np.maximum(
                system_wire_factor, 1.0 / participants)
                    / CHUNK_BYTES),
        )
        critical_optical_packets = (
            critical_packets_per_operation * operation_count * optical_fraction
        )
        system_optical_packets = (
            system_packets_per_operation * operation_count * optical_fraction
        )
        expected_retransmitted_packets = (
            critical_optical_packets * retries * retry_chunks
        )
        reload_service_us = RELOAD_LATENCY_US + CHUNK_BYTES / RELOAD_BW_BYTES_PER_US
        adjusted += expected_retransmitted_packets * miss_fraction * reload_service_us

        expected_losses = (
            system_optical_packets
            * np.power(conditional_path_error, RETRY_LIMIT + 1)
        )
        adjusted = np.where(active, np.maximum(adjusted, 0.0), base_us)
        expected_losses = np.where(active, expected_losses, 0.0)
        return ComponentResult(adjusted, expected_losses)


class CalibratedReliabilityModel:
    """Topology-specific reliability term calibrated from packet simulation."""

    def __init__(
        self,
        surface_path: Path = CALIBRATION_SURFACE,
        operation_surface_path: Path | None = OPERATION_SCALE_SURFACE,
    ) -> None:
        if not surface_path.exists():
            raise FileNotFoundError(
                f"Missing optical reliability calibration: {surface_path}"
            )
        surface = pd.read_csv(surface_path)
        required = {
            "spec_id",
            "family",
            "ber",
            "fec_profile",
            "retry_mode",
            "retry_buffer_bytes",
            "permanentLosses_mean",
            "latency_scale",
        }
        missing = required - set(surface.columns)
        if missing:
            raise ValueError(
                f"Calibration surface is missing columns: {sorted(missing)}"
            )
        surface["retry_buffer_bytes"] = pd.to_numeric(
            surface.retry_buffer_bytes, errors="raise"
        ).astype(np.int64)
        self._surface: dict[
            tuple[str, str, str, str, int], tuple[float, float]
        ] = {}
        for row in surface.itertuples(index=False):
            scale = float(row.latency_scale) if pd.notna(row.latency_scale) else 1.0
            key = (
                str(row.spec_id),
                self._ber_key(float(row.ber)),
                str(row.fec_profile),
                str(row.retry_mode),
                int(row.retry_buffer_bytes),
            )
            permanent_losses = (
                float(row.permanentLosses_mean)
                if pd.notna(row.permanentLosses_mean)
                else 0.0
            )
            self._surface[key] = (scale, permanent_losses)

        specs = {spec.spec_id: spec for spec in parametric_specs(1024)}
        self._calibration_optical_fraction = {
            spec_id: float(compute_physics(specs[spec_id], "reach_gated").optical_fraction)
            for spec_id in surface.spec_id.unique()
            if spec_id in specs
        }
        self._critical_path_curves: dict[
            tuple[str, str, str, int], tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        if operation_surface_path is not None and operation_surface_path.exists():
            operation_surface = pd.read_csv(operation_surface_path)
            operation_required = {
                "spec_id",
                "fec_profile",
                "retry_mode",
                "retry_buffer_bytes",
                "data_size_bytes",
                "baseline_scale",
                "critical_path_fraction",
                "stress_reliable",
            }
            operation_missing = operation_required - set(operation_surface.columns)
            if operation_missing:
                raise ValueError(
                    "Operation-scale surface is missing columns: "
                    f"{sorted(operation_missing)}"
                )
            curve_keys = [
                "spec_id",
                "fec_profile",
                "retry_mode",
                "retry_buffer_bytes",
            ]
            for key, rows in operation_surface.groupby(curve_keys, sort=False):
                spec_id, fec_profile, retry_mode, buffer_bytes = key
                ordered = rows.sort_values("data_size_bytes")
                anchor = ordered[
                    ordered.data_size_bytes.eq(CALIBRATION_MESSAGE_BYTES)
                ]
                if anchor.empty or str(anchor.stress_reliable.iloc[0]).lower() not in {
                    "1",
                    "true",
                    "yes",
                }:
                    continue
                self._critical_path_curves[
                    (
                        str(spec_id),
                        str(fec_profile),
                        str(retry_mode),
                        int(buffer_bytes),
                    )
                ] = (
                    ordered.data_size_bytes.to_numpy(float),
                    ordered.baseline_scale.to_numpy(float),
                    ordered.critical_path_fraction.to_numpy(float),
                )
        self._packet_model = ReliabilityModel()

    @staticmethod
    def _ber_key(ber: float) -> str:
        return f"{float(ber):.12g}"

    def _lookup(
        self,
        spec_ids: np.ndarray,
        ber: float,
        profile: FecProfile,
        retry_mode: str,
        retry_buffer_bytes: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        scale = np.ones(len(spec_ids), dtype=float)
        permanent_losses = np.zeros(len(spec_ids), dtype=float)
        calibration_fraction = np.zeros(len(spec_ids), dtype=float)
        for spec_id in np.unique(spec_ids.astype(str)):
            key = (
                spec_id,
                self._ber_key(ber),
                profile.name,
                retry_mode,
                int(retry_buffer_bytes),
            )
            if key not in self._surface:
                raise KeyError(
                    "No packet calibration for "
                    f"spec={spec_id}, BER={ber:g}, FEC={profile.name}, "
                    f"retry={retry_mode}, buffer={retry_buffer_bytes}"
                )
            selected = spec_ids.astype(str) == spec_id
            scale[selected], permanent_losses[selected] = self._surface[key]
            calibration_fraction[selected] = self._calibration_optical_fraction.get(
                spec_id, 0.0
            )
        return scale, permanent_losses, calibration_fraction

    @staticmethod
    def _curve_at(
        curve: tuple[np.ndarray, np.ndarray, np.ndarray],
        target_bytes: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        sizes, baseline, critical_fraction = curve
        source = np.log2(np.maximum(sizes, 1.0))
        target = np.log2(np.maximum(target_bytes, 1.0))
        return (
            np.interp(target, source, baseline),
            np.interp(target, source, critical_fraction),
        )

    def _operation_curve(
        self,
        spec_ids: np.ndarray,
        message_bytes: np.ndarray,
        profile: FecProfile,
        retry_mode: str,
        retry_buffer_bytes: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        baseline = np.ones(len(spec_ids), dtype=float)
        fractions = np.zeros(len(spec_ids), dtype=float)
        calibrated = np.zeros(len(spec_ids), dtype=bool)
        for spec_id in np.unique(spec_ids.astype(str)):
            prefix = (spec_id, profile.name, retry_mode)
            available = [
                key for key in self._critical_path_curves if key[:3] == prefix
            ]
            if not available:
                continue
            selected = spec_ids.astype(str) == spec_id
            buffers = sorted(key[3] for key in available)
            lower = max(
                (value for value in buffers if value <= retry_buffer_bytes),
                default=buffers[0],
            )
            upper = min(
                (value for value in buffers if value >= retry_buffer_bytes),
                default=buffers[-1],
            )
            lower_baseline, lower_fraction = self._curve_at(
                self._critical_path_curves[(*prefix, lower)], message_bytes[selected]
            )
            if lower == upper:
                interpolated_baseline = lower_baseline
                interpolated_fraction = lower_fraction
            else:
                upper_baseline, upper_fraction = self._curve_at(
                    self._critical_path_curves[(*prefix, upper)], message_bytes[selected]
                )
                weight = math.log2(retry_buffer_bytes / lower) / math.log2(
                    upper / lower
                )
                interpolated_baseline = lower_baseline + weight * (
                    upper_baseline - lower_baseline
                )
                interpolated_fraction = lower_fraction + weight * (
                    upper_fraction - lower_fraction
                )
            baseline[selected] = interpolated_baseline
            fractions[selected] = np.clip(interpolated_fraction, 0.0, 1.0)
            calibrated[selected] = True
        return baseline, fractions, calibrated

    def adjust(
        self,
        base_us: np.ndarray,
        message_bytes: np.ndarray,
        participants: np.ndarray,
        operation_count: np.ndarray,
        optical_fraction: np.ndarray,
        optical_hops: np.ndarray,
        credits: np.ndarray,
        collective: str,
        ber: float,
        profile: FecProfile,
        retry_mode: str,
        retry_buffer_bytes: int,
        spec_ids: np.ndarray | None = None,
        optical_work_fraction: np.ndarray | None = None,
    ) -> ComponentResult:
        del credits, optical_work_fraction
        if spec_ids is None:
            raise ValueError("Calibrated reliability requires topology spec IDs")

        base_us = np.asarray(base_us, dtype=float)
        message_bytes = np.maximum(np.asarray(message_bytes, dtype=float), 1.0)
        participants = np.maximum(np.asarray(participants, dtype=float), 1.0)
        operation_count = np.maximum(np.asarray(operation_count, dtype=float), 0.0)
        optical_fraction = np.clip(
            np.asarray(optical_fraction, dtype=float), 0.0, 1.0
        )
        optical_hops = np.maximum(np.asarray(optical_hops, dtype=float), 1.0)
        spec_ids = np.asarray(spec_ids, dtype=str)
        active = (base_us > 0) & (operation_count > 0)
        if not active.any():
            return ComponentResult(base_us.copy(), np.zeros_like(base_us))

        measured_scale, calibrated_losses, calibration_fraction = self._lookup(
            spec_ids,
            ber,
            profile,
            retry_mode,
            retry_buffer_bytes,
        )
        message_fraction = np.clip(
            message_bytes / CALIBRATION_MESSAGE_BYTES, 0.0, 1.0
        )
        fallback_scale = 1.0 + (measured_scale - 1.0) * message_fraction
        reference_scale, _, _ = self._lookup(
            spec_ids,
            REFERENCE_BER,
            profile,
            retry_mode,
            retry_buffer_bytes,
        )
        fallback_baseline = 1.0 + (reference_scale - 1.0) * message_fraction
        baseline_scale, critical_fraction, operation_calibrated = self._operation_curve(
            spec_ids,
            message_bytes,
            profile,
            retry_mode,
            retry_buffer_bytes,
        )
        baseline_scale = np.where(
            operation_calibrated, baseline_scale, fallback_baseline
        )
        # A failed packet holds the operation's completion dependency until its
        # retransmission arrives, so the calibrated delay scales the full
        # operation term rather than only the retransmitted bytes.
        operation_scale = baseline_scale + critical_fraction * np.maximum(
            measured_scale - reference_scale, 0.0
        )
        operation_scale = np.where(
            message_bytes >= CALIBRATION_MESSAGE_BYTES,
            measured_scale,
            operation_scale,
        )
        measured_scale = np.where(
            operation_calibrated,
            operation_scale,
            fallback_scale,
        )
        exposure = np.divide(
            optical_fraction,
            calibration_fraction,
            out=np.zeros_like(optical_fraction),
            where=calibration_fraction > 0,
        )
        exposure = np.clip(exposure, 0.0, 1.0)
        scale = 1.0 + exposure * (measured_scale - 1.0)
        adjusted = np.where(active, np.maximum(base_us * scale, 0.0), base_us)

        packet_error = self._packet_model.packet_error(ber, profile)
        path_error = 1.0 - np.power(1.0 - packet_error, optical_hops)
        if collective in {"allgather", "alltoall"}:
            wire_factor = (participants - 1.0) / participants
        elif collective == "p2p":
            wire_factor = np.ones_like(participants)
        else:
            wire_factor = 2.0 * (participants - 1.0) / participants
        packets_per_operation = np.maximum(
            1.0,
            np.ceil(
                message_bytes
                * np.maximum(wire_factor, 1.0 / participants)
                / CHUNK_BYTES
            ),
        )
        optical_packets = (
            packets_per_operation * operation_count * optical_fraction
        )
        analytical_losses = optical_packets * np.power(
            path_error, RETRY_LIMIT + 1
        )
        calibration_wire_factor = 2.0 * (1024.0 - 1.0) / 1024.0
        calibrated_work_ratio = np.divide(
            message_bytes * wire_factor * operation_count * optical_fraction,
            (
                CALIBRATION_MESSAGE_BYTES
                * calibration_wire_factor
                * calibration_fraction
            ),
            out=np.zeros_like(message_bytes),
            where=calibration_fraction > 0,
        )
        packet_calibrated_losses = calibrated_losses * calibrated_work_ratio
        expected_losses = np.maximum(analytical_losses, packet_calibrated_losses)
        expected_losses = np.where(active, expected_losses, 0.0)
        return ComponentResult(adjusted, expected_losses)


def _pipeline(stages: Iterable[np.ndarray], items: np.ndarray) -> np.ndarray:
    arrays = [np.maximum(np.asarray(stage, dtype=float), 0.0) for stage in stages]
    item_count = np.maximum(np.asarray(items, dtype=float), 1.0)
    per_item = [stage / item_count for stage in arrays]
    stacked = np.vstack(per_item)
    return stacked.sum(axis=0) + (item_count - 1.0) * stacked.max(axis=0)


def _candidate_ids(frame: pd.DataFrame) -> pd.Series:
    def make_id(row: pd.Series) -> str:
        payload = "|".join(str(row[column]) for column in IDENTITY_COLUMNS)
        return hashlib.sha1(payload.encode("ascii")).hexdigest()[:16]

    return frame[IDENTITY_COLUMNS].apply(make_id, axis=1)


def _model_arrays(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    profiles = {name: load_model_profile(name) for name in frame.model.unique()}
    return {
        "layers": frame.model.map(lambda name: profiles[name].layers).to_numpy(float),
        "hidden": frame.model.map(lambda name: profiles[name].hidden).to_numpy(float),
        "kv_per_token": frame.model.map(
            lambda name: profiles[name].kv_per_token_bytes
        ).to_numpy(float),
    }


def _context_tokens(frame: pd.DataFrame) -> np.ndarray:
    values = {"128k": 131_072.0, "1m": 1_048_576.0}
    return frame.context.map(values).to_numpy(float)


def _compute_stage_arrays(
    frame: pd.DataFrame,
    decode_steps: int = DECODE_TOKENS,
) -> dict[str, np.ndarray]:
    if decode_steps <= 0:
        raise ValueError("decode_steps must be positive")
    key_columns = [
        "model",
        "context",
        "batch",
        "tp_p",
        "tp_d",
        "ep",
        "pp",
        "pcp",
        "dcp",
    ]
    context_tokens = {"128k": 131_072, "1m": 1_048_576}
    stage_by_key: dict[tuple[object, ...], tuple[float, float, float, float]] = {}
    for values in frame[key_columns].drop_duplicates().itertuples(index=False, name=None):
        model, context, batch, tp_p, tp_d, ep, pp, pcp, dcp = values
        profile = load_model_profile(str(model))
        prefill = prefill_roofline(
            profile,
            context_tokens[str(context)],
            int(tp_p),
            int(ep),
            int(pp),
            batch=1,
            pcp=int(pcp),
        )
        decode = decode_roofline(
            profile,
            context_tokens[str(context)],
            int(batch),
            int(tp_d),
            int(ep),
            int(pp),
            decode_steps,
            dcp=int(dcp),
        )
        stage_by_key[values] = (
            prefill.nonexpert_latency_us,
            prefill.expert_latency_us,
            decode.nonexpert_latency_us,
            decode.expert_latency_us,
        )
    stages = [
        stage_by_key[values]
        for values in frame[key_columns].itertuples(index=False, name=None)
    ]
    values = np.asarray(stages, dtype=float)
    return {
        "_prefill_nonexpert_us": values[:, 0],
        "_prefill_expert_us": values[:, 1],
        "_decode_nonexpert_us": values[:, 2],
        "_decode_expert_us": values[:, 3],
    }


class OpticalLookup:
    def __init__(self, n: int = 1024) -> None:
        self.n = n
        self.specs = {spec.spec_id: spec for spec in parametric_specs(n)}
        self.cache: dict[tuple[object, ...], tuple[float, float, float]] = {}

    def one(
        self,
        spec_id: str,
        participants: int,
        pattern: str = "alltoall",
    ) -> tuple[float, float, float]:
        key = (spec_id, max(1, int(participants)), pattern)
        if key not in self.cache:
            spec = self.specs[spec_id]
            if key[1] <= 1:
                self.cache[key] = (0.0, 1.0, 0.0)
                return self.cache[key]
            try:
                exposure = grouped_route_exposure(spec, pattern, key[1])
                self.cache[key] = (
                    exposure.transfer_fraction,
                    exposure.optical_hops,
                    exposure.work_fraction,
                )
            except ValueError:
                phase_spec = spec.rebuild_at(key[1]) or spec
                physics = compute_physics(phase_spec, "reach_gated")
                self.cache[key] = (
                    float(physics.optical_fraction),
                    max(1.0, float(phase_spec.hop_count)),
                    float(physics.optical_fraction),
                )
        return self.cache[key]

    def arrays(
        self,
        frame: pd.DataFrame,
        participants: np.ndarray,
        pattern: str = "alltoall",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pairs = zip(frame.spec_id.astype(str), participants.astype(int))
        values = [self.one(spec_id, count, pattern) for spec_id, count in pairs]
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
        values = []
        for spec_id, prefill, decode in zip(
            frame.spec_id.astype(str),
            prefill_ranks.astype(int),
            decode_ranks.astype(int),
        ):
            if (
                prefill <= 0
                or decode <= 0
                or (prefill == self.n and decode == self.n)
            ):
                values.append((0.0, 1.0, 0.0))
                continue
            if prefill + decode > self.n:
                raise ValueError(
                    f"P+D exceeds topology size: {prefill}+{decode}>{self.n}"
                )
            key = (spec_id, "pd", prefill, decode)
            if key not in self.cache:
                exposure = grouped_pd_route_exposure(
                    self.specs[spec_id],
                    prefill,
                    decode,
                )
                self.cache[key] = (
                    exposure.transfer_fraction,
                    exposure.optical_hops,
                    exposure.work_fraction,
                )
            values.append(self.cache[key])
        return (
            np.fromiter((value[0] for value in values), dtype=float),
            np.fromiter((value[1] for value in values), dtype=float),
            np.fromiter((value[2] for value in values), dtype=float),
        )


def prepare_candidates(
    frame: pd.DataFrame,
    optics: OpticalLookup,
    decode_steps: int = DECODE_TOKENS,
) -> pd.DataFrame:
    """Cache model and phase-placement arrays shared by all protection points."""
    if decode_steps <= 0:
        raise ValueError("decode_steps must be positive")
    frame = frame.copy()
    compute_columns = {
        "model", "context", "batch", "tp_p", "tp_d", "ep", "pp", "pcp", "dcp"
    }
    if compute_columns.issubset(frame.columns):
        for column, values in _compute_stage_arrays(
            frame,
            decode_steps=decode_steps,
        ).items():
            frame[column] = values
    model = _model_arrays(frame)
    frame["_layers"] = model["layers"]
    frame["_hidden"] = model["hidden"]
    frame["_kv_per_token"] = model["kv_per_token"]
    frame["_context_tokens"] = _context_tokens(frame)

    frame["_bulk_group"] = np.maximum(
        frame.tp_p.to_numpy(float) / np.maximum(frame.pcp.to_numpy(float), 1.0),
        1.0,
    )
    frame["_aux_group"] = np.maximum(frame.tp_p.to_numpy(float), 1.0)
    frame["_pcp_group"] = np.maximum(frame.pcp.to_numpy(float), 1.0)
    frame["_prefill_ep_group"] = np.maximum(frame.ep.to_numpy(float), 1.0)
    # The scale study obtains decode dispatch/combine latency from an
    # All-to-All executed by the decode pool.  Keep that execution group with
    # the latency term instead of reusing the strategy's prefill EP degree.
    frame["_decode_ep_group"] = np.maximum(frame.D.to_numpy(float), 1.0)
    frame["_decode_group"] = np.maximum(frame.tp_d.to_numpy(float), 1.0)
    frame["_dcp_group"] = np.maximum(frame.dcp.to_numpy(float), 1.0)
    frame["_full_group"] = float(optics.n)

    for prefix, group_column, pattern in (
        ("bulk", "_bulk_group", "ring"),
        ("aux", "_aux_group", "ring"),
        ("pcp", "_pcp_group", "allgather"),
        ("prefill_ep", "_prefill_ep_group", "alltoall"),
        ("decode_ep", "_decode_ep_group", "alltoall"),
        ("decode", "_decode_group", "tree"),
        ("dcp", "_dcp_group", "allgather"),
    ):
        fraction, hops, work_fraction = optics.arrays(
            frame,
            frame[group_column].to_numpy(float),
            pattern,
        )
        frame[f"_{prefix}_opt"] = fraction
        frame[f"_{prefix}_hops"] = hops
        frame[f"_{prefix}_opt_work"] = work_fraction
    full_fraction, full_hops, full_work_fraction = optics.pd_arrays(
        frame,
        frame.P.to_numpy(float),
        frame.D.to_numpy(float),
    )
    frame["_full_opt"] = full_fraction
    frame["_full_hops"] = full_hops
    frame["_full_opt_work"] = full_work_fraction
    return frame


def _pareto(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    ordered = frame.sort_values(
        ["interactivity_per_s", "tgs_tok_s", "retry_buffer_bytes"],
        ascending=[False, False, True],
    ).copy()
    prior_best = ordered.tgs_tok_s.cummax().shift(fill_value=-math.inf)
    keep = ordered.tgs_tok_s > prior_best * (1.0 + PARETO_EPSILON)
    front = ordered[keep].copy()
    return front.drop_duplicates(
        ["interactivity_per_s", "tgs_tok_s"], keep="first"
    )


def _component_scale(adjusted: np.ndarray, base: np.ndarray) -> np.ndarray:
    return np.divide(
        adjusted,
        base,
        out=np.ones_like(adjusted, dtype=float),
        where=base > 0,
    )


def _monotone_failure_result(
    failed: ComponentResult,
    healthy: ComponentResult,
) -> ComponentResult:
    return ComponentResult(
        np.maximum(failed.latency_us, healthy.latency_us),
        np.maximum(failed.expected_losses, healthy.expected_losses),
    )


def _failure_term(
    frame: pd.DataFrame,
    prefix: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return calibrated latency scale and reachability for one phase."""
    count = len(frame)
    raw_column = f"_{prefix}_failure_scale"
    reach_column = f"_{prefix}_failure_reachable"
    raw = (
        frame[raw_column].to_numpy(float)
        if raw_column in frame.columns
        else np.ones(count, dtype=float)
    )
    reachable = (
        frame[reach_column].to_numpy(float) >= 1.0 - 1e-12
        if reach_column in frame.columns
        else np.ones(count, dtype=bool)
    )
    alpha = (
        frame["_failure_calibration_alpha"].to_numpy(float)
        if "_failure_calibration_alpha" in frame.columns
        else np.ones(count, dtype=float)
    )
    finite_raw = np.where(np.isfinite(raw), raw, 1.0)
    scale = 1.0 + alpha * np.maximum(finite_raw - 1.0, 0.0)
    return np.maximum(scale, 1.0), reachable


def evaluate_configuration(
    frame: pd.DataFrame,
    reliability: ReliabilityModel,
    ber: float,
    profile: FecProfile,
    retry_mode: str,
    retry_buffer_bytes: int,
    decode_steps: int = DECODE_TOKENS,
    output_tokens: int | None = None,
    end_to_end_tgs: bool = False,
) -> pd.DataFrame:
    if decode_steps <= 0:
        raise ValueError("decode_steps must be positive")
    if output_tokens is None:
        output_tokens = decode_steps
    if output_tokens <= 0:
        raise ValueError("output_tokens must be positive")
    count = len(frame)
    layers = frame._layers.to_numpy(float)
    hidden = frame._hidden.to_numpy(float)
    context = frame._context_tokens.to_numpy(float)
    kv_per_token = frame._kv_per_token.to_numpy(float)
    batch = frame.batch.to_numpy(float)
    credits = frame.vc_credits.to_numpy(float)
    spec_ids = frame.spec_id.to_numpy(str)
    pcp = np.maximum(frame.pcp.to_numpy(float), 1.0)
    dcp = np.maximum(frame.dcp.to_numpy(float), 1.0)
    tp_p = np.maximum(frame.tp_p.to_numpy(float), 1.0)
    tp_d = np.maximum(frame.tp_d.to_numpy(float), 1.0)
    ep = np.maximum(frame.ep.to_numpy(float), 1.0)

    prefill_bulk_group = frame._bulk_group.to_numpy(float)
    prefill_aux_group = frame._aux_group.to_numpy(float)
    prefill_pcp_group = frame._pcp_group.to_numpy(float)
    decode_ar_group = frame._decode_group.to_numpy(float)
    decode_dcp_group = frame._dcp_group.to_numpy(float)
    full_group = frame._full_group.to_numpy(float)

    full_opt = frame._full_opt.to_numpy(float)
    full_hops = frame._full_hops.to_numpy(float)
    full_opt_work = frame._full_opt_work.to_numpy(float)
    bulk_opt = frame._bulk_opt.to_numpy(float)
    bulk_hops = frame._bulk_hops.to_numpy(float)
    bulk_opt_work = frame._bulk_opt_work.to_numpy(float)
    aux_opt = frame._aux_opt.to_numpy(float)
    aux_hops = frame._aux_hops.to_numpy(float)
    aux_opt_work = frame._aux_opt_work.to_numpy(float)
    pcp_opt = frame._pcp_opt.to_numpy(float)
    pcp_hops = frame._pcp_hops.to_numpy(float)
    pcp_opt_work = frame._pcp_opt_work.to_numpy(float)
    prefill_ep_opt = frame._prefill_ep_opt.to_numpy(float)
    prefill_ep_hops = frame._prefill_ep_hops.to_numpy(float)
    prefill_ep_opt_work = frame._prefill_ep_opt_work.to_numpy(float)
    decode_ep_opt = frame._decode_ep_opt.to_numpy(float)
    decode_ep_hops = frame._decode_ep_hops.to_numpy(float)
    decode_ep_opt_work = frame._decode_ep_opt_work.to_numpy(float)
    decode_opt = frame._decode_opt.to_numpy(float)
    decode_hops = frame._decode_hops.to_numpy(float)
    decode_opt_work = frame._decode_opt_work.to_numpy(float)
    dcp_opt = frame._dcp_opt.to_numpy(float)
    dcp_hops = frame._dcp_hops.to_numpy(float)
    dcp_opt_work = frame._dcp_opt_work.to_numpy(float)

    prefill_message = 4.0 * context * hidden / pcp
    prefill_aux_message = 4.0 * context * hidden
    pcp_message = 2.0 * context * hidden / pcp
    ep_prefill_message = 4.0 * context * hidden / np.maximum(ep * pcp, 1.0)
    decode_message = 4.0 * batch * hidden
    dcp_message = 2.0 * batch * hidden / np.maximum(tp_d / dcp, 1.0)
    # Decode dispatch/combine was simulated as an aggregate All-to-All over D.
    # Its aggregate transferred bytes are independent of the participant count.
    ep_decode_message = 4.0 * batch * hidden
    kv_message = kv_per_token * context
    decode_operations = layers * float(decode_steps)

    bulk_base = frame.prefill_bulk_us.to_numpy(float)
    aux_base = frame.prefill_aux_comm_us.to_numpy(float)
    pcp_base = frame.prefill_pcp_comm_us.to_numpy(float)
    prefill_ep_base = (
        frame.prefill_ep_dispatch_us.to_numpy(float)
        + frame.prefill_ep_combine_us.to_numpy(float)
    )
    decode_dcp_base = frame.decode_dcp_comm_us.to_numpy(float)
    decode_ar_base = np.maximum(
        0.0,
        frame.decode_other_comm_us.to_numpy(float) - decode_dcp_base,
    )
    decode_ep_base = (
        frame.decode_ep_dispatch_us.to_numpy(float)
        + frame.decode_ep_combine_us.to_numpy(float)
    )
    kv_base = frame.kv_transfer_us.to_numpy(float)

    bulk_failure, bulk_reachable = _failure_term(frame, "bulk")
    aux_failure, aux_reachable = _failure_term(frame, "aux")
    pcp_failure, pcp_reachable = _failure_term(frame, "pcp")
    prefill_ep_failure, prefill_ep_reachable = _failure_term(frame, "prefill_ep")
    decode_failure, decode_reachable = _failure_term(frame, "decode")
    dcp_failure, dcp_reachable = _failure_term(frame, "dcp")
    decode_ep_failure, decode_ep_reachable = _failure_term(frame, "decode_ep")
    full_failure, full_reachable = _failure_term(frame, "full")

    def adjust_component(
        prefix: str,
        base: np.ndarray,
        failure_scale: np.ndarray,
        message: np.ndarray,
        participants: np.ndarray,
        operations: np.ndarray,
        optical_fraction: np.ndarray,
        optical_hops: np.ndarray,
        optical_work: np.ndarray,
        collective: str,
    ) -> ComponentResult:
        failed = reliability.adjust(
            base * failure_scale,
            message,
            participants,
            operations,
            optical_fraction,
            optical_hops,
            credits,
            collective,
            ber,
            profile,
            retry_mode,
            retry_buffer_bytes,
            spec_ids=spec_ids,
            optical_work_fraction=optical_work,
        )
        healthy_opt = f"_{prefix}_healthy_opt"
        if healthy_opt not in frame.columns:
            return failed
        healthy = reliability.adjust(
            base,
            message,
            participants,
            operations,
            frame[healthy_opt].to_numpy(float),
            frame[f"_{prefix}_healthy_hops"].to_numpy(float),
            credits,
            collective,
            ber,
            profile,
            retry_mode,
            retry_buffer_bytes,
            spec_ids=spec_ids,
            optical_work_fraction=frame[
                f"_{prefix}_healthy_opt_work"
            ].to_numpy(float),
        )
        return _monotone_failure_result(failed, healthy)

    bulk = adjust_component(
        "bulk", bulk_base, bulk_failure, prefill_message,
        prefill_bulk_group, layers, bulk_opt, bulk_hops, bulk_opt_work, "ring",
    )
    aux = adjust_component(
        "aux", aux_base, aux_failure, prefill_aux_message,
        prefill_aux_group, layers, aux_opt, aux_hops, aux_opt_work, "ring",
    )
    pcp_result = adjust_component(
        "pcp", pcp_base, pcp_failure, pcp_message,
        prefill_pcp_group, layers, pcp_opt, pcp_hops, pcp_opt_work, "allgather",
    )
    prefill_ep = adjust_component(
        "prefill_ep", prefill_ep_base, prefill_ep_failure, ep_prefill_message,
        ep, 2.0 * layers, prefill_ep_opt, prefill_ep_hops,
        prefill_ep_opt_work, "alltoall",
    )
    decode_ar = adjust_component(
        "decode", decode_ar_base, decode_failure, decode_message,
        decode_ar_group, decode_operations, decode_opt, decode_hops,
        decode_opt_work, "tree",
    )
    decode_dcp = adjust_component(
        "dcp", decode_dcp_base, dcp_failure, dcp_message,
        decode_dcp_group, 3.0 * decode_operations, dcp_opt, dcp_hops,
        dcp_opt_work, "allgather",
    )
    decode_ep = adjust_component(
        "decode_ep", decode_ep_base, decode_ep_failure, ep_decode_message,
        frame._decode_ep_group.to_numpy(float), 2.0 * decode_operations,
        decode_ep_opt, decode_ep_hops, decode_ep_opt_work, "alltoall",
    )
    kv = adjust_component(
        "full", kv_base, full_failure, kv_message, full_group,
        np.ones(count), full_opt, full_hops, full_opt_work, "p2p",
    )

    prefill_other = bulk.latency_us + aux.latency_us + pcp_result.latency_us
    prefill_compute = frame.prefill_compute_us.to_numpy(float)
    prefill_ep_scale = _component_scale(prefill_ep.latency_us, prefill_ep_base)
    prefill_dispatch = frame.prefill_ep_dispatch_us.to_numpy(float) * prefill_ep_scale
    prefill_combine = frame.prefill_ep_combine_us.to_numpy(float) * prefill_ep_scale
    use_deepep = (
        frame.moe_backend.astype(str).eq("deepep").to_numpy()
        & ((prefill_ep_base + decode_ep_base) > 0)
    )
    deepep_prefill_core = _pipeline(
        [
            frame._prefill_nonexpert_us.to_numpy(float),
            prefill_dispatch,
            frame._prefill_expert_us.to_numpy(float),
            prefill_combine,
        ],
        frame.deepep_prefill_microbatches.to_numpy(float),
    )
    serial_prefill_core = prefill_compute + prefill_dispatch + prefill_combine
    adjusted_prefill_core = np.where(
        use_deepep, deepep_prefill_core, serial_prefill_core
    )
    ttft = _pipeline(
        [
            adjusted_prefill_core + prefill_other,
            frame.prefill_memory_us.to_numpy(float),
            kv.latency_us,
        ],
        layers,
    )

    decode_compute = frame.decode_compute_us.to_numpy(float)
    decode_ep_scale = _component_scale(decode_ep.latency_us, decode_ep_base)
    decode_dispatch = frame.decode_ep_dispatch_us.to_numpy(float) * decode_ep_scale
    decode_combine = frame.decode_ep_combine_us.to_numpy(float) * decode_ep_scale
    deepep_decode_core = _pipeline(
        [
            frame._decode_nonexpert_us.to_numpy(float),
            decode_dispatch,
            frame._decode_expert_us.to_numpy(float),
            decode_combine,
        ],
        frame.deepep_decode_microbatches.to_numpy(float),
    )
    serial_decode_core = decode_compute + decode_dispatch + decode_combine
    adjusted_decode_core = np.where(
        use_deepep, deepep_decode_core, serial_decode_core
    )
    decode_other = decode_ar.latency_us + decode_dcp.latency_us
    decode = decode_other + _pipeline(
        [adjusted_decode_core, frame.decode_memory_us.to_numpy(float)],
        decode_operations,
    )

    losses = sum(
        component.expected_losses
        for component in (
            bulk, aux, pcp_result, prefill_ep, decode_ar, decode_dcp,
            decode_ep, kv,
        )
    )
    failure_reachable = (
        bulk_reachable & aux_reachable & pcp_reachable
        & prefill_ep_reachable & decode_reachable & dcp_reachable
        & decode_ep_reachable & full_reachable
    )
    reliable_mask = (losses < 0.5) & failure_reachable
    replicas = frame.effective_replicas.to_numpy(float)
    tgs_tokens = (
        context + float(output_tokens)
        if end_to_end_tgs
        else np.full(count, float(output_tokens))
    )
    tgs_time = ttft + decode if end_to_end_tgs else decode
    tgs = np.divide(
        replicas * batch * tgs_tokens * 1e6,
        tgs_time * frame.N.to_numpy(float),
        out=np.zeros_like(decode),
        where=(tgs_time > 0) & reliable_mask,
    )
    interactivity = np.divide(
        decode_steps * 1e6,
        decode,
        out=np.zeros_like(decode),
        where=(decode > 0) & reliable_mask,
    )

    base_decode = frame.d_decode_us.to_numpy(float)
    result = frame[IDENTITY_COLUMNS].copy()
    result["candidate_id"] = frame.candidate_id.to_numpy()
    result["ber"] = ber
    result["fec_profile"] = profile.name
    result["retry_mode"] = retry_mode
    result["retry_buffer_bytes"] = retry_buffer_bytes
    result["retry_buffer_kb"] = retry_buffer_bytes // 1024
    result["reliable"] = reliable_mask
    result["expected_unrecovered_packets"] = losses
    result["optical_fraction_full"] = full_opt
    weighted_prefill_base = bulk_base + aux_base + pcp_base + prefill_ep_base
    weighted_decode_base = decode_ar_base + decode_dcp_base + decode_ep_base
    result["optical_fraction_prefill"] = np.divide(
        bulk_opt * bulk_base + aux_opt * aux_base + pcp_opt * pcp_base
        + prefill_ep_opt * prefill_ep_base,
        weighted_prefill_base,
        out=np.zeros(count),
        where=weighted_prefill_base > 0,
    )
    result["optical_fraction_decode"] = np.divide(
        decode_opt * decode_ar_base + dcp_opt * decode_dcp_base
        + decode_ep_opt * decode_ep_base,
        weighted_decode_base,
        out=np.zeros(count),
        where=weighted_decode_base > 0,
    )
    result["optical_work_fraction_full"] = full_opt_work
    result["optical_work_fraction_prefill"] = np.divide(
        bulk_opt_work * bulk_base + aux_opt_work * aux_base
        + pcp_opt_work * pcp_base + prefill_ep_opt_work * prefill_ep_base,
        weighted_prefill_base,
        out=np.zeros(count),
        where=weighted_prefill_base > 0,
    )
    result["optical_work_fraction_decode"] = np.divide(
        decode_opt_work * decode_ar_base + dcp_opt_work * decode_dcp_base
        + decode_ep_opt_work * decode_ep_base,
        weighted_decode_base,
        out=np.zeros(count),
        where=weighted_decode_base > 0,
    )
    result["interactivity_per_s"] = interactivity
    result["interactivity_unit"] = INTERACTIVITY_UNIT
    result["tpot_us"] = np.divide(
        decode,
        decode_steps,
        out=np.full_like(decode, np.inf),
        where=decode > 0,
    )
    result["tgs_tok_s"] = tgs
    result["tgs_unit"] = TGS_UNIT
    result["ttft_us"] = ttft
    result["decode_us"] = decode
    result["base_interactivity_per_s"] = np.divide(
        decode_steps * 1e6,
        base_decode,
        out=np.zeros_like(base_decode),
        where=base_decode > 0,
    )
    result["base_tgs_tok_s"] = frame.tgs_tok_s.to_numpy(float)
    result["prefill_comm_scale"] = _component_scale(
        prefill_other + prefill_ep.latency_us,
        weighted_prefill_base,
    )
    result["decode_comm_scale"] = _component_scale(
        decode_other + decode_ep.latency_us,
        weighted_decode_base,
    )
    result["kv_comm_scale"] = _component_scale(kv.latency_us, kv_base)
    result["effective_replicas"] = replicas
    result["hard_link_failure"] = "_failed_optical_link" in frame.columns
    result["failed_optical_link"] = (
        frame["_failed_optical_link"].astype(str).to_numpy()
        if "_failed_optical_link" in frame.columns
        else np.full(count, "none", dtype=object)
    )
    result["failure_reachable"] = failure_reachable
    weighted_prefill_failure = np.divide(
        bulk_failure * bulk_base + aux_failure * aux_base
        + pcp_failure * pcp_base + prefill_ep_failure * prefill_ep_base,
        weighted_prefill_base,
        out=np.ones(count),
        where=weighted_prefill_base > 0,
    )
    weighted_decode_failure = np.divide(
        decode_failure * decode_ar_base + dcp_failure * decode_dcp_base
        + decode_ep_failure * decode_ep_base,
        weighted_decode_base,
        out=np.ones(count),
        where=weighted_decode_base > 0,
    )
    result["failure_raw_scale_prefill"] = weighted_prefill_failure
    result["failure_raw_scale_decode"] = weighted_decode_failure
    result["failure_raw_scale_kv"] = full_failure
    result["failure_calibration_alpha"] = (
        frame["_failure_calibration_alpha"].to_numpy(float)
        if "_failure_calibration_alpha" in frame.columns
        else np.ones(count, dtype=float)
    )
    return result[OUTPUT_COLUMNS]


def load_input(
    path: str, n: int, topology_families: tuple[str, ...] | list[str] | None = None
) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=INPUT_COLUMNS)
    frame = frame[
        (frame.N == n)
        & frame.status.eq("ok")
        & frame.a2a_status.isin(["real", "surrogate-route-corrected"])
        & np.isfinite(frame.ttft_us)
        & np.isfinite(frame.tpot_us)
        & np.isfinite(frame.interactivity_per_s)
        & np.isfinite(frame.d_decode_us)
        & (frame.tpot_us > 0)
        & (frame.interactivity_per_s > 0)
        & (frame.d_decode_us > 0)
    ].copy()
    if topology_families:
        frame = frame[frame.family.isin(topology_families)].copy()
    frame["candidate_id"] = _candidate_ids(frame)
    return frame


def _merge_fronts(parts: list[pd.DataFrame]) -> pd.DataFrame:
    if not parts:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    combined = pd.concat(parts, ignore_index=True)
    outputs = []
    for _, group in combined.groupby(["model", "context", "ber"], sort=False):
        reliable = group[group.reliable].copy()
        outputs.append(_pareto(reliable))
    return pd.concat(outputs, ignore_index=True) if outputs else combined.iloc[0:0]


def _winner_rows(front: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in front.groupby(["model", "context", "ber"], sort=True):
        if group.empty:
            continue
        tgs = group.sort_values(
            ["tgs_tok_s", "interactivity_per_s", "retry_buffer_bytes"],
            ascending=[False, False, True],
        ).iloc[0].copy()
        tgs["objective"] = "max_tgs"
        rows.append(tgs)
        interactive = group.sort_values(
            ["interactivity_per_s", "tgs_tok_s", "retry_buffer_bytes"],
            ascending=[False, False, True],
        ).iloc[0].copy()
        interactive["objective"] = "max_interactivity"
        rows.append(interactive)
        x = group.interactivity_per_s / group.interactivity_per_s.max()
        y = group.tgs_tok_s / group.tgs_tok_s.max()
        knee = group.loc[(x * y).idxmax()].copy()
        knee["objective"] = "balanced"
        rows.append(knee)
    return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = sorted(glob.glob(args.input_glob))
    if not paths:
        raise FileNotFoundError(args.input_glob)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    optics = OpticalLookup(args.num_gpus)
    reliability = CalibratedReliabilityModel(
        args.calibration_surface, args.operation_scale_surface
    )
    partial_fronts: list[pd.DataFrame] = []
    baseline_fronts: list[pd.DataFrame] = []
    plot_samples: list[pd.DataFrame] = []
    evaluated = 0
    base_candidates = 0
    protection_count = (
        len(args.fec_profiles) * len(args.retry_modes)
        * len(args.retry_buffers)
    )

    for path in paths:
        frame = load_input(path, args.num_gpus, args.topology_families)
        if frame.empty:
            continue
        frame = prepare_candidates(frame, optics)
        plot_hash = pd.Series(
            np.fromiter(
                (int(candidate_id[:8], 16) for candidate_id in frame.candidate_id),
                dtype=np.uint64,
                count=len(frame),
            ),
            index=frame.index,
        )
        base_candidates += len(frame)
        print(f"[co-search] {Path(path).name}: {len(frame):,} base candidates")
        for ber in args.bers:
            baseline = evaluate_configuration(
                frame,
                reliability,
                ber,
                FEC_PROFILES[BASELINE_FEC_PROFILE],
                BASELINE_RETRY_MODE,
                BASELINE_RETRY_BUFFER,
            )
            baseline = baseline[baseline.reliable]
            if not baseline.empty:
                baseline_fronts.append(_pareto(baseline))
                if np.isclose(ber, PLOT_SAMPLE_BER):
                    sampled = baseline[
                        (plot_hash.loc[baseline.index]
                         % FIXED_PLOT_SAMPLE_MODULO) == 0
                    ].copy()
                    sampled["plot_series"] = "fixed"
                    plot_samples.append(sampled)
            ber_parts = []
            protection_index = 0
            for profile_name in args.fec_profiles:
                profile = FEC_PROFILES[profile_name]
                for retry_mode in args.retry_modes:
                    for retry_buffer in args.retry_buffers:
                        expanded = evaluate_configuration(
                            frame,
                            reliability,
                            ber,
                            profile,
                            retry_mode,
                            retry_buffer,
                        )
                        reliable = expanded[expanded.reliable]
                        if not reliable.empty:
                            ber_parts.append(_pareto(reliable))
                            if np.isclose(ber, PLOT_SAMPLE_BER):
                                sample_key = (
                                    plot_hash
                                    + np.uint64(2654435761 * protection_index)
                                )
                                sampled = reliable[
                                    (sample_key.loc[reliable.index]
                                     % JOINT_PLOT_SAMPLE_MODULO) == 0
                                ].copy()
                                sampled["plot_series"] = "joint"
                                plot_samples.append(sampled)
                        evaluated += len(expanded)
                        protection_index += 1
            if ber_parts:
                partial_fronts.append(
                    _merge_fronts(ber_parts)
                )
            print(
                f"[co-search]   BER={ber:.1e}: expanded "
                f"{len(frame) * protection_count:,} candidates"
            )

    front = _merge_fronts(partial_fronts)
    winners = _winner_rows(front)
    baseline_front = _merge_fronts(baseline_fronts)
    baseline_winners = _winner_rows(baseline_front)
    front.to_csv(args.output_dir / "frontier.csv", index=False)
    winners.to_csv(args.output_dir / "winners.csv", index=False)
    baseline_front.to_csv(
        args.output_dir / "fixed_protection_frontier.csv", index=False
    )
    baseline_winners.to_csv(
        args.output_dir / "fixed_protection_winners.csv", index=False
    )
    if plot_samples:
        pd.concat(plot_samples, ignore_index=True).to_csv(
            args.output_dir / "frontier_plot_points.csv", index=False
        )
    pd.DataFrame(
        [{
            "num_gpus": args.num_gpus,
            "input_files": len(paths),
            "ber_points": len(args.bers),
            "fec_profiles": len(args.fec_profiles),
            "retry_modes": len(args.retry_modes),
            "retry_buffers": len(args.retry_buffers),
            "topology_families": "+".join(args.topology_families),
            "reliability_calibration": str(args.calibration_surface),
            "operation_scale_calibration": str(args.operation_scale_surface),
            "calibration_message_bytes": CALIBRATION_MESSAGE_BYTES,
            "base_candidates": base_candidates,
            "expanded_candidates": evaluated,
            "frontier_rows": len(front),
            "fixed_protection_frontier_rows": len(baseline_front),
        }]
    ).to_csv(args.output_dir / "run_summary.csv", index=False)
    print(
        f"[co-search] evaluated {evaluated:,} joint candidates; "
        f"retained {len(front):,} frontier rows"
    )
    return front, winners


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-glob", default=INPUT_GLOB)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--calibration-surface", type=Path, default=CALIBRATION_SURFACE
    )
    parser.add_argument(
        "--operation-scale-surface",
        type=Path,
        default=OPERATION_SCALE_SURFACE,
    )
    parser.add_argument("--num-gpus", type=int, default=1024)
    parser.add_argument(
        "--topology-families",
        nargs="+",
        default=list(ROUTED_OPTICAL_FAMILIES),
    )
    parser.add_argument(
        "--bers", type=float, nargs="+", default=list(DEFAULT_BERS)
    )
    parser.add_argument(
        "--fec-profiles", nargs="+", choices=sorted(FEC_PROFILES),
        default=list(FEC_PROFILES),
    )
    parser.add_argument(
        "--retry-modes", nargs="+", choices=["gobackn", "sack"],
        default=["gobackn", "sack"],
    )
    parser.add_argument(
        "--retry-buffers", type=int, nargs="+",
        default=list(DEFAULT_RETRY_BUFFERS),
        help="Retry-buffer capacities in bytes",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
