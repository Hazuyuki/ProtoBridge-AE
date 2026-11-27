#!/usr/bin/env python3
"""Surrogate-only Case Study II sweep for CPO scale-up fabrics.

The experiment fixes a 1024-GPU superpod and one-million-token workloads.  It
reuses the serving, parallelism, topology, flow-control, and latency-surrogate
models from Case Study I, removes every memory-pool dimension, and sweeps the
CPO endpoint and optical protection space.  Hard link faults are excluded.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import case2_cpo_model as cpo
import optical_reliability_cosearch as reliability_search
import optical_scale_cosearch as scale_search
import run_scale_oe_pdsplit_dse as scale_runner
import serving_roofline as serving_platform
from serving_roofline import INTERACTIVITY_UNIT, TGS_UNIT


REPO = Path(__file__).resolve().parents[1]
PLATFORM_NAME = "gb200"
DEFAULT_OUTPUT_DIR = REPO / "configs/results/case2_cpo_surrogate_gb200"
DEFAULT_PAPER_DIR = REPO / "doc/paper/experiments/case2_cpo_surrogate_gb200"
DEFAULT_FIGURE_DIR = REPO / "doc/paper/figures"
DEFAULT_GPU_COUNT = 1024
CASE1_BASELINE_CHANNELS = 18
CASE1_BASELINE_SERDES_GBPS = 400
MATCHED_INTERACTIVITY_FRACTION = 0.95
DEFAULT_OUTPUT_TOKENS = 1024
DEFAULT_CHANNELS = (32, 64, 128)
DEFAULT_SERDES_GBPS = (200, 400, 800)
DEFAULT_MEDIA = cpo.MEDIA_POLICIES
DEFAULT_MODELS = scale_search.DEFAULT_MODELS
DEFAULT_BERS = reliability_search.DEFAULT_BERS
DEFAULT_BUFFERS_KB = (
    0,
    128,
    256,
    512,
    768,
    1024,
    2048,
    4096,
    8192,
)
RETRY_MODES = ("gobackn", "sack")
MODEL_LABELS = {
    "deepseek-v3": "DeepSeek-V3",
    "glm-5.2": "GLM-5.2",
    "qwen3-235b": "Qwen3-235B",
}
MEDIA_LABELS = {
    "oe_original": r"O/E hybrid (18$\times$400 Gb/s)",
    "cpo_full_optical": "Full-optical CPO",
}
MEDIA_COLORS = {
    "oe_original": "#2F6B9A",
    "cpo_full_optical": "#C74732",
}
CPO_SERDES_COLORS = {
    200: "#D55E00",
    400: "#009E73",
    800: "#7B4AB5",
}
def _zero_cost(*_args, **_kwargs) -> dict[str, float]:
    return {
        "switch_cost": 0.0,
        "link_cost": 0.0,
        "vc_buf_cost": 0.0,
        "voq_buf_cost": 0.0,
        "total": 0.0,
    }


def configure_profile(profile: cpo.CpoHardwareProfile) -> None:
    """Install one isolated hardware profile into the shared serving runner."""
    serving_platform.configure_hardware_profile(PLATFORM_NAME)
    spec_cache: dict[int, dict[str, cpo.CpoSpec]] = {}

    def base_spec(num_gpus: int, spec_id: str) -> cpo.CpoSpec:
        count = int(num_gpus)
        if count not in spec_cache:
            spec_cache[count] = {
                spec.spec_id: spec for spec in cpo.case2_specs(count, profile)
            }
        return spec_cache[count][str(spec_id)]

    scale_search._PHYSICS_CACHE.clear()
    scale_search.case2_specs = lambda n: cpo.case2_specs(n, profile)
    scale_search.cached_compute_physics = cpo.compute_cpo_physics
    scale_search.topo_feasible = cpo.topo_feasible
    scale_search.roofline._base_spec = base_spec
    scale_runner.compute_physics = cpo.compute_cpo_physics
    scale_runner.topo_feasible = cpo.topo_feasible
    # Cost is outside this case study and the CPO sensitivity points do not
    # claim a package- or switch-cost model.
    scale_runner.scale_cost = _zero_cost


def _profile_paths(
    output_dir: Path,
    model: str,
    profile: cpo.CpoHardwareProfile,
) -> dict[str, Path]:
    stem = f"{model}_{profile.key}"
    return {
        "frontier": output_dir / f"frontier_{stem}.csv.gz",
        "family": output_dir / f"family_frontier_{stem}.csv.gz",
        "topology": output_dir / f"topology_{profile.key}.csv",
        "summary": output_dir / f"summary_{stem}.json",
    }


def _prune_obsolete_oe_outputs(*directories: Path) -> None:
    """Remove checkpoints from the former matched-bandwidth O/E sweep."""
    active_key = (
        f"oe_original_{CASE1_BASELINE_CHANNELS}x"
        f"{CASE1_BASELINE_SERDES_GBPS}g"
    )
    for directory in directories:
        for path in directory.glob("*oe_original_*"):
            if active_key not in path.name and path.is_file():
                path.unlink()
        obsolete = directory / "matched_media_results.csv"
        if obsolete.exists():
            obsolete.unlink()


def _add_profile_columns(
    frame: pd.DataFrame,
    profile: cpo.CpoHardwareProfile,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    if frame.empty:
        return frame
    result = frame.copy()
    indexed = metadata.set_index("spec_id")
    result["channels"] = profile.channels
    result["serdes_gbps"] = profile.serdes_gbps
    result["endpoint_bandwidth_gbps"] = profile.endpoint_bandwidth_gbps
    result["media_policy"] = profile.media_policy
    result["product_anchor"] = profile.product_anchor
    for column in (
        "source_spec_id",
        "logical_attachments",
        "logical_link_gbps",
        "surrogate_endpoint_bandwidth_gbytes_per_s",
        "surrogate_logical_link_gbytes_per_s",
        "bisection_bandwidth_gbps",
        "surrogate_bisection_bandwidth_gbytes_per_s",
        "mean_link_latency_ns",
        "optical_link_fraction",
        "logical_link_count",
        "num_racks",
        "num_rows",
        "marvell_engine_equivalents",
        "cpo_endpoint_conversion_ns",
    ):
        result[column] = result.spec_id.map(indexed[column])
    result["timing_source"] = "surrogate-only"
    return result


def evaluate_one_ber(
    prepared: pd.DataFrame,
    profile: cpo.CpoHardwareProfile,
    metadata: pd.DataFrame,
    ber: float,
    retry_buffers: tuple[int, ...],
    decode_steps: int,
    output_tokens: int,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    reliability = reliability_search.ReliabilityModel()
    global_parts: list[pd.DataFrame] = []
    family_parts: dict[str, list[pd.DataFrame]] = defaultdict(list)
    evaluated = 0

    for fec in reliability_search.FEC_PROFILES.values():
        for retry_mode in RETRY_MODES:
            for retry_buffer in retry_buffers:
                result = reliability_search.evaluate_configuration(
                    prepared,
                    reliability,
                    ber,
                    fec,
                    retry_mode,
                    retry_buffer,
                    decode_steps=decode_steps,
                    output_tokens=output_tokens,
                    end_to_end_tgs=True,
                )
                cpo.assert_no_hard_fault(result)
                reliable = result[result.reliable]
                if not reliable.empty:
                    global_parts.append(reliability_search._pareto(reliable))
                    for family, group in reliable.groupby("family", sort=False):
                        family_parts[family].append(
                            reliability_search._pareto(group)
                        )
                evaluated += len(result)

    if global_parts:
        global_front = reliability_search._pareto(
            pd.concat(global_parts, ignore_index=True)
        )
    else:
        global_front = pd.DataFrame()

    family_fronts = []
    for family, parts in family_parts.items():
        combined = pd.concat(parts, ignore_index=True)
        front = reliability_search._pareto(combined)
        front["topology_family"] = family
        family_fronts.append(front)
    family_front = (
        pd.concat(family_fronts, ignore_index=True)
        if family_fronts
        else pd.DataFrame()
    )
    return (
        _add_profile_columns(global_front, profile, metadata),
        _add_profile_columns(family_front, profile, metadata),
        evaluated,
    )


def run_profile_model(
    model: str,
    num_gpus: int,
    profile: cpo.CpoHardwareProfile,
    bers: tuple[float, ...],
    retry_buffers: tuple[int, ...],
    decode_steps: int,
    output_tokens: int,
    output_dir: Path,
    max_specs: int | None,
    force: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    paths = _profile_paths(output_dir, model, profile)
    checkpoint_complete = (
        not force
        and all(paths[key].exists() for key in ("frontier", "family", "summary"))
        and paths["topology"].exists()
    )
    if checkpoint_complete:
        cached_summary = json.loads(paths["summary"].read_text())
        if (
            cached_summary.get("model_version") == cpo.CASE2_MODEL_VERSION
            and cached_summary.get("decode_steps") == decode_steps
            and cached_summary.get("output_tokens") == output_tokens
        ):
            print(f"[case2-cpo] reuse {paths['frontier'].name}", flush=True)
            return (
                pd.read_csv(paths["frontier"]),
                pd.read_csv(paths["family"]),
                pd.read_csv(paths["topology"]),
                cached_summary,
            )
        print(f"[case2-cpo] invalidate stale {paths['frontier'].name}", flush=True)

    started = time.perf_counter()
    configure_profile(profile)
    specs = cpo.case2_specs(num_gpus, profile)
    if max_specs is not None:
        specs = specs[:max_specs]
    topology_metadata = cpo.profile_metadata(specs)
    candidates, generation = scale_search.serving_candidates(
        model,
        num_gpus,
        max_specs=max_specs,
        decode_steps=decode_steps,
    )
    candidates = candidates[
        candidates.spec_id.isin(topology_metadata.spec_id)
    ].copy()
    if candidates.empty:
        raise RuntimeError(f"no candidates for {model}, {profile.key}")

    optics = cpo.CpoOpticalLookup(specs, num_gpus)
    prepared = reliability_search.prepare_candidates(
        candidates,
        optics,
        decode_steps=decode_steps,
    )
    profile_fronts = []
    family_fronts = []
    evaluated = 0
    for ber in bers:
        front, family_front, count = evaluate_one_ber(
            prepared,
            profile,
            topology_metadata,
            ber,
            retry_buffers,
            decode_steps,
            output_tokens,
        )
        if not front.empty:
            profile_fronts.append(front)
        if not family_front.empty:
            family_fronts.append(family_front)
        evaluated += count
        print(
            f"[case2-cpo] {model} {profile.key} BER={ber:.1e}: "
            f"{count:,} evaluations, {len(front):,} frontier rows",
            flush=True,
        )

    combined = (
        pd.concat(profile_fronts, ignore_index=True)
        if profile_fronts
        else pd.DataFrame()
    )
    family_combined = (
        pd.concat(family_fronts, ignore_index=True)
        if family_fronts
        else pd.DataFrame()
    )
    if combined.empty:
        raise RuntimeError(f"no reliable frontier for {model}, {profile.key}")
    cpo.assert_no_hard_fault(combined)

    summary = dict(generation)
    platform = serving_platform.HARDWARE_PROFILES[PLATFORM_NAME]
    summary.update(
        {
            "profile": profile.key,
            "model_version": cpo.CASE2_MODEL_VERSION,
            "hardware_platform": platform.name,
            "peak_dense_bf16_tflops_per_gpu": (
                platform.peak_dense_bf16_tflops
            ),
            "compute_efficiency": platform.compute_efficiency,
            "hbm_gb_per_gpu": platform.hbm_gb,
            "hbm_bandwidth_tbps_per_gpu": (
                platform.hbm_bytes_per_s / 1e12
            ),
            "host_dram_gb_per_gpu_fair_share": (
                platform.host_dram_capacity_gb
            ),
            "host_dram_bandwidth_gbytes_per_s_fair_share": (
                platform.host_dram_bw_gbytes_per_s
            ),
            "channels": profile.channels,
            "serdes_gbps": profile.serdes_gbps,
            "endpoint_bandwidth_gbps": profile.endpoint_bandwidth_gbps,
            "media_policy": profile.media_policy,
            "product_anchor": profile.product_anchor,
            "input_tokens": 1_048_576,
            "output_tokens": output_tokens,
            "decode_steps": decode_steps,
            "topology_templates_after_channel_gate": len(specs),
            "ber_points": len(bers),
            "fec_profiles": len(reliability_search.FEC_PROFILES),
            "retry_modes": len(RETRY_MODES),
            "retry_buffer_points": len(retry_buffers),
            "protection_points_per_ber": (
                len(reliability_search.FEC_PROFILES)
                * len(RETRY_MODES)
                * len(retry_buffers)
            ),
            "expanded_candidates": evaluated,
            "frontier_rows": len(combined),
            "family_frontier_rows": len(family_combined),
            "hard_fault": False,
            "timing_source": "surrogate-only",
            "interactivity_definition": "1/TPOT",
            "tgs_definition": (
                "replicas * batch * (input_tokens + output_tokens) / "
                "(gpus * (ttft + decode_time))"
            ),
            "interactivity_unit": INTERACTIVITY_UNIT,
            "tgs_unit": TGS_UNIT,
            "runtime_s": time.perf_counter() - started,
        }
    )
    combined.to_csv(paths["frontier"], index=False, compression="gzip")
    family_combined.to_csv(paths["family"], index=False, compression="gzip")
    topology_metadata.to_csv(paths["topology"], index=False)
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return combined, family_combined, topology_metadata, summary


def _run_profile_job(payload):
    (
        index,
        model,
        num_gpus,
        profile,
        bers,
        retry_buffers,
        decode_steps,
        output_tokens,
        output_dir,
        max_specs,
        force,
    ) = payload
    return index, run_profile_model(
        model,
        num_gpus,
        profile,
        bers,
        retry_buffers,
        decode_steps,
        output_tokens,
        output_dir,
        max_specs,
        force,
    )


def build_global_frontiers(profile_frontiers: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    global_parts = []
    media_parts = []
    for _, group in profile_frontiers.groupby(["model", "ber"], sort=True):
        global_parts.append(reliability_search._pareto(group[group.reliable]))
    for _, group in profile_frontiers.groupby(
        ["model", "ber", "media_policy"], sort=True
    ):
        media_parts.append(reliability_search._pareto(group[group.reliable]))
    return (
        pd.concat(global_parts, ignore_index=True),
        pd.concat(media_parts, ignore_index=True),
    )


def _baseline_target(group: pd.DataFrame) -> tuple[float, float, float]:
    baseline = group[
        group.media_policy.eq("oe_original")
        & group.channels.eq(CASE1_BASELINE_CHANNELS)
        & group.serdes_gbps.eq(CASE1_BASELINE_SERDES_GBPS)
    ].copy()
    if baseline.empty:
        raise RuntimeError(
            "missing GB200 18x400-Gb/s O/E baseline"
        )
    max_i = baseline.interactivity_per_s.max()
    max_t = baseline.tgs_tok_s.max()
    score = (
        baseline.interactivity_per_s / max(max_i, 1e-30)
        * baseline.tgs_tok_s / max(max_t, 1e-30)
    )
    knee = baseline.loc[score.idxmax()]
    knee_interactivity = float(knee.interactivity_per_s)
    target = MATCHED_INTERACTIVITY_FRACTION * knee_interactivity
    eligible = baseline[baseline.interactivity_per_s >= target * (1.0 - 1e-12)]
    return target, float(eligible.tgs_tok_s.max()), knee_interactivity


def matched_profile_results(profile_frontiers: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, ber), model_group in profile_frontiers.groupby(
        ["model", "ber"], sort=True
    ):
        target, baseline_tgs, knee_interactivity = _baseline_target(model_group)
        profile_keys = ["media_policy", "channels", "serdes_gbps"]
        for values, group in model_group.groupby(profile_keys, sort=True):
            eligible = group[
                group.interactivity_per_s >= target * (1.0 - 1e-12)
            ]
            if eligible.empty:
                rows.append(
                    {
                        "model": model,
                        "ber": ber,
                        "media_policy": values[0],
                        "channels": values[1],
                        "serdes_gbps": values[2],
                        "target_interactivity_per_s": target,
                        "oe_knee_interactivity_per_s": knee_interactivity,
                        "target_fraction_of_oe_knee": (
                            MATCHED_INTERACTIVITY_FRACTION
                        ),
                        "tgs_tok_s": np.nan,
                        "gain_over_case1_oe_pct": np.nan,
                    }
                )
                continue
            best = eligible.sort_values(
                ["tgs_tok_s", "interactivity_per_s"], ascending=False
            ).iloc[0]
            row = best.to_dict()
            row["target_interactivity_per_s"] = target
            row["oe_knee_interactivity_per_s"] = knee_interactivity
            row["target_fraction_of_oe_knee"] = MATCHED_INTERACTIVITY_FRACTION
            row["gain_over_case1_oe_pct"] = 100.0 * (
                float(best.tgs_tok_s) / baseline_tgs - 1.0
            )
            rows.append(row)
    return pd.DataFrame(rows)


def matched_media_results(profile_frontiers: pd.DataFrame) -> pd.DataFrame:
    """Compare O/E and CPO near the O/E interactivity knee."""
    rows = []
    for (model, ber, channels, rate), group in profile_frontiers.groupby(
        ["model", "ber", "channels", "serdes_gbps"], sort=True
    ):
        if channels not in DEFAULT_CHANNELS or rate not in DEFAULT_SERDES_GBPS:
            continue
        oe = group[group.media_policy.eq("oe_original")]
        cpo_rows = group[group.media_policy.eq("cpo_full_optical")]
        if oe.empty or cpo_rows.empty:
            continue
        max_i = float(oe.interactivity_per_s.max())
        max_t = float(oe.tgs_tok_s.max())
        score = (
            oe.interactivity_per_s / max(max_i, 1e-30)
            * oe.tgs_tok_s / max(max_t, 1e-30)
        )
        knee_interactivity = float(oe.loc[score.idxmax()].interactivity_per_s)
        target = MATCHED_INTERACTIVITY_FRACTION * knee_interactivity
        oe_eligible = oe[oe.interactivity_per_s >= target * (1.0 - 1e-12)]
        cpo_eligible = cpo_rows[
            cpo_rows.interactivity_per_s >= target * (1.0 - 1e-12)
        ]
        if oe_eligible.empty:
            raise RuntimeError("relaxed O/E target is absent from its frontier")
        oe_best = oe_eligible.sort_values(
            ["tgs_tok_s", "interactivity_per_s"], ascending=False
        ).iloc[0]
        row = {
            "model": model,
            "ber": ber,
            "channels": int(channels),
            "serdes_gbps": int(rate),
            "target_interactivity_per_s": target,
            "oe_knee_interactivity_per_s": knee_interactivity,
            "target_fraction_of_oe_knee": MATCHED_INTERACTIVITY_FRACTION,
            "oe_tgs_tok_s": float(oe_best.tgs_tok_s),
            "oe_spec_id": oe_best.spec_id,
            "oe_family": oe_best.family,
            "oe_fec_profile": oe_best.fec_profile,
            "oe_retry_mode": oe_best.retry_mode,
            "oe_retry_buffer_kb": int(oe_best.retry_buffer_kb),
            "cpo_feasible_at_target": not cpo_eligible.empty,
            "cpo_max_interactivity_per_s": float(
                cpo_rows.interactivity_per_s.max()
            ),
            "cpo_interactivity_shortfall_pct": 100.0
            * max(0.0, 1.0 - float(cpo_rows.interactivity_per_s.max()) / target),
        }
        if cpo_eligible.empty:
            row.update(
                {
                    "cpo_tgs_tok_s": np.nan,
                    "cpo_vs_oe_tgs_pct": np.nan,
                    "cpo_spec_id": "",
                    "cpo_family": "",
                    "cpo_fec_profile": "",
                    "cpo_retry_mode": "",
                    "cpo_retry_buffer_kb": np.nan,
                }
            )
        else:
            cpo_best = cpo_eligible.sort_values(
                ["tgs_tok_s", "interactivity_per_s"], ascending=False
            ).iloc[0]
            row.update(
                {
                    "cpo_tgs_tok_s": float(cpo_best.tgs_tok_s),
                    "cpo_vs_oe_tgs_pct": 100.0
                    * (
                        float(cpo_best.tgs_tok_s) / float(oe_best.tgs_tok_s)
                        - 1.0
                    ),
                    "cpo_spec_id": cpo_best.spec_id,
                    "cpo_family": cpo_best.family,
                    "cpo_fec_profile": cpo_best.fec_profile,
                    "cpo_retry_mode": cpo_best.retry_mode,
                    "cpo_retry_buffer_kb": int(cpo_best.retry_buffer_kb),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def profile_summary(profile_frontiers: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["model", "ber", "media_policy", "channels", "serdes_gbps"]
    for values, group in profile_frontiers.groupby(keys, sort=True):
        max_tgs = group.sort_values(
            ["tgs_tok_s", "interactivity_per_s"], ascending=False
        ).iloc[0]
        max_interactivity = group.sort_values(
            ["interactivity_per_s", "tgs_tok_s"], ascending=False
        ).iloc[0]
        rows.append(
            {
                **dict(zip(keys, values)),
                "frontier_rows": len(group),
                "max_tgs_tok_s": max_tgs.tgs_tok_s,
                "interactivity_at_max_tgs_per_s": max_tgs.interactivity_per_s,
                "max_tgs_family": max_tgs.family,
                "max_tgs_spec_id": max_tgs.spec_id,
                "max_tgs_fec": max_tgs.fec_profile,
                "max_tgs_retry": max_tgs.retry_mode,
                "max_tgs_retry_buffer_kb": max_tgs.retry_buffer_kb,
                "max_interactivity_per_s": max_interactivity.interactivity_per_s,
                "tgs_at_max_interactivity_tok_s": max_interactivity.tgs_tok_s,
                "max_interactivity_family": max_interactivity.family,
                "max_interactivity_fec": max_interactivity.fec_profile,
                "max_interactivity_retry": max_interactivity.retry_mode,
                "max_interactivity_retry_buffer_kb": (
                    max_interactivity.retry_buffer_kb
                ),
            }
        )
    return pd.DataFrame(rows)


def best_media_by_ber(matched: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, group in matched.groupby(["model", "ber", "media_policy"], sort=True):
        finite = group.dropna(subset=["tgs_tok_s"])
        if finite.empty:
            continue
        rows.append(
            finite.sort_values(
                ["tgs_tok_s", "interactivity_per_s"], ascending=False
            ).iloc[0]
        )
    return pd.DataFrame(rows).reset_index(drop=True)


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 7.4,
            "axes.labelsize": 7.7,
            "axes.titlesize": 8.2,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def remove_deprecated_pareto_figures(figure_dir: Path) -> None:
    """Remove the retired Case Study II Pareto panels from paper artifacts."""
    for path in figure_dir.glob("fig-case2-cpo-frontier-*"):
        path.unlink()
    shutil.rmtree(figure_dir / "case2_cpo_profile_paretos", ignore_errors=True)


def plot_hardware_sweep(matched: pd.DataFrame, figure_dir: Path) -> None:
    _style()
    low_ber = float(matched.ber.min())
    high_ber = float(matched.ber.max())
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.45), constrained_layout=False)
    cpo_rows = matched[matched.media_policy.eq("cpo_full_optical")]
    finite = cpo_rows.gain_over_case1_oe_pct
    vmax = max(1.0, float(np.nanmax(finite)))
    vmin = min(0.0, float(np.nanmin(finite)))
    image = None
    for row_index, ber in enumerate((low_ber, high_ber)):
        for column_index, model in enumerate(DEFAULT_MODELS):
            axis = axes[row_index, column_index]
            subset = matched[
                matched.model.eq(model)
                & matched.media_policy.eq("cpo_full_optical")
                & np.isclose(matched.ber, ber)
            ]
            matrix = np.full((len(DEFAULT_CHANNELS), len(DEFAULT_SERDES_GBPS)), np.nan)
            for item in subset.itertuples(index=False):
                if item.channels in DEFAULT_CHANNELS and item.serdes_gbps in DEFAULT_SERDES_GBPS:
                    r = DEFAULT_CHANNELS.index(int(item.channels))
                    c = DEFAULT_SERDES_GBPS.index(int(item.serdes_gbps))
                    matrix[r, c] = item.gain_over_case1_oe_pct
            image = axis.imshow(
                matrix,
                origin="lower",
                aspect="auto",
                cmap="RdYlBu_r",
                vmin=vmin,
                vmax=vmax,
            )
            for r in range(matrix.shape[0]):
                for c in range(matrix.shape[1]):
                    label = "--" if not np.isfinite(matrix[r, c]) else f"{matrix[r, c]:+.1f}%"
                    axis.text(c, r, label, ha="center", va="center", fontsize=5.8)
            axis.set_xticks(range(len(DEFAULT_SERDES_GBPS)), DEFAULT_SERDES_GBPS)
            axis.set_yticks(range(len(DEFAULT_CHANNELS)), DEFAULT_CHANNELS)
            if row_index == 0:
                axis.set_title(MODEL_LABELS[model])
            if row_index == 1:
                axis.set_xlabel("SerDes rate (Gb/s)")
            if column_index == 0:
                axis.set_ylabel(f"CPO, BER={_fmt_ber(ber)}\nChannels")
    if image is not None:
        colorbar = fig.colorbar(image, ax=axes, fraction=0.018, pad=0.015)
        colorbar.set_label(
            "TGS change from "
            f"{CASE1_BASELINE_CHANNELS} x "
            f"{CASE1_BASELINE_SERDES_GBPS}-Gb/s O/E baseline"
        )
    fig.subplots_adjust(left=0.12, right=0.90, bottom=0.13, top=0.94, hspace=0.32, wspace=0.26)
    for suffix in ("pdf", "png"):
        fig.savefig(
            figure_dir / f"fig-case2-cpo-hardware-sweep.{suffix}",
            dpi=300,
        )
    plt.close(fig)


def plot_ber_sensitivity(best_media: pd.DataFrame, figure_dir: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.15))
    for axis, model in zip(axes, DEFAULT_MODELS):
        model_rows = best_media[best_media.model.eq(model)]
        for media in DEFAULT_MEDIA:
            selected = model_rows[model_rows.media_policy.eq(media)].sort_values(
                "ber"
            )
            axis.plot(
                selected.ber,
                selected.gain_over_case1_oe_pct,
                color=MEDIA_COLORS[media],
                marker="o",
                markersize=2.5,
                linewidth=1.0,
                label=MEDIA_LABELS[media],
            )
            if media == "cpo_full_optical":
                previous = None
                annotation_index = 0
                for item in selected.itertuples(index=False):
                    if item.fec_profile == previous:
                        continue
                    label = "off" if item.fec_profile == "off" else item.fec_profile.upper()
                    is_last = item.ber >= selected.ber.max()
                    vertical_offset = -10 if is_last else 4 + 7 * (annotation_index % 2)
                    axis.annotate(
                        label,
                        (item.ber, item.gain_over_case1_oe_pct),
                        xytext=(
                            -3 if is_last else 2,
                            vertical_offset,
                        ),
                        textcoords="offset points",
                        fontsize=5.2,
                        color=MEDIA_COLORS[media],
                        ha="right" if is_last else "left",
                    )
                    previous = item.fec_profile
                    annotation_index += 1
        axis.set_xscale("log")
        axis.axhline(0.0, color="#555555", linewidth=0.6, linestyle="--")
        axis.set_title(MODEL_LABELS[model])
        axis.set_xlabel("Pre-FEC BER")
        axis.grid(True, alpha=0.22, linewidth=0.5)
    axes[0].set_ylabel("TGS change from O/E baseline (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
    )
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.22, top=0.76, wspace=0.30)
    for suffix in ("pdf", "png"):
        fig.savefig(
            figure_dir / f"fig-case2-cpo-ber-sensitivity.{suffix}",
            dpi=300,
        )
    plt.close(fig)


def _fmt_ber(value: float) -> str:
    return f"{value:.1e}".replace(".0e", "e")


def _fmt_ber_math(value: float) -> str:
    exponent = int(np.floor(np.log10(value)))
    coefficient = value / 10**exponent
    if np.isclose(coefficient, 1.0):
        return rf"$10^{{{exponent}}}$"
    return rf"${coefficient:g}\times10^{{{exponent}}}$"


def write_report(
    output_dir: Path,
    paper_dir: Path,
    run_summary: pd.DataFrame,
    matched: pd.DataFrame,
    profile_frontiers: pd.DataFrame,
    global_frontiers: pd.DataFrame,
) -> None:
    high_ber = float(matched.ber.max())
    high_rows = matched[np.isclose(matched.ber, high_ber)]
    low_ber = float(matched.ber.min())
    low_rows = matched[np.isclose(matched.ber, low_ber)]
    highlights = []
    for model in sorted(high_rows.model.unique()):
        high_cpo = high_rows[
            high_rows.model.eq(model)
            & high_rows.media_policy.eq("cpo_full_optical")
        ].dropna(subset=["gain_over_case1_oe_pct"])
        low_cpo = low_rows[
            low_rows.model.eq(model)
            & low_rows.media_policy.eq("cpo_full_optical")
        ].dropna(subset=["gain_over_case1_oe_pct"])
        if low_cpo.empty:
            continue
        low_best = low_cpo.sort_values("gain_over_case1_oe_pct").iloc[-1]
        statement = (
            f"- {MODEL_LABELS[model]}: the best CPO profile changes TGS by "
            f"{low_best.gain_over_case1_oe_pct:+.2f}% at BER {_fmt_ber(low_ber)}. "
        )
        if high_cpo.empty:
            statement += (
                f"At BER {_fmt_ber(high_ber)}, no CPO profile reaches "
                f"{100 * MATCHED_INTERACTIVITY_FRACTION:.0f}% of the O/E "
                "baseline's interactivity knee."
            )
        else:
            high_best = high_cpo.sort_values("gain_over_case1_oe_pct").iloc[-1]
            statement += (
                f"At BER {_fmt_ber(high_ber)}, the best profile changes TGS by "
                f"{high_best.gain_over_case1_oe_pct:+.2f}% and uses "
                f"{int(high_best.channels)} x {int(high_best.serdes_gbps)} Gb/s, "
                f"{high_best.family}, and {high_best.fec_profile}/"
                f"{high_best.retry_mode}/{int(high_best.retry_buffer_kb)} KiB."
            )
        highlights.append(statement)

    low_global_media = sorted(
        global_frontiers[np.isclose(global_frontiers.ber, low_ber)]
        .media_policy.unique()
    )
    high_global_media = sorted(
        global_frontiers[np.isclose(global_frontiers.ber, high_ber)]
        .media_policy.unique()
    )
    bandwidth_sensitivity = []
    for model in sorted(profile_frontiers.model.unique()):
        low_profile = profile_frontiers[
            profile_frontiers.model.eq(model)
            & profile_frontiers.media_policy.eq("cpo_full_optical")
            & np.isclose(profile_frontiers.ber, low_ber)
            & profile_frontiers.channels.eq(min(DEFAULT_CHANNELS))
            & profile_frontiers.serdes_gbps.eq(min(DEFAULT_SERDES_GBPS))
        ]
        high_profile = profile_frontiers[
            profile_frontiers.model.eq(model)
            & profile_frontiers.media_policy.eq("cpo_full_optical")
            & np.isclose(profile_frontiers.ber, low_ber)
            & profile_frontiers.channels.eq(max(DEFAULT_CHANNELS))
            & profile_frontiers.serdes_gbps.eq(max(DEFAULT_SERDES_GBPS))
        ]
        if low_profile.empty or high_profile.empty:
            continue
        interactivity_gain = (
            high_profile.interactivity_per_s.max()
            / low_profile.interactivity_per_s.max()
            - 1.0
        ) * 100.0
        tgs_gain = (
            high_profile.tgs_tok_s.max() / low_profile.tgs_tok_s.max() - 1.0
        ) * 100.0
        bandwidth_sensitivity.append(
            f"- {MODEL_LABELS[model]}: moving from "
            f"{min(DEFAULT_CHANNELS)} x {min(DEFAULT_SERDES_GBPS)} Gb/s to "
            f"{max(DEFAULT_CHANNELS)} x {max(DEFAULT_SERDES_GBPS)} Gb/s "
            f"increases maximum interactivity by {interactivity_gain:.2f}% "
            f"and maximum TGS by {tgs_gain:.2f}%."
        )

    lines = [
        "# Case Study II: GB200 CPO Surrogate Sweep",
        "",
        "## Executed scope",
        "",
        "This run fixes 1,024 GB200 GPUs and one-million-token workloads. It "
        "reuses the Case Study I parallelism, topology, flow-control, and "
        "surrogate models, while removing every memory-pool dimension. The "
        "new dimensions are endpoint channel count, SerDes rate, media policy, "
        "pre-FEC BER, FEC profile, link-level retransmission strategy, and "
        "retransmission-buffer capacity.",
        "",
        "- GPU platform: 2.5-PFLOP/s dense BF16 peak, 55% modeled compute "
        "efficiency, 186 GB HBM3e, and 8 TB/s HBM bandwidth per GPU.",
        "- Grace-memory fair share: 240 GB and 256 GB/s per GPU; the "
        "2-us access latency remains an experiment assumption.",
        f"- O/E hybrid: the GPU electrical interface remains fixed at "
        f"{CASE1_BASELINE_CHANNELS} channels per GPU and "
        f"{CASE1_BASELINE_SERDES_GBPS} Gb/s per direction per channel, or "
        f"{CASE1_BASELINE_CHANNELS * CASE1_BASELINE_SERDES_GBPS / 1000:g} "
        "Tb/s one way.",
        "- Full-optical CPO: 32, 64, or 128 channels per GPU.",
        "- SerDes rate per channel: 200, 400, 800 Gb/s.",
        "- CPO endpoint bandwidth: 6.4 to 102.4 Tb/s.",
        "- Input length: 1,048,576 tokens.",
        f"- Output length: {int(run_summary.output_tokens.iloc[0]):,} tokens "
        f"({int(run_summary.decode_steps.iloc[0]):,} decode steps).",
        "- BER values: " + ", ".join(f"`{_fmt_ber(v)}`" for v in sorted(matched.ber.unique())) + ".",
        "- Protection: four FEC profiles, Go-Back-N and Selective "
        "Acknowledgment retransmission, and 0 KiB to 8 MiB of retransmission "
        "capacity.",
        "- Hard link faults: disabled.",
        "- Timing source: analytical surrogate only; no ns-3 result enters "
        "this sweep.",
        f"- End-to-end TGS unit: {TGS_UNIT}; the numerator includes input and "
        "output tokens, and elapsed time includes TTFT and decode.",
        f"- Interactivity: 1/TPOT, reported in {INTERACTIVITY_UNIT}.",
        f"- Matched comparison target: "
        f"{100 * MATCHED_INTERACTIVITY_FRACTION:.0f}% of the original O/E "
        "interactivity knee.",
        "",
        "## Media timing",
        "",
        "The O/E hybrid retains an NVLink 5 GPU interface and uses optical "
        "links only where physical reach requires them. Its 7.2-Tb/s one-way "
        "GPU endpoint does not scale with the optical link profiles. The "
        "full-optical profile uses optical links for every modeled fabric "
        "edge. Its fixed CPO "
        "conversion delay is 10 ns at each endpoint, or 20 ns per complete "
        "link, before fiber propagation and FEC delay.",
        "",
        "## Parameter status",
        "",
        "Marvell's 6.4-Tb/s CPO engine anchors only the 32-channel, 200-Gb/s "
        "point. The 64- and 128-channel profiles represent two and four such "
        "engine equivalents. The 400- and 800-Gb/s per-channel points are "
        "forward-looking sensitivities rather than published Marvell products. "
        "Marvell does not publish a 10-ns latency for this engine; the experiment "
        "uses Ayar Labs' preliminary 10-ns-per-chiplet value as a latency proxy.",
        "",
        "The sweep assumes that package I/O, switch bandwidth, and optical "
        "interfaces scale with the selected CPO endpoint rate. It does not "
        "model their area, power, thermal, or cost feasibility.",
        "",
        "## Search accounting",
        "",
        f"- Serving candidates before protection expansion: {int(run_summary.serving_candidates.sum()):,}.",
        f"- Surrogate evaluations after protection expansion: {int(run_summary.expanded_candidates.sum()):,}.",
        f"- Retained per-profile frontier rows: {len(profile_frontiers):,}.",
        f"- Summed checkpoint runtime: {run_summary.runtime_s.sum() / 60.0:.1f} minutes.",
        "",
        "## CPO comparison with the original O/E baseline",
        "",
        "For each LLM, the interactivity target is "
        f"{100 * MATCHED_INTERACTIVITY_FRACTION:.0f}% of the knee of the "
        f"{CASE1_BASELINE_CHANNELS} x "
        f"{CASE1_BASELINE_SERDES_GBPS}-Gb/s O/E-hybrid frontier. Every CPO "
        "profile is then "
        "compared at or above that target.",
        "",
        *highlights,
        "",
        "## Cross-media findings",
        "",
        "- The low-BER global frontiers contain only "
        + ", ".join(MEDIA_LABELS[value] for value in low_global_media)
        + "; the high-BER global frontiers contain only "
        + ", ".join(MEDIA_LABELS[value] for value in high_global_media)
        + ".",
        *bandwidth_sensitivity,
        "- Profiles with the same channel-count x SerDes-rate product can "
        "overlap. The timing model assigns them the same aggregate endpoint "
        "bandwidth; channel count separately changes only which topology "
        "attachments are feasible.",
        "",
        "## Interpretation boundary",
        "",
        "These results screen architectural sensitivities. The 32 x 200-Gb/s "
        "hardware organization is product-anchored, but its 10-ns endpoint "
        "delay is still an assumption. All higher channel/rate combinations "
        "need package, switch, and packet-level validation before the paper "
        "uses them as quantitative design claims.",
    ]
    text = "\n".join(lines) + "\n"
    (output_dir / "REPORT.md").write_text(text)
    (paper_dir / "REPORT.md").write_text(text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-gpus", type=int, default=DEFAULT_GPU_COUNT)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--channels", type=int, nargs="+", default=list(DEFAULT_CHANNELS))
    parser.add_argument(
        "--serdes-gbps", type=int, nargs="+", default=list(DEFAULT_SERDES_GBPS)
    )
    parser.add_argument("--media", nargs="+", choices=DEFAULT_MEDIA, default=list(DEFAULT_MEDIA))
    parser.add_argument("--bers", type=float, nargs="+", default=list(DEFAULT_BERS))
    parser.add_argument(
        "--retry-buffers-kb", type=int, nargs="+", default=list(DEFAULT_BUFFERS_KB)
    )
    parser.add_argument(
        "--output-tokens",
        type=int,
        default=DEFAULT_OUTPUT_TOKENS,
        help="Total generated tokens, including the first token.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--paper-dir", type=Path, default=DEFAULT_PAPER_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--max-specs", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--checkpoint-only",
        action="store_true",
        help="Write per-profile checkpoints and skip cross-profile aggregation",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for directory in (args.output_dir, args.paper_dir, args.figure_dir):
        directory.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        if model not in DEFAULT_MODELS:
            raise ValueError(f"unsupported model {model}")
    if args.output_tokens < 2:
        raise ValueError("output_tokens must be at least 2")
    decode_steps = args.output_tokens - 1

    profiles = []
    if "oe_original" in args.media:
        profiles.append(
            cpo.CpoHardwareProfile(
                CASE1_BASELINE_CHANNELS,
                CASE1_BASELINE_SERDES_GBPS,
                "oe_original",
            )
        )
    if "cpo_full_optical" in args.media:
        profiles.extend(
            cpo.CpoHardwareProfile(channels, rate, "cpo_full_optical")
            for channels in args.channels
            for rate in args.serdes_gbps
        )
    full_default_grid = (
        set(args.models) == set(DEFAULT_MODELS)
        and set(args.channels) == set(DEFAULT_CHANNELS)
        and set(args.serdes_gbps) == set(DEFAULT_SERDES_GBPS)
        and set(args.media) == set(DEFAULT_MEDIA)
    )
    if full_default_grid:
        _prune_obsolete_oe_outputs(args.output_dir, args.paper_dir)
    retry_buffers = tuple(value * 1024 for value in args.retry_buffers_kb)
    jobs = []
    for profile in profiles:
        for model in args.models:
            jobs.append(
                (
                    len(jobs),
                    model,
                    args.num_gpus,
                    profile,
                    tuple(args.bers),
                    retry_buffers,
                    decode_steps,
                    args.output_tokens,
                    args.output_dir,
                    args.max_specs,
                    args.force,
                )
            )

    completed = {}
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(_run_profile_job, job): job[0] for job in jobs}
            for future in as_completed(futures):
                index, result = future.result()
                completed[index] = result
    else:
        for job in jobs:
            index, result = _run_profile_job(job)
            completed[index] = result

    profile_fronts = []
    family_fronts = []
    topology_rows = []
    summaries = []
    for index in range(len(jobs)):
        front, family, topology, summary = completed[index]
        profile_fronts.append(front)
        family_fronts.append(family)
        topology_rows.append(topology)
        summaries.append(summary)

    if args.checkpoint_only:
        print(
            f"[case2-cpo] completed {len(summaries)} profile checkpoints",
            flush=True,
        )
        return

    profile_frame = pd.concat(profile_fronts, ignore_index=True)
    family_frame = pd.concat(family_fronts, ignore_index=True)
    topology_frame = pd.concat(topology_rows, ignore_index=True).drop_duplicates(
        ["spec_id"]
    )
    summary_frame = pd.DataFrame(summaries)
    for frame in (profile_frame, family_frame, topology_frame, summary_frame):
        if {"media_policy", "channels", "serdes_gbps"}.issubset(frame.columns):
            frame["product_anchor"] = (
                frame.media_policy.eq("cpo_full_optical")
                & frame.channels.eq(32)
                & frame.serdes_gbps.eq(200)
            )
    global_frame, media_frame = build_global_frontiers(profile_frame)
    matched = matched_profile_results(profile_frame)
    best_media = best_media_by_ber(matched)
    summary = profile_summary(profile_frame)

    outputs = {
        "profile_frontiers.csv.gz": profile_frame,
        "family_frontiers.csv.gz": family_frame,
        "global_frontiers.csv": global_frame,
        "media_frontiers.csv": media_frame,
        "matched_profile_results.csv": matched,
        "best_media_by_ber.csv": best_media,
        "profile_summary.csv": summary,
        "topology_profiles.csv": topology_frame,
        "run_summary.csv": summary_frame,
    }
    for filename, frame in outputs.items():
        compression = "gzip" if filename.endswith(".gz") else None
        frame.to_csv(args.output_dir / filename, index=False, compression=compression)
        frame.to_csv(args.paper_dir / filename, index=False, compression=compression)

    # Plot helpers use the complete default grids. Smoke tests intentionally
    # skip figures whose axes would otherwise imply unevaluated points.
    if full_default_grid:
        remove_deprecated_pareto_figures(args.figure_dir)
        plot_hardware_sweep(matched, args.figure_dir)
        plot_ber_sensitivity(best_media, args.figure_dir)
    write_report(
        args.output_dir,
        args.paper_dir,
        summary_frame,
        matched,
        profile_frame,
        global_frame,
    )
    print(
        f"[case2-cpo] wrote {len(profile_frame):,} profile-frontier rows "
        f"to {args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
