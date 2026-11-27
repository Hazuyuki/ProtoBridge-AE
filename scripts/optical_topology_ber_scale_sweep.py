#!/usr/bin/env python3
"""Surrogate-only topology sensitivity across optical BER and GPU scale.

The study keeps topology families separate.  At each GPU count and pre-FEC
BER, it searches serving configurations and the complete FEC/retransmission/
buffer space, then retains a Pareto frontier for every topology family.  A
family enters the sweep only after its physical placement requires at least
one optical link.  This script neither consumes nor launches ns-3 runs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

import optical_reliability_cosearch as reliability_search
import optical_scale_cosearch as scale_search
from optical_route_exposure import route_exposure
from scale_placement import (
    CONV_NS,
    PROP_NS_PER_M,
    TIER_DISTANCE_M,
    family_link_tiers,
    placement_for,
    resolve_medium,
)
from topo_grammar import parametric_specs
from failure_aware_routing import prepare_failure_candidates


REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = (
    REPO / "configs/results/optical_topology_ber_scale_surrogate"
)
DEFAULT_FAILURE_OUTPUT_DIR = (
    REPO / "configs/results/optical_link_failure_scale_surrogate"
)
DEFAULT_FAILURE_CALIBRATION = (
    REPO
    / "configs/results/optical_link_failure_ns3/failure_surrogate_calibration.json"
)
DEFAULT_SCALES = (512, 1024, 2048, 4096, 8192)
ONSET_SCAN_SCALES = (128, 256, 512, 1024, 2048, 4096, 8192)
DEFAULT_MODELS = scale_search.DEFAULT_MODELS
DEFAULT_BERS = reliability_search.DEFAULT_BERS
RETRY_BUFFERS = (0, *reliability_search.DEFAULT_RETRY_BUFFERS)
RETRY_MODES = ("gobackn", "sack")
FAMILIES = (
    "hypercube",
    "railfattree",
    "fattree",
    "leafspine",
    "3levelhier",
    "dragonflyplus",
)
FAMILY_LABELS = {
    "hypercube": "Hypercube",
    "railfattree": "Rail-optimized fat tree",
    "fattree": "Fat tree",
    "leafspine": "Leaf-spine",
    "3levelhier": "3-level hierarchy",
    "dragonflyplus": "Dragonfly+",
}
FAMILY_COLORS = {
    "hypercube": "#2F6B9A",
    "railfattree": "#C74732",
    "fattree": "#438A68",
    "leafspine": "#D28B2C",
    "3levelhier": "#6B5B95",
    "dragonflyplus": "#6B7280",
}
MODEL_LABELS = {
    "deepseek-v3": "DeepSeek-V3",
    "glm-5.2": "GLM-5.2",
    "qwen3-235b": "Qwen3-235B",
}
TOPOLOGY_TIE_RTOL = 1e-9


def format_ber(ber: float) -> str:
    """Keep nearby BER sweep points distinct in tables and plots."""
    return f"{ber:.1e}".replace(".0e", "e")


@dataclass(frozen=True)
class LinkInventory:
    spec_id: str
    family: str
    num_gpus: int
    total_links: int
    copper_links: int
    aec_links: int
    optical_links: int
    optical_fraction: float
    mean_link_latency_ns: float
    num_racks: int
    num_rows: int
    tier_counts_json: str


def _upper_tier(num_rows: int) -> str:
    return "inter_row" if num_rows > 1 else "inter_rack"


def _hypercube_tiers(spec, placement) -> Counter:
    tiers: Counter = Counter()
    dimensions = spec.hypercube_dims or int(math.log2(spec.N))
    for source in range(spec.N):
        for dimension in range(dimensions):
            destination = source ^ (1 << dimension)
            if source < destination:
                _, tier = placement.link_distance(source, destination)
                tiers[tier] += 1
    return tiers


def _fattree_tiers(spec, placement) -> Counter:
    radix = spec.radix or 8
    leaf = math.ceil(spec.N / radix)
    spine = radix
    return Counter(
        {
            "intra_rack": spec.N,
            _upper_tier(placement.num_rows): leaf * spine,
        }
    )


def _leafspine_tiers(spec, placement) -> Counter:
    leaf = spec.num_leaf or 8
    spine = spec.num_spine or 8
    links_per_gpu = spec.links_per_gpu or 8
    return Counter(
        {
            "intra_rack": spec.N * links_per_gpu,
            _upper_tier(placement.num_rows): leaf * spine,
        }
    )


def _three_level_tiers(spec, placement) -> Counter:
    leaf = spec.num_leaf or 8
    mid = spec.num_mid or 4
    spine = spec.num_spine or 8
    links_per_gpu = spec.links_per_gpu or 8
    tiers = Counter({"intra_rack": spec.N * links_per_gpu})
    tiers["inter_rack"] += leaf * mid
    tiers[_upper_tier(placement.num_rows)] += mid * spine
    return tiers


def _dragonfly_tiers(spec, placement) -> Counter:
    groups = spec.num_leaf or 8
    routers = spec.dfly_routers_per_group or 1
    links_per_gpu = spec.links_per_gpu or 8
    tiers = Counter({"intra_rack": spec.N * links_per_gpu})
    tiers["inter_rack"] += groups * routers * (routers - 1) // 2
    tiers[_upper_tier(placement.num_rows)] += groups * (groups - 1) // 2
    return tiers


def physical_link_inventory(spec) -> LinkInventory:
    """Count physical links using the corresponding ns-3 topology builder."""
    placement = placement_for(spec)
    if spec.family == "hypercube":
        tiers = _hypercube_tiers(spec, placement)
    elif spec.family == "railfattree":
        tiers = family_link_tiers(spec, placement)
    elif spec.family == "fattree":
        tiers = _fattree_tiers(spec, placement)
    elif spec.family == "leafspine":
        tiers = _leafspine_tiers(spec, placement)
    elif spec.family == "3levelhier":
        tiers = _three_level_tiers(spec, placement)
    elif spec.family == "dragonflyplus":
        tiers = _dragonfly_tiers(spec, placement)
    else:
        raise ValueError(f"unsupported topology family {spec.family}")

    by_medium: Counter = Counter()
    weighted_latency = 0.0
    for tier, count in tiers.items():
        if count <= 0:
            continue
        medium = resolve_medium(tier, "reach_gated", TIER_DISTANCE_M[tier])
        by_medium[medium] += count
        weighted_latency += count * (
            TIER_DISTANCE_M[tier] * PROP_NS_PER_M[medium] + CONV_NS[medium]
        )
    total = int(sum(by_medium.values()))
    optical = int(by_medium.get("optical", 0))
    return LinkInventory(
        spec_id=str(spec.spec_id),
        family=str(spec.family),
        num_gpus=int(spec.N),
        total_links=total,
        copper_links=int(by_medium.get("copper", 0)),
        aec_links=int(by_medium.get("aec", 0)),
        optical_links=optical,
        optical_fraction=optical / total if total else 0.0,
        mean_link_latency_ns=weighted_latency / total if total else 0.0,
        num_racks=int(placement.num_racks),
        num_rows=int(placement.num_rows),
        tier_counts_json=json.dumps(dict(sorted(tiers.items())), sort_keys=True),
    )


class RouteAwareOpticalLookup(reliability_search.OpticalLookup):
    """Route-aware lookup retained as the scale-study public name."""


def inventories_for_scale(num_gpus: int) -> pd.DataFrame:
    rows = []
    for spec in scale_search.case2_specs(num_gpus):
        rows.append(asdict(physical_link_inventory(spec)))
    return pd.DataFrame(rows)


def optical_onsets() -> pd.DataFrame:
    rows = []
    for family in FAMILIES:
        first = None
        for num_gpus in ONSET_SCAN_SCALES:
            inventories = inventories_for_scale(num_gpus)
            family_rows = inventories[inventories.family.eq(family)]
            if not family_rows.empty and family_rows.optical_links.gt(0).any():
                first = num_gpus
                break
        rows.append({"family": family, "first_optical_gpu_count": first})
    return pd.DataFrame(rows)


def build_route_exposure_frame(inventory: pd.DataFrame) -> pd.DataFrame:
    """Evaluate full-scale route exposure independently of installed count."""
    rows = []
    for num_gpus, scale_rows in inventory.groupby("num_gpus", sort=True):
        specs = {spec.spec_id: spec for spec in parametric_specs(int(num_gpus))}
        for item in scale_rows.itertuples(index=False):
            spec = specs[item.spec_id]
            for pattern in ("ring", "tree", "alltoall", "pd"):
                if pattern == "pd":
                    exposure = route_exposure(
                        spec,
                        pattern,
                        prefill_ranks=spec.N // 2,
                        decode_ranks=spec.N // 2,
                    )
                else:
                    exposure = route_exposure(spec, pattern)
                rows.append(
                    {
                        "num_gpus": int(num_gpus),
                        "spec_id": item.spec_id,
                        "family": item.family,
                        "pattern": pattern,
                        "transfer_fraction": exposure.transfer_fraction,
                        "optical_hops": exposure.optical_hops,
                        "work_fraction": exposure.work_fraction,
                        "mean_total_hops": exposure.mean_total_hops,
                        "sampled_transfers": exposure.sampled_transfers,
                    }
                )
    return pd.DataFrame(rows)


def _family_frontiers(parts: dict[str, list[pd.DataFrame]]) -> pd.DataFrame:
    fronts = []
    for family, family_parts in parts.items():
        if not family_parts:
            continue
        combined = pd.concat(family_parts, ignore_index=True)
        reliable = combined[combined.reliable]
        if reliable.empty:
            continue
        front = reliability_search._pareto(reliable).copy()
        front["topology_family"] = family
        fronts.append(front)
    return pd.concat(fronts, ignore_index=True) if fronts else pd.DataFrame()


def evaluate_one_ber(
    prepared: pd.DataFrame,
    inventory: pd.DataFrame,
    ber: float,
) -> tuple[pd.DataFrame, int]:
    reliability = reliability_search.ReliabilityModel()
    by_family: dict[str, list[pd.DataFrame]] = defaultdict(list)
    evaluated = 0
    metadata = inventory.set_index("spec_id")

    for profile_name, profile in reliability_search.FEC_PROFILES.items():
        for retry_mode in RETRY_MODES:
            for retry_buffer in RETRY_BUFFERS:
                result = reliability_search.evaluate_configuration(
                    prepared,
                    reliability,
                    ber,
                    profile,
                    retry_mode,
                    retry_buffer,
                )
                result["physical_total_links"] = result.spec_id.map(
                    metadata.total_links
                )
                result["physical_optical_links"] = result.spec_id.map(
                    metadata.optical_links
                )
                result["physical_optical_fraction"] = result.spec_id.map(
                    metadata.optical_fraction
                )
                for family, group in result[result.reliable].groupby(
                    "family", sort=False
                ):
                    by_family[family].append(reliability_search._pareto(group))
                evaluated += len(result)
    return _family_frontiers(by_family), evaluated


def summarize_frontiers(frontiers: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["model", "context", "N", "ber", "family"]
    for values, group in frontiers.groupby(keys, sort=True):
        model, context, num_gpus, ber, family = values
        max_tgs = group.sort_values(
            ["tgs_tok_s", "interactivity_per_s"], ascending=False
        ).iloc[0]
        max_interactivity = group.sort_values(
            ["interactivity_per_s", "tgs_tok_s"], ascending=False
        ).iloc[0]
        rows.append(
            {
                "model": model,
                "context": context,
                "N": num_gpus,
                "ber": ber,
                "family": family,
                "frontier_rows": len(group),
                "max_tgs_tok_s": max_tgs.tgs_tok_s,
                "interactivity_at_max_tgs_per_s": max_tgs.interactivity_per_s,
                "max_tgs_spec_id": max_tgs.spec_id,
                "max_tgs_fec_profile": max_tgs.fec_profile,
                "max_tgs_retry_mode": max_tgs.retry_mode,
                "max_tgs_retry_buffer_kb": max_tgs.retry_buffer_kb,
                "max_tgs_physical_optical_links": (
                    max_tgs.physical_optical_links
                ),
                "max_tgs_physical_optical_fraction": (
                    max_tgs.physical_optical_fraction
                ),
                "max_tgs_route_optical_fraction_full": (
                    max_tgs.optical_fraction_full
                ),
                "max_tgs_route_optical_fraction_prefill": (
                    max_tgs.optical_fraction_prefill
                ),
                "max_tgs_route_optical_fraction_decode": (
                    max_tgs.optical_fraction_decode
                ),
                "max_tgs_route_optical_work_full": (
                    max_tgs.optical_work_fraction_full
                ),
                "max_tgs_route_optical_work_prefill": (
                    max_tgs.optical_work_fraction_prefill
                ),
                "max_tgs_route_optical_work_decode": (
                    max_tgs.optical_work_fraction_decode
                ),
                "max_interactivity_per_s": max_interactivity.interactivity_per_s,
                "tgs_at_max_interactivity_tok_s": max_interactivity.tgs_tok_s,
                "max_interactivity_spec_id": max_interactivity.spec_id,
                "max_interactivity_fec_profile": max_interactivity.fec_profile,
                "max_interactivity_retry_mode": max_interactivity.retry_mode,
                "max_interactivity_retry_buffer_kb": (
                    max_interactivity.retry_buffer_kb
                ),
                "max_interactivity_physical_optical_links": (
                    max_interactivity.physical_optical_links
                ),
                "max_interactivity_physical_optical_fraction": (
                    max_interactivity.physical_optical_fraction
                ),
                "max_interactivity_route_optical_fraction_full": (
                    max_interactivity.optical_fraction_full
                ),
                "max_interactivity_route_optical_fraction_prefill": (
                    max_interactivity.optical_fraction_prefill
                ),
                "max_interactivity_route_optical_fraction_decode": (
                    max_interactivity.optical_fraction_decode
                ),
                "max_interactivity_route_optical_work_full": (
                    max_interactivity.optical_work_fraction_full
                ),
                "max_interactivity_route_optical_work_prefill": (
                    max_interactivity.optical_work_fraction_prefill
                ),
                "max_interactivity_route_optical_work_decode": (
                    max_interactivity.optical_work_fraction_decode
                ),
            }
        )
    return pd.DataFrame(rows)


def topology_winners(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in summary.groupby(["model", "context", "N", "ber"]):
        model, context, num_gpus, ber = keys
        for objective, metric in (
            ("tgs", "max_tgs_tok_s"),
            ("interactivity", "max_interactivity_per_s"),
        ):
            ranked = group.sort_values([metric, "family"], ascending=[False, True])
            winner = ranked.iloc[0]
            best_value = float(winner[metric])
            tied_rows = ranked[
                np.isclose(
                    ranked[metric].to_numpy(float),
                    best_value,
                    rtol=TOPOLOGY_TIE_RTOL,
                    atol=0.0,
                )
            ]
            runner_up = float(ranked.iloc[1][metric]) if len(ranked) > 1 else best_value
            rows.append(
                {
                    "model": model,
                    "context": context,
                    "N": num_gpus,
                    "ber": ber,
                    "objective": objective,
                    "family": winner.family,
                    "metric_value": winner[metric],
                    "winner_margin_pct": (
                        100.0 * (best_value / runner_up - 1.0)
                        if runner_up > 0.0
                        else 0.0
                    ),
                    "tied": len(tied_rows) > 1,
                    "tied_families": ",".join(sorted(tied_rows.family)),
                }
            )
    return pd.DataFrame(rows)


def sensitivity(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    low_ber = min(DEFAULT_BERS)
    high_ber = max(DEFAULT_BERS)
    for keys, group in summary.groupby(["model", "context", "N", "family"]):
        low = group[np.isclose(group.ber, low_ber)]
        high = group[np.isclose(group.ber, high_ber)]
        if low.empty or high.empty:
            continue
        low_row = low.iloc[0]
        high_row = high.iloc[0]
        rows.append(
            {
                "model": keys[0],
                "context": keys[1],
                "N": keys[2],
                "family": keys[3],
                "low_ber": low_ber,
                "high_ber": high_ber,
                "max_tgs_change_pct": 100.0
                * (high_row.max_tgs_tok_s / low_row.max_tgs_tok_s - 1.0),
                "max_interactivity_change_pct": 100.0
                * (
                    high_row.max_interactivity_per_s
                    / low_row.max_interactivity_per_s
                    - 1.0
                ),
            }
        )
    return pd.DataFrame(rows)


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 7.0,
            "axes.labelsize": 7.0,
            "axes.titlesize": 7.4,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "legend.fontsize": 6.1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_exposure(inventory: pd.DataFrame, output_dir: Path) -> None:
    _style()
    grouped = (
        inventory.groupby(["num_gpus", "family"], as_index=False)
        .agg(
            optical_links_median=("optical_links", "median"),
            optical_links_min=("optical_links", "min"),
            optical_links_max=("optical_links", "max"),
            optical_fraction_median=("optical_fraction", "median"),
            optical_fraction_min=("optical_fraction", "min"),
            optical_fraction_max=("optical_fraction", "max"),
        )
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.25))
    for family in FAMILIES:
        rows = grouped[
            grouped.family.eq(family) & grouped.optical_links_max.gt(0)
        ].sort_values("num_gpus")
        if rows.empty:
            continue
        x = rows.num_gpus.to_numpy(float)
        color = FAMILY_COLORS[family]
        axes[0].plot(
            x,
            rows.optical_links_median,
            marker="o",
            color=color,
            label=FAMILY_LABELS[family],
        )
        axes[0].fill_between(
            x,
            rows.optical_links_min,
            rows.optical_links_max,
            color=color,
            alpha=0.10,
            linewidth=0,
        )
        axes[1].plot(
            x,
            100.0 * rows.optical_fraction_median,
            marker="o",
            color=color,
        )
        axes[1].fill_between(
            x,
            100.0 * rows.optical_fraction_min,
            100.0 * rows.optical_fraction_max,
            color=color,
            alpha=0.10,
            linewidth=0,
        )
    for axis in axes:
        axis.set_xscale("log", base=2)
        axis.set_xticks(DEFAULT_SCALES, labels=[str(x) for x in DEFAULT_SCALES])
        axis.grid(True, alpha=0.22, linewidth=0.5)
        axis.set_xlabel("GPU count")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Physical optical links")
    axes[0].set_title("(a) Optical-link count")
    axes[1].set_ylabel("Optical links (%)")
    axes[1].set_title("(b) Optical share")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=6,
        frameon=False,
    )
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.21, top=0.78, wspace=0.28)
    fig.savefig(output_dir / "topology_optical_exposure.pdf", dpi=300)
    plt.close(fig)


def plot_route_exposure(route_frame: pd.DataFrame, output_dir: Path) -> None:
    _style()
    labels = {
        "ring": "(a) Ring",
        "tree": "(b) Locality tree",
        "alltoall": "(c) All-to-all",
        "pd": "(d) Half-to-half transfer",
    }
    grouped = (
        route_frame.groupby(["num_gpus", "family", "pattern"], as_index=False)
        .agg(
            median=("work_fraction", "median"),
            minimum=("work_fraction", "min"),
            maximum=("work_fraction", "max"),
        )
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 3.35), sharex=True, sharey=True)
    for axis, pattern in zip(axes.flat, labels):
        pattern_rows = grouped[grouped.pattern.eq(pattern)]
        for family in FAMILIES:
            rows = pattern_rows[pattern_rows.family.eq(family)].sort_values(
                "num_gpus"
            )
            if rows.empty:
                continue
            x = rows.num_gpus.to_numpy(float)
            color = FAMILY_COLORS[family]
            axis.plot(
                x,
                100.0 * rows["median"],
                marker="o",
                markersize=2.6,
                linewidth=1.0,
                color=color,
                label=FAMILY_LABELS[family],
            )
            axis.fill_between(
                x,
                100.0 * rows["minimum"],
                100.0 * rows["maximum"],
                color=color,
                alpha=0.09,
                linewidth=0,
            )
        axis.set_xscale("log", base=2)
        axis.set_xticks(DEFAULT_SCALES, labels=[str(value) for value in DEFAULT_SCALES])
        axis.set_ylim(-2, 102)
        axis.grid(True, alpha=0.20, linewidth=0.45)
        axis.set_title(labels[pattern])
    for axis in axes[1, :]:
        axis.set_xlabel("GPU count")
    for axis in axes[:, 0]:
        axis.set_ylabel("Optical route work (%)")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=6,
        frameon=False,
    )
    fig.subplots_adjust(
        left=0.08,
        right=0.995,
        bottom=0.15,
        top=0.84,
        hspace=0.34,
        wspace=0.17,
    )
    fig.savefig(output_dir / "topology_route_exposure.pdf", dpi=300)
    plt.close(fig)


def plot_metric_curves(summary: pd.DataFrame, output_dir: Path) -> None:
    _style()
    ber_labels = [format_ber(ber) for ber in DEFAULT_BERS]
    x = np.arange(len(DEFAULT_BERS))
    scales = sorted(summary.N.unique())
    for model in DEFAULT_MODELS:
        fig, axes = plt.subplots(
            2, len(scales), figsize=(7.1, 3.25), squeeze=False
        )
        model_rows = summary[summary.model.eq(model)]
        for column, num_gpus in enumerate(scales):
            scale_rows = model_rows[model_rows.N.eq(num_gpus)]
            for row_index, metric in enumerate(
                ("max_tgs_tok_s", "max_interactivity_per_s")
            ):
                axis = axes[row_index, column]
                for family in FAMILIES:
                    rows = scale_rows[scale_rows.family.eq(family)].sort_values("ber")
                    if rows.empty:
                        continue
                    axis.plot(
                        x,
                        rows[metric],
                        marker="o",
                        markersize=2.4,
                        linewidth=1.0,
                        color=FAMILY_COLORS[family],
                        label=FAMILY_LABELS[family],
                    )
                axis.grid(True, alpha=0.2, linewidth=0.45)
                axis.set_xticks(x, labels=ber_labels, rotation=45, ha="right")
                if row_index == 0:
                    axis.set_title(f"{num_gpus} GPUs")
                else:
                    axis.set_xlabel("Pre-FEC BER")
                if column == 0:
                    axis.set_ylabel(
                        "Maximum TGS\n(tokens/GPU/s)"
                        if row_index == 0
                        else "Maximum interactivity\n(s$^{-1}$)"
                    )
        handles = [
            Line2D(
                [0],
                [0],
                color=FAMILY_COLORS[family],
                marker="o",
                markersize=2.4,
                linewidth=1.0,
            )
            for family in FAMILIES
        ]
        labels = [FAMILY_LABELS[family] for family in FAMILIES]
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.015),
            ncol=6,
            frameon=False,
        )
        fig.suptitle(MODEL_LABELS[model], y=0.94, fontsize=8.0)
        fig.subplots_adjust(
            left=0.075, right=0.995, bottom=0.17, top=0.84,
            hspace=0.43, wspace=0.36,
        )
        fig.savefig(output_dir / f"topology_ber_scale_{model}.pdf", dpi=300)
        plt.close(fig)


def plot_winner_maps(winners: pd.DataFrame, output_dir: Path) -> None:
    _style()
    family_index = {family: index for index, family in enumerate(FAMILIES)}
    cmap = ListedColormap([FAMILY_COLORS[family] for family in FAMILIES])
    cmap.set_bad("#D9D9D9")
    scales = sorted(winners.N.unique())
    bers = sorted(winners.ber.unique())
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.35))
    for column, model in enumerate(DEFAULT_MODELS):
        for row_index, objective in enumerate(("tgs", "interactivity")):
            axis = axes[row_index, column]
            selected = winners[
                winners.model.eq(model) & winners.objective.eq(objective)
            ]
            matrix = np.full((len(bers), len(scales)), np.nan)
            for row in selected.itertuples(index=False):
                if not row.tied:
                    matrix[bers.index(row.ber), scales.index(row.N)] = family_index[
                        row.family
                    ]
            axis.imshow(
                matrix,
                aspect="auto",
                origin="lower",
                interpolation="nearest",
                cmap=cmap,
                vmin=-0.5,
                vmax=len(FAMILIES) - 0.5,
            )
            for y, ber in enumerate(bers):
                for x_pos, num_gpus in enumerate(scales):
                    cell = selected[
                        np.isclose(selected.ber, ber) & selected.N.eq(num_gpus)
                    ]
                    if cell.empty:
                        continue
                    if cell.iloc[0].tied:
                        short = "Tie"
                    else:
                        label = FAMILY_LABELS[cell.iloc[0].family]
                        short = {
                            "Hypercube": "HC",
                            "Rail-optimized fat tree": "RFT",
                            "Fat tree": "FT",
                            "Leaf-spine": "LS",
                            "3-level hierarchy": "H3",
                            "Dragonfly+": "DF+",
                        }[label]
                    axis.text(
                        x_pos,
                        y,
                        short,
                        ha="center",
                        va="center",
                        fontsize=5.6,
                        color=(
                            "black"
                            if cell.iloc[0].tied or cell.iloc[0].family == "leafspine"
                            else "white"
                        ),
                    )
            axis.set_xticks(range(len(scales)), labels=scales)
            axis.set_yticks(range(len(bers)), labels=[format_ber(ber) for ber in bers])
            if row_index == 1:
                axis.set_xlabel("GPU count")
            if column == 0:
                axis.set_ylabel(
                    "Pre-FEC BER\n(TGS winner)"
                    if row_index == 0
                    else "Pre-FEC BER\n(interactivity winner)"
                )
            if row_index == 0:
                axis.set_title(MODEL_LABELS[model])
            axis.tick_params(length=0)
    handles = [
        Patch(facecolor=FAMILY_COLORS[family], edgecolor="none")
        for family in FAMILIES
    ]
    labels = [FAMILY_LABELS[family] for family in FAMILIES]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=6,
        frameon=False,
        columnspacing=0.8,
        handletextpad=0.35,
    )
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.20, top=0.91, hspace=0.27, wspace=0.22)
    fig.savefig(output_dir / "topology_winner_maps.pdf", dpi=300)
    plt.close(fig)


def write_report(
    output_dir: Path,
    run_summary: pd.DataFrame,
    onsets: pd.DataFrame,
    winners: pd.DataFrame,
    sensitivity_frame: pd.DataFrame,
    family_summary: pd.DataFrame,
    hard_failure: bool = False,
) -> None:
    def clean_pct(value: float) -> float:
        return 0.0 if abs(value) < 0.005 else value

    largest_tgs_drop = sensitivity_frame.loc[
        sensitivity_frame.max_tgs_change_pct.idxmin()
    ]
    largest_interactivity_drop = sensitivity_frame.loc[
        sensitivity_frame.max_interactivity_change_pct.idxmin()
    ]
    low_ber = min(DEFAULT_BERS)
    high_ber = max(DEFAULT_BERS)

    def winner_set(row: pd.Series) -> frozenset[str]:
        if bool(row.tied):
            return frozenset(str(row.tied_families).split(","))
        return frozenset([str(row.family)])

    topology_changes = 0
    compared_winners = 0
    for _, rows in winners.groupby(["model", "N", "objective"], sort=False):
        low = rows[np.isclose(rows.ber, low_ber)]
        high = rows[np.isclose(rows.ber, high_ber)]
        if low.empty or high.empty:
            continue
        compared_winners += 1
        topology_changes += winner_set(low.iloc[0]) != winner_set(high.iloc[0])

    if topology_changes:
        transition_summary = (
            f"the topology winner changes in {topology_changes} of "
            f"{compared_winners} model, scale, and objective combinations "
            "between the lowest and highest BER."
        )
    else:
        transition_summary = (
            "no topology winner changes between the lowest and highest BER."
        )
    lines = [
        "# Optical topology sensitivity surrogate sweep",
        "",
        "## Scope",
        "",
        "- Context: one million tokens.",
        "- GPU counts: 512, 1024, 2048, 4096, and 8192.",
        "- BER values: " + ", ".join(f"`{format_ber(ber)}`" for ber in DEFAULT_BERS) + ".",
        "- Protection space: four FEC profiles, two retransmission strategies, "
        "and nine fast-buffer capacities from 0 KiB to 8 MiB.",
        "- Timing source: analytical surrogate only; no ns-3 runs.",
        (
            "- Hard failure: the most-loaded optical link is removed, routes "
            "and surviving capacity are recomputed, and BER remains active "
            "on every surviving optical link."
            if hard_failure
            else "- Hard failure: none."
        ),
        "- Topologies enter only after their placement contains an optical link.",
        "- Optical exposure follows topology routes for ring, locality-tree, "
        "all-to-all, and prefill-to-decode communication.",
        "- Replicated communication groups retain their placement in the "
        "full fabric; exposure is averaged across group placements.",
        "",
        "## Optical onset",
        "",
        "| Topology | First swept GPU count with optical links |",
        "|---|---:|",
    ]
    for row in onsets.itertuples(index=False):
        lines.append(
            f"| {FAMILY_LABELS[row.family]} | {int(row.first_optical_gpu_count)} |"
        )
    lines += [
        "",
        "## Run size",
        "",
        f"- Serving candidates: "
        f"{int(run_summary.optical_serving_candidates.sum()):,}.",
        f"- Expanded candidates: {int(run_summary.expanded_candidates.sum()):,}.",
        f"- Runtime: {run_summary.total_runtime_s.sum() / 60.0:.1f} minutes.",
        "",
        "## Main result",
        "",
        "After optimizing the full protection space, " + transition_summary,
        "",
        f"The largest maximum-TGS reduction is "
        f"{abs(largest_tgs_drop.max_tgs_change_pct):.2f}% "
        f"({MODEL_LABELS[largest_tgs_drop.model]}, "
        f"{FAMILY_LABELS[largest_tgs_drop.family]}, "
        f"{int(largest_tgs_drop.N)} GPUs). The largest maximum-interactivity "
        f"reduction is {abs(largest_interactivity_drop.max_interactivity_change_pct):.2f}% "
        f"({MODEL_LABELS[largest_interactivity_drop.model]}, "
        f"{FAMILY_LABELS[largest_interactivity_drop.family]}, "
        f"{int(largest_interactivity_drop.N)} GPUs).",
        "",
        "## Low-to-high BER sensitivity",
        "",
        "Ranges below are across GPU counts after optimizing the full protection space.",
        "",
        "| Model | Topology | TGS change | Interactivity change |",
        "|---|---|---:|---:|",
    ]
    grouped = sensitivity_frame.groupby(["model", "family"], sort=True)
    for (model, family), rows in grouped:
        tgs_min = clean_pct(rows.max_tgs_change_pct.min())
        tgs_max = clean_pct(rows.max_tgs_change_pct.max())
        interactivity_min = clean_pct(rows.max_interactivity_change_pct.min())
        interactivity_max = clean_pct(rows.max_interactivity_change_pct.max())
        lines.append(
            f"| {MODEL_LABELS[model]} | {FAMILY_LABELS[family]} | "
            f"{tgs_min:.2f}% to {tgs_max:.2f}% | "
            f"{interactivity_min:.2f}% to {interactivity_max:.2f}% |"
        )
    lines += [
        "",
        "## Topology transitions",
        "",
        "The table reports the independently best topology for each metric at "
        "the lowest and highest BER. Exact ties are reported as ties rather "
        "than topology changes.",
        "",
        "| Model | GPUs | Metric | Low BER | High BER |",
        "|---|---:|---|---|---|",
    ]
    for (model, num_gpus, objective), rows in winners.groupby(
        ["model", "N", "objective"], sort=True
    ):
        low = rows[np.isclose(rows.ber, low_ber)]
        high = rows[np.isclose(rows.ber, high_ber)]
        if low.empty or high.empty:
            continue
        def winner_name(row: pd.Series) -> str:
            if bool(row.tied):
                tied = "/".join(
                    FAMILY_LABELS[family]
                    for family in str(row.tied_families).split(",")
                )
                return f"Tie ({tied})"
            return FAMILY_LABELS[row.family]

        lines.append(
            f"| {MODEL_LABELS[model]} | {num_gpus} | {objective} | "
            f"{winner_name(low.iloc[0])} | "
            f"{winner_name(high.iloc[0])} |"
        )
    high_ber_rows = family_summary[
        np.isclose(family_summary.ber, max(DEFAULT_BERS))
    ]
    high_fec_counts = high_ber_rows.max_tgs_fec_profile.value_counts()
    high_fec_text = ", ".join(
        f"{profile}: {count}"
        for profile, count in high_fec_counts.items()
    )
    lines += [
        "",
        "## Protection response",
        "",
        "The full protection search changes the selected error-handling "
        "configuration as BER increases. For the maximum-TGS point in each "
        f"model, scale, and topology at BER={format_ber(max(DEFAULT_BERS))}, "
        f"the selected FEC counts are {high_fec_text}.",
        "",
        "## Interpretation boundary",
        "",
        "Physical optical-link inventory and operation-path exposure are kept "
        "separate. The inventory reports installed links. Reliability delay "
        "uses the fraction of transfers that cross optical links, the optical "
        "hop count of those routes, and the optical share of route work. Ring "
        "and locality-tree routes are exact across all group placements. "
        "Large all-to-all and prefill-to-decode pair sets use 65,536 "
        "deterministic uniform samples.",
        "",
        "The results are surrogate hypotheses. Selected transition points need "
        "packet-level validation after review of this sweep.",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n")


def run_one(
    model: str,
    num_gpus: int,
    output_dir: Path,
    max_specs: int | None,
    force: bool,
    hard_failure: bool = False,
    failure_alpha: float | dict[str, float] = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    frontier_path = output_dir / f"frontier_{model}_n{num_gpus}.csv"
    inventory_path = output_dir / f"inventory_n{num_gpus}.csv"
    summary_path = output_dir / f"summary_{model}_n{num_gpus}.json"
    if (
        not force
        and frontier_path.exists()
        and inventory_path.exists()
        and summary_path.exists()
    ):
        print(f"[topology-ber] reuse {frontier_path.name}", flush=True)
        return (
            pd.read_csv(frontier_path),
            pd.read_csv(inventory_path),
            json.loads(summary_path.read_text()),
        )

    started = time.perf_counter()
    candidates, metadata = scale_search.serving_candidates(
        model, num_gpus, max_specs=max_specs
    )
    inventory = inventories_for_scale(num_gpus)
    inventory = inventory[
        inventory.spec_id.isin(candidates.spec_id.unique())
    ].copy()
    optical_inventory = inventory[inventory.optical_links.gt(0)].copy()
    candidates = candidates[
        candidates.spec_id.isin(optical_inventory.spec_id)
    ].copy()
    if candidates.empty:
        raise RuntimeError(f"no optical candidates for {model}, N={num_gpus}")

    lookup = RouteAwareOpticalLookup(num_gpus)
    prepared = reliability_search.prepare_candidates(candidates, lookup)
    if hard_failure:
        specs = {spec.spec_id: spec for spec in parametric_specs(num_gpus)}
        prepared = prepare_failure_candidates(
            prepared,
            specs,
            calibration_alpha=failure_alpha,
        )
    fronts = []
    evaluated = 0
    for ber in DEFAULT_BERS:
        front, count = evaluate_one_ber(prepared, optical_inventory, ber)
        if not front.empty:
            front["timing_source"] = (
                "surrogate-only-one-optical-link-down"
                if hard_failure
                else "surrogate-only"
            )
            fronts.append(front)
        evaluated += count
        print(
            f"[topology-ber] {model} N={num_gpus} BER={ber:.1e}: "
            f"{count:,} evaluations, {len(front):,} family-frontier rows",
            flush=True,
        )
    combined = pd.concat(fronts, ignore_index=True)
    metadata.update(
        {
            "optical_serving_candidates": len(candidates),
            "optical_topology_specs": optical_inventory.spec_id.nunique(),
            "protection_points_per_ber": (
                len(reliability_search.FEC_PROFILES)
                * len(RETRY_MODES)
                * len(RETRY_BUFFERS)
            ),
            "ber_points": len(DEFAULT_BERS),
            "expanded_candidates": evaluated,
            "family_frontier_rows": len(combined),
            "total_runtime_s": time.perf_counter() - started,
            "timing_source": (
                "surrogate-only-one-optical-link-down"
                if hard_failure
                else "surrogate-only"
            ),
            "hard_failure": hard_failure,
            "failure_calibration_alpha": (
                json.dumps(failure_alpha, sort_keys=True)
                if isinstance(failure_alpha, dict)
                else failure_alpha
            ),
        }
    )
    combined.to_csv(frontier_path, index=False)
    inventory.to_csv(inventory_path, index=False)
    summary_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return combined, inventory, metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--scales", type=int, nargs="+", default=list(DEFAULT_SCALES))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--one-link-down",
        action="store_true",
        help="Remove one optical link and reroute before evaluating BER",
    )
    parser.add_argument(
        "--failure-calibration",
        type=Path,
        default=DEFAULT_FAILURE_CALIBRATION,
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--max-specs",
        type=int,
        default=None,
        help="Limit topology templates for a smoke test",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.one_link_down and args.output_dir == DEFAULT_OUTPUT_DIR:
        args.output_dir = DEFAULT_FAILURE_OUTPUT_DIR
    failure_alpha: float | dict[str, float] = 1.0
    if args.one_link_down:
        if not args.failure_calibration.exists():
            raise FileNotFoundError(
                "Run calibrate_optical_link_failure_surrogate.py first: "
                f"{args.failure_calibration}"
            )
        calibration = json.loads(args.failure_calibration.read_text())
        failure_alpha = dict(calibration.get("alpha_by_family", {}))
        failure_alpha["__default__"] = float(calibration["alpha"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frontiers = []
    inventories = []
    summaries = []
    for model in args.models:
        if model not in DEFAULT_MODELS:
            raise ValueError(f"unsupported model {model}")
        for num_gpus in args.scales:
            front, inventory, metadata = run_one(
                model,
                num_gpus,
                args.output_dir,
                args.max_specs,
                args.force,
                args.one_link_down,
                failure_alpha,
            )
            frontiers.append(front)
            inventories.append(inventory)
            summaries.append(metadata)

    frontier_frame = pd.concat(frontiers, ignore_index=True)
    inventory_frame = pd.concat(inventories, ignore_index=True).drop_duplicates(
        ["num_gpus", "spec_id"]
    )
    run_summary = pd.DataFrame(summaries)
    family_summary = summarize_frontiers(frontier_frame)
    winners = topology_winners(family_summary)
    sensitivity_frame = sensitivity(family_summary)
    onsets = optical_onsets()
    route_frame = build_route_exposure_frame(inventory_frame)

    frontier_frame.to_csv(args.output_dir / "family_frontiers.csv", index=False)
    inventory_frame.to_csv(args.output_dir / "physical_link_inventory.csv", index=False)
    run_summary.to_csv(args.output_dir / "run_summary.csv", index=False)
    family_summary.to_csv(args.output_dir / "family_summary.csv", index=False)
    winners.to_csv(args.output_dir / "topology_winners.csv", index=False)
    sensitivity_frame.to_csv(args.output_dir / "ber_sensitivity.csv", index=False)
    onsets.to_csv(args.output_dir / "optical_onset.csv", index=False)
    route_frame.to_csv(args.output_dir / "route_exposure.csv", index=False)

    plot_exposure(inventory_frame, args.output_dir)
    plot_route_exposure(route_frame, args.output_dir)
    plot_metric_curves(family_summary, args.output_dir)
    plot_winner_maps(winners, args.output_dir)
    write_report(
        args.output_dir,
        run_summary,
        onsets,
        winners,
        sensitivity_frame,
        family_summary,
        args.one_link_down,
    )
    print(
        f"[topology-ber] wrote {len(frontier_frame):,} family-frontier rows "
        f"to {args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
