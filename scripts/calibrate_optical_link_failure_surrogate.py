#!/usr/bin/env python3
"""Fit and validate the one-link-down routing correction against ns-3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from failure_aware_routing import failure_impact  # noqa: E402
from topo_grammar import parametric_specs  # noqa: E402


INPUT = (
    REPO
    / "configs/results/optical_link_failure_ns3/raw_selected_link_runs.csv"
)
OUTPUT_DIR = REPO / "configs/results/optical_link_failure_ns3"
FAMILY_COLORS = {
    "railfattree": "#C74732",
    "fattree": "#438A68",
    "leafspine": "#D28B2C",
    "3levelhier": "#6B5B95",
    "dragonflyplus": "#2F6B9A",
}
FAMILY_LABELS = {
    "3levelhier": "3-level",
    "dragonflyplus": "Dragonfly+",
    "fattree": "Fat tree",
    "leafspine": "Leaf-spine",
    "railfattree": "Rail fat tree",
}


def validation_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    numeric = [
        "num_gpus",
        "data_size_bytes",
        "ber",
        "seed",
        "failed_optical_link",
        "simTimeNs",
        "opticalInterSwitchLinks",
        "operationalOpticalInterSwitchLinks",
        "operationalOpticalBerMin",
        "operationalOpticalBerMax",
        "failedOpticalLinkBer",
        "failureRoutesComplete",
        "failureUnreachableGpuPairs",
        "switchRouteUnavailableDrops",
    ]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    expected_operational_links = (
        frame.opticalInterSwitchLinks
        - frame.failed_optical_link.ge(0).astype(int)
    )
    link_state_valid = (
        frame.operationalOpticalInterSwitchLinks.eq(expected_operational_links)
        & np.isclose(
            frame.operationalOpticalBerMin, frame.ber, rtol=1e-12, atol=0.0
        )
        & np.isclose(
            frame.operationalOpticalBerMax, frame.ber, rtol=1e-12, atol=0.0
        )
        & (
            frame.failed_optical_link.lt(0)
            | np.isclose(
                frame.failedOpticalLinkBer,
                frame.ber,
                rtol=1e-12,
                atol=0.0,
            )
        )
    )
    frame = frame[
        frame.status.eq("complete")
        & frame.simTimeNs.gt(0)
        & frame.failureRoutesComplete.eq(1)
        & frame.failureUnreachableGpuPairs.eq(0)
        & frame.switchRouteUnavailableDrops.eq(0)
        & link_state_valid
    ].copy()
    keys = ["num_gpus", "spec_id", "family", "data_size_bytes", "ber", "seed"]
    baseline = frame[frame.failed_optical_link.eq(-1)][keys + ["simTimeNs"]].rename(
        columns={"simTimeNs": "baseline_ns"}
    )
    failed = frame[frame.failed_optical_link.ge(0)].copy()
    failed = failed.sort_values("simTimeNs", ascending=False).drop_duplicates(keys)
    failed = failed[keys + [
        "failed_optical_link",
        "failedOpticalLinkDescription",
        "simTimeNs",
    ]].rename(columns={"simTimeNs": "failed_ns"})
    pairs = baseline.merge(failed, on=keys, how="inner", validate="one_to_one")
    pairs["observed_scale"] = np.maximum(1.0, pairs.failed_ns / pairs.baseline_ns)

    spec_cache: dict[int, dict[str, object]] = {}
    impacts = []
    for row in pairs.itertuples(index=False):
        n = int(row.num_gpus)
        if n not in spec_cache:
            spec_cache[n] = {spec.spec_id: spec for spec in parametric_specs(n)}
        impact = failure_impact(
            spec_cache[n][row.spec_id],
            "tree",
            n,
            force_inter_switch_optical=True,
        )
        impacts.append(impact)
    pairs["surrogate_failed_link"] = [impact.failed_link for impact in impacts]
    pairs["affected_fraction"] = [impact.affected_fraction for impact in impacts]
    pairs["path_stretch"] = [impact.path_stretch for impact in impacts]
    pairs["capacity_pressure"] = [impact.capacity_pressure for impact in impacts]
    pairs["raw_scale"] = [impact.raw_latency_scale for impact in impacts]
    pairs["reachable_fraction"] = [impact.reachable_fraction for impact in impacts]
    return pairs


def fit_alpha(train: pd.DataFrame) -> float:
    x = np.maximum(train.raw_scale.to_numpy(float) - 1.0, 0.0)
    y = np.maximum(train.observed_scale.to_numpy(float) - 1.0, 0.0)
    denominator = float(np.dot(x, x))
    if denominator <= 0:
        return 1.0
    return max(0.0, float(np.dot(x, y) / denominator))


def fit_family_alpha(train: pd.DataFrame, fallback: float) -> float:
    x = np.maximum(train.raw_scale.to_numpy(float) - 1.0, 0.0)
    if float(np.dot(x, x)) <= 1e-15:
        return fallback
    return fit_alpha(train)


def metrics(frame: pd.DataFrame, prediction: str) -> dict[str, float]:
    actual = frame.observed_scale.to_numpy(float)
    predicted = frame[prediction].to_numpy(float)
    error = predicted - actual
    return {
        "rows": int(len(frame)),
        "mape_pct": float(np.mean(np.abs(error) / actual) * 100.0),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "max_abs_pct": float(np.max(np.abs(error) / actual) * 100.0),
    }


def plot_pairs(pairs: pd.DataFrame, output: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 7.0,
            "axes.labelsize": 7.0,
            "axes.titlesize": 7.2,
            "legend.fontsize": 6.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axis = plt.subplots(figsize=(3.35, 2.55))
    shown = pairs[pairs.split.eq("holdout")]
    for family, rows in shown.groupby("family"):
        axis.scatter(
            rows.observed_scale,
            rows.predicted_scale,
            s=18,
            alpha=0.8,
            color=FAMILY_COLORS.get(family, "#6B7280"),
            marker="s",
            label=FAMILY_LABELS.get(family, family),
        )
    low = min(shown.observed_scale.min(), shown.predicted_scale.min())
    high = max(shown.observed_scale.max(), shown.predicted_scale.max())
    margin = max((high - low) * 0.08, 0.005)
    axis.plot([low - margin, high + margin], [low - margin, high + margin],
              color="black", linewidth=0.8, linestyle="--")
    axis.set_xlim(low - margin, high + margin)
    axis.set_ylim(low - margin, high + margin)
    axis.set_xlabel("ns-3 latency scale")
    axis.set_ylabel("Surrogate latency scale")
    axis.set_title("Held-out 64-GPU configurations")
    holdout_mape = np.mean(
        np.abs(shown.predicted_scale - shown.observed_scale)
        / shown.observed_scale
    ) * 100.0
    axis.text(
        0.04,
        0.92,
        f"MAPE {holdout_mape:.2f}%",
        transform=axis.transAxes,
        ha="left",
        va="top",
    )
    axis.grid(True, alpha=0.2, linewidth=0.5)
    axis.legend(frameon=False, ncol=2)
    fig.tight_layout(pad=0.4)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.input)
    pairs = validation_pairs(raw.copy())
    holdout_scale = int(pairs.num_gpus.max())
    pairs["split"] = np.where(pairs.num_gpus.eq(holdout_scale), "holdout", "train")
    alpha = fit_alpha(pairs[pairs.split.eq("train")])
    alpha_by_family = {
        str(family): family_alpha
        for family, rows in pairs[pairs.split.eq("train")].groupby("family")
        for family_alpha in [fit_family_alpha(rows, alpha)]
    }
    pairs["calibration_alpha"] = pairs.family.map(alpha_by_family).fillna(alpha)
    pairs["predicted_scale"] = 1.0 + pairs.calibration_alpha * np.maximum(
        pairs.raw_scale - 1.0,
        0.0,
    )
    report = {
        "model": "1 + alpha_family * (max(path_stretch, capacity_pressure) - 1)",
        "failed_link_selection": (
            "the same most-loaded optical edge in the surrogate and ns-3"
        ),
        "dataset": {
            "raw_runs": int(len(raw)),
            "families": sorted(str(value) for value in raw.family.unique()),
            "scales": sorted(int(value) for value in raw.num_gpus.unique()),
            "data_size_bytes": sorted(
                int(value) for value in raw.data_size_bytes.unique()
            ),
            "pre_fec_ber": sorted(float(value) for value in raw.ber.unique()),
            "seeds": sorted(int(value) for value in raw.seed.unique()),
            "sampled_failed_links_per_topology": int(
                raw[raw.failed_optical_link.ge(0)]
                .groupby(["num_gpus", "spec_id"])
                .failed_optical_link.nunique()
                .max()
            ),
            "surviving_links_retain_requested_ber": True,
        },
        "alpha": alpha,
        "alpha_by_family": alpha_by_family,
        "pooled_alpha_for_unfitted_families": alpha,
        "training_scales": sorted(
            int(value) for value in pairs[pairs.split.eq("train")].num_gpus.unique()
        ),
        "holdout_scale": holdout_scale,
        "train": metrics(pairs[pairs.split.eq("train")], "predicted_scale"),
        "holdout": metrics(pairs[pairs.split.eq("holdout")], "predicted_scale"),
        "all": metrics(pairs, "predicted_scale"),
    }
    pairs.to_csv(args.output_dir / "validation_pairs.csv", index=False)
    (args.output_dir / "failure_surrogate_calibration.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    plot_pairs(pairs, args.output_dir / "failure_surrogate_validation.pdf")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
