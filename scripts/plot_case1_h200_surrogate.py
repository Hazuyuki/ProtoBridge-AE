#!/usr/bin/env python3
"""Plot the H200-normalized Case Study I design sweep and frontiers."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter
import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[1]
POINTS = REPO / "doc/paper/experiments/dse_results/case1_h200_18x200_plot_points.csv.gz"
RAW_POINTS = REPO / "configs/results/pool_dse/case1_h200_18x200_surrogate.parquet"
FRONTIER = REPO / "doc/paper/experiments/dse_results/case1_h200_18x200_frontier.csv"
SUMMARY = REPO / "doc/paper/experiments/dse_results/case1_h200_18x200_summary.json"
OUTPUT = REPO / "doc/paper/figures/protobridge-exppareto.pdf"
MODELS = ["deepseek-v3", "glm-5.2", "qwen3-235b"]
MODEL_LABELS = {
    "deepseek-v3": "DeepSeek-V3",
    "glm-5.2": "GLM-5.2",
    "qwen3-235b": "Qwen3-235B",
}
NO_POOL_COLOR = "#ACA1BE"
POOL_COLOR = "#4E8871"


def compact_tick(value: float) -> str:
    if value >= 1_000:
        return f"{value / 1_000:g}k"
    return f"{value:g}"


def sparse_decade_ticks(low: float, high: float, maximum: int = 3) -> list[float]:
    """Return readable power-of-ten ticks spanning a positive log range."""
    first = math.ceil(math.log10(low))
    last = math.floor(math.log10(high))
    exponents = list(range(first, last + 1))
    if not exponents:
        return []
    stride = max(1, math.ceil(len(exponents) / maximum))
    selected = exponents[::stride]
    if exponents[-1] not in selected and len(selected) < maximum:
        selected.append(exponents[-1])
    return [10.0 ** exponent for exponent in selected]


def upper_right_frontier(frame: pd.DataFrame) -> pd.DataFrame:
    ranked = frame.sort_values(
        ["interactivity_per_s", "tgs_tok_s"], ascending=[False, False]
    )
    best = -math.inf
    keep = []
    for index, value in ranked["tgs_tok_s"].items():
        if float(value) > best + 1e-12:
            keep.append(index)
            best = float(value)
    return ranked.loc[keep].sort_values("interactivity_per_s")


def apply_packet_adjustments(
    front: pd.DataFrame,
    adjustments: pd.DataFrame,
) -> pd.DataFrame:
    """Apply only adjustments derived from the same surrogate frontier row."""
    if adjustments.empty:
        return front
    required = {
        "point_id",
        "model",
        "interactivity_surrogate_per_s",
        "tgs_surrogate_tok_s",
        "interactivity_protobridge_per_s",
        "tgs_protobridge_tok_s",
    }
    if not required.issubset(adjustments.columns):
        return front
    merged = front.merge(
        adjustments[list(required)],
        on=["point_id", "model"],
        how="left",
        validate="one_to_one",
    )
    valid = np.isclose(
        merged["interactivity_per_s"],
        merged["interactivity_surrogate_per_s"],
        rtol=1e-9,
        atol=1e-12,
        equal_nan=False,
    ) & np.isclose(
        merged["tgs_tok_s"],
        merged["tgs_surrogate_tok_s"],
        rtol=1e-9,
        atol=1e-12,
        equal_nan=False,
    )
    merged.loc[valid, "interactivity_per_s"] = merged.loc[
        valid, "interactivity_protobridge_per_s"
    ]
    merged.loc[valid, "tgs_tok_s"] = merged.loc[
        valid, "tgs_protobridge_tok_s"
    ]
    return merged.drop(columns=list(required - {"point_id", "model"}))


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 5.7,
            "axes.labelsize": 5.9,
            "axes.titlesize": 6.1,
            "xtick.labelsize": 5.2,
            "ytick.labelsize": 5.2,
            "legend.fontsize": 5.3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.20,
            "grid.linewidth": 0.32,
        }
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scale",
        choices=("linear", "log"),
        default="linear",
        help="Axis scale for both interactivity and end-to-end TGS.",
    )
    parser.add_argument(
        "--optimized-points",
        action="store_true",
        help=(
            "Plot only the best legal parallelism choice for each outer "
            "design. The default plots every feasible one-million-token "
            "candidate from the complete surrogate DSE."
        ),
    )
    parser.add_argument("--points", type=Path, default=POINTS)
    parser.add_argument("--raw-points", type=Path, default=RAW_POINTS)
    parser.add_argument("--frontier", type=Path, default=FRONTIER)
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--annotate-glm-g1",
        action="store_true",
        help=(
            "Label the highest-TGS GLM pool Pareto point that exceeds the "
            "interactivity of the maximum-TGS no-pool point."
        ),
    )
    parser.add_argument(
        "--selection-output",
        type=Path,
        help="Optional CSV for the annotated G1 comparison.",
    )
    args = parser.parse_args()

    setup_style()
    summary = json.loads(args.summary.read_text(encoding="ascii"))
    if args.optimized_points:
        points = pd.read_csv(args.points)
    else:
        points = pd.read_parquet(
            args.raw_points,
            columns=[
                "model",
                "context",
                "pool_tier",
                "pool_content",
                "pool_storage_gb",
                "interactivity_per_s",
                "tgs_tok_s",
                "status",
                "timing_source",
            ],
        )
        points = points[
            (points["context"] == "1m")
            & (points["status"] == "ok")
            & (points["timing_source"] == "surrogate-only")
        ].copy()
        expected = summary["one_million_context_feasible"]
        observed = points.groupby("model").size().to_dict()
        if observed != expected:
            raise RuntimeError(
                f"raw point counts do not match the same-run summary: "
                f"observed={observed}, expected={expected}"
            )
    points = points[
        (points["interactivity_per_s"] > 0) & (points["tgs_tok_s"] > 0)
    ].copy()
    frontier = pd.read_csv(args.frontier)
    selected_rows: list[dict[str, object]] = []
    fig, axes = plt.subplots(1, 3, figsize=(3.45, 1.52), sharex=False, sharey=False)
    for panel, (axis, model) in enumerate(zip(axes, MODELS), start=1):
        data = points[points["model"] == model]
        front = frontier[frontier["frontier_model"] == model].copy()
        front = front.sort_values("interactivity_per_s")
        active_pool = (
            (data["pool_tier"] != "none")
            & (data["pool_content"] != "none")
            & (data["pool_storage_gb"] > 0)
        )
        no_pool = data[~active_pool]
        pooled = data[active_pool]
        axis.scatter(
            no_pool["interactivity_per_s"],
            no_pool["tgs_tok_s"],
            s=0.85,
            color=NO_POOL_COLOR,
            alpha=0.42,
            linewidths=0,
            rasterized=True,
        )
        axis.scatter(
            pooled["interactivity_per_s"],
            pooled["tgs_tok_s"],
            s=0.85,
            color=POOL_COLOR,
            alpha=0.36,
            linewidths=0,
            rasterized=True,
        )
        axis.plot(
            front["interactivity_per_s"],
            front["tgs_tok_s"],
            color="#111111",
            linewidth=0.72,
            zorder=3,
        )
        for _, row in front.iterrows():
            pooled = (
                row["pool_tier"] != "none"
                and row["pool_content"] != "none"
                and row["pool_storage_gb"] > 0
            )
            color = POOL_COLOR if pooled else NO_POOL_COLOR
            axis.scatter(
                row["interactivity_per_s"],
                row["tgs_tok_s"],
                marker="D" if pooled else "o",
                s=8.5,
                facecolor=color,
                edgecolor="#111111",
                linewidth=0.42,
                zorder=4,
            )

        if args.annotate_glm_g1 and model == "glm-5.2":
            baseline = no_pool.loc[no_pool["tgs_tok_s"].idxmax()]
            frontier_pool = front[
                (front["pool_tier"] != "none")
                & (front["pool_content"] != "none")
                & (front["pool_storage_gb"] > 0)
                & (
                    front["interactivity_per_s"]
                    > baseline["interactivity_per_s"]
                )
            ]
            if frontier_pool.empty:
                raise RuntimeError(
                    "no active GLM pool Pareto point exceeds the "
                    "maximum-TGS no-pool point's interactivity"
                )
            g1 = frontier_pool.loc[frontier_pool["tgs_tok_s"].idxmax()]
            gain = float(g1["tgs_tok_s"] / baseline["tgs_tok_s"] - 1.0)
            interactivity_gain = float(
                g1["interactivity_per_s"]
                / baseline["interactivity_per_s"]
                - 1.0
            )
            axis.scatter(
                [baseline["interactivity_per_s"]],
                [baseline["tgs_tok_s"]],
                marker="o",
                s=11.0,
                facecolor=NO_POOL_COLOR,
                edgecolor="#111111",
                linewidth=0.52,
                zorder=5,
            )
            axis.scatter(
                [g1["interactivity_per_s"]],
                [g1["tgs_tok_s"]],
                marker="D",
                s=12.0,
                facecolor=POOL_COLOR,
                edgecolor="#111111",
                linewidth=0.52,
                zorder=5,
            )
            axis.annotate(
                "",
                xy=(g1["interactivity_per_s"], g1["tgs_tok_s"]),
                xytext=(baseline["interactivity_per_s"], baseline["tgs_tok_s"]),
                arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 0.55},
                zorder=4,
            )
            axis.annotate(
                f"G1  +{gain * 100:.0f}% TGS",
                xy=(g1["interactivity_per_s"], g1["tgs_tok_s"]),
                xytext=(4, -2),
                textcoords="offset points",
                fontsize=5.2,
                fontweight="bold",
                ha="left",
                va="top",
            )
            for label, row in (("G1", g1), ("no-pool maximum", baseline)):
                selected_rows.append(
                    {
                        "point": label,
                        "model": model,
                        "spec_id": row["spec_id"],
                        "family": row["family"],
                        "strategy": row["strategy"],
                        "prefill_batch": int(row["prefill_batch"]),
                        "decode_batch": int(row["decode_batch"]),
                        "pool_tier": row["pool_tier"],
                        "pool_nodes": int(row["pool_nodes"]),
                        "interactivity_per_s": float(row["interactivity_per_s"]),
                        "tgs_tok_s": float(row["tgs_tok_s"]),
                        "g1_tgs_gain": gain,
                        "g1_interactivity_gain": interactivity_gain,
                    }
                )

        if args.scale == "log":
            x_values = data["interactivity_per_s"]
            y_values = data["tgs_tok_s"]
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_xlim(
                float(x_values.min()) / 1.18,
                float(x_values.max()) * 1.18,
            )
            axis.set_ylim(
                float(y_values.min()) / 1.18,
                float(y_values.max()) * 1.18,
            )
            x_ticks = sparse_decade_ticks(*axis.get_xlim())
            y_ticks = sparse_decade_ticks(*axis.get_ylim())
            axis.set_xticks(x_ticks, labels=[compact_tick(value) for value in x_ticks])
            axis.set_yticks(y_ticks, labels=[compact_tick(value) for value in y_ticks])
            axis.xaxis.set_minor_formatter(NullFormatter())
            axis.yaxis.set_minor_formatter(NullFormatter())
        else:
            axis.set_xlim(0.0, float(data["interactivity_per_s"].max()) * 1.06)
            axis.set_ylim(0.0, float(data["tgs_tok_s"].max()) * 1.06)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=3))
            axis.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=3))
            formatter = FuncFormatter(lambda value, _: compact_tick(value))
            axis.xaxis.set_major_formatter(formatter)
            axis.yaxis.set_major_formatter(formatter)
        axis.set_title(f"({chr(96 + panel)}) {MODEL_LABELS[model]}")
    fig.text(0.52, 0.20, "Interactivity (tokens/s)", ha="center")
    fig.text(
        0.008,
        0.58,
        "TGS (tokens/GPU/s)",
        va="center",
        rotation="vertical",
    )

    type_handles = [
        Line2D([0], [0], color="#111111", linewidth=0.72,
               label="Pareto frontier"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=NO_POOL_COLOR,
               markeredgecolor="#111111", markersize=2.6, label="No pool"),
        Line2D([0], [0], marker="D", linestyle="none", markerfacecolor=POOL_COLOR,
               markeredgecolor="#222222", markersize=2.5, label="Memory pool"),
    ]
    fig.legend(
        handles=type_handles,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.002),
        ncol=3,
        columnspacing=0.55,
        handletextpad=0.18,
    )
    fig.subplots_adjust(left=0.105, right=0.995, top=0.87, bottom=0.36, wspace=0.42)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=1200, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    if args.selection_output:
        args.selection_output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(selected_rows).to_csv(args.selection_output, index=False)
        print(f"wrote {args.selection_output}")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
