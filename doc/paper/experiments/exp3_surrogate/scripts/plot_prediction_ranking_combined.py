#!/usr/bin/env python3
"""Combine surrogate latency and ranking results in one column-width figure."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
PREDICTIONS = (
    EXPERIMENT_DIR / "parsed" / "exp3_surrogate_vs_protobridge_640.csv"
)
RANK_DATA = (
    EXPERIMENT_DIR / "parsed" / "exp3_surrogate_rank_comparison_640.csv"
)
OUTPUT = (
    EXPERIMENT_DIR / "figures" / "exp3_prediction_ranking_combined.pdf"
)

GPU_COUNTS = [8, 16]
MESSAGE_SIZES = [1048576, 268435456]
SIZE_LABELS = {1048576: "1 MB", 268435456: "256 MB"}
ALGORITHM_STYLES = {
    "ring": {"label": "Ring", "color": "#0072B2", "marker": "o"},
    "tree": {"label": "Tree", "color": "#D55E00", "marker": "s"},
    "nvls": {"label": "NVLS", "color": "#009E73", "marker": "^"},
}


def finish_axis(axis):
    axis.grid(True, axis="y", alpha=0.2, linewidth=0.3)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(length=1.8, width=0.4, pad=1.0)


def main():
    with PREDICTIONS.open() as source:
        prediction_rows = list(csv.DictReader(source))
    with RANK_DATA.open() as source:
        rank_rows = list(csv.DictReader(source))

    plt.rcParams.update(
        {
            "font.size": 5.0,
            "axes.labelsize": 5.2,
            "axes.titlesize": 5.4,
            "legend.fontsize": 4.7,
            "xtick.labelsize": 4.5,
            "ytick.labelsize": 4.5,
            "axes.linewidth": 0.45,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    figure = plt.figure(figsize=(3.45, 1.78))
    outer = figure.add_gridspec(
        1,
        2,
        width_ratios=[1.0, 1.22],
        left=0.12,
        right=0.98,
        bottom=0.19,
        top=0.78,
        wspace=0.39,
    )

    latency_axis = figure.add_subplot(outer[0, 0])
    actual = np.array(
        [float(row["protobridge_us"]) for row in prediction_rows]
    )
    predicted = np.array(
        [float(row["surrogate_us"]) for row in prediction_rows]
    )
    for algorithm, style in ALGORITHM_STYLES.items():
        selected = [
            index
            for index, row in enumerate(prediction_rows)
            if row["algorithm"] == algorithm
        ]
        latency_axis.scatter(
            actual[selected],
            predicted[selected],
            s=3.8,
            alpha=0.62,
            color=style["color"],
            marker=style["marker"],
            linewidths=0,
            zorder=3,
        )
    lower = min(float(actual.min()), float(predicted.min())) * 0.8
    upper = max(float(actual.max()), float(predicted.max())) * 1.25
    latency_axis.plot(
        [lower, upper],
        [lower, upper],
        color="#555555",
        linewidth=0.6,
        linestyle="--",
        zorder=1,
    )
    latency_axis.set_xscale("log")
    latency_axis.set_yscale("log")
    latency_axis.set_xlim(lower, upper)
    latency_axis.set_ylim(lower, upper)
    latency_axis.set_xlabel(r"ProtoBridge latency ($\mu$s)")
    latency_axis.set_ylabel(r"Surrogate latency ($\mu$s)")
    latency_axis.set_title("(a) Latency prediction", pad=2)
    latency_axis.grid(True, which="major", alpha=0.2, linewidth=0.3)
    latency_axis.set_axisbelow(True)
    latency_axis.spines["top"].set_visible(False)
    latency_axis.spines["right"].set_visible(False)
    latency_axis.tick_params(length=1.8, width=0.4, pad=1.0)
    mape = np.mean(np.abs(predicted - actual) / actual) * 100.0
    p95 = np.percentile(np.abs(predicted - actual) / actual, 95) * 100.0
    latency_axis.text(
        0.97,
        0.04,
        f"MAPE {mape:.1f}%\nP95 {p95:.1f}%",
        transform=latency_axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=4.4,
        bbox={
            "facecolor": "white",
            "edgecolor": "#BBBBBB",
            "boxstyle": "square,pad=0.18",
            "alpha": 0.9,
        },
    )

    groups = defaultdict(list)
    for row in rank_rows:
        groups[(int(row["num_gpus"]), int(row["data_size"]))].append(row)

    rank_grid = outer[0, 1].subgridspec(2, 2, wspace=0.14, hspace=0.23)
    rank_axes = np.empty((2, 2), dtype=object)
    for row_index, num_gpus in enumerate(GPU_COUNTS):
        for column_index, data_size in enumerate(MESSAGE_SIZES):
            axis = figure.add_subplot(
                rank_grid[row_index, column_index],
                sharey=rank_axes[0, 0]
                if row_index + column_index > 0
                else None,
            )
            rank_axes[row_index, column_index] = axis
            selected = sorted(
                groups[(num_gpus, data_size)],
                key=lambda row: int(row["protobridge_rank"]),
            )
            x = [int(row["protobridge_rank"]) for row in selected]
            y = [float(row["surrogate_rank"]) for row in selected]
            colors = [
                ALGORITHM_STYLES[row["algorithm"]]["color"]
                for row in selected
            ]
            axis.bar(x, y, width=0.92, color=colors, linewidth=0)
            axis.plot(
                [1, len(selected)],
                [1, len(selected)],
                color="#555555",
                linewidth=0.5,
                linestyle="--",
            )
            axis.set_xlim(0.5, len(selected) + 0.5)
            axis.set_ylim(0, 68)
            axis.set_xticks([1, len(selected) // 2, len(selected)])
            axis.set_yticks([1, 32, 64])
            finish_axis(axis)
            if row_index == 0:
                prefix = "(b) " if column_index == 0 else ""
                axis.set_title(prefix + SIZE_LABELS[data_size], pad=1.5)
            if column_index == 0:
                axis.set_ylabel(f"{num_gpus} GPUs\nRank", labelpad=1.2)
            else:
                axis.tick_params(labelleft=False)

    figure.text(
        0.79,
        0.035,
        "ProtoBridge rank",
        ha="center",
        va="bottom",
        fontsize=5.2,
    )
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=style["color"],
            marker=style["marker"],
            linestyle="none",
            markersize=3.0,
            label=style["label"],
        )
        for style in ALGORITHM_STYLES.values()
    ]
    legend_handles.append(
        Line2D(
            [0],
            [0],
            color="#555555",
            linestyle="--",
            linewidth=0.6,
            label="$y=x$",
        )
    )
    figure.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=4,
        frameon=False,
        columnspacing=0.65,
        handlelength=0.9,
        handletextpad=0.25,
    )
    figure.savefig(OUTPUT, dpi=300)
    plt.close(figure)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
