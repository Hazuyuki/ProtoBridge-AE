#!/usr/bin/env python3
"""Plot one rank bar for each surrogate-evaluation configuration."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
PREDICTIONS = (
    EXPERIMENT_DIR / "parsed" / "exp3_surrogate_vs_protobridge_640.csv"
)
RANK_DATA = EXPERIMENT_DIR / "parsed" / "exp3_surrogate_rank_comparison_640.csv"
OUTPUT = EXPERIMENT_DIR / "figures" / "exp3_ranking_accuracy.pdf"

GPU_COUNTS = [8, 16]
MESSAGE_SIZES = [1048576, 268435456]
SIZE_LABELS = {
    1048576: "1 MB",
    268435456: "256 MB",
}
ALGORITHM_COLORS = {
    "ring": "#0072B2",
    "tree": "#D55E00",
    "nvls": "#009E73",
}


def average_ranks(values):
    """Return one-based average ranks, assigning rank 1 to the lowest value."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average = (start + 1 + end) / 2.0
        for position in range(start, end):
            ranks[order[position]] = average
        start = end
    return ranks


def main():
    with PREDICTIONS.open() as source:
        rows = list(csv.DictReader(source))

    groups = defaultdict(list)
    for row in rows:
        groups[(int(row["num_gpus"]), int(row["data_size"]))].append(row)

    for group_rows in groups.values():
        actual_order = sorted(
            range(len(group_rows)),
            key=lambda index: (
                float(group_rows[index]["protobridge_us"]),
                group_rows[index]["config_id"],
            ),
        )
        for rank, index in enumerate(actual_order, start=1):
            group_rows[index]["protobridge_rank"] = rank

        predicted = [float(row["surrogate_us"]) for row in group_rows]
        predicted_ranks = average_ranks(predicted)
        for row, rank in zip(group_rows, predicted_ranks):
            row["surrogate_rank"] = rank

    rank_fields = list(rows[0].keys())
    with RANK_DATA.open("w", newline="") as destination:
        writer = csv.DictWriter(
            destination, fieldnames=rank_fields, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)

    plt.rcParams.update({
        "font.size": 7.2,
        "axes.labelsize": 7.5,
        "axes.titlesize": 7.5,
        "legend.fontsize": 7,
        "xtick.labelsize": 6.3,
        "ytick.labelsize": 6.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(
        len(GPU_COUNTS), len(MESSAGE_SIZES), figsize=(3.35, 2.65),
        sharey=True,
    )
    for row_index, num_gpus in enumerate(GPU_COUNTS):
        for column_index, data_size in enumerate(MESSAGE_SIZES):
            axis = axes[row_index, column_index]
            selected = sorted(
                groups[(num_gpus, data_size)],
                key=lambda row: int(row["protobridge_rank"]),
            )
            x = [int(row["protobridge_rank"]) for row in selected]
            y = [float(row["surrogate_rank"]) for row in selected]
            colors = [ALGORITHM_COLORS[row["algorithm"]] for row in selected]
            axis.bar(x, y, width=0.92, color=colors, linewidth=0)
            axis.plot(
                [1, len(selected)], [1, len(selected)],
                color="#555555", linewidth=0.75, linestyle="--",
            )
            axis.set_xlim(0.5, len(selected) + 0.5)
            axis.set_ylim(0, 68)
            axis.set_xticks([1, len(selected) // 2, len(selected)])
            axis.set_yticks([1, 16, 32, 48, 64])
            axis.grid(True, axis="y", alpha=0.18, linewidth=0.4)
            axis.set_axisbelow(True)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            if row_index == 0:
                axis.set_title(SIZE_LABELS[data_size], pad=2)
            if column_index == 0:
                axis.set_ylabel(f"{num_gpus} GPUs\nSurrogate rank")

    legend = [
        Patch(facecolor=ALGORITHM_COLORS["ring"], label="Ring"),
        Patch(facecolor=ALGORITHM_COLORS["tree"], label="Tree"),
        Patch(facecolor=ALGORITHM_COLORS["nvls"], label="NVLS"),
        plt.Line2D([0], [0], color="#555555", linestyle="--", label="$y=x$"),
    ]
    fig.legend(
        handles=legend, loc="upper center", ncol=4, frameon=False,
        bbox_to_anchor=(0.5, 1.01), columnspacing=0.8, handlelength=1.0,
        handletextpad=0.4,
    )
    fig.supxlabel("ProtoBridge rank", y=0.01, fontsize=7.8)
    fig.subplots_adjust(
        left=0.14, right=0.99, bottom=0.17, top=0.82,
        wspace=0.15, hspace=0.22,
    )
    fig.savefig(OUTPUT, dpi=300)
    plt.close(fig)
    print(f"Saved {RANK_DATA}")
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
