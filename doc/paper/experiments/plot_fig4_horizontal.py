#!/usr/bin/env python3
"""Render the surrogate fidelity figure as a single-column composite."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PAPER = Path(__file__).resolve().parents[1]
EXP3_MODELS = (
    PAPER / "experiments/exp3_surrogate/parsed/exp3_2_model_eval.csv"
)
EXP3_GROUPS = (
    PAPER / "experiments/exp3_surrogate/parsed/exp3_3_generalization.csv"
)
OUTPUT = PAPER / "figures/fig4-mechanism-surrogate-horizontal.pdf"

COLORS = {
    "latbw": "#8C8C8C",
    "surrogate": "#00796B",
    "rf": "#3B6FB6",
    "xgb": "#B5475A",
    "mlp": "#7D4E8C",
}


def finish_axis(axis: plt.Axes) -> None:
    axis.grid(True, axis="y", alpha=0.22, linewidth=0.35)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(length=2.0, width=0.45, pad=1.2)


def model_panel(axis: plt.Axes) -> None:
    data = pd.read_csv(EXP3_MODELS)
    data = data[data.model != "BW-only"].copy()
    labels = {
        "Phase-aware": "L-B",
        "Factorized": "Surr.",
        "RF": "RF",
        "XGBoost": "XGB",
        "MLP": "MLP",
    }
    colors = {
        "Phase-aware": COLORS["latbw"],
        "Factorized": COLORS["surrogate"],
        "RF": COLORS["rf"],
        "XGBoost": COLORS["xgb"],
        "MLP": COLORS["mlp"],
    }
    x = np.arange(len(data))
    bars = axis.bar(
        x,
        data.mape,
        width=0.72,
        color=[colors[name] for name in data.model],
        zorder=3,
    )
    ymax = data.mape.max() * 1.2
    for bar, value, name in zip(bars, data.mape, data.model):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015 * ymax,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=4.0,
            fontweight="bold" if name == "Factorized" else "normal",
        )
    axis.set_ylim(0, ymax)
    axis.set_xticks(x, [labels[name] for name in data.model])
    axis.get_xticklabels()[1].set_fontweight("bold")
    axis.set_ylabel("MAPE (%)")
    axis.set_title("(a) Error and ranking", pad=1.5)
    finish_axis(axis)
    rank_axis = axis.twinx()
    rank_axis.plot(
        x,
        100.0 * data.ranking_accuracy,
        color="#222222",
        marker="D",
        markersize=2.2,
        markerfacecolor="white",
        markeredgewidth=0.55,
        linewidth=0.7,
        label="Rank acc.",
        zorder=4,
    )
    rank_axis.set_ylim(0, 100)
    rank_axis.set_yticks([0, 50, 100])
    rank_axis.set_ylabel("Rank acc. (%)", labelpad=1.5)
    rank_axis.spines["top"].set_visible(False)
    rank_axis.tick_params(length=2.0, width=0.45, pad=1.0)
    rank_axis.legend(
        loc="upper right",
        frameon=False,
        handlelength=0.9,
        handletextpad=0.25,
        borderaxespad=0.15,
    )


def generalization_panel(axis: plt.Axes) -> None:
    data = pd.read_csv(EXP3_GROUPS)
    data = data[data.split != "leave-16gpu-out"].copy()
    labels = {
        "leave-ring-out": "Ring",
        "leave-tree-out": "Tree",
        "leave-8gpu-out": "8G",
        "leave-high-ber-out": "BER",
    }
    x = np.arange(len(data))
    series = (
        ("surrogate_mape", "Surr.", COLORS["surrogate"]),
        ("rf_mape", "RF", COLORS["rf"]),
        ("xgb_mape", "XGB", COLORS["xgb"]),
        ("mlp_mape", "MLP", COLORS["mlp"]),
    )
    width = 0.19
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2) * width
    finite_values = np.concatenate(
        [
            data[column].to_numpy()[np.isfinite(data[column].to_numpy())]
            for column, _, _ in series
        ]
    )
    ymax = finite_values.max() * 1.25
    for series_index, (column, label, color) in enumerate(series):
        values = data[column].to_numpy()
        display_values = np.where(np.isfinite(values), values, ymax * 0.90)
        bars = axis.bar(
            x + offsets[series_index],
            display_values,
            color=color,
            width=width,
            label=label,
            zorder=3,
        )
        for bar, value in zip(bars, values):
            if not np.isfinite(value):
                bar.set_facecolor("none")
                bar.set_edgecolor(color)
                bar.set_hatch("///")
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    ymax * 0.92,
                    "overflow",
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=3.9,
                    color=color,
                )
    for position, value in zip(x + offsets[0], data.surrogate_mape):
        axis.text(
            position,
            value + 0.8,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=3.9,
            fontweight="bold",
            color=COLORS["surrogate"],
        )
    axis.set_ylim(0, ymax)
    axis.set_xticks(x, [labels[name] for name in data.split])
    axis.set_ylabel("MAPE (%)")
    axis.set_title("(b) Held-out groups", pad=1.5)
    finish_axis(axis)


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 4.8,
            "axes.labelsize": 5.0,
            "axes.titlesize": 5.4,
            "xtick.labelsize": 4.4,
            "ytick.labelsize": 4.4,
            "legend.fontsize": 4.2,
            "axes.linewidth": 0.45,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(3.45, 1.42))
    model_panel(axes[0])
    generalization_panel(axes[1])
    general_handles, general_labels = axes[1].get_legend_handles_labels()
    figure.legend(
        general_handles,
        general_labels,
        loc="upper center",
        bbox_to_anchor=(0.74, 0.995),
        ncol=4,
        frameon=False,
        columnspacing=0.25,
        handlelength=0.9,
        handletextpad=0.2,
        borderaxespad=0,
    )
    figure.subplots_adjust(
        left=0.095,
        right=0.985,
        bottom=0.18,
        top=0.76,
        wspace=0.58,
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=300)
    plt.close(figure)


if __name__ == "__main__":
    main()
