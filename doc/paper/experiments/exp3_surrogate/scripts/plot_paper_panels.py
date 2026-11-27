#!/usr/bin/env python3
"""Render the paper's surrogate summary panels from archived metrics."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PARSED = ROOT / "parsed"
FIGURES = ROOT / "figures"

COLORS = {
    "Phase-aware": "#8C8C8C",
    "Factorized": "#00796B",
    "RF": "#3B6FB6",
    "XGBoost": "#B5475A",
    "MLP": "#7D4E8C",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.size": 7.2,
        "axes.labelsize": 7.4,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def finish_axis(axis: plt.Axes) -> None:
    axis.grid(True, alpha=0.22, linewidth=0.55, axis="y")
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def plot_model_comparison() -> None:
    data = pd.read_csv(PARSED / "exp3_2_model_eval.csv")
    data = data[data.model != "BW-only"].copy()
    labels = {
        "Phase-aware": "Lat.-BW",
        "Factorized": "Surrogate",
        "RF": "RF",
        "XGBoost": "XGBoost",
        "MLP": "MLP",
    }

    fig, axis = plt.subplots(figsize=(3.35, 2.25))
    x = np.arange(len(data))
    bars = axis.bar(
        x, data.mape, width=0.72,
        color=[COLORS[name] for name in data.model], zorder=3)
    axis.set_xticks(x)
    axis.set_xticklabels([labels[name] for name in data.model])
    axis.set_ylabel("MAPE (%)")
    axis.set_ylim(0, data.mape.max() * 1.18)
    for bar, value, name in zip(bars, data.mape, data.model):
        axis.text(
            bar.get_x() + bar.get_width() / 2, value, f"{value:.1f}%",
            ha="center", va="bottom", fontsize=6.2,
            fontweight=("bold" if name == "Factorized" else "normal"))
    for label, name in zip(axis.get_xticklabels(), data.model):
        if name == "Factorized":
            label.set_fontweight("bold")
    finish_axis(axis)
    fig.subplots_adjust(left=0.16, right=0.99, bottom=0.18, top=0.97)
    fig.savefig(FIGURES / "exp3_2_model_comparison.pdf", dpi=300)
    plt.close(fig)


def plot_generalization() -> None:
    data = pd.read_csv(PARSED / "exp3_3_generalization.csv")
    data = data[data.split != "leave-16gpu-out"].copy()
    labels = {
        "leave-ring-out": "Ring",
        "leave-tree-out": "Tree",
        "leave-8gpu-out": "8 GPUs",
        "leave-high-ber-out": "High BER",
    }

    fig, axis = plt.subplots(figsize=(3.35, 2.25))
    x = np.arange(len(data))
    width = 0.25
    series = (
        ("surrogate_mape", "Surrogate", "#00796B", -width),
        ("rf_mape", "RF", "#3B6FB6", 0.0),
        ("xgb_mape", "XGBoost", "#B5475A", width),
    )
    for column, label, color, offset in series:
        axis.bar(x + offset, data[column], width, label=label,
                 color=color, zorder=3)
        for position, value in zip(x + offset, data[column]):
            axis.text(
                position, value + 0.5, f"{value:.1f}", ha="center",
                va="bottom", rotation=90, fontsize=5.7,
                fontweight=("bold" if column == "surrogate_mape" else "normal"))
    axis.set_xticks(x)
    axis.set_xticklabels([labels[name] for name in data.split])
    axis.set_ylabel("MAPE (%)")
    axis.set_ylim(
        0,
        data[["surrogate_mape", "rf_mape", "xgb_mape"]].to_numpy().max()
        * 1.18,
    )
    axis.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3,
        frameon=False, columnspacing=0.8, handletextpad=0.3,
        borderaxespad=0.0)
    finish_axis(axis)
    fig.subplots_adjust(left=0.16, right=0.99, bottom=0.18, top=0.84)
    fig.savefig(FIGURES / "exp3_3_generalization.pdf", dpi=300)
    plt.close(fig)


def main() -> None:
    setup_style()
    plot_model_comparison()
    plot_generalization()


if __name__ == "__main__":
    main()
