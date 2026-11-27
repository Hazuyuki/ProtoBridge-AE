#!/usr/bin/env python3
"""Validate each surrogate mechanism and quantify leave-one-term-out error."""

from __future__ import annotations

import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT = Path(__file__).resolve()
EXP_ROOT = SCRIPT.parents[1]
PAPER_ROOT = SCRIPT.parents[3]
MECHANISM_RESULTS = (
    PAPER_ROOT
    / "experiments/exp2_fabric_state/parsed/mechanism_validation_results.csv"
)
OPERATION_RESULTS = EXP_ROOT / "parsed/results.csv"
CONTENTION_RESULTS = (
    EXP_ROOT / "parsed/exp3_contention_surrogate_audit.csv"
)
VALIDATION_CSV = EXP_ROOT / "parsed/exp3_mechanism_formula_validation.csv"
ABLATION_CSV = EXP_ROOT / "parsed/exp3_mechanism_ablation.csv"
VALIDATION_FIGURE = EXP_ROOT / "figures/exp3_mechanism_formula_validation.pdf"
ABLATION_FIGURE = EXP_ROOT / "figures/exp3_mechanism_ablation.pdf"
SIZES = [1, 4, 16, 64, 256]
WIRE_HEADER_BYTES = 41

sys.path.insert(0, str(PAPER_ROOT / "experiments"))
from whitebox_surrogate_v2 import make_surrogate  # noqa: E402


def mape(observed: list[float], predicted: list[float]) -> float:
    return float(
        np.mean(
            np.abs(np.asarray(predicted) - np.asarray(observed))
            / np.asarray(observed)
            * 100.0
        )
    )


def wire_time(payload_bytes: int, rate_bps: float) -> float:
    """Match ns-3's nanosecond resolution for packet serialization."""
    return round(
        (payload_bytes + WIRE_HEADER_BYTES) * 8 / rate_bps * 1e9
    ) * 1e-9


def load_microbenchmarks() -> list[dict[str, str]]:
    with MECHANISM_RESULTS.open(newline="", encoding="ascii") as source:
        return list(csv.DictReader(source))


def load_operation_means() -> dict[tuple[str, int], float]:
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    pattern = re.compile(
        r"e3m_(\w+)_s(\d+)_cr(\d+)_ber([\d.]+)_r(\d+)"
    )
    with OPERATION_RESULTS.open(newline="", encoding="ascii") as source:
        for row in csv.DictReader(source):
            match = pattern.fullmatch(row["config_id"])
            if not match or row["status"] != "complete":
                continue
            grouped[(match.group(1), int(match.group(2)))].append(
                float(row["simTimeUs"])
            )
    return {
        key: float(np.mean(values))
        for key, values in grouped.items()
    }


def load_contention_runs() -> list[dict[str, str]]:
    with CONTENTION_RESULTS.open(newline="", encoding="ascii") as source:
        return list(csv.DictReader(source))


def credit_rows(microbenchmarks: list[dict[str, str]]) -> list[dict[str, float]]:
    rows = []
    for row in microbenchmarks:
        if row["mechanism"] != "credit" or row["scenario"] != "size_sweep":
            continue
        rate = float(row["rate_gbps"]) * 1e9
        delay = float(row["delay_ns"]) * 1e-9
        payload = int(row["payload_bytes"])
        packets = int(row["packet_count"])
        credits = int(row["credits"])
        packet_time = wire_time(payload, rate)
        credit_time = wire_time(0, rate)
        serial_latency = packets * packet_time
        base_latency = serial_latency + delay
        observed_latency = packets * payload / float(row["simulated"])
        credit_bdp = (packet_time + 2 * delay + credit_time) / packet_time
        credit_factor = max(1.0, credit_bdp / credits)
        formula_latency = serial_latency * credit_factor + delay
        rows.append(
            {
                "mechanism": "Credit pressure",
                "size_mib": packets * payload / 1024**2,
                "observed": observed_latency / base_latency,
                "formula": formula_latency / base_latency,
                "without_term": 1.0,
            }
        )
    return sorted(rows, key=lambda row: row["size_mib"])


def fec_rows(microbenchmarks: list[dict[str, str]]) -> list[dict[str, float]]:
    rows = []
    for row in microbenchmarks:
        if row["mechanism"] != "fec_wire" or row["scenario"] != "size_sweep":
            continue
        payload = int(row["payload_bytes"])
        codewords = math.ceil(payload * 8 / (514 * 10))
        formula_bytes = math.ceil(codewords * 544 * 10 / 8)
        rows.append(
            {
                "mechanism": "FEC coding",
                "size_mib": payload / 1024**2,
                "observed": float(row["simulated"]) / payload,
                "formula": formula_bytes / payload,
                "without_term": 1.0,
            }
        )
    return sorted(rows, key=lambda row: row["size_mib"])


def retry_rows(operation_means: dict[tuple[str, int], float]) -> list[dict[str, float]]:
    model = make_surrogate("tree")
    rows = []
    for size_mib in SIZES:
        size = size_mib * 1024**2
        observed = (
            operation_means[("retry", size)]
            / operation_means[("retry_base", size)]
        )
        common = dict(
            data_bytes=size,
            num_gpus=8,
            algo="tree",
            credits=128,
            startup_us=15.0,
            fec_enabled=True,
            fec_n=550,
            fec_k=514,
            fec_t=18,
        )
        base = model.predict(**common)
        formula = model.predict(
            **common,
            ber=1e-3,
            llr_enabled=True,
            retry_mode="sack",
        )
        rows.append(
            {
                "mechanism": "High-BER retry",
                "size_mib": size_mib,
                "observed": observed,
                "formula": formula / base,
                "without_term": 1.0,
            }
        )
    return rows


def contention_rows(
    contention_runs: list[dict[str, str]],
) -> list[dict[str, float]]:
    rows = []
    for row in contention_runs:
        if (
            not math.isclose(float(row["offered_load"]), 0.10)
            or int(row["burst_packets"]) != 1
        ):
            continue
        baseline = float(row["baseline_us"])
        rows.append(
            {
                "mechanism": "Output contention",
                "size_mib": float(row["size_mib"]),
                "observed": float(row["simulated_us"]) / baseline,
                "formula": float(row["formula_us"]) / baseline,
                "without_term": 1.0,
            }
        )
    rows.sort(key=lambda row: row["size_mib"])
    if [row["size_mib"] for row in rows] != [float(size) for size in SIZES]:
        raise ValueError("Static-contention results do not cover the size sweep")
    return rows


def write_csvs(rows: list[dict[str, float]]) -> list[dict[str, float]]:
    VALIDATION_CSV.parent.mkdir(parents=True, exist_ok=True)
    with VALIDATION_CSV.open("w", newline="", encoding="ascii") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    ablation = []
    mechanisms = list(dict.fromkeys(row["mechanism"] for row in rows))
    for mechanism in mechanisms:
        subset = [row for row in rows if row["mechanism"] == mechanism]
        observed = [row["observed"] for row in subset]
        formula = [row["formula"] for row in subset]
        without = [row["without_term"] for row in subset]
        ablation.append(
            {
                "mechanism": mechanism,
                "full_mape_pct": mape(observed, formula),
                "without_term_mape_pct": mape(observed, without),
                "points": len(subset),
            }
        )
    with ABLATION_CSV.open("w", newline="", encoding="ascii") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(ablation[0]))
        writer.writeheader()
        writer.writerows(ablation)
    return ablation


def plot_validation(rows: list[dict[str, float]]) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 6.8,
            "axes.labelsize": 6.8,
            "axes.titlesize": 7.0,
            "legend.fontsize": 6.2,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "axes.linewidth": 0.65,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    mechanisms = [
        "Credit pressure",
        "FEC coding",
        "High-BER retry",
        "Output contention",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(3.45, 2.78))
    for index, (axis, mechanism) in enumerate(zip(axes.flat, mechanisms)):
        subset = [row for row in rows if row["mechanism"] == mechanism]
        x = [row["size_mib"] for row in subset]
        observed = [row["observed"] for row in subset]
        formula = [row["formula"] for row in subset]
        error = mape(observed, formula)
        positions = np.arange(len(x))
        axis.bar(
            positions,
            observed,
            color="#126E75",
            label="ProtoBridge",
            width=0.58,
        )
        axis.plot(
            positions,
            formula,
            color="#C77800",
            marker="o",
            markersize=2.8,
            linewidth=1.05,
            label="Surrogate",
        )
        axis.set_xticks(positions)
        axis.set_xticklabels([str(value) for value in SIZES])
        title = "10% contention" if mechanism == "Output contention" else mechanism
        axis.set_title(f"({chr(ord('a') + index)}) {title}")
        axis.text(
            0.97,
            0.93,
            f"{error:.1f}% MAPE",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=5.9,
            color="#4B5053",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78,
                  "pad": 0.5},
        )
        axis.grid(axis="y", color="#D8DBDD", linewidth=0.45)
        axis.tick_params(length=2.2, width=0.55)
        if index >= 2:
            axis.set_xlabel("Transfer size (MiB)")
        if index % 2 == 0:
            axis.set_ylabel("Normalized latency")
        if mechanism == "FEC coding":
            axis.set_ylabel("Wire bytes / data bytes")
            axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        if mechanism == "Credit pressure":
            axis.set_ylim(0.9, 4.2)
            axis.set_yticks([1.0, 2.0, 3.0, 4.0])
        elif mechanism == "FEC coding":
            axis.set_ylim(1.0, 1.08)
            axis.set_yticks([1.0, 1.04, 1.08])
        elif mechanism == "Output contention":
            axis.set_ylim(1.0, 1.13)
            axis.set_yticks([1.0, 1.05, 1.10])
        axis.margins(x=0.04, y=0.16)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
    )
    legend.get_texts()[0].set_fontstyle("italic")
    fig.tight_layout(rect=(0, 0, 1, 0.94), pad=0.45, h_pad=0.75, w_pad=0.72)
    VALIDATION_FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(VALIDATION_FIGURE, bbox_inches="tight")
    plt.close(fig)


def plot_ablation(rows: list[dict[str, float]]) -> None:
    mechanisms = [
        ("Credit pressure", "Credit"),
        ("FEC coding", "FEC"),
        ("High-BER retry", "Retry"),
        ("Output contention", "Contention"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(3.45, 2.72))
    width = 0.25
    positions = np.arange(len(SIZES))
    for index, (axis, (mechanism, title)) in enumerate(
        zip(axes.flat, mechanisms)
    ):
        subset = sorted(
            (row for row in rows if row["mechanism"] == mechanism),
            key=lambda row: row["size_mib"],
        )
        axis.bar(
            positions - width,
            [row["observed"] for row in subset],
            width,
            color="#126E75",
            label="ProtoBridge",
        )
        axis.bar(
            positions,
            [row["formula"] for row in subset],
            width,
            color="#C77800",
            hatch="//",
            label="Full surrogate",
        )
        axis.bar(
            positions + width,
            [row["without_term"] for row in subset],
            width,
            color="#888888",
            hatch="..",
            label="Term removed",
        )
        axis.set_title(f"({chr(ord('a') + index)}) {title}")
        axis.set_xticks(positions, [str(size) for size in SIZES])
        axis.grid(axis="y", color="#D8DBDD", linewidth=0.45)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(length=2.2, width=0.55)
        if index >= 2:
            axis.set_xlabel("Transfer size (MiB)")
        if index % 2 == 0:
            axis.set_ylabel("Normalized value")
        if mechanism == "Credit pressure":
            axis.set_ylim(0.0, 4.2)
        elif mechanism == "FEC coding":
            axis.set_ylim(0.0, 1.065)
        elif mechanism == "High-BER retry":
            axis.set_ylim(0.0, 1.46)
        elif mechanism == "Output contention":
            axis.set_ylim(0.0, 2.1)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94), pad=0.45, h_pad=0.75, w_pad=0.72)
    fig.savefig(ABLATION_FIGURE, bbox_inches="tight")
    plt.close(fig)


def main(*, render=True) -> None:
    microbenchmarks = load_microbenchmarks()
    operation_means = load_operation_means()
    contention_runs = load_contention_runs()
    rows = (
        credit_rows(microbenchmarks)
        + fec_rows(microbenchmarks)
        + retry_rows(operation_means)
        + contention_rows(contention_runs)
    )
    ablation = write_csvs(rows)
    if render:
        plot_validation(rows)
        plot_ablation(rows)
    for row in ablation:
        print(
            f"{row['mechanism']}: full={row['full_mape_pct']:.2f}% "
            f"without={row['without_term_mape_pct']:.2f}%"
        )
    print(f"validation: {VALIDATION_CSV}")
    print(f"ablation: {ABLATION_CSV}")


if __name__ == "__main__":
    main()
