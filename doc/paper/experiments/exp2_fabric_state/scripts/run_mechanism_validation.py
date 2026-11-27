#!/usr/bin/env python3
"""Run deterministic packet-mechanism checks and compare with independent oracles."""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SCRIPT = Path(__file__).resolve()
EXP_ROOT = SCRIPT.parents[1]
REPO_ROOT = SCRIPT.parents[5]
RAW_PATH = EXP_ROOT / "parsed" / "mechanism_validation_raw.csv"
RESULT_PATH = EXP_ROOT / "parsed" / "mechanism_validation_results.csv"
SUMMARY_PATH = EXP_ROOT / "reports" / "mechanism_validation_summary.csv"
FIGURE_PATH = EXP_ROOT / "figures" / "mechanism_validation.pdf"
FABRIC_HEADER_BYTES = 39
PPP_HEADER_BYTES = 2
WIRE_HEADER_BYTES = FABRIC_HEADER_BYTES + PPP_HEADER_BYTES


def ns_round(seconds: float) -> float:
    """Match ns-3's nanosecond time resolution for serialization delays."""
    return round(seconds * 1e9) * 1e-9


def wire_time(payload_bytes: int, rate_bps: float) -> float:
    return ns_round((payload_bytes + WIRE_HEADER_BYTES) * 8 / rate_bps)


def link_oracle(row: dict[str, str]) -> float:
    rate = float(row["rate_gbps"]) * 1e9
    delay = float(row["delay_ns"]) * 1e-9
    return delay + wire_time(int(row["payload_bytes"]), rate)


def credit_oracle(row: dict[str, str]) -> float:
    rate = float(row["rate_gbps"]) * 1e9
    delay = float(row["delay_ns"]) * 1e-9
    payload = int(row["payload_bytes"])
    packet_count = int(row["packet_count"])
    credits = int(row["credits"])
    data_tx = wire_time(payload, rate)
    credit_tx = ns_round(WIRE_HEADER_BYTES * 8 / rate)

    starts: list[float] = []
    for packet in range(packet_count):
        start = starts[-1] + data_tx if starts else 0.0
        if packet >= credits:
            credit_return = starts[packet - credits] + data_tx + 2 * delay + credit_tx
            start = max(start, credit_return)
        starts.append(start)
    completion = starts[-1] + data_tx + delay
    return payload * packet_count / completion


def contention_oracle(row: dict[str, str]) -> float:
    rate = float(row["rate_gbps"]) * 1e9
    delay = float(row["delay_ns"]) * 1e-9
    payload = int(row["payload_bytes"])
    packets_per_flow = int(row["packet_count"])
    data_tx = wire_time(payload, rate)
    output_packets = packets_per_flow if row["scenario"] == "disjoint_outputs" else 2 * packets_per_flow
    completion = (output_packets + 1) * data_tx + 2 * delay
    return 2 * payload * packets_per_flow / completion


def fec_oracle(row: dict[str, str]) -> float:
    ber = float(row["input_value"])
    symbol_error = 1.0 - (1.0 - ber) ** 10
    return math.fsum(
        math.exp(
            math.lgamma(545)
            - math.lgamma(errors + 1)
            - math.lgamma(545 - errors)
            + errors * math.log(symbol_error)
            + (544 - errors) * math.log1p(-symbol_error)
        )
        for errors in range(16, 545)
    )


def oracle(row: dict[str, str]) -> float:
    mechanism = row["mechanism"]
    if mechanism == "link":
        return link_oracle(row)
    if mechanism == "credit":
        return credit_oracle(row)
    if mechanism == "contention":
        return contention_oracle(row)
    if mechanism == "fec":
        return fec_oracle(row)
    if mechanism == "fec_wire":
        payload = int(row["payload_bytes"])
        codewords = math.ceil(payload * 8 / (514 * 10))
        return math.ceil(codewords * 544 * 10 / 8)
    if mechanism == "retry":
        return 5.0 if row["scenario"] == "gbn" else 1.0
    if mechanism == "retry_buffer":
        return 2.0
    raise ValueError(f"No oracle for {mechanism}")


def run_harness(skip_build: bool) -> None:
    if not skip_build:
        subprocess.run(
            [str(REPO_ROOT / "ns3"), "build", "mechanism-validation"],
            cwd=REPO_ROOT,
            check=True,
        )
    binary = REPO_ROOT / "build" / "scratch" / "ns3.47-mechanism-validation"
    completed = subprocess.run(
        [str(binary)],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    RAW_PATH.write_text(completed.stdout, encoding="ascii")


def annotate() -> list[dict[str, str | float]]:
    with RAW_PATH.open(newline="", encoding="ascii") as source:
        rows = list(csv.DictReader(source))

    annotated: list[dict[str, str | float]] = []
    for row in rows:
        simulated = float(row["simulated"])
        expected = oracle(row)
        scale = max(abs(expected), 1e-30)
        relative_error = abs(simulated - expected) / scale * 100.0
        annotated.append(
            {
                **row,
                "simulated": simulated,
                "oracle": expected,
                "absolute_error": abs(simulated - expected),
                "relative_error_pct": relative_error,
            }
        )

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULT_PATH.open("w", newline="", encoding="ascii") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(annotated[0]))
        writer.writeheader()
        writer.writerows(annotated)
    return annotated


def write_summary(
    rows: list[dict[str, str | float]],
) -> dict[str, tuple[int, str, float, float]]:
    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["mechanism"])].append(
            (float(row["relative_error_pct"]), float(row["absolute_error"]))
        )

    summary: dict[str, tuple[int, str, float, float]] = {}
    for mechanism, errors in grouped.items():
        metric = "absolute_probability" if mechanism == "fec" else "relative_error_pct"
        index = 1 if mechanism == "fec" else 0
        values = [error[index] for error in errors]
        summary[mechanism] = (len(errors), metric, float(np.mean(values)), max(values))
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", newline="", encoding="ascii") as destination:
        writer = csv.writer(destination)
        writer.writerow(
            ["mechanism", "cases", "metric", "mean_error", "max_error"]
        )
        for mechanism, values in summary.items():
            writer.writerow([mechanism, *values])
    return summary


def plot(rows: list[dict[str, str | float]]) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 7.0,
            "axes.labelsize": 7.0,
            "axes.titlesize": 7.2,
            "legend.fontsize": 6.1,
            "xtick.labelsize": 6.3,
            "ytick.labelsize": 6.3,
            "axes.linewidth": 0.65,
            "lines.linewidth": 1.15,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(3.45, 3.10))
    ax_link, ax_credit, ax_contention, ax_fec = axes.flat

    link = [row for row in rows if row["mechanism"] == "link"]
    expected_us = np.array([float(row["oracle"]) * 1e6 for row in link])
    simulated_us = np.array([float(row["simulated"]) * 1e6 for row in link])
    bounds = [expected_us.min() * 0.82, expected_us.max() * 1.18]
    ax_link.plot(bounds, bounds, color="#555555", linestyle="--", label="Oracle")
    ax_link.scatter(expected_us, simulated_us, s=13, color="#1772b4", edgecolor="white", linewidth=0.3)
    ax_link.set_xscale("log")
    ax_link.set_yscale("log")
    ax_link.set_xlim(bounds)
    ax_link.set_ylim(bounds)
    ax_link.set_xlabel("Oracle latency ($\mu$s)")
    ax_link.set_ylabel("Simulated latency ($\mu$s)")
    ax_link.set_title("(a) Link timing")

    credit = [
        row
        for row in rows
        if row["mechanism"] == "credit" and row["scenario"] == "window"
    ]
    colors = {100: "#1772b4", 1000: "#d95f02", 5000: "#24935c"}
    payload_rate = 100e9 / 8
    for delay_ns in sorted({int(str(row["delay_ns"])) for row in credit}):
        subset = sorted(
            [row for row in credit if int(str(row["delay_ns"])) == delay_ns],
            key=lambda row: int(str(row["credits"])),
        )
        credits = [int(str(row["credits"])) for row in subset]
        simulated = [float(row["simulated"]) / payload_rate for row in subset]
        expected = [float(row["oracle"]) / payload_rate for row in subset]
        color = colors[delay_ns]
        ax_credit.plot(credits, expected, color=color, linestyle="--")
        ax_credit.plot(credits, simulated, color=color, marker="o", markersize=2.7,
                       label=f"{delay_ns / 1000:g} $\mu$s")
    ax_credit.set_xscale("log", base=2)
    ax_credit.set_xticks([1, 2, 4, 8, 16, 32])
    ax_credit.set_xticklabels(["1", "2", "4", "8", "16", "32"])
    ax_credit.set_ylim(0, 1.06)
    ax_credit.set_xlabel("Credit window (packets)")
    ax_credit.set_ylabel("Goodput / link rate")
    ax_credit.set_title("(b) Credit window")
    ax_credit.legend(title="One-way delay", title_fontsize=6.1, frameon=False, ncol=1,
                     loc="lower right")

    contention = [
        row
        for row in rows
        if row["mechanism"] == "contention"
        and int(str(row["packet_count"])) == 1024
    ]
    order = ["disjoint_outputs", "shared_output"]
    x = np.arange(2)
    sim = []
    expected = []
    for scenario in order:
        row = next(item for item in contention if item["scenario"] == scenario)
        sim.append(float(row["simulated"]) / payload_rate)
        expected.append(float(row["oracle"]) / payload_rate)
    width = 0.34
    ax_contention.bar(x - width / 2, expected, width, color="white", edgecolor="#555555",
                      hatch="////", linewidth=0.7, label="Oracle")
    ax_contention.bar(x + width / 2, sim, width, color="#1772b4", edgecolor="#1772b4",
                      linewidth=0.7, label="ProtoBridge")
    ax_contention.set_xticks(x, ["Disjoint", "Shared"])
    ax_contention.set_ylim(0, 2.15)
    ax_contention.set_ylabel("Aggregate goodput / rate")
    ax_contention.set_title("(c) Output contention")
    ax_contention.legend(frameon=False, loc="upper right")

    fec = sorted(
        [row for row in rows if row["mechanism"] == "fec"],
        key=lambda row: float(row["input_value"]),
    )
    positive_fec = [row for row in fec if float(row["simulated"]) > 0.0]
    ber = np.array([float(row["input_value"]) for row in positive_fec])
    simulated = np.array([float(row["simulated"]) for row in positive_fec])
    expected = np.array([float(row["oracle"]) for row in positive_fec])
    ax_fec.plot(ber, expected, color="#555555", linestyle="--", label="Binomial oracle")
    ax_fec.plot(ber, simulated, color="#8f3f71", marker="o", markersize=2.7,
                label="ProtoBridge")
    ax_fec.set_xscale("log")
    ax_fec.set_yscale("log")
    ax_fec.set_xlabel("Pre-FEC BER")
    ax_fec.set_ylabel("Uncorrectable probability")
    ax_fec.set_title("(d) RS(544,514,15)")
    ax_fec.legend(frameon=False, loc="lower right")

    for axis in axes.flat:
        axis.grid(axis="y", color="#d9d9d9", linewidth=0.4, alpha=0.75)
        axis.tick_params(length=2.2, width=0.55)
    fig.tight_layout(pad=0.45, h_pad=0.8, w_pad=0.8)
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, bbox_inches="tight")
    plt.close(fig)


def verify(rows: list[dict[str, str | float]]) -> None:
    failures = [
        row
        for row in rows
        if (
            str(row["mechanism"]) == "fec"
            and float(row["absolute_error"]) > 5e-13
        )
        or (
            str(row["mechanism"]) != "fec"
            and float(row["relative_error_pct"]) > 1e-6
        )
    ]
    if failures:
        details = ", ".join(
            f"{row['mechanism']}/{row['case_id']}={float(row['relative_error_pct']):.3g}%"
            for row in failures
        )
        raise RuntimeError(f"Mechanism-oracle mismatch: {details}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-build", action="store_true")
    arguments = parser.parse_args()
    run_harness(arguments.skip_build)
    rows = annotate()
    summary = write_summary(rows)
    verify(rows)
    plot(rows)
    for mechanism, (cases, metric, mean_error, max_error) in summary.items():
        print(
            f"{mechanism:14s} cases={cases:2d} "
            f"metric={metric:20s} mean={mean_error:.3e} max={max_error:.3e}"
        )
    print(f"figure: {FIGURE_PATH}")


if __name__ == "__main__":
    main()
