#!/usr/bin/env python3
"""Merge, validate, summarize, and plot the Exp. 1.4 UB calibration."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt


COLLECTIVES = ("allreduce", "allgather", "reducescatter")
COLLECTIVE_LABELS = {
    "allreduce": "AllReduce",
    "allgather": "AllGather",
    "reducescatter": "ReduceScatter",
}


def parse_size(text: str) -> int:
    value = text.strip().upper()
    for suffix, multiplier in (
        ("GB", 1024**3),
        ("MB", 1024**2),
        ("KB", 1024),
        ("B", 1),
    ):
        if value.endswith(suffix):
            return int(float(value[: -len(suffix)]) * multiplier)
    return int(value)


def format_size(value: int) -> str:
    for suffix, multiplier in (("GB", 1024**3), ("MB", 1024**2), ("KB", 1024)):
        if value >= multiplier and value % multiplier == 0:
            return f"{value // multiplier}{suffix}"
    return f"{value}B"


def read_rows(paths: Iterable[Path], latency_field: str) -> dict[tuple[str, int], dict[str, str]]:
    merged: dict[tuple[str, int], dict[str, str]] = {}
    for path in paths:
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                collective = row["collective"].strip().lower()
                size = int(row["data_size_bytes"])
                status = row.get("status", "complete").strip().lower()
                if status != "complete":
                    raise ValueError(f"incomplete result in {path}: {collective} {format_size(size)}")
                latency = float(row[latency_field])
                if not math.isfinite(latency):
                    raise ValueError(f"invalid latency in {path}: {collective} {format_size(size)}")
                key = (collective, size)
                if key in merged:
                    previous = float(merged[key][latency_field])
                    if not math.isclose(previous, latency, rel_tol=1e-9, abs_tol=1e-9):
                        raise ValueError(f"conflicting duplicate for {collective} {format_size(size)}")
                    continue
                merged[key] = row
    return merged


def validate_grid(rows: dict[tuple[str, int], dict[str, str]], sizes: list[int]) -> None:
    expected = {(collective, size) for collective in COLLECTIVES for size in sizes}
    actual = set(rows)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise ValueError(f"reference grid mismatch; missing={missing}, extra={extra}")


def write_reference(path: Path, rows: dict[tuple[str, int], dict[str, str]], sizes: list[int]) -> None:
    fields = [
        "collective",
        "data_size_bytes",
        "data_size",
        "rows",
        "cols",
        "num_ranks",
        "status",
        "latency_us",
        "task_count",
        "completed_tasks",
        "case_dir",
        "returncode",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for collective in COLLECTIVES:
            for size in sizes:
                row = rows[(collective, size)]
                output = {field: row.get(field, "") for field in fields}
                output["case_dir"] = str(path.parent / "cases" / Path(row["case_dir"]).name)
                writer.writerow(output)


def write_reference_summary(path: Path,
                            rows: dict[tuple[str, int], dict[str, str]],
                            sizes: list[int]) -> None:
    by_collective = {}
    for collective in COLLECTIVES:
        latencies = [float(rows[(collective, size)]["latency_us"]) for size in sizes]
        by_collective[collective] = {
            "runs": len(sizes),
            "complete": len(sizes),
            "minLatencyUs": min(latencies),
            "maxLatencyUs": max(latencies),
        }
    first = rows[(COLLECTIVES[0], sizes[0])]
    summary = {
        "runs": len(COLLECTIVES) * len(sizes),
        "complete": len(COLLECTIVES) * len(sizes),
        "byCollective": by_collective,
        "rows": int(first["rows"]),
        "cols": int(first["cols"]),
        "dependencyMode": "wavefront",
        "linkRateGbps": 448,
        "linkDelayNs": 100,
        "flowControl": "CBFC",
        "enableRetrans": False,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")


def combine_details(reference: dict[tuple[str, int], dict[str, str]],
                    simulation: dict[tuple[str, int], dict[str, str]],
                    sizes: list[int]) -> list[dict[str, str]]:
    validate_grid(simulation, sizes)
    details = []
    for collective in COLLECTIVES:
        for size in sizes:
            row = dict(simulation[(collective, size)])
            measured = float(reference[(collective, size)]["latency_us"])
            simulated = float(row["sim_time_us"])
            row["real_time_us"] = f"{measured:.12g}"
            row["error_pct"] = f"{abs(simulated - measured) / measured * 100.0:.12g}"
            details.append(row)
    return details


def write_details(path: Path, rows: list[dict[str, str]]) -> None:
    fields = list(rows[0])
    for required in ("real_time_us", "error_pct"):
        if required not in fields:
            fields.append(required)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, str]]) -> dict:
    by_collective = {}
    for collective in COLLECTIVES:
        subset = [row for row in rows if row["collective"].lower() == collective]
        errors = [float(row["error_pct"]) for row in subset]
        by_collective[collective] = {
            "runs": len(subset),
            "complete": len(subset),
            "mapePercent": sum(errors) / len(errors),
        }
    all_errors = [float(row["error_pct"]) for row in rows]
    return {
        "runs": len(rows),
        "complete": len(rows),
        "mapePercent": sum(all_errors) / len(all_errors),
        "byCollective": by_collective,
    }


def plot(path: Path, rows: list[dict[str, str]], title: str) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "legend.fontsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
    })
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.4), sharey=True)
    for axis, collective in zip(axes, COLLECTIVES):
        subset = sorted(
            (row for row in rows if row["collective"].lower() == collective),
            key=lambda row: int(row["data_size_bytes"]),
        )
        sizes = [int(row["data_size_bytes"]) for row in subset]
        references = [float(row["real_time_us"]) for row in subset]
        simulations = [float(row["sim_time_us"]) for row in subset]
        errors = [float(row["error_pct"]) for row in subset]
        axis.plot(sizes, references, color="#111111", marker="o", markersize=3.4,
                  linewidth=1.5, label="ns-3-UB")
        axis.plot(sizes, simulations, color="#1477b8", marker="^", markersize=3.8,
                  linewidth=1.5, label="ProtoBridge")
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.set_xticks([1024, 1024**2, 1024**3], ["1KB", "1MB", "1GB"])
        axis.grid(axis="y", color="#d7d7d7", linewidth=0.55)
        axis.set_title(f"{COLLECTIVE_LABELS[collective]} ({sum(errors) / len(errors):.2f}% MAPE)")
        axis.set_xlabel("Message size")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[0].set_ylabel(r"Latency ($\mu$s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.90))
    fig.suptitle(title, fontsize=10, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.80), w_pad=1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_reference(path: Path,
                   rows: dict[tuple[str, int], dict[str, str]],
                   sizes: list[int],
                   title: str) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })
    fig, axis = plt.subplots(figsize=(5.2, 3.4))
    styles = {
        "allreduce": ("#1477b8", "o"),
        "allgather": ("#c43c39", "s"),
        "reducescatter": ("#2a923a", "^"),
    }
    for collective in COLLECTIVES:
        color, marker = styles[collective]
        latencies = [float(rows[(collective, size)]["latency_us"]) for size in sizes]
        axis.plot(sizes, latencies, color=color, marker=marker, markersize=3.6,
                  linewidth=1.5, label=COLLECTIVE_LABELS[collective])
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xticks([1024, 1024**2, 1024**3], ["1KB", "1MB", "1GB"])
    axis.set_xlabel("Message size")
    axis.set_ylabel(r"Latency ($\mu$s)")
    axis.grid(axis="y", color="#d7d7d7", linewidth=0.55)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(frameon=False, ncol=3, loc="upper left")
    axis.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-csv", action="append", type=Path, required=True)
    parser.add_argument("--simulation-csv", type=Path, required=True)
    parser.add_argument("--sizes", required=True)
    parser.add_argument("--reference-output", type=Path, required=True)
    parser.add_argument("--reference-summary-output", type=Path, required=True)
    parser.add_argument("--details-output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--figure-output", type=Path, required=True)
    parser.add_argument("--reference-figure-output", type=Path)
    parser.add_argument("--title", default="UB collective calibration against ns-3-UB")
    parser.add_argument("--reference-title", default="ns-3-UB 8x8 collective reference")
    args = parser.parse_args()

    sizes = sorted(parse_size(item) for item in args.sizes.split(",") if item.strip())
    reference = read_rows(args.reference_csv, "latency_us")
    validate_grid(reference, sizes)
    simulation = read_rows([args.simulation_csv], "sim_time_us")
    details = combine_details(reference, simulation, sizes)
    summary = summarize(details)

    write_reference(args.reference_output, reference, sizes)
    write_reference_summary(args.reference_summary_output, reference, sizes)
    write_details(args.details_output, details)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2) + "\n")
    plot(args.figure_output, details, args.title)
    if args.reference_figure_output:
        plot_reference(args.reference_figure_output, reference, sizes, args.reference_title)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
