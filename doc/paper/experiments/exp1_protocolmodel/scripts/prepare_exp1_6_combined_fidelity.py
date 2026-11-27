#!/usr/bin/env python3
"""Build one paper figure for the H200, C550, and ns-3-UB calibrations."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_H200_REFERENCE = Path("/share_data/zhuyu/nccl_scan_data/nccl_scan/summary")
COLORS = {
    "reference": "#1a1a1a",
    "protobridge": "#008b8b",
    "ns3": "#dd6b20",
    "analytical": "#7057a3",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_h200_curve(results_path: Path, reference_dir: Path) -> tuple[list[int], list[float], list[float]]:
    by_size: dict[int, list[float]] = defaultdict(list)
    pattern = re.compile(r"nvls-ar-simple_s(\d+)_r\d+")
    for row in read_csv(results_path):
        match = pattern.fullmatch(row["config_id"])
        if match and row.get("status") == "complete":
            by_size[int(match.group(1))].append(float(row["simTimeUs"]))

    reference_path = reference_dir / "op-all_reduce_algo-NVLS_proto-Simple.csv"
    reference_samples: dict[int, list[float]] = defaultdict(list)
    for row in read_csv(reference_path):
        reference_samples[int(row["size_B"])].append(float(row["out_time_us"]))
    reference = {size: sum(values) / len(values) for size, values in reference_samples.items()}

    sizes = sorted(set(by_size) & set(reference))
    if len(sizes) != 11:
        raise ValueError(f"expected 11 H200 sizes, found {len(sizes)}")
    simulation = [sum(by_size[size]) / len(by_size[size]) for size in sizes]
    measured = [reference[size] for size in sizes]
    return sizes, measured, simulation


def load_c550_curve(path: Path) -> tuple[list[int], list[float], list[float]]:
    rows = [row for row in read_csv(path) if row["config"] == "allreduce-8gpu"]
    rows.sort(key=lambda row: int(row["data_size_bytes"]))
    if len(rows) != 15:
        raise ValueError(f"expected 15 C550 sizes, found {len(rows)}")
    return (
        [int(row["data_size_bytes"]) for row in rows],
        [float(row["ref_time_us"]) for row in rows],
        [float(row["sim_time_us"]) for row in rows],
    )


def load_ub_curves(
    protobridge_path: Path,
    astra_path: Path,
) -> tuple[list[int], dict[str, list[float]]]:
    protobridge_rows = {
        int(row["data_size_bytes"]): row
        for row in read_csv(protobridge_path)
        if row["collective"] == "allreduce"
    }
    astra_rows = {
        (row["backend"], int(row["data_size_bytes"])): row
        for row in read_csv(astra_path)
        if row["collective"] == "allreduce"
    }
    sizes = sorted(protobridge_rows)
    if len(sizes) != 17:
        raise ValueError(f"expected 17 UB sizes, found {len(sizes)}")
    return sizes, {
        "reference": [float(astra_rows[("ns3", size)]["reference_latency_us"]) for size in sizes],
        "protobridge": [float(protobridge_rows[size]["sim_time_us"]) for size in sizes],
        "ns3": [float(astra_rows[("ns3", size)]["latency_us"]) for size in sizes],
        "analytical": [
            float(astra_rows[("analytical-unaware", size)]["latency_us"])
            for size in sizes
        ],
    }


def compact_h200_label(label: str) -> str:
    return label.replace("Simple", "S").replace("LL128", "LL128")


def compact_c550_label(label: str) -> str:
    collective = {
        "allreduce": "AR",
        "allgather": "AG",
        "reducescatter": "RS",
        "alltoall": "A2A",
    }[label.split("-")[0]]
    gpus = label.split("-")[1].replace("gpu", "G")
    return f"{collective} {gpus}"


def draw_curve(
    axis,
    sizes: list[int],
    curves: list[tuple[str, list[float], str, str]],
    title: str,
) -> None:
    for label, values, color, marker in curves:
        axis.plot(
            sizes,
            values,
            color=color,
            marker=marker,
            markersize=3.0,
            linewidth=1.25,
            markevery=max(1, len(sizes) // 6),
            label=label,
        )
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xticks([1024, 1024**2, 1024**3], ["1 KB", "1 MB", "1 GB"])
    axis.set_xlabel("Tensor size")
    axis.set_ylabel(r"Latency ($\mu$s)")
    axis.set_title(title, loc="left", pad=3)
    axis.grid(axis="y", color="#d8d8d8", linewidth=0.45)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(frameon=False, loc="upper left", fontsize=6.7, handlelength=1.8)


def draw_summary(axis, rows: list[dict[str, str]], labels: list[str], title: str, color: str) -> None:
    values = [float(row["avg_mape"]) for row in rows]
    positions = list(range(len(rows)))
    bars = axis.barh(positions, values, color=color, height=0.68)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_xlabel("MAPE (%)")
    axis.set_title(title, loc="left", pad=3)
    axis.grid(axis="x", color="#d8d8d8", linewidth=0.45)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    maximum = max(values)
    axis.set_xlim(0, maximum * 1.20)
    for bar, value in zip(bars, values):
        axis.text(
            value + maximum * 0.018,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}",
            va="center",
            fontsize=6.1,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    base = Path("doc/paper/experiments/exp1_protocolmodel")
    parser.add_argument("--h200-results", type=Path, default=base / "parsed/results.csv")
    parser.add_argument("--h200-summary", type=Path, default=base / "parsed/exp1_2_summary.csv")
    parser.add_argument("--h200-reference-dir", type=Path, default=DEFAULT_H200_REFERENCE)
    parser.add_argument("--c550-details", type=Path, default=base / "parsed/exp1_3_c550_details.csv")
    parser.add_argument("--c550-summary", type=Path, default=base / "parsed/exp1_3_c550_summary.csv")
    parser.add_argument("--protobridge-ub", type=Path, default=base / "parsed/exp1_4_ub_8x8_details.csv")
    parser.add_argument("--astra-ub", type=Path, default=base / "parsed/exp1_5_astrasim_details.csv")
    parser.add_argument("--astra-summary", type=Path, default=base / "parsed/exp1_5_astrasim_summary.json")
    parser.add_argument("--output", type=Path, default=base / "figures/exp1_6_combined_fidelity.pdf")
    parser.add_argument("--summary-output", type=Path, default=base / "parsed/exp1_6_combined_fidelity_summary.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    h200_sizes, h200_reference, h200_simulation = load_h200_curve(
        args.h200_results, args.h200_reference_dir
    )
    c550_sizes, c550_reference, c550_simulation = load_c550_curve(args.c550_details)
    ub_sizes, ub_curves = load_ub_curves(args.protobridge_ub, args.astra_ub)
    h200_summary = read_csv(args.h200_summary)
    c550_summary = read_csv(args.c550_summary)
    astra_summary = json.loads(args.astra_summary.read_text())

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.4,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.3,
            "legend.fontsize": 6.5,
        }
    )
    figure, axes = plt.subplots(2, 3, figsize=(7.15, 5.35), gridspec_kw={"height_ratios": [1.0, 1.28]})
    figure.subplots_adjust(left=0.09, right=0.99, top=0.98, bottom=0.08, wspace=0.42, hspace=0.48)

    draw_curve(
        axes[0, 0],
        h200_sizes,
        [
            ("H200", h200_reference, COLORS["reference"], "o"),
            ("ProtoBridge", h200_simulation, COLORS["protobridge"], "s"),
        ],
        "(a) H200 NVLS AllReduce",
    )
    draw_curve(
        axes[0, 1],
        c550_sizes,
        [
            ("C550", c550_reference, COLORS["reference"], "o"),
            ("ProtoBridge", c550_simulation, COLORS["protobridge"], "s"),
        ],
        "(b) C550 8-GPU AllReduce",
    )
    draw_curve(
        axes[0, 2],
        ub_sizes,
        [
            ("ns-3-UB", ub_curves["reference"], COLORS["reference"], "o"),
            ("ProtoBridge", ub_curves["protobridge"], COLORS["protobridge"], "s"),
            ("ASTRA ns-3", ub_curves["ns3"], COLORS["ns3"], "^"),
            ("ASTRA analytical", ub_curves["analytical"], COLORS["analytical"], "D"),
        ],
        "(c) ns-3-UB AllReduce",
    )

    draw_summary(
        axes[1, 0],
        h200_summary,
        [compact_h200_label(row["label"]) for row in h200_summary],
        "(d) H200, all configurations",
        "#4b8bbe",
    )
    draw_summary(
        axes[1, 1],
        c550_summary,
        [compact_c550_label(row["config"]) for row in c550_summary],
        "(e) C550, all configurations",
        "#3c9d76",
    )

    ub_models = ["ProtoBridge", "ASTRA ns-3", "ASTRA analytical"]
    ub_values = [
        astra_summary["models"]["protobridge"]["mapePercent"],
        astra_summary["models"]["ns3"]["mapePercent"],
        astra_summary["models"]["analytical-unaware"]["mapePercent"],
    ]
    positions = [2, 1, 0]
    bars = axes[1, 2].barh(
        positions,
        ub_values,
        color=[COLORS["protobridge"], COLORS["ns3"], COLORS["analytical"]],
        height=0.58,
    )
    axes[1, 2].set_yticks(positions, ub_models)
    axes[1, 2].set_xlabel("MAPE over 51 points (%)")
    axes[1, 2].set_title("(f) UB, all collectives", loc="left", pad=3)
    axes[1, 2].set_xlim(0, max(ub_values) * 1.25)
    axes[1, 2].grid(axis="x", color="#d8d8d8", linewidth=0.45)
    axes[1, 2].spines["top"].set_visible(False)
    axes[1, 2].spines["right"].set_visible(False)
    for bar, value in zip(bars, ub_values):
        axes[1, 2].text(
            value + max(ub_values) * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}",
            va="center",
            fontsize=6.4,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, bbox_inches="tight")
    plt.close(figure)

    summary = {
        "representativeCurves": {
            "h200": "NVLS AllReduce SIMPLE, 8 GPUs",
            "c550": "AllReduce, 8 GPUs",
            "ub": "ring AllReduce, 64 GPUs",
        },
        "configurationCounts": {
            "h200": len(h200_summary),
            "c550": len(c550_summary),
            "ubPointsPerModel": astra_summary["pointsPerModel"],
        },
        "ubMapePercent": dict(zip(ub_models, ub_values)),
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
