#!/usr/bin/env python3
"""Plot configuration-level fidelity for ProtoBridge and ASTRA-sim backends."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[5]
BASE = ROOT / "doc/paper/experiments/exp1_protocolmodel"
BACKENDS = ("analytical", "ns3", "htsim")
MODELS = ("protobridge", *BACKENDS)
MODEL_LABELS = {
    "protobridge": "ProtoBridge",
    "analytical": "ASTRA analytical",
    "ns3": "ASTRA ns-3",
    "htsim": "ASTRA HTSim",
}
COLORS = {
    "protobridge": "#007A78",
    "analytical": "#D68C1F",
    "ns3": "#3569B0",
    "htsim": "#B34A5A",
}
UNSUPPORTED_TOPOLOGIES: frozenset[tuple[str, str]] = frozenset()
PANEL_YMAX = {
    "h200": 100.0,
    "c500": 100.0,
    "nvl72": 100.0,
    "ub": 50.0,
}

H200_CONFIG_ORDER = (
    "ring-allreduce-ll",
    "ring-allreduce-ll128",
    "ring-allreduce-simple",
    "tree-allreduce-ll",
    "tree-allreduce-ll128",
    "tree-allreduce-simple",
    "ring-allgather-ll",
    "ring-allgather-ll128",
    "ring-allgather-simple",
    "ring-alltoall-ll",
    "ring-alltoall-ll128",
    "ring-alltoall-simple",
    "tree-alltoall-ll",
    "tree-alltoall-ll128",
    "tree-alltoall-simple",
    "collnetdirect-alltoall-ll",
    "collnetdirect-alltoall-ll128",
    "collnetdirect-alltoall-simple",
    "collnetchain-alltoall-ll",
    "collnetchain-alltoall-ll128",
    "collnetchain-alltoall-simple",
)
C500_CONFIG_ORDER = tuple(
    f"{collective}-{num_gpus}gpu"
    for collective in ("allreduce", "allgather", "reducescatter", "alltoall")
    for num_gpus in (4, 8)
)
UB_CONFIG_ORDER = ("allreduce", "allgather", "reducescatter", "alltoall")
NVL72_CONFIG_ORDER = ("coreweave-allreduce",)
CONFIG_ORDERS = {
    "h200": H200_CONFIG_ORDER,
    "c500": C500_CONFIG_ORDER,
    "nvl72": NVL72_CONFIG_ORDER,
    "ub": UB_CONFIG_ORDER,
}
PLOT_CONFIG_ORDERS = {
    "h200": H200_CONFIG_ORDER,
    "c500": C500_CONFIG_ORDER,
    "nvl72": NVL72_CONFIG_ORDER,
    "ub": UB_CONFIG_ORDER,
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def canonical_h200_config(config: str) -> str:
    algorithm, collective, protocol = config.lower().split("-", 2)
    algorithm = {
        "cnd": "collnetdirect",
        "cnc": "collnetchain",
    }.get(algorithm, algorithm)
    collective = {
        "ar": "allreduce",
        "ag": "allgather",
        "a2a": "alltoall",
    }.get(collective, collective)
    return f"{algorithm}-{collective}-{protocol}"


def proto_config_mapes(args: argparse.Namespace) -> list[tuple[str, str, float]]:
    h200 = [
        row for row in read_csv(args.h200_summary)
        if not row["config"].lower().startswith("nvls-")
    ]
    c500 = read_csv(args.c500_summary)
    nvl72 = read_csv(args.nvl72_summary)
    if len(h200) != 21 or len(c500) != 8 or len(nvl72) != 1:
        raise ValueError(
            f"expected 21 H200, 8 C500, and 1 NVL72 configurations, found "
            f"{len(h200)}, {len(c500)}, and {len(nvl72)}"
        )

    rows = [
        ("h200", canonical_h200_config(row["config"]), float(row["avg_mape"]))
        for row in h200
    ]
    rows.extend(
        ("c500", row["config"].lower(), float(row["avg_mape"])) for row in c500
    )
    rows.extend(
        ("nvl72", row["config"].lower(), float(row["avg_mape"]))
        for row in nvl72
    )

    ub_groups: dict[str, list[float]] = defaultdict(list)
    for row in read_csv(args.ub_details):
        ub_groups[row["collective"].lower()].append(float(row["error_pct"]))
    if set(ub_groups) != set(UB_CONFIG_ORDER):
        raise ValueError(f"incomplete UB collective set: {sorted(ub_groups)}")
    rows.extend(
        ("ub", config, sum(errors) / len(errors))
        for config, errors in sorted(ub_groups.items())
    )
    return rows


def astra_config_mapes(
    matrix: list[dict[str, str]], backend: str
) -> list[tuple[str, str, float]]:
    expected: dict[tuple[str, str], set[int]] = defaultdict(set)
    errors: dict[tuple[str, str], list[float]] = defaultdict(list)
    seen: dict[tuple[str, str], set[int]] = defaultdict(set)
    for row in matrix:
        if row["platform"] == "h200" and row["config"].startswith("nvls-"):
            continue
        group = (row["platform"], row["config"])
        expected[group].add(int(row["data_size_bytes"]))
        if row["backend"] == backend and row["status"] == "complete":
            errors[group].append(float(row["error_pct"]))
            seen[group].add(int(row["data_size_bytes"]))

    if set(errors) != set(expected):
        raise ValueError(
            f"{backend} covers {len(errors)} of {len(expected)} configurations"
        )
    incomplete = {
        group: sorted(expected[group] - seen[group])
        for group in expected
        if seen[group] != expected[group]
    }
    if incomplete:
        allowed = (
            backend == "htsim"
            and set(incomplete) == {("nvl72", "coreweave-allreduce")}
        )
        if not allowed:
            raise ValueError(f"{backend} has incomplete size sweeps: {incomplete}")
        errors[("nvl72", "coreweave-allreduce")] = [float("inf")]
    return [
        (platform, config, sum(values) / len(values))
        for (platform, config), values in sorted(errors.items())
    ]


def build_model_data(args: argparse.Namespace, matrix: list[dict[str, str]]):
    entries = {"protobridge": proto_config_mapes(args)}
    entries.update(
        {backend: astra_config_mapes(matrix, backend) for backend in BACKENDS}
    )
    lookups = {
        model: {(platform, config): value for platform, config, value in values}
        for model, values in entries.items()
    }
    expected = set(lookups["protobridge"])
    for model, lookup in lookups.items():
        if set(lookup) != expected:
            missing = sorted(expected - set(lookup))
            extra = sorted(set(lookup) - expected)
            raise ValueError(f"unaligned {model} configurations: {missing=}, {extra=}")

    for platform, order in CONFIG_ORDERS.items():
        actual = {config for item_platform, config in expected if item_platform == platform}
        if actual != set(order):
            raise ValueError(
                f"unexpected {platform} configurations: "
                f"missing={sorted(set(order) - actual)}, extra={sorted(actual - set(order))}"
            )
    return entries, lookups


def display_label(platform: str, config: str) -> str:
    collective_labels = {
        "allreduce": "AR",
        "allgather": "AG",
        "reducescatter": "ReduceScatter",
        "alltoall": "A2A",
    }
    if platform == "h200":
        algorithm, collective, protocol = config.split("-", 2)
        algorithm = {
            "ring": "Ring",
            "tree": "Tree",
            "nvls": "NVLS",
            "collnetdirect": "CND",
            "collnetchain": "CNC",
        }[algorithm]
        protocol = "SIMPLE" if protocol == "simple" else protocol.upper()
        return f"{algorithm} {collective_labels[collective]} {protocol}"
    if platform == "c500":
        collective, num_gpus = config.split("-", 1)
        return f"{collective_labels[collective]} {num_gpus.removesuffix('gpu')}GPU"
    if platform == "nvl72":
        return "AR"
    return collective_labels[config]


def format_mape(value: float) -> str:
    if not math.isfinite(value):
        return "T/O"
    if value >= 1000:
        coefficient, exponent = f"{value:.1e}".split("e")
        return f"{coefficient}e{int(exponent)}"
    if value >= 100:
        return f"{value:.0f}"
    if value >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def draw_grouped_bars(
    axis,
    platform: str,
    lookups: dict[str, dict[tuple[str, str], float]],
    title: str,
    rotation: float,
) -> None:
    configs = PLOT_CONFIG_ORDERS[platform]
    x_positions = np.arange(len(configs), dtype=float)
    width = 0.205
    offsets = (-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width)
    axis_top = PANEL_YMAX[platform]
    bar_cap = axis_top / 1.22

    for model, offset in zip(MODELS, offsets):
        if (model, platform) in UNSUPPORTED_TOPOLOGIES:
            for x_position in x_positions + offset:
                axis.text(
                    x_position,
                    axis_top * 0.025,
                    "N/S",
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=3.0,
                    color=COLORS[model],
                    clip_on=False,
                    zorder=5,
                )
            continue
        values = np.array([lookups[model][(platform, config)] for config in configs])
        displayed_values = np.minimum(values, bar_cap)
        bars = axis.bar(
            x_positions + offset,
            displayed_values,
            width=width * 0.92,
            color=COLORS[model],
            edgecolor="white",
            linewidth=0.28,
            label=MODEL_LABELS[model],
            zorder=3,
        )
        for bar, value in zip(bars, values):
            displayed_value = min(float(value), bar_cap)
            if value > bar_cap:
                left = bar.get_x()
                bar_width = bar.get_width()
                cut_y = bar_cap * 0.955
                cut_height = axis_top * 0.012
                axis.plot(
                    [
                        left,
                        left + 0.25 * bar_width,
                        left + 0.50 * bar_width,
                        left + 0.75 * bar_width,
                        left + bar_width,
                    ],
                    [
                        cut_y,
                        cut_y + cut_height,
                        cut_y,
                        cut_y + cut_height,
                        cut_y,
                    ],
                    color="white",
                    linewidth=0.9,
                    solid_capstyle="butt",
                    clip_on=True,
                    zorder=4,
                )
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                displayed_value + axis_top * 0.012,
                format_mape(float(value)),
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=3.0,
                fontweight="bold" if model == "protobridge" else "normal",
                color="#333333",
                clip_on=False,
                zorder=5,
            )

    axis.set_ylim(0, axis_top)
    axis.set_yticks(np.linspace(0, axis_top, 6))
    axis.set_xticks(
        x_positions,
        [display_label(platform, config) for config in configs],
        rotation=rotation,
        ha="right" if rotation else "center",
        rotation_mode="anchor",
    )
    axis.set_ylabel("MAPE (%)")
    axis.set_title(title, loc="left", pad=1.5)
    axis.grid(axis="y", which="major", color="#d7d7d7", linewidth=0.5, zorder=0)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.margins(x=0.006)


def draw_nvl72_latency(
    axis,
    args: argparse.Namespace,
    matrix: list[dict[str, str]],
) -> None:
    proto_rows = sorted(
        read_csv(args.nvl72_details),
        key=lambda row: int(row["data_size_bytes"]),
    )
    sizes = [int(row["data_size_bytes"]) for row in proto_rows]
    size_gib = [size / 1024**3 for size in sizes]
    series = {
        "Reference": [float(row["reference_latency_us"]) / 1000.0 for row in proto_rows],
        "ProtoBridge": [float(row["sim_time_us"]) / 1000.0 for row in proto_rows],
    }
    for backend, label in (
        ("analytical", "ASTRA analytical"),
        ("ns3", "ASTRA ns-3"),
        ("htsim", "ASTRA HTSim"),
    ):
        by_size = {
            int(row["data_size_bytes"]): float(row["latency_us"]) / 1000.0
            for row in matrix
            if row["platform"] == "nvl72"
            and row["backend"] == backend
            and row["status"] == "complete"
        }
        if backend != "htsim" and set(by_size) != set(sizes):
            raise ValueError(f"incomplete NVL72 {backend} latency sweep")
        if by_size:
            series[label] = [by_size.get(size, float("nan")) for size in sizes]

    styles = {
        "Reference": ("#333333", "o", "--"),
        "ProtoBridge": (COLORS["protobridge"], "s", "-"),
        "ASTRA analytical": (COLORS["analytical"], "^", "-"),
        "ASTRA ns-3": (COLORS["ns3"], "D", "-"),
        "ASTRA HTSim": (COLORS["htsim"], "v", "-"),
    }
    for label, values in series.items():
        color, marker, linestyle = styles[label]
        axis.plot(
            size_gib,
            values,
            color=color,
            marker=marker,
            markersize=2.6,
            linewidth=0.9,
            linestyle=linestyle,
            label=label,
            zorder=3,
        )

    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xlim(0.45, 8.5)
    axis.set_ylim(0.9, 25)
    axis.set_xticks(size_gib, ["0.5", "1", "2", "4", "8"])
    axis.set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    axis.set_xlabel("Message size (GiB)")
    axis.set_ylabel("Latency (ms)")
    axis.set_title("(d) NVL72 AllReduce", loc="left", pad=1.5)
    axis.grid(color="#d7d7d7", linewidth=0.5, zorder=0)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(
        loc="upper left",
        ncol=2,
        frameon=False,
        fontsize=3.2,
        columnspacing=0.6,
        handlelength=1.5,
        borderaxespad=0.2,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--matrix",
        type=Path,
        default=ROOT
        / "src/gpu-cluster/configs/results/astra-sim-fidelity-matrix/"
        "astra_sim_fidelity_matrix_calibrated.csv",
    )
    parser.add_argument(
        "--h200-summary",
        type=Path,
        default=BASE / "parsed/exp1_2_summary.csv",
    )
    parser.add_argument(
        "--c500-summary",
        type=Path,
        default=BASE / "parsed/exp1_3_c500_summary.csv",
    )
    parser.add_argument(
        "--ub-details",
        type=Path,
        default=BASE / "parsed/exp1_4_ub_8x8_details.csv",
    )
    parser.add_argument(
        "--nvl72-summary",
        type=Path,
        default=BASE / "parsed/exp1_8_nvl72_summary.csv",
    )
    parser.add_argument(
        "--nvl72-details",
        type=Path,
        default=BASE / "parsed/exp1_8_nvl72_details.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE / "figures/exp1_7_four_backend_fidelity.pdf",
    )
    parser.add_argument(
        "--png-output",
        type=Path,
        default=BASE / "figures/exp1_7_four_backend_fidelity.png",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=BASE / "parsed/exp1_7_four_backend_fidelity_summary.json",
    )
    parser.add_argument("--summary-only", action="store_true")
    return parser.parse_args()


def render(args, matrix, lookups):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 5.9,
            "axes.titlesize": 6.5,
            "axes.labelsize": 5.7,
            "xtick.labelsize": 4.5,
            "ytick.labelsize": 4.8,
            "legend.fontsize": 5.4,
        }
    )
    figure = plt.figure(figsize=(7.15, 2.85))
    grid = figure.add_gridspec(
        2,
        12,
        height_ratios=(1.16, 1.0),
        left=0.075,
        right=0.995,
        top=0.84,
        bottom=0.14,
        hspace=1.12,
        wspace=0.78,
    )
    h200_axis = figure.add_subplot(grid[0, :])
    c500_axis = figure.add_subplot(grid[1, :6])
    ub_axis = figure.add_subplot(grid[1, 6:9])
    nvl72_axis = figure.add_subplot(grid[1, 9:])

    draw_grouped_bars(
        h200_axis,
        "h200",
        lookups,
        "(a) H200: 21 configurations",
        rotation=56,
    )
    draw_grouped_bars(
        c500_axis,
        "c500",
        lookups,
        "(b) C500: 8 configurations",
        rotation=52,
    )
    draw_grouped_bars(
        ub_axis,
        "ub",
        lookups,
        "(c) UB: 4 configurations",
        rotation=0,
    )
    draw_nvl72_latency(nvl72_axis, args, matrix)

    handles, labels = h200_axis.get_legend_handles_labels()
    legend = figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.52, 0.995),
        columnspacing=1.25,
        handlelength=1.8,
    )
    legend.get_texts()[0].set_fontweight("bold")
    legend.get_texts()[0].set_fontstyle("italic")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, bbox_inches="tight")
    figure.savefig(args.png_output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    args = parse_args()
    matrix = read_csv(args.matrix)
    entries, lookups = build_model_data(args, matrix)

    if not args.summary_only:
        render(args, matrix, lookups)

    reference_points = len({
        (row["platform"], row["config"], row["data_size_bytes"])
        for row in matrix
        if not (row["platform"] == "h200" and row["config"].startswith("nvls-"))
    })
    summary = {
        "referencePoints": reference_points,
        "configurations": len(entries["protobridge"]),
        "unsupportedTopologies": {},
        "models": {},
    }
    for model, model_entries in entries.items():
        supported_entries = [
            entry
            for entry in model_entries
            if (model, entry[0]) not in UNSUPPORTED_TOPOLOGIES
        ]
        values = [entry[2] for entry in supported_entries]
        finite_values = [value for value in values if math.isfinite(value)]
        summary["models"][model] = {
            "configurations": len(values),
            "unsupportedConfigurations": len(model_entries) - len(supported_entries),
            "timedOutConfigurations": len(values) - len(finite_values),
            "medianConfigurationMapePercent": float(np.median(finite_values)),
            "meanConfigurationMapePercent": float(np.mean(finite_values)),
            "maxConfigurationMapePercent": float(np.max(finite_values)),
            "byPlatform": {
                platform: {
                    "configurations": sum(
                        entry[0] == platform for entry in supported_entries
                    ),
                    "meanMapePercent": (
                        float(np.mean(platform_values))
                        if (
                            platform_values := [
                                entry[2]
                                for entry in supported_entries
                                if entry[0] == platform
                                and math.isfinite(entry[2])
                            ]
                        )
                        else None
                    ),
                }
                for platform in ("h200", "c500", "nvl72", "ub")
            },
            "configurationMapePercent": {
                platform: {
                    config: (
                        lookups[model][(platform, config)]
                        if (model, platform) not in UNSUPPORTED_TOPOLOGIES
                        and math.isfinite(lookups[model][(platform, config)])
                        else None
                    )
                    for config in CONFIG_ORDERS[platform]
                }
                for platform in ("h200", "c500", "nvl72", "ub")
            },
        }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
