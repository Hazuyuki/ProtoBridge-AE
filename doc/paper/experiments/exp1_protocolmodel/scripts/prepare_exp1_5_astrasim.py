#!/usr/bin/env python3
"""Validate and plot the ASTRA-sim backend comparison for Exp. 1.5."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


COLLECTIVES = ("allreduce", "allgather", "reducescatter")
BACKENDS = ("analytical-unaware", "analytical-aware", "ns3")
LABELS = {
    "analytical-unaware": "ASTRA analytical (unaware)",
    "analytical-aware": "ASTRA analytical (aware)",
    "ns3": "ASTRA ns-3",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def validate(rows: list[dict[str, str]]) -> list[int]:
    complete = [row for row in rows if row["status"] == "complete"]
    sizes = sorted({int(row["data_size_bytes"]) for row in complete})
    expected = {(backend, collective, size) for backend in BACKENDS for collective in COLLECTIVES for size in sizes}
    actual = {
        (row["backend"], row["collective"], int(row["data_size_bytes"]))
        for row in complete
    }
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"incomplete ASTRA-sim grid: missing={missing}, extra={extra}")
    if len(sizes) != 17:
        raise ValueError(f"expected 17 message sizes, found {len(sizes)}")
    return sizes


def load_protobridge(path: Path) -> dict[tuple[str, int], float]:
    values = {}
    for row in read_csv(path):
        collective = row["collective"].lower()
        size = int(row["data_size_bytes"])
        values[(collective, size)] = float(row["sim_time_us"])
    return values


def index(rows: list[dict[str, str]]) -> dict[tuple[str, str, int], dict[str, str]]:
    return {
        (row["backend"], row["collective"], int(row["data_size_bytes"])): row
        for row in rows
        if row["status"] == "complete"
    }


def mape(values: list[tuple[float, float]]) -> float:
    return sum(abs(predicted - reference) / reference for predicted, reference in values) / len(values) * 100.0


def compute_summary(
    rows: list[dict[str, str]],
    protobridge: dict[tuple[str, int], float],
    sizes: list[int],
) -> dict:
    indexed = index(rows)
    summary = {"pointsPerModel": len(COLLECTIVES) * len(sizes), "models": {}}
    reference = {
        (collective, size): float(indexed[(BACKENDS[0], collective, size)]["reference_latency_us"])
        for collective in COLLECTIVES
        for size in sizes
    }
    pb_pairs = [(protobridge[key], value) for key, value in reference.items()]
    summary["models"]["protobridge"] = {
        "mapePercent": mape(pb_pairs),
        "byCollective": {
            collective: mape(
                [(protobridge[(collective, size)], reference[(collective, size)]) for size in sizes]
            )
            for collective in COLLECTIVES
        },
    }
    for backend in BACKENDS:
        pairs = [
            (float(indexed[(backend, collective, size)]["latency_us"]), reference[(collective, size)])
            for collective in COLLECTIVES
            for size in sizes
        ]
        summary["models"][backend] = {
            "mapePercent": mape(pairs),
            "byCollective": {
                collective: mape(
                    [
                        (
                            float(indexed[(backend, collective, size)]["latency_us"]),
                            reference[(collective, size)],
                        )
                        for size in sizes
                    ]
                )
                for collective in COLLECTIVES
            },
            "wallTimeSeconds": sum(
                float(row["wall_time_s"]) for row in rows if row["backend"] == backend
            ),
        }
    differences = [
        abs(
            float(indexed[("analytical-unaware", collective, size)]["latency_us"])
            - float(indexed[("analytical-aware", collective, size)]["latency_us"])
        )
        for collective in COLLECTIVES
        for size in sizes
    ]
    summary["analyticalBackendsMaxAbsoluteDifferenceUs"] = max(differences)
    return summary


def plot(
    path: Path,
    rows: list[dict[str, str]],
    protobridge: dict[tuple[str, int], float],
    sizes: list[int],
    summary: dict,
) -> None:
    indexed = index(rows)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.titlesize": 8.6,
            "axes.labelsize": 8.2,
            "legend.fontsize": 7.4,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
        }
    )
    fig = plt.figure(figsize=(3.35, 6.65))
    grid = fig.add_gridspec(4, 1, height_ratios=(1.0, 1.0, 1.0, 0.72), hspace=0.52)
    axes = [fig.add_subplot(grid[index]) for index in range(3)]
    styles = {
        "reference": {"color": "#1a1a1a", "marker": "o", "label": "ns-3-UB reference"},
        "protobridge": {"color": "#007f82", "marker": "s", "label": "ProtoBridge"},
        "ns3": {"color": "#d36b1f", "marker": "^", "label": "ASTRA ns-3"},
        "analytical-unaware": {"color": "#6f5aa8", "marker": "D", "label": "ASTRA analytical"},
    }

    for axis, collective, title in (
        (axes[0], "allreduce", "(a) AllReduce"),
        (axes[1], "allgather", "(b) AllGather"),
        (axes[2], "reducescatter", "(c) ReduceScatter"),
    ):
        reference = [
            float(indexed[("analytical-unaware", collective, size)]["reference_latency_us"])
            for size in sizes
        ]
        curves = {
            "reference": reference,
            "protobridge": [protobridge[(collective, size)] for size in sizes],
            "ns3": [float(indexed[("ns3", collective, size)]["latency_us"]) for size in sizes],
            "analytical-unaware": [
                float(indexed[("analytical-unaware", collective, size)]["latency_us"])
                for size in sizes
            ],
        }
        for name in ("reference", "protobridge", "ns3", "analytical-unaware"):
            style = styles[name]
            axis.plot(
                sizes,
                curves[name],
                color=style["color"],
                marker=style["marker"],
                markersize=2.8,
                markevery=(0, 2),
                linewidth=1.25,
                label=style["label"],
            )
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.set_xticks([1024, 1024**2, 1024**3], ["1 KB", "1 MB", "1 GB"])
        axis.set_ylabel(r"Latency ($\mu$s)")
        axis.set_title(title, loc="left", pad=3)
        axis.grid(axis="y", color="#d6d6d6", linewidth=0.45)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[2].set_xlabel("Collective tensor size")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, loc="upper left", frameon=False, ncol=1)

    bar_axis = fig.add_subplot(grid[3])
    names = ("ProtoBridge", "ASTRA ns-3", "ASTRA analytical")
    values = (
        summary["models"]["protobridge"]["mapePercent"],
        summary["models"]["ns3"]["mapePercent"],
        summary["models"]["analytical-unaware"]["mapePercent"],
    )
    colors = ("#007f82", "#d36b1f", "#6f5aa8")
    positions = (2, 1, 0)
    bars = bar_axis.barh(positions, values, color=colors, height=0.58)
    bar_axis.set_yticks(positions, names)
    bar_axis.set_xlabel("MAPE over 51 points (%)")
    bar_axis.set_title("(d) Full-sweep error", loc="left", pad=3)
    bar_axis.grid(axis="x", color="#d6d6d6", linewidth=0.45)
    bar_axis.spines["top"].set_visible(False)
    bar_axis.spines["right"].set_visible(False)
    for bar, value in zip(bars, values):
        bar_axis.text(value + max(values) * 0.025, bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center")
    bar_axis.set_xlim(0, max(values) * 1.22)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.25, right=0.98, top=0.99, bottom=0.08)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def write_details(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--astra-csv",
        type=Path,
        default=Path("src/gpu-cluster/configs/results/astra-sim-ub-baseline/astra_sim_collective_latency.csv"),
    )
    parser.add_argument(
        "--protobridge-csv",
        type=Path,
        default=Path("doc/paper/experiments/exp1_protocolmodel/parsed/exp1_4_ub_8x8_details.csv"),
    )
    parser.add_argument(
        "--details-out",
        type=Path,
        default=Path("doc/paper/experiments/exp1_protocolmodel/parsed/exp1_5_astrasim_details.csv"),
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("doc/paper/experiments/exp1_protocolmodel/parsed/exp1_5_astrasim_summary.json"),
    )
    parser.add_argument(
        "--figure-out",
        type=Path,
        default=Path("doc/paper/experiments/exp1_protocolmodel/figures/exp1_5_astrasim_backends.pdf"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = read_csv(args.astra_csv)
    sizes = validate(rows)
    protobridge = load_protobridge(args.protobridge_csv)
    expected_pb = {(collective, size) for collective in COLLECTIVES for size in sizes}
    if set(protobridge) != expected_pb:
        raise ValueError("ProtoBridge calibration grid does not match the ASTRA-sim grid")
    summary = compute_summary(rows, protobridge, sizes)
    write_details(args.details_out, rows)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2) + "\n")
    plot(args.figure_out, rows, protobridge, sizes, summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
