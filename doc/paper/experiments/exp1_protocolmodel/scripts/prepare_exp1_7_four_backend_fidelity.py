#!/usr/bin/env python3
"""Compute configuration-level fidelity for ProtoBridge and ASTRA-sim backends."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


import numpy as np


ROOT = Path(__file__).resolve().parents[5]
RUN = ROOT / "runs/paper"
BACKENDS = ("analytical", "ns3", "htsim")
MODELS = ("protobridge", *BACKENDS)
UNSUPPORTED_TOPOLOGIES: frozenset[tuple[str, str]] = frozenset()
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
            "Incomplete H200, C500 or NVL72 measurements"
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
            f"Incomplete calibration coverage for {backend}"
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=RUN / "baselines/astra/calibrated.csv")
    parser.add_argument("--h200-summary", type=Path, default=RUN / "h200/summary.csv")
    parser.add_argument("--c500-summary", type=Path, default=RUN / "platforms/c500/summary.csv")
    parser.add_argument("--ub-details", type=Path, default=RUN / "ub/paired-latencies.csv")
    parser.add_argument("--nvl72-summary", type=Path, default=RUN / "platforms/nvl72/summary.csv")
    parser.add_argument("--summary-output", type=Path, default=RUN / "figures/fidelity-summary.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    matrix = read_csv(args.matrix)
    entries, lookups = build_model_data(args, matrix)

    summary = {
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
            "medianConfigurationMapePercent": float(np.median(finite_values)),
            "meanConfigurationMapePercent": float(np.mean(finite_values)),
            "maxConfigurationMapePercent": float(np.max(finite_values)),
            "byPlatform": {
                platform: {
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
