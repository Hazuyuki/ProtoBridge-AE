#!/usr/bin/env python3
"""Fit one endpoint delay per ASTRA-sim backend and reference platform."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def key(row: dict[str, str]) -> tuple[str, str, int]:
    return row["platform"], row["config"], int(row["data_size_bytes"])


def mape(rows: list[tuple[dict[str, str], float]], delay_ns: int) -> float:
    errors = []
    for row, sensitivity in rows:
        base_delay = int(row["endpoint_delay_ns"])
        latency = float(row["latency_us"]) + (delay_ns - base_delay) * sensitivity
        reference = float(row["reference_latency_us"])
        errors.append(abs(max(0.0, latency) - reference) / reference * 100.0)
    return sum(errors) / len(errors)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[5]
    results = root / "src/gpu-cluster/configs/results"
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=results / "astra-sim-fidelity-matrix/astra_sim_fidelity_matrix.csv")
    parser.add_argument("--perturbed", type=Path, default=results / "astra-sim-fidelity-matrix-endpoint1010/astra_sim_fidelity_matrix.csv")
    parser.add_argument("--max-delay-ns", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=results / "astra-sim-fidelity-matrix/astra_sim_fidelity_matrix_calibrated.csv")
    parser.add_argument("--summary", type=Path, default=results / "astra-sim-fidelity-matrix/endpoint_calibration_summary.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    raw = read_rows(args.raw)
    analytical = {
        key(row): row
        for row in raw
        if row["backend"] == "analytical" and row["status"] == "complete"
    }
    perturbed = {
        key(row): row
        for row in read_rows(args.perturbed)
        if row["backend"] == "analytical" and row["status"] == "complete"
    }
    sensitivities: dict[tuple[str, str, int], float] = {}
    for point, base in analytical.items():
        if point not in perturbed:
            continue
        shifted = perturbed[point]
        delta_ns = int(shifted["endpoint_delay_ns"]) - int(base["endpoint_delay_ns"])
        if delta_ns <= 0:
            raise ValueError(f"invalid endpoint perturbation for {point}")
        sensitivity = (float(shifted["latency_us"]) - float(base["latency_us"])) / delta_ns
        if not math.isfinite(sensitivity) or sensitivity < 0:
            raise ValueError(f"invalid endpoint sensitivity for {point}: {sensitivity}")
        sensitivities[point] = sensitivity

    groups: dict[tuple[str, str], list[tuple[dict[str, str], float]]] = {}
    for row in raw:
        point = key(row)
        if row["status"] != "complete" or point not in sensitivities:
            continue
        groups.setdefault((row["backend"], row["platform"]), []).append(
            (row, sensitivities[point])
        )

    fits: dict[tuple[str, str], tuple[int, float]] = {}
    summary: dict[str, object] = {
        "objective": "MAPE over all completed points using one endpoint delay per backend and platform",
        "fitRangeNs": [0, args.max_delay_ns],
        "groups": {},
    }
    for group, rows in sorted(groups.items()):
        backend, platform = group
        candidates = ((mape(rows, delay), delay) for delay in range(args.max_delay_ns + 1))
        fitted_mape, delay = min(candidates)
        fits[group] = (delay, fitted_mape)
        raw_mape = sum(float(row["error_pct"]) for row, _ in rows) / len(rows)
        configs = {row["config"] for row, _ in rows}
        summary["groups"][f"{backend}:{platform}"] = {
            "points": len(rows),
            "configurations": len(configs),
            "rawMapePercent": raw_mape,
            "endpointDelayNs": delay,
            "fittedMapePercent": fitted_mape,
        }

    output_rows = []
    for row in raw:
        output = dict(row)
        point = key(row)
        group = (row["backend"], row["platform"])
        output["raw_latency_us"] = row["latency_us"]
        output["endpoint_sensitivity_us_per_ns"] = ""
        output["calibration"] = ""
        if row["status"] == "complete" and point in sensitivities and group in fits:
            delay, _ = fits[group]
            sensitivity = sensitivities[point]
            latency = float(row["latency_us"]) + (
                delay - int(row["endpoint_delay_ns"])
            ) * sensitivity
            latency = max(0.0, latency)
            reference = float(row["reference_latency_us"])
            output["latency_us"] = f"{latency:.12g}"
            output["error_pct"] = f"{abs(latency - reference) / reference * 100.0:.12g}"
            output["endpoint_delay_ns"] = str(delay)
            output["endpoint_sensitivity_us_per_ns"] = f"{sensitivity:.12g}"
            output["calibration"] = "one endpoint delay per backend and platform"
        output_rows.append(output)

    fields = list(output_rows[0])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
