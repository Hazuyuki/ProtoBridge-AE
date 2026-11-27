#!/usr/bin/env python3
"""Fit one ASTRA-sim endpoint delay per backend over the UB sweep."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


BACKENDS = ("analytical-unaware", "analytical-aware", "ns3")


def endpoint_delay_events(collective: str, ranks: int) -> int:
    phases = 2 * (ranks - 1) if collective == "allreduce" else ranks - 1
    return phases + 1


def mape_for_delay(rows: list[dict[str, str]], base_delay_ns: int, delay_ns: int) -> float:
    errors = []
    for row in rows:
        events = endpoint_delay_events(row["collective"], int(row["num_ranks"]))
        adjusted_us = float(row["latency_us"]) + (delay_ns - base_delay_ns) * events / 1000.0
        reference_us = float(row["reference_latency_us"])
        errors.append(abs(adjusted_us - reference_us) / reference_us * 100.0)
    return sum(errors) / len(errors)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-csv",
        type=Path,
        default=Path("src/gpu-cluster/configs/results/astra-sim-ub-baseline/astra_sim_collective_latency.csv"),
    )
    parser.add_argument("--base-delay-ns", type=int, default=10)
    parser.add_argument("--max-delay-ns", type=int, default=500)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("src/gpu-cluster/configs/results/astra-sim-ub-baseline/endpoint_delay_fit.json"),
    )
    parser.add_argument(
        "--calibrated-csv",
        type=Path,
        default=Path(
            "src/gpu-cluster/configs/results/astra-sim-ub-baseline/"
            "astra_sim_collective_latency_calibrated.csv"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with args.raw_csv.open(newline="") as handle:
        all_rows = [row for row in csv.DictReader(handle) if row["status"] == "complete"]
    output = {
        "objective": "MAPE over the 51-point 8x8 ns-3-UB sweep",
        "baseEndpointDelayNs": args.base_delay_ns,
        "fitRangeNs": [0, args.max_delay_ns],
        "latencyAdjustment": "(candidate_delay_ns - base_delay_ns) * (ring_phase_count + 1)",
        "backends": {},
    }
    best_delays = {}
    for backend in BACKENDS:
        rows = [row for row in all_rows if row["backend"] == backend]
        if len(rows) != 51:
            raise ValueError(f"{backend}: expected 51 complete rows, found {len(rows)}")
        scores = [
            (mape_for_delay(rows, args.base_delay_ns, delay_ns), delay_ns)
            for delay_ns in range(args.max_delay_ns + 1)
        ]
        best_mape, best_delay = min(scores)
        best_delays[backend] = best_delay
        output["backends"][backend] = {
            "rawMapePercent": mape_for_delay(rows, args.base_delay_ns, args.base_delay_ns),
            "bestEndpointDelayNs": best_delay,
            "fittedMapePercent": best_mape,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    calibrated_fields = list(all_rows[0]) + [
        "raw_latency_us",
        "endpoint_delay_ns",
        "calibration",
    ]
    args.calibrated_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.calibrated_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=calibrated_fields, lineterminator="\n")
        writer.writeheader()
        for row in all_rows:
            calibrated = dict(row)
            backend = row["backend"]
            delay_ns = best_delays[backend]
            events = endpoint_delay_events(row["collective"], int(row["num_ranks"]))
            raw_latency_us = float(row["latency_us"])
            latency_us = raw_latency_us + (delay_ns - args.base_delay_ns) * events / 1000.0
            reference_us = float(row["reference_latency_us"])
            calibrated["raw_latency_us"] = f"{raw_latency_us:.12g}"
            calibrated["latency_us"] = f"{latency_us:.12g}"
            calibrated["error_pct"] = f"{abs(latency_us - reference_us) / reference_us * 100.0:.12g}"
            calibrated["endpoint_delay_ns"] = str(delay_ns)
            calibrated["calibration"] = "single global endpoint delay per backend"
            writer.writerow(calibrated)
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
