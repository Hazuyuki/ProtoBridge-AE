#!/usr/bin/env python3
"""Summarize ProtoBridge and surrogate wall-clock time for Exp. 3.

ProtoBridge timing comes from the experiment runner's status.csv and excludes
timeouts. Surrogate timing comes from the grouped model-comparison artifact.
"""

import csv
import re
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "raw" / "status.csv"
MODEL_EVAL = ROOT / "parsed" / "exp3_2_model_eval.csv"
OUTPUT = ROOT / "parsed" / "exp3_runtime.csv"


def percentile(values, fraction):
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1,
                       int(fraction * len(ordered) + 0.999999) - 1))
    return ordered[index]


def main():
    by_size = {}
    with STATUS.open() as stream:
        for row in csv.DictReader(stream):
            if row.get("status") != "ok":
                continue
            match = re.search(r"_s(\d+)_", row["config_id"])
            if not match:
                continue
            size = int(match.group(1))
            by_size.setdefault(size, []).append(float(row["elapsed_s"]))

    surrogate_us = None
    with MODEL_EVAL.open() as stream:
        for row in csv.DictReader(stream):
            if row["model"] == "Factorized":
                surrogate_us = float(row["inference_us_per_config"])
                break
    if surrogate_us is None:
        raise RuntimeError("Factorized surrogate timing is missing")

    fields = [
        "data_size_bytes", "completed_runs", "mean_s", "median_s", "p95_s",
        "max_s", "surrogate_us_per_config", "median_speed_ratio",
    ]
    with OUTPUT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for size, values in sorted(by_size.items()):
            median_s = statistics.median(values)
            writer.writerow({
                "data_size_bytes": size,
                "completed_runs": len(values),
                "mean_s": f"{statistics.mean(values):.6f}",
                "median_s": f"{median_s:.6f}",
                "p95_s": f"{percentile(values, 0.95):.6f}",
                "max_s": f"{max(values):.6f}",
                "surrogate_us_per_config": f"{surrogate_us:.6f}",
                "median_speed_ratio": f"{median_s * 1e6 / surrogate_us:.1f}",
            })

    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
