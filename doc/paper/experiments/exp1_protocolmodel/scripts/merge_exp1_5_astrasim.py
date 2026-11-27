#!/usr/bin/env python3
"""Merge the split ASTRA-sim sweeps into one validated result set."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

from run_exp1_5_astrasim import BACKENDS, COLLECTIVES, RESULT_FIELDS, SIZES


ROOT = Path(__file__).resolve().parents[5]
RESULT_ROOT = ROOT / "src/gpu-cluster/configs/results"
DESTINATION = RESULT_ROOT / "astra-sim-ub-baseline"
SOURCES = {
    "allreduce": RESULT_ROOT / "astra-sim-ub-baseline",
    "allgather": RESULT_ROOT / "astra-sim-ub-baseline-allgather",
    "reducescatter": RESULT_ROOT / "astra-sim-ub-baseline-reducescatter",
}
NS3_SOURCES = {
    collective: RESULT_ROOT / f"astra-sim-ub-baseline-4kb-{collective}"
    for collective in COLLECTIVES
}


def load_rows(directory: Path) -> dict[tuple[str, str, int], dict[str, str]]:
    path = directory / "astra_sim_collective_latency.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        return {
            (row["backend"], row["collective"], int(row["data_size_bytes"])): row
            for row in csv.DictReader(handle)
        }


def main() -> int:
    source_rows = {collective: load_rows(directory) for collective, directory in SOURCES.items()}
    ns3_rows = {collective: load_rows(directory) for collective, directory in NS3_SOURCES.items()}
    merged: list[dict[str, str]] = []
    destination_logs = DESTINATION / "logs"
    destination_logs.mkdir(parents=True, exist_ok=True)

    for backend in BACKENDS:
        for collective in COLLECTIVES:
            for size in SIZES:
                key = (backend, collective, size)
                source_dir = NS3_SOURCES[collective] if backend == "ns3" else SOURCES[collective]
                rows = ns3_rows[collective] if backend == "ns3" else source_rows[collective]
                row = rows.get(key)
                if row is None:
                    raise RuntimeError(f"missing result: {key} in {source_dir}")
                if row["status"] != "complete" or row["returncode"] != "0":
                    raise RuntimeError(f"incomplete result: {key}: {row['status']}")

                source_log = ROOT / row["log_path"]
                if not source_log.is_file():
                    raise FileNotFoundError(source_log)
                destination_log = destination_logs / source_log.name
                if source_log.resolve() != destination_log.resolve():
                    shutil.copy2(source_log, destination_log)

                copied = dict(row)
                copied["log_path"] = str(destination_log.relative_to(ROOT))
                merged.append(copied)

    expected = len(BACKENDS) * len(COLLECTIVES) * len(SIZES)
    if len(merged) != expected:
        raise RuntimeError(f"expected {expected} rows, found {len(merged)}")

    output = DESTINATION / "astra_sim_collective_latency.csv"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(merged)
    print(f"wrote {len(merged)} complete rows to {output.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
