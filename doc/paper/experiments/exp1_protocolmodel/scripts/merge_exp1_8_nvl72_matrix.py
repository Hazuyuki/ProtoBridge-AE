#!/usr/bin/env python3
"""Merge the NVL72 ASTRA-sim runs into an existing fidelity matrix."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def parse_args() -> argparse.Namespace:
    results = ROOT / "src/gpu-cluster/configs/results"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base",
        type=Path,
        default=results
        / "astra-sim-fidelity-matrix/astra_sim_fidelity_matrix.csv",
    )
    parser.add_argument(
        "--nvl72",
        type=Path,
        default=results
        / "astra-sim-nvl72-matrix/astra_sim_fidelity_matrix.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=results
        / "astra-sim-fidelity-matrix/astra_sim_fidelity_matrix.csv",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = [row for row in read_rows(args.base) if row["platform"] != "nvl72"]
    rows.extend(read_rows(args.nvl72))
    rows.sort(
        key=lambda row: (
            row["backend"],
            row["platform"],
            row["config"],
            int(row["data_size_bytes"]),
        )
    )
    fields = list(rows[0])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    coverage: dict[str, dict[str, dict[str, int]]] = {}
    for row in rows:
        counts = coverage.setdefault(row["backend"], {}).setdefault(
            row["platform"], {}
        )
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    reference_points = {
        (row["platform"], row["config"], int(row["data_size_bytes"]))
        for row in rows
    }
    astra_dir = ROOT / "external/astra-sim"
    provenance = {
        "astraSimRepository": "https://github.com/astra-sim/astra-sim.git",
        "astraSimCommit": subprocess.check_output(
            ["git", "-C", str(astra_dir), "rev-parse", "HEAD"], text=True
        ).strip(),
        "coreWeaveRepository": "https://github.com/coreweave/nccl-tests",
        "coreWeaveCommit": "5df7d3a3b35458c4663fb457edd79ab5c3962644",
        "matrixCoverage": coverage,
        "referencePoints": len(reference_points),
        "nvl72Ns3PacketBytes": 8 * 1024 * 1024,
        "nvl72Htsim": "512 MiB and 1 GiB complete; larger points exceed the capped run time",
        "resultCsv": str(args.output.resolve()),
    }
    (args.output.parent / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print(f"Wrote {len(rows)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
