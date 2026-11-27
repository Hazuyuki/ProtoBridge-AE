#!/usr/bin/env python3
"""Replace substituted-topology HTSim rows with explicit-graph reruns."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


PLATFORMS = {"c500", "ub", "nvl72"}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def row_key(row: dict[str, str]) -> tuple[str, str, str, int]:
    return (
        row["backend"],
        row["platform"],
        row["config"],
        int(row["data_size_bytes"]),
    )


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[5]
    results = root / "src/gpu-cluster/configs/results"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--matrix",
        type=Path,
        default=results
        / "astra-sim-fidelity-matrix/astra_sim_fidelity_matrix.csv",
    )
    parser.add_argument(
        "--rerun",
        type=Path,
        default=results
        / "astra-sim-htsim-graph-rerun/astra_sim_fidelity_matrix.csv",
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
    matrix = read_rows(args.matrix)
    rerun = read_rows(args.rerun)

    expected = {
        row_key(row)
        for row in matrix
        if row["backend"] == "htsim" and row["platform"] in PLATFORMS
    }
    replacement = {row_key(row): row for row in rerun}
    if len(replacement) != len(rerun):
        raise ValueError("HTSim rerun contains duplicate rows")
    if set(replacement) != expected:
        raise ValueError(
            "HTSim rerun key mismatch: "
            f"missing={len(expected - set(replacement))}, "
            f"extra={len(set(replacement) - expected)}"
        )
    incomplete = [
        key for key, row in replacement.items() if row["status"] != "complete"
    ]
    if incomplete:
        raise ValueError(f"HTSim rerun contains incomplete rows: {incomplete[:5]}")

    merged = [replacement.get(row_key(row), row) for row in matrix]
    if len({row_key(row) for row in merged}) != len(merged):
        raise ValueError("merged matrix contains duplicate rows")
    merged.sort(key=row_key)

    fields = list(matrix[0])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(merged)
    temporary.replace(args.output)

    coverage: dict[str, dict[str, dict[str, int]]] = {}
    for row in merged:
        counts = coverage.setdefault(row["backend"], {}).setdefault(
            row["platform"], {}
        )
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    provenance_path = args.output.parent / "provenance.json"
    provenance = (
        json.loads(provenance_path.read_text())
        if provenance_path.exists()
        else {}
    )
    provenance.update(
        {
            "matrixCoverage": coverage,
            "referencePoints": len(merged) // len({row["backend"] for row in merged}),
            "htsimBackendTopology": {
                "h200": "generated full-bisection FatTree",
                "c500": "4-GPU direct full mesh or two 4-GPU domains connected through a shared Gen5 host path",
                "ub": "8x8 row-column full mesh with shortest-path routing",
                "nvl72": "72 GPUs across 18 independent NVSwitch planes",
            },
            "htsimGraphRerun": str(args.rerun.resolve()),
            "htsimGraphRerunRows": len(rerun),
            "resultCsv": str(args.output.resolve()),
        }
    )
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")

    statuses = Counter(row["status"] for row in rerun)
    print(
        f"Replaced {len(rerun)} HTSim rows in {args.output}; "
        f"rerun status={dict(statuses)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
