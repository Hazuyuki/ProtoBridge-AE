#!/usr/bin/env python3
"""Replace C500 rows in the full ASTRA fidelity matrix."""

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
        "--legacy",
        type=Path,
        default=results / "astra-sim-fidelity-matrix/astra_sim_fidelity_matrix.csv",
    )
    parser.add_argument(
        "--c500",
        type=Path,
        default=results / "astra-sim-c500-gen5-matrix/astra_sim_fidelity_matrix.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=results / "astra-sim-fidelity-matrix/astra_sim_fidelity_matrix.csv",
    )
    return parser.parse_args()


def write_provenance(path: Path, rows: list[dict[str, str]]) -> None:
    backends = sorted({row["backend"] for row in rows})
    platforms = sorted({row["platform"] for row in rows})
    endpoint_delays: dict[str, dict[str, int]] = {}
    coverage: dict[str, dict[str, dict[str, int]]] = {}
    for row in rows:
        platform = row["platform"]
        delay = int(row["endpoint_delay_ns"])
        backend_delays = endpoint_delays.setdefault(row["backend"], {})
        if platform in backend_delays and backend_delays[platform] != delay:
            raise ValueError(
                f"inconsistent endpoint delay for {row['backend']}:{platform}"
            )
        backend_delays[platform] = delay

        status_counts = coverage.setdefault(row["backend"], {}).setdefault(platform, {})
        status = row["status"]
        status_counts[status] = status_counts.get(status, 0) + 1

    reference_points = {
        (row["platform"], row["config"], int(row["data_size_bytes"]))
        for row in rows
    }
    astra_dir = ROOT / "external" / "astra-sim"
    provenance = {
        "astraSimRepository": "https://github.com/astra-sim/astra-sim.git",
        "astraSimCommit": subprocess.check_output(
            ["git", "-C", str(astra_dir), "rev-parse", "HEAD"], text=True
        ).strip(),
        "invocationBackends": backends,
        "invocationPlatforms": platforms,
        "rawEndpointDelayNs": endpoint_delays,
        "matrixCoverage": coverage,
        "referencePoints": len(reference_points),
        "ubAllToAllTopology": "ASTRA analytical and ns-3 use a 1D FullyConnected approximation; the external ns-3-UB reference uses an 8x8 row-column fabric.",
        "htsimBackendTopology": {
            "h200": "generated full-bisection FatTree",
            "c500": "4-GPU direct full mesh or two 4-GPU domains connected through an aggregate Gen5 host path",
            "ub": "8x8 row-column full mesh with shortest-path routing",
            "nvl72": "72 GPUs across 18 independent NVSwitch planes",
        },
        "htsimLocalGuard": "HTSimSession ignores duplicate flow-completion callbacks after the first callback has retired the flow; reported completion time is unchanged.",
        "resultCsv": str(path.resolve()),
    }
    (path.parent / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )


def main() -> int:
    args = parse_args()
    rows = [
        row for row in read_rows(args.legacy)
        if row["platform"] != "c500"
    ]
    rows.extend(read_rows(args.c500))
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
    write_provenance(args.output, rows)
    print(f"Wrote {len(rows)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
