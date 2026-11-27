#!/usr/bin/env python3
"""Merge the calibrated UB AllToAll sweep into the canonical UB dataset."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


COLLECTIVES = ("allreduce", "allgather", "reducescatter", "alltoall")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def merge_complete(paths: list[Path], latency_field: str) -> list[dict[str, str]]:
    merged: dict[tuple[str, int], dict[str, str]] = {}
    for path in paths:
        for row in read_rows(path):
            if row.get("status", "complete") != "complete":
                continue
            key = (row["collective"].lower(), int(row["data_size_bytes"]))
            value = float(row[latency_field])
            if not math.isfinite(value):
                raise ValueError(f"non-finite latency in {path}: {key}")
            if key in merged and not math.isclose(
                float(merged[key][latency_field]), value, rel_tol=1e-9, abs_tol=1e-9
            ):
                raise ValueError(f"conflicting duplicate in {path}: {key}")
            merged[key] = row
    order = {collective: index for index, collective in enumerate(COLLECTIVES)}
    return sorted(
        merged.values(),
        key=lambda row: (order[row["collective"].lower()], int(row["data_size_bytes"])),
    )


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize_reference(rows: list[dict[str, str]]) -> dict[str, object]:
    by_collective = {}
    for collective in COLLECTIVES:
        subset = [row for row in rows if row["collective"].lower() == collective]
        latencies = [float(row["latency_us"]) for row in subset]
        by_collective[collective] = {
            "runs": len(subset),
            "complete": len(subset),
            "minLatencyUs": min(latencies),
            "maxLatencyUs": max(latencies),
        }
    return {
        "runs": len(rows),
        "complete": len(rows),
        "byCollective": by_collective,
        "rows": 8,
        "cols": 8,
        "dependencyMode": "wavefront",
        "linkRateGbps": 448,
        "linkDelayNs": 100,
        "flowControl": "CBFC",
        "enableRetrans": False,
        "unsupported": {
            "collective": "alltoall",
            "dataSizeBytes": 1024**3,
            "reason": "the reference run reaches its simulation stop without completing any transfer",
        },
    }


def combine_details(reference: list[dict[str, str]], simulation: list[dict[str, str]]) -> list[dict[str, str]]:
    references = {
        (row["collective"].lower(), int(row["data_size_bytes"])): float(row["latency_us"])
        for row in reference
    }
    details = []
    for row in simulation:
        key = (row["collective"].lower(), int(row["data_size_bytes"]))
        if key not in references:
            raise ValueError(f"simulation point lacks a reference: {key}")
        output = dict(row)
        measured = references[key]
        simulated = float(output["sim_time_us"])
        output["real_time_us"] = f"{measured:.12g}"
        output["error_pct"] = f"{abs(simulated - measured) / measured * 100.0:.12g}"
        details.append(output)
    return details


def summarize_details(rows: list[dict[str, str]]) -> dict[str, object]:
    by_collective = {}
    for collective in COLLECTIVES:
        subset = [row for row in rows if row["collective"].lower() == collective]
        errors = [float(row["error_pct"]) for row in subset]
        by_collective[collective] = {
            "runs": len(subset),
            "complete": len(subset),
            "mapePercent": sum(errors) / len(errors),
        }
    errors = [float(row["error_pct"]) for row in rows]
    return {
        "runs": len(rows),
        "complete": len(rows),
        "mapePercent": sum(errors) / len(errors),
        "byCollective": by_collective,
    }


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[5]
    results = root / "src/gpu-cluster/configs/results"
    paper = root / "doc/paper/experiments/exp1_protocolmodel/parsed"
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-base", type=Path, default=results / "ns3-ub-collective-reference/ns3_ub_collective_latency.csv")
    parser.add_argument("--reference-a2a", type=Path, default=Path("/tmp/ns3-ub-a2a-reference/ns3_ub_collective_latency.csv"))
    parser.add_argument("--simulation-base", type=Path, default=results / "huawei-ub-calibrated-ns3ub-final/huawei_ub_collective_latency.csv")
    parser.add_argument("--simulation-a2a", type=Path, default=results / "huawei-ub-a2a-calibrated/huawei_ub_collective_latency.csv")
    parser.add_argument("--reference-output", type=Path, default=results / "ns3-ub-collective-reference/ns3_ub_collective_latency.csv")
    parser.add_argument("--simulation-output", type=Path, default=results / "huawei-ub-calibrated-ns3ub-final/huawei_ub_collective_latency.csv")
    parser.add_argument("--paper-reference-output", type=Path, default=paper / "exp1_4_ns3ub_8x8_reference.csv")
    parser.add_argument("--paper-details-output", type=Path, default=paper / "exp1_4_ub_8x8_details.csv")
    parser.add_argument("--paper-summary-output", type=Path, default=paper / "exp1_4_ub_8x8_summary.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    reference = merge_complete([args.reference_base, args.reference_a2a], "latency_us")
    simulation = merge_complete([args.simulation_base, args.simulation_a2a], "sim_time_us")
    details = combine_details(reference, simulation)
    if len(reference) != 67 or len(simulation) != 67:
        raise ValueError(f"expected 67 UB points, found {len(reference)} reference and {len(simulation)} simulation")
    write_rows(args.reference_output, reference)
    write_rows(args.simulation_output, simulation)
    write_rows(args.paper_reference_output, reference)
    write_rows(args.paper_details_output, details)
    reference_summary = summarize_reference(reference)
    simulation_summary = summarize_details(details)
    (args.reference_output.parent / "ns3_ub_collective_summary.json").write_text(
        json.dumps(reference_summary, indent=2) + "\n"
    )
    (args.simulation_output.parent / "huawei_ub_collective_summary.json").write_text(
        json.dumps(simulation_summary, indent=2) + "\n"
    )
    args.paper_summary_output.write_text(json.dumps(simulation_summary, indent=2) + "\n")
    print(json.dumps(simulation_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
