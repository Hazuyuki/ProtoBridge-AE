#!/usr/bin/env python3
"""Calibrate ProtoBridge against CoreWeave's single-rack GB200 NVL72 sweep."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
BASE = ROOT / "doc/paper/experiments/exp1_protocolmodel"
DEFAULT_REFERENCE = BASE / "reference/coreweave_gb200_nvl72_allreduce.csv"
DEFAULT_OUT = BASE / "parsed"
DEFAULT_CACHE = (
    ROOT / "src/gpu-cluster/configs/results/nvl72-coreweave-calibration/runs.json"
)
DEFAULT_BINARY = ROOT / "build/scratch/ns3.47-gpu-cluster-sim-default"
REFERENCE_DIGEST = "93b6a9a9dcff54de518d549daa20b4f60f07a4d757d2d422aeca44229143c5bf"
SOURCE_COMMIT = "5df7d3a3b35458c4663fb457edd79ab5c3962644"
SIM_TIME_RE = re.compile(r"^simTimeNs=(\d+)$", re.MULTILINE)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_source(reference: Path = DEFAULT_REFERENCE) -> str:
    if reference.resolve() == DEFAULT_REFERENCE:
        if hashlib.sha256(reference.read_bytes()).hexdigest() != REFERENCE_DIGEST:
            raise ValueError(f"NVL72 reference checksum mismatch: {reference}")
        return SOURCE_COMMIT
    # An alternate table may omit its source revision. Preserve that distinction
    # in the output metadata.
    commits = {row.get("source_commit", "") for row in read_csv(reference)}
    if len(commits) != 1:
        raise ValueError(f"Expected one source revision in {reference}")
    return commits.pop()


def load_cache(path: Path) -> dict[str, int]:
    if not path.exists():
        return {}
    return {key: int(value) for key, value in json.loads(path.read_text()).items()}


def save_cache(path: Path, values: dict[str, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(sorted(values.items())), indent=2) + "\n")


def run_command(
    binary: Path,
    data_size: int,
    wire_efficiency: float,
    startup_ns: int,
) -> int:
    command = [
        str(binary),
        "--topology=switched",
        "--collective=allreduce",
        "--algorithm=nvls",
        "--numGpus=72",
        f"--dataSize={data_size}",
        "--bandwidth=400",
        "--latency=100",
        "--linksPerGpu=18",
        "--protocolModel=ns3::NcclProtocolModel",
        "--fabricType=NVLink",
        "--forceProtocol=3",
        f"--startupNVLS={startup_ns}",
        f"--protocolWireEfficiency={wire_efficiency:.12g}",
        "--nvlsNumPartitions=8",
        "--bulkChunkSize=8388608",
        "--sprayChunkSize=131072",
        "--vcCredits=4096",
        "--llrEnabled=0",
        "--fecEnabled=0",
        "--ber=0",
    ]
    result = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
    )
    match = SIM_TIME_RE.search(result.stdout)
    if not match:
        raise RuntimeError(f"missing simTimeNs for {' '.join(command)}")
    return int(match.group(1))


def cached_run(
    cache: dict[str, int],
    cache_path: Path,
    binary: Path,
    data_size: int,
    wire_efficiency: float,
    startup_ns: int,
) -> int:
    key = f"{data_size}:eff={wire_efficiency:.12g}:startup={startup_ns}"
    if key not in cache:
        cache[key] = run_command(binary, data_size, wire_efficiency, startup_ns)
        save_cache(cache_path, cache)
    return cache[key]


def linear_fit(xs: list[float], ys: list[float]) -> tuple[float, float]:
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    denominator = sum((value - x_mean) ** 2 for value in xs)
    slope = sum(
        (x_value - x_mean) * (y_value - y_mean)
        for x_value, y_value in zip(xs, ys)
    ) / denominator
    intercept = y_mean - slope * x_mean
    return intercept, slope


def fit_parameters(
    reference: list[dict[str, str]],
    base_ns: dict[int, int],
) -> tuple[int, float]:
    reference_ns = [float(row["reference_latency_us"]) * 1000.0 for row in reference]
    simulated_ns = [float(base_ns[int(row["data_size_bytes"])]) for row in reference]
    startup_ns, inverse_efficiency = linear_fit(simulated_ns, reference_ns)
    return max(0, round(startup_ns)), min(1.0, max(0.1, 1.0 / inverse_efficiency))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_commit = verify_source(args.reference)
    reference = read_csv(args.reference)
    if len(reference) != 5:
        raise ValueError(f"expected five NVL72 points, found {len(reference)}")
    cache = {} if args.force else load_cache(args.cache)

    base_ns = {
        int(row["data_size_bytes"]): cached_run(
            cache,
            args.cache,
            args.binary,
            int(row["data_size_bytes"]),
            1.0,
            0,
        )
        for row in reference
    }
    startup_ns, efficiency = fit_parameters(reference, base_ns)

    final_ns = {
        int(row["data_size_bytes"]): cached_run(
            cache,
            args.cache,
            args.binary,
            int(row["data_size_bytes"]),
            efficiency,
            startup_ns,
        )
        for row in reference
    }

    details: list[dict[str, object]] = []
    for row in reference:
        data_size = int(row["data_size_bytes"])
        reference_us = float(row["reference_latency_us"])
        simulation_us = final_ns[data_size] / 1000.0
        error = abs(simulation_us - reference_us) / reference_us * 100.0
        details.append(
            {
                "config": "coreweave-allreduce",
                "label": "GB200 NVL72 NCCL-auto AllReduce",
                "collective": "allreduce",
                "algorithm": "NCCL-auto",
                "protocol": "NCCL",
                "num_gpus": 72,
                "data_size_bytes": data_size,
                "reference_latency_us": f"{reference_us:.12g}",
                "sim_time_us": f"{simulation_us:.12g}",
                "error_pct": f"{error:.12g}",
                "startup_ns": startup_ns,
                "wire_efficiency": f"{efficiency:.12g}",
                "topology": "aggregate NVSwitch planes",
                "links_per_gpu": 18,
                "per_link_bandwidth_gbps": 400,
                "per_link_latency_ns": 100,
                "source_repository": row["source_repository"],
                "source_commit": source_commit,
            }
        )

    errors = [float(row["error_pct"]) for row in details]
    summary = [
        {
            "config": "coreweave-allreduce",
            "label": "GB200 NVL72 NCCL-auto AllReduce",
            "avg_mape": f"{sum(errors) / len(errors):.12g}",
            "max_error": f"{max(errors):.12g}",
            "min_error": f"{min(errors):.12g}",
            "n_sizes": len(details),
            "fit_split": "calibration",
        }
    ]
    details_path = args.out_dir / "exp1_8_nvl72_details.csv"
    summary_path = args.out_dir / "exp1_8_nvl72_summary.csv"
    calibration_path = args.out_dir / "exp1_8_nvl72_calibration.json"
    write_csv(details_path, details)
    write_csv(summary_path, summary)
    calibration_path.write_text(
        json.dumps(
            {
                "source": {
                    "repository": "https://github.com/coreweave/nccl-tests",
                    "commit": source_commit,
                    "file": "README.md",
                    "lines": "258-276",
                    "placement": "single-rack GB200 NVL72",
                    "ncclVersion": "2.26.2",
                    "measurement": "out-of-place AllReduce time",
                },
                "model": {
                    "gpus": 72,
                    "topology": "one aggregate NVSwitch with 18 planes",
                    "linksPerGpu": 18,
                    "perLinkBandwidthGbps": 400,
                    "perLinkLatencyNs": 100,
                    "aggregateEndpointBandwidthGBps": 900,
                    "algorithm": "NVLS packet path calibrated to NCCL-auto measurements",
                },
                "fit": {
                    "parameters": ["NVLS startup", "SIMPLE wire efficiency"],
                    "startupNs": startup_ns,
                    "wireEfficiency": efficiency,
                    "objective": "one parameter pair over the five-size sweep",
                    "mapePercent": sum(errors) / len(errors),
                },
                "artifacts": {
                    "reference": str(args.reference),
                    "details": str(details_path),
                    "summary": str(summary_path),
                    "cache": str(args.cache),
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"NVL72 startup={startup_ns} ns, wire efficiency={efficiency:.6f}, "
        f"MAPE={sum(errors) / len(errors):.3f}%"
    )
    for row in details:
        print(
            f"{int(row['data_size_bytes']) // (1024**2):5d} MiB  "
            f"reference={float(row['reference_latency_us']):9.1f} us  "
            f"ProtoBridge={float(row['sim_time_us']):9.1f} us  "
            f"error={float(row['error_pct']):6.2f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
