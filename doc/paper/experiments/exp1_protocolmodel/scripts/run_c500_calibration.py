#!/usr/bin/env python3
"""Calibrate ProtoBridge against the Gen5 C500 MCCL sweeps."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
BASE = ROOT / "doc/paper/experiments/exp1_protocolmodel"
DEFAULT_REFERENCE = BASE / "reference/c500_mccl_bus_bandwidth.csv"
DEFAULT_OUT = BASE / "parsed"
DEFAULT_CACHE = (
    ROOT / "src/gpu-cluster/configs/results/c500-mccl-calibration/base_runs.json"
)
DEFAULT_BINARY = ROOT / "build/scratch/ns3.47-gpu-cluster-sim-default"

COLLECTIVES = {
    "all_reduce_perf": "allreduce",
    "all_gather_perf": "allgather",
    "reduce_scatter_perf": "reducescatter",
    "alltoall_perf": "alltoall",
}
GPU_COUNTS = (4, 8)
HOST_PATH_BANDWIDTH_GBPS = 1024
HOST_PATH_LATENCY_NS = 500
STARTUP_PROBE_NS = 1000
SIZE_LABELS = (
    "1K",
    "2K",
    "4K",
    "8K",
    "16K",
    "32K",
    "64K",
    "128K",
    "256K",
    "512K",
    "1M",
    "2M",
    "4M",
    "8M",
    "16M",
    "32M",
    "64M",
    "128M",
    "256M",
    "512M",
    "1G",
    "2G",
)
SIM_TIME_RE = re.compile(r"^simTimeNs=(\d+)$", re.MULTILINE)


def size_bytes(label: str) -> int:
    multipliers = {"K": 1024, "M": 1024**2, "G": 1024**3}
    return int(label[:-1]) * multipliers[label[-1]]


def bus_factor(collective: str, num_gpus: int) -> float:
    factor = (num_gpus - 1.0) / num_gpus
    return 2.0 * factor if collective == "allreduce" else factor


def read_reference(path: Path) -> list[dict[str, object]]:
    generation = ""
    header: list[str] | None = None
    rows: list[dict[str, object]] = []
    with path.open(newline="") as handle:
        for raw in csv.reader(handle):
            if not raw:
                continue
            if len(raw) == 1 and raw[0].startswith("RC Gen"):
                generation = raw[0].split()[-1].lower()
                header = None
                continue
            if raw[0] == "mccl_test":
                header = raw
                continue
            if (
                generation != "gen5"
                or not header
                or raw[0] not in COLLECTIVES
                or int(raw[1]) not in GPU_COUNTS
            ):
                continue
            values = dict(zip(header, raw))
            collective = COLLECTIVES[raw[0]]
            num_gpus = int(raw[1])
            factor = bus_factor(collective, num_gpus)
            for label in SIZE_LABELS:
                data_size = size_bytes(label)
                bus_bandwidth = float(values[label])
                latency_us = data_size * factor / (bus_bandwidth * 1000.0)
                rows.append(
                    {
                        "rc_generation": generation,
                        "collective": collective,
                        "num_gpus": num_gpus,
                        "data_size_bytes": data_size,
                        "bus_bandwidth_gbps": bus_bandwidth,
                        "bus_factor": factor,
                        "reference_latency_us": latency_us,
                    }
                )
    expected = len(GPU_COUNTS) * len(COLLECTIVES) * len(SIZE_LABELS)
    if len(rows) != expected:
        raise ValueError(f"expected {expected} C500 points, found {len(rows)}")
    return rows


def run_command(binary: Path,
                num_gpus: int,
                collective: str,
                data_size: int,
                efficiency: float,
                startup_ns: int) -> int:
    if num_gpus == 4:
        topology_args = [
            "--topology=fullmesh",
            "--algorithm=fullmesh",
            "--numGpus=4",
        ]
    elif num_gpus == 8:
        algorithm = "fullmesh" if collective == "alltoall" else "hierarchical"
        topology_args = [
            "--topology=fullmesh",
            f"--algorithm={algorithm}",
            "--numNodes=2",
            "--gpusPerNode=4",
            "--intraNodeTopology=fullmesh",
            "--intraNodeAlgorithm=fullmesh",
            "--interNodeTopology=host",
            f"--interNodeBandwidth={HOST_PATH_BANDWIDTH_GBPS}",
            f"--interNodeLatency={HOST_PATH_LATENCY_NS}",
            "--interNodeFabricType=MetaXLink",
            "--interNodeStartup=0",
        ]
    else:
        raise ValueError(f"unsupported C500 GPU count: {num_gpus}")

    command = [
        str(binary),
        f"--collective={collective}",
        *topology_args,
        f"--dataSize={data_size}",
        "--bandwidth=512",
        "--latency=5000",
        "--protocolModel=ns3::McclProtocolModel",
        "--fabricType=MetaXLink",
        f"--startupLL={startup_ns}",
        f"--startupLL128={startup_ns}",
        f"--startupSIMPLE={startup_ns}",
        f"--protocolWireEfficiency={efficiency:.12g}",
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


def load_cache(path: Path) -> dict[str, int]:
    if not path.exists():
        return {}
    return {key: int(value) for key, value in json.loads(path.read_text()).items()}


def save_cache(path: Path, cache: dict[str, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(sorted(cache.items())), indent=2) + "\n")


def weighted_median(values: list[tuple[float, float]]) -> float:
    ordered = sorted(values)
    threshold = sum(weight for _, weight in ordered) / 2.0
    cumulative = 0.0
    for value, weight in ordered:
        cumulative += weight
        if cumulative >= threshold:
            return value
    return ordered[-1][0]


def fit_collective(reference: list[dict[str, object]],
                   base_ns: dict[int, int],
                   half_efficiency_ns: dict[int, int],
                   startup_probe_ns: dict[int, int]) -> dict[str, float | int]:
    components: dict[int, tuple[float, float, float]] = {}
    for row in reference:
        size = int(row["data_size_bytes"])
        base = float(base_ns[size])
        transfer = max(0.0, float(half_efficiency_ns[size]) - base)
        fixed = max(0.0, base - transfer)
        startup_coefficient = max(
            0.0,
            (float(startup_probe_ns[size]) - base) / STARTUP_PROBE_NS,
        )
        components[size] = fixed, transfer, startup_coefficient

    best: tuple[float, float, int] | None = None
    for efficiency_milli in range(100, 1001):
        efficiency = efficiency_milli / 1000.0
        residuals: list[tuple[float, float]] = []
        for row in reference:
            size = int(row["data_size_bytes"])
            fixed, transfer, startup_coefficient = components[size]
            scaled = fixed + transfer / efficiency
            reference_ns = float(row["reference_latency_us"]) * 1000.0
            if startup_coefficient > 0:
                residuals.append(
                    (
                        (reference_ns - scaled) / startup_coefficient,
                        startup_coefficient / reference_ns,
                    )
                )
        startup_ns = int(
            round(min(100000.0, max(0.0, weighted_median(residuals))))
        ) if residuals else 0
        errors = []
        for row in reference:
            size = int(row["data_size_bytes"])
            fixed, transfer, startup_coefficient = components[size]
            prediction = (
                fixed
                + transfer / efficiency
                + startup_coefficient * startup_ns
            )
            reference_ns = float(row["reference_latency_us"]) * 1000.0
            errors.append(abs(prediction - reference_ns) / reference_ns * 100.0)
        candidate = (sum(errors) / len(errors), efficiency, startup_ns)
        if best is None or candidate < best:
            best = candidate
    assert best is not None
    return {
        "fit_mape_percent": best[0],
        "wire_efficiency": best[1],
        "startup_ns": best[2],
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    reference = read_reference(args.reference)
    reference_csv = args.out_dir / "exp1_3_c500_reference.csv"
    write_csv(reference_csv, reference)

    cache = {} if args.force else load_cache(args.cache)
    profiles = (
        ("eff1-startup0", 1.0, 0),
        ("eff0.5-startup0", 0.5, 0),
        (f"eff1-startup{STARTUP_PROBE_NS}", 1.0, STARTUP_PROBE_NS),
    )
    pending: list[tuple[str, int, str, int, float, int]] = []
    configurations = sorted(
        {
            (int(row["num_gpus"]), str(row["collective"]))
            for row in reference
        }
    )
    for num_gpus, collective in configurations:
        for data_size in sorted(
            int(row["data_size_bytes"])
            for row in reference
            if row["num_gpus"] == num_gpus and row["collective"] == collective
        ):
            for profile, efficiency, startup_ns in profiles:
                key = f"gen5:{num_gpus}:{collective}:{data_size}:{profile}:host-v2"
                if key not in cache:
                    pending.append(
                        (key, num_gpus, collective, data_size, efficiency, startup_ns)
                    )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                run_command,
                args.binary,
                num_gpus,
                collective,
                size,
                efficiency,
                startup_ns,
            ): (key, num_gpus, collective, size)
            for key, num_gpus, collective, size, efficiency, startup_ns in pending
        }
        for index, future in enumerate(as_completed(futures), start=1):
            key, num_gpus, collective, size = futures[future]
            cache[key] = future.result()
            save_cache(args.cache, cache)
            print(
                f"[base {index:3d}/{len(pending):3d}] "
                f"{num_gpus} GPU {collective:13s} {size:12d} B "
                f"{cache[key] / 1000.0:10.3f} us",
                flush=True,
            )

    parameters: dict[str, dict[str, float | int]] = {}
    for num_gpus, collective in configurations:
        rows = [
            row
            for row in reference
            if row["num_gpus"] == num_gpus and row["collective"] == collective
        ]
        base = {
            int(row["data_size_bytes"]):
            cache[
                f"gen5:{num_gpus}:{collective}:{int(row['data_size_bytes'])}:"
                "eff1-startup0:host-v2"
            ]
            for row in rows
        }
        half_efficiency = {
            int(row["data_size_bytes"]):
            cache[
                f"gen5:{num_gpus}:{collective}:{int(row['data_size_bytes'])}:"
                "eff0.5-startup0:host-v2"
            ]
            for row in rows
        }
        startup_probe = {
            int(row["data_size_bytes"]):
            cache[
                f"gen5:{num_gpus}:{collective}:{int(row['data_size_bytes'])}:"
                f"eff1-startup{STARTUP_PROBE_NS}:host-v2"
            ]
            for row in rows
        }
        parameters[f"{num_gpus}-{collective}"] = fit_collective(
            rows,
            base,
            half_efficiency,
            startup_probe,
        )

    final_predictions: dict[tuple[int, str, int], int] = {}
    jobs = []
    for num_gpus, collective in configurations:
        parameter = parameters[f"{num_gpus}-{collective}"]
        for data_size in sorted(
            int(row["data_size_bytes"])
            for row in reference
            if row["num_gpus"] == num_gpus and row["collective"] == collective
        ):
            jobs.append((num_gpus, collective, data_size, parameter))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                run_command,
                args.binary,
                num_gpus,
                collective,
                data_size,
                float(parameter["wire_efficiency"]),
                int(parameter["startup_ns"]),
            ): (num_gpus, collective, data_size)
            for num_gpus, collective, data_size, parameter in jobs
        }
        for index, future in enumerate(as_completed(futures), start=1):
            num_gpus, collective, data_size = futures[future]
            final_predictions[(num_gpus, collective, data_size)] = future.result()
            print(
                f"[final {index:3d}/{len(jobs):3d}] "
                f"{num_gpus} GPU {collective:13s} {data_size:12d} B",
                flush=True,
            )

    details: list[dict[str, object]] = []
    for row in reference:
        collective = str(row["collective"])
        num_gpus = int(row["num_gpus"])
        data_size = int(row["data_size_bytes"])
        simulation_us = final_predictions[(num_gpus, collective, data_size)] / 1000.0
        reference_us = float(row["reference_latency_us"])
        error = abs(simulation_us - reference_us) / reference_us * 100.0
        parameter = parameters[f"{num_gpus}-{collective}"]
        topology = (
            "4-GPU P2P full mesh"
            if num_gpus == 4
            else "two 4-GPU P2P domains with a shared Gen5 host path"
        )
        details.append(
            {
                "config": f"{collective}-{num_gpus}gpu",
                "label": f"C500 {collective} {num_gpus} GPU",
                "collective": collective,
                "rc_generation": row["rc_generation"],
                "fit_split": "calibration",
                "num_gpus": num_gpus,
                "data_size_bytes": data_size,
                "bus_bandwidth_gbps": row["bus_bandwidth_gbps"],
                "reference_latency_us": f"{reference_us:.12g}",
                "sim_time_us": f"{simulation_us:.12g}",
                "error_pct": f"{error:.12g}",
                "startup_ns": parameter["startup_ns"],
                "wire_efficiency": parameter["wire_efficiency"],
                "protocol": "MCCL",
                "topology": topology,
                "links_per_gpu": 3,
                "per_link_bandwidth_gbps": 512,
                "per_link_latency_ns": 5000,
                "host_path_bandwidth_gbps": (
                    HOST_PATH_BANDWIDTH_GBPS if num_gpus == 8 else ""
                ),
                "host_path_latency_ns": HOST_PATH_LATENCY_NS if num_gpus == 8 else "",
            }
        )

    summary: list[dict[str, object]] = []
    for config in sorted({str(row["config"]) for row in details}):
        rows = [row for row in details if row["config"] == config]
        errors = [float(row["error_pct"]) for row in rows]
        summary.append(
            {
                "config": config,
                "label": rows[0]["label"],
                "avg_mape": f"{sum(errors) / len(errors):.12g}",
                "max_error": f"{max(errors):.12g}",
                "min_error": f"{min(errors):.12g}",
                "n_sizes": len(rows),
                "fit_split": rows[0]["fit_split"],
            }
        )

    details_csv = args.out_dir / "exp1_3_c500_details.csv"
    summary_csv = args.out_dir / "exp1_3_c500_summary.csv"
    params_json = args.out_dir / "exp1_3_c500_calibration.json"
    write_csv(details_csv, details)
    write_csv(summary_csv, summary)
    params_json.write_text(
        json.dumps(
            {
                "topologySource": "/share_data/zhuyu/distributed-inference-model/src/gpu/c500.py",
                "topology": {
                    "scaleUpDomainGpus": 4,
                    "type": "P2P_FULL_MESH",
                    "linksPerGpu": 3,
                    "perLinkBandwidthGBps": 64.0,
                    "perLinkLatencyUs": 5.0,
                },
                "calibration": {
                    "fit": "RC Gen5, 4 and 8 GPUs",
                    "objective": (
                        "MAPE over 22 message sizes from 1 KiB to 2 GiB "
                        "for each GPU-count/collective configuration"
                    ),
                    "parameters": parameters,
                },
                "hostPath": {
                    "organization": "two four-GPU domains connected by a shared host path",
                    "aggregateBandwidthGbps": HOST_PATH_BANDWIDTH_GBPS,
                    "linkLatencyNs": HOST_PATH_LATENCY_NS,
                },
                "artifacts": {
                    "reference": str(reference_csv),
                    "details": str(details_csv),
                    "summary": str(summary_csv),
                },
            },
            indent=2,
        )
        + "\n"
    )

    print(json.dumps(parameters, indent=2))
    for row in summary:
        print(
            f"{row['config']:24s} {float(row['avg_mape']):7.3f}% "
            f"({row['fit_split']}, {row['n_sizes']} sizes)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
