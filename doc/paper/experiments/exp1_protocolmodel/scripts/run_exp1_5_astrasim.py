#!/usr/bin/env python3
"""Run matched ASTRA-sim backends against the 8x8 ns-3-UB reference."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


COLLECTIVES = ("allreduce", "allgather", "reducescatter")
BACKENDS = ("analytical-unaware", "analytical-aware", "ns3")
SIZES = (
    1024,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
    262144,
    524288,
    1048576,
    2097152,
    4194304,
    8388608,
    16777216,
    67108864,
    268435456,
    1073741824,
)
COMM_ENUM_NAMES = {
    "allreduce": "ALL_REDUCE",
    "allgather": "ALL_GATHER",
    "reducescatter": "REDUCE_SCATTER",
}
RESULT_FIELDS = (
    "backend",
    "collective",
    "data_size_bytes",
    "data_size",
    "astra_comm_size_bytes",
    "num_ranks",
    "status",
    "latency_us",
    "reference_latency_us",
    "error_pct",
    "wall_time_s",
    "returncode",
    "log_path",
)
FINISH_RE = re.compile(r"sys\[(\d+)\] finished, (\d+) cycles")


def parse_size(text: str) -> int:
    value = text.strip().upper()
    for suffix, multiplier in (
        ("GB", 1024**3),
        ("MB", 1024**2),
        ("KB", 1024),
        ("B", 1),
    ):
        if value.endswith(suffix):
            return int(float(value[: -len(suffix)]) * multiplier)
    return int(value)


def format_size(value: int) -> str:
    for suffix, multiplier in (("GB", 1024**3), ("MB", 1024**2), ("KB", 1024)):
        if value >= multiplier and value % multiplier == 0:
            return f"{value // multiplier}{suffix}"
    return f"{value}B"


def run_git(path: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), *args],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return result.stdout.strip()


def write_configs(
    config_dir: Path,
    output_dir: Path,
    num_ranks: int,
    endpoint_delay_ns: int,
) -> dict[str, Path]:
    config_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    system = config_dir / "system_ring_1chunk.json"
    system.write_text(
        json.dumps(
            {
                "scheduling-policy": "LIFO",
                "endpoint-delay": endpoint_delay_ns,
                "active-chunks-per-dimension": 1,
                "preferred-dataset-splits": 1,
                "all-reduce-implementation": ["ring"],
                "all-gather-implementation": ["ring"],
                "reduce-scatter-implementation": ["ring"],
                "all-to-all-implementation": ["ring"],
                "collective-optimization": "localBWAware",
                "local-mem-bw": 1600,
                "boost-mode": 0,
                "roofline-enabled": 0,
                "peak-perf": 900,
            },
            indent=2,
        )
        + "\n"
    )

    analytical = config_dir / "network_ring_64.yml"
    analytical.write_text(
        "topology: [ Ring ]\n"
        f"npus_count: [ {num_ranks} ]\n"
        "bandwidth: [ 56.0 ]  # GB/s, equal to 448 Gbit/s\n"
        "latency: [ 100.0 ]   # ns\n"
    )

    logical = config_dir / "logical_ring_64.json"
    logical.write_text(json.dumps({"logical-dims": [str(num_ranks)]}, indent=2) + "\n")

    topology = config_dir / "physical_ring_64.txt"
    links = [f"{rank} {(rank + 1) % num_ranks} 448Gbps 0.0001ms 0" for rank in range(num_ranks)]
    topology.write_text(f"{num_ranks} 0 {num_ranks}\n\n" + "\n".join(links) + "\n")

    flow = config_dir / "empty_flow.txt"
    trace = config_dir / "empty_trace.txt"
    flow.write_text("0\n")
    trace.write_text("0\n")

    ns3 = config_dir / "network_ns3_ring_64.txt"
    files = {
        "flow": flow,
        "trace": trace,
        "trace_output": output_dir / "trace.tr",
        "fct_output": output_dir / "fct.txt",
        "pfc_output": output_dir / "pfc.txt",
        "qlen_output": output_dir / "qlen.txt",
    }
    ns3.write_text(
        "ENABLE_QCN 1\n"
        "USE_DYNAMIC_PFC_THRESHOLD 1\n"
        "PACKET_PAYLOAD_SIZE 4096\n"
        f"TOPOLOGY_FILE {topology.resolve()}\n"
        f"FLOW_FILE {flow.resolve()}\n"
        f"TRACE_FILE {trace.resolve()}\n"
        f"TRACE_OUTPUT_FILE {files['trace_output'].resolve()}\n"
        f"FCT_OUTPUT_FILE {files['fct_output'].resolve()}\n"
        f"PFC_OUTPUT_FILE {files['pfc_output'].resolve()}\n"
        f"QLEN_MON_FILE {files['qlen_output'].resolve()}\n"
        "QLEN_MON_START 0\n"
        "QLEN_MON_END 20000\n"
        "SIMULATOR_STOP_TIME 40000000000000.0\n"
        "CC_MODE 12\n"
        "ALPHA_RESUME_INTERVAL 1\n"
        "RATE_DECREASE_INTERVAL 4\n"
        "CLAMP_TARGET_RATE 0\n"
        "RP_TIMER 900\n"
        "EWMA_GAIN 0.00390625\n"
        "FAST_RECOVERY_TIMES 1\n"
        "RATE_AI 50Mb/s\n"
        "RATE_HAI 100Mb/s\n"
        "MIN_RATE 100Mb/s\n"
        "DCTCP_RATE_AI 1000Mb/s\n"
        "ERROR_RATE_PER_LINK 0.0\n"
        "L2_CHUNK_SIZE 4000\n"
        "L2_ACK_INTERVAL 1\n"
        "L2_BACK_TO_ZERO 0\n"
        "HAS_WIN 1\n"
        "GLOBAL_T 0\n"
        "VAR_WIN 1\n"
        "FAST_REACT 1\n"
        "U_TARGET 0.95\n"
        "MI_THRESH 0\n"
        "INT_MULTI 1\n"
        "MULTI_RATE 0\n"
        "SAMPLE_FEEDBACK 0\n"
        "PINT_LOG_BASE 1.05\n"
        "PINT_PROB 1.0\n"
        "NIC_TOTAL_PAUSE_TIME 0\n"
        "RATE_BOUND 1\n"
        "ACK_HIGH_PRIO 0\n"
        "LINK_DOWN 0 0 0\n"
        "ENABLE_TRACE 0\n"
        "KMAX_MAP 1 448000000000 3200\n"
        "KMIN_MAP 1 448000000000 800\n"
        "PMAX_MAP 1 448000000000 0.2\n"
        "BUFFER_SIZE 32\n"
    )
    return {
        "system": system,
        "analytical": analytical,
        "logical": logical,
        "ns3": ns3,
        "topology": topology,
    }


def load_reference(path: Path) -> dict[tuple[str, int], float]:
    values: dict[tuple[str, int], float] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("status", "complete") != "complete":
                continue
            values[(row["collective"].lower(), int(row["data_size_bytes"]))] = float(row["latency_us"])
    return values


def load_existing(path: Path) -> dict[tuple[str, str, int], dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(newline="") as handle:
        return {
            (row["backend"], row["collective"], int(row["data_size_bytes"])): row
            for row in csv.DictReader(handle)
        }


def write_results(path: Path, rows: dict[tuple[str, str, int], dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS, lineterminator="\n")
        writer.writeheader()
        for backend in BACKENDS:
            for collective in COLLECTIVES:
                for size in SIZES:
                    row = rows.get((backend, collective, size))
                    if row is not None:
                        writer.writerow(row)


def import_chakra(astra_dir: Path):
    sys.path.insert(0, str(astra_dir))
    from extern.graph_frontend.chakra.schema.protobuf import et_def_pb2
    from extern.graph_frontend.chakra.src.third_party.utils.protolib import encodeMessage

    return et_def_pb2, encodeMessage


def generate_workload(
    astra_dir: Path,
    target_dir: Path,
    collective: str,
    total_size: int,
    num_ranks: int,
) -> tuple[Path, int]:
    et_def, encode_message = import_chakra(astra_dir)
    comm_size = total_size // num_ranks if collective == "allgather" else total_size
    if comm_size <= 0 or (collective == "allgather" and total_size % num_ranks != 0):
        raise ValueError(f"{collective} size {total_size} is not divisible across {num_ranks} ranks")
    prefix = target_dir / collective
    enum_value = getattr(et_def, COMM_ENUM_NAMES[collective])
    for rank in range(num_ranks):
        filename = Path(f"{prefix}.{rank}.et")
        with filename.open("wb") as handle:
            encode_message(handle, et_def.GlobalMetadata(version="0.0.4"))
            node = et_def.Node()
            node.id = rank
            node.name = f"{collective}_{total_size}B"
            node.type = et_def.COMM_COLL_NODE
            node.attr.append(et_def.AttributeProto(name="is_cpu_op", bool_val=False))
            node.attr.append(et_def.AttributeProto(name="comm_type", int64_val=enum_value))
            node.attr.append(et_def.AttributeProto(name="comm_size", int64_val=comm_size))
            encode_message(handle, node)
    return prefix, comm_size


def backend_command(backend: str, astra_dir: Path, configs: dict[str, Path], workload: Path) -> tuple[list[str], Path]:
    memory = astra_dir / "examples/remote_memory/analytical/no_memory_expansion.json"
    common = [
        f"--workload-configuration={workload}",
        f"--system-configuration={configs['system'].resolve()}",
        f"--remote-memory-configuration={memory.resolve()}",
    ]
    if backend == "analytical-unaware":
        binary = astra_dir / "build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware"
        return [str(binary.resolve()), *common, f"--network-configuration={configs['analytical'].resolve()}"], astra_dir
    if backend == "analytical-aware":
        binary = astra_dir / "build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware"
        return [str(binary.resolve()), *common, f"--network-configuration={configs['analytical'].resolve()}"], astra_dir
    if backend == "ns3":
        ns3_dir = astra_dir / "extern/network_backend/ns-3"
        binary = ns3_dir / "build/scratch/ns3.42-AstraSimNetwork-default"
        return [
            str(binary.resolve()),
            *common,
            f"--network-configuration={configs['ns3'].resolve()}",
            f"--logical-topology-configuration={configs['logical'].resolve()}",
            "--comm-group-configuration=empty",
        ], ns3_dir / "build/scratch"
    raise ValueError(f"unsupported backend: {backend}")


def summarize(
    path: Path,
    rows: dict[tuple[str, str, int], dict[str, str]],
    requested_backends: tuple[str, ...],
    requested_collectives: tuple[str, ...],
    requested_sizes: tuple[int, ...],
) -> None:
    summary: dict[str, object] = {
        "backends": {},
        "expectedRunsPerBackend": len(requested_collectives) * len(requested_sizes),
    }
    for backend in requested_backends:
        subset = [
            row
            for key, row in rows.items()
            if key[0] == backend
            and key[1] in requested_collectives
            and key[2] in requested_sizes
            and row["status"] == "complete"
        ]
        errors = [float(row["error_pct"]) for row in subset]
        by_collective = {}
        for collective in requested_collectives:
            selected = [row for row in subset if row["collective"] == collective]
            coll_errors = [float(row["error_pct"]) for row in selected]
            by_collective[collective] = {
                "runs": len(selected),
                "mapePercent": sum(coll_errors) / len(coll_errors) if coll_errors else None,
            }
        summary["backends"][backend] = {
            "runs": len(subset),
            "mapePercent": sum(errors) / len(errors) if errors else None,
            "byCollective": by_collective,
            "wallTimeSeconds": sum(float(row["wall_time_s"]) for row in subset),
        }
    path.write_text(json.dumps(summary, indent=2) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--astra-dir", type=Path, default=Path("external/astra-sim"))
    parser.add_argument(
        "--reference-csv",
        type=Path,
        default=Path("src/gpu-cluster/configs/results/ns3-ub-collective-reference/ns3_ub_collective_latency.csv"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("src/gpu-cluster/configs/results/astra-sim-ub-baseline"),
    )
    parser.add_argument("--backends", default=",".join(BACKENDS))
    parser.add_argument("--collectives", default=",".join(COLLECTIVES))
    parser.add_argument("--sizes", default=",".join(format_size(size) for size in SIZES))
    parser.add_argument("--num-ranks", type=int, default=64)
    parser.add_argument("--endpoint-delay-ns", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=7200.0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path.cwd().resolve()
    astra_dir = (root / args.astra_dir).resolve()
    reference_csv = (root / args.reference_csv).resolve()
    out_dir = (root / args.out_dir).resolve()
    requested_backends = tuple(item.strip() for item in args.backends.split(",") if item.strip())
    requested_collectives = tuple(item.strip().lower() for item in args.collectives.split(",") if item.strip())
    requested_sizes = tuple(parse_size(item) for item in args.sizes.split(",") if item.strip())
    invalid_backends = set(requested_backends) - set(BACKENDS)
    invalid_collectives = set(requested_collectives) - set(COLLECTIVES)
    invalid_sizes = set(requested_sizes) - set(SIZES)
    if invalid_backends or invalid_collectives or invalid_sizes:
        raise ValueError(
            f"unsupported selections: backends={invalid_backends}, collectives={invalid_collectives}, sizes={invalid_sizes}"
        )
    if args.endpoint_delay_ns < 0:
        raise ValueError("endpoint delay must be non-negative")

    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    configs = write_configs(
        out_dir / "configs",
        out_dir / "backend-output",
        args.num_ranks,
        args.endpoint_delay_ns,
    )
    reference = load_reference(reference_csv)
    result_csv = out_dir / "astra_sim_collective_latency.csv"
    rows = load_existing(result_csv)

    conda_lib = astra_dir / ".conda/lib"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{conda_lib}:{env.get('LD_LIBRARY_PATH', '')}"

    provenance = {
        "astraSimRepository": "https://github.com/astra-sim/astra-sim.git",
        "astraSimBranch": run_git(astra_dir, "branch", "--show-current"),
        "astraSimCommit": run_git(astra_dir, "rev-parse", "HEAD"),
        "astraSimCommitDate": run_git(astra_dir, "show", "-s", "--format=%cI", "HEAD"),
        "submodules": run_git(astra_dir, "submodule", "status", "--recursive").splitlines(),
        "numRanks": args.num_ranks,
        "topology": "one-dimensional ring",
        "linkBandwidthGbps": 448,
        "linkLatencyNs": 100,
        "systemEndpointDelayNs": args.endpoint_delay_ns,
        "preferredDatasetSplits": 1,
        "ns3PacketPayloadBytes": 4096,
        "collectiveSizeConvention": {
            "allreduce": "total tensor bytes",
            "reducescatter": "total tensor bytes",
            "allgather": "ASTRA-sim comm_size is total tensor bytes divided by ranks",
        },
        "referenceCsv": str(reference_csv),
        "backends": list(requested_backends),
        "collectives": list(requested_collectives),
        "sizesBytes": list(requested_sizes),
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")

    with tempfile.TemporaryDirectory(prefix="astra-ub-workloads-", dir=out_dir) as temp_name:
        temp_dir = Path(temp_name)
        for collective in requested_collectives:
            for size in requested_sizes:
                workload_dir = temp_dir / f"{collective}-{size}"
                workload_dir.mkdir()
                workload, comm_size = generate_workload(
                    astra_dir, workload_dir, collective, size, args.num_ranks
                )
                for backend in requested_backends:
                    key = (backend, collective, size)
                    if not args.force and key in rows and rows[key].get("status") == "complete":
                        print(f"skip {backend:20s} {collective:14s} {format_size(size):>7s}")
                        continue
                    command, cwd = backend_command(backend, astra_dir, configs, workload)
                    missing = Path(command[0])
                    if not missing.is_file():
                        raise FileNotFoundError(f"backend binary is missing: {missing}")
                    log_path = log_dir / f"{backend}_{collective}_{format_size(size).lower()}.log"
                    print(f"run  {backend:20s} {collective:14s} {format_size(size):>7s}", flush=True)
                    start = time.monotonic()
                    try:
                        result = subprocess.run(
                            command,
                            cwd=cwd,
                            env=env,
                            text=True,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            timeout=args.timeout,
                        )
                        output = result.stdout
                        returncode = result.returncode
                        timed_out = False
                    except subprocess.TimeoutExpired as exc:
                        output = exc.stdout or ""
                        if isinstance(output, bytes):
                            output = output.decode(errors="replace")
                        output += f"\nTIMEOUT after {args.timeout} seconds\n"
                        returncode = 124
                        timed_out = True
                    wall_time = time.monotonic() - start
                    log_path.write_text(output)
                    completions = [int(match.group(2)) for match in FINISH_RE.finditer(output)]
                    status = "complete" if returncode == 0 and len(completions) == args.num_ranks else "timeout" if timed_out else "failed"
                    latency_us = max(completions) / 1000.0 if completions else float("nan")
                    reference_latency = reference[(collective, size)]
                    error = abs(latency_us - reference_latency) / reference_latency * 100.0 if status == "complete" else float("nan")
                    rows[key] = {
                        "backend": backend,
                        "collective": collective,
                        "data_size_bytes": str(size),
                        "data_size": format_size(size),
                        "astra_comm_size_bytes": str(comm_size),
                        "num_ranks": str(args.num_ranks),
                        "status": status,
                        "latency_us": f"{latency_us:.12g}",
                        "reference_latency_us": f"{reference_latency:.12g}",
                        "error_pct": f"{error:.12g}",
                        "wall_time_s": f"{wall_time:.6f}",
                        "returncode": str(returncode),
                        "log_path": str(log_path.relative_to(root)),
                    }
                    write_results(result_csv, rows)
                    if status != "complete":
                        print(f"  {status}: see {log_path}")

    summarize(
        out_dir / "astra_sim_collective_summary.json",
        rows,
        requested_backends,
        requested_collectives,
        requested_sizes,
    )
    shutil.rmtree(out_dir / "backend-output", ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
