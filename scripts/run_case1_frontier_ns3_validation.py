#!/usr/bin/env python3
"""Run resumable ProtoBridge checks for every Case Study I frontier point.

Each pooled configuration runs its communication operations both alone and
with remote-memory requests and responses on the same packet fabric. The
paired runs expose the communication delay caused by pool traffic.
"""

from __future__ import annotations

import argparse
import ctypes
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Iterable

import pandas as pd


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from export_case1_frontier_configs import load_rows  # noqa: E402
from run_case1_h200_surrogate import (  # noqa: E402
    AR_PER_LAYER,
    CONTEXTS,
    Case1Spec,
    _exchange_us,
    load_model_profile,
    load_surrogate_profile,
)
from topo_grammar import enumerate_128gpu_specs  # noqa: E402
from pool_params import STORAGE_TIERS  # noqa: E402


DEFAULT_OUT = REPO / "configs/results/case1_frontier_ns3_validation"
NATIVE = REPO / "build/scratch/ns3.47-gpu-cluster-sim"
ENDPOINT_GBPS = 18 * 200
TERMINAL = {
    "ok",
    "incomplete",
    "timeout",
    "timeout-after-retry",
    "error",
}


def stable_id(payload: dict[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("ascii")
    return hashlib.sha1(encoded).hexdigest()[:20]


def rail_shape(participants: int) -> tuple[int, int, int, int, int]:
    """Return an executable reduced rail-fat-tree for one communicator."""
    rails = max(
        value
        for value in range(1, min(8, participants) + 1)
        if participants % value == 0
    )
    nodes_per_leaf = 32
    enclosures = participants // rails
    total_leaves = rails * math.ceil(enclosures / nodes_per_leaf)
    if total_leaves <= 8:
        spines = 4
    elif total_leaves <= 16:
        spines = 8
    elif total_leaves <= 32:
        spines = 16
    else:
        spines = 32
    links_per_spine = max(1, 32 // spines)
    return rails, nodes_per_leaf, spines, links_per_spine, 0


def topology_cli(source, participants: int) -> tuple[list[str], dict[str, object]]:
    """Map the fixed 18x200-Gb/s endpoint budget to an ns-3 topology."""
    family = source.family
    rebuilt = source.rebuild_at(participants)
    if rebuilt is None and family not in {"railfattree", "mesh2d"}:
        raise ValueError(
            f"{source.spec_id} cannot be instantiated at {participants} participants"
        )

    extra: list[str] = []
    if family == "ring":
        topology = "ring"
        link_rate = ENDPOINT_GBPS // 2
        normalized = "two 1.8-Tb/s logical edge bundles"
    elif family == "mesh2d":
        topology = "mesh"
        if rebuilt is not None:
            rows, cols = rebuilt.dims
        else:
            rows = max(
                value
                for value in range(1, math.isqrt(participants) + 1)
                if participants % value == 0
            )
            cols = participants // rows
        extra.extend([f"--meshRows={rows}", f"--meshCols={cols}"])
        link_rate = ENDPOINT_GBPS // 4
        normalized = f"{rows}x{cols} mesh with four 900-Gb/s port bundles"
    elif family == "hypercube":
        topology = "hypercube"
        dimensions = rebuilt.hypercube_dims
        extra.append(f"--hypercubeDims={dimensions}")
        link_rate = max(1, round(ENDPOINT_GBPS / dimensions))
        normalized = f"{dimensions} dimensions sharing the endpoint budget"
    elif family == "nvl72":
        topology = "nvl72"
        extra.extend(
            [
                "--linksPerGpu=18",
                f"--nvl72SwitchPlanes={rebuilt.num_planes or 18}",
                f"--nvl72GpusPerGroup={rebuilt.nvl72_gpus_per_group}",
            ]
        )
        link_rate = 200
        normalized = "18 switch-plane links at 200 Gb/s"
    elif family == "fattree":
        topology = "fattree"
        extra.extend(["--linksPerGpu=1", f"--fattreeRadix={rebuilt.radix or 8}"])
        link_rate = ENDPOINT_GBPS
        normalized = "one 3.6-Tb/s endpoint bundle per GPU through the fat tree"
    elif family == "railfattree":
        topology = "railfattree"
        rails, nodes_per_leaf, spines, parallel, cores = rail_shape(participants)
        extra.extend(
            [
                "--linksPerGpu=1",
                f"--railCount={rails}",
                f"--railNodesPerLeaf={nodes_per_leaf}",
                f"--railSpineSwitches={spines}",
                f"--railLinksPerSpine={parallel}",
                f"--railCoreSwitches={cores}",
            ]
        )
        link_rate = ENDPOINT_GBPS
        normalized = "one 3.6-Tb/s endpoint bundle per GPU"
    else:
        raise ValueError(f"unsupported Case Study I frontier family: {family}")

    cli = [
        f"--numGpus={participants}",
        f"--topology={topology}",
        "--fabricType=NVLink",
        f"--bandwidth={ENDPOINT_GBPS}",
        f"--linkDataRate={link_rate}",
        *extra,
    ]
    metadata = {
        "family": family,
        "ns3_topology": topology,
        "logical_link_rate_gbps": link_rate,
        "topology_normalization": normalized,
    }
    return cli, metadata


def common_cli(collective: str, size: int) -> list[str]:
    return [
        f"--collective={collective}",
        f"--dataSize={size}",
        "--algorithm=auto",
        "--protocolModel=ns3::NcclProtocolModel",
        "--RngRun=1",
        "--latency=400",
        "--startupLL=15000",
        "--startupLL128=15000",
        "--startupSIMPLE=15000",
        "--startupNVLS=23000",
        "--llThreshold=8192",
        "--ll128Threshold=2097152",
        "--numLanes=1",
        "--sprayChunkSize=131072",
        "--bulkChunkSize=8388608",
        "--forceProtocol=0",
        "--switchVoqDepth=10000",
        "--switchArbInterval=100",
        "--vcBufferSizeBytes=104857600",
        "--llrEnabled=0",
        "--fecEnabled=0",
        "--ber=0",
        "--useTransactionModel=1",
        "--verbose=0",
    ]


def pool_traffic_cli(
    point: pd.Series,
    operation: dict[str, object],
) -> tuple[list[str], dict[str, object]]:
    phase = str(operation["phase"]).split("-", 1)[0]
    transfer_gb = float(point[f"{phase}_pool_transfer_gb"])
    pool_bandwidth = float(point[f"{phase}_pool_bandwidth_gbps"])
    if (
        str(point["pool_tier"]) == "none"
        or transfer_gb <= 0
        or pool_bandwidth <= 0
    ):
        return [], {"memory_enabled": False}

    participants = int(operation["participants"])
    active_gpus = int(point["P"] if phase == "prefill" else point["D"])
    pool_nodes = int(point["pool_nodes"])
    simulated_nodes = max(
        1,
        math.ceil(pool_nodes * participants / max(1, active_gpus)),
    )
    if str(point["family"]) == "nvl72":
        simulated_nodes = min(pool_nodes, 18)
    simulated_service_bw = (
        pool_bandwidth * participants / max(1, active_gpus)
    )
    per_gpu_rate = pool_bandwidth / max(1, active_gpus)
    tier = STORAGE_TIERS[str(point["pool_tier"])]
    memory_link_gbps = min(
        ENDPOINT_GBPS,
        round(float(tier["read_bw_gbps"]) * 8),
    )
    metadata = {
        "memory_enabled": True,
        "memory_phase": phase,
        "pool_tier": str(point["pool_tier"]),
        "pool_transfer_gb": transfer_gb,
        "pool_bandwidth_gbytes_s": pool_bandwidth,
        "memory_rate_per_gpu_gbytes_s": per_gpu_rate,
        "simulated_memory_nodes": simulated_nodes,
        "simulated_memory_service_gbytes_s": simulated_service_bw,
        "simulated_memory_service_latency_ns": 0,
        "tier_service_latency_ns": int(tier["read_latency_ns"]),
        "memory_packet_bytes": 131072,
        "packet_path_version": "sustained-memory-v4",
    }
    cli = [
        f"--numMemoryNodes={simulated_nodes}",
        f"--memNodeBandwidth={memory_link_gbps}",
        f"--memServiceBandwidth={simulated_service_bw:.9f}",
        "--memServiceLatency=0",
        "--injectMemTraffic=1",
        "--memAccessSize=131072",
        "--memAccessMaxCount=10000",
        f"--memTrafficBandwidth={per_gpu_rate:.9f}",
    ]
    return cli, metadata


def operation_rows(point: pd.Series) -> Iterable[dict[str, object]]:
    model = load_model_profile(str(point["model"]))
    context = CONTEXTS[str(point["context"])]
    batch = int(point["batch"])
    tp_p = int(point["tp_p"])
    tp_d = int(point["tp_d"])
    pcp = int(point["pcp"])
    dcp = int(point["dcp"])

    prefill_participants = max(1, tp_p // pcp)
    prefill_bytes = max(
        1,
        AR_PER_LAYER * batch * context * model.hidden * 2 // pcp,
    )
    yield {
        "phase": "prefill-main",
        "collective": "allreduce",
        "participants": prefill_participants,
        "size": prefill_bytes,
        "repetitions": model.layers,
    }

    if pcp > 1:
        yield {
            "phase": "prefill-pcp-output",
            "collective": "allgather",
            "participants": pcp,
            "size": max(1, batch * context * model.hidden * 2 // pcp),
            "repetitions": 1,
        }
        yield {
            "phase": "prefill-pcp-kv",
            "collective": "allgather",
            "participants": pcp,
            "size": max(
                1,
                int(
                    model.kv_per_token_bytes
                    * batch
                    * context
                    / model.layers
                    / pcp
                ),
            ),
            "repetitions": model.layers,
        }

    decode_repetitions = model.layers * int(point["decode_steps"])
    yield {
        "phase": "decode-main",
        "collective": "allreduce",
        "participants": tp_d,
        "size": max(1, AR_PER_LAYER * batch * model.hidden * 2),
        "repetitions": decode_repetitions,
    }

    if dcp > 1:
        attention_tp = max(1, tp_d // dcp)
        heads = max(1, math.ceil(model.attention_heads / attention_tp))
        yield {
            "phase": "decode-dcp-query",
            "collective": "allgather",
            "participants": dcp,
            "size": max(1, batch * model.hidden * 2 // tp_d),
            "repetitions": decode_repetitions,
        }
        yield {
            "phase": "decode-dcp-lse",
            "collective": "allgather",
            "participants": dcp,
            "size": max(1, batch * heads * 4),
            "repetitions": decode_repetitions,
        }
        yield {
            "phase": "decode-dcp-output",
            "collective": "reducescatter" if model.uses_mla else "allreduce",
            "participants": dcp,
            "size": max(1, batch * model.hidden * 2 // attention_tp),
            "repetitions": decode_repetitions,
        }


def build_tasks() -> tuple[dict[str, dict[str, object]], pd.DataFrame, pd.DataFrame]:
    points = load_rows()
    sources = {spec.spec_id: spec for spec in enumerate_128gpu_specs(128)}
    surrogate_profile = load_surrogate_profile()
    tasks: dict[str, dict[str, object]] = {}
    mappings: list[dict[str, object]] = []

    for _, point in points.iterrows():
        source = sources[str(point["topology_id"])]
        base = Case1Spec(source)
        for operation in operation_rows(point):
            participants = int(operation["participants"])
            if participants <= 1:
                continue
            collective = str(operation["collective"])
            size = int(operation["size"])
            base_key = {
                "topology_id": str(point["topology_id"]),
                "participants": participants,
                "collective": collective,
                "size": size,
            }
            baseline_task_id = stable_id(base_key)
            if baseline_task_id not in tasks:
                topology_args, topology_meta = topology_cli(source, participants)
                predicted = _exchange_us(
                    base,
                    participants,
                    size,
                    collective,
                    surrogate_profile,
                )
                tasks[baseline_task_id] = {
                    **base_key,
                    **topology_meta,
                    "task_id": baseline_task_id,
                    "memory_enabled": False,
                    "predicted_us": float(predicted),
                    "command": [str(NATIVE), *topology_args, *common_cli(collective, size)],
                }

            memory_args, memory_meta = pool_traffic_cli(point, operation)
            task_id = baseline_task_id
            if memory_args:
                memory_key = {**base_key, **memory_meta}
                task_id = stable_id(memory_key)
                if task_id not in tasks:
                    topology_args, topology_meta = topology_cli(source, participants)
                    tasks[task_id] = {
                        **memory_key,
                        **topology_meta,
                        "task_id": task_id,
                        "baseline_task_id": baseline_task_id,
                        "predicted_us": float(
                            tasks[baseline_task_id]["predicted_us"]
                        ),
                        "command": [
                            str(NATIVE),
                            *topology_args,
                            *common_cli(collective, size),
                            *memory_args,
                        ],
                    }
            mappings.append(
                {
                    "point_id": str(point["point_id"]),
                    "model": str(point["model"]),
                    "phase": str(operation["phase"]),
                    "task_id": task_id,
                    "repetitions": int(operation["repetitions"]),
                    "memory_enabled": bool(tasks[task_id]["memory_enabled"]),
                    "predicted_operation_us": float(
                        tasks[task_id]["predicted_us"]
                    ),
                }
            )

    mapping_frame = pd.DataFrame(mappings).sort_values(
        ["point_id", "phase", "task_id"]
    )
    return tasks, mapping_frame, points


def parent_death_signal() -> None:
    try:
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL, 0, 0, 0)
    except (AttributeError, OSError):
        pass


def kill_group(pid: int) -> None:
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
        time.sleep(0.5)
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_attempt(
    task: dict[str, object], timeout: int, log_dir: str, suffix: str
) -> dict[str, object]:
    task_id = str(task["task_id"])
    stdout_path = Path(log_dir) / f"{task_id}.{suffix}.stdout"
    stderr_path = Path(log_dir) / f"{task_id}.{suffix}.stderr"
    start = time.monotonic()
    timed_out = False
    with stdout_path.open("w", encoding="ascii") as stdout, stderr_path.open(
        "w", encoding="ascii"
    ) as stderr:
        process = subprocess.Popen(
            task["command"],
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
            text=True,
            preexec_fn=parent_death_signal,
        )
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            kill_group(process.pid)
            process.wait()
    wall = time.monotonic() - start

    output = stdout_path.read_text(encoding="ascii", errors="replace")
    simulator_status = "unknown"
    sim_time_us = -1.0
    for line in output.splitlines():
        if line.startswith("status="):
            simulator_status = line.split("=", 1)[1].strip()
        elif line.startswith("simTimeUs="):
            sim_time_us = float(line.split("=", 1)[1])

    if timed_out:
        status = "timeout"
    elif sim_time_us > 0 and simulator_status == "complete":
        status = "ok"
    elif simulator_status == "incomplete":
        status = "incomplete"
    else:
        status = "error"
    return {
        "status": status,
        "simulator_status": simulator_status,
        "sim_time_us": sim_time_us,
        "wall_seconds": wall,
        "return_code": process.returncode,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "timeout_seconds": timeout,
    }


def run_task(
    task: dict[str, object], timeout: int, retry_timeout: int, log_dir: str
) -> dict[str, object]:
    first = run_attempt(task, timeout, log_dir, "initial")
    attempts = [first]
    result = first
    if first["status"] == "timeout" and retry_timeout > timeout:
        result = run_attempt(task, retry_timeout, log_dir, "retry")
        attempts.append(result)
        if result["status"] == "timeout":
            result["status"] = "timeout-after-retry"
    return {**task, **result, "attempts": attempts}


def atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fields = sorted({field for row in rows for field in row})
    with path.open("w", newline="", encoding="ascii") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(
    out_dir: Path,
    tasks: dict[str, dict[str, object]],
    mappings: pd.DataFrame,
    points: pd.DataFrame,
    results: dict[str, dict[str, object]],
) -> dict[str, object]:
    task_rows = []
    for task_id, task in sorted(tasks.items()):
        result = results.get(task_id, {})
        row = {key: value for key, value in task.items() if key != "command"}
        row.update(
            {
                "status": result.get("status", "pending"),
                "sim_time_us": result.get("sim_time_us", ""),
                "wall_seconds": result.get("wall_seconds", ""),
                "command": json.dumps(task["command"]),
            }
        )
        task_rows.append(row)
    write_csv(out_dir / "task_manifest.csv", task_rows)

    mapped = mappings.copy()
    mapped["status"] = mapped["task_id"].map(
        lambda task_id: results.get(task_id, {}).get("status", "pending")
    )
    mapped["sim_time_us"] = mapped["task_id"].map(
        lambda task_id: results.get(task_id, {}).get("sim_time_us", float("nan"))
    )
    mapped["simulated_total_us"] = (
        mapped["sim_time_us"] * mapped["repetitions"]
    )
    mapped["predicted_total_us"] = (
        mapped["predicted_operation_us"] * mapped["repetitions"]
    )
    mapped.to_csv(out_dir / "candidate_task_map.csv", index=False)

    candidate_rows = []
    for point_id, group in mapped.groupby("point_id", sort=False):
        statuses = group["status"]
        candidate_rows.append(
            {
                "point_id": point_id,
                "model": group["model"].iloc[0],
                "mapped_operations": len(group),
                "unique_tasks": group["task_id"].nunique(),
                "completed_tasks": int((statuses == "ok").sum()),
                "pending_tasks": int((statuses == "pending").sum()),
                "failed_tasks": int((~statuses.isin(["ok", "pending"])).sum()),
                "status": "complete" if (statuses == "ok").all() else "in-progress",
            }
        )
    candidate_frame = points.merge(
        pd.DataFrame(candidate_rows), on=["point_id", "model"], how="left"
    )
    candidate_frame.to_csv(out_dir / "candidate_validation_status.csv", index=False)

    accuracy_rows = []
    for task_id, result in results.items():
        if result.get("status") != "ok":
            continue
        direct = float(result["sim_time_us"])
        if tasks[task_id].get("memory_enabled"):
            continue
        predicted = float(tasks[task_id]["predicted_us"])
        accuracy_rows.append(
            {
                "task_id": task_id,
                "family": tasks[task_id]["family"],
                "collective": tasks[task_id]["collective"],
                "participants": tasks[task_id]["participants"],
                "size": tasks[task_id]["size"],
                "predicted_us": predicted,
                "sim_time_us": direct,
                "absolute_percentage_error": abs(predicted - direct) / direct * 100,
            }
        )
    write_csv(out_dir / "operation_accuracy.csv", accuracy_rows)

    contention_rows = []
    for task_id, task in tasks.items():
        if not task.get("memory_enabled"):
            continue
        direct = results.get(task_id, {})
        baseline_id = str(task["baseline_task_id"])
        baseline = results.get(baseline_id, {})
        if direct.get("status") != "ok" or baseline.get("status") != "ok":
            continue
        baseline_us = float(baseline["sim_time_us"])
        contended_us = float(direct["sim_time_us"])
        contention_rows.append(
            {
                "task_id": task_id,
                "baseline_task_id": baseline_id,
                "family": task["family"],
                "collective": task["collective"],
                "participants": task["participants"],
                "size": task["size"],
                "memory_phase": task["memory_phase"],
                "memory_rate_per_gpu_gbytes_s": task[
                    "memory_rate_per_gpu_gbytes_s"
                ],
                "baseline_us": baseline_us,
                "contended_us": contended_us,
                "slowdown": contended_us / baseline_us,
            }
        )
    write_csv(out_dir / "pool_traffic_slowdown.csv", contention_rows)

    adjusted_rows = []
    for point_id, group in mapped.groupby("point_id", sort=False):
        if not (group["status"] == "ok").all():
            continue
        point = points[points["point_id"] == point_id].iloc[0]
        if str(point["pool_tier"]) == "none":
            continue

        phase_totals = {}
        for phase in ("prefill", "decode"):
            phase_group = group[group["phase"].str.startswith(phase)]
            phase_totals[phase] = float(
                phase_group["simulated_total_us"].sum()
            )

        adjusted_ttft = max(
            0.0,
            float(point["ttft_us"])
            + phase_totals["prefill"]
            - float(point["prefill_comm_us"]),
        )
        adjusted_decode = max(
            0.0,
            float(point["d_decode_us"])
            + phase_totals["decode"]
            - float(point["decode_comm_us"]),
        )
        decode_steps = int(point["decode_steps"])
        adjusted_tpot = adjusted_decode / decode_steps
        adjusted_interactivity = 1e6 / adjusted_tpot
        input_tokens = int(CONTEXTS[str(point["context"])])
        output_tokens = int(point["output_tokens"])
        adjusted_tgs = (
            int(point["replicas"])
            * int(point["batch"])
            * (input_tokens + output_tokens)
            * 1e6
            / (128 * (adjusted_ttft + adjusted_decode))
        )
        adjusted_rows.append(
            {
                "point_id": point_id,
                "model": str(point["model"]),
                "prefill_comm_surrogate_us": float(
                    point["prefill_comm_us"]
                ),
                "prefill_comm_protobridge_us": phase_totals["prefill"],
                "decode_comm_surrogate_us": float(
                    point["decode_comm_us"]
                ),
                "decode_comm_protobridge_us": phase_totals["decode"],
                "interactivity_surrogate_per_s": float(
                    point["interactivity_per_s"]
                ),
                "interactivity_protobridge_per_s": adjusted_interactivity,
                "tgs_surrogate_tok_s": float(point["tgs_tok_s"]),
                "tgs_protobridge_tok_s": adjusted_tgs,
                "ttft_protobridge_us": adjusted_ttft,
                "tpot_protobridge_us": adjusted_tpot,
            }
        )
    write_csv(out_dir / "packet_adjusted_pool_metrics.csv", adjusted_rows)

    statuses = pd.Series(
        [results.get(task_id, {}).get("status", "pending") for task_id in tasks],
        dtype="object",
    ).value_counts()
    summary = {
        "frontier_points": int(len(points)),
        "mapped_operations": int(len(mappings)),
        "unique_ns3_tasks": int(len(tasks)),
        "status_counts": {str(key): int(value) for key, value in statuses.items()},
        "points_complete": int(
            sum(row["status"] == "complete" for row in candidate_rows)
        ),
        "endpoint_profile": {
            "links_per_gpu": 18,
            "link_rate_gbps_directional": 200,
            "endpoint_rate_gbps_directional": ENDPOINT_GBPS,
        },
        "scope": (
            "Packet-level validation of the communication operations used by "
            "all reported Case Study I frontier points. Pooled candidates "
            "inject remote-memory requests and responses on the same fabric."
        ),
    }
    atomic_json(out_dir / "summary.json", summary)
    return summary


def load_checkpoint(path: Path) -> dict[str, dict[str, object]]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="ascii"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--retry-timeout", type=int, default=7200)
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--pool-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not NATIVE.exists():
        raise FileNotFoundError(f"build the native simulator first: {NATIVE}")

    out_dir = args.output_dir.resolve()
    log_dir = out_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    tasks, mappings, points = build_tasks()
    mappings.to_csv(out_dir / "candidate_task_map.csv", index=False)
    points.to_csv(out_dir / "frontier_configurations.csv", index=False)

    checkpoint_path = out_dir / "checkpoint.json"
    results = {} if args.force else load_checkpoint(checkpoint_path)
    results = {
        task_id: result
        for task_id, result in results.items()
        if task_id in tasks
    }
    write_outputs(out_dir, tasks, mappings, points, results)
    print(
        f"prepared {len(points)} frontier points, {len(mappings)} mapped "
        f"operations, and {len(tasks)} unique ns-3 tasks",
        flush=True,
    )
    if args.prepare_only:
        return 0

    ordered = sorted(
        tasks.values(),
        key=lambda task: (
            int(task["participants"]) * int(task["size"]),
            int(task["size"]),
            str(task["task_id"]),
        ),
    )
    pending = [
        task
        for task in ordered
        if args.force or results.get(str(task["task_id"]), {}).get("status") not in TERMINAL
    ]
    if args.pool_only:
        pool_tasks = {
            str(task["task_id"])
            for task in tasks.values()
            if task.get("memory_enabled")
        }
        pool_tasks.update(
            str(task["baseline_task_id"])
            for task in tasks.values()
            if task.get("memory_enabled")
        )
        pending = [
            task for task in pending if str(task["task_id"]) in pool_tasks
        ]
    if args.max_tasks > 0:
        pending = pending[: args.max_tasks]

    (out_dir / "RUNNING").write_text(
        f"pid={os.getpid()}\npending={len(pending)}\n", encoding="ascii"
    )
    print(f"running {len(pending)} tasks with {args.workers} workers", flush=True)
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                run_task,
                task,
                args.timeout,
                args.retry_timeout,
                str(log_dir),
            ): task
            for task in pending
        }
        for future in as_completed(futures):
            result = future.result()
            task_id = str(result["task_id"])
            results[task_id] = result
            completed += 1
            atomic_json(checkpoint_path, results)
            summary = write_outputs(out_dir, tasks, mappings, points, results)
            print(
                f"[{completed}/{len(futures)}] {result['family']} "
                f"{result['collective']} N={result['participants']} "
                f"size={result['size']} {result['status']} "
                f"sim={result['sim_time_us']:.3f} us; "
                f"points={summary['points_complete']}/{len(points)}",
                flush=True,
            )

    summary = write_outputs(out_dir, tasks, mappings, points, results)
    running = out_dir / "RUNNING"
    if running.exists():
        running.unlink()
    (out_dir / "DONE").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="ascii"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
