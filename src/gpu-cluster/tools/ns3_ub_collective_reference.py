#!/usr/bin/env python3
"""Generate and run ns-3-ub collective reference cases.

The upstream ns-3-ub tree is driven by CSV case files.  This tool maps a
ring collective into UB traffic tasks with explicit dependencies, then
optionally invokes ``src/unified-bus/examples/ub-quick-example`` and parses the task traces
back into one operation latency.
"""

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


DEFAULT_COLLECTIVES = ["allreduce", "allgather", "reducescatter", "alltoall"]
DEFAULT_SIZES = [
    "1KB",
    "4KB",
    "8KB",
    "16KB",
    "32KB",
    "64KB",
    "128KB",
    "256KB",
    "512KB",
    "1MB",
    "2MB",
    "4MB",
    "8MB",
    "16MB",
    "64MB",
    "256MB",
    "1GB",
]
TASK_TRACE_RE = re.compile(
    r"^\[(?P<time>[0-9.eE+-]+)us\]\s+WQE\s+"
    r"(?P<event>Starts|Completes),.*taskId\s*:\s*(?P<task>\d+)"
)


@dataclass
class TaskRecord:
    task_id: int
    src: int
    dst: int
    data_size: int
    op_type: str
    priority: int
    delay: str
    phase_id: int
    depend_on_phases: Tuple[int, ...]


@dataclass
class CaseResult:
    collective: str
    data_size: int
    rows: int
    cols: int
    case_dir: Path
    status: str
    latency_us: float
    task_count: int
    completed_tasks: int
    returncode: Optional[int]
    stdout_tail: str


def ns3_root() -> Path:
    return Path(__file__).resolve().parents[3]


def split_csv(text: str) -> List[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def parse_size(text: str) -> int:
    value = text.strip()
    units = {
        "GB": 1024**3,
        "MB": 1024**2,
        "KB": 1024,
        "B": 1,
    }
    upper = value.upper()
    for suffix, multiplier in units.items():
        if upper.endswith(suffix):
            return int(float(value[: -len(suffix)]) * multiplier)
    return int(value)


def format_size(size: int) -> str:
    for suffix, multiplier in (("GB", 1024**3), ("MB", 1024**2), ("KB", 1024)):
        if size >= multiplier and size % multiplier == 0:
            return f"{size // multiplier}{suffix}"
    return f"{size}B"


def ring_order(rows: int, cols: int) -> List[int]:
    order: List[int] = []
    for row in range(rows):
        cols_iter: Iterable[int] = range(cols) if row % 2 == 0 else range(cols - 1, -1, -1)
        for col in cols_iter:
            order.append(row * cols + col)
    return order


def build_ring_neighbors(rows: int, cols: int) -> Tuple[Dict[int, int], Dict[int, int]]:
    order = ring_order(rows, cols)
    next_rank: Dict[int, int] = {}
    prev_rank: Dict[int, int] = {}
    for idx, rank in enumerate(order):
        next_rank[rank] = order[(idx + 1) % len(order)]
        prev_rank[rank] = order[(idx - 1) % len(order)]
    return next_rank, prev_rank


def build_port_map(rows: int, cols: int) -> Dict[Tuple[int, int], int]:
    port_map: Dict[Tuple[int, int], int] = {}
    for rank in range(rows * cols):
        row = rank // cols
        col = rank % cols
        port = 0
        for peer_col in range(cols):
            peer = row * cols + peer_col
            if peer == rank:
                continue
            port_map[(rank, peer)] = port
            port += 1
        for peer_row in range(rows):
            peer = peer_row * cols + col
            if peer == rank:
                continue
            port_map[(rank, peer)] = port
            port += 1
    return port_map


def direct_peers(rank: int, rows: int, cols: int) -> List[int]:
    row = rank // cols
    col = rank % cols
    peers = [row * cols + peer_col for peer_col in range(cols) if peer_col != col]
    peers.extend(peer_row * cols + col for peer_row in range(rows) if peer_row != row)
    return peers


def shortest_intermediates(src: int, dst: int, rows: int, cols: int) -> List[int]:
    src_row, src_col = divmod(src, cols)
    dst_row, dst_col = divmod(dst, cols)
    if src_row == dst_row or src_col == dst_col:
        return [dst]
    candidates = [src_row * cols + dst_col, dst_row * cols + src_col]
    return [rank for rank in candidates if rank != src and rank != dst]


def segment_size(total_size: int, ranks: int) -> int:
    segment = total_size // ranks
    return segment if segment > 0 else total_size


def add_task(records: List[TaskRecord],
             src: int,
             dst: int,
             size: int,
             phase_id: int,
             deps: Sequence[int],
             op_type: str,
             priority: int,
             delay: str) -> int:
    task_id = len(records)
    records.append(TaskRecord(task_id,
                              src,
                              dst,
                              size,
                              op_type,
                              priority,
                              delay,
                              phase_id,
                              tuple(deps)))
    return task_id


def build_barrier_collective(collective: str,
                             data_size: int,
                             rows: int,
                             cols: int,
                             op_type: str,
                             priority: int,
                             delay: str) -> List[TaskRecord]:
    ranks = rows * cols
    next_rank, prev_rank = build_ring_neighbors(rows, cols)
    size = segment_size(data_size, ranks)
    records: List[TaskRecord] = []

    steps: List[Tuple[str, Dict[int, int]]] = []
    if collective == "allreduce":
        steps.extend(("rs", next_rank) for _ in range(ranks - 1))
        steps.extend(("ag", prev_rank) for _ in range(ranks - 1))
    elif collective == "allgather":
        steps.extend(("ag", prev_rank) for _ in range(ranks - 1))
    elif collective == "reducescatter":
        steps.extend(("rs", next_rank) for _ in range(ranks - 1))
    else:
        raise ValueError(f"unsupported collective: {collective}")

    for step_idx, (_, direction) in enumerate(steps):
        phase_id = step_idx + 1
        deps = [phase_id - 1] if step_idx > 0 else []
        for src in range(ranks):
            add_task(records,
                     src,
                     direction[src],
                     size,
                     phase_id,
                     deps,
                     op_type,
                     priority,
                     delay)
    return records


def build_wavefront_collective(collective: str,
                               data_size: int,
                               rows: int,
                               cols: int,
                               op_type: str,
                               priority: int,
                               delay: str) -> List[TaskRecord]:
    ranks = rows * cols
    next_rank, prev_rank = build_ring_neighbors(rows, cols)
    size = segment_size(data_size, ranks)
    records: List[TaskRecord] = []
    phase_for: Dict[Tuple[str, int, int], int] = {}

    def record_step(stage: str,
                    step: int,
                    src: int,
                    dst: int,
                    deps: Sequence[int]) -> None:
        phase_id = len(records) + 1
        add_task(records, src, dst, size, phase_id, deps, op_type, priority, delay)
        phase_for[(stage, step, src)] = phase_id

    if collective in ("allreduce", "reducescatter"):
        for step in range(ranks - 1):
            for src in range(ranks):
                deps: List[int] = []
                if step > 0:
                    deps.append(phase_for[("rs", step - 1, prev_rank[src])])
                record_step("rs", step, src, next_rank[src], deps)

    if collective == "allreduce":
        last_rs = ranks - 2
        for step in range(ranks - 1):
            for src in range(ranks):
                if step == 0:
                    deps = [phase_for[("rs", last_rs, prev_rank[src])]]
                else:
                    deps = [phase_for[("ag", step - 1, next_rank[src])]]
                record_step("ag", step, src, prev_rank[src], deps)
    elif collective == "allgather":
        for step in range(ranks - 1):
            for src in range(ranks):
                deps = [] if step == 0 else [phase_for[("ag", step - 1, next_rank[src])]]
                record_step("ag", step, src, prev_rank[src], deps)
    elif collective != "reducescatter":
        raise ValueError(f"unsupported collective: {collective}")

    return records


def build_alltoall(data_size: int,
                   rows: int,
                   cols: int,
                   op_type: str,
                   priority: int,
                   delay: str) -> List[TaskRecord]:
    ranks = rows * cols
    size = segment_size(data_size, ranks)
    records: List[TaskRecord] = []
    for src in range(ranks):
        for dst in range(ranks):
            if src == dst:
                continue
            phase_id = len(records) + 1
            add_task(records, src, dst, size, phase_id, [], op_type, priority, delay)
    return records


def build_collective_records(collective: str,
                             data_size: int,
                             rows: int,
                             cols: int,
                             dependency_mode: str,
                             op_type: str,
                             priority: int,
                             delay: str) -> List[TaskRecord]:
    collective = collective.lower()
    if collective == "alltoall":
        return build_alltoall(data_size, rows, cols, op_type, priority, delay)
    if dependency_mode == "barrier":
        return build_barrier_collective(collective, data_size, rows, cols, op_type, priority, delay)
    return build_wavefront_collective(collective, data_size, rows, cols, op_type, priority, delay)


def write_network_attribute(path: Path,
                            link_rate_gbps: float,
                            flow_control: str,
                            enable_retrans: bool,
                            packet_spray: bool,
                            multi_path: bool,
                            task_trace_only: bool) -> None:
    packet_trace = "false" if task_trace_only else "true"
    port_trace = "false" if task_trace_only else "true"
    record_pkt_trace = "false" if task_trace_only else "true"
    attrs = f"""default ns3::UbApp::EnableMultiPath "{str(multi_path).lower()}"
default ns3::UbApp::UseShortestPaths "true"
default ns3::UbLink::Delay "+0ns"
default ns3::UbPort::UbDataRate "{link_rate_gbps:g}Gbps"
default ns3::UbPort::UbInterframeGap "+0ns"
default ns3::UbPort::CbfcFlitLenByte "20"
default ns3::UbPort::CbfcFlitsPerCell "8"
default ns3::UbPort::CbfcRetCellGrainDataPacket "4"
default ns3::UbPort::CbfcRetCellGrainControlPacket "32"
default ns3::UbPort::CbfcCtrlCrdRtrThldCell "1024"
default ns3::UbPort::CbfcInitCreditCell "6553"
default ns3::UbPort::PfcUpThld "819200"
default ns3::UbPort::PfcLowThld "655360"
default ns3::UbSwitch::FlowControl "{flow_control}"
default ns3::UbJetty::JettyOooAckThreshold "2048"
default ns3::UbJetty::UbInflightMax "10000"
default ns3::UbTransportChannel::EnableRetrans "{str(enable_retrans).lower()}"
default ns3::UbTransportChannel::InitialRTO "+25600ns"
default ns3::UbTransportChannel::MaxRetransAttempts "7"
default ns3::UbTransportChannel::RetransExponentFactor "1"
default ns3::UbTransportChannel::DefaultMaxWqeSegNum "1000"
default ns3::UbTransportChannel::DefaultMaxInflightPacketSize "1000"
default ns3::UbTransportChannel::TpOooThreshold "2048"
default ns3::UbTransportChannel::UsePacketSpray "{str(packet_spray).lower()}"
default ns3::UbTransportChannel::UseShortestPaths "true"
default ns3::UbSwitchAllocator::AllocationTime "+10ns"
default ns3::UbLdstInstance::ThreadNum "10"
default ns3::UbLdstInstance::QueuePriority "1"
default ns3::UbLdstThread::LoadResponseSize "512"
default ns3::UbLdstThread::StoreRequestSize "512"
default ns3::UbLdstThread::LoadRequestSize "64"
default ns3::UbLdstThread::StoreOutstanding "64"
default ns3::UbLdstThread::LoadOutstanding "64"
default ns3::UbLdstApi::UsePacketSpray "true"
default ns3::UbLdstApi::UseShortestPaths "true"
default ns3::UbCaqm::UbCaqmAlpha "0.5"
default ns3::UbCaqm::UbCaqmBeta "0.5"
default ns3::UbCaqm::UbCaqmGamma "0.5"
default ns3::UbCaqm::UbCaqmLambda "0.5"
default ns3::UbCaqm::UbCaqmTheta "10"
default ns3::UbCaqm::UbCaqmQt "40960"
default ns3::UbCaqm::UbCaqmCcUint "32"
default ns3::UbCaqm::UbMarkProbability "0.1"
default ns3::UbHostCaqm::UbCaqmCwnd "40960"
default ns3::UbSwitchCaqm::UbCcUpdatePeriod "+500ns"
default ns3::UbQueueManager::ReservePerQueueBytes "1048576"
default ns3::UbFault::UbFaultUsePacketSpray "true"

global UB_FAULT_ENABLE "false"
global UB_PRIORITY_NUM "16"
global UB_VL_NUM "16"
global UB_CC_ALGO "CAQM"
global UB_CC_ENABLED "false"

global UB_TRACE_ENABLE "true"
global UB_TASK_TRACE_ENABLE "true"
global UB_PACKET_TRACE_ENABLE "{packet_trace}"
global UB_PORT_TRACE_ENABLE "{port_trace}"
global UB_RECORD_PKT_TRACE "{record_pkt_trace}"
global UB_QUEUE_TRACE_ENABLE "false"
global UB_FLOW_CONTROL_TRACE_ENABLE "false"
global UB_CONGESTION_CONTROL_TRACE_ENABLE "false"
global UB_PARSE_TRACE_ENABLE "false"
"""
    path.write_text(attrs)


def write_node_csv(path: Path, rows: int, cols: int) -> None:
    ports = (rows - 1) + (cols - 1)
    path.write_text(f"nodeId,nodeType,portNum\n0..{rows * cols - 1},DEVICE,{ports}\n")


def write_topology_csv(path: Path,
                       rows: int,
                       cols: int,
                       port_map: Dict[Tuple[int, int], int],
                       link_rate_gbps: float,
                       link_delay_ns: float) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["nodeId1", "portId1", "nodeId2", "portId2", "bandwidth", "delay"])
        for src in range(rows * cols):
            for dst in direct_peers(src, rows, cols):
                if src < dst:
                    writer.writerow([
                        src,
                        port_map[(src, dst)],
                        dst,
                        port_map[(dst, src)],
                        f"{link_rate_gbps:g}Gbps",
                        f"{link_delay_ns:g}ns",
                    ])


def write_routing_table_csv(path: Path,
                            rows: int,
                            cols: int,
                            port_map: Dict[Tuple[int, int], int]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["nodeId", "dstNodeId", "dstPortId", "outPorts", "metrics"])
        for src in range(rows * cols):
            for dst in range(rows * cols):
                if src == dst:
                    continue
                for intermediate in shortest_intermediates(src, dst, rows, cols):
                    outport = port_map[(src, intermediate)]
                    if intermediate == dst:
                        dest_port = port_map[(dst, src)]
                        metric = 1
                    else:
                        dest_port = port_map[(dst, intermediate)]
                        metric = 2
                    writer.writerow([src, dst, dest_port, outport, metric])


def write_traffic_csv(path: Path, records: Sequence[TaskRecord]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([
            "taskId",
            "sourceNode",
            "destNode",
            "dataSize(Byte)",
            "opType",
            "priority",
            "delay",
            "phaseId",
            "dependOnPhases",
        ])
        for record in records:
            writer.writerow([
                record.task_id,
                record.src,
                record.dst,
                record.data_size,
                record.op_type,
                record.priority,
                record.delay,
                record.phase_id,
                " ".join(str(dep) for dep in record.depend_on_phases),
            ])


def generate_case(case_dir: Path,
                  collective: str,
                  data_size: int,
                  rows: int,
                  cols: int,
                  dependency_mode: str,
                  link_rate_gbps: float,
                  link_delay_ns: float,
                  flow_control: str,
                  enable_retrans: bool,
                  packet_spray: bool,
                  multi_path: bool,
                  task_trace_only: bool,
                  op_type: str,
                  priority: int,
                  delay: str) -> int:
    case_dir.mkdir(parents=True, exist_ok=True)
    port_map = build_port_map(rows, cols)
    records = build_collective_records(collective,
                                       data_size,
                                       rows,
                                       cols,
                                       dependency_mode,
                                       op_type,
                                       priority,
                                       delay)
    write_network_attribute(case_dir / "network_attribute.txt",
                            link_rate_gbps,
                            flow_control,
                            enable_retrans,
                            packet_spray,
                            multi_path,
                            task_trace_only)
    write_node_csv(case_dir / "node.csv", rows, cols)
    write_topology_csv(case_dir / "topology.csv",
                       rows,
                       cols,
                       port_map,
                       link_rate_gbps,
                       link_delay_ns)
    write_routing_table_csv(case_dir / "routing_table.csv", rows, cols, port_map)
    write_traffic_csv(case_dir / "traffic.csv", records)
    return len(records)


def parse_task_latency(case_dir: Path, expected_tasks: int) -> Tuple[str, float, int]:
    starts: Dict[int, float] = {}
    completes: Dict[int, float] = {}
    for trace_file in (case_dir / "runlog").glob("TaskTrace_node_*.tr"):
        with trace_file.open() as f:
            for line in f:
                match = TASK_TRACE_RE.match(line.strip())
                if not match:
                    continue
                task_id = int(match.group("task"))
                timestamp = float(match.group("time"))
                if match.group("event") == "Starts":
                    starts[task_id] = min(starts.get(task_id, timestamp), timestamp)
                else:
                    completes[task_id] = max(completes.get(task_id, timestamp), timestamp)

    if not starts:
        return "no-task-start", math.nan, 0
    completed = len(completes)
    if completed < expected_tasks:
        return "incomplete", math.nan, completed
    latency = max(completes.values()) - min(starts.values())
    return "complete", latency, completed


def run_cmd(cmd: Sequence[str],
            cwd: Path,
            timeout: int,
            verbose: bool) -> subprocess.CompletedProcess[str]:
    if verbose:
        print(" ".join(str(part) for part in cmd))
    return subprocess.run(cmd,
                          cwd=cwd,
                          capture_output=True,
                          text=True,
                          timeout=timeout)


def configure_ns3(ns3_ub_dir: Path,
                  build_dir: Optional[Path],
                  timeout: int,
                  verbose: bool) -> int:
    cmd = [
        "./ns3",
        "configure",
        "--enable-examples",
        "--disable-tests",
        "--disable-python-bindings",
        "--enable-modules=core;network;internet;point-to-point;applications;config-store;unified-bus",
    ]
    if build_dir is not None:
        cmd.append(f"--out={build_dir}")
    proc = run_cmd(cmd, ns3_ub_dir, timeout, verbose)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        sys.stderr.write(proc.stdout)
    return proc.returncode


def build_ns3(ns3_ub_dir: Path, timeout: int, verbose: bool) -> int:
    for target in ("src/unified-bus/examples/ub-quick-example", "scratch_ub-quick-example"):
        proc = run_cmd(["./ns3", "build", target], ns3_ub_dir, timeout, verbose)
        if proc.returncode == 0:
            return 0
    fallback = run_cmd(["./ns3", "build"], ns3_ub_dir, timeout, verbose)
    if fallback.returncode != 0:
        sys.stderr.write(fallback.stderr)
        sys.stderr.write(fallback.stdout)
    return fallback.returncode


def run_case(ns3_ub_dir: Path,
             case_dir: Path,
             runner_target: str,
             stop_ms: int,
             rng_run: int,
             timeout: int,
             verbose: bool) -> Tuple[Optional[int], str]:
    runlog = case_dir / "runlog"
    if runlog.exists():
        shutil.rmtree(runlog)
    target = (
        f"{runner_target} "
        f"--case-path={case_dir.resolve()} "
        f"--stop-ms={stop_ms} "
        f"--rng-run={rng_run}"
    )
    try:
        proc = run_cmd(["./ns3", "run", "--no-build", target],
                       ns3_ub_dir,
                       timeout,
                       verbose)
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        return None, (stderr + "\n" + stdout)[-4000:]
    combined = proc.stderr + "\n" + proc.stdout
    return proc.returncode, combined[-4000:]


def case_name(collective: str, data_size: int, rows: int, cols: int, dependency_mode: str) -> str:
    return f"{collective}_{format_size(data_size).lower()}_{rows}x{cols}_{dependency_mode}"


def write_results(path: Path, results: Sequence[CaseResult]) -> None:
    fields = [
        "collective",
        "data_size_bytes",
        "data_size",
        "rows",
        "cols",
        "num_ranks",
        "status",
        "latency_us",
        "task_count",
        "completed_tasks",
        "case_dir",
        "returncode",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for result in results:
            writer.writerow({
                "collective": result.collective,
                "data_size_bytes": result.data_size,
                "data_size": format_size(result.data_size),
                "rows": result.rows,
                "cols": result.cols,
                "num_ranks": result.rows * result.cols,
                "status": result.status,
                "latency_us": result.latency_us,
                "task_count": result.task_count,
                "completed_tasks": result.completed_tasks,
                "case_dir": result.case_dir,
                "returncode": "" if result.returncode is None else result.returncode,
            })


def summarize(results: Sequence[CaseResult]) -> dict:
    complete = [r for r in results if r.status == "complete" and math.isfinite(r.latency_us)]
    by_collective = {}
    for collective in sorted({r.collective for r in results}):
        rows = [r for r in results if r.collective == collective]
        done = [r for r in rows if r.status == "complete" and math.isfinite(r.latency_us)]
        by_collective[collective] = {
            "runs": len(rows),
            "complete": len(done),
            "minLatencyUs": min((r.latency_us for r in done), default=None),
            "maxLatencyUs": max((r.latency_us for r in done), default=None),
        }
    return {
        "runs": len(results),
        "complete": len(complete),
        "byCollective": by_collective,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate ns-3-ub 2D-full-mesh ring collective cases.",
    )
    parser.add_argument("--ns3-ub-dir", type=Path,
                        default=os.environ.get("AE_UB_ROOT") or ns3_root() / "external/ns-3-ub-work")
    parser.add_argument("--build-dir", type=Path,
                        help="external ns-3-ub build directory passed to ./ns3 configure --out")
    parser.add_argument("--configure", action="store_true",
                        help="configure ns-3-ub before running")
    parser.add_argument("--build", action="store_true",
                        help="build ns-3-ub before running")
    parser.add_argument("--generate-only", action="store_true",
                        help="only write case files")
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--cols", type=int, default=8)
    parser.add_argument("--collectives", default=",".join(DEFAULT_COLLECTIVES))
    parser.add_argument("--sizes", default=",".join(DEFAULT_SIZES))
    parser.add_argument("--dependency-mode", choices=["wavefront", "barrier"], default="wavefront")
    parser.add_argument("--link-rate-gbps", type=float, default=448.0)
    parser.add_argument("--link-delay-ns", type=float, default=100.0)
    parser.add_argument("--flow-control", choices=["CBFC", "PFC_FIXED", "PFC_DYNAMIC"],
                        default="CBFC")
    parser.add_argument("--enable-retrans", action="store_true")
    parser.add_argument("--packet-spray", action="store_true")
    parser.add_argument("--multi-path", action="store_true")
    parser.add_argument("--task-trace-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--op-type", choices=["URMA_WRITE", "URMA_READ"], default="URMA_WRITE")
    parser.add_argument("--priority", type=int, default=7)
    parser.add_argument("--delay", default="10ns")
    parser.add_argument("--stop-ms", type=int, default=1000)
    parser.add_argument("--rng-run", type=int, default=1)
    parser.add_argument("--runner-target", default="src/unified-bus/examples/ub-quick-example",
                        help="ns-3 target that runs RunUbCaseRunner")
    parser.add_argument("--keep-runlog", action="store_true",
                        help="keep ns-3-ub runlog directories after parsing latency")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--out-dir", type=Path,
                        default=Path("src/gpu-cluster/configs/results/ns3-ub-collective-reference"))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    root = ns3_root()
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    cases_dir = out_dir / "cases"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.configure:
        rc = configure_ns3(args.ns3_ub_dir, args.build_dir, args.timeout, args.verbose)
        if rc != 0:
            return rc
    if args.build:
        rc = build_ns3(args.ns3_ub_dir, args.timeout, args.verbose)
        if rc != 0:
            return rc

    results: List[CaseResult] = []
    collectives = [item.lower() for item in split_csv(args.collectives)]
    sizes = [parse_size(size) for size in split_csv(args.sizes)]

    for collective in collectives:
        for data_size in sizes:
            name = case_name(collective, data_size, args.rows, args.cols, args.dependency_mode)
            case_dir = cases_dir / name
            task_count = generate_case(case_dir,
                                       collective,
                                       data_size,
                                       args.rows,
                                       args.cols,
                                       args.dependency_mode,
                                       args.link_rate_gbps,
                                       args.link_delay_ns,
                                       args.flow_control,
                                       args.enable_retrans,
                                       args.packet_spray,
                                       args.multi_path,
                                       args.task_trace_only,
                                       args.op_type,
                                       args.priority,
                                       args.delay)

            returncode: Optional[int] = None
            stdout_tail = ""
            if args.generate_only:
                status, latency_us, completed = "generated", math.nan, 0
            else:
                returncode, stdout_tail = run_case(args.ns3_ub_dir,
                                                   case_dir,
                                                   args.runner_target,
                                                   args.stop_ms,
                                                   args.rng_run,
                                                   args.timeout,
                                                   args.verbose)
                status, latency_us, completed = parse_task_latency(case_dir, task_count)
                if not args.keep_runlog:
                    shutil.rmtree(case_dir / "runlog", ignore_errors=True)
                if returncode is None and status != "complete":
                    status = "timeout"
                elif returncode != 0 and status != "complete":
                    status = "failed"

            result = CaseResult(collective,
                                data_size,
                                args.rows,
                                args.cols,
                                case_dir,
                                status,
                                latency_us,
                                task_count,
                                completed,
                                returncode,
                                stdout_tail)
            results.append(result)
            latency_text = f"{latency_us:.3f}us" if math.isfinite(latency_us) else "nan"
            print(f"{collective:14s} {format_size(data_size):>8s} "
                  f"{status:>10s} tasks={completed}/{task_count} latency={latency_text}")

    csv_path = out_dir / "ns3_ub_collective_latency.csv"
    summary_path = out_dir / "ns3_ub_collective_summary.json"
    write_results(csv_path, results)
    summary = summarize(results)
    summary.update({
        "rows": args.rows,
        "cols": args.cols,
        "dependencyMode": args.dependency_mode,
        "linkRateGbps": args.link_rate_gbps,
        "linkDelayNs": args.link_delay_ns,
        "flowControl": args.flow_control,
        "enableRetrans": args.enable_retrans,
        "packetSpray": args.packet_spray,
        "multiPath": args.multi_path,
        "keepRunlog": args.keep_runlog,
        "csv": str(csv_path),
        "casesDir": str(cases_dir),
    })
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"CSV: {csv_path}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
