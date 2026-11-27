#!/usr/bin/env python3
"""Run ASTRA-sim backends over the H200, C500, NVL72, and UB fidelity matrix."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
ASTRA_DIR = ROOT / "external" / "astra-sim"
BASE = ROOT / "doc" / "paper" / "experiments" / "exp1_protocolmodel"
DEFAULT_OUT = ROOT / "src" / "gpu-cluster" / "configs" / "results" / "astra-sim-fidelity-matrix"
BACKENDS = ("analytical", "ns3", "htsim")
PLATFORMS = ("h200", "c500", "nvl72", "ub")
H200_SIZES = (
    1024,
    4096,
    16384,
    65536,
    262144,
    1048576,
    4194304,
    16777216,
    67108864,
    268435456,
    1073741824,
)
FINISH_RE = re.compile(r"sys\[(\d+)\] finished, (\d+) cycles")
COMM_ENUM_NAMES = {
    "allreduce": "ALL_REDUCE",
    "allgather": "ALL_GATHER",
    "reducescatter": "REDUCE_SCATTER",
    "alltoall": "ALL_TO_ALL",
}
RESULT_FIELDS = (
    "backend",
    "platform",
    "config",
    "collective",
    "algorithm",
    "protocol",
    "num_ranks",
    "data_size_bytes",
    "astra_comm_size_bytes",
    "reference_latency_us",
    "latency_us",
    "error_pct",
    "status",
    "endpoint_delay_ns",
    "logical_topology",
    "collective_implementation",
    "backend_topology",
    "wall_time_s",
    "returncode",
    "log_path",
)


@dataclass(frozen=True)
class Case:
    platform: str
    config: str
    collective: str
    algorithm: str
    protocol: str
    num_ranks: int
    topologies: tuple[str, ...]
    dimensions: tuple[int, ...]
    bandwidth_gbps: float
    latency_ns: float
    implementation: str
    data_size: int
    reference_latency_us: float

    @property
    def key(self) -> tuple[str, str, int]:
        return self.platform, self.config, self.data_size

    @property
    def point_id(self) -> str:
        return f"{self.platform}_{self.config}_{self.data_size}"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_h200_cases() -> list[Case]:
    reference_dir = ROOT / "src" / "gpu-cluster" / "configs" / "reference"
    cases: list[Case] = []
    for path in sorted(reference_dir.glob("h200-*-8gpu-*.json")):
        data = json.loads(path.read_text())
        if data.get("collective") not in ("allreduce", "allgather", "alltoall"):
            continue
        protocol = data.get("protocol")
        if protocol not in ("LL", "LL128", "SIMPLE", "Simple"):
            continue
        algorithm = data["algorithm"].lower()
        collective = data["collective"].lower()
        if collective == "alltoall" or algorithm in ("nvls", "collnetdirect", "collnetchain"):
            implementation = "direct"
        elif algorithm == "tree":
            implementation = "doubleBinaryTree"
        else:
            implementation = "ring"
        config = path.stem.removeprefix("h200-").replace("-8gpu", "")
        measurements = {int(size): float(value) for size, value in data["measurements"].items()}
        for size in H200_SIZES:
            if size not in measurements:
                continue
            cases.append(
                Case(
                    platform="h200",
                    config=config,
                    collective=collective,
                    algorithm=algorithm,
                    protocol=protocol.upper(),
                    num_ranks=8,
                    topologies=("Switch",),
                    dimensions=(8,),
                    bandwidth_gbps=3200.0,
                    latency_ns=400.0,
                    implementation=implementation,
                    data_size=size,
                    reference_latency_us=measurements[size],
                )
            )
    return cases


def load_c500_cases() -> list[Case]:
    from run_c500_calibration import read_reference

    rows = read_reference(BASE / "reference/c500_mccl_bus_bandwidth.csv")
    cases: list[Case] = []
    for row in rows:
        num_ranks = int(row["num_gpus"])
        if num_ranks == 4:
            topologies = ("FullyConnected",)
            dimensions = (4,)
        elif num_ranks == 8:
            # The congestion-aware analytical backend accepts one logical
            # dimension.  Its eight-rank collective is executed on the
            # explicit two-domain host topology by the packet backends.
            topologies = ("FullyConnected",)
            dimensions = (8,)
        else:
            raise ValueError(f"unsupported C500 rank count: {num_ranks}")
        cases.append(
            Case(
                platform="c500",
                config=row.get("config", f"{row['collective']}-{num_ranks}gpu"),
                collective=row["collective"].lower(),
                algorithm="fullmesh",
                protocol="MCCL",
                num_ranks=num_ranks,
                topologies=topologies,
                dimensions=dimensions,
                bandwidth_gbps=512.0,
                latency_ns=5000.0,
                implementation="direct",
                data_size=int(row["data_size_bytes"]),
                reference_latency_us=float(row["reference_latency_us"]),
            )
        )
    return cases


def load_nvl72_cases() -> list[Case]:
    path = BASE / "reference/coreweave_gb200_nvl72_allreduce.csv"
    cases: list[Case] = []
    for row in read_csv(path):
        cases.append(
            Case(
                platform="nvl72",
                config=row.get("config", "coreweave-allreduce"),
                collective="allreduce",
                algorithm="nccl-auto",
                protocol="NCCL",
                num_ranks=72,
                topologies=("Switch",),
                dimensions=(72,),
                bandwidth_gbps=7200.0,
                latency_ns=100.0,
                implementation="direct",
                data_size=int(row["data_size_bytes"]),
                reference_latency_us=float(row["reference_latency_us"]),
            )
        )
    return cases


def load_ub_cases(reference_csv: Path) -> list[Case]:
    cases: list[Case] = []
    for row in read_csv(reference_csv):
        if row.get("status", "complete") != "complete":
            continue
        collective = row["collective"].lower()
        if collective == "alltoall":
            # The congestion-aware analytical frontend accepts one logical
            # dimension, and ASTRA-sim ns-3 hosts cannot forward through an
            # intermediate GPU.  Both backends therefore use a one-dimensional
            # 64-rank fully connected approximation for UB AllToAll.
            topologies = ("FullyConnected",)
            dimensions = (64,)
            implementation = "direct"
        else:
            topologies = ("Ring",)
            dimensions = (64,)
            implementation = "ring"
        cases.append(
            Case(
                platform="ub",
                config=collective,
                collective=collective,
                algorithm="direct" if collective == "alltoall" else "ring",
                protocol="MESSAGE",
                num_ranks=64,
                topologies=topologies,
                dimensions=dimensions,
                bandwidth_gbps=448.0,
                latency_ns=100.0,
                implementation=implementation,
                data_size=int(row["data_size_bytes"]),
                reference_latency_us=float(row["latency_us"]),
            )
        )
    return cases


def import_chakra():
    sys.path.insert(0, str(ASTRA_DIR))
    from extern.graph_frontend.chakra.schema.protobuf import et_def_pb2
    from extern.graph_frontend.chakra.src.third_party.utils.protolib import encodeMessage

    return et_def_pb2, encodeMessage


def astra_comm_size(case: Case) -> int:
    if case.collective == "allgather":
        if case.data_size % case.num_ranks != 0:
            raise ValueError(f"AllGather size is not divisible by ranks: {case}")
        return case.data_size // case.num_ranks
    return case.data_size


def write_workload(case: Case, directory: Path, et_def, encode_message) -> tuple[Path, int]:
    directory.mkdir(parents=True, exist_ok=True)
    prefix = directory / "workload"
    comm_size = astra_comm_size(case)
    enum_value = getattr(et_def, COMM_ENUM_NAMES[case.collective])
    for rank in range(case.num_ranks):
        filename = Path(f"{prefix}.{rank}.et")
        if filename.exists():
            continue
        with filename.open("wb") as handle:
            encode_message(handle, et_def.GlobalMetadata(version="0.0.4"))
            node = et_def.Node()
            node.id = rank
            node.name = f"{case.platform}_{case.config}_{case.data_size}"
            node.type = et_def.COMM_COLL_NODE
            node.attr.append(et_def.AttributeProto(name="is_cpu_op", bool_val=False))
            node.attr.append(et_def.AttributeProto(name="comm_type", int64_val=enum_value))
            node.attr.append(et_def.AttributeProto(name="comm_size", int64_val=comm_size))
            encode_message(handle, node)
    return prefix, comm_size


def write_system(path: Path, case: Case, endpoint_delay_ns: int) -> None:
    implementations = [case.implementation] * len(case.dimensions)
    data = {
        "scheduling-policy": "LIFO",
        "endpoint-delay": endpoint_delay_ns,
        "active-chunks-per-dimension": 1,
        "preferred-dataset-splits": 1,
        "all-reduce-implementation": implementations,
        "all-gather-implementation": implementations,
        "reduce-scatter-implementation": implementations,
        "all-to-all-implementation": implementations,
        "collective-optimization": "localBWAware",
        "local-mem-bw": 3350,
        "boost-mode": 0,
        "roofline-enabled": 0,
        "peak-perf": 900,
    }
    path.write_text(json.dumps(data, indent=2) + "\n")


def write_analytical_network(path: Path, case: Case) -> None:
    if case.platform == "c500" and case.num_ranks == 8:
        bandwidths_gbps = (1024.0,)
        latencies_ns = (10000.0,)
    else:
        bandwidths_gbps = (case.bandwidth_gbps,) * len(case.dimensions)
        latencies_ns = (case.latency_ns,) * len(case.dimensions)
    path.write_text(
        f"topology: [ {', '.join(case.topologies)} ]\n"
        f"npus_count: [ {', '.join(str(value) for value in case.dimensions)} ]\n"
        f"bandwidth: [ {', '.join(f'{value / 8.0:g}' for value in bandwidths_gbps)} ]\n"
        f"latency: [ {', '.join(f'{value:g}' for value in latencies_ns)} ]\n"
    )


def physical_links(
    case: Case,
) -> tuple[int, list[int], list[tuple[int, int, float, float]]]:
    if case.platform == "c500" and case.num_ranks == 8:
        switches = [8, 9]
        links: list[tuple[int, int, float, float]] = []
        for base in (0, 4):
            links.extend(
                (left, right, 512.0, 5000.0)
                for left in range(base, base + 4)
                for right in range(left + 1, base + 4)
            )
            host_switch = 8 + base // 4
            links.extend(
                (rank, host_switch, 512.0, 5000.0)
                for rank in range(base, base + 4)
            )
        links.append((8, 9, 1024.0, 500.0))
        return 10, switches, links
    if case.topologies == ("Switch",):
        switch = case.num_ranks
        return case.num_ranks + 1, [switch], [
            (switch, rank, case.bandwidth_gbps, case.latency_ns)
            for rank in range(case.num_ranks)
        ]
    if case.topologies == ("Ring",):
        return case.num_ranks, [], [
            (
                rank,
                (rank + 1) % case.num_ranks,
                case.bandwidth_gbps,
                case.latency_ns,
            )
            for rank in range(case.num_ranks)
        ]
    if len(case.dimensions) == 1:
        links = [
            (left, right, case.bandwidth_gbps, case.latency_ns)
            for left in range(case.num_ranks)
            for right in range(left + 1, case.num_ranks)
        ]
        return case.num_ranks, [], links
    rows, cols = case.dimensions
    links: list[tuple[int, int, float, float]] = []
    for rank in range(case.num_ranks):
        row, col = divmod(rank, cols)
        for peer_col in range(col + 1, cols):
            links.append(
                (
                    rank,
                    row * cols + peer_col,
                    case.bandwidth_gbps,
                    case.latency_ns,
                )
            )
        for peer_row in range(row + 1, rows):
            links.append(
                (
                    rank,
                    peer_row * cols + col,
                    case.bandwidth_gbps,
                    case.latency_ns,
                )
            )
    return case.num_ranks, [], links


def write_ns3_topology(path: Path, case: Case) -> None:
    nodes, switches, links = physical_links(case)
    lines = [f"{nodes} {len(switches)} {len(links)}", " ".join(str(value) for value in switches)]
    lines.extend(
        f"{src} {dst} {bandwidth_gbps:g}Gbps {latency_ns / 1_000_000.0:g}ms 0"
        for src, dst, bandwidth_gbps, latency_ns in links
    )
    path.write_text("\n".join(lines) + "\n")


def write_ns3_config(path: Path, topology: Path, output: Path, case: Case) -> None:
    output.mkdir(parents=True, exist_ok=True)
    flow = output / "empty_flow.txt"
    trace = output / "empty_trace.txt"
    flow.write_text("0\n")
    trace.write_text("0\n")
    _, _, physical = physical_links(case)
    link_rates_bps = sorted(
        {round(bandwidth_gbps * 1_000_000_000)
         for _, _, bandwidth_gbps, _ in physical}
    )
    kmax_map = " ".join(f"{rate} 3200" for rate in link_rates_bps)
    kmin_map = " ".join(f"{rate} 800" for rate in link_rates_bps)
    pmax_map = " ".join(f"{rate} 0.2" for rate in link_rates_bps)
    packet_payload_size = 8 * 1024 * 1024 if case.platform == "nvl72" else 4096
    buffer_size = 1024 if case.platform == "nvl72" else 32
    path.write_text(
        "ENABLE_QCN 1\n"
        "USE_DYNAMIC_PFC_THRESHOLD 1\n"
        f"PACKET_PAYLOAD_SIZE {packet_payload_size}\n"
        f"TOPOLOGY_FILE {topology.resolve()}\n"
        f"FLOW_FILE {flow.resolve()}\n"
        f"TRACE_FILE {trace.resolve()}\n"
        f"TRACE_OUTPUT_FILE {(output / 'trace.tr').resolve()}\n"
        f"FCT_OUTPUT_FILE {(output / 'fct.txt').resolve()}\n"
        f"PFC_OUTPUT_FILE {(output / 'pfc.txt').resolve()}\n"
        f"QLEN_MON_FILE {(output / 'qlen.txt').resolve()}\n"
        "QLEN_MON_START 0\nQLEN_MON_END 20000\n"
        "SIMULATOR_STOP_TIME 40000000000000.0\n"
        "CC_MODE 12\nALPHA_RESUME_INTERVAL 1\nRATE_DECREASE_INTERVAL 4\n"
        "CLAMP_TARGET_RATE 0\nRP_TIMER 900\nEWMA_GAIN 0.00390625\n"
        "FAST_RECOVERY_TIMES 1\nRATE_AI 50Mb/s\nRATE_HAI 100Mb/s\nMIN_RATE 100Mb/s\n"
        "DCTCP_RATE_AI 1000Mb/s\nERROR_RATE_PER_LINK 0.0\n"
        f"L2_CHUNK_SIZE {packet_payload_size}\nL2_ACK_INTERVAL 1\nL2_BACK_TO_ZERO 0\n"
        "HAS_WIN 1\nGLOBAL_T 0\nVAR_WIN 1\nFAST_REACT 1\nU_TARGET 0.95\n"
        "MI_THRESH 0\nINT_MULTI 1\nMULTI_RATE 0\nSAMPLE_FEEDBACK 0\n"
        "PINT_LOG_BASE 1.05\nPINT_PROB 1.0\nNIC_TOTAL_PAUSE_TIME 0\n"
        "RATE_BOUND 1\nACK_HIGH_PRIO 0\nLINK_DOWN 0 0 0\nENABLE_TRACE 0\n"
        f"KMAX_MAP {len(link_rates_bps)} {kmax_map}\n"
        f"KMIN_MAP {len(link_rates_bps)} {kmin_map}\n"
        f"PMAX_MAP {len(link_rates_bps)} {pmax_map}\nBUFFER_SIZE {buffer_size}\n"
    )


def write_htsim_topology(path: Path, case: Case) -> None:
    hosts_per_tor = min(8, case.num_ranks)
    tors = max(1, case.num_ranks // hosts_per_tor)
    # Keep the established H200 FatTree profile; the other platforms use
    # the graph topology frontend below.
    path.write_text(
        f"Nodes {case.num_ranks}\n"
        "Tiers 2\n"
        f"Podsize {case.num_ranks}\n\n"
        "Tier 0\n"
        f"Downlink_speed_Gbps {case.bandwidth_gbps:g}\n"
        f"Radix_Down {hosts_per_tor}\n"
        f"Radix_Up {hosts_per_tor}\n"
        f"Downlink_Latency_ns {case.latency_ns:g}\n"
        "Switch_Latency_ns 0\n\n"
        "Tier 1\n"
        f"Downlink_speed_Gbps {case.bandwidth_gbps:g}\n"
        f"Radix_Down {tors}\n"
        f"Downlink_Latency_ns {case.latency_ns:g}\n"
        "Switch_Latency_ns 0\n"
    )


def htsim_graph_links(case: Case) -> tuple[int, list[tuple[int, int, float, float]]]:
    if case.platform == "c500":
        if case.num_ranks == 4:
            links = [
                (left, right, case.bandwidth_gbps, case.latency_ns)
                for left in range(case.num_ranks)
                for right in range(left + 1, case.num_ranks)
            ]
            return 0, links
        if case.num_ranks == 8:
            links = []
            for base in (0, 4):
                links.extend(
                    (left, right, 512.0, 5000.0)
                    for left in range(base, base + 4)
                    for right in range(left + 1, base + 4)
                )
                host_switch = 8 + base // 4
                links.extend(
                    (rank, host_switch, 512.0, 5000.0)
                    for rank in range(base, base + 4)
                )
            links.append((8, 9, 1024.0, 500.0))
            return 2, links
        raise ValueError("the C500 HTSim mapping requires 4 or 8 ranks")

    if case.platform == "ub":
        if case.num_ranks != 64:
            raise ValueError("the UB HTSim mapping requires 64 ranks")
        rows = cols = 8

        def rank_at(row: int, col: int) -> int:
            offset = col if row % 2 == 0 else cols - 1 - col
            return row * cols + offset

        links: list[tuple[int, int, float, float]] = []
        for row in range(rows):
            for left_col in range(cols):
                for right_col in range(left_col + 1, cols):
                    links.append(
                        (
                            rank_at(row, left_col),
                            rank_at(row, right_col),
                            case.bandwidth_gbps,
                            case.latency_ns,
                        )
                    )
        for col in range(cols):
            for top_row in range(rows):
                for bottom_row in range(top_row + 1, rows):
                    links.append(
                        (
                            rank_at(top_row, col),
                            rank_at(bottom_row, col),
                            case.bandwidth_gbps,
                            case.latency_ns,
                        )
                    )
        return 0, links

    if case.platform == "nvl72":
        if case.num_ranks != 72:
            raise ValueError("the NVL72 HTSim mapping requires 72 ranks")
        plane_count = 18
        per_plane_gbps = case.bandwidth_gbps / plane_count
        links = [
            (
                rank,
                case.num_ranks + plane,
                per_plane_gbps,
                case.latency_ns,
            )
            for rank in range(case.num_ranks)
            for plane in range(plane_count)
        ]
        return plane_count, links

    raise ValueError(f"no HTSim graph mapping for {case.platform}")


def write_htsim_graph_topology(path: Path, case: Case) -> None:
    switch_count, links = htsim_graph_links(case)
    queue_packets = 32768 if case.platform in {"ub", "nvl72"} else 1024
    lines = [
        "HTSIM_GRAPH 1",
        f"Hosts {case.num_ranks}",
        f"Switches {switch_count}",
        f"QueuePackets {queue_packets}",
        f"Links {len(links)}",
    ]
    lines.extend(
        f"Link {left} {right} {bandwidth_gbps:g} {latency_ns:g}"
        for left, right, bandwidth_gbps, latency_ns in links
    )
    path.write_text("\n".join(lines) + "\n")


def prepare_case(case: Case, out_dir: Path, endpoint_delay_ns: int, et_def, encode_message):
    case_dir = out_dir / "cases" / case.platform / case.config / str(case.data_size)
    config_dir = case_dir / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    workload, comm_size = write_workload(case, case_dir / "workload", et_def, encode_message)
    system = config_dir / "system.json"
    analytical = config_dir / "network.yml"
    logical = config_dir / "logical.json"
    topology = config_dir / "physical.txt"
    ns3 = config_dir / "network_ns3.txt"
    htsim = config_dir / (
        "htsim.topo" if case.platform == "h200" else "htsim.graph"
    )
    write_system(system, case, endpoint_delay_ns)
    write_analytical_network(analytical, case)
    logical.write_text(json.dumps({"logical-dims": [str(value) for value in case.dimensions]}, indent=2) + "\n")
    write_ns3_topology(topology, case)
    write_ns3_config(ns3, topology, case_dir / "ns3-output", case)
    if case.platform == "h200":
        write_htsim_topology(htsim, case)
        htsim_option = "-topo"
        htsim_topology = "generated full-bisection FatTree"
    else:
        write_htsim_graph_topology(htsim, case)
        htsim_option = "-graph-topo"
        htsim_topology = {
            "c500": (
                "4-GPU direct full mesh"
                if case.num_ranks == 4
                else "two 4-GPU full meshes connected through a shared host path"
            ),
            "ub": "8x8 row-column full mesh with shortest-path routing",
            "nvl72": "72 GPUs across 18 independent NVSwitch planes",
        }[case.platform]
    return {
        "case_dir": case_dir,
        "workload": workload,
        "comm_size": comm_size,
        "system": system,
        "analytical": analytical,
        "logical": logical,
        "ns3": ns3,
        "htsim": htsim,
        "htsim_option": htsim_option,
        "htsim_topology": htsim_topology,
        "analytical_topology": (
            "1D FullyConnected logical approximation"
            if (
                (case.platform == "ub" and case.collective == "alltoall")
                or (case.platform == "c500" and case.num_ranks == 8)
            )
            else "matched"
        ),
        "ns3_topology": (
            "1D FullyConnected physical approximation"
            if case.platform == "ub" and case.collective == "alltoall"
            else "matched"
        ),
    }


def backend_command(backend: str, paths: dict[str, object]) -> tuple[list[str], Path, str]:
    memory = ASTRA_DIR / "examples" / "remote_memory" / "analytical" / "no_memory_expansion.json"
    common = [
        f"--workload-configuration={Path(paths['workload']).resolve()}",
        f"--system-configuration={Path(paths['system']).resolve()}",
        f"--remote-memory-configuration={memory.resolve()}",
    ]
    if backend == "analytical":
        binary = ASTRA_DIR / "build" / "astra_analytical" / "build" / "bin" / "AstraSim_Analytical_Congestion_Aware"
        return [str(binary), *common, f"--network-configuration={Path(paths['analytical']).resolve()}"], ASTRA_DIR, str(paths["analytical_topology"])
    if backend == "ns3":
        ns3_dir = ASTRA_DIR / "extern" / "network_backend" / "ns-3"
        binary = ns3_dir / "build" / "scratch" / "ns3.42-AstraSimNetwork-default"
        command = [
            str(binary),
            *common,
            f"--network-configuration={Path(paths['ns3']).resolve()}",
            f"--logical-topology-configuration={Path(paths['logical']).resolve()}",
            "--comm-group-configuration=empty",
        ]
        return command, Path(paths["case_dir"]), str(paths["ns3_topology"])
    if backend == "htsim":
        binary = ASTRA_DIR / "build" / "astra_htsim" / "build" / "bin" / "AstraSim_HTSim"
        command = [
            str(binary),
            *common,
            f"--network-configuration={Path(paths['analytical']).resolve()}",
            "--comm-group-configuration=empty",
            "--htsim_opts",
            str(paths["htsim_option"]),
            str(Path(paths["htsim"]).resolve()),
            "-o",
            str((Path(paths["case_dir"]) / "htsim.dat").resolve()),
        ]
        return command, Path(paths["case_dir"]), str(paths["htsim_topology"])
    raise ValueError(backend)


def load_existing(path: Path) -> dict[tuple[str, str, str, int], dict[str, str]]:
    if not path.exists():
        return {}
    return {
        (row["backend"], row["platform"], row["config"], int(row["data_size_bytes"])): row
        for row in read_csv(path)
    }


def write_results(path: Path, rows: dict[tuple[str, str, str, int], dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS, lineterminator="\n")
        writer.writeheader()
        for key in sorted(rows):
            writer.writerow(rows[key])


def run_one(backend: str,
            case: Case,
            paths: dict[str, object],
            endpoint_delay_ns: int,
            out_dir: Path,
            timeout: float) -> dict[str, str]:
    command, cwd, backend_topology = backend_command(backend, paths)
    if not Path(command[0]).is_file():
        raise FileNotFoundError(command[0])
    log = out_dir / "logs" / backend / case.platform / f"{case.config}_{case.data_size}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    conda_lib = ASTRA_DIR / ".conda" / "lib"
    env["LD_LIBRARY_PATH"] = f"{conda_lib}:{env.get('LD_LIBRARY_PATH', '')}"
    start = time.monotonic()
    timed_out = False
    with log.open("w") as handle:
        try:
            result = subprocess.run(
                command,
                cwd=cwd,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )
            returncode = result.returncode
        except subprocess.TimeoutExpired:
            handle.write(f"\nTIMEOUT after {timeout} seconds\n")
            returncode = 124
            timed_out = True
    wall_time = time.monotonic() - start
    output = log.read_text(errors="replace")
    completions = [int(match.group(2)) for match in FINISH_RE.finditer(output)]
    status = "complete" if returncode == 0 and len(completions) == case.num_ranks else "timeout" if timed_out else "failed"
    latency_us = max(completions) / 1000.0 if completions else float("nan")
    error = abs(latency_us - case.reference_latency_us) / case.reference_latency_us * 100.0 if status == "complete" else float("nan")
    try:
        log_path = log.relative_to(ROOT)
    except ValueError:
        log_path = log
    return {
        "backend": backend,
        "platform": case.platform,
        "config": case.config,
        "collective": case.collective,
        "algorithm": case.algorithm,
        "protocol": case.protocol,
        "num_ranks": str(case.num_ranks),
        "data_size_bytes": str(case.data_size),
        "astra_comm_size_bytes": str(paths["comm_size"]),
        "reference_latency_us": f"{case.reference_latency_us:.12g}",
        "latency_us": f"{latency_us:.12g}",
        "error_pct": f"{error:.12g}",
        "status": status,
        "endpoint_delay_ns": str(endpoint_delay_ns),
        "logical_topology": "+".join(case.topologies),
        "collective_implementation": case.implementation,
        "backend_topology": backend_topology,
        "wall_time_s": f"{wall_time:.6f}",
        "returncode": str(returncode),
        "log_path": str(log_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--ub-reference",
        type=Path,
        default=ROOT / "src" / "gpu-cluster" / "configs" / "results" / "ns3-ub-collective-reference" / "ns3_ub_collective_latency.csv",
    )
    parser.add_argument("--backends", default=",".join(BACKENDS))
    parser.add_argument("--platforms", default=",".join(PLATFORMS))
    parser.add_argument("--collectives", default="")
    parser.add_argument(
        "--data-sizes",
        default="",
        help="comma-separated byte counts; empty runs every reference size",
    )
    parser.add_argument("--endpoint-delay-h200", type=int, default=10)
    parser.add_argument("--endpoint-delay-c500", type=int, default=10)
    parser.add_argument("--endpoint-delay-nvl72", type=int, default=10)
    parser.add_argument("--endpoint-delay-ub", type=int, default=142)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=7200.0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    ub_reference = args.ub_reference if args.ub_reference.is_absolute() else ROOT / args.ub_reference
    backends = tuple(value.strip() for value in args.backends.split(",") if value.strip())
    platforms = tuple(value.strip() for value in args.platforms.split(",") if value.strip())
    collectives = tuple(value.strip().lower() for value in args.collectives.split(",") if value.strip())
    data_sizes = {
        int(value.strip())
        for value in args.data_sizes.split(",")
        if value.strip()
    }
    if set(backends) - set(BACKENDS) or set(platforms) - set(PLATFORMS):
        raise ValueError(f"unsupported backend/platform selection: {backends}, {platforms}")
    endpoint_delays = {
        "h200": args.endpoint_delay_h200,
        "c500": args.endpoint_delay_c500,
        "nvl72": args.endpoint_delay_nvl72,
        "ub": args.endpoint_delay_ub,
    }
    cases = (
        load_h200_cases()
        + load_c500_cases()
        + load_nvl72_cases()
        + load_ub_cases(ub_reference)
    )
    cases = [case for case in cases if case.platform in platforms]
    if collectives:
        cases = [case for case in cases if case.collective in collectives]
    if data_sizes:
        cases = [case for case in cases if case.data_size in data_sizes]
    et_def, encode_message = import_chakra()
    prepared = {
        case.key: prepare_case(case, out_dir, endpoint_delays[case.platform], et_def, encode_message)
        for case in cases
    }

    result_csv = out_dir / "astra_sim_fidelity_matrix.csv"
    rows = load_existing(result_csv)
    pending: list[tuple[str, Case]] = []
    for backend in backends:
        for case in cases:
            key = (backend, case.platform, case.config, case.data_size)
            if not args.force and key in rows and rows[key].get("status") == "complete":
                continue
            pending.append((backend, case))
    print(f"ASTRA matrix: {len(cases)} reference points, {len(pending)} backend runs")

    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                run_one,
                backend,
                case,
                prepared[case.key],
                endpoint_delays[case.platform],
                out_dir,
                args.timeout,
            ): (backend, case)
            for backend, case in pending
        }
        for future in as_completed(futures):
            backend, case = futures[future]
            row = future.result()
            key = (backend, case.platform, case.config, case.data_size)
            rows[key] = row
            write_results(result_csv, rows)
            completed += 1
            print(
                f"[{completed:4d}/{len(pending):4d}] {backend:10s} {case.platform:5s} "
                f"{case.config:42s} {case.data_size:10d} {row['status']:8s} "
                f"err={row['error_pct']}%",
                flush=True,
            )

    coverage: dict[str, dict[str, dict[str, int]]] = {}
    for row in rows.values():
        backend = row["backend"]
        platform = row["platform"]
        status = row["status"]
        platform_counts = coverage.setdefault(backend, {}).setdefault(platform, {})
        platform_counts[status] = platform_counts.get(status, 0) + 1
    provenance = {
        "astraSimRepository": "https://github.com/astra-sim/astra-sim.git",
        "astraSimCommit": subprocess.check_output(
            ["git", "-C", str(ASTRA_DIR), "rev-parse", "HEAD"], text=True
        ).strip(),
        "invocationBackends": list(backends),
        "invocationPlatforms": list(platforms),
        "rawEndpointDelayNs": endpoint_delays,
        "matrixCoverage": coverage,
        "referencePoints": len(cases),
        "ubAllToAllTopology": "ASTRA analytical and ns-3 use a 1D FullyConnected approximation; the external ns-3-UB reference uses an 8x8 row-column fabric.",
        "htsimBackendTopology": {
            "h200": "generated full-bisection FatTree",
            "c500": "4-GPU direct full mesh or two domains with an aggregate Gen5 host path",
            "ub": "8x8 row-column full mesh with shortest-path routing",
            "nvl72": "72 GPUs across 18 independent NVSwitch planes",
        },
        "htsimLocalGuard": "HTSimSession ignores duplicate flow-completion callbacks after the first callback has retired the flow; reported completion time is unchanged.",
        "resultCsv": str(result_csv),
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
