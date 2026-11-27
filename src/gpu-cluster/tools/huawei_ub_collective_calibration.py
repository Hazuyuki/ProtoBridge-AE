#!/usr/bin/env python3
"""Run Huawei UB collective calibration sweeps through gpu-cluster-sim."""

import argparse
import csv
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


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


@dataclass
class RunResult:
    collective: str
    data_size: int
    status: str
    sim_time_us: float
    real_time_us: Optional[float]
    error_pct: Optional[float]
    topology: str
    algorithm: str
    num_gpus: int
    bandwidth_gbps: int
    latency_ns: int
    startup_ns: int
    per_step_ns: int
    force_protocol: int
    stdout_tail: str = ""


def ns3_root() -> Path:
    return Path(__file__).resolve().parents[3]


def configs_dir(root: Path) -> Path:
    return root / "src" / "gpu-cluster" / "configs"


def parse_size(text: str) -> int:
    s = text.strip()
    units = {
        "KB": 1024,
        "MB": 1024**2,
        "GB": 1024**3,
        "B": 1,
    }
    upper = s.upper()
    for suffix, mult in units.items():
        if upper.endswith(suffix):
            return int(float(s[: -len(suffix)]) * mult)
    return int(s)


def format_size(size: int) -> str:
    for suffix, mult in (("GB", 1024**3), ("MB", 1024**2), ("KB", 1024)):
        if size >= mult and size % mult == 0:
            return f"{size // mult}{suffix}"
    return f"{size}B"


def split_csv(text: str) -> List[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def load_hardware(root: Path, name: str) -> dict:
    path = configs_dir(root) / "hardware" / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"hardware profile not found: {path}")
    with path.open() as f:
        return json.load(f)


def hardware_defaults(profile: dict) -> dict:
    ub = profile.get("ub", {})
    startup = profile.get("startupDelay", {})
    credits = profile.get("credits", {})
    topo = profile.get("topologyParams", {})
    mem = profile.get("memorySemantic", {})
    return {
        "topology": profile.get("topology", "2dfullmesh"),
        "algorithm": profile.get("algorithm", "ring"),
        "protocol_model": profile.get("protocolModel", "ns3::UbProtocolModel"),
        "fabric_type": profile.get("fabricType", "UB"),
        "device_type": profile.get("deviceType", "UB_NPU"),
        "bandwidth_gbps": int(ub.get("perLinkEffectiveBandwidthGBps", 56) * 8),
        "latency_ns": int(ub.get("latencyNs", 100)),
        "startup_ns": int(startup.get("simpleNs", 50000)),
        "per_step_ns": int(ub.get("perStepLatencyNs", ub.get("perStepSwOverheadNs", 0))),
        "vc_credits": int(credits.get("vcCreditsBytes", 104857600)),
        "sync_mem_latency_ns": int(mem.get("syncMemLatencyNs", ub.get("syncMemLatencyNs", 200))),
        "async_mem_latency_ns": int(mem.get("asyncMemLatencyNs", ub.get("asyncMemLatencyNs", 2000))),
        "llr_enabled": bool(ub.get("llrEnabled", False)),
        "force_protocol": int(profile.get("forceProtocolId", ub.get("collectiveProtocolId", 2))),
        "rack_rows": int(topo.get("rackRows", 8)),
        "rack_cols": int(topo.get("rackCols", 8)),
        "num_racks": int(topo.get("numRacks", 1)),
        "num_spine_switches": int(topo.get("numSpineSwitches", 0)),
    }


def load_reference(path: Optional[Path]) -> Dict[Tuple[str, int], float]:
    if path is None:
        return {}
    refs: Dict[Tuple[str, int], float] = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            collective = (row.get("collective") or row.get("op") or "").strip().lower()
            if not collective:
                raise ValueError("reference CSV needs a collective column")
            size_text = (
                row.get("data_size_bytes")
                or row.get("dataSize")
                or row.get("data_size")
                or row.get("size")
            )
            latency_text = (
                row.get("latency_us")
                or row.get("real_time_us")
                or row.get("realTimeUs")
                or row.get("latency")
            )
            if not size_text or not latency_text:
                raise ValueError("reference CSV needs size and latency columns")
            refs[(collective, parse_size(size_text))] = float(latency_text)
    return refs


def parse_result(stdout: str) -> Dict[str, str]:
    match = re.search(r"RESULT_START\n(.*?)\nRESULT_END", stdout, re.DOTALL)
    if not match:
        return {"status": "no-result", "simTimeUs": "nan"}
    result: Dict[str, str] = {}
    for line in match.group(1).splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key.strip()] = value.strip()
    return result


def build_program(defaults: dict,
                  collective: str,
                  data_size: int,
                  topology: str,
                  algorithm: str,
                  bandwidth_gbps: int,
                  latency_ns: int,
                  startup_ns: int,
                  per_step_ns: int,
                  rack_rows: int,
                  rack_cols: int,
                  num_racks: int,
                  num_spine_switches: int,
                  force_protocol: int,
                  extra_args: Iterable[str]) -> str:
    num_gpus = rack_rows * rack_cols
    if topology == "2dfullmeshclos":
        num_gpus *= num_racks

    args = [
        "gpu-cluster-sim",
        f"--topology={topology}",
        f"--collective={collective}",
        f"--algorithm={algorithm}",
        f"--protocolModel={defaults['protocol_model']}",
        f"--fabricType={defaults['fabric_type']}",
        f"--deviceType={defaults['device_type']}",
        f"--numGpus={num_gpus}",
        f"--dataSize={data_size}",
        f"--bandwidth={bandwidth_gbps}",
        f"--latency={latency_ns}",
        f"--startupSIMPLE={startup_ns}",
        f"--perStepSwOverhead={per_step_ns}",
        f"--vcCredits={defaults['vc_credits']}",
        f"--syncMemLatencyNs={defaults['sync_mem_latency_ns']}",
        f"--asyncMemLatencyNs={defaults['async_mem_latency_ns']}",
        f"--forceProtocol={force_protocol}",
    ]
    if defaults["llr_enabled"]:
        args.append("--llrEnabled=1")
    if topology == "2dfullmesh":
        args.extend([f"--rackRows={rack_rows}", f"--rackCols={rack_cols}"])
    elif topology == "2dfullmeshclos":
        args.extend([
            f"--rackRows={rack_rows}",
            f"--rackCols={rack_cols}",
            f"--numRacks={num_racks}",
            f"--numSpineSwitchesUb={num_spine_switches}",
        ])
    args.extend(extra_args)
    return " ".join(args)


def run_one(root: Path,
            defaults: dict,
            collective: str,
            data_size: int,
            topology: str,
            algorithm: str,
            bandwidth_gbps: int,
            latency_ns: int,
            startup_ns: int,
            per_step_ns: int,
            rack_rows: int,
            rack_cols: int,
            num_racks: int,
            num_spine_switches: int,
            force_protocol: int,
            extra_args: Iterable[str],
            timeout: int,
            refs: Dict[Tuple[str, int], float]) -> RunResult:
    program = build_program(defaults,
                            collective,
                            data_size,
                            topology,
                            algorithm,
                            bandwidth_gbps,
                            latency_ns,
                            startup_ns,
                            per_step_ns,
                            rack_rows,
                            rack_cols,
                            num_racks,
                            num_spine_switches,
                            force_protocol,
                            extra_args)
    try:
        proc = subprocess.run(
            ["./ns3", "run", program],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        return RunResult(
            collective=collective,
            data_size=data_size,
            status="timeout",
            sim_time_us=math.nan,
            real_time_us=refs.get((collective, data_size)),
            error_pct=None,
            topology=topology,
            algorithm=algorithm,
            num_gpus=rack_rows * rack_cols * (num_racks if topology == "2dfullmeshclos" else 1),
            bandwidth_gbps=bandwidth_gbps,
            latency_ns=latency_ns,
            startup_ns=startup_ns,
            per_step_ns=per_step_ns,
            force_protocol=force_protocol,
            stdout_tail=str(exc),
        )

    parsed = parse_result(proc.stdout)
    status = parsed.get("status", "failed" if proc.returncode else "unknown")
    if proc.returncode != 0:
        status = "failed"
    try:
        sim_time_us = float(parsed.get("simTimeUs", "nan"))
    except ValueError:
        sim_time_us = math.nan
    real_time_us = refs.get((collective, data_size))
    error_pct = None
    if real_time_us and status == "complete" and math.isfinite(sim_time_us):
        error_pct = abs(sim_time_us - real_time_us) / real_time_us * 100.0
    stdout_tail = (proc.stderr + "\n" + proc.stdout)[-1000:]
    return RunResult(
        collective=collective,
        data_size=data_size,
        status=status,
        sim_time_us=sim_time_us,
        real_time_us=real_time_us,
        error_pct=error_pct,
        topology=topology,
        algorithm=algorithm,
        num_gpus=int(parsed.get("numGpus", rack_rows * rack_cols)),
        bandwidth_gbps=int(parsed.get("bandwidthGbps", bandwidth_gbps)),
        latency_ns=int(parsed.get("latencyNs", latency_ns)),
        startup_ns=startup_ns,
        per_step_ns=per_step_ns,
        force_protocol=force_protocol,
        stdout_tail=stdout_tail,
    )


def write_csv(path: Path, rows: List[RunResult]) -> None:
    fields = [
        "collective",
        "data_size_bytes",
        "data_size",
        "status",
        "sim_time_us",
        "real_time_us",
        "error_pct",
        "topology",
        "algorithm",
        "num_gpus",
        "bandwidth_gbps",
        "latency_ns",
        "startup_ns",
        "per_step_ns",
        "force_protocol",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "collective": row.collective,
                "data_size_bytes": row.data_size,
                "data_size": format_size(row.data_size),
                "status": row.status,
                "sim_time_us": row.sim_time_us,
                "real_time_us": row.real_time_us if row.real_time_us is not None else "",
                "error_pct": row.error_pct if row.error_pct is not None else "",
                "topology": row.topology,
                "algorithm": row.algorithm,
                "num_gpus": row.num_gpus,
                "bandwidth_gbps": row.bandwidth_gbps,
                "latency_ns": row.latency_ns,
                "startup_ns": row.startup_ns,
                "per_step_ns": row.per_step_ns,
                "force_protocol": row.force_protocol,
            })


def summarize(rows: List[RunResult]) -> dict:
    complete = [r for r in rows if r.status == "complete" and math.isfinite(r.sim_time_us)]
    errors = [r.error_pct for r in complete if r.error_pct is not None]
    by_collective = {}
    for collective in sorted({r.collective for r in rows}):
        coll_rows = [r for r in rows if r.collective == collective]
        coll_complete = [r for r in coll_rows if r.status == "complete"]
        coll_errors = [r.error_pct for r in coll_rows if r.error_pct is not None]
        by_collective[collective] = {
            "runs": len(coll_rows),
            "complete": len(coll_complete),
            "minLatencyUs": min((r.sim_time_us for r in coll_complete), default=None),
            "maxLatencyUs": max((r.sim_time_us for r in coll_complete), default=None),
            "mapePercent": sum(coll_errors) / len(coll_errors) if coll_errors else None,
        }
    return {
        "runs": len(rows),
        "complete": len(complete),
        "mapePercent": sum(errors) / len(errors) if errors else None,
        "byCollective": by_collective,
    }


def parse_grid(text: Optional[str], default: List[float]) -> List[float]:
    if not text:
        return default
    return [float(x) for x in split_csv(text)]


def score(rows: List[RunResult]) -> float:
    errors = [r.error_pct for r in rows if r.error_pct is not None]
    if not errors:
        return math.inf
    incomplete = sum(1 for r in rows if r.status != "complete")
    return sum(errors) / len(errors) + incomplete * 1000.0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate Huawei UB collective workloads with the ns-3 UB simulator.",
    )
    parser.add_argument("--hardware", default="huawei-ub", help="hardware profile name")
    parser.add_argument("--collectives", default=",".join(DEFAULT_COLLECTIVES),
                        help="comma-separated collectives")
    parser.add_argument("--sizes", default=",".join(DEFAULT_SIZES),
                        help="comma-separated data sizes, e.g. 1KB,1MB,64MB")
    parser.add_argument("--topology", help="override topology")
    parser.add_argument("--algorithm", help="override collective algorithm")
    parser.add_argument("--rack-rows", type=int, help="2D fullmesh rows")
    parser.add_argument("--rack-cols", type=int, help="2D fullmesh columns")
    parser.add_argument("--num-racks", type=int, help="2D fullmesh Clos racks")
    parser.add_argument("--num-spine-switches", type=int, help="2D fullmesh Clos spine switches")
    parser.add_argument("--bandwidth-gbps", type=int, help="override per-link bandwidth")
    parser.add_argument("--latency-ns", type=int, help="override per-link latency")
    parser.add_argument("--startup-ns", type=int, help="override UB message startup")
    parser.add_argument("--per-step-ns", type=int, help="override ring per-step software latency")
    parser.add_argument("--force-protocol", type=int, help="UB transaction id, 2 means MESSAGE")
    parser.add_argument("--reference-csv", type=Path,
                        help="optional CSV with collective,data_size_bytes,latency_us")
    parser.add_argument("--fit", action="store_true",
                        help="grid-search startup and bandwidth scale against reference CSV")
    parser.add_argument("--startup-grid",
                        help="comma-separated startup candidates in ns for --fit")
    parser.add_argument("--bandwidth-scale-grid",
                        help="comma-separated bandwidth scale candidates for --fit")
    parser.add_argument("--per-step-grid",
                        help="comma-separated ring per-step latency candidates in ns for --fit")
    parser.add_argument("--extra-arg", action="append", default=[],
                        help="extra gpu-cluster-sim arg like --ber=1e-12")
    parser.add_argument("--out-dir", type=Path,
                        default=Path("src/gpu-cluster/configs/results/huawei-ub-calibration"))
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()

    root = ns3_root()
    profile = load_hardware(root, args.hardware)
    defaults = hardware_defaults(profile)
    topology = args.topology or defaults["topology"]
    algorithm = args.algorithm or defaults["algorithm"]
    rack_rows = args.rack_rows or defaults["rack_rows"]
    rack_cols = args.rack_cols or defaults["rack_cols"]
    num_racks = args.num_racks or defaults["num_racks"]
    num_spines = args.num_spine_switches or defaults["num_spine_switches"]
    bandwidth = args.bandwidth_gbps or defaults["bandwidth_gbps"]
    latency = args.latency_ns or defaults["latency_ns"]
    startup = args.startup_ns if args.startup_ns is not None else defaults["startup_ns"]
    per_step = args.per_step_ns if args.per_step_ns is not None else defaults["per_step_ns"]
    force_protocol = args.force_protocol if args.force_protocol is not None else defaults["force_protocol"]
    collectives = split_csv(args.collectives)
    sizes = [parse_size(s) for s in split_csv(args.sizes)]
    refs = load_reference(args.reference_csv)

    if args.fit and not refs:
        print("--fit requires --reference-csv", file=sys.stderr)
        return 2

    if not args.skip_build:
        build = subprocess.run(["./ns3", "build"], cwd=root, text=True)
        if build.returncode != 0:
            return build.returncode

    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    def run_sweep(candidate_startup: int,
                  candidate_bandwidth: int,
                  candidate_per_step: int) -> List[RunResult]:
        rows: List[RunResult] = []
        for collective in collectives:
            for data_size in sizes:
                result = run_one(root,
                                 defaults,
                                 collective,
                                 data_size,
                                 topology,
                                 algorithm,
                                 candidate_bandwidth,
                                 latency,
                                 candidate_startup,
                                 candidate_per_step,
                                 rack_rows,
                                 rack_cols,
                                 num_racks,
                                 num_spines,
                                 force_protocol,
                                 args.extra_arg,
                                 args.timeout,
                                 refs)
                rows.append(result)
                ref_text = f" ref={result.real_time_us:.1f}us" if result.real_time_us else ""
                err_text = f" err={result.error_pct:.1f}%" if result.error_pct is not None else ""
                print(f"{collective:14s} {format_size(data_size):>8s} "
                      f"{result.status:>10s} sim={result.sim_time_us:.1f}us{ref_text}{err_text}")
        return rows

    best = None
    if args.fit:
        startup_candidates = [int(x) for x in parse_grid(
            args.startup_grid, [0, 5000, 10000, 20000, 50000, 80000, 100000])]
        bw_scales = parse_grid(args.bandwidth_scale_grid, [0.5, 0.75, 1.0, 1.25, 1.5])
        per_step_candidates = [int(x) for x in parse_grid(
            args.per_step_grid, [per_step])]
        for candidate_startup in startup_candidates:
            for scale in bw_scales:
                for candidate_per_step in per_step_candidates:
                    candidate_bandwidth = max(1, int(round(bandwidth * scale)))
                    rows = run_sweep(candidate_startup, candidate_bandwidth, candidate_per_step)
                    candidate_score = score(rows)
                    if best is None or candidate_score < best[0]:
                        best = (candidate_score,
                                candidate_startup,
                                candidate_bandwidth,
                                candidate_per_step,
                                rows)
        assert best is not None
        _, startup, bandwidth, per_step, rows = best
    else:
        rows = run_sweep(startup, bandwidth, per_step)

    csv_path = out_dir / "huawei_ub_collective_latency.csv"
    summary_path = out_dir / "huawei_ub_collective_summary.json"
    write_csv(csv_path, rows)
    summary = summarize(rows)
    summary.update({
        "hardware": args.hardware,
        "topology": topology,
        "algorithm": algorithm,
        "rackRows": rack_rows,
        "rackCols": rack_cols,
        "numRacks": num_racks,
        "bandwidthGbps": bandwidth,
        "latencyNs": latency,
        "startupNs": startup,
        "perStepNs": per_step,
        "forceProtocol": force_protocol,
        "csv": str(csv_path),
    })
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"CSV: {csv_path}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
