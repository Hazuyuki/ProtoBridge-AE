#!/usr/bin/env python3
"""
GPU Cluster Simulator Driver

Config-file driven interface for running ns-3 GPU cluster simulations.
User picks hardware profiles and simulation configs via JSON files,
and this driver handles: load configs → build ns-3 commands → run →
parse output → compute errors → report results.

Usage:
  python3 simulate.py --config a800-ring-allreduce
  python3 simulate.py --hardware a800 --topology ring --collective allreduce --numGpus 4 --dataSizes 1MB,16MB,256MB
  python3 simulate.py --list-hardware
  python3 simulate.py --config a800-ring-allreduce --overrides startupDelayNs=70000
"""

import argparse
import json
import os
import subprocess
import sys
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Dict, List


@dataclass
class HardwareProfile:
    name: str
    vendor: str
    gpu_type: str
    max_gpus_per_node: int = 8
    aggregate_bandwidth_gbps: float = 0
    effective_bandwidth_gbps: float = 0
    nvlink_latency_ns: int = 500
    nvlink_lanes_per_gpu: int = 0
    nvlink_bidirectional: bool = True
    nvswitch_present: bool = False
    nvswitch_voq_depth: int = 10000
    nvswitch_arb_interval_ns: int = 100
    fabric_type: str = "NVLink"
    device_type: str = "GPU"
    topology: str = "ring"
    algorithm: str = "ring"
    protocol_model: str = "ns3::NcclProtocolModel"
    payload_builder: str = "ns3::NcclProtocolPayloadBuilder"
    links_per_gpu: int = 1
    leaf_switches: int = 0
    spine_switches: int = 0
    torus_dim_x: int = 0
    torus_dim_y: int = 0
    torus_dim_z: int = 0
    mesh_rows: int = 0
    mesh_cols: int = 0
    hypercube_dims: int = 0
    fattree_radix_val: int = 0
    rack_rows: int = 8
    rack_cols: int = 8
    num_racks: int = 1
    num_spine_switches_ub: int = 0
    sync_mem_latency_ns: int = 0
    async_mem_latency_ns: int = 0
    llr_enabled: bool = False
    per_step_sw_overhead_ns: int = 0
    startup_ll_ns: int = 65000
    startup_ll128_ns: int = 65000
    startup_simple_ns: int = 65000
    startup_nvls_ns: int = 23000
    startup_simple_ramp_factor: float = 0  # 0 = no ramp, >0 = ramp over [threshold, factor*threshold]
    startup_per_gpu_ns: int = 0
    ll_threshold: int = 8192
    ll128_threshold: int = 2097152
    num_vcs: int = 1
    vc_credits_bytes: int = 104857600
    spray_chunk_size: int = 4096
    num_lanes: int = 1
    ethernet_bandwidth_gbps: float = 100
    ethernet_latency_us: float = 10
    effective_bw_by_gpu_count: Dict = None
    bw_override_by_collective: Dict = None


@dataclass
class SimConfig:
    hardware_profile: str = ""
    topology: str = "ring"
    collective: str = "allreduce"
    algorithm: str = "ring"
    num_gpus: int = 4
    data_sizes: List[int] = field(default_factory=list)
    links_per_gpu: Optional[int] = None
    fattree_radix: Optional[int] = None
    leaf_switches: Optional[int] = None
    spine_switches: Optional[int] = None
    torus_dim_x: Optional[int] = None
    torus_dim_y: Optional[int] = None
    torus_dim_z: Optional[int] = None
    mesh_rows: Optional[int] = None
    mesh_cols: Optional[int] = None
    hypercube_dims: Optional[int] = None
    segment_size: Optional[int] = None
    reference_data: Optional[str] = None
    overrides: Dict = field(default_factory=dict)


@dataclass
class ReferenceData:
    hardware: str = ""
    collective: str = ""
    num_gpus: int = 0
    topology: str = ""
    source: str = ""
    measurements: Dict[int, float] = field(default_factory=dict)


@dataclass
class SimResult:
    data_size: int = 0
    sim_time_us: float = 0.0
    real_time_us: Optional[float] = None
    error_pct: Optional[float] = None


def load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def parse_hardware_profile(data: dict) -> HardwareProfile:
    nvlink = data.get("nvlink", {})
    nvswitch = data.get("nvswitch", {})
    roce = data.get("roce", {})
    ici = data.get("ici", {})
    hccs = data.get("hccs", {})
    infinity_fabric = data.get("infinityFabric", {})
    ub = data.get("ub", {})
    metaxlink = data.get("metaxlink", {})
    mem_semantic = data.get("memorySemantic", {})
    startup = data.get("startupDelay", {})
    credits = data.get("credits", {})
    ethernet = data.get("ethernet", {})

    # Determine per-link bandwidth from vendor-specific section
    vendor_section = roce or ici or hccs or infinity_fabric or ub or metaxlink or nvlink
    # Try vendor-specific field names in priority order
    per_link_gb = (
        vendor_section.get("perLinkEffectiveBandwidthGBps") or
        vendor_section.get("perLinkBandwidthGBps") or
        vendor_section.get("perNicEffectiveBandwidthGBps") or
        nvlink.get("perLinkEffectiveBandwidthGBps") or
        nvlink.get("effectiveBandwidthGBps") or
        (nvlink.get("aggregateBandwidthGBps", 200) / 2)
    )
    per_link_eff_gbps = per_link_gb * 8

    # Per-GPU-count effective bandwidth overrides (calibrated values)
    bw_by_gpu_count = vendor_section.get("perLinkEffectiveBandwidthByGpuCount", None)
    bw_override_by_collective = vendor_section.get("bwOverrideByCollective", None)

    # Determine latency from vendor section
    latency_ns = vendor_section.get("latencyNs", nvlink.get("latencyNs", 500))

    # Determine links per GPU from vendor section
    links_per_gpu = vendor_section.get("linksPerGpu",
                    vendor_section.get("scaleUpNics",
                    vendor_section.get("linksPerChip",
                    nvlink.get("lanesPerGpu", 1))))

    # Determine links per dimension for torus
    links_per_dim = vendor_section.get("linksPerDim", 1)

    # Parse topology-specific dimensions
    torus_dims = data.get("torusDims", [0, 0, 0])
    if isinstance(torus_dims, list) and len(torus_dims) >= 3:
        torus_x, torus_y, torus_z = torus_dims[0], torus_dims[1], torus_dims[2]
    else:
        torus_x, torus_y, torus_z = 0, 0, 0

    p = HardwareProfile(
        name=data["name"],
        vendor=data.get("vendor", "NVIDIA"),
        gpu_type=data.get("gpuType", ""),
        max_gpus_per_node=data.get("maxGpusPerNode", 8),
        effective_bandwidth_gbps=per_link_eff_gbps,
        nvlink_latency_ns=latency_ns,
        links_per_gpu=links_per_gpu,
        fabric_type=data.get("fabricType", "NVLink"),
        device_type=data.get("deviceType", "GPU"),
        topology=data.get("topology", "ring"),
        algorithm=data.get("algorithm", "ring"),
        protocol_model=data.get("protocolModel", "ns3::NcclProtocolModel"),
        payload_builder=data.get("payloadBuilder", "ns3::NcclProtocolPayloadBuilder"),
        leaf_switches=data.get("leafSwitches", nvswitch.get("numLeafSwitches", 0)),
        spine_switches=data.get("spineSwitches", nvswitch.get("numSpineSwitches", 0)),
        torus_dim_x=torus_x,
        torus_dim_y=torus_y,
        torus_dim_z=torus_z,
        mesh_rows=data.get("meshRows", 0),
        mesh_cols=data.get("meshCols", 0),
        hypercube_dims=data.get("hypercubeDims", 0),
        fattree_radix_val=data.get("fattreeRadix", 0),
        rack_rows=data.get("topologyParams", {}).get("rackRows", 8),
        rack_cols=data.get("topologyParams", {}).get("rackCols", 8),
        num_racks=data.get("topologyParams", {}).get("numRacks", 1),
        num_spine_switches_ub=data.get("topologyParams", {}).get("numSpineSwitches", 0),
        sync_mem_latency_ns=mem_semantic.get("syncMemLatencyNs", 0),
        async_mem_latency_ns=mem_semantic.get("asyncMemLatencyNs", 0),
        llr_enabled=ub.get("llrEnabled", False),
        per_step_sw_overhead_ns=data.get("perStepSwOverheadNs", 0),
        nvswitch_present=nvswitch.get("present", False),
        nvswitch_voq_depth=nvswitch.get("voqDepth", 10000),
        nvswitch_arb_interval_ns=nvswitch.get("arbitrationIntervalNs", 100),
        startup_ll_ns=startup.get("llNs", startup.get("smallNs", 65000)),
        startup_ll128_ns=startup.get("ll128Ns", startup.get("smallNs", 65000)),
        startup_simple_ns=startup.get("simpleNs", startup.get("largeNs", 65000)),
        startup_nvls_ns=startup.get("nvlsNs", 23000),
        startup_simple_ramp_factor=startup.get("simpleStartupRampFactor", 0),
        startup_per_gpu_ns=startup.get("perGpuNs", 0),
        ll_threshold=startup.get("llThreshold", 8192),
        ll128_threshold=startup.get("ll128Threshold", 2097152),
        num_vcs=credits.get("numVcs", 1),
        vc_credits_bytes=credits.get("vcCreditsBytes", 104857600),
        spray_chunk_size=data.get("sprayChunkSize", 4096),
        num_lanes=data.get("numLanes", 1),
        ethernet_bandwidth_gbps=ethernet.get("bandwidthGbps", 100),
        ethernet_latency_us=ethernet.get("latencyUs", 10),
        effective_bw_by_gpu_count=bw_by_gpu_count,
        bw_override_by_collective=bw_override_by_collective,
    )
    return p


def parse_sim_config(data: dict) -> SimConfig:
    return SimConfig(
        hardware_profile=data["hardwareProfile"],
        topology=data.get("topology", "ring"),
        collective=data.get("collective", "allreduce"),
        num_gpus=data.get("numGpus", 4),
        data_sizes=data.get("dataSizes", []),
        links_per_gpu=data.get("linksPerGpu"),
        fattree_radix=data.get("fattreeRadix"),
        leaf_switches=data.get("leafSwitches"),
        spine_switches=data.get("spineSwitches"),
        torus_dim_x=data.get("torusDimX"),
        torus_dim_y=data.get("torusDimY"),
        torus_dim_z=data.get("torusDimZ"),
        mesh_rows=data.get("meshRows"),
        mesh_cols=data.get("meshCols"),
        hypercube_dims=data.get("hypercubeDims"),
        segment_size=data.get("segmentSize"),
        reference_data=data.get("referenceData"),
        overrides=data.get("overrides", {}),
    )


def parse_reference_data(data: dict) -> ReferenceData:
    measurements = {}
    for k, v in data.get("measurements", {}).items():
        measurements[int(k)] = float(v)
    return ReferenceData(
        hardware=data.get("hardware", ""),
        collective=data.get("collective", ""),
        num_gpus=data.get("numGpus", 0),
        topology=data.get("topology", ""),
        source=data.get("source", ""),
        measurements=measurements,
    )


def parse_data_size_str(s: str) -> int:
    """Parse data size string like '1MB', '64KB', '256MB' or plain integer."""
    s = s.strip()
    multipliers = {"KB": 1024, "MB": 1024**2, "GB": 1024**3}
    for suffix, mult in multipliers.items():
        if s.upper().endswith(suffix):
            return int(float(s[:-len(suffix)]) * mult)
    return int(s)


def compute_per_link_bandwidth(profile: HardwareProfile, config: SimConfig) -> int:
    """Compute per-link bandwidth in Gbps from profile, with per-GPU-count override.
    For fullmesh algorithm on fullmesh topology, divide aggregate per-GPU bw by (N-1).
    For NVLS/CollNet on switched topology, use full aggregate bw (no division).
    Also checks per-(numGpus,collective) bandwidth overrides."""
    # Check per-(numGpus,collective) override first
    aggregate_gb = 0
    if profile.bw_override_by_collective:
        key = f"{config.num_gpus}-{config.collective}"
        if key in profile.bw_override_by_collective:
            aggregate_gb = profile.bw_override_by_collective[key]

    if aggregate_gb == 0 and profile.effective_bw_by_gpu_count:
        key = str(config.num_gpus)
        if key in profile.effective_bw_by_gpu_count:
            aggregate_gb = profile.effective_bw_by_gpu_count[key]
    if aggregate_gb == 0:
        aggregate_gb = profile.effective_bandwidth_gbps / 8

    # For fullmesh algorithm, each GPU has (N-1) links; per-link bw = aggregate / (N-1)
    if config.algorithm == "fullmesh" and config.num_gpus > 1:
        per_link_gb = aggregate_gb / (config.num_gpus - 1)
    # For NVLS/CollNet on switched topology, all links go to switch — use aggregate bw per direction
    elif config.algorithm in ("nvls", "collnetdirect", "collnetchain") and config.topology == "switched":
        per_link_gb = aggregate_gb
    else:
        per_link_gb = aggregate_gb

    return int(per_link_gb * 8)


def build_ns3_command(ns3_dir: Path, profile: HardwareProfile,
                      config: SimConfig, data_size: int,
                      overrides: Dict = {}) -> str:
    """Build ns3 run command from profile + config + specific data size."""
    program = "gpu-cluster-sim"

    bw = overrides.get("bandwidthGbps",
                       compute_per_link_bandwidth(profile, config))
    latency = overrides.get("latencyNs", profile.nvlink_latency_ns)
    startup_ll = overrides.get("startupLLNs", profile.startup_ll_ns)
    startup_ll128 = overrides.get("startupLL128Ns", profile.startup_ll128_ns)
    startup_simple = overrides.get("startupSIMPLENs", profile.startup_simple_ns)
    startup_nvls = overrides.get("startupNVLSNs", profile.startup_nvls_ns)
    startup_per_gpu = overrides.get("startupPerGpuNs", profile.startup_per_gpu_ns)
    ll_threshold = overrides.get("llThreshold", profile.ll_threshold)
    ll128_threshold = overrides.get("ll128Threshold", profile.ll128_threshold)

    # SIMPLE startup ramp: gradually increase from LL128 to full SIMPLE startup
    # over [threshold, ramp_factor * threshold] range to avoid hard boundary spike
    ramp_factor = profile.startup_simple_ramp_factor
    if ramp_factor > 0 and data_size > ll128_threshold * config.num_gpus:
        threshold = ll128_threshold * config.num_gpus
        ramp_end = ramp_factor * threshold
        if data_size < ramp_end:
            ramp = (data_size - threshold) / (ramp_end - threshold)
            ramp = max(0.0, min(1.0, ramp))
            startup_simple = int(profile.startup_ll128_ns + (startup_simple - profile.startup_ll128_ns) * ramp)
    credits = overrides.get("vcCreditsBytes", profile.vc_credits_bytes)
    spray = overrides.get("sprayChunkSize", profile.spray_chunk_size)

    args = [
        f"--topology={config.topology}",
        f"--collective={config.collective}",
        f"--algorithm={config.algorithm}",
        f"--protocolModel={profile.protocol_model}",
        f"--fabricType={profile.fabric_type}",
        f"--deviceType={profile.device_type}",
        f"--numGpus={config.num_gpus}",
        f"--dataSize={data_size}",
        f"--bandwidth={bw}",
        f"--latency={latency}",
        f"--startupLL={startup_ll}",
        f"--startupLL128={startup_ll128}",
        f"--startupSIMPLE={startup_simple}",
        f"--startupNVLS={startup_nvls}",
        f"--startupPerGpuNs={startup_per_gpu}",
        f"--llThreshold={ll_threshold}",
        f"--ll128Threshold={ll128_threshold}",
        f"--vcCredits={credits}",
    ]

    if config.segment_size:
        args.append(f"--segmentSize={config.segment_size}")

    if config.collective in ("broadcast", "reduce"):
        root_rank = overrides.get("rootRank", getattr(config, 'root_rank', 0))
        args.append(f"--rootRank={root_rank}")

    # Per-step software overhead for AllReduce
    per_step_delay = overrides.get("perStepSwOverheadNs", profile.per_step_sw_overhead_ns)
    if per_step_delay > 0:
        args.append(f"--perStepSwOverhead={per_step_delay}")

    if config.topology == "switched":
        links = config.links_per_gpu or profile.links_per_gpu
        args.append(f"--linksPerGpu={links}")
        args.append(f"--sprayChunkSize={spray}")
        args.append(f"--switchVoqDepth={profile.nvswitch_voq_depth}")
        args.append(f"--switchArbInterval={profile.nvswitch_arb_interval_ns}")
        # SHARP/NVLS aggregation delay
        if config.algorithm in ("sharp", "nvls"):
            sharp_delay = overrides.get("sharpAggregationDelayNs", 500)
            args.append(f"--sharpAggregationDelay={sharp_delay}")

    if config.topology == "fattree":
        radix = config.fattree_radix or profile.fattree_radix_val or max(config.num_gpus // 2, 2)
        args.append(f"--fattreeRadix={radix}")

    if config.topology == "leafspine":
        leaf = overrides.get("leafSwitches", profile.leaf_switches)
        spine = overrides.get("spineSwitches", profile.spine_switches)
        if leaf: args.append(f"--leafSwitches={leaf}")
        if spine: args.append(f"--spineSwitches={spine}")
        links = config.links_per_gpu or profile.links_per_gpu
        args.append(f"--linksPerGpu={links}")
        args.append(f"--sprayChunkSize={spray}")

    if config.topology == "torus":
        x = overrides.get("torusDimX", profile.torus_dim_x)
        y = overrides.get("torusDimY", profile.torus_dim_y)
        z = overrides.get("torusDimZ", profile.torus_dim_z)
        if x: args.append(f"--torusDimX={x}")
        if y: args.append(f"--torusDimY={y}")
        if z: args.append(f"--torusDimZ={z}")

    if config.topology == "mesh":
        rows = overrides.get("meshRows", profile.mesh_rows)
        cols = overrides.get("meshCols", profile.mesh_cols)
        if rows: args.append(f"--meshRows={rows}")
        if cols: args.append(f"--meshCols={cols}")

    if config.topology == "hypercube":
        dims = overrides.get("hypercubeDims", profile.hypercube_dims)
        if dims: args.append(f"--hypercubeDims={dims}")

    if config.topology == "2dfullmesh":
        rows = overrides.get("rackRows", profile.rack_rows)
        cols = overrides.get("rackCols", profile.rack_cols)
        args.append(f"--rackRows={rows}")
        args.append(f"--rackCols={cols}")

    if config.topology == "2dfullmeshclos":
        rows = overrides.get("rackRows", profile.rack_rows)
        cols = overrides.get("rackCols", profile.rack_cols)
        racks = overrides.get("numRacks", profile.num_racks)
        spines = overrides.get("numSpineSwitchesUb", profile.num_spine_switches_ub)
        args.append(f"--rackRows={rows}")
        args.append(f"--rackCols={cols}")
        args.append(f"--numRacks={racks}")
        args.append(f"--numSpineSwitchesUb={spines}")

    # UB-specific params
    if profile.sync_mem_latency_ns > 0:
        args.append(f"--syncMemLatencyNs={profile.sync_mem_latency_ns}")
    if profile.async_mem_latency_ns > 0:
        args.append(f"--asyncMemLatencyNs={profile.async_mem_latency_ns}")
    if profile.llr_enabled:
        args.append("--llrEnabled=1")

    # Sub-device spraying (multi-lane NVLink)
    if profile.num_lanes > 1:
        args.append(f"--numLanes={profile.num_lanes}")

    args_str = " ".join(args)
    return f"{ns3_dir}/ns3 run '{program}' -- {args_str}"


def run_command(cmd: str, timeout: int = 120) -> subprocess.CompletedProcess:
    """Run a shell command and return stdout/stderr."""
    result = subprocess.run(
        cmd, shell=True, capture_output=True, text=True, timeout=timeout
    )
    return result


def parse_sim_output(stdout: str) -> Optional[float]:
    """Parse RESULT_START/RESULT_END block from ns-3 output, return simTimeUs."""
    match = re.search(r"RESULT_START\n.*?simTimeUs=(\d+\.?\d*)\n.*?RESULT_END", stdout, re.DOTALL)
    if match:
        return float(match.group(1))
    return None


def format_size(bytes_size: int) -> str:
    """Format bytes as human-readable size string."""
    if bytes_size >= 1024**3:
        return f"{bytes_size / 1024**3:.0f}GB"
    elif bytes_size >= 1024**2:
        return f"{bytes_size / 1024**2:.0f}MB"
    elif bytes_size >= 1024:
        return f"{bytes_size / 1024:.0f}KB"
    return f"{bytes_size}B"


def print_results_table(results: List[SimResult], profile: HardwareProfile,
                        config: SimConfig):
    """Print formatted results table."""
    print(f"\n{'='*70}")
    print(f"GPU Cluster Simulation Results")
    print(f"{'='*70}")
    print(f"Hardware: {profile.gpu_type} ({profile.vendor})")
    print(f"Topology: {config.topology} | Collective: {config.collective} | GPUs: {config.num_gpus}")
    print(f"{'='*70}")

    header = f"{'Size':>10} | {'Sim (µs)':>10} | {'Real (µs)':>10} | {'Error':>8}"
    print(header)
    print("-" * len(header))

    total_error = 0
    count_with_ref = 0

    for r in results:
        size_str = format_size(r.data_size)
        sim_str = f"{r.sim_time_us:.1f}"
        real_str = f"{r.real_time_us:.1f}" if r.real_time_us else "N/A"
        error_str = f"{r.error_pct:.1f}%" if r.error_pct else "N/A"

        print(f"{size_str:>10} | {sim_str:>10} | {real_str:>10} | {error_str:>8}")

        if r.error_pct is not None:
            total_error += r.error_pct
            count_with_ref += 1

    if count_with_ref > 0:
        avg_error = total_error / count_with_ref
        print(f"{'='*70}")
        print(f"Average Error: {avg_error:.1f}% ({count_with_ref} sizes with reference data)")
        print(f"{'='*70}")
    else:
        print(f"{'='*70}")
        print(f"(No reference data available for error comparison)")
        print(f"{'='*70}")


def save_results_json(results: List[SimResult], profile: HardwareProfile,
                      config: SimConfig, ref_data: Optional[ReferenceData],
                      output_path: Path):
    """Save results to JSON file."""
    output = {
        "hardware": profile.name,
        "gpuType": profile.gpu_type,
        "topology": config.topology,
        "collective": config.collective,
        "numGpus": config.num_gpus,
        "bandwidthGbps": compute_per_link_bandwidth(profile, config),
        "results": [],
    }

    for r in results:
        entry = {
            "dataSize": r.data_size,
            "dataSizeFormatted": format_size(r.data_size),
            "simTimeUs": r.sim_time_us,
        }
        if r.real_time_us is not None:
            entry["realTimeUs"] = r.real_time_us
        if r.error_pct is not None:
            entry["errorPercent"] = r.error_pct
        output["results"].append(entry)

    avg_errors = [r.error_pct for r in results if r.error_pct is not None]
    if avg_errors:
        output["averageErrorPercent"] = sum(avg_errors) / len(avg_errors)

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved to: {output_path}")


def get_configs_dir() -> Path:
    """Find the configs directory."""
    # Relative to this script's location
    script_dir = Path(__file__).parent
    # script is in src/gpu-cluster/tools/simulate.py
    configs_dir = script_dir.parent / "configs"
    if configs_dir.exists():
        return configs_dir
    # Fallback: try from ns-3 root
    ns3_root = script_dir.parent.parent.parent
    configs_dir = ns3_root / "src" / "gpu-cluster" / "configs"
    if configs_dir.exists():
        return configs_dir
    return configs_dir


def get_ns3_dir() -> Path:
    """Find the ns-3 root directory."""
    script_dir = Path(__file__).parent
    # script is in src/gpu-cluster/tools/
    return script_dir.parent.parent.parent


def main():
    parser = argparse.ArgumentParser(
        description="GPU Cluster Simulator - Config-file driven interface",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 simulate.py --config a800-ring-allreduce
  python3 simulate.py --hardware a800 --topology ring --collective allreduce --numGpus 4 --dataSizes 1MB,16MB,256MB
  python3 simulate.py --list-hardware
  python3 simulate.py --config a800-ring-allreduce --overrides startupDelayNs=70000
        """,
    )
    parser.add_argument("--config", help="Simulation config name (from configs/simulations/)")
    parser.add_argument("--hardware", help="Hardware profile name (from configs/hardware/)")
    parser.add_argument("--topology", choices=["ring", "fullmesh", "switched", "fattree", "leafspine", "torus", "mesh", "hypercube", "2dfullmesh", "2dfullmeshclos"])
    parser.add_argument("--collective", choices=["allreduce", "alltoall", "allgather", "reducescatter", "broadcast", "reduce"], default="allreduce")
    parser.add_argument("--algorithm", choices=["ring", "sharp", "nvls", "tree", "fullmesh", "collnetdirect", "collnetchain"], default=None, help="AllReduce algorithm")
    parser.add_argument("--numGpus", type=int)
    parser.add_argument("--dataSizes", help="Data sizes to sweep, e.g. '64KB,1MB,16MB,256MB'")
    parser.add_argument("--linksPerGpu", type=int, help="Links per GPU to switch")
    parser.add_argument("--rootRank", type=int, default=0, help="Root rank for broadcast/reduce")
    parser.add_argument("--referenceData", help="Reference data name for error comparison")
    parser.add_argument("--overrides", nargs="*", help="Override params, e.g. 'startupDelayNs=70000 latencyNs=800'")
    parser.add_argument("--output", help="Output JSON file path")
    parser.add_argument("--list-hardware", action="store_true", help="List available hardware profiles")
    parser.add_argument("--list-simulations", action="store_true", help="List available simulation configs")
    parser.add_argument("--ns3-dir", help="ns-3 root directory (auto-detected)")
    parser.add_argument("--skip-build", action="store_true", help="Skip ns-3 build check")
    parser.add_argument("--timeout", type=int, default=120, help="Timeout per simulation run in seconds")
    parser.add_argument("--verbose", action="store_true", help="Print ns-3 output")

    args = parser.parse_args()

    configs_dir = get_configs_dir()
    ns3_dir = Path(args.ns3_dir) if args.ns3_dir else get_ns3_dir()

    # List modes
    if args.list_hardware:
        hw_dir = configs_dir / "hardware"
        if hw_dir.exists():
            for f in sorted(hw_dir.glob("*.json")):
                data = load_json(f)
                print(f"  {data['name']}: {data.get('gpuType', '')} ({data.get('vendor', '')})")
        else:
            print("No hardware profiles found")
        return

    if args.list_simulations:
        sim_dir = configs_dir / "simulations"
        if sim_dir.exists():
            for f in sorted(sim_dir.glob("*.json")):
                data = load_json(f)
                print(f"  {f.stem}: {data.get('topology', '')} {data.get('collective', '')} "
                      f"{data.get('numGpus', '')} GPUs ({data['hardwareProfile']})")
        else:
            print("No simulation configs found")
        return

    # Load configuration
    overrides = {}
    if args.overrides:
        for ov in args.overrides:
            # Handle both "key=val key=val" and "key=val" formats
            for part in ov.split():
                key, val = part.split("=", 1)
                try:
                    overrides[key] = int(val)
                except ValueError:
                    try:
                        overrides[key] = float(val)
                    except ValueError:
                        overrides[key] = val

    if args.config:
        sim_config_path = configs_dir / "simulations" / f"{args.config}.json"
        if not sim_config_path.exists():
            print(f"Error: Simulation config '{args.config}' not found at {sim_config_path}")
            sys.exit(1)
        sim_data = load_json(sim_config_path)
        sim_config = parse_sim_config(sim_data)
        # Merge CLI overrides
        sim_config.overrides.update(overrides)
    elif args.hardware:
        data_sizes = []
        if args.dataSizes:
            data_sizes = [parse_data_size_str(s) for s in args.dataSizes.split(",")]

        # Load hardware profile first to get default topology
        hw_path = configs_dir / "hardware" / f"{args.hardware}.json"
        if not hw_path.exists():
            print(f"Error: Hardware profile '{args.hardware}' not found at {hw_path}")
            sys.exit(1)
        hw_data = load_json(hw_path)
        default_topo = hw_data.get("topology", "ring")
        default_algo = hw_data.get("algorithm", "ring")

        sim_config = SimConfig(
            hardware_profile=args.hardware,
            topology=args.topology or default_topo,
            collective=args.collective or "allreduce",
            algorithm=args.algorithm or default_algo,
            num_gpus=args.numGpus or hw_data.get("maxGpusPerNode", 4),
            data_sizes=data_sizes,
            links_per_gpu=args.linksPerGpu,
            reference_data=args.referenceData,
            overrides=overrides,
        )
    else:
        parser.print_help()
        sys.exit(1)

    # Load hardware profile
    hw_path = configs_dir / "hardware" / f"{sim_config.hardware_profile}.json"
    if not hw_path.exists():
        print(f"Error: Hardware profile '{sim_config.hardware_profile}' not found at {hw_path}")
        sys.exit(1)
    profile = parse_hardware_profile(load_json(hw_path))

    # Load reference data
    ref_data = None
    if sim_config.reference_data:
        ref_path = configs_dir / "reference" / f"{sim_config.reference_data}.json"
        if ref_path.exists():
            ref_data = parse_reference_data(load_json(ref_path))
        else:
            print(f"Warning: Reference data '{sim_config.reference_data}' not found")

    # Check ns-3 build
    if not args.skip_build:
        print("Checking ns-3 build...")
        build_result = run_command(f"cd {ns3_dir} && ./ns3 build", timeout=300)
        if build_result.returncode != 0:
            print(f"Build failed: {build_result.stderr[-500:]}")
            sys.exit(1)
        print("Build OK")

    # Run simulations
    results: List[SimResult] = []
    all_overrides = {**sim_config.overrides, **overrides}

    for data_size in sim_config.data_sizes:
        cmd = build_ns3_command(ns3_dir, profile, sim_config, data_size, all_overrides)
        print(f"Running: dataSize={format_size(data_size)} ...")

        try:
            result = run_command(f"cd {ns3_dir} && {cmd}", timeout=args.timeout)
        except subprocess.TimeoutExpired:
            print(f"  TIMEOUT after {args.timeout}s")
            results.append(SimResult(data_size=data_size, sim_time_us=0.0))
            continue

        if result.returncode != 0:
            print(f"  FAILED: {result.stderr[-200:]}")
            results.append(SimResult(data_size=data_size, sim_time_us=0.0))
            continue

        if args.verbose:
            print(result.stdout)

        sim_time = parse_sim_output(result.stdout)
        if sim_time is None:
            print(f"  No RESULT block found in output")
            results.append(SimResult(data_size=data_size, sim_time_us=0.0))
            continue

        real_time = None
        if ref_data and data_size in ref_data.measurements:
            real_time = ref_data.measurements[data_size]

        error_pct = None
        if real_time is not None and real_time > 0:
            error_pct = abs(sim_time - real_time) / real_time * 100

        results.append(SimResult(
            data_size=data_size,
            sim_time_us=sim_time,
            real_time_us=real_time,
            error_pct=error_pct,
        ))

        error_str = f" error={error_pct:.1f}%" if error_pct else ""
        real_str = f" real={real_time:.1f}µs" if real_time else ""
        print(f"  sim={sim_time:.1f}µs{real_str}{error_str}")

    # Report
    print_results_table(results, profile, sim_config)

    # Save results
    output_path = Path(args.output) if args.output else (
        configs_dir / "results" / f"{sim_config.hardware_profile}-{sim_config.topology}-{sim_config.collective}-{sim_config.num_gpus}gpu-results.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_results_json(results, profile, sim_config, ref_data, output_path)


if __name__ == "__main__":
    main()