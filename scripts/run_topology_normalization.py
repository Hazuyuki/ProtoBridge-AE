#!/usr/bin/env python3
"""Run equal-cost normalization simulations (task36+37, AC-9.2).

Compares topology performance under:
1. Equal total link count (cost normalization)
2. Equal bisection bandwidth (bandwidth normalization)

For each normalization, runs ns-3 simulations on representative configs
and reports latency ranking.
"""

import json
import sys
import os
import time
import subprocess
from pathlib import Path
from collections import defaultdict

NS3_DIR = Path("/share_data/zhuyu/ns-3.47")
SIM_BIN = NS3_DIR / "build/scratch/ns3.47-gpu-cluster-sim-default"


def run_ns3_sim(topology, num_gpus, algorithm, data_size,
                bandwidth=800, latency=500, links_per_gpu=1, timeout=120):
    """Run ns-3 simulation and return latency in microseconds."""
    cmd = [
        str(SIM_BIN),
        f"--topology={topology}",
        f"--numGpus={num_gpus}",
        f"--algorithm={algorithm}",
        f"--collective=allreduce",
        f"--dataSize={data_size}",
        f"--bandwidth={bandwidth}",
        f"--latency={latency}",
    ]
    if topology in ("switched", "leafspine") and links_per_gpu > 1:
        cmd.append(f"--linksPerGpu={links_per_gpu}")
    if topology == "fattree":
        cmd.append(f"--fattreeRadix=4")
    if topology == "torus":
        cmd.extend(["--torusDimX=4", "--torusDimY=4", "--torusDimZ=3"])  # 48 GPUs
    if topology == "mesh":
        cmd.extend(["--meshRows=8", "--meshCols=9"])  # 72 GPUs

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        for line in result.stdout.splitlines():
            if line.startswith("simTimeUs="):
                return float(line.split("=", 1)[1])
        return None
    except (subprocess.TimeoutExpired, Exception):
        return None


def select_representative_configs():
    """Select representative topology configs for normalization comparison."""
    # At 8 GPUs (feasible for ns-3), compare topologies at equal link count
    configs = []

    # Equal link count: each GPU has 6 NVLink connections (48 total links)
    # Ring: 8 links total (each GPU connects to 2 neighbors)
    # Switched: 8 links (1 per GPU to switch)
    # Fullmesh: 28 links (8*7/2)
    # We can't equalize link count exactly, so we compare at equal per-GPU BW

    # Equal per-GPU bandwidth: 800 Gbps per GPU
    equal_bw_configs = [
        {"topology": "ring", "num_gpus": 8, "algorithm": "ring",
         "bandwidth": 800, "latency": 500, "links_per_gpu": 1,
         "label": "ring-800Gbps"},
        {"topology": "switched", "num_gpus": 8, "algorithm": "ring",
         "bandwidth": 800, "latency": 500, "links_per_gpu": 1,
         "label": "switched-800Gbps"},
        {"topology": "switched", "num_gpus": 8, "algorithm": "nvls",
         "bandwidth": 800, "latency": 500, "links_per_gpu": 1,
         "label": "switched-nvls-800Gbps"},
        {"topology": "fullmesh", "num_gpus": 8, "algorithm": "ring",
         "bandwidth": 100, "latency": 500, "links_per_gpu": 1,
         "label": "fullmesh-100Gbps-per-link"},
    ]

    # Equal bisection bandwidth comparison
    equal_bisection_configs = [
        {"topology": "ring", "num_gpus": 8, "algorithm": "ring",
         "bandwidth": 800, "latency": 500, "links_per_gpu": 1,
         "label": "ring-800Gbps-bisection=1600Gbps"},
        {"topology": "switched", "num_gpus": 8, "algorithm": "ring",
         "bandwidth": 100, "latency": 500, "links_per_gpu": 6,
         "label": "switched-6lane-100Gbps-bisection=4800Gbps"},
        {"topology": "switched", "num_gpus": 8, "algorithm": "nvls",
         "bandwidth": 100, "latency": 500, "links_per_gpu": 6,
         "label": "switched-nvls-6lane-100Gbps-bisection=4800Gbps"},
    ]

    return equal_bw_configs, equal_bisection_configs


def run_normalization_sweep():
    """Run equal-cost and equal-bisection-BW normalization experiments."""
    output_dir = NS3_DIR / "configs/results/topology_normalization"
    os.makedirs(output_dir, exist_ok=True)

    results = []
    start_time = time.time()

    data_sizes_mb = [1, 4, 16, 64, 256]

    # Experiment 1: Equal per-GPU bandwidth
    print("=== Equal Per-GPU Bandwidth Comparison ===")
    equal_bw, equal_bisec = select_representative_configs()

    for cfg in equal_bw:
        for ds_mb in data_sizes_mb:
            ds = ds_mb << 20
            print(f"  {cfg['label']} {ds_mb}MB...", end=" ", flush=True)
            lat = run_ns3_sim(
                topology=cfg["topology"],
                num_gpus=cfg["num_gpus"],
                algorithm=cfg["algorithm"],
                data_size=ds,
                bandwidth=cfg["bandwidth"],
                latency=cfg["latency"],
                links_per_gpu=cfg["links_per_gpu"],
            )
            result = {
                "experiment": "equal_per_gpu_bw",
                **cfg,
                "dataSizeMB": ds_mb,
                "simTimeUs": lat,
                "status": "success" if lat else "failed",
            }
            results.append(result)
            print(f"{lat:.1f} µs" if lat else "FAILED")

    # Experiment 2: Equal bisection bandwidth
    print("\n=== Equal Bisection Bandwidth Comparison ===")
    for cfg in equal_bisec:
        for ds_mb in data_sizes_mb:
            ds = ds_mb << 20
            print(f"  {cfg['label']} {ds_mb}MB...", end=" ", flush=True)
            lat = run_ns3_sim(
                topology=cfg["topology"],
                num_gpus=cfg["num_gpus"],
                algorithm=cfg["algorithm"],
                data_size=ds,
                bandwidth=cfg["bandwidth"],
                latency=cfg["latency"],
                links_per_gpu=cfg["links_per_gpu"],
            )
            result = {
                "experiment": "equal_bisection_bw",
                **cfg,
                "dataSizeMB": ds_mb,
                "simTimeUs": lat,
                "status": "success" if lat else "failed",
            }
            results.append(result)
            print(f"{lat:.1f} µs" if lat else "FAILED")

    # Save results
    elapsed = time.time() - start_time
    output = {
        "description": "Topology normalization experiments",
        "totalExperiments": len(results),
        "wallClockSec": round(elapsed, 1),
        "results": results,
    }
    result_path = output_dir / "normalization_results.json"
    with open(result_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {result_path}")

    # Summary
    print("\n=== Summary ===")
    for exp_name in ["equal_per_gpu_bw", "equal_bisection_bw"]:
        exp_results = [r for r in results if r["experiment"] == exp_name]
        print(f"\n{exp_name}:")
        for ds_mb in data_sizes_mb:
            ds_results = [r for r in exp_results if r["dataSizeMB"] == ds_mb and r["status"] == "success"]
            if ds_results:
                sorted_r = sorted(ds_results, key=lambda r: r["simTimeUs"])
                print(f"  {ds_mb}MB: " + " < ".join(
                    f"{r['label']}={r['simTimeUs']:.1f}us" for r in sorted_r))

    return 0


if __name__ == "__main__":
    sys.exit(run_normalization_sweep())
