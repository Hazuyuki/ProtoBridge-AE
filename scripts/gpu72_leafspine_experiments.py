#!/usr/bin/env python3
"""
72-GPU leaf-spine topology ns-3 simulations (task33).

Runs hierarchical AllReduce on a 72-GPU (8 GPUs/leaf × 9 leaves) leaf-spine
topology across multiple data sizes. Results are saved to JSON for analysis.
"""

import argparse
import json
import os
import subprocess
import sys
import time

NS3_DIR = "/share_data/zhuyu/ns-3.47"
DATA_SIZES_MB = [1, 4, 16, 64, 256]
LEAF_SWITCHES = 6
SPINE_SWITCHES = 3
GPUS = 72
LINKS_PER_GPU = 18  # Each GPU connects to all leaf switches (nvl72.json)
BANDWIDTH_GBPS = 400.0  # per-link data rate in Gbps (50 GB/s * 8 = 400 Gbps, nvl72.json)
LINK_DATA_RATE_GBPS = 400  # per-link PointToPoint data rate (50 GB/s = 400 Gbps)
LATENCY = 100       # ns per link (nvl72.json)
SEEDS = [1, 2, 3]
COLLECTIVES = ["allreduce"]


def run_ns3(num_gpus, data_size_bytes, collective, algorithm, seed,
            leaf_switches=6, spine_switches=3, links_per_gpu=18,
            bandwidth=400.0, link_data_rate=400, latency=100, timeout=600):
    """Run a single 72-GPU leaf-spine simulation."""
    args = (
        f"--numGpus={num_gpus} --topology=leafspine "
        f"--collective={collective} --algorithm={algorithm} "
        f"--dataSize={data_size_bytes} "
        f"--bandwidth={bandwidth} --linkDataRate={link_data_rate} --latency={latency} "
        f"--leafSwitches={leaf_switches} --spineSwitches={spine_switches} "
        f"--linksPerGpu={links_per_gpu} "
        f"--startupLL=65000 --startupLL128=67000 --startupSIMPLE=95000 "
        f"--llThreshold=8192 --ll128Threshold=524288 "
        f"--vcCredits={104857600} "
        f"--intraNodeAlgorithm=fullmesh "
        f"--RngRun={seed}"
    )
    cmd = f"{NS3_DIR}/ns3 run 'gpu-cluster-sim {args}'"

    result = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                            timeout=timeout, cwd=NS3_DIR)
    output = result.stdout

    sim_time = None
    status = "success" if result.returncode == 0 else "failed"

    for line in output.split("\n"):
        if line.startswith("simTimeUs="):
            try:
                val = float(line.split("=")[1].strip())
                if val > 0.0 and val < 120000000.0:
                    sim_time = val
            except ValueError:
                pass

    if sim_time is None:
        status = "incomplete"

    return {
        "numGpus": num_gpus,
        "dataSizeBytes": data_size_bytes,
        "collective": collective,
        "algorithm": algorithm,
        "leafSwitches": leaf_switches,
        "spineSwitches": spine_switches,
        "linksPerGpu": links_per_gpu,
        "seed": seed,
        "simTimeUs": sim_time,
        "status": status,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="Run only 1 seed per config")
    parser.add_argument("--output-dir", default="configs/results/gpu72_leafspine",
                        help="Output directory for results")
    args = parser.parse_args()

    seeds = [1] if args.quick else SEEDS
    output_dir = os.path.join(NS3_DIR, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    all_results = []
    configs = []
    for size_mb in DATA_SIZES_MB:
        for collective in COLLECTIVES:
            for seed in seeds:
                configs.append((size_mb, collective, seed))

    total = len(configs)
    completed = 0

    print(f"72-GPU Leaf-Spine Simulation (task33)")
    print(f"Configs: {total} runs ({GPUS} GPUs, {LEAF_SWITCHES} leaves, {SPINE_SWITCHES} spines)")
    print()

    for size_mb, collective, seed in configs:
        r = run_ns3(GPUS, size_mb * 1024 * 1024, collective, "hierarchical",
                     seed, LEAF_SWITCHES, SPINE_SWITCHES, LINKS_PER_GPU)
        all_results.append(r)
        completed += 1

        if r["simTimeUs"] is not None:
            print(f"  [{completed}/{total}] {size_mb}MB {collective} seed={seed}: "
                  f"{r['simTimeUs']:.1f}us")
        else:
            print(f"  [{completed}/{total}] {size_mb}MB {collective} seed={seed}: "
                  f"{r['status']}")

    # Save results
    results_path = os.path.join(output_dir, "gpu72_leafspine_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Summary
    by_size = {}
    for r in all_results:
        if r["simTimeUs"] is None:
            continue
        key = r["dataSizeBytes"]
        by_size.setdefault(key, []).append(r["simTimeUs"])

    print("\nSummary (avg ± std):")
    print(f"{'Size':<8} {'Avg(us)':<12} {'Min(us)':<12} {'Max(us)':<12} {'Runs':<6}")
    for size_bytes in sorted(by_size):
        times = by_size[size_bytes]
        avg = sum(times) / len(times)
        mn = min(times)
        mx = max(times)
        size_mb = size_bytes / (1 << 20)
        print(f"{size_mb:<8.0f} {avg:<12.1f} {mn:<12.1f} {mx:<12.1f} {len(times):<6}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
