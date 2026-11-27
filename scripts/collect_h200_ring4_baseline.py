#!/usr/bin/env python3
"""R1-T1: Collect H200 4-GPU ring AllReduce baseline data.

Runs ns-3 simulations at 9 data sizes (64KB-256MB) with 4 GPUs,
ring topology, H200 hardware profile, BER=0, no FEC/retry.
Saves to h200_ring4_ar_baseline.json.
"""

import subprocess
import json
import os
from pathlib import Path
import sys

NS3_DIR = Path(__file__).resolve().parents[1]

# H200 hardware profile: 50 GB/s per link, 400 Gbps per link
# Ring with 4 GPUs uses 3 active links per GPU
# Aggregate BW = 3 links × 400 Gbps = 1200 Gbps
# But we use per-link BW (137.5 matches A800 calibration convention)
# Actually, we need to use H200 per-link BW = 400 Gbps for ns-3
# H200 ring startup: LL=15µs, LL128=25µs, SIMPLE=46µs

DATA_SIZES = [
    65536,       # 64KB
    262144,      # 256KB
    1048576,     # 1MB
    4194304,     # 4MB
    16777216,    # 16MB
    67108864,    # 64MB
    134217728,   # 128MB
    268435456,   # 256MB
    1073741824,  # 1GB
]

SEEDS = 3


def run_ns3(dataSize, seed):
    # H200 ring AllReduce: 4 GPUs, ring topology
    # bandwidth = 400 Gbps per link (H200 NVLink4 per-link effective)
    # latency = 400ns (H200 profile)
    # startupLL = 15000ns, startupLL128 = 25000ns, startupSIMPLE = 46000ns
    # llThreshold = 65536 (H200 profile)
    # ll128Threshold = 2097152 (H200 profile)
    args = (
        f"--numGpus=4 --topology=ring --collective=allreduce --algorithm=ring "
        f"--dataSize={dataSize} --bandwidth=400 --latency=400 "
        f"--startupLL=15000 --startupLL128=25000 --startupSIMPLE=46000 "
        f"--llThreshold=65536 --ll128Threshold=2097152 "
        f"--RngRun={seed}"
    )
    cmd = [str(NS3_DIR / "ns3"), "run", f"gpu-cluster-sim {args}"]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                            cwd=NS3_DIR)
    output = result.stdout

    sim_time = None
    completed = False
    for line in output.split("\n"):
        if "RESULT_START" in line:
            completed = True
        if line.startswith("simTimeUs="):
            try:
                val = float(line.split("=")[1].strip())
                if val > 0.0:
                    sim_time = val
            except ValueError:
                pass

    if not completed or sim_time is None:
        return None

    return sim_time


def main():
    output_dir = f"{NS3_DIR}/configs/results/calibration"
    os.makedirs(output_dir, exist_ok=True)

    all_results = []
    total = len(DATA_SIZES) * SEEDS
    count = 0

    for dataSize in DATA_SIZES:
        size_mb = dataSize / (1 << 20)
        times = []
        for seed in range(1, SEEDS + 1):
            count += 1
            print(f"[{count}/{total}] H200 ring4 AllReduce {size_mb}MB seed={seed}")

            try:
                sim_time = run_ns3(dataSize, seed)
            except subprocess.TimeoutExpired:
                print(f"  -> TIMEOUT")
                sim_time = None

            if sim_time is not None:
                print(f"  -> {sim_time:.1f} us")
                times.append(sim_time)
            else:
                print(f"  -> FAILED (collective did not complete)")

            all_results.append({
                "dataSize": dataSize,
                "dataSizeMB": size_mb,
                "numGpus": 4,
                "algorithm": "ring",
                "topology": "ring",
                "bandwidth": 400,
                "latency": 400,
                "startupLL": 15000,
                "ber": 0,
                "seed": seed,
                "simTimeUs": sim_time,
            })

        if times:
            avg = sum(times) / len(times)
            print(f"  Avg: {avg:.1f} us (n={len(times)})")

    # Save results
    out_path = os.path.join(output_dir, "h200_ring4_ar_baseline.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {len(all_results)} results to {out_path}")

    # Check all runs succeeded
    failures = sum(1 for r in all_results if r["simTimeUs"] is None)
    successes = sum(1 for r in all_results if r["simTimeUs"] is not None)
    print(f"Successes: {successes}, Failures: {failures}, Total: {len(all_results)}")

    if failures > 0:
        print("WARNING: Some runs failed! AC1 requires all runs to succeed.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())