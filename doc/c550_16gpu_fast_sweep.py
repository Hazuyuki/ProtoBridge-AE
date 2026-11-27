#!/usr/bin/env python3
"""Fast 2-size coarse sweep for C550 16-GPU per-collective calibration.

Sweep interBW and compute delays at 1MB and 64MB only (bandwidth-dominated sizes).
Then validate best params across all sizes.
"""

import subprocess, json, re
import numpy as np

NS3 = "./ns3"
SIZES = [1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216,
         67108864, 268435456, 1073741824]

REF_FILES = {
    "allreduce": "src/gpu-cluster/configs/results/c550-hierarchical-allreduce-16gpu-results.json",
    "allgather": "src/gpu-cluster/configs/results/c550-hierarchical-allgather-16gpu-results.json",
    "reducescatter": "src/gpu-cluster/configs/results/c550-hierarchical-reducescatter-16gpu-results.json",
}

BASE_ARGS = (
    "--numGpus=16 --numNodes=2 --gpusPerNode=8 "
    "--intraNodeTopology=fullmesh --intraNodeAlgorithm=fullmesh "
    "--bandwidth=302 --latency=500 --fabricType=NVLink "
    "--startupLL=5000 --startupLL128=5000 --startupSIMPLE=10000 "
    "--startupPerGpuNs=750 --llThreshold=8192 --ll128Threshold=131072 "
    "--interNodeFabricType=RoCE --interNodeStartup=0 "
    "--vcCredits=104857600"
)

def run_sim(collective, dataSize, interBW, interLat, localCD, interCD):
    cmd = (
        f"{NS3} run 'gpu-cluster-sim {BASE_ARGS} "
        f"--interNodeBandwidth={interBW} --interNodeLatency={interLat} "
        f"--localComputeDelay={localCD} --interNodeComputeDelay={interCD} "
        f"--collective={collective} --algorithm=hierarchical "
        f"--dataSize={dataSize}'"
    )
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    m = re.search(r"simTimeUs=([\d.]+)", r.stdout)
    return float(m.group(1)) if m else None

def load_refs(collective):
    with open(REF_FILES[collective]) as f:
        d = json.load(f)
    return {r["dataSize"]: r["realTimeUs"] for r in d["results"]}

def format_size(sz):
    if sz >= 1073741824: return "1GB"
    if sz >= 1048576: return f"{sz/1048576:.0f}MB"
    if sz >= 1024: return f"{sz/1024:.0f}KB"
    return f"{sz}B"

def main():
    for collective in ["allreduce", "allgather", "reducescatter"]:
        refs = load_refs(collective)

        # Coarse sweep at 1MB and 16MB (good bandwidth representatives)
        probe_sizes = [1048576, 16777216]

        if collective == "allreduce":
            interBW_range = [30, 40, 50, 60, 80, 100, 120, 150, 200]
            interLat_range = [10000, 20000, 30000, 40000, 50000]
            localCD_range = [0, 5000, 10000, 15000]
            interCD_range = [0, 10000, 15000, 20000]
        elif collective == "allgather":
            interBW_range = [50, 80, 100, 120, 150, 200, 250, 300, 350, 400]
            interLat_range = [10000, 20000, 30000, 40000]
            localCD_range = [0]
            interCD_range = [0]
        elif collective == "reducescatter":
            interBW_range = [30, 40, 50, 60, 80, 100, 120, 150, 200]
            interLat_range = [10000, 20000, 30000, 40000]
            localCD_range = [0, 5000, 10000, 15000, 20000]
            interCD_range = [0, 10000, 15000, 20000, 25000]

        best_avg = float('inf')
        best_params = None
        total = len(interBW_range) * len(interLat_range) * len(localCD_range) * len(interCD_range)
        count = 0

        print(f"\n=== {collective}: {total} combos (probe: 1MB, 16MB) ===")

        for interBW in interBW_range:
            for interLat in interLat_range:
                for localCD in localCD_range:
                    for interCD in interCD_range:
                        count += 1
                        errs = []
                        for sz in probe_sizes:
                            t = run_sim(collective, sz, interBW, interLat, localCD, interCD)
                            if t is None:
                                errs.append(999)
                                continue
                            err = abs(t - refs[sz]) / refs[sz] * 100
                            errs.append(err)

                        avg = np.mean(errs)
                        if avg < best_avg:
                            best_avg = avg
                            best_params = (interBW, interLat, localCD, interCD)
                            print(f"  [{count}/{total}] New best: BW={interBW} lat={interLat} "
                                  f"localCD={localCD} interCD={interCD} avg={avg:.1f}% "
                                  f"(1MB:{errs[0]:.1f}%, 16MB:{errs[1]:.1f}%)")

        if best_params is None:
            print(f"No valid config for {collective}")
            continue

        interBW, interLat, localCD, interCD = best_params
        print(f"\nBest {collective}: interBW={interBW} interLat={interLat} "
              f"localCD={localCD} interCD={interCD} (probe avg={best_avg:.1f}%)")

        # Validate on all sizes
        print(f"\nFull validation for {collective}:")
        all_errs = []
        for sz in SIZES:
            t = run_sim(collective, sz, interBW, interLat, localCD, interCD)
            if t is None:
                print(f"  {format_size(sz)}: FAILED")
                continue
            err = abs(t - refs[sz]) / refs[sz] * 100
            all_errs.append(err)
            print(f"  {format_size(sz)}: sim={t:.1f}µs ref={refs[sz]:.1f}µs err={err:.1f}%")

        avg_all = np.mean(all_errs)
        avg_mid = np.mean(all_errs[3:])  # Skip 1KB-16KB
        print(f"  Avg all: {avg_all:.1f}%, Avg 64KB+: {avg_mid:.1f}%")

if __name__ == "__main__":
    main()