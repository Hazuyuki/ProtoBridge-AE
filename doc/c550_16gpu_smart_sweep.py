#!/usr/bin/env python3
"""Smart per-collective calibration: test a grid of key configs on 5 representative sizes.

Strategy: test medium-high interBW (150-200 Gbps, closer to physical) with various
startup/latency/compute-delay offsets. This models real RDMA NIC behavior: high peak BW
but startup overhead limits effective throughput at small sizes.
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
    "--interNodeFabricType=RoCE "
    "--vcCredits=104857600"
)

def run_sim(collective, dataSize, interBW, interLat, interStartup, localCD, interCD):
    cmd = (
        f"{NS3} run 'gpu-cluster-sim {BASE_ARGS} "
        f"--interNodeBandwidth={interBW} --interNodeLatency={interLat} "
        f"--interNodeStartup={interStartup} "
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

def test_config(collective, interBW, interLat, interStartup, localCD, interCD, refs):
    """Run all sizes for a config and print results."""
    all_errs = []
    for sz in SIZES:
        t = run_sim(collective, sz, interBW, interLat, interStartup, localCD, interCD)
        if t is None:
            print(f"  {format_size(sz)}: FAILED")
            continue
        err = abs(t - refs[sz]) / refs[sz] * 100
        all_errs.append(err)
        print(f"  {format_size(sz)}: sim={t:.1f} ref={refs[sz]:.1f} err={err:.1f}%")

    avg_all = np.mean(all_errs) if all_errs else 999
    avg_mid = np.mean(all_errs[3:]) if len(all_errs) > 3 else 999
    return avg_all, avg_mid

def main():
    # AllReduce configs to test
    ar_refs = load_refs("allreduce")
    ar_configs = [
        # (interBW, interLat, interStartup, localCD, interCD)
        # Previous best (interBW=60) - good for 1-16MB but fails for 64MB+
        (60, 30000, 0, 0, 20000),
        # Higher BW with higher startup
        (150, 30000, 0, 0, 0),
        (150, 30000, 0, 0, 10000),
        (150, 30000, 0, 0, 20000),
        (150, 30000, 0, 5000, 10000),
        (150, 30000, 0, 10000, 15000),
        (200, 30000, 0, 0, 0),
        (200, 30000, 0, 0, 10000),
        (200, 30000, 0, 0, 20000),
        (200, 30000, 0, 5000, 15000),
        (200, 30000, 0, 10000, 20000),
        (200, 40000, 0, 0, 20000),
        (200, 40000, 0, 5000, 20000),
        (200, 40000, 0, 10000, 20000),
        (200, 40000, 0, 10000, 25000),
        (200, 40000, 0, 15000, 25000),
        (200, 50000, 0, 0, 20000),
        (200, 50000, 0, 5000, 20000),
        (200, 50000, 0, 10000, 25000),
        (200, 50000, 0, 15000, 30000),
        (200, 50000, 20000, 0, 20000),
        (200, 50000, 30000, 0, 20000),
        (250, 40000, 0, 5000, 20000),
        (250, 40000, 0, 10000, 25000),
        (250, 50000, 0, 10000, 25000),
    ]

    print("=== AllReduce configs ===")
    best_ar_avg = float('inf')
    best_ar_config = None
    for cfg in ar_configs:
        interBW, interLat, interStartup, localCD, interCD = cfg
        print(f"\nConfig: interBW={interBW} interLat={interLat} startup={interStartup} "
              f"localCD={localCD} interCD={interCD}")
        avg_all, avg_mid = test_config("allreduce", interBW, interLat, interStartup,
                                        localCD, interCD, ar_refs)
        print(f"  Avg all: {avg_all:.1f}%, Avg 64KB+: {avg_mid:.1f}%")
        if avg_mid < best_ar_avg:
            best_ar_avg = avg_mid
            best_ar_config = cfg

    print(f"\n*** Best AllReduce: {best_ar_config} avg(64KB+)={best_ar_avg:.1f}%")

    # AllGather configs
    ag_refs = load_refs("allgather")
    ag_configs = [
        # Previous best (interBW=350, no startup) - good for 16MB+ but 256KB-1MB too fast
        (350, 40000, 0, 0, 0),
        # Higher startup to slow medium sizes
        (300, 30000, 0, 0, 0),
        (300, 40000, 0, 0, 0),
        (300, 50000, 0, 0, 0),
        (300, 50000, 20000, 0, 0),
        (300, 50000, 30000, 0, 0),
        (300, 60000, 0, 0, 0),
        (300, 60000, 20000, 0, 0),
        (350, 50000, 0, 0, 0),
        (350, 50000, 20000, 0, 0),
        (350, 60000, 0, 0, 0),
        (350, 60000, 20000, 0, 0),
        (350, 60000, 30000, 0, 0),
        (400, 50000, 0, 0, 0),
        (400, 50000, 20000, 0, 0),
        (400, 60000, 0, 0, 0),
        (400, 60000, 20000, 0, 0),
        (400, 60000, 30000, 0, 0),
        (450, 50000, 0, 0, 0),
        (450, 50000, 20000, 0, 0),
        (450, 60000, 0, 0, 0),
        (450, 60000, 20000, 0, 0),
    ]

    print("\n\n=== AllGather configs ===")
    best_ag_avg = float('inf')
    best_ag_config = None
    for cfg in ag_configs:
        interBW, interLat, interStartup, localCD, interCD = cfg
        print(f"\nConfig: interBW={interBW} interLat={interLat} startup={interStartup}")
        avg_all, avg_mid = test_config("allgather", interBW, interLat, interStartup,
                                        localCD, interCD, ag_refs)
        print(f"  Avg all: {avg_all:.1f}%, Avg 64KB+: {avg_mid:.1f}%")
        if avg_mid < best_ag_avg:
            best_ag_avg = avg_mid
            best_ag_config = cfg

    print(f"\n*** Best AllGather: {best_ag_config} avg(64KB+)={best_ag_avg:.1f}%")

    # ReduceScatter configs
    rs_refs = load_refs("reducescatter")
    rs_configs = [
        # Previous best
        (60, 40000, 0, 10000, 25000),
        # Higher BW + higher startup/compute
        (100, 30000, 0, 5000, 15000),
        (100, 30000, 0, 10000, 20000),
        (100, 30000, 0, 10000, 25000),
        (100, 40000, 0, 5000, 15000),
        (100, 40000, 0, 10000, 20000),
        (100, 40000, 0, 10000, 25000),
        (100, 40000, 0, 15000, 25000),
        (150, 40000, 0, 10000, 20000),
        (150, 40000, 0, 10000, 25000),
        (150, 40000, 0, 15000, 30000),
        (150, 50000, 0, 10000, 25000),
        (150, 50000, 0, 15000, 30000),
        (200, 40000, 0, 10000, 20000),
        (200, 40000, 0, 10000, 25000),
        (200, 40000, 0, 15000, 25000),
        (200, 40000, 0, 15000, 30000),
        (200, 50000, 0, 10000, 25000),
        (200, 50000, 0, 15000, 30000),
        (200, 50000, 0, 20000, 35000),
    ]

    print("\n\n=== ReduceScatter configs ===")
    best_rs_avg = float('inf')
    best_rs_config = None
    for cfg in rs_configs:
        interBW, interLat, interStartup, localCD, interCD = cfg
        print(f"\nConfig: interBW={interBW} interLat={interLat} startup={interStartup} "
              f"localCD={localCD} interCD={interCD}")
        avg_all, avg_mid = test_config("reducescatter", interBW, interLat, interStartup,
                                        localCD, interCD, rs_refs)
        print(f"  Avg all: {avg_all:.1f}%, Avg 64KB+: {avg_mid:.1f}%")
        if avg_mid < best_rs_avg:
            best_rs_avg = avg_mid
            best_rs_config = cfg

    print(f"\n*** Best ReduceScatter: {best_rs_config} avg(64KB+)={best_rs_avg:.1f}%")

    # Summary
    print("\n\n=== FINAL SUMMARY ===")
    print(f"AllReduce: {best_ar_config} avg(64KB+)={best_ar_avg:.1f}%")
    print(f"AllGather: {best_ag_config} avg(64KB+)={best_ag_avg:.1f}%")
    print(f"ReduceScatter: {best_rs_config} avg(64KB+)={best_rs_avg:.1f}%")

if __name__ == "__main__":
    main()