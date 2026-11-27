#!/usr/bin/env python3
"""Round 3 Task 37: Collect ns-3 optical reliability data for surrogate validation.

Runs 96 simulations: 4 BER levels × 4 configs × 2 data sizes × 3 seeds.
Configs: FEC+SACK, FEC+GBN, retry-only, no-FEC (the 4 configs needed for surrogate validation).
BER levels: 1e-9, 1e-8, 1e-7, 1e-6.
Data sizes: 1MB, 256MB.
Seeds: 3 (reduced from baseline_comparison's 5 for faster execution).
"""

import subprocess
import json
import os
from pathlib import Path
import sys

NS3_DIR = Path(__file__).resolve().parents[1]

CONFIGURATIONS = [
    {
        "name": "FEC+SACK",
        "fecN": 544, "fecK": 514, "fecT": 15, "fecEnabled": 1,
        "llrEnabled": 1, "llrMode": "sack",
    },
    {
        "name": "FEC+GBN",
        "fecN": 544, "fecK": 514, "fecT": 15, "fecEnabled": 1,
        "llrEnabled": 1, "llrMode": "gobackn",
    },
    {
        "name": "retry-only",
        "fecN": 0, "fecK": 0, "fecT": 0, "fecEnabled": 0,
        "llrEnabled": 1, "llrMode": "gobackn",
    },
    {
        "name": "no-FEC",
        "fecN": 0, "fecK": 0, "fecT": 0, "fecEnabled": 0,
        "llrEnabled": 0, "llrMode": "gobackn",
    },
]

# Round 3 plan: 4 BER × 4 configs × 2 sizes × 3 seeds = 96 runs
BER_VALUES = [1e-9, 1e-8, 1e-7, 1e-6]
DATA_SIZES = [1048576, 268435456]  # 1MB, 256MB
SEEDS = 3


def run_ns3(config, dataSize, ber, seed):
    args = (
        f"--numGpus=4 --topology=ring --collective=allreduce --algorithm=ring "
        f"--dataSize={dataSize} --bandwidth=137.5 --latency=500 "
        f"--startupLL=65000 --startupLL128=65000 --startupSIMPLE=95000 "
        f"--llThreshold=8192 --ll128Threshold=262144 "
        f"--ber={ber} "
        f"--fecN={config['fecN']} --fecK={config['fecK']} --fecT={config['fecT']} "
        f"--fecEnabled={config['fecEnabled']} "
        f"--fecEncodeLatency=50 --fecDecodeLatency=80 "
        f"--llrEnabled={config['llrEnabled']} --llrMode={config['llrMode']} "
        f"--llrRetryLimit=3 --llrBufferSize=1000 "
        f"--llrOverflowPolicy=dropoldest --llrRetryTimeout=0 "
        f"--RngRun={seed}"
    )
    cmd = [str(NS3_DIR / "ns3"), "run", f"gpu-cluster-sim {args}"]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                            cwd=NS3_DIR)
    output = result.stdout

    sim_time = None
    completed = False
    status = "complete"
    for line in output.split("\n"):
        if "RESULT_START" in line:
            completed = True
        if line.startswith("status="):
            status = line.split("=")[1].strip()
        if line.startswith("simTimeUs="):
            try:
                val = float(line.split("=")[1].strip())
                if val > 0.0:
                    sim_time = val
            except ValueError:
                pass

    if not completed:
        return None

    # For incomplete runs (collective stalled), simTimeUs represents
    # observation window duration — still finite and >0 for AC1
    if sim_time is None:
        return None

    return {
        "config": config["name"],
        "dataSize": dataSize,
        "dataSizeMB": dataSize / (1 << 20),
        "ber": ber,
        "seed": seed,
        "simTimeUs": sim_time,
        "status": status,
        "fecEnabled": config["fecEnabled"],
        "fecN": config["fecN"],
        "llrEnabled": config["llrEnabled"],
        "llrMode": config["llrMode"],
    }


def main():
    output_dir = f"{NS3_DIR}/configs/results/calibration"
    os.makedirs(output_dir, exist_ok=True)

    all_results = []
    total = len(CONFIGURATIONS) * len(DATA_SIZES) * len(BER_VALUES) * SEEDS
    count = 0

    # Also run BER=0 baseline for reference (4 configs × 2 sizes × 3 seeds = 24)
    ber_list = [0] + BER_VALUES
    total_with_baseline = len(CONFIGURATIONS) * len(DATA_SIZES) * len(ber_list) * SEEDS

    for config in CONFIGURATIONS:
        for dataSize in DATA_SIZES:
            for ber in ber_list:
                for seed in range(1, SEEDS + 1):
                    count += 1
                    size_mb = dataSize / (1 << 20)
                    print(f"[{count}/{total_with_baseline}] {config['name']} "
                          f"{size_mb}MB BER={ber} seed={seed}")

                    try:
                        result = run_ns3(config, dataSize, ber, seed)
                    except subprocess.TimeoutExpired:
                        print(f"  -> TIMEOUT")
                        result = None

                    if result is not None:
                        print(f"  -> {result['simTimeUs']:.1f} us")
                    else:
                        print(f"  -> FAILED (collective did not complete)")

                    entry = {
                        "config": config["name"],
                        "dataSize": dataSize,
                        "dataSizeMB": size_mb,
                        "ber": ber,
                        "seed": seed,
                        "simTimeUs": result["simTimeUs"] if result else None,
                        "status": result["status"] if result else "timeout",
                        "fecEnabled": config["fecEnabled"],
                        "fecN": config["fecN"],
                        "llrEnabled": config["llrEnabled"],
                        "llrMode": config["llrMode"],
                    }
                    all_results.append(entry)

    # Save results
    out_path = os.path.join(output_dir, "optical_validation_data.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {len(all_results)} results to {out_path}")

    # Generate summary
    summary = {}
    for r in all_results:
        if r["simTimeUs"] is None:
            continue
        key = (r["config"], r["dataSizeMB"], r["ber"])
        if key not in summary:
            summary[key] = []
        summary[key].append(r["simTimeUs"])

    print("\n=== Summary ===")
    for key in sorted(summary.keys()):
        config, size_mb, ber = key
        times = summary[key]
        avg = sum(times) / len(times)
        print(f"  {config} {size_mb}MB BER={ber}: avg={avg:.1f}us n={len(times)}")

    # Count successes/failures/incomplete
    failures = sum(1 for r in all_results if r["simTimeUs"] is None)
    incomplete = sum(1 for r in all_results if r.get("status") == "incomplete")
    complete = sum(1 for r in all_results if r.get("status") == "complete")
    print(f"\nComplete: {complete}, Incomplete (stalled): {incomplete}, "
          f"Timeout: {failures}, Total: {len(all_results)}")
    # AC1: all simTimeUs > 0 (including incomplete runs)
    ac1_pass = all(r.get("simTimeUs") is not None and r["simTimeUs"] > 0
                   for r in all_results)
    print(f"AC1 (all simTimeUs > 0): {ac1_pass}")

    return 0 if ac1_pass else 1


if __name__ == "__main__":
    sys.exit(main())