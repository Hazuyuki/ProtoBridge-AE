"""
C550 (MetaXLink full mesh) calibration script.

Reads real measurement data from mccl_perf.csv, runs ns-3 simulations
for matching configurations, computes errors, and calibrates parameters.

C550 topology: MetaXLink P2P full mesh
  - 2 GPUs: 1 link per GPU, 64 GB/s per link
  - 4 GPUs: 3 links per GPU, 192 GB/s aggregate
  - 8 GPUs: 7 links per GPU, 448 GB/s aggregate

Usage:
    python3 src/gpu-cluster/trace_tools/c550_calibrate.py
    python3 src/gpu-cluster/trace_tools/c550_calibrate.py --tune
    python3 src/gpu-cluster/trace_tools/c550_calibrate.py --quick
"""

import argparse
import csv
import json
import os
import re
import subprocess
from pathlib import Path
from collections import defaultdict

BASE_DIR = Path(__file__).resolve().parent.parent
REFERENCE_CSV = BASE_DIR / "configs" / "reference" / "c550_mccl_perf.csv"
SIMULATE_PY = BASE_DIR / "tools" / "simulate.py"
RESULTS_DIR = BASE_DIR / "configs" / "results"

# Key sizes to sample for quick calibration (in bytes)
QUICK_SIZES = [1024, 4096, 16384, 65536, 262144, 1048576, 4194304,
               16777216, 67108864, 268435456]

# Broader sample for standard calibration (30 sizes, ~5min)
STANDARD_SIZES = [
    1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144,
    524288, 1048576, 2097152, 4194304, 8388608, 16777216,
    33554432, 67108864, 134217728, 268435456,
    8, 16, 32, 64, 128, 256, 512, 768, 1536, 3072, 6144
]

COLLECTIVE_MAP = {
    "allreduce": "allreduce",
    "reduce_scatter": "reducescatter",
    "allgather": "allgather",
    "alltoall": "alltoall",
    "p2p": "p2p",
}


def load_reference_data(csv_path, quick=False, standard=False):
    """Load real measurement data from CSV, filter to <=8 GPUs."""
    data = defaultdict(list)

    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            num_gpus = int(row['num_gpus'])
            if num_gpus > 8:
                continue

            collective = row['communication_op_name']
            size_bytes = int(row['data_size_bytes'])
            time_us = float(row['time_us'])

            if quick and size_bytes not in QUICK_SIZES:
                continue
            if standard and size_bytes not in STANDARD_SIZES:
                continue

            key = (collective, num_gpus)
            data[key].append((size_bytes, time_us))

    return data


def run_simulation(hardware, topology, collective, num_gpus, data_size,
                   overrides=None, algorithm="fullmesh"):
    """Run a single ns-3 simulation and return sim time in us."""
    cmd = [
        "python3", str(SIMULATE_PY),
        "--hardware", hardware,
        "--topology", topology,
        "--collective", collective,
        "--algorithm", algorithm,
        "--numGpus", str(num_gpus),
        "--dataSizes", str(data_size),
        "--skip-build",
    ]

    if overrides:
        override_str = " ".join(f"{k}={v}" for k, v in overrides.items())
        cmd.extend(["--overrides", override_str])

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)

    for line in result.stdout.split('\n'):
        match = re.search(r'sim\s*=\s*([\d.]+)\s*[µu]s', line)
        if match:
            return float(match.group(1))

    return None


def calibrate(data, hardware="c550", topology="fullmesh", overrides=None):
    """Run simulations for all reference data points and compute errors."""
    results = []

    for (collective_name, num_gpus), entries in sorted(data.items()):
        ns3_collective = COLLECTIVE_MAP.get(collective_name)
        if ns3_collective is None:
            print(f"  Skipping unsupported collective: {collective_name}")
            continue

        if ns3_collective == "p2p":
            print(f"  Skipping P2P (not implemented)")
            continue

        print(f"\n=== {collective_name} ({num_gpus} GPUs) ===")

        for size_bytes, real_time_us in sorted(entries):
            sim_time_us = run_simulation(
                hardware, topology, ns3_collective, num_gpus, size_bytes,
                overrides=overrides)

            if sim_time_us is None:
                print(f"  size={size_bytes} ({size_bytes/1e6:.2f}MB): SIM FAILED")
                continue

            error_pct = abs(sim_time_us - real_time_us) / real_time_us * 100
            size_mb = size_bytes / 1e6

            results.append({
                "collective": collective_name,
                "num_gpus": num_gpus,
                "data_size_bytes": size_bytes,
                "data_size_mb": size_mb,
                "real_time_us": real_time_us,
                "sim_time_us": sim_time_us,
                "error_pct": error_pct,
            })

            if size_bytes >= 65536:
                print(f"  size={size_mb:.2f}MB: real={real_time_us:.1f}us "
                      f"sim={sim_time_us:.1f}us err={error_pct:.1f}%")

    return results


def compute_stats(results, collective=None, num_gpus=None):
    """Compute average and max error for filtered results."""
    filtered = results
    if collective:
        filtered = [r for r in filtered if r["collective"] == collective]
    if num_gpus:
        filtered = [r for r in filtered if r["num_gpus"] == num_gpus]

    if not filtered:
        return {"avg_error": 0, "max_error": 0, "count": 0}

    errors = [r["error_pct"] for r in filtered]
    return {
        "avg_error": sum(errors) / len(errors),
        "max_error": max(errors),
        "count": len(errors),
    }


def print_summary(results):
    """Print calibration summary."""
    print("\n" + "=" * 70)
    print("C550 Calibration Summary")
    print("=" * 70)

    for collective in sorted(set(r["collective"] for r in results)):
        stats = compute_stats(results, collective=collective)
        print(f"\n{collective}: avg={stats['avg_error']:.1f}% "
              f"max={stats['max_error']:.1f}% ({stats['count']} points)")

    for ng in sorted(set(r["num_gpus"] for r in results)):
        stats = compute_stats(results, num_gpus=ng)
        print(f"{ng} GPUs: avg={stats['avg_error']:.1f}% "
              f"max={stats['max_error']:.1f}% ({stats['count']} points)")

    overall = compute_stats(results)
    print(f"\nOverall: avg={overall['avg_error']:.1f}% "
          f"max={overall['max_error']:.1f}% ({overall['count']} points)")

    # Detailed table for allreduce 8 GPUs
    ar8 = [r for r in results
           if r["collective"] == "allreduce" and r["num_gpus"] == 8
           and r["data_size_bytes"] >= 65536]

    if ar8:
        print("\nAllReduce 8 GPUs (>=64KB):")
        print(f"{'Size':>10} | {'Real (us)':>10} | {'Sim (us)':>10} | {'Error':>8}")
        print("-" * 50)
        for r in ar8:
            print(f"{r['data_size_mb']:>8.2f}MB | {r['real_time_us']:>10.1f} | "
                  f"{r['sim_time_us']:>10.1f} | {r['error_pct']:>6.1f}%")

    return overall


def save_results(results, output_dir):
    """Save calibration results to JSON."""
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "c550_calibration_results.json")

    with open(output_file, "w") as f:
        json.dump({
            "hardware": "c550",
            "topology": "fullmesh",
            "results": results,
            "overall_stats": compute_stats(results),
        }, f, indent=2)

    print(f"\nResults saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="C550 calibration")
    parser.add_argument("--tune", action="store_true",
                        help="Iteratively tune parameters")
    parser.add_argument("--quick", action="store_true",
                        help="Only sample 10 key sizes for fastest iteration")
    parser.add_argument("--standard", action="store_true",
                        help="Sample 30 representative sizes (~5 min)")
    parser.add_argument("--output-dir", default=str(RESULTS_DIR))
    args = parser.parse_args()

    print("Loading reference data...")
    data = load_reference_data(REFERENCE_CSV, quick=args.quick, standard=args.standard)

    print(f"Loaded {sum(len(v) for v in data.values())} data points")
    for key, entries in sorted(data.items()):
        print(f"  {key[0]} {key[1]} GPUs: {len(entries)} sizes")

    print("\nRunning simulations...")
    results = calibrate(data)

    overall = print_summary(results)
    save_results(results, args.output_dir)

    if args.tune and overall["avg_error"] > 5:
        print("\n=== Tuning Phase ===")
        print(f"Error > 5% ({overall['avg_error']:.1f}%), attempting parameter tuning...")

        best = overall

        # Tune startup delays
        for startup_ns in [5000, 8000, 10000, 15000, 20000, 30000, 50000]:
            print(f"\n  Trying startupDelayNs={startup_ns}...")
            tuned = calibrate(data, overrides={"startupDelayNs": startup_ns})
            stats = compute_stats(tuned)
            print(f"  Result: avg={stats['avg_error']:.1f}%")

            if stats["avg_error"] < best["avg_error"]:
                print(f"  IMPROVED! Updating baseline.")
                results = tuned
                best = stats

        # Tune bandwidth efficiency
        for bw_factor in [0.85, 0.90, 0.95, 1.0, 1.05]:
            print(f"\n  Trying bandwidthFactor={bw_factor}...")
            tuned = calibrate(data, overrides={"bandwidthFactor": bw_factor})
            stats = compute_stats(tuned)
            print(f"  Result: avg={stats['avg_error']:.1f}%")

            if stats["avg_error"] < best["avg_error"]:
                print(f"  IMPROVED! Updating baseline.")
                results = tuned
                best = stats

        print_summary(results)
        save_results(results, args.output_dir)


if __name__ == "__main__":
    main()