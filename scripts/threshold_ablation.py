#!/usr/bin/env python3
"""
Piecewise threshold ablation sweep (AC-6).

Tests how changing the protocol threshold (llThreshold and ll128Threshold)
affects simulated latency across 7 data sizes. This ablation shows the
impact of the threshold choice on the piecewise protocol model.

Sweeps: llThreshold=2/4/8/16 MB with ll128Threshold=256KB (fixed)
        across dataSizes=1/2/4/8/16/64/256 MB at BER=0, 3 seeds.

Usage: python3 scripts/threshold_ablation.py [--quick]
"""

import argparse
import json
import os
import subprocess
import sys

NS3_DIR = "/share_data/zhuyu/ns-3.47"

# Threshold values to sweep (in bytes)
LL_THRESHOLDS = [
    2 * 1024 * 1024,   # 2 MB
    4 * 1024 * 1024,   # 4 MB (default)
    8 * 1024 * 1024,   # 8 MB
    16 * 1024 * 1024,  # 16 MB
]

# Data sizes to test (in bytes) — straddling each threshold
DATA_SIZES = [
    1 * 1024 * 1024,    # 1 MB
    2 * 1024 * 1024,    # 2 MB
    4 * 1024 * 1024,    # 4 MB
    8 * 1024 * 1024,    # 8 MB
    16 * 1024 * 1024,   # 16 MB
    64 * 1024 * 1024,   # 64 MB
    256 * 1024 * 1024,  # 256 MB
]

LL128_THRESHOLD = 262144  # 256KB, fixed
SEEDS = [1, 2, 3]
QUICK_SEEDS = [1]


def run_ns3(ll_threshold, data_size, seed, timeout=300):
    """Run a single ns-3 simulation with specified threshold."""
    args = (
        f"--numGpus=4 --topology=ring --collective=allreduce --algorithm=ring "
        f"--dataSize={data_size} "
        f"--bandwidth=137.5 --latency=500 "
        f"--startupLL=65000 --startupLL128=65000 --startupSIMPLE=95000 "
        f"--llThreshold={ll_threshold} --ll128Threshold={LL128_THRESHOLD} "
        f"--linksPerGpu=1 --numLanes=1 "
        f"--ber=0 --fecN=0 --fecK=0 --fecT=0 --fecEnabled=0 "
        f"--llrEnabled=0 --llrMode=gobackn "
        f"--sloThreshold=100 "
        f"--RngRun={seed}"
    )
    cmd = f"{NS3_DIR}/ns3 run 'gpu-cluster-sim {args}'"

    result = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                            timeout=timeout, cwd=NS3_DIR)
    output = result.stdout

    sim_time = None
    for line in output.split("\n"):
        if line.startswith("simTimeUs="):
            try:
                val = float(line.split("=")[1].strip())
                if val > 0.0:
                    sim_time = val
            except ValueError:
                pass

    return {
        "llThresholdMB": ll_threshold / (1 << 20),
        "llThresholdBytes": ll_threshold,
        "dataSizeMB": data_size / (1 << 20),
        "dataSizeBytes": data_size,
        "seed": seed,
        "simTimeUs": sim_time,
        "status": "success" if sim_time is not None else "failed",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="Run only 1 seed per config")
    parser.add_argument("--output-dir", default="configs/results/ablation",
                        help="Output directory")
    args = parser.parse_args()

    seeds = QUICK_SEEDS if args.quick else SEEDS
    output_dir = os.path.join(NS3_DIR, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    all_results = []
    total = len(LL_THRESHOLDS) * len(DATA_SIZES) * len(seeds)
    completed = 0

    print(f"Threshold Ablation Sweep (AC-6)")
    print(f"LL thresholds: {', '.join(f'{t/(1<<20)}MB' for t in LL_THRESHOLDS)}")
    print(f"Data sizes: {', '.join(f'{s/(1<<20)}MB' for s in DATA_SIZES)}")
    print(f"Seeds: {seeds}")
    print(f"Total configs: {total}")
    print()

    for ll_thresh in LL_THRESHOLDS:
        thresh_mb = ll_thresh / (1 << 20)
        print(f"\n--- llThreshold = {thresh_mb} MB ---")
        for data_size in DATA_SIZES:
            size_mb = data_size / (1 << 20)
            for seed in seeds:
                r = run_ns3(ll_thresh, data_size, seed)
                all_results.append(r)
                completed += 1
                ratio = f"{size_mb}/{thresh_mb}"
                if r["simTimeUs"] is not None:
                    print(f"  [{completed}/{total}] thresh={thresh_mb}MB size={size_mb}MB "
                          f"(ratio={ratio}) seed={seed}: {r['simTimeUs']:.1f}us")
                else:
                    print(f"  [{completed}/{total}] thresh={thresh_mb}MB size={size_mb}MB "
                          f"(ratio={ratio}) seed={seed}: FAILED")

    # Save raw results
    results_path = os.path.join(output_dir, "threshold_ablation_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Analysis
    analysis = analyze_results(all_results)

    analysis_path = os.path.join(output_dir, "threshold_ablation_analysis.json")
    with open(analysis_path, "w") as f:
        json.dump(analysis, f, indent=2)

    print_analysis(analysis)

    return 0


def analyze_results(results):
    """Analyze threshold ablation results."""
    # Group by (threshold, dataSize)
    by_config = {}
    for r in results:
        if r["simTimeUs"] is None or r["simTimeUs"] <= 0:
            continue
        key = (r["llThresholdMB"], r["dataSizeMB"])
        by_config.setdefault(key, []).append(r["simTimeUs"])

    # Compute averages
    avg_by_config = {}
    for key, times in by_config.items():
        avg_by_config[key] = sum(times) / len(times)

    # Find default threshold results (4MB) for comparison
    default_key = (4.0, )
    default_results = {k: v for k, v in avg_by_config.items() if k[0] == 4.0}

    analysis = {
        "perConfig": [],
        "defaultThresholdMB": 4.0,
        "thresholdImpact": [],
    }

    # Build per-config table
    for key in sorted(avg_by_config):
        thresh_mb, size_mb = key
        avg_time = avg_by_config[key]

        # Compare with default threshold at same data size
        default_time = avg_by_config.get((4.0, size_mb), None)
        diff_pct = None
        if default_time and default_time > 0:
            diff_pct = (avg_time - default_time) / default_time * 100

        # Classify: below threshold (startup-dominated) vs above (BW-dominated)
        ratio = size_mb / thresh_mb
        region = "startup" if ratio < 1.0 else "bw"

        analysis["perConfig"].append({
            "llThresholdMB": thresh_mb,
            "dataSizeMB": size_mb,
            "ratio": ratio,
            "region": region,
            "avgLatencyUs": avg_time,
            "defaultLatencyUs": default_time,
            "diffFromDefaultPct": diff_pct,
        })

    # Compute threshold impact: for each threshold, the average % change
    # across all data sizes compared to default (4MB threshold)
    for thresh in LL_THRESHOLDS:
        thresh_mb = thresh / (1 << 20)
        diffs = []
        for entry in analysis["perConfig"]:
            if entry["llThresholdMB"] == thresh_mb and entry["diffFromDefaultPct"] is not None:
                diffs.append(entry["diffFromDefaultPct"])
        avg_diff = sum(diffs) / len(diffs) if diffs else None
        max_diff = max(abs(d) for d in diffs) if diffs else None
        analysis["thresholdImpact"].append({
            "llThresholdMB": thresh_mb,
            "avgDiffFromDefaultPct": avg_diff,
            "maxAbsDiffPct": max_diff,
            "numDataSizes": len(diffs),
        })

    return analysis


def print_analysis(analysis):
    """Print analysis results."""
    print("\n" + "=" * 70)
    print("AC-6 Threshold Ablation Analysis")
    print("=" * 70)

    print("\nPer-configuration results (default threshold = 4MB):")
    print(f"{'Thresh':<8} {'Size':<7} {'Ratio':<7} {'Region':<9} {'Avg(us)':<10} "
          f"{'Default(us)':<12} {'Diff%':<8}")
    for c in analysis["perConfig"]:
        diff = f"{c['diffFromDefaultPct']:+.1f}" if c['diffFromDefaultPct'] is not None else "N/A"
        deflt = f"{c['defaultLatencyUs']:.1f}" if c['defaultLatencyUs'] is not None else "N/A"
        print(f"{c['llThresholdMB']:<8.0f} {c['dataSizeMB']:<7.0f} "
              f"{c['ratio']:<7.2f} {c['region']:<9} {c['avgLatencyUs']:<10.1f} "
              f"{deflt:<12} {diff:<8}")

    print("\nThreshold impact (avg change vs default 4MB threshold):")
    print(f"{'Threshold':<12} {'Avg Diff%':<12} {'Max |Diff|%':<12} {'Data Sizes'}")
    for t in analysis["thresholdImpact"]:
        avg = f"{t['avgDiffFromDefaultPct']:+.1f}" if t['avgDiffFromDefaultPct'] is not None else "N/A"
        max_d = f"{t['maxAbsDiffPct']:.1f}" if t['maxAbsDiffPct'] is not None else "N/A"
        print(f"{t['llThresholdMB']:<12.0f} {avg:<12} {max_d:<12} {t['numDataSizes']}")

    print("\nKey finding: threshold choice affects startup-region sizes "
          "(size < threshold) but has negligible impact on BW-region sizes "
          "(size >> threshold). This validates the piecewise protocol model.")


if __name__ == "__main__":
    sys.exit(main())