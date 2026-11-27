#!/usr/bin/env python3
"""
Baseline comparison study for optical reliability in LLM supernode fabrics.

Runs 5 configurations under varying BER:
1. no-FEC:      No FEC, no retry (baseline with errors)
2. FEC-only:    FEC correction without retry
3. retry-only:  LLR retry without FEC correction
4. FEC+GBN:     FEC with Go-Back-N retry
5. FEC+SACK:    FEC with SACK retry

Produces comparison report with per-configuration latency statistics.
"""

from pathlib import Path
import subprocess
import json
import os
import sys
import csv

NS3_DIR = str(Path(__file__).resolve().parents[3])
SIM_CMD = f"{NS3_DIR}/ns3 run"

# Default experiment parameters
DEFAULT_PARAMS = {
    "numGpus": 4,
    "topology": "ring",
    "collective": "allreduce",
    "algorithm": "ring",
    "bandwidth": 25,
    "latency": 500,
    "startupLL": 65000,
    "startupLL128": 65000,
    "startupSIMPLE": 95000,
    "llThreshold": 8192,
    "ll128Threshold": 2097152,
    # Data sizes in bytes: 64KB (small), 1MB (medium), 16MB (large), 256MB (very large)
    "dataSizes": [65536, 1048576, 16777216, 268435456],
    # BER range: realistic optical link BER from near-perfect to severely degraded
    # At 1MB packet size, P(error) ≈ 1-(1-BER)^(8M bits)
    # BER=1e-10 → P≈0.008, BER=1e-9 → P≈0.08, BER=1e-8 → P≈0.55, BER=1e-7 → P≈1.0
    "berValues": [0, 1e-10, 1e-9, 1e-8, 5e-8, 1e-7],
    "fecN": 544,
    "fecK": 514,
    "fecT": 15,
    "fecEncodeLatency": 50,
    "fecDecodeLatency": 80,
    "llrRetryLimit": 3,
    "llrBufferSize": 1000,
    "llrOverflowPolicy": "dropoldest",
    "llrRetryTimeout": 0,
    "seeds": 5,
}

CONFIGURATIONS = [
    {
        "name": "no-FEC",
        "fecN": 0, "fecK": 0, "fecT": 0, "fecEnabled": 0,
        "llrEnabled": 0,
        "llrMode": "gobackn",
    },
    {
        "name": "FEC-only",
        "fecN": 544, "fecK": 514, "fecT": 15, "fecEnabled": 1,
        "llrEnabled": 0,
        "llrMode": "gobackn",
    },
    {
        "name": "retry-only",
        "fecN": 0, "fecK": 0, "fecT": 0, "fecEnabled": 0,
        "llrEnabled": 1,
        "llrMode": "gobackn",
    },
    {
        "name": "FEC+GBN",
        "fecN": 544, "fecK": 514, "fecT": 15, "fecEnabled": 1,
        "llrEnabled": 1,
        "llrMode": "gobackn",
    },
    {
        "name": "FEC+SACK",
        "fecN": 544, "fecK": 514, "fecT": 15, "fecEnabled": 1,
        "llrEnabled": 1,
        "llrMode": "sack",
    },
]


def run_ns3(params, config, dataSize, ber, seed):
    """Run a single ns-3 simulation and extract result."""
    args_str = (
        f"--numGpus={params['numGpus']} "
        f"--topology={params['topology']} "
        f"--collective={params['collective']} "
        f"--algorithm={params['algorithm']} "
        f"--dataSize={dataSize} "
        f"--bandwidth={params['bandwidth']} "
        f"--latency={params['latency']} "
        f"--startupLL={params['startupLL']} "
        f"--startupLL128={params['startupLL128']} "
        f"--startupSIMPLE={params['startupSIMPLE']} "
        f"--llThreshold={params['llThreshold']} "
        f"--ll128Threshold={params['ll128Threshold']} "
        f"--ber={ber} "
        f"--fecN={config['fecN']} "
        f"--fecK={config['fecK']} "
        f"--fecT={config['fecT']} "
        f"--fecEnabled={config.get('fecEnabled', 1)} "
        f"--fecEncodeLatency={params.get('fecEncodeLatency', 50)} "
        f"--fecDecodeLatency={params.get('fecDecodeLatency', 80)} "
        f"--llrEnabled={config['llrEnabled']} "
        f"--llrMode={config['llrMode']} "
        f"--llrRetryLimit={params.get('llrRetryLimit', 3)} "
        f"--llrBufferSize={params.get('llrBufferSize', 1000)} "
        f"--llrOverflowPolicy={params.get('llrOverflowPolicy', 'dropoldest')} "
        f"--llrRetryTimeout={params.get('llrRetryTimeout', 0)} "
        f"--RngRun={seed}"
    )
    cmd = f"{NS3_DIR}/ns3 run 'gpu-cluster-sim {args_str}'"

    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60,
                        cwd=NS3_DIR)
    output = result.stdout

    # Extract simTimeUs from RESULT block
    sim_time = None
    completed = False
    for line in output.split("\n"):
        if "RESULT_START" in line:
            completed = True
        if line.startswith("simTimeUs="):
            try:
                val = float(line.split("=")[1].strip())
                # simTimeUs=0.0 means collective never completed (packets dropped without retry)
                if val > 0.0:
                    sim_time = val
            except ValueError:
                pass

    # If no RESULT block or simTimeUs=0.0, collective never completed
    if not completed or sim_time is None:
        sim_time = None

    return {
        "config": config["name"],
        "dataSize": dataSize,
        "ber": ber,
        "seed": seed,
        "simTimeUs": sim_time,
    }


def format_size(bytes_val):
    """Format bytes as human-readable size."""
    if bytes_val >= 1 << 30:
        return f"{bytes_val / (1 << 30):.0f}GB"
    elif bytes_val >= 1 << 20:
        return f"{bytes_val / (1 << 20):.0f}MB"
    elif bytes_val >= 1 << 10:
        return f"{bytes_val / (1 << 10):.0f}KB"
    return f"{bytes_val}B"


def run_sweep(params, output_dir="configs/results/baseline_comparison"):
    """Run the full baseline comparison sweep."""
    os.makedirs(output_dir, exist_ok=True)

    all_results = []

    for config in CONFIGURATIONS:
        for dataSize in params["dataSizes"]:
            for ber in params["berValues"]:
                for seed in range(1, params["seeds"] + 1):
                    print(f"Running: {config['name']} size={format_size(dataSize)} "
                          f"ber={ber} seed={seed}")
                    result = run_ns3(params, config, dataSize, ber, seed)
                    all_results.append(result)
                    if result["simTimeUs"] is not None:
                        print(f"  -> {result['simTimeUs']:.1f} µs")
                    else:
                        print(f"  -> FAILED")

    # Save raw results
    results_path = os.path.join(output_dir, "baseline_comparison_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved raw results to {results_path}")

    # Generate summary table
    generate_summary(all_results, output_dir)

    return all_results


def generate_summary(results, output_dir):
    """Generate summary CSV and report."""
    # Aggregate by config, dataSize, ber (average across seeds)
    summary = {}
    timeouts = {}
    for r in results:
        if r["simTimeUs"] is None:
            key = (r["config"], r["dataSize"], r["ber"])
            if key not in timeouts:
                timeouts[key] = 0
            timeouts[key] += 1
            continue
        key = (r["config"], r["dataSize"], r["ber"])
        if key not in summary:
            summary[key] = []
        summary[key].append(r["simTimeUs"])

    # Write CSV
    csv_path = os.path.join(output_dir, "baseline_comparison_summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["config", "dataSize", "ber", "avgTimeUs", "stdTimeUs", "minTimeUs", "maxTimeUs", "numSeeds"])
        for key, times in sorted(summary.items()):
            config, dataSize, ber = key
            avg = sum(times) / len(times)
            std = (sum((t - avg) ** 2 for t in times) / len(times)) ** 0.5 if len(times) > 1 else 0
            writer.writerow([
                config, format_size(dataSize), ber,
                f"{avg:.1f}", f"{std:.1f}", f"{min(times):.1f}", f"{max(times):.1f}",
                len(times)
            ])
    print(f"Saved summary CSV to {csv_path}")

    # Write human-readable report
    report_path = os.path.join(output_dir, "baseline_comparison_report.txt")
    with open(report_path, "w") as f:
        f.write("Baseline Comparison Study: Optical Reliability in LLM Supernode Fabrics\n")
        f.write("=" * 80 + "\n\n")
        f.write("Configurations:\n")
        for c in CONFIGURATIONS:
            f.write(f"  {c['name']}: FEC(N={c['fecN']},K={c['fecK']},T={c['fecT']}) "
                    f"LLR={c['llrEnabled']} mode={c['llrMode']}\n")
        f.write("\n")

        for dataSize in sorted(set(k[1] for k in summary)):
            f.write(f"\n--- Data Size: {format_size(dataSize)} ---\n")
            f.write(f"{'BER':<12} {'Config':<12} {'Avg(µs)':<10} {'Std(µs)':<10} {'Seeds':<6}\n")
            for ber in sorted(set(k[2] for k in summary)):
                for config in CONFIGURATIONS:
                    key = (config["name"], dataSize, ber)
                    if key in summary:
                        times = summary[key]
                        avg = sum(times) / len(times)
                        std = (sum((t - avg) ** 2 for t in times) / len(times)) ** 0.5 if len(times) > 1 else 0
                        f.write(f"{ber:<12.1e} {config['name']:<12} {avg:<10.1f} {std:<10.1f} {len(times):<6}\n")

    print(f"Saved report to {report_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="Run quick sweep (fewer sizes and BER values)")
    parser.add_argument("--output", default="configs/results/baseline_comparison")
    args = parser.parse_args()

    params = DEFAULT_PARAMS.copy()
    if args.quick:
        params["dataSizes"] = [1048576, 268435456]
        params["berValues"] = [0, 1e-9, 1e-8]
        params["seeds"] = 3

    results = run_sweep(params, args.output)

    # Print final summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    for r in results:
        if r["simTimeUs"] is not None:
            print(f"  {r['config']:<12} size={format_size(r['dataSize'])} "
                  f"ber={r['ber']:.1e} seed={r['seed']} -> {r['simTimeUs']:.1f} µs")


if __name__ == "__main__":
    main()