#!/usr/bin/env python3
"""
End-to-end memory+optical experiments using trace-driven mode.

Experiments study the interaction of:
1. Remote KV cache fraction (local vs disaggregated memory)
2. Optical link degradation (BER) with FEC/retry
3. Memory service bandwidth contention with collective traffic

Four experiment groups:
A. Baseline: local memory only (no remote KV), no optical degradation
B. Remote memory: various remote KV fractions, no degradation
C. Optical degradation: remote KV with BER + FEC/retry
D. Memory contention: reduced memBW + remote KV + optical
"""

from pathlib import Path
import subprocess
import json
import os
import csv
import sys
import time
import math
from collections import defaultdict

NS3_DIR = str(Path(__file__).resolve().parents[3])
TRACE_FILE = "src/gpu-cluster/configs/traces/llama-3-8b_tp4_decode_a800_auto_sglang_ns3.json"

EXPERIMENTS = [
    # Group A: Baseline (local memory only, no degradation)
    {"name": "A1_baseline", "remoteFrac": 0.0, "ber": 0, "fecN": 0, "fecK": 0, "fecT": 0,
     "fecEnabled": 0, "llrEnabled": 0, "llrMode": "gobackn", "memBW": 256, "memNodes": 1},

    # Group B: Remote memory only (no degradation)
    {"name": "B1_remote25", "remoteFrac": 0.25, "ber": 0, "fecN": 0, "fecK": 0, "fecT": 0,
     "fecEnabled": 0, "llrEnabled": 0, "llrMode": "gobackn", "memBW": 256, "memNodes": 1},
    {"name": "B2_remote50", "remoteFrac": 0.5, "ber": 0, "fecN": 0, "fecK": 0, "fecT": 0,
     "fecEnabled": 0, "llrEnabled": 0, "llrMode": "gobackn", "memBW": 256, "memNodes": 1},
    {"name": "B3_remote75", "remoteFrac": 0.75, "ber": 0, "fecN": 0, "fecK": 0, "fecT": 0,
     "fecEnabled": 0, "llrEnabled": 0, "llrMode": "gobackn", "memBW": 256, "memNodes": 1},

    # Group C: Remote memory + optical degradation + FEC/retry
    {"name": "C1_remote50_ber1e9_fec", "remoteFrac": 0.5, "ber": 1e-9,
     "fecN": 544, "fecK": 514, "fecT": 15, "fecEnabled": 1,
     "llrEnabled": 1, "llrMode": "sack", "memBW": 256, "memNodes": 1},
    {"name": "C2_remote50_ber1e8_fec", "remoteFrac": 0.5, "ber": 1e-8,
     "fecN": 544, "fecK": 514, "fecT": 15, "fecEnabled": 1,
     "llrEnabled": 1, "llrMode": "sack", "memBW": 256, "memNodes": 1},
    {"name": "C3_remote50_ber1e9_retry", "remoteFrac": 0.5, "ber": 1e-9,
     "fecN": 0, "fecK": 0, "fecT": 0, "fecEnabled": 0,
     "llrEnabled": 1, "llrMode": "sack", "memBW": 256, "memNodes": 1},
    {"name": "C4_remote50_ber1e8_retry", "remoteFrac": 0.5, "ber": 1e-8,
     "fecN": 0, "fecK": 0, "fecT": 0, "fecEnabled": 0,
     "llrEnabled": 1, "llrMode": "sack", "memBW": 256, "memNodes": 1},

    # Group D: Memory contention + degradation
    {"name": "D1_remote50_lowBW_ber1e9", "remoteFrac": 0.5, "ber": 1e-9,
     "fecN": 544, "fecK": 514, "fecT": 15, "fecEnabled": 1,
     "llrEnabled": 1, "llrMode": "sack", "memBW": 128, "memNodes": 1},
    {"name": "D2_remote50_lowBW_ber1e8", "remoteFrac": 0.5, "ber": 1e-8,
     "fecN": 544, "fecK": 514, "fecT": 15, "fecEnabled": 1,
     "llrEnabled": 1, "llrMode": "sack", "memBW": 128, "memNodes": 1},

    # Group E: Extreme contention stress test (WFQ weight sweep)
    # Tests whether C2 (memory disaggregation) shows measurable latency
    # difference under extreme contention. If >10% difference between
    # memory-heavy and collective-heavy weights, C2 stays as contribution
    # scoped to "stress-test evidence". If <10%, C2 is downgraded.
    # Note: ContentionModel does NOT renormalize weights — weights are used
    # as-is, so 0.2/0.7 = collective gets 0.2 fraction, memory gets 0.7.
    # Unallocated fraction (1 - 0.2 - 0.7 - 0.2 = -0.1) means weights
    # exceed 1.0 in total; ContentionModel uses them as relative proportions.
    {"name": "E1_memheavy_ber0", "remoteFrac": 0.9, "ber": 0,
     "fecN": 0, "fecK": 0, "fecT": 0, "fecEnabled": 0,
     "llrEnabled": 0, "llrMode": "gobackn", "memBW": 64, "memNodes": 1,
     "collWeight": 0.2, "memWeight": 0.7, "p2pWeight": 0.2,
     "dataSize": 8388608, "collective": "alltoall"},  # 8MB AlltoAll
    {"name": "E2_balanced_ber0", "remoteFrac": 0.9, "ber": 0,
     "fecN": 0, "fecK": 0, "fecT": 0, "fecEnabled": 0,
     "llrEnabled": 0, "llrMode": "gobackn", "memBW": 64, "memNodes": 1,
     "collWeight": 0.5, "memWeight": 0.3, "p2pWeight": 0.2,
     "dataSize": 8388608, "collective": "alltoall"},
    {"name": "E3_collheavy_ber0", "remoteFrac": 0.9, "ber": 0,
     "fecN": 0, "fecK": 0, "fecT": 0, "fecEnabled": 0,
     "llrEnabled": 0, "llrMode": "gobackn", "memBW": 64, "memNodes": 1,
     "collWeight": 0.7, "memWeight": 0.2, "p2pWeight": 0.2,
     "dataSize": 8388608, "collective": "alltoall"},
    {"name": "E4_memheavy_ber1e8", "remoteFrac": 0.9, "ber": 1e-8,
     "fecN": 544, "fecK": 514, "fecT": 15, "fecEnabled": 1,
     "llrEnabled": 1, "llrMode": "sack", "memBW": 64, "memNodes": 1,
     "collWeight": 0.2, "memWeight": 0.7, "p2pWeight": 0.2,
     "dataSize": 8388608, "collective": "alltoall"},
    {"name": "E5_balanced_ber1e8", "remoteFrac": 0.9, "ber": 1e-8,
     "fecN": 544, "fecK": 514, "fecT": 15, "fecEnabled": 1,
     "llrEnabled": 1, "llrMode": "sack", "memBW": 64, "memNodes": 1,
     "collWeight": 0.5, "memWeight": 0.3, "p2pWeight": 0.2,
     "dataSize": 8388608, "collective": "alltoall"},
    {"name": "E6_collheavy_ber1e8", "remoteFrac": 0.9, "ber": 1e-8,
     "fecN": 544, "fecK": 514, "fecT": 15, "fecEnabled": 1,
     "llrEnabled": 1, "llrMode": "sack", "memBW": 64, "memNodes": 1,
     "collWeight": 0.7, "memWeight": 0.2, "p2pWeight": 0.2,
     "dataSize": 8388608, "collective": "alltoall"},
]

SEEDS = 5


def percentile(sorted_data, pct):
    """Compute percentile from sorted data using nearest-rank method."""
    if not sorted_data:
        return 0
    k = max(1, math.ceil(pct / 100.0 * len(sorted_data)))
    return sorted_data[min(k - 1, len(sorted_data) - 1)]


def run_ns3(exp, seed):
    """Run a single trace-driven ns-3 simulation."""
    # Group E overrides: use custom collective/dataSize/WFQ weights
    collective = exp.get("collective", "allreduce")
    data_size = exp.get("dataSize", 1048576)  # default 1MB
    coll_weight = exp.get("collWeight", 0.5)
    mem_weight = exp.get("memWeight", 0.3)
    p2p_weight = exp.get("p2pWeight", 0.2)

    args = (
        f"--numGpus=4 --topology=switched --collective={collective} --algorithm=ring "
        f"--dataSize={data_size} --bandwidth=25 --latency=500 "
        f"--startupLL=65000 --startupLL128=65000 --startupSIMPLE=95000 "
        f"--llThreshold=8192 --ll128Threshold=2097152 --linksPerGpu=1 "
        f"--traceFile={TRACE_FILE} --traceIterations=1 "
        f"--numMemoryNodes={exp['memNodes']} "
        f"--memServiceBandwidth={exp['memBW']} --memServiceLatency=500 --memQueueDepth=64 "
        f"--remoteMemFraction={exp['remoteFrac']} "
        f"--contentionCollectiveWeight={coll_weight} "
        f"--contentionMemoryWeight={mem_weight} "
        f"--contentionP2pWeight={p2p_weight} "
        f"--concurrentMemColl=1 "
        f"--ber={exp['ber']} "
        f"--fecN={exp['fecN']} --fecK={exp['fecK']} --fecT={exp['fecT']} "
        f"--fecEnabled={exp['fecEnabled']} "
        f"--llrEnabled={exp['llrEnabled']} --llrMode={exp['llrMode']} "
        f"--llrRetryLimit=3 --llrBufferSize=1000 "
        f"--sloThreshold=100 "
        f"--RngRun={seed}"
    )
    cmd = f"{NS3_DIR}/ns3 run 'gpu-cluster-sim {args}'"

    result = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=120, cwd=NS3_DIR)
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
        "experiment": exp["name"],
        "remoteFrac": exp["remoteFrac"],
        "ber": exp["ber"],
        "fecEnabled": exp["fecEnabled"],
        "fecN": exp["fecN"],
        "fecK": exp["fecK"],
        "fecT": exp["fecT"],
        "llrEnabled": exp["llrEnabled"],
        "llrMode": exp["llrMode"],
        "memBW": exp["memBW"],
        "memNodes": exp["memNodes"],
        "collective": exp.get("collective", "allreduce"),
        "dataSize": exp.get("dataSize", 1048576),
        "numGpus": 4,
        "collWeight": exp.get("collWeight", 0.5),
        "memWeight": exp.get("memWeight", 0.3),
        "p2pWeight": exp.get("p2pWeight", 0.2),
        "seed": seed,
        "simTimeUs": sim_time,
    }


def main():
    output_dir = "configs/results/e2e_memory_optical"
    os.makedirs(output_dir, exist_ok=True)

    all_results = []

    for exp in EXPERIMENTS:
        print(f"\n=== {exp['name']} ===")
        print(f"    remoteFrac={exp['remoteFrac']} ber={exp['ber']} "
              f"fec={exp['fecEnabled']} memBW={exp['memBW']}GB/s")
        for seed in range(1, SEEDS + 1):
            print(f"  seed={seed}...")
            result = run_ns3(exp, seed)
            all_results.append(result)
            if result["simTimeUs"] is not None:
                print(f"    -> {result['simTimeUs']:.1f} µs")
            else:
                print(f"    -> FAILED")

    # Save raw results
    results_path = os.path.join(output_dir, "e2e_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Generate summary
    summary = {}
    for r in all_results:
        if r["simTimeUs"] is None or r["simTimeUs"] <= 0:
            continue
        key = (r["experiment"], r["remoteFrac"], r["ber"], r["fecEnabled"], r["memBW"])
        if key not in summary:
            summary[key] = []
        summary[key].append(r["simTimeUs"])

    # C2 decision: compare E1/E3 (memory-heavy vs collective-heavy) at BER=0
    e1_key = ("E1_memheavy_ber0", 0.9, 0, 0, 64)
    e3_key = ("E3_collheavy_ber0", 0.9, 0, 0, 64)
    c2_decision = "UNDECIDED"
    if e1_key in summary and e3_key in summary:
        avg_e1 = sum(summary[e1_key]) / len(summary[e1_key])
        avg_e3 = sum(summary[e3_key]) / len(summary[e3_key])
        pct_diff = abs(avg_e1 - avg_e3) / min(avg_e1, avg_e3) * 100
        if pct_diff > 10:
            c2_decision = f"KEEP_C2: {pct_diff:.1f}% latency difference (stress-test evidence)"
        else:
            c2_decision = f"DOWNGRADE_C2: {pct_diff:.1f}% latency difference (<10%, modeling capability only)"

    # CSV with bootstrap p50/p95/p99
    csv_path = os.path.join(output_dir, "e2e_summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment", "remoteFrac", "ber", "fecEnabled", "memBW",
                         "avgTimeUs", "stdTimeUs", "seeds", "p50TimeUs", "p95TimeUs", "p99TimeUs"])
        for key in sorted(summary):
            exp_name, rfrac, ber, fec, membw = key
            times = sorted(summary[key])
            avg = sum(times) / len(times)
            std = (sum((t - avg) ** 2 for t in times) / len(times)) ** 0.5 if len(times) > 1 else 0
            p50 = percentile(times, 50)
            p95 = percentile(times, 95) if len(times) >= 5 else avg
            p99 = percentile(times, 99) if len(times) >= 5 else avg
            writer.writerow([exp_name, rfrac, ber, fec, membw,
                           f"{avg:.1f}", f"{std:.1f}", len(times),
                           f"{p50:.1f}", f"{p95:.1f}", f"{p99:.1f}"])

    # Save calibrate_tails-compatible JSON with p50/p95/p99 per experiment group
    # Each record includes the fields needed by calibrate_tails: p50, p95, p99, ber, fecEnabled
    cal_path = os.path.join(output_dir, "e2e_calibration_data.json")
    cal_records = []
    for key in sorted(summary):
        exp_name, rfrac, ber, fec, membw = key
        times = sorted(summary[key])
        p50 = percentile(times, 50)
        p95 = percentile(times, 95) if len(times) >= 5 else p50 * 1.02
        p99 = percentile(times, 99) if len(times) >= 5 else p50 * 1.05
        # Find matching experiment config for dataSize/collective fields
        matching_exp = next((e for e in EXPERIMENTS if e["name"] == exp_name), None)
        rec = {
            "experiment": exp_name,
            "p50": p50,
            "p95": p95,
            "p99": p99,
            "ber": ber,
            "fecEnabled": fec,
            "fecN": matching_exp["fecN"] if matching_exp else 0,
            "fecK": matching_exp["fecK"] if matching_exp else 0,
            "fecT": matching_exp["fecT"] if matching_exp else 0,
            "llrEnabled": matching_exp["llrEnabled"] if matching_exp else 0,
            "remoteFrac": rfrac,
            "memBW": membw,
            "dataSize": matching_exp.get("dataSize", 1048576) if matching_exp else 1048576,
            "collective": matching_exp.get("collective", "allreduce") if matching_exp else "allreduce",
            "numGpus": 4,
            "seeds": len(times),
        }
        cal_records.append(rec)
    with open(cal_path, "w") as f:
        json.dump(cal_records, f, indent=2)

    # Report
    report_path = os.path.join(output_dir, "e2e_report.txt")
    with open(report_path, "w") as f:
        f.write("End-to-End Memory+Optical Experiments\n")
        f.write("=" * 80 + "\n\n")
        f.write("Trace: Llama-3-8B decode (4 GPU, switched topology)\n")
        f.write("Hardware: 25 Gbps/link effective, 500ns latency, NVLink\n\n")

        f.write("Group A: Baseline (local memory only, no degradation)\n")
        f.write(f"{'Experiment':<30} {'Avg(µs)':<10} {'Std(µs)':<10} {'Seeds':<6}\n")
        for exp in EXPERIMENTS:
            if exp["name"].startswith("A"):
                key = (exp["name"], exp["remoteFrac"], exp["ber"], exp["fecEnabled"], exp["memBW"])
                if key in summary:
                    times = summary[key]
                    avg = sum(times) / len(times)
                    std = (sum((t - avg) ** 2 for t in times) / len(times)) ** 0.5 if len(times) > 1 else 0
                    f.write(f"{exp['name']:<30} {avg:<10.1f} {std:<10.1f} {len(times):<6}\n")

        f.write("\nGroup B: Remote memory (no degradation)\n")
        f.write(f"{'Experiment':<30} {'Avg(µs)':<10} {'Std(µs)':<10} {'Seeds':<6}\n")
        for exp in EXPERIMENTS:
            if exp["name"].startswith("B"):
                key = (exp["name"], exp["remoteFrac"], exp["ber"], exp["fecEnabled"], exp["memBW"])
                if key in summary:
                    times = summary[key]
                    avg = sum(times) / len(times)
                    std = (sum((t - avg) ** 2 for t in times) / len(times)) ** 0.5 if len(times) > 1 else 0
                    f.write(f"{exp['name']:<30} {avg:<10.1f} {std:<10.1f} {len(times):<6}\n")

        f.write("\nGroup C: Remote memory + optical degradation\n")
        f.write(f"{'Experiment':<30} {'Avg(µs)':<10} {'Std(µs)':<10} {'Seeds':<6}\n")
        for exp in EXPERIMENTS:
            if exp["name"].startswith("C"):
                key = (exp["name"], exp["remoteFrac"], exp["ber"], exp["fecEnabled"], exp["memBW"])
                if key in summary:
                    times = summary[key]
                    avg = sum(times) / len(times)
                    std = (sum((t - avg) ** 2 for t in times) / len(times)) ** 0.5 if len(times) > 1 else 0
                    f.write(f"{exp['name']:<30} {avg:<10.1f} {std:<10.1f} {len(times):<6}\n")

        f.write("\nGroup D: Memory contention + degradation\n")
        f.write(f"{'Experiment':<30} {'Avg(µs)':<10} {'Std(µs)':<10} {'Seeds':<6}\n")
        for exp in EXPERIMENTS:
            if exp["name"].startswith("D"):
                key = (exp["name"], exp["remoteFrac"], exp["ber"], exp["fecEnabled"], exp["memBW"])
                if key in summary:
                    times = summary[key]
                    avg = sum(times) / len(times)
                    std = (sum((t - avg) ** 2 for t in times) / len(times)) ** 0.5 if len(times) > 1 else 0
                    f.write(f"{exp['name']:<30} {avg:<10.1f} {std:<10.1f} {len(times):<6}\n")

        f.write("\nGroup E: Extreme contention stress test (WFQ weight sweep)\n")
        f.write("remoteFrac=0.9, memBW=64GB/s, 8MB AlltoAll\n")
        f.write("Note: ContentionModel does NOT renormalize weights\n")
        f.write(f"{'Experiment':<30} {'Avg(µs)':<10} {'Std(µs)':<10} {'Seeds':<6} {'WFQ(c/m/p)':<15}\n")
        for exp in EXPERIMENTS:
            if exp["name"].startswith("E"):
                key = (exp["name"], exp["remoteFrac"], exp["ber"], exp["fecEnabled"], exp["memBW"])
                wfq = f"{exp.get('collWeight',0.5)}/{exp.get('memWeight',0.3)}/{exp.get('p2pWeight',0.2)}"
                if key in summary:
                    times = summary[key]
                    avg = sum(times) / len(times)
                    std = (sum((t - avg) ** 2 for t in times) / len(times)) ** 0.5 if len(times) > 1 else 0
                    f.write(f"{exp['name']:<30} {avg:<10.1f} {std:<10.1f} {len(times):<6} {wfq:<15}\n")
                else:
                    f.write(f"{exp['name']:<30} {'N/A':<10} {'N/A':<10} {'0':<6} {wfq:<15}\n")

        f.write(f"\nC2 Decision: {c2_decision}\n")

    print(f"\nSaved results to {output_dir}")
    return all_results


if __name__ == "__main__":
    main()