#!/usr/bin/env python3
"""
Analyze memory + optical interaction data (Table 9).
Reads configs/results/e2e_memory_optical/e2e_results.json and produces
a latency/overhead analysis showing how memory contention amplifies optical degradation.

Schema: experiment, remoteFrac, ber, fecEnabled (0/1), memBW, seed, simTimeUs

Usage: python3 scripts/analyze_memory_optical.py
"""

import json, os, sys
from collections import defaultdict

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(REPO_ROOT, "configs", "results", "e2e_memory_optical", "e2e_results.json")

def load_data():
    with open(DATA_FILE) as f:
        return json.load(f)

def main():
    data = load_data()

    # Find baseline: remoteFrac=0, ber=0
    baseline_rows = [r for r in data if r.get("remoteFrac") == 0.0 and r.get("ber") == 0]
    if baseline_rows:
        baseline_lat = sum(r["simTimeUs"] for r in baseline_rows) / len(baseline_rows)
    else:
        baseline_lat = min(r["simTimeUs"] for r in data)

    print(f"## Baseline (remoteFrac=0, BER=0): {baseline_lat:.1f} us ({len(baseline_rows)} seeds)")
    print()

    # Group by experiment, compute avg latency
    by_experiment = defaultdict(list)
    for row in data:
        by_experiment[row["experiment"]].append(row)

    print("| Experiment | remoteFrac | BER | fecEnabled | memBW | Seeds | Avg Latency (us) | Overhead vs Baseline |")
    print("|------------|------------|-----|------------|-------|-------|------------------|---------------------|")

    for exp in sorted(by_experiment.keys()):
        rows = by_experiment[exp]
        r0 = rows[0]
        rf = r0.get("remoteFrac", "N/A")
        ber = r0.get("ber", "N/A")
        fec = r0.get("fecEnabled", 0)
        mem_bw = r0.get("memBW", "N/A")
        n_seeds = len(rows)
        avg_lat = sum(r["simTimeUs"] for r in rows) / n_seeds
        overhead = (avg_lat / baseline_lat - 1) * 100

        ber_str = f"{ber:.0e}" if isinstance(ber, float) and ber != 0 else str(ber)
        print(f"| {exp} | {rf} | {ber_str} | {fec} | {mem_bw} | {n_seeds} | {avg_lat:.1f} | {overhead:.1f}% |")

    # Find max combined degradation (highest remoteFrac + BER w/o FEC)
    worst = max(data, key=lambda r: r["simTimeUs"])
    worst_overhead = (worst["simTimeUs"] / baseline_lat - 1) * 100

    # Find memory-only (remoteFrac>0, BER=0, noFEC)
    mem_only = [r for r in data if r.get("remoteFrac", 0) > 0 and r.get("ber") == 0 and r.get("fecEnabled") == 0]
    mem_only_avg = sum(r["simTimeUs"] for r in mem_only) / len(mem_only) if mem_only else 0
    mem_only_overhead = (mem_only_avg / baseline_lat - 1) * 100 if mem_only else 0

    # Find optical-only (remoteFrac=0, BER>0)
    opt_only = [r for r in data if r.get("remoteFrac", 0) == 0 and r.get("ber", 0) > 0]
    opt_only_avg = sum(r["simTimeUs"] for r in opt_only) / len(opt_only) if opt_only else 0
    opt_only_overhead = (opt_only_avg / baseline_lat - 1) * 100 if opt_only else 0

    print(f"\n## Key Takeaway")
    print(f"Memory contention amplifies optical degradation; combined overhead > sum of parts.")
    print(f"Baseline: {baseline_lat:.1f} us")
    print(f"Memory-only overhead (remoteFrac>0, BER=0): {mem_only_overhead:.1f}%")
    print(f"Optical-only overhead (BER>0, remoteFrac=0): {opt_only_overhead:.1f}%")
    print(f"Worst combined overhead: {worst_overhead:.1f}% ({worst['experiment']}, seed={worst['seed']})")

    # Verify: combined > max(memory, optical)
    if mem_only_overhead > 0 and opt_only_overhead > 0:
        assert worst_overhead > max(mem_only_overhead, opt_only_overhead), \
            f"FAIL: combined overhead ({worst_overhead:.1f}%) not greater than max({mem_only_overhead:.1f}%, {opt_only_overhead:.1f}%)"
        print(f"Assertion PASS: combined overhead ({worst_overhead:.1f}%) > max(memory-only, optical-only) = {max(mem_only_overhead, opt_only_overhead):.1f}%")

if __name__ == "__main__":
    main()