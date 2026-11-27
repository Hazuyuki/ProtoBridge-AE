#!/usr/bin/env python3
"""Exp-2 tail latency sweep: 8-GPU H200 NVLink4 switched, 10 seeds.
Three resilience tiers: no-FEC, FEC-only, FEC+retry.
Computes P50/P95/P99 for AllReduce (tree) and AlltoAll (ring)."""
import subprocess, sys, json, os, time, math
from collections import defaultdict

# Force line buffering so background output is visible
sys.stdout.reconfigure(line_buffering=True)

NS3 = "/share_data/zhuyu/ns-3.47"
OUTDIR = os.path.join(NS3, "configs/results/exp2_tail_latency")
OUTFILE = os.path.join(OUTDIR, "exp2_tail_latency_results.json")

# 8-GPU H200 NVLink4 switched params
BASE = (
    "--numGpus=8 --topology=switched "
    "--bandwidth=80 --linkDataRate=80 --latency=100 --linksPerGpu=4 "
    "--startupLL=65000 --startupLL128=67000 --startupSIMPLE=95000 "
    "--llThreshold=8192 --ll128Threshold=262144 "
    "--vcCredits=104857600"
)

# KP4 FEC: RS(544,514,15)
FEC_ARGS = "--fecEnabled=1 --fecN=544 --fecK=514 --fecT=15 --fecEncodeLatency=50 --fecDecodeLatency=80"
LLR_ARGS = "--llrEnabled=1 --llrMode=gobackn --llrRetryLimit=4294967295 --llrBufferSize=1000"

# Sweep config
SEEDS = range(1, 11)  # 10 seeds
SIZES = [("1KB", 1024), ("4MB", 4194304)]
COLLECTIVES = [("allreduce", "tree"), ("alltoall", "ring")]

# BER sweep points
BERS = [0, 1e-9, 1e-8, 1e-7, 1e-6, 1e-4, 5e-4, 7e-4, 9e-4, 1e-3]

# Per-config BER lists (skip known timeouts)
# no-fec: only BER=0 (stall at any BER>0)
BERS_NO_FEC = [0]
# fec-only: full sweep (deterministic until transition, then stall)
BERS_FEC_ONLY = BERS
# fec+retry: full sweep
BERS_FEC_RETRY = BERS
# retry-only: skip high BER for 4MB (known timeouts)
BERS_RETRY_1KB = [0, 1e-9, 1e-8, 1e-7, 1e-6, 1e-4, 5e-4]
BERS_RETRY_4MB = [0, 1e-9, 1e-8, 1e-7, 1e-6]


def get_timeout(size_bytes, ber, config):
    """Adaptive timeout based on expected runtime."""
    if config == "no-fec":
        return 15
    if config == "fec-only":
        return 30  # either deterministic or stall, no retries
    if config == "fec+retry":
        if size_bytes <= 1024:
            return 30
        return 120  # transition region may have some retries
    # retry-only: may be very slow at moderate BER
    if size_bytes <= 1024:
        if ber <= 1e-7: return 15
        elif ber <= 1e-6: return 30
        elif ber <= 1e-4: return 60
        else: return 120
    else:  # 4MB
        if ber <= 1e-8: return 15
        elif ber <= 1e-7: return 60
        elif ber <= 1e-6: return 120
        else: return 60


def make_extra_args(config, ber):
    """Build extra CLI args for each config type."""
    if config == "no-fec":
        return f"--fecEnabled=0 --llrEnabled=0 --ber={ber}"
    elif config == "fec-only":
        return f"{FEC_ARGS} --llrEnabled=0 --ber={ber}"
    elif config == "fec+retry":
        return f"{FEC_ARGS} {LLR_ARGS} --ber={ber}"
    elif config == "retry-only":
        return f"--fecEnabled=0 {LLR_ARGS} --ber={ber}"
    else:
        raise ValueError(f"Unknown config: {config}")


def run_one(collective, algorithm, size_bytes, config, ber, seed, timeout):
    """Run a single ns-3 simulation."""
    extra = make_extra_args(config, ber)
    cmd = f"{NS3}/ns3 run 'gpu-cluster-sim {BASE} --collective={collective} --algorithm={algorithm} --dataSize={size_bytes} {extra} --RngRun={seed}'"
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        sim_time = None
        status = "unknown"
        for line in r.stdout.split('\n'):
            if line.startswith('simTimeUs='):
                try:
                    sim_time = float(line.split('=')[1].strip())
                except:
                    sim_time = None
            elif line.startswith('status='):
                status = line.split('=')[1].strip()
        if status == "incomplete" or status == "abort":
            sim_time = None
        return {"status": status, "simTimeUs": sim_time}
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "simTimeUs": None}


def compute_stats(values):
    """Compute P50/P95/P99/min/max from a list of completed latencies."""
    if not values:
        return {"p50": None, "p95": None, "p99": None, "min": None, "max": None, "mean": None, "n": 0}
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    def percentile(vals, p):
        idx = max(0, min(n-1, int(math.ceil(p/100.0 * n)) - 1))
        return vals[idx]
    return {
        "p50": percentile(sorted_vals, 50),
        "p95": percentile(sorted_vals, 95),
        "p99": percentile(sorted_vals, 99),
        "min": sorted_vals[0],
        "max": sorted_vals[-1],
        "mean": sum(sorted_vals)/n,
        "n": n
    }


# Main sweep
all_results = []
stats_by_group = defaultdict(list)

total_runs = 0
completed = 0

CONFIGS = [
    ("no-fec", BERS_NO_FEC, None),  # BER list per-size override below
    ("fec-only", BERS_FEC_ONLY, None),
    ("fec+retry", BERS_FEC_RETRY, None),
    ("retry-only", None, None),  # size-specific below
]

print("=== Exp-2 Tail Latency Sweep: 8-GPU H200 NVLink4 Switched ===")
print(f"Seeds: {len(SEEDS)}, Collectives: {len(COLLECTIVES)}, Sizes: {len(SIZES)}")
print(f"Configs: no-fec, fec-only, fec+retry, retry-only")
print()

for collective, algorithm in COLLECTIVES:
    for size_label, size_bytes in SIZES:
        print(f"\n--- {collective} {size_label} ---")

        # 1. No-FEC (BER=0 only, stall at any BER>0)
        for ber in BERS_NO_FEC:
            group_key = ("no-fec", collective, size_label, ber)
            for seed in SEEDS:
                timeout = get_timeout(size_bytes, ber, "no-fec")
                r = run_one(collective, algorithm, size_bytes, "no-fec", ber, seed, timeout)
                all_results.append({
                    "config": "no-fec", "collective": collective, "algorithm": algorithm,
                    "sizeLabel": size_label, "dataSizeBytes": size_bytes,
                    "ber": ber, "seed": seed,
                    "status": r["status"], "simTimeUs": r["simTimeUs"]
                })
                total_runs += 1
                if r["simTimeUs"] is not None:
                    stats_by_group[group_key].append(r["simTimeUs"])
                    completed += 1
                    print(f"  no-fec BER=0 seed={seed}: {r['simTimeUs']:.1f}us")
                else:
                    print(f"  no-fec BER=0 seed={seed}: {r['status']}")
            # Mark BER>0 as stall
            for ber_high in [1e-9, 1e-8]:
                stats_by_group[("no-fec", collective, size_label, ber_high)] = []

        # 2. FEC-only
        for ber in BERS_FEC_ONLY:
            group_key = ("fec-only", collective, size_label, ber)
            ber_str = str(ber) if ber != 0 else "0"
            timeout = get_timeout(size_bytes, ber, "fec-only")
            seed_results = []
            for seed in SEEDS:
                total_runs += 1
                r = run_one(collective, algorithm, size_bytes, "fec-only", ber, seed, timeout)
                all_results.append({
                    "config": "fec-only", "collective": collective, "algorithm": algorithm,
                    "sizeLabel": size_label, "dataSizeBytes": size_bytes,
                    "ber": ber, "seed": seed,
                    "status": r["status"], "simTimeUs": r["simTimeUs"]
                })
                if r["simTimeUs"] is not None and r["simTimeUs"] < 1e9:
                    stats_by_group[group_key].append(r["simTimeUs"])
                    completed += 1
                    seed_results.append(r["simTimeUs"])
            if seed_results:
                st = compute_stats(seed_results)
                print(f"  fec-only BER={ber_str}: P50={st['p50']:.1f} P99={st['p99']:.1f} ({st['n']}/10)")
            else:
                print(f"  fec-only BER={ber_str}: stall (0/10)")

        # 3. FEC+retry
        for ber in BERS_FEC_RETRY:
            group_key = ("fec+retry", collective, size_label, ber)
            ber_str = str(ber) if ber != 0 else "0"
            timeout = get_timeout(size_bytes, ber, "fec+retry")
            seed_results = []
            for seed in SEEDS:
                total_runs += 1
                r = run_one(collective, algorithm, size_bytes, "fec+retry", ber, seed, timeout)
                all_results.append({
                    "config": "fec+retry", "collective": collective, "algorithm": algorithm,
                    "sizeLabel": size_label, "dataSizeBytes": size_bytes,
                    "ber": ber, "seed": seed,
                    "status": r["status"], "simTimeUs": r["simTimeUs"]
                })
                if r["simTimeUs"] is not None:
                    stats_by_group[group_key].append(r["simTimeUs"])
                    completed += 1
                    seed_results.append(r["simTimeUs"])
            if seed_results:
                st = compute_stats(seed_results)
                amp = st["p99"] / st["p50"] if st["p50"] else 0
                print(f"  fec+retry BER={ber_str}: P50={st['p50']:.1f} P99={st['p99']:.1f} ({st['n']}/10, amp={amp:.2f}x)")
            else:
                print(f"  fec+retry BER={ber_str}: all stall/timeout (0/10)")

        # 4. Retry-only — size-specific BER list
        bers_retry = BERS_RETRY_1KB if size_bytes <= 1024 else BERS_RETRY_4MB
        for ber in bers_retry:
            group_key = ("retry-only", collective, size_label, ber)
            ber_str = str(ber) if ber != 0 else "0"
            timeout = get_timeout(size_bytes, ber, "retry-only")
            seed_results = []
            for seed in SEEDS:
                total_runs += 1
                r = run_one(collective, algorithm, size_bytes, "retry-only", ber, seed, timeout)
                all_results.append({
                    "config": "retry-only", "collective": collective, "algorithm": algorithm,
                    "sizeLabel": size_label, "dataSizeBytes": size_bytes,
                    "ber": ber, "seed": seed,
                    "status": r["status"], "simTimeUs": r["simTimeUs"]
                })
                if r["simTimeUs"] is not None:
                    stats_by_group[group_key].append(r["simTimeUs"])
                    completed += 1
                    seed_results.append(r["simTimeUs"])
            if seed_results:
                st = compute_stats(seed_results)
                amp = st["p99"] / st["p50"] if st["p50"] else 0
                completion = f"{st['n']}/10"
                print(f"  retry-only BER={ber_str}: P50={st['p50']:.1f} P99={st['p99']:.1f} ({completion}, amp={amp:.2f}x)")
            else:
                print(f"  retry-only BER={ber_str}: all stall/timeout (0/10)")

# Save results
os.makedirs(OUTDIR, exist_ok=True)
with open(OUTFILE, 'w') as f:
    json.dump({"raw_results": all_results, "stats": {str(k): v for k, v in stats_by_group.items()}}, f, indent=2)

# Print final summary table
print("\n\n========================================")
print("=== FINAL TAIL LATENCY TABLES ===")
print("========================================")

DISPLAY_BERS = [0, 1e-9, 1e-8, 1e-7, 1e-6, 1e-4, 5e-4, 7e-4, 9e-4, 1e-3]

for collective, algorithm in COLLECTIVES:
    for size_label, size_bytes in SIZES:
        print(f"\n8-GPU H200 Switched {collective} {size_label}:")
        print(f"{'BER':<12} {'No-FEC':<10} {'FEC-only':<12} {'FEC+Retry P50/P99':<20} {'Retry P50/P99':<20}")

        for ber in DISPLAY_BERS:
            ber_str = str(ber) if ber != 0 else "0"

            # No-FEC
            nf_key = ("no-fec", collective, size_label, ber)
            if ber == 0 and nf_key in stats_by_group and stats_by_group[nf_key]:
                nf_vals = compute_stats(stats_by_group[nf_key])
                nf_str = f"{nf_vals['p50']:.1f}"
            elif ber > 0:
                nf_str = "stall"
            else:
                nf_str = "?"

            # FEC-only
            fo_key = ("fec-only", collective, size_label, ber)
            if fo_key in stats_by_group and stats_by_group[fo_key]:
                fo_vals = compute_stats(stats_by_group[fo_key])
                fo_str = f"{fo_vals['p50']:.1f}"
            else:
                fo_str = "stall"

            # FEC+retry
            fr_key = ("fec+retry", collective, size_label, ber)
            if fr_key in stats_by_group and stats_by_group[fr_key]:
                fr_vals = compute_stats(stats_by_group[fr_key])
                if fr_vals["p50"] and fr_vals["p99"]:
                    p99_amp = (fr_vals["p99"] - fr_vals["p50"]) / fr_vals["p50"] * 100
                    if p99_amp < 1:
                        fr_str = f"{fr_vals['p50']:.1f}"
                    else:
                        fr_str = f"{fr_vals['p50']:.1f}/{fr_vals['p99']:.1f}"
                else:
                    fr_str = "?"
            else:
                fr_str = "stall"

            # Retry-only
            ro_key = ("retry-only", collective, size_label, ber)
            if ro_key in stats_by_group and stats_by_group[ro_key]:
                ro_vals = compute_stats(stats_by_group[ro_key])
                completion = f"{ro_vals['n']}/10"
                if ro_vals["p50"] and ro_vals["p99"]:
                    ro_str = f"{ro_vals['p50']:.1f}/{ro_vals['p99']:.1f} ({completion})"
                else:
                    ro_str = f"? ({completion})"
            else:
                ro_str = "T/O"

            print(f"{ber_str:<12} {nf_str:<10} {fo_str:<12} {fr_str:<20} {ro_str:<20}")

print(f"\nTotal runs: {total_runs}, completed: {completed}, rate: {completed/max(1,total_runs)*100:.1f}%")
print(f"Results saved to: {OUTFILE}")
