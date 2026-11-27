#!/usr/bin/env python3
"""Collect ablation data for Experiments I5, I7, and I8.

I5: FEC strength ablation — sweep T values 0, 5, 10, 15 for RS(544,514,T)
    A800 4-GPU ring, 1MB and 256MB, BER 0, 1e-8, 1e-7, GBN retry, 3 seeds.

I7: LLR policy ablation (FEC-protected) — sweep buffer sizes 4, 8, 16, 32 and retry limits 1, 3, 5, 10
    A800 4-GPU ring, 256MB, BER 1e-8, RS(544,514,15), GBN, 3 seeds.

I8: Unprotected LLR stress sweep — sweep buffer sizes 4, 8, 16, 32 at retryLimit=3
    and retry limits 1, 3, 5, 10 at bufferSize=1000
    A800 4-GPU ring, 256MB, BER 1e-7, no FEC, GBN, 3 seeds.

Output: configs/results/calibration/fec_strength_ablation.json
        configs/results/calibration/llr_policy_ablation.json
        configs/results/calibration/llr_unprotected_stress_ablation.json
"""

from pathlib import Path
import subprocess
import json
import os
import sys

NS3_DIR = str(Path(__file__).resolve().parents[1])

# A800 ring parameters (matching collect_optical_validation_data.py)
A800_ARGS = (
    "--numGpus=4 --topology=ring --collective=allreduce --algorithm=ring "
    "--bandwidth=137.5 --latency=500 "
    "--startupLL=65000 --startupLL128=65000 --startupSIMPLE=95000 "
    "--llThreshold=8192 --ll128Threshold=262144 "
    "--fecEncodeLatency=50 --fecDecodeLatency=80 "
    "--llrRetryTimeout=0 --llrOverflowPolicy=dropoldest"
)

# I5: FEC strength ablation
# T values: 0, 5, 10, 15 (2*T <= N-K = 30 for RS(544,514))
FEC_T_VALUES = [0, 5, 10, 15]
I5_BER_VALUES = [1e-8, 1e-7]
I5_DATA_SIZES = [1048576, 268435456]  # 1MB, 256MB
I5_SEEDS = 3

# I7: LLR policy ablation
LLR_BUFFER_SIZES = [4, 8, 16, 32]
LLR_RETRY_LIMITS = [1, 3, 5, 10]
I7_BER = 1e-8
I7_DATA_SIZE = 268435456  # 256MB
I7_SEEDS = 3


def run_ns3(args_extra, seed):
    args = f"{A800_ARGS} --RngRun={seed} {args_extra}"
    cmd = f"{NS3_DIR}/ns3 run 'gpu-cluster-sim {args}'"
    try:
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=120, cwd=NS3_DIR
        )
    except subprocess.TimeoutExpired:
        return {"simTimeUs": None, "status": "timeout"}

    output = result.stdout
    sim_time = None
    completed = False
    status = "incomplete"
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
        return {"simTimeUs": None, "status": "timeout"}

    return {"simTimeUs": sim_time, "status": status}


def collect_i5():
    """I5: FEC strength ablation."""
    results = []
    total = len(FEC_T_VALUES) * len(I5_DATA_SIZES) * len(I5_BER_VALUES) * I5_SEEDS
    count = 0

    # Also include BER=0 baseline for each T value
    ber_list = [0] + I5_BER_VALUES

    for t_val in FEC_T_VALUES:
        # For T=0, we still enable FEC but with T=0 correction capability
        fec_args = f"--fecN=544 --fecK=514 --fecT={t_val} --fecEnabled=1"
        if t_val == 0:
            # T=0 with FEC enabled: codeword overhead but no correction
            pass

        for data_size in I5_DATA_SIZES:
            for ber in ber_list:
                for seed in range(1, I5_SEEDS + 1):
                    count += 1
                    size_mb = data_size / (1 << 20)
                    label = f"FEC_T={t_val}"
                    print(f"[I5 {count}/{total + len(FEC_T_VALUES)*len(I5_DATA_SIZES)*len(I5_BER_VALUES)*I5_SEEDS - total}] "
                          f"{label} {size_mb}MB BER={ber} seed={seed}")

                    extra = (
                        f"--dataSize={data_size} --ber={ber} "
                        f"{fec_args} "
                        f"--llrEnabled=1 --llrMode=gobackn --llrRetryLimit=3 --llrBufferSize=1000"
                    )
                    r = run_ns3(extra, seed)
                    results.append({
                        "experiment": "I5",
                        "config": label,
                        "fecT": t_val,
                        "fecN": 544,
                        "fecK": 514,
                        "dataSize": data_size,
                        "dataSizeMB": size_mb,
                        "ber": ber,
                        "seed": seed,
                        "simTimeUs": r["simTimeUs"],
                        "status": r["status"],
                        "llrMode": "gobackn",
                        "llrRetryLimit": 3,
                        "llrBufferSize": 1000,
                    })

    return results


def collect_i7():
    """I7: LLR policy ablation."""
    results = []
    total = (len(LLR_BUFFER_SIZES) + len(LLR_RETRY_LIMITS)) * I7_SEEDS
    count = 0

    # I7a: Buffer size sweep (retry limit fixed at 3)
    for buf_size in LLR_BUFFER_SIZES:
        for seed in range(1, I7_SEEDS + 1):
            count += 1
            label = f"LLR_buf={buf_size}"
            print(f"[I7a {count}/{total}] {label} 256MB BER={I7_BER} seed={seed}")

            extra = (
                f"--dataSize={I7_DATA_SIZE} --ber={I7_BER} "
                f"--fecN=544 --fecK=514 --fecT=15 --fecEnabled=1 "
                f"--llrEnabled=1 --llrMode=gobackn --llrRetryLimit=3 --llrBufferSize={buf_size}"
            )
            r = run_ns3(extra, seed)
            results.append({
                "experiment": "I7_buffer",
                "config": label,
                "dataSize": I7_DATA_SIZE,
                "dataSizeMB": 256,
                "ber": I7_BER,
                "seed": seed,
                "simTimeUs": r["simTimeUs"],
                "status": r["status"],
                "fecN": 544,
                "fecK": 514,
                "fecT": 15,
                "fecEnabled": 1,
                "llrMode": "gobackn",
                "llrRetryLimit": 3,
                "llrBufferSize": buf_size,
            })

    # I7b: Retry limit sweep (buffer size fixed at 1000)
    for retry_limit in LLR_RETRY_LIMITS:
        for seed in range(1, I7_SEEDS + 1):
            count += 1
            label = f"LLR_retryLimit={retry_limit}"
            print(f"[I7b {count}/{total}] {label} 256MB BER={I7_BER} seed={seed}")

            extra = (
                f"--dataSize={I7_DATA_SIZE} --ber={I7_BER} "
                f"--fecN=544 --fecK=514 --fecT=15 --fecEnabled=1 "
                f"--llrEnabled=1 --llrMode=gobackn --llrRetryLimit={retry_limit} --llrBufferSize=1000"
            )
            r = run_ns3(extra, seed)
            results.append({
                "experiment": "I7_retry",
                "config": label,
                "dataSize": I7_DATA_SIZE,
                "dataSizeMB": 256,
                "ber": I7_BER,
                "seed": seed,
                "simTimeUs": r["simTimeUs"],
                "status": r["status"],
                "fecN": 544,
                "fecK": 514,
                "fecT": 15,
                "fecEnabled": 1,
                "llrMode": "gobackn",
                "llrRetryLimit": retry_limit,
                "llrBufferSize": 1000,
            })

    return results


def collect_i8():
    """I8: Unprotected LLR stress sweep (no FEC, BER=1e-7)."""
    results = []
    seeded = len(LLR_BUFFER_SIZES) * I7_SEEDS + len(LLR_RETRY_LIMITS) * I7_SEEDS
    total = seeded
    count = 0

    # I8a: Buffer size sweep (retry limit fixed at 3, no FEC)
    for buf_size in LLR_BUFFER_SIZES:
        for seed in range(1, I7_SEEDS + 1):
            count += 1
            label = f"LLR_buf={buf_size}"
            print(f"[I8a {count}/{total}] {label} 256MB BER=1e-7 noFEC seed={seed}")

            extra = (
                f"--dataSize={I7_DATA_SIZE} --ber=1e-7 "
                f"--fecEnabled=0 "
                f"--llrEnabled=1 --llrMode=gobackn --llrRetryLimit=3 --llrBufferSize={buf_size}"
            )
            r = run_ns3(extra, seed)
            results.append({
                "experiment": "I8_buffer",
                "config": label,
                "dataSize": I7_DATA_SIZE,
                "dataSizeMB": 256,
                "ber": 1e-7,
                "seed": seed,
                "simTimeUs": r["simTimeUs"],
                "status": r["status"],
                "fecEnabled": 0,
                "llrMode": "gobackn",
                "llrRetryLimit": 3,
                "llrBufferSize": buf_size,
            })

    # I8b: Retry limit sweep (buffer size fixed at 1000, no FEC)
    for retry_limit in LLR_RETRY_LIMITS:
        for seed in range(1, I7_SEEDS + 1):
            count += 1
            label = f"LLR_retryLimit={retry_limit}"
            print(f"[I8b {count}/{total}] {label} 256MB BER=1e-7 noFEC seed={seed}")

            extra = (
                f"--dataSize={I7_DATA_SIZE} --ber=1e-7 "
                f"--fecEnabled=0 "
                f"--llrEnabled=1 --llrMode=gobackn --llrRetryLimit={retry_limit} --llrBufferSize=1000"
            )
            r = run_ns3(extra, seed)
            results.append({
                "experiment": "I8_retry",
                "config": label,
                "dataSize": I7_DATA_SIZE,
                "dataSizeMB": 256,
                "ber": 1e-7,
                "seed": seed,
                "simTimeUs": r["simTimeUs"],
                "status": r["status"],
                "fecEnabled": 0,
                "llrMode": "gobackn",
                "llrRetryLimit": retry_limit,
                "llrBufferSize": 1000,
            })

    return results


def main():
    output_dir = f"{NS3_DIR}/configs/results/calibration"
    os.makedirs(output_dir, exist_ok=True)

    only_i8 = "--i8-only" in sys.argv

    if not only_i8:
        # Collect I5
        print("=" * 60)
        print("Experiment I5: FEC Strength Ablation")
        print("=" * 60)
        i5_results = collect_i5()
        i5_path = os.path.join(output_dir, "fec_strength_ablation.json")
        with open(i5_path, "w") as f:
            json.dump(i5_results, f, indent=2)
        print(f"\nSaved {len(i5_results)} results to {i5_path}")

        # Collect I7
        print("\n" + "=" * 60)
        print("Experiment I7: LLR Policy Ablation")
        print("=" * 60)
        i7_results = collect_i7()
        i7_path = os.path.join(output_dir, "llr_policy_ablation.json")
        with open(i7_path, "w") as f:
            json.dump(i7_results, f, indent=2)
        print(f"\nSaved {len(i7_results)} results to {i7_path}")

        # Print summaries
        print("\n" + "=" * 60)
        print("I5 Summary: FEC Strength Ablation")
        print("=" * 60)
        print_summary(i5_results, ["fecT", "dataSizeMB", "ber"])

        print("\n" + "=" * 60)
        print("I7 Summary: LLR Policy Ablation")
        print("=" * 60)
        print("--- Buffer Size Sweep ---")
        i7_buf = [r for r in i7_results if r["experiment"] == "I7_buffer"]
        print_summary(i7_buf, ["llrBufferSize", "ber"])

        print("\n--- Retry Limit Sweep ---")
        i7_retry = [r for r in i7_results if r["experiment"] == "I7_retry"]
        print_summary(i7_retry, ["llrRetryLimit", "ber"])

    # Collect I8
    print("\n" + "=" * 60)
    print("Experiment I8: Unprotected LLR Stress Sweep")
    print("=" * 60)
    i8_results = collect_i8()
    i8_path = os.path.join(output_dir, "llr_unprotected_stress_ablation.json")
    with open(i8_path, "w") as f:
        json.dump(i8_results, f, indent=2)
    print(f"\nSaved {len(i8_results)} results to {i8_path}")

    print("\n--- Buffer Size Sweep ---")
    i8_buf = [r for r in i8_results if r["experiment"] == "I8_buffer"]
    print_summary(i8_buf, ["llrBufferSize", "ber"])

    print("\n--- Retry Limit Sweep ---")
    i8_retry = [r for r in i8_results if r["experiment"] == "I8_retry"]
    print_summary(i8_retry, ["llrRetryLimit", "ber"])

    return 0


def print_summary(results, group_keys):
    if not results:
        print("  No results.")
        return

    summary = {}
    for r in results:
        if r["simTimeUs"] is None:
            continue
        key = tuple(str(r[k]) for k in group_keys)
        if key not in summary:
            summary[key] = []
        summary[key].append(r["simTimeUs"])

    for key in sorted(summary.keys()):
        times = summary[key]
        avg = sum(times) / len(times)
        label = " | ".join(f"{group_keys[i]}={key[i]}" for i in range(len(key)))
        print(f"  {label}: avg={avg:.1f}us n={len(times)}")

    failures = sum(1 for r in results if r["simTimeUs"] is None)
    complete = sum(1 for r in results if r.get("status") == "complete")
    incomplete = sum(1 for r in results if r.get("status") == "incomplete" and r["simTimeUs"] is not None)
    print(f"  Complete: {complete}, Incomplete: {incomplete}, Failed: {failures}")


if __name__ == "__main__":
    sys.exit(main())