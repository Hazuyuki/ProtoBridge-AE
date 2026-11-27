#!/usr/bin/env python3
"""Compare simulated vs real NCCL measurements for a given platform.

AC-5.2 verification: every data point must deviate <= 15% from real NCCL.

Usage:
  python3 scripts/compare_sim_vs_real.py --platform a800 --collective allreduce --topology ring
"""

import argparse
import json
import subprocess
import sys
import os

NS3_DIR = "/share_data/zhuyu/ns-3.47"
BIN = f"{NS3_DIR}/build/scratch/ns3.47-gpu-cluster-sim"
REF_DIR = f"{NS3_DIR}/src/gpu-cluster/configs/reference"
HW_DIR = f"{NS3_DIR}/src/gpu-cluster/configs/hardware"

MAX_DEVIATION = 15.0  # percent


def load_hw_config(platform):
    path = os.path.join(HW_DIR, f"{platform}.json")
    with open(path) as f:
        return json.load(f)


def load_ref_data(platform, collective, num_gpus):
    ref_file = f"{REF_DIR}/{platform}-{num_gpus}gpu-{collective}.json"
    with open(ref_file) as f:
        data = json.load(f)
    return {int(k): v for k, v in data["measurements"].items()}


def run_sim(hw, collective, num_gpus, data_size):
    nvlink = hw.get("nvlink", hw.get("metaxlink", {}))
    bw_gbps = nvlink.get("perLinkEffectiveBandwidthGBps", 25) * 8
    startup = hw.get("startupDelay", {})
    ll_threshold = startup.get("llThreshold", 8192)
    ll128_threshold = startup.get("ll128Threshold", 2097152)
    spray_chunk = hw.get("sprayChunkSize", 4096)
    num_lanes = hw.get("numLanes", nvlink.get("lanesPerGpu", 1))
    compute_delay = hw.get("perStepComputeDelayNs", 0)

    cmd = (
        f"{BIN} --topology=ring --collective={collective} --numGpus={num_gpus}"
        f" --dataSize={data_size} --protocolModel={hw.get('protocolModel', 'ns3::NcclProtocolModel')}"
        f" --bandwidth={bw_gbps} --latency={nvlink.get('latencyNs', 500)}"
        f" --startupLL={startup.get('llNs', 55000)} --startupLL128={startup.get('ll128Ns', 55000)}"
        f" --startupSIMPLE={startup.get('simpleNs', 75000)}"
        f" --startupPerGpuNs={startup.get('perGpuNs', 1500)}"
        f" --llThreshold={ll_threshold} --ll128Threshold={ll128_threshold}"
        f" --algorithm=ring --numLanes={num_lanes} --sprayChunkSize={spray_chunk}"
        f" --perStepComputeDelay={compute_delay}"
    )
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=180)
    for line in result.stdout.split("\n"):
        if "simTimeUs=" in line:
            return float(line.split("simTimeUs=")[1].strip())
    return None


def main():
    parser = argparse.ArgumentParser(description="Compare sim vs real NCCL measurements")
    parser.add_argument("--platform", required=True, help="Hardware platform (a800, h200, c550)")
    parser.add_argument("--collective", default="allreduce")
    parser.add_argument("--topology", default="ring")
    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--max-deviation", type=float, default=MAX_DEVIATION,
                        help="Max allowed deviation percent (default 15)")
    args = parser.parse_args()

    hw = load_hw_config(args.platform)
    ref = load_ref_data(args.platform, args.collective, args.num_gpus)
    sizes = sorted(ref.keys())

    results = []
    all_pass = True
    for sz in sizes:
        sim = run_sim(hw, args.collective, args.num_gpus, sz)
        ref_val = ref[sz]
        if sim is None:
            print(f"FAIL: {sz} bytes - simulation did not produce result")
            all_pass = False
            continue
        deviation = abs(sim - ref_val) / ref_val * 100
        status = "PASS" if deviation <= args.max_deviation else "FAIL"
        if status == "FAIL":
            all_pass = False
        results.append({
            "dataSizeBytes": sz,
            "simTimeUs": sim,
            "refTimeUs": ref_val,
            "deviationPercent": round(deviation, 2),
            "status": status,
        })
        label = f"{sz/1024:.0f}KB" if sz < 1048576 else f"{sz/1048576:.0f}MB"
        print(f"  {label}: sim={sim:.1f}µs ref={ref_val:.1f}µs dev={deviation:.1f}% [{status}]")

    avg_dev = sum(r["deviationPercent"] for r in results) / len(results)
    max_dev = max(r["deviationPercent"] for r in results)
    print(f"\nAvg deviation: {avg_dev:.1f}%  Max deviation: {max_dev:.1f}%")
    print(f"AC-5.2 result: {'PASS' if all_pass else 'FAIL'} (max deviation <= {args.max_deviation}%)")

    output = {
        "platform": args.platform,
        "collective": args.collective,
        "topology": args.topology,
        "numGpus": args.num_gpus,
        "ll128_threshold": hw.get("startupDelay", {}).get("ll128Threshold", 2097152),
        "avgDeviationPercent": round(avg_dev, 2),
        "maxDeviationPercent": round(max_dev, 2),
        "maxAllowedDeviationPercent": args.max_deviation,
        "ac52Result": "PASS" if all_pass else "FAIL",
        "points": results,
    }

    out_path = f"{NS3_DIR}/configs/results/calibration/{args.platform}_ring_ar_baseline_v2.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Baseline written to: {out_path}")

    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()