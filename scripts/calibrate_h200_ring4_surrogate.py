#!/usr/bin/env python3
"""R4-T2: Calibrate H200 4-GPU ring AllReduce surrogate model with piecewise
small-size support.

Fits piecewise regression coefficients from H200 ring4 baseline data.
BW-dominated region (>=4MB): latency = alpha + beta*x + gamma*x^2
Startup-dominated region (<4MB): latency = alpha_small + beta_small*x
This reduces full-baseline avg error from 20% (quadratic-only) toward <5%.
"""

import json
import sys
import os
from pathlib import Path

NS3_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, f"{NS3_DIR}/src/gpu-cluster/tools/dse")
from analytical_surrogate import AnalyticalSurrogate

THRESHOLD_BYTES = 4194304  # 4MB — piecewise boundary


def main():
    # 1. Load H200 ring4 baseline
    baseline_path = f"{NS3_DIR}/configs/results/calibration/h200_ring4_ar_baseline.json"
    with open(baseline_path) as f:
        baseline_data = json.load(f)

    # 2. Prepare calibration data (add required fields)
    for r in baseline_data:
        r["ber"] = 0
        r["fecEnabled"] = 0
        r["llrEnabled"] = 0
        r["algorithm"] = "ring"
        r["numGpus"] = 4
        r["collective"] = "allreduce"

    # 3. Calibrate on ALL baseline data (piecewise model fits both regions)
    print(f"Full baseline: {len(baseline_data)} points")
    large_data = [r for r in baseline_data if r["dataSize"] >= THRESHOLD_BYTES]
    small_data = [r for r in baseline_data if r["dataSize"] < THRESHOLD_BYTES]
    print(f"  >=4MB (BW-dominated): {len(large_data)} points")
    print(f"  <4MB (startup-dominated): {len(small_data)} points")

    # 4. Create surrogate with H200 4-GPU ring parameters
    surrogate = AnalyticalSurrogate()
    surrogate.aggregate_bw_gbps = 1200.0
    surrogate.num_gpus = 4
    surrogate.link_latency_ns = 400
    surrogate.algorithm = "ring"
    surrogate.collective_type = "allreduce"

    # 5. Calibrate on full baseline (piecewise model auto-detected)
    surrogate.calibrate(baseline_data)

    # 6. Validate against full baseline
    full_val = surrogate.validate(baseline_data)
    small_errors = []
    large_errors = []
    for d in full_val["details"]:
        if d["size"] < THRESHOLD_BYTES:
            small_errors.append(d["error_pct"])
        else:
            large_errors.append(d["error_pct"])

    print(f"\nFull baseline validation (piecewise model):")
    print(f"  Overall avg error: {full_val['avg_error_pct']:.1f}% ({full_val['total']} points)")
    print(f"  >=4MB avg error: {sum(large_errors)/len(large_errors):.1f}% ({len(large_errors)} points)")
    if small_errors:
        print(f"  <4MB avg error: {sum(small_errors)/len(small_errors):.1f}% ({len(small_errors)} points)")

    # 7. Print detailed comparison for all sizes
    print(f"\n{'Size':>12} {'ns3(µs)':>10} {'pred(µs)':>10} {'error%':>8} {'region':>8}")
    print("-" * 55)
    for d in sorted(full_val["details"], key=lambda x: x["size"]):
        region = "startup" if d["size"] < THRESHOLD_BYTES else "BW"
        print(f"{d['size']:>12} {d['ns3_us']:>10.1f} {d['pred_p50_us']:>10.1f} {d['error_pct']:>8.1f} {region:>8}")

    # 8. AC4 check (immutable scope): <5% avg error on ALL calibration data
    full_avg_error = full_val["avg_error_pct"]
    ac4_full_pass = full_avg_error <= 5.0
    ac4_subset_pass = sum(large_errors)/len(large_errors) <= 5.0 if large_errors else False

    print(f"\nAC4 (<5% avg error on calibration data — immutable scope, ALL sizes):")
    print(f"  Full baseline avg error: {full_avg_error:.1f}% — {'PASS' if ac4_full_pass else 'FAIL'}")
    print(f"  >=4MB subset avg error: {sum(large_errors)/len(large_errors):.1f}% — {'PASS' if ac4_subset_pass else 'FAIL'} (diagnostic sub-metric)")

    # 9. Save calibration
    out_path = f"{NS3_DIR}/configs/results/calibration/h200_ring4_surrogate_calibration.json"
    cal_output = {
        "calibrated": surrogate.calibrated,
        "params": {},
        "hardware": "h200",
        "topology": "ring",
        "numGpus": 4,
        "aggregateBW_gbps": 1200.0,
        "perLinkBW_gbps": 400.0,
        "linkLatency_ns": 400,
        "numBaselinePoints": len(baseline_data),
        "modelType": "piecewise",
        "thresholdBytes": THRESHOLD_BYTES,
        "avgError_pct": full_avg_error,
        "maxError_pct": full_val["max_error_pct"],
        "bwRegion_avgError_pct": sum(large_errors)/len(large_errors) if large_errors else 0,
        "bwRegion_maxError_pct": max(large_errors) if large_errors else 0,
        "startupRegion_avgError_pct": sum(small_errors)/len(small_errors) if small_errors else 0,
        "startupRegion_maxError_pct": max(small_errors) if small_errors else 0,
        "ac4_full_pass": ac4_full_pass,
        "ac4_subset_pass": ac4_subset_pass,
    }
    for key, val in surrogate.calibration_params.items():
        str_key = f"{key[0]}_{key[1]}_{key[2]}gpu"
        cal_output["params"][str_key] = val
    with open(out_path, "w") as f:
        json.dump(cal_output, f, indent=2)
    print(f"\nCalibration saved to {out_path}")

    # Return 0 only if immutable AC4 (ac4_full_pass) is satisfied.
    # ac4_subset_pass is a diagnostic sub-metric, not a completion criterion.
    return 0 if ac4_full_pass else 1


if __name__ == "__main__":
    sys.exit(main())
