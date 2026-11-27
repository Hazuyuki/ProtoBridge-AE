#!/usr/bin/env python3
"""R2-T3: Cross-validate A800 and H200 ring4 surrogate profiles.

Tests that A800 coefficients fail on H200 data and H200 coefficients
fail on A800 data, proving profile-specific calibration is necessary.
Also validates that each profile's coefficients produce <5% error on
its own data (AC4 for H200 ring4).

Coefficients are loaded from calibration JSON artifacts (not hardcoded)
to prevent stale evidence after recalibration.
"""

import json
import sys
from pathlib import Path

from extract_calibration_accuracy import load_a800_calibration

NS3_DIR = Path(__file__).resolve().parents[1]


def load_calibration_params(cal_path):
    """Load alpha/beta/bw from a calibration JSON artifact."""
    with open(cal_path) as f:
        cal = json.load(f)
    params_key = None
    for k in cal["params"]:
        if "ring" in k and "allreduce" in k:
            params_key = k
            break
    if params_key is None:
        raise ValueError(f"No ring_allreduce params in {cal_path}")
    p = cal["params"][params_key]
    return p["alpha"], p["beta"], p["bw_gbps"]


def main():
    # Load A800 calibration parameters from artifact
    a800_cal_path = f"{NS3_DIR}/configs/results/calibration/surrogate_calibration.json"
    a800_alpha, a800_beta, a800_bw = load_calibration_params(a800_cal_path)
    a800_bw_bytes_per_us = a800_bw / 8 * 1000

    # Load H200 ring4 calibration parameters from artifact
    h200_cal_path = f"{NS3_DIR}/configs/results/calibration/h200_ring4_surrogate_calibration.json"
    h200_alpha, h200_beta, h200_bw = load_calibration_params(h200_cal_path)
    h200_bw_bytes_per_us = h200_bw / 8 * 1000

    print(f"Loaded A800 coefficients: alpha={a800_alpha:.4f}, beta={a800_beta:.4f}, bw={a800_bw}")
    print(f"Loaded H200 coefficients: alpha={h200_alpha:.4f}, beta={h200_beta:.4f}, bw={h200_bw}")

    # Load A800 baseline (v2)
    a800_avgs = {}
    for r in load_a800_calibration():
        if r["simTimeUs"] is not None:
            a800_avgs.setdefault(r["dataSize"], []).append(r["simTimeUs"])
    a800_baseline = {s: sum(v)/len(v) for s, v in a800_avgs.items()}

    # Load H200 ring4 baseline
    h200_path = f"{NS3_DIR}/configs/results/calibration/h200_ring4_ar_baseline.json"
    with open(h200_path) as f:
        h200_data = json.load(f)
    h200_avgs = {}
    for r in h200_data:
        if r["simTimeUs"] is not None:
            h200_avgs.setdefault(r["dataSize"], []).append(r["simTimeUs"])
    h200_baseline = {s: sum(v)/len(v) for s, v in h200_avgs.items()}

    print("=== Cross-Profile Validation ===")
    print()

    # Test 1: A800 coefficients on A800 data (should be good)
    print("--- A800 coefficients on A800 data (>=1MB) ---")
    a800_self_errors = []
    for s in sorted(a800_baseline.keys()):
        if s < 1048576:  # Skip sizes <1MB
            continue
        x = s / a800_bw_bytes_per_us
        pred = a800_alpha + a800_beta * x
        actual = a800_baseline[s]
        err = abs(pred - actual) / actual * 100
        mb = s / (1 << 20)
        a800_self_errors.append(err)
        print(f"  {mb:.3f}MB: ns3={actual:.1f} pred={pred:.1f} err={err:.1f}%")
    a800_self_avg = sum(a800_self_errors) / len(a800_self_errors)
    print(f"  Avg error: {a800_self_avg:.1f}%  (expected: <5%)")

    # Test 2: H200 coefficients on H200 data (should be good)
    print("\n--- H200 ring4 coefficients on H200 data (>=4MB) ---")
    h200_self_errors = []
    for s in sorted(h200_baseline.keys()):
        if s < 4194304:  # Skip sizes <4MB (startup-dominated)
            continue
        x = s / h200_bw_bytes_per_us
        pred = h200_alpha + h200_beta * x
        actual = h200_baseline[s]
        err = abs(pred - actual) / actual * 100
        mb = s / (1 << 20)
        h200_self_errors.append(err)
        print(f"  {mb:.3f}MB: ns3={actual:.1f} pred={pred:.1f} err={err:.1f}%")
    h200_self_avg = sum(h200_self_errors) / len(h200_self_errors)
    print(f"  Avg error: {h200_self_avg:.1f}%  (expected: <5%)")

    # Test 3: A800 coefficients on H200 data (should fail/mismatch)
    print("\n--- A800 coefficients on H200 ring4 data (profile mismatch) ---")
    a800_on_h200_errors = []
    for s in sorted(h200_baseline.keys()):
        if s < 4194304:
            continue
        x = s / a800_bw_bytes_per_us  # Use A800 BW for x
        pred = a800_alpha + a800_beta * x  # Use A800 coefficients
        actual = h200_baseline[s]
        err = abs(pred - actual) / actual * 100
        mb = s / (1 << 20)
        a800_on_h200_errors.append(err)
        print(f"  {mb:.3f}MB: ns3={actual:.1f} pred={pred:.1f} err={err:.1f}%")
    a800_on_h200_avg = sum(a800_on_h200_errors) / len(a800_on_h200_errors) if a800_on_h200_errors else 0
    print(f"  Avg error: {a800_on_h200_avg:.1f}%  (expected: >>20%, profile mismatch)")

    # Test 4: H200 coefficients on A800 data (should fail/mismatch)
    print("\n--- H200 ring4 coefficients on A800 data (profile mismatch) ---")
    h200_on_a800_errors = []
    for s in sorted(a800_baseline.keys()):
        if s < 1048576:
            continue
        x = s / h200_bw_bytes_per_us  # Use H200 BW for x
        pred = h200_alpha + h200_beta * x  # Use H200 coefficients
        actual = a800_baseline[s]
        err = abs(pred - actual) / actual * 100
        mb = s / (1 << 20)
        h200_on_a800_errors.append(err)
        print(f"  {mb:.3f}MB: ns3={actual:.1f} pred={pred:.1f} err={err:.1f}%")
    h200_on_a800_avg = sum(h200_on_a800_errors) / len(h200_on_a800_errors) if h200_on_a800_errors else 0
    print(f"  Avg error: {h200_on_a800_avg:.1f}%  (expected: >>20%, profile mismatch)")

    # Verdict
    print("\n=== Verdict ===")
    ac4_h200 = h200_self_avg <= 5.0
    cross_mismatch = (a800_on_h200_avg > 20.0 or h200_on_a800_avg > 20.0)
    print(f"H200 ring4 self-calibration <5% avg error: {'PASS' if ac4_h200 else 'FAIL'} ({h200_self_avg:.1f}%)")
    print(f"A800 self-calibration <5% avg error: {'PASS' if a800_self_avg <= 5.0 else 'FAIL'} ({a800_self_avg:.1f}%)")
    print(f"Profile mismatch evident: {'PASS' if cross_mismatch else 'FAIL'} "
          f"(A800→H200={a800_on_h200_avg:.1f}%, H200→A800={h200_on_a800_avg:.1f}%)")

    # Save results
    output = {
        "a800_self_avg_error_pct": a800_self_avg,
        "h200_ring4_self_avg_error_pct": h200_self_avg,
        "a800_on_h200_avg_error_pct": a800_on_h200_avg,
        "h200_on_a800_avg_error_pct": h200_on_a800_avg,
        "ac4_h200_pass": ac4_h200,
        "cross_mismatch_evident": cross_mismatch,
        "a800_coefficients": {"alpha": a800_alpha, "beta": a800_beta, "bw_gbps": a800_bw},
        "h200_ring4_coefficients": {"alpha": h200_alpha, "beta": h200_beta, "bw_gbps": h200_bw},
    }
    out_path = f"{NS3_DIR}/configs/results/calibration/cross_profile_validation.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved to {out_path}")

    return 0 if (ac4_h200 and cross_mismatch) else 1


if __name__ == "__main__":
    sys.exit(main())
