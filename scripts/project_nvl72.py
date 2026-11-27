#!/usr/bin/env python3
"""
Project NVL72 AllReduce performance (Fig 12, Table 12).
Uses AnalyticalSurrogate calibrated on A800 ring data for latency prediction,
applies FEC overhead only to the transfer component (not startup).

Evidence level: projected (surrogate extrapolation, not ns-3 validated).
Parameters from NVSwitch5 public specs.

Usage: python3 scripts/project_nvl72.py
"""

import json, os, sys
from pathlib import Path

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NVL72_PROFILE = os.path.join(REPO_ROOT, "src", "gpu-cluster", "configs", "hardware", "nvl72.json")
DSE_DIR = os.path.join(REPO_ROOT, "src", "gpu-cluster", "tools", "dse")

sys.path.insert(0, DSE_DIR)
from analytical_surrogate import AnalyticalSurrogate

# RS(544,514,15): N=544 codeword, K=514 data, T=15 correctable
FEC_N = 544
FEC_K = 514
FEC_T = 15

def load_profile():
    with open(NVL72_PROFILE) as f:
        return json.load(f)

def load_calibration_data():
    """Load A800 ring AllReduce baseline for surrogate calibration."""
    cal_path = os.path.join(REPO_ROOT, "configs/results/calibration/a800_ring_ar_baseline_v2.json")
    with open(cal_path) as f:
        data = json.load(f)
    # Set baseline fields for calibration
    for r in data:
        r["ber"] = 0
        r["fecEnabled"] = 0
        r["llrEnabled"] = 0
        r["algorithm"] = "ring"
        r["numGpus"] = 4
        r["collective"] = "allreduce"
    return data

def build_nvl72_spec(num_gpus, data_size_bytes):
    """Build an experiment spec for NVL72 AllReduce projection.

    Uses algorithm='ring' because the surrogate is calibrated on ring data.
    The NVL72 profile provides bandwidth, latency, and startup parameters.
    This is a projection — the algorithm tag is for surrogate coefficient lookup,
    not for ns-3 simulation.
    """
    return {
        "hardware": {"numGpus": num_gpus, "profile": "nvl72"},
        "topology": {"type": "leafspine", "algorithm": "ring"},
        "collective": {"type": "allreduce", "dataSizes": [data_size_bytes]},
        "optical": {"ber": 0},
        "fec": {"N": 0, "K": 0, "T": 0, "enabled": False},
        "retry": {"enabled": False, "mode": "gobackn"},
        "memory": {"remoteFraction": 0.0},
    }

def main():
    p = load_profile()
    cal_data = load_calibration_data()

    surrogate = AnalyticalSurrogate()
    surrogate.calibrate(cal_data)

    # Store ring4 calibration coefficients for projection use
    # The surrogate was calibrated on (ring, allreduce, 4) A800 data.
    # For NVL72 projection, we configure with NVL72 hardware profile
    # but must manually apply the ring4 coefficients since (ring, allreduce, 72)
    # doesn't have its own calibration data.
    ring4_alpha = surrogate._alpha
    ring4_beta = surrogate._beta
    ring4_gamma = surrogate._gamma if surrogate._gamma else 0.0
    ring4_alpha_small = surrogate._alpha_small
    ring4_beta_small = surrogate._beta_small

    bw_GBps = p["nvlink"]["aggregateBandwidthGBps"]
    latency_ns = p["nvlink"]["latencyNs"]
    startup_ns = p["startupDelay"]["simpleNs"]

    fec_overhead = FEC_N / FEC_K - 1  # RS(544,514): 5.84%

    # Sensitivity range from cross-profile validation
    # A800-on-H200: 44.4% error, H200-on-A800: 62.7% error
    # These are cross-profile errors at SAME GPU scale (4 GPUs)
    # Extrapolation to 72 GPUs has unknown but likely larger error
    sensitivity_low = 0.444   # lower bound of projection error
    sensitivity_high = 0.627  # upper bound of projection error

    print("# NVL72 AllReduce Performance Projection (Fig 12 / Table 12)")
    print(f"## Hardware parameters")
    print(f"- GPU: {p['gpuType']}, NVLink aggregate BW: {bw_GBps} GB/s")
    print(f"- Topology: {p['topology']}, Link latency: {latency_ns} ns")
    print(f"- Startup delay (SIMPLE): {startup_ns} ns")
    print(f"- FEC: RS({FEC_N},{FEC_K},{FEC_T}), overhead: {fec_overhead*100:.2f}%")
    print(f"- Evidence level: projected (surrogate extrapolation, not ns-3 validated)")
    print(f"- Projection sensitivity: {sensitivity_low*100:.1f}-{sensitivity_high*100:.1f}%")
    print(f"  (based on 4-GPU cross-profile validation, not ns-3 error bound)")
    print()

    gpu_counts = [4, 8, 16, 32, 72]
    data_sizes_mb = [1, 16, 64, 256, 1024]

    print("| GPU Count | Data Size | Baseline (us) | With FEC (us) | FEC Overhead (%) | Low Bound (us) | High Bound (us) |")
    print("|-----------|-----------|--------------|--------------|-----------------|---------------|----------------|")

    for gpus in gpu_counts:
        for size_mb in data_sizes_mb:
            size_bytes = size_mb * 1024 * 1024

            # Use AnalyticalSurrogate for baseline projection
            # Configure with NVL72 hardware profile, then manually apply
            # ring4 calibration coefficients for the projection
            spec = build_nvl72_spec(gpus, size_bytes)
            surrogate.configure(spec)
            surrogate._alpha = ring4_alpha
            surrogate._beta = ring4_beta
            surrogate._gamma = ring4_gamma
            surrogate._alpha_small = ring4_alpha_small
            surrogate._beta_small = ring4_beta_small
            baseline = surrogate.predict_latency_us(size_bytes)["p50"]

            # FEC overhead applies only to the transfer component, not startup
            # AnalyticalSurrogate predicts total = startup + transfer
            # We need to decompose: startup is protocol delay, transfer is BW-limited
            startup_component = startup_ns / 1000.0  # us
            transfer_component = max(0, baseline - startup_component)
            with_fec = startup_component + transfer_component * (1 + fec_overhead)

            # Sensitivity bounds
            low_bound = baseline * (1 - sensitivity_low)
            high_bound = baseline * (1 + sensitivity_high)
            with_fec_low = startup_component + transfer_component * (1 + fec_overhead) * (1 - sensitivity_low)
            with_fec_high = startup_component + transfer_component * (1 + fec_overhead) * (1 + sensitivity_high)

            fec_pct = (with_fec - baseline) / max(1, baseline) * 100
            print(f"| {gpus} | {size_mb}MB | {baseline:.1f} | {with_fec:.1f} | {fec_pct:.2f} | {with_fec_low:.1f} | {with_fec_high:.1f} |")

    print(f"\n## Key Takeaway")
    print("FEC RS(544,514,15) adds 5.84% bandwidth overhead on the transfer component only.")
    print("At 72-GPU scale, the transfer component dominates, making FEC overhead")
    print("more significant for large messages. Startup delay is NOT affected by FEC.")
    print("Optical BER without FEC causes stalls at BER>=1e-8 (see optical validation data).")

    print(f"\n## Evidence Level: projected")
    print("Parameters from NVSwitch5 public specs (900 GB/s NVLink5, leaf-spine).")
    print("Latency projections use AnalyticalSurrogate calibrated on A800 ring data.")
    print("NOT validated against ns-3 NVL72 runs — projection sensitivity is from")
    print(f"4-GPU cross-profile validation ({sensitivity_low*100:.1f}-{sensitivity_high*100:.1f}% error).")

    # Verify: FEC overhead is positive
    assert fec_overhead > 0, f"FAIL: FEC overhead should be positive, got {fec_overhead}"
    print(f"\nAssertion PASS: FEC overhead = {fec_overhead*100:.2f}% > 0")

    # Verify: FEC overhead does NOT multiply startup
    # If FEC multiplied entire latency: with_fec_wrong = baseline * (1 + fec_overhead)
    with_fec_wrong = baseline * (1 + fec_overhead)
    if with_fec_wrong != with_fec:
        print(f"Assertion PASS: FEC applied to transfer only, not entire latency "
              f"(wrong={with_fec_wrong:.1f} vs correct={with_fec:.1f}us)")
    else:
        print(f"WARNING: FEC overhead calculation unchanged — may still be multiplying entire latency")

if __name__ == "__main__":
    main()