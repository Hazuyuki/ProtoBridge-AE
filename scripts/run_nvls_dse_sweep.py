#!/usr/bin/env python3
"""Run NVLS DSE sweep with hierarchical pruning (task27, AC-8).

Uses H200 NVLS calibration data for the surrogate, then runs
ns-3 evaluation on the retained configurations.
"""

import json
import sys
import os
import time
from pathlib import Path

NS3_DIR = Path("/share_data/zhuyu/ns-3.47")
sys.path.insert(0, str(NS3_DIR / "src/gpu-cluster/tools/dse"))
from analytical_surrogate import AnalyticalSurrogate
from hierarchical_evaluator import HierarchicalEvaluator
from dse_driver import DSEDriver, generate_sweep_specs, compute_config_hash


def load_nvls_surrogate():
    """Load H200 NVLS-calibrated surrogate."""
    cal_path = NS3_DIR / "configs/results/calibration/h200_nvls_ar_baseline.json"
    with open(cal_path) as f:
        cal_data = json.load(f)
    for r in cal_data:
        r["ber"] = 0
        r["fecEnabled"] = 0
        r["llrEnabled"] = 0
        r["algorithm"] = "nvls"
        r["numGpus"] = 8
        r["collective"] = "allreduce"

    surrogate = AnalyticalSurrogate()
    surrogate.aggregate_bw_gbps = 900 * 8  # H200 NVLS: 900 GB/s aggregate → 7200 Gbps
    surrogate.num_gpus = 8
    surrogate.algorithm = "nvls"
    surrogate.calibrate(cal_data)
    print(f"NVLS surrogate calibrated: alpha_small={surrogate._alpha_small}, "
          f"beta={surrogate._beta:.4f}")
    return surrogate, cal_data


def generate_nvls_sweep(data_size, quick=True):
    """Generate NVLS DSE sweep configurations."""
    if quick:
        ber_levels = [0, 1e-8, 1e-5]
        remote_fracs = [0.0, 0.5]
    else:
        ber_levels = [0, 1e-9, 1e-8, 1e-7, 1e-5, 1e-4]
        remote_fracs = [0.0, 0.3, 0.5, 0.75]

    sweep_params = {
        "base": {
            "hardware": {"numGpus": 8, "profile": "h200"},
            "topology": {"type": "switched", "algorithm": "nvls"},
            "collective": {"type": "allreduce", "dataSizes": [data_size]},
            "fec": {"N": 0, "K": 0, "T": 0},
            "retry": {"enabled": False, "mode": "gobackn"},
            "memory": {"remoteFraction": 0.0},
        },
        "sweep": {
            "optical.ber": ber_levels,
            "fec.N": [0, 544],
            "retry.enabled": [False, True],
            "retry.mode": ["gobackn", "sack"],
            "memory.remoteFraction": remote_fracs,
        },
    }

    specs = generate_sweep_specs(sweep_params)
    for spec in specs:
        spec["collective"]["dataSizes"] = [data_size]
        fec = spec.get("fec", {})
        if fec.get("N") == 544:
            fec["K"] = 514
            fec["T"] = 15
            fec["enabled"] = True
        elif fec.get("N") == 0:
            fec["K"] = 0
            fec["T"] = 0
            fec["enabled"] = False

    return specs


def run_nvls_sweep(data_size_mb=256, quick=True, pruning_threshold=20.0, timeout=120):
    """Run NVLS DSE sweep with hierarchical pruning."""
    data_size = data_size_mb << 20
    output_dir = NS3_DIR / f"configs/results/dse/nvls_sweep_{data_size_mb}mb"
    os.makedirs(output_dir, exist_ok=True)

    start_time = time.time()

    # Load surrogate
    print("\n=== Step 1: Load NVLS-Calibrated Surrogate ===")
    surrogate, cal_data = load_nvls_surrogate()

    # Generate configs
    print(f"\n=== Step 2: Generate NVLS DSE Configurations ({data_size_mb}MB) ===")
    specs = generate_nvls_sweep(data_size, quick=quick)
    print(f"Generated {len(specs)} configurations")

    # Predict + prune
    print(f"\n=== Step 3: Surrogate Prediction + Pruning (threshold={pruning_threshold}%) ===")
    evaluator = HierarchicalEvaluator(surrogate, None,
                                       pruning_threshold_pct=pruning_threshold)
    predictions = evaluator.predict_all(specs, data_size=data_size)
    retained, pruned = evaluator.prune(predictions)

    pruning_ratio = len(pruned) / max(1, len(predictions)) * 100
    print(f"Retained: {len(retained)}, Pruned: {len(pruned)} ({pruning_ratio:.1f}%)")

    # ns-3 evaluation
    print(f"\n=== Step 4: ns-3 Evaluation of {len(retained)} Retained Configs ===")
    driver = DSEDriver(output_dir)
    retained_specs = [p.get("spec", {}) for p in retained if p.get("spec")]

    ns3_results = driver.run_sweep(retained_specs, timeout=timeout)
    successful = [r for r in ns3_results if r.get("status") == "success"]
    print(f"ns-3 evaluation: {len(successful)}/{len(ns3_results)} successful")

    # Mispruning check
    print(f"\n=== Step 5: Mispruning Check ===")
    objective_mispruned = 0
    if successful:
        best_ns3 = min(r.get("simTimeUs", float("inf"))
                       for r in successful
                       if r.get("simTimeUs", 0) > 0)
        threshold = best_ns3 * 1.15

        pruned_specs = [p.get("spec", {}) for p in pruned if p.get("spec")]
        if pruned_specs:
            print(f"Running ns-3 on {len(pruned_specs)} pruned configs...")
            pruned_ns3 = driver.run_sweep(pruned_specs, timeout=timeout)
            pruned_successful = [r for r in pruned_ns3
                                  if r.get("status") == "success"
                                  and r.get("simTimeUs", 0) > 0]
            mispruned = [r for r in pruned_successful
                         if r.get("simTimeUs", float("inf")) <= threshold]
            objective_mispruned = len(mispruned)
            print(f"Mispruned configs: {len(mispruned)} (threshold={threshold:.1f}us)")
    else:
        best_ns3 = None

    # Surrogate accuracy
    val_result = surrogate.validate(cal_data)

    # Summary
    pruning_ok = pruning_ratio >= 15.0
    accuracy_ok = val_result["avg_error_pct"] <= 20.0
    mispruning_ok = objective_mispruned == 0
    overall = pruning_ok and accuracy_ok and mispruning_ok

    elapsed = time.time() - start_time

    output = {
        "platform": "h200_nvls",
        "dataSizeBytes": data_size,
        "dataSizeMB": data_size_mb,
        "totalConfigs": len(specs),
        "retained": len(retained),
        "pruned": len(pruned),
        "pruningRatioPct": pruning_ratio,
        "ns3Successful": len(successful) if successful else 0,
        "ns3Total": len(ns3_results),
        "objectiveMisprunedCount": objective_mispruned,
        "surrogateAvgErrorPct": val_result["avg_error_pct"],
        "surrogateMaxErrorPct": val_result["max_error_pct"],
        "bestNs3LatencyUs": best_ns3,
        "wallClockSec": round(elapsed, 1),
        "passed": overall,
    }

    result_path = output_dir / "nvls_sweep_results.json"
    with open(result_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {result_path}")
    print(f"Wall-clock time: {elapsed:.1f}s ({elapsed/60:.1f}min)")
    print(f"Verdict: {'PASS' if overall else 'FAIL'}")

    return 0 if overall else 1


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-size-mb", type=int, default=256)
    parser.add_argument("--quick", action="store_true", default=True)
    parser.add_argument("--full", action="store_true", help="Full sweep (more BER/fracs)")
    parser.add_argument("--pruning-threshold", type=float, default=20.0)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    sys.exit(run_nvls_sweep(
        data_size_mb=args.data_size_mb,
        quick=not args.full,
        pruning_threshold=args.pruning_threshold,
        timeout=args.timeout,
    ))
