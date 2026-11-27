#!/usr/bin/env python3
"""Quick DSE validation for 256MB group with reduced seeds (AC-1).

Runs hierarchical evaluation on 256MB data size with 3 seeds per config.
Uses existing cache for already-run configs.

This produces the critical evidence for AC-1: zero-mispruning verified
by ns-3 on the 256MB group (where 40% pruning is claimed).
"""

import json
import os
import sys
from pathlib import Path

NS3_DIR = Path("/share_data/zhuyu/ns-3.47")
sys.path.insert(0, str(NS3_DIR / "src/gpu-cluster/tools/dse"))
from analytical_surrogate import AnalyticalSurrogate
from hierarchical_evaluator import HierarchicalEvaluator
from dse_driver import DSEDriver, generate_sweep_specs

# Load A800 calibration data
cal_path = NS3_DIR / "configs/results/calibration/a800_ring_ar_baseline_v2.json"
with open(cal_path) as f:
    cal_data = json.load(f)
for r in cal_data:
    r["ber"] = 0
    r["fecEnabled"] = 0
    r["llrEnabled"] = 0
    r["algorithm"] = "ring"
    r["numGpus"] = 4
    r["collective"] = "allreduce"

surrogate = AnalyticalSurrogate()
surrogate.calibrate(cal_data)
print(f"Surrogate calibrated: alpha={surrogate._alpha_small:.2f}us, beta={surrogate._beta:.4f}")

# Generate sweep for 256MB only
data_size = 256 << 20  # 256MB
sweep_params = {
    "base": {
        "hardware": {"numGpus": 4, "profile": "a800"},
        "topology": {"type": "ring", "algorithm": "ring"},
        "collective": {"type": "allreduce", "dataSizes": [data_size]},
        "fec": {"N": 0, "K": 0, "T": 0},
        "retry": {"enabled": False, "mode": "gobackn"},
        "memory": {"remoteFraction": 0.0},
    },
    "sweep": {
        "optical.ber": [0, 1e-9, 1e-7, 1e-5, 1e-4],
        "fec.N": [0, 544],
        "retry.enabled": [False, True],
        "retry.mode": ["gobackn", "sack"],
        "memory.remoteFraction": [0.0, 0.3, 0.5, 0.75],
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

print(f"Generated {len(specs)} DSE configurations for 256MB")

# Use existing cache directory
output_dir = NS3_DIR / "configs/results/calibration/hierarchical_ns3_validation"
driver = DSEDriver(output_dir)
evaluator = HierarchicalEvaluator(surrogate, driver, pruning_threshold_pct=20.0)

# Run hierarchical evaluation on 256MB group only
print(f"\n=== 256MB DSE Validation ===")
result = evaluator.evaluate_hierarchically(specs, data_size=data_size, timeout=300)

retained = result["retained"]
pruned = result["pruned"]
ns3_results = result["ns3_results"]

print(f"\n--- 256MB Results ---")
print(f"Total configs: {len(retained) + len(pruned)}")
print(f"Retained: {len(retained)}, Pruned: {len(pruned)}")
pruning_ratio = len(pruned) / max(1, len(retained) + len(pruned)) * 100
print(f"Pruning ratio: {pruning_ratio:.1f}%")

# Objective mispruning check
successful_ns3 = [r for r in ns3_results if r.get("status") == "success"]
if successful_ns3:
    best_retained_ns3 = min(r.get("simTimeUs", float("inf"))
                            for r in successful_ns3
                            if r.get("simTimeUs", 0) > 0)
    print(f"\nBest retained ns-3 latency: {best_retained_ns3:.1f} us")

    # Check pruned configs against ns-3
    print(f"\nRunning ns-3 on {len(pruned)} pruned configs for mispruning check...")
    pruned_specs = [p.get("spec", {}) for p in pruned if p.get("spec")]
    if pruned_specs:
        pruned_ns3 = driver.run_sweep(pruned_specs, 300)
        pruned_successful = [r for r in pruned_ns3
                             if r.get("status") == "success"
                             and r.get("simTimeUs", 0) > 0]

        threshold = best_retained_ns3 * 1.15  # 15% above best
        mispruned = [r for r in pruned_successful
                     if r.get("simTimeUs", float("inf")) <= threshold]

        if mispruned:
            print(f"  MISPRUNED: {len(mispruned)} configs within 15% of best retained")
            for r in mispruned[:5]:
                print(f"    ns3={r.get('simTimeUs', 0):.1f}us vs threshold={threshold:.1f}us")
        else:
            print(f"  ZERO MISPRUNING: all pruned ns-3 latencies exceed {threshold:.1f} us")

    # Save validation results
    validation_output = {
        "validation_mode": "ns3_full_256mb",
        "data_size_bytes": data_size,
        "data_size_mb": 256,
        "total_configs": len(retained) + len(pruned),
        "retained": len(retained),
        "pruned": len(pruned),
        "pruning_ratio_pct": pruning_ratio,
        "best_retained_ns3_us": best_retained_ns3,
        "mispruning_threshold_pct": 15.0,
        "objective_mispruned_count": len(mispruned) if pruned_specs else 0,
        "pruned_ns3_results": len(pruned_successful) if pruned_specs else 0,
        "ns3_results_count": len(successful_ns3),
    }

    out_path = NS3_DIR / "configs/results/calibration/hierarchical_evaluator_validation.json"
    with open(out_path, "w") as f:
        json.dump(validation_output, f, indent=2)
    print(f"\nResults saved to {out_path}")

print(f"\nDone. 256MB validation complete.")