#!/usr/bin/env python3
"""Validate hierarchical evaluator pruning and accuracy.

Two modes:
1. Default (--no-ns3-validate): surrogate-only verification (circle-checking)
   - Checks pruning ratio and surrogate self-consistency
   - Does NOT verify pruning against actual ns-3 results
   - Prints warning that this is not real validation

2. Full validation (--ns3-validate): real ns-3 verification
   - Passes a real DSEDriver to HierarchicalEvaluator
   - Runs evaluate_hierarchically() on all data-size groups
   - Defines mispruning as objective-based: no pruned config's ns-3 latency
     within 15% of best retained ns-3 latency for the same data size
   - This is the ONLY valid path for claiming "zero-mispruning verified by ns-3"
"""

import argparse
import json
import sys
import os
from pathlib import Path

NS3_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NS3_DIR / "src/gpu-cluster/tools/dse"))
from analytical_surrogate import AnalyticalSurrogate
from hierarchical_evaluator import HierarchicalEvaluator
from dse_driver import DSEDriver, generate_sweep_specs, compute_config_hash


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ns3-validate", action="store_true",
                        help="Run full ns-3 validation (slow, requires simulator)")
    parser.add_argument("--no-ns3-validate", action="store_true",
                        help="Run surrogate-only verification (fast, NOT real validation)")
    parser.add_argument("--timeout", type=int, default=120,
                        help="Timeout per ns-3 run in seconds (default: 120)")
    parser.add_argument("--mispruning-threshold", type=float, default=15.0,
                        help="Mispruning threshold: pruned config within X%% of best retained (default: 15)")
    return parser.parse_args()


def generate_sweep():
    """Generate DSE sweep configurations across 3 data sizes."""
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
    print(f"Surrogate calibrated: alpha={surrogate._alpha_small:.2f}us, "
          f"beta={surrogate._beta:.4f}")

    all_specs = []
    for data_size in [1 << 20, 16 << 20, 256 << 20]:  # 1MB, 16MB, 256MB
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
        size_specs = generate_sweep_specs(sweep_params)
        for spec in size_specs:
            spec["collective"]["dataSizes"] = [data_size]
        all_specs.extend(size_specs)

    specs = all_specs

    # Fix FEC K/T when N=544
    for spec in specs:
        fec = spec.get("fec", {})
        if fec.get("N") == 544:
            fec["K"] = 514
            fec["T"] = 15
            fec["enabled"] = True
        elif fec.get("N") == 0:
            fec["K"] = 0
            fec["T"] = 0
            fec["enabled"] = False

    print(f"Generated {len(specs)} DSE configurations across 3 data sizes")
    return surrogate, specs, cal_data


def run_surrogate_only(surrogate, specs, cal_data):
    """Run surrogate-only verification (NOT real validation).

    This checks pruning ratio and surrogate self-consistency, but the mispruning
    check compares surrogate predictions against the same surrogate (circle-checking).
    This cannot verify that pruned configs are genuinely worse under ns-3.
    """
    print("\n=== WARNING: SURROGATE-ONLY MODE ===")
    print("This mode does NOT verify pruning against actual ns-3 results.")
    print("The mispruning check compares surrogate predictions against the same")
    print("surrogate (circle-checking). For real validation, use --ns3-validate.")
    print("=" * 40)

    evaluator = HierarchicalEvaluator(surrogate, None, pruning_threshold_pct=20.0)

    by_size = {}
    for spec in specs:
        data_sizes = spec.get("collective", {}).get("dataSizes", [1048576])
        for ds in data_sizes:
            by_size.setdefault(ds, []).append(spec)

    total_retained = 0
    total_pruned = 0
    total_predictions = 0
    all_retained = []
    all_pruned = []

    for data_size, size_specs in sorted(by_size.items()):
        print(f"\n--- Data size: {data_size} bytes ({data_size / (1 << 20):.0f} MB) ---")
        predictions = evaluator.predict_all(size_specs, data_size=data_size)
        retained, pruned = evaluator.prune(predictions)
        ratio = len(pruned) / max(1, len(predictions)) * 100
        print(f"  Retained: {len(retained)}, Pruned: {len(pruned)}, Ratio: {ratio:.1f}%")
        total_retained += len(retained)
        total_pruned += len(pruned)
        total_predictions += len(predictions)
        all_retained.extend(retained)
        all_pruned.extend(pruned)

    pruning_ratio = total_pruned / max(1, total_predictions) * 100

    # Surrogate accuracy check (self-consistency only)
    val_result = surrogate.validate(cal_data)

    # Circle-checking mispruning: compare surrogate predictions against surrogate
    # This is NOT real validation — it's checking if the prune() threshold
    # is consistent with predict_all(), which is trivially true.
    mispruned_circle = 0
    for ds, size_specs in sorted(by_size.items()):
        preds = evaluator.predict_all(size_specs, data_size=ds)
        ret, pru = evaluator.prune(preds)
        if ret:
            local_best = min(p["p50"] for p in ret if p["p50"] < float("inf"))
            threshold = local_best * 1.2
            local_mispruned = [p for p in pru if p["p50"] < float("inf") and p["p50"] > 0
                               and p["p50"] <= threshold]
            mispruned_circle += len(local_mispruned)

    print(f"\n--- Surrogate-Only Results ---")
    print(f"Total configs: {total_predictions}")
    print(f"Retained: {total_retained}, Pruned: {total_pruned}")
    print(f"Pruning ratio: {pruning_ratio:.1f}%")
    print(f"Circle-checked 'mispruned': {mispruned_circle} (NOT real validation)")
    print(f"Surrogate avg error: {val_result['avg_error_pct']:.1f}%")
    print(f"Surrogate max error: {val_result['max_error_pct']:.1f}%")

    output = {
        "validation_mode": "surrogate_only",
        "warning": "This is NOT real ns-3 validation. Mispruning check is circle-checking.",
        "total_configs": total_predictions,
        "retained": total_retained,
        "pruned": total_pruned,
        "pruning_ratio_pct": pruning_ratio,
        "mispruned_count_circle_checking": mispruned_circle,
        "surrogate_avg_error_pct": val_result["avg_error_pct"],
        "surrogate_max_error_pct": val_result["max_error_pct"],
    }

    out_path = NS3_DIR / "configs/results/calibration/hierarchical_evaluator_validation.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved to {out_path}")

    print(f"\nNOTE: For paper claims of 'zero-mispruning verified by ns-3',")
    print(f"you MUST run with --ns3-validate. Surrogate-only mode does NOT qualify.")

    return 0


def run_ns3_validation(surrogate, specs, cal_data, timeout, mispruning_threshold):
    """Run full ns-3 validation with real DSEDriver.

    This is the ONLY valid path for claiming "zero-mispruning verified by ns-3".
    Mispruning is defined as objective-based: a pruned config's actual ns-3 latency
    within mispruning_threshold% of the best retained ns-3 latency for the same
    data size.
    """
    print("\n=== FULL ns-3 VALIDATION MODE ===")
    print(f"Mispruning threshold: {mispruning_threshold}%")
    print(f"Timeout per ns-3 run: {timeout}s")
    print("=" * 40)

    output_dir = NS3_DIR / "configs/results/calibration/hierarchical_ns3_validation"
    driver = DSEDriver(output_dir)
    evaluator = HierarchicalEvaluator(surrogate, driver, pruning_threshold_pct=20.0)

    by_size = {}
    for spec in specs:
        data_sizes = spec.get("collective", {}).get("dataSizes", [1048576])
        for ds in data_sizes:
            by_size.setdefault(ds, []).append(spec)

    # Run hierarchical evaluation per data size group
    all_ns3_results = {}
    total_retained = 0
    total_pruned = 0
    total_predictions = 0
    objective_mispruned = 0

    for data_size, size_specs in sorted(by_size.items()):
        print(f"\n=== Data size: {data_size} bytes ({data_size / (1 << 20):.0f} MB) ===")
        result = evaluator.evaluate_hierarchically(size_specs, data_size=data_size,
                                                    timeout=timeout)

        retained = result["retained"]
        pruned = result["pruned"]
        ns3_results = result["ns3_results"]

        total_retained += len(retained)
        total_pruned += len(pruned)
        total_predictions += len(retained) + len(pruned)

        # Objective mispruning check: compare pruned configs' ns-3 latency
        # against best retained ns-3 latency
        successful_ns3 = [r for r in ns3_results if r.get("status") == "success"]
        if successful_ns3:
            best_retained_ns3 = min(r.get("simTimeUs", float("inf"))
                                    for r in successful_ns3
                                    if r.get("simTimeUs", 0) > 0)

            # Run ns-3 on ALL pruned configs to check for mispruning
            print(f"\n--- Objective Mispruning Check at {data_size/(1<<20):.0f}MB ---")
            print(f"Best retained ns-3 latency: {best_retained_ns3:.1f} us")
            print(f"Running ns-3 on {len(pruned)} pruned configs...")

            pruned_specs = [p.get("spec", {}) for p in pruned if p.get("spec")]
            if pruned_specs:
                pruned_ns3 = driver.run_sweep(pruned_specs, timeout)
                pruned_successful = [r for r in pruned_ns3
                                     if r.get("status") == "success"
                                     and r.get("simTimeUs", 0) > 0]

                threshold = best_retained_ns3 * (1 + mispruning_threshold / 100)
                mispruned_in_group = [r for r in pruned_successful
                                     if r.get("simTimeUs", float("inf")) <= threshold]
                objective_mispruned += len(mispruned_in_group)

                if mispruned_in_group:
                    print(f"  MISPRUNED: {len(mispruned_in_group)} configs have ns-3 latency "
                          f"within {mispruning_threshold}% of best retained ({threshold:.1f} us)")
                    for r in mispruned_in_group[:5]:
                        print(f"    config={r.get('configHash', 'unknown')}: "
                              f"ns3={r.get('simTimeUs', 0):.1f}us vs threshold={threshold:.1f}us")
                else:
                    print(f"  No mispruned configs: all pruned ns-3 latencies exceed "
                          f"{threshold:.1f} us ({mispruning_threshold}% above best retained)")

                all_ns3_results[data_size] = {
                    "retained_ns3": successful_ns3,
                    "pruned_ns3": pruned_successful,
                    "best_retained_ns3_us": best_retained_ns3,
                    "mispruned_count": len(mispruned_in_group),
                }
            else:
                print(f"  No pruned configs with specs to validate")
        else:
            print(f"  WARNING: No successful ns-3 results for retained configs at "
                  f"{data_size/(1<<20):.0f}MB")

    pruning_ratio = total_pruned / max(1, total_predictions) * 100

    # Surrogate accuracy check against ns-3 results
    val_result = surrogate.validate(cal_data)

    print(f"\n--- Full ns-3 Validation Results ---")
    print(f"Total configs: {total_predictions}")
    print(f"Retained: {total_retained}, Pruned: {total_pruned}")
    print(f"Pruning ratio: {pruning_ratio:.1f}%")
    print(f"Objective mispruned (ns-3 within {mispruning_threshold}% of best): "
          f"{objective_mispruned}")
    print(f"Surrogate avg error: {val_result['avg_error_pct']:.1f}%")
    print(f"Surrogate max error: {val_result['max_error_pct']:.1f}%")

    # Verdict
    pruning_ok = pruning_ratio >= 15.0
    accuracy_ok = val_result["avg_error_pct"] <= 20.0
    mispruning_ok = objective_mispruned == 0

    overall = pruning_ok and accuracy_ok and mispruning_ok
    print(f"\nVerdict:")
    print(f"  Pruning ratio >= 15%: {pruning_ok} ({pruning_ratio:.1f}%)")
    print(f"  Surrogate avg error <= 20%: {accuracy_ok} ({val_result['avg_error_pct']:.1f}%)")
    print(f"  Zero objective mispruning: {mispruning_ok} ({objective_mispruned} found)")
    print(f"  OVERALL: {'PASS' if overall else 'FAIL'}")

    output = {
        "validation_mode": "ns3_validation",
        "mispruning_definition": "objective-based: pruned config's ns-3 latency within "
                                  f"{mispruning_threshold}% of best retained ns-3 latency",
        "total_configs": total_predictions,
        "retained": total_retained,
        "pruned": total_pruned,
        "pruning_ratio_pct": pruning_ratio,
        "objective_mispruned_count": objective_mispruned,
        "surrogate_avg_error_pct": val_result["avg_error_pct"],
        "surrogate_max_error_pct": val_result["max_error_pct"],
        "passed": overall,
        "per_size_results": {
            str(ds): {
                "best_retained_ns3_us": r.get("best_retained_ns3_us", 0),
                "mispruned_count": r.get("mispruned_count", 0),
            }
            for ds, r in all_ns3_results.items()
        },
    }

    out_path = NS3_DIR / "configs/results/calibration/hierarchical_evaluator_validation.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved to {out_path}")

    return 0 if overall else 1


def main():
    args = parse_args()

    surrogate, specs, cal_data = generate_sweep()

    if args.ns3_validate:
        return run_ns3_validation(surrogate, specs, cal_data,
                                  args.timeout, args.mispruning_threshold)
    else:
        return run_surrogate_only(surrogate, specs, cal_data)


if __name__ == "__main__":
    sys.exit(main())