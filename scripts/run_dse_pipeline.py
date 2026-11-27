#!/usr/bin/env python3
"""
Run the full DSE pipeline: surrogate prediction → pruning → ns-3 evaluation → Pareto analysis.

This is the main entry point for the hierarchical DSE methodology (C3).
It produces:
1. Surrogate predictions for all configurations
2. Pruning decisions with threshold-based filtering
3. ns-3 evaluation of retained configurations
4. Pareto frontier analysis across latency, reliability, and cost

Usage:
  python3 scripts/run_dse_pipeline.py --data-size 268435456 --topology ring
  python3 scripts/run_dse_pipeline.py --data-size 268435456 --quick
  python3 scripts/run_dse_pipeline.py --surrogate-only --data-size 268435456
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

NS3_DIR = Path("/share_data/zhuyu/ns-3.47")
sys.path.insert(0, str(NS3_DIR / "src/gpu-cluster/tools/dse"))
from analytical_surrogate import AnalyticalSurrogate
from hierarchical_evaluator import HierarchicalEvaluator
from dse_driver import DSEDriver, generate_sweep_specs


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-size", type=int, required=True,
                        help="Data size in bytes (e.g., 268435456 for 256MB)")
    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--topology", type=str, default="ring")
    parser.add_argument("--algorithm", type=str, default="ring")
    parser.add_argument("--pruning-threshold", type=float, default=20.0,
                        help="Prune configs predicted >X%% worse than best (default: 20)")
    parser.add_argument("--timeout", type=int, default=300,
                        help="Timeout per ns-3 run in seconds (default: 300)")
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: fewer BER levels, 1 seed")
    parser.add_argument("--surrogate-only", action="store_true",
                        help="Only run surrogate prediction and pruning, skip ns-3")
    parser.add_argument("--output-dir", type=str,
                        default="configs/results/dse/pipeline",
                        help="Output directory")
    return parser.parse_args()


def load_calibrated_surrogate():
    """Load A800-calibrated surrogate."""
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
    print(f"Surrogate calibrated: alpha_small={surrogate._alpha_small:.2f}us, "
          f"beta={surrogate._beta:.4f}")
    return surrogate


def generate_dse_configs(data_size, num_gpus, topology, algorithm, quick):
    """Generate DSE sweep configurations."""
    if quick:
        ber_levels = [0, 1e-8, 1e-5]
        remote_fracs = [0.0, 0.5]
    else:
        ber_levels = [0, 1e-9, 1e-8, 1e-7, 1e-5, 1e-4]
        remote_fracs = [0.0, 0.3, 0.5, 0.75]

    sweep_params = {
        "base": {
            "hardware": {"numGpus": num_gpus, "profile": "a800"},
            "topology": {"type": topology, "algorithm": algorithm},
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


def run_pipeline(args):
    """Run the full DSE pipeline."""
    output_dir = NS3_DIR / args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    start_time = time.time()

    # Step 1: Load surrogate
    print("\n=== Step 1: Load Calibrated Surrogate ===")
    surrogate = load_calibrated_surrogate()

    # Step 2: Generate configurations
    print(f"\n=== Step 2: Generate DSE Configurations ({args.data_size/(1<<20):.0f}MB) ===")
    specs = generate_dse_configs(args.data_size, args.num_gpus, args.topology,
                                 args.algorithm, args.quick)
    print(f"Generated {len(specs)} configurations")

    # Step 3: Surrogate prediction and pruning
    print(f"\n=== Step 3: Surrogate Prediction + Pruning (threshold={args.pruning_threshold}%) ===")
    evaluator = HierarchicalEvaluator(surrogate, None,
                                       pruning_threshold_pct=args.pruning_threshold)
    predictions = evaluator.predict_all(specs, data_size=args.data_size)
    retained, pruned = evaluator.prune(predictions)

    pruning_ratio = len(pruned) / max(1, len(predictions)) * 100
    print(f"Retained: {len(retained)}, Pruned: {len(pruned)} ({pruning_ratio:.1f}%)")

    # Save surrogate results
    surrogate_output = {
        "dataSizeBytes": args.data_size,
        "dataSizeMB": args.data_size / (1 << 20),
        "totalConfigs": len(specs),
        "retained": len(retained),
        "pruned": len(pruned),
        "pruningRatioPct": pruning_ratio,
        "pruningThresholdPct": args.pruning_threshold,
        "predictions": [{"configHash": p.get("configHash", "unknown"),
                          "p50": p.get("p50", 0),
                          "pruned": p in pruned}
                         for p in predictions],
    }
    surrogate_path = output_dir / "surrogate_results.json"
    with open(surrogate_path, "w") as f:
        json.dump(surrogate_output, f, indent=2)
    print(f"Surrogate results saved to {surrogate_path}")

    if args.surrogate_only:
        elapsed = time.time() - start_time
        print(f"\nPipeline (surrogate-only) completed in {elapsed:.1f}s")
        return 0

    # Step 4: ns-3 evaluation
    print(f"\n=== Step 4: ns-3 Evaluation of {len(retained)} Retained Configs ===")
    driver = DSEDriver(output_dir)
    retained_specs = [p.get("spec", {}) for p in retained if p.get("spec")]

    ns3_results = driver.run_sweep(retained_specs, timeout=args.timeout)

    successful = [r for r in ns3_results if r.get("status") == "success"]
    print(f"ns-3 evaluation: {len(successful)}/{len(ns3_results)} successful")

    # Step 5: Mispruning check
    print(f"\n=== Step 5: Mispruning Check ===")
    if successful:
        best_ns3 = min(r.get("simTimeUs", float("inf"))
                       for r in successful
                       if r.get("simTimeUs", 0) > 0)
        threshold = best_ns3 * 1.15  # 15% above best

        # Run ns-3 on pruned configs
        pruned_specs = [p.get("spec", {}) for p in pruned if p.get("spec")]
        if pruned_specs:
            print(f"Running ns-3 on {len(pruned_specs)} pruned configs...")
            pruned_ns3 = driver.run_sweep(pruned_specs, timeout=args.timeout)
            pruned_successful = [r for r in pruned_ns3
                                  if r.get("status") == "success"
                                  and r.get("simTimeUs", 0) > 0]
            mispruned = [r for r in pruned_successful
                         if r.get("simTimeUs", float("inf")) <= threshold]
            print(f"Mispruned configs: {len(mispruned)} (threshold={threshold:.1f}us)")
        else:
            mispruned = []
    else:
        best_ns3 = None
        mispruned = []

    # Step 6: Pareto analysis
    print(f"\n=== Step 6: Pareto Analysis ===")
    if successful:
        # Pareto frontier: minimize latency, maximize reliability (inverse of BER)
        pareto = compute_pareto(successful)
        print(f"Pareto frontier: {len(pareto)} configs from {len(successful)} successful")
        for p in pareto[:10]:
            print(f"  BER={p.get('ber',0):.0e} FEC={p.get('fecEnabled',0)} "
                  f"retry={p.get('llrEnabled',0)} lat={p.get('simTimeUs',0):.1f}us")
    else:
        pareto = []

    # Save final results
    pipeline_output = {
        "dataSizeBytes": args.data_size,
        "dataSizeMB": args.data_size / (1 << 20),
        "numGpus": args.num_gpus,
        "topology": args.topology,
        "algorithm": args.algorithm,
        "totalConfigs": len(specs),
        "retained": len(retained),
        "pruned": len(pruned),
        "pruningRatioPct": pruning_ratio,
        "ns3Successful": len(successful) if successful else 0,
        "ns3Total": len(ns3_results),
        "misprunedCount": len(mispruned),
        "paretoFrontierSize": len(pareto),
        "wallClockSec": round(time.time() - start_time, 1),
        "bestNs3LatencyUs": best_ns3,
    }

    final_path = output_dir / f"pipeline_{args.data_size}_{args.topology}.json"
    with open(final_path, "w") as f:
        json.dump(pipeline_output, f, indent=2)

    # Save Pareto results
    if pareto:
        pareto_path = output_dir / f"pareto_{args.data_size}_{args.topology}.json"
        with open(pareto_path, "w") as f:
            json.dump(pareto, f, indent=2)

    elapsed = time.time() - start_time
    print(f"\nPipeline completed in {elapsed:.1f}s ({elapsed/60:.1f}min)")
    print(f"Results saved to {output_dir}")

    return 0


def compute_pareto(results):
    """Compute Pareto frontier: minimize latency, maximize reliability."""
    if not results:
        return []

    # Sort by latency ascending
    sorted_r = sorted(results, key=lambda r: r.get("simTimeUs", float("inf")))

    pareto = []
    best_reliability = -1  # Higher is better (lower BER = more reliable)

    for r in sorted_r:
        ber = r.get("ber", 1e-15)
        fec = r.get("fecEnabled", 0)
        retry = r.get("llrEnabled", 0)

        # Reliability score: 0=no protection, 1=retry, 2=FEC
        reliability = fec * 2 + retry
        # Adjust for BER level
        if ber == 0:
            reliability += 10  # Perfect reliability at BER=0

        if reliability > best_reliability:
            pareto.append(r)
            best_reliability = reliability

    return pareto


if __name__ == "__main__":
    sys.exit(run_pipeline(parse_args()))