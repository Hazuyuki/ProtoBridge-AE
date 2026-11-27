#!/usr/bin/env python3
"""
Sweep and Sensitivity Analysis for Supernode Fabric Simulator.

Produces complete parameter-effect maps by varying individual parameters
while holding others fixed, and joint sensitivity by varying pairs.

Outputs:
  - Sensitivity curves (latency vs single parameter)
  - Interaction heatmaps (latency vs parameter pairs)
  - Parameter ranking (which parameters affect tail latency most)
"""

import json
import os
import sys
import argparse
import itertools
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional

# Import DSE driver
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dse_driver import DSEDriver, format_size, compute_config_hash, get_git_hash


# Parameter ranges for sensitivity analysis
SENSITIVITY_RANGES = {
    "optical.ber": {
        "values": [0, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 5e-8, 1e-7],
        "label": "BER",
        "format": lambda v: f"{v:.1e}" if v > 0 else "0",
    },
    "fec.N": {
        "values": [0, 544],
        "label": "FEC Codeword Length",
        "format": lambda v: str(v),
    },
    "fec.T": {
        "values": [0, 5, 10, 15, 20, 30],
        "label": "FEC Correction Capability (T)",
        "format": lambda v: str(v),
    },
    "retry.mode": {
        "values": ["gobackn", "sack"],
        "label": "LLR Mode",
        "format": lambda v: v,
    },
    "retry.retryLimit": {
        "values": [1, 2, 3, 5, 10],
        "label": "Retry Limit",
        "format": lambda v: str(v),
    },
    "retry.bufferSize": {
        "values": [100, 500, 1000, 5000, 10000],
        "label": "Retry Buffer Size",
        "format": lambda v: str(v),
    },
    "contention.collectiveWeight": {
        "values": [0.3, 0.5, 0.7, 0.9, 1.0],
        "label": "Collective WFQ Weight",
        "format": lambda v: f"{v:.1f}",
    },
    "contention.memoryWeight": {
        "values": [0.0, 0.1, 0.2, 0.3, 0.5],
        "label": "Memory WFQ Weight",
        "format": lambda v: f"{v:.1f}",
    },
    "memory.bandwidthGBps": {
        "values": [0, 64, 128, 256, 512],
        "label": "Memory BW (GB/s)",
        "format": lambda v: str(v),
    },
    "hardware.numGpus": {
        "values": [2, 4, 8, 16, 32],
        "label": "Number of GPUs",
        "format": lambda v: str(v),
    },
}


def generate_single_param_sweep(base_spec: Dict, param_name: str,
                                 values: List) -> List[Dict]:
    """Generate specs sweeping one parameter while holding others fixed."""
    specs = []
    for value in values:
        spec = json.loads(json.dumps(base_spec))
        # Navigate nested keys
        parts = param_name.split(".")
        target = spec
        for part in parts[:-1]:
            if part not in target:
                target[part] = {}
            target = target[part]
        target[parts[-1]] = value

        # Auto-derive related fields
        fec = spec.get("fec", {})
        if fec.get("N", 0) == 0:
            fec["K"] = 0
            fec["T"] = 0
            fec["enabled"] = False
        elif fec.get("N") == 544 and fec.get("T", 0) == 0:
            fec["K"] = 514
            fec["T"] = 15
            fec["enabled"] = True

        range_info = SENSITIVITY_RANGES.get(param_name, {})
        label = range_info.get("label", param_name)
        format_fn = range_info.get("format", lambda v: str(v))
        spec["experimentId"] = f"sensitivity_{param_name}_{format_fn(value)}"

        specs.append(spec)
    return specs


def generate_interaction_sweep(base_spec: Dict, param1: str, param2: str,
                                values1: List, values2: List) -> List[Dict]:
    """Generate specs sweeping two parameters jointly."""
    specs = []
    for v1, v2 in itertools.product(values1, values2):
        spec = json.loads(json.dumps(base_spec))
        # Set param1
        parts1 = param1.split(".")
        target1 = spec
        for part in parts1[:-1]:
            if part not in target1:
                target1[part] = {}
            target1 = target1[part]
        target1[parts1[-1]] = v1

        # Set param2
        parts2 = param2.split(".")
        target2 = spec
        for part in parts2[:-1]:
            if part not in target2:
                target2[part] = {}
            target2 = target2[part]
        target2[parts2[-1]] = v2

        # Auto-derive
        fec = spec.get("fec", {})
        if fec.get("N", 0) == 0:
            fec["K"] = 0
            fec["T"] = 0
            fec["enabled"] = False
        elif fec.get("N") == 544 and fec.get("T", 0) == 0:
            fec["K"] = 514
            fec["T"] = 15
            fec["enabled"] = True

        r1 = SENSITIVITY_RANGES.get(param1, {})
        r2 = SENSITIVITY_RANGES.get(param2, {})
        f1 = r1.get("format", lambda v: str(v))
        f2 = r2.get("format", lambda v: str(v))
        spec["experimentId"] = f"interaction_{param1}_{f1(v1)}_{param2}_{f2(v2)}"

        specs.append(spec)
    return specs


def compute_sensitivity(results: List[Dict], param_name: str,
                        values: List, base_spec: Dict) -> Dict:
    """Compute sensitivity metric for a single parameter.

    Returns:
      - Sensitivity index: normalized range of latency variation
      - Individual point values: latency at each parameter value
      - Relative change from baseline
    """
    param_range = SENSITIVITY_RANGES.get(param_name, {})
    label = param_range.get("label", param_name)

    # Group results by parameter value
    by_value: Dict[Any, List[float]] = {}
    for value in values:
        key = param_range.get("format", lambda v: str(v))(value)
        by_value[key] = []

    # Match results to parameter values by config hash
    for r in results:
        if r.get("status") != "success":
            continue
        sim_time = r.get("simTimeUs", 0)
        if sim_time > 0:
            # Try to find which parameter value this result corresponds to
            for value in values:
                format_fn = param_range.get("format", lambda v: str(v))
                key = format_fn(value)
                # Match by checking experimentId suffix
                exp_id = r.get("experimentId", "")
                if exp_id.endswith(key) or key in exp_id:
                    by_value[key].append(sim_time)

    # Compute average latency for each parameter value
    avg_by_value = {}
    for key, times in by_value.items():
        if times:
            avg_by_value[key] = sum(times) / len(times)

    # Compute sensitivity index (normalized variation range)
    if avg_by_value:
        latencies = list(avg_by_value.values())
        min_lat = min(latencies)
        max_lat = max(latencies)
        if min_lat > 0:
            sensitivity_index = (max_lat - min_lat) / min_lat
        else:
            sensitivity_index = float('inf')
    else:
        sensitivity_index = 0

    return {
        "parameter": param_name,
        "label": label,
        "sensitivityIndex": sensitivity_index,
        "points": avg_by_value,
        "totalRuns": len(results),
        "successfulRuns": len([r for r in results if r.get("status") == "success"]),
    }


def compute_interaction(results: List[Dict], param1: str, param2: str,
                         values1: List, values2: List) -> Dict:
    """Compute interaction effect between two parameters."""
    r1 = SENSITIVITY_RANGES.get(param1, {})
    r2 = SENSITIVITY_RANGES.get(param2, {})

    # Build heatmap matrix
    heatmap = {}
    for v1, v2 in itertools.product(values1, values2):
        f1 = r1.get("format", lambda v: str(v))
        f2 = r2.get("format", lambda v: str(v))
        key1 = f1(v1)
        key2 = f2(v2)
        heatmap[f"{key1}/{key2}"] = []

    # Match results to parameter combinations
    for r in results:
        if r.get("status") != "success":
            continue
        sim_time = r.get("simTimeUs", 0)
        exp_id = r.get("experimentId", "")
        for k in heatmap:
            if k.replace("/", "_") in exp_id:
                heatmap[k].append(sim_time)

    # Compute averages
    avg_heatmap = {}
    for key, times in heatmap.items():
        if times:
            avg_heatmap[key] = sum(times) / len(times)

    return {
        "param1": param1,
        "param2": param2,
        "label1": r1.get("label", param1),
        "label2": r2.get("label", param2),
        "heatmap": avg_heatmap,
    }


def run_sensitivity_analysis(base_spec: Dict, params: List[str],
                              output_dir: Path, driver: DSEDriver,
                              timeout: int = 120, num_seeds: int = 5) -> Dict:
    """Run sensitivity analysis across specified parameters."""
    base_spec["numSeeds"] = num_seeds

    all_results = {}
    sensitivity_report = {}

    for param in params:
        if param not in SENSITIVITY_RANGES:
            print(f"  Unknown parameter: {param}, skipping")
            continue

        range_info = SENSITIVITY_RANGES[param]
        values = range_info["values"]

        print(f"\n--- Sensitivity: {range_info['label']} ---")
        specs = generate_single_param_sweep(base_spec, param, values)

        # Add experiment ID to each result for matching
        for spec in specs:
            exp_id = spec.get("experimentId", "")

        results = driver.run_sweep(specs, timeout)

        # Compute sensitivity
        analysis = compute_sensitivity(results, param, values, base_spec)
        sensitivity_report[param] = analysis

        print(f"  Sensitivity index: {analysis['sensitivityIndex']:.3f}")

    # Rank parameters by sensitivity
    ranked = sorted(
        sensitivity_report.items(),
        key=lambda x: x[1]["sensitivityIndex"],
        reverse=True
    )

    report = {
        "base_spec": base_spec,
        "sensitivity": sensitivity_report,
        "ranking": [
            {"parameter": k, "label": v["label"],
             "sensitivityIndex": v["sensitivityIndex"]}
            for k, v in ranked
        ],
        "timestamp": time.time() if 'time' in dir() else 0,
        "gitHash": get_git_hash(),
    }

    report_path = output_dir / "sensitivity_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved sensitivity report to {report_path}")

    # Print ranking
    print(f"\nParameter Sensitivity Ranking:")
    for i, entry in enumerate(ranked):
        k, v = entry
        print(f"  {i+1}. {v['label']}: {v['sensitivityIndex']:.3f}")

    return report


import time


def main():
    parser = argparse.ArgumentParser(
        description="Sweep and Sensitivity Analysis for Supernode Fabric Simulator"
    )
    parser.add_argument("--base-spec", required=True,
                        help="Base ExperimentSpec JSON file")
    parser.add_argument("--params", nargs="*",
                        default=list(SENSITIVITY_RANGES.keys()),
                        help="Parameters to sweep (default: all)")
    parser.add_argument("--interaction", nargs=2, metavar=("P1", "P2"),
                        help="Two parameters for interaction analysis")
    parser.add_argument("--output", default="configs/results/sensitivity",
                        help="Output directory")
    parser.add_argument("--timeout", type=int, default=120,
                        help="Timeout per simulation run (seconds)")
    parser.add_argument("--seeds", type=int, default=5,
                        help="Number of seeds per configuration")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from previous progress")

    args = parser.parse_args()

    # Load base spec
    with open(args.base_spec) as f:
        base_spec = json.load(f)

    output_dir = Path(args.output)
    driver = DSEDriver(output_dir)

    if args.interaction:
        param1, param2 = args.interaction
        v1 = SENSITIVITY_RANGES.get(param1, {}).get("values", [])
        v2 = SENSITIVITY_RANGES.get(param2, {}).get("values", [])
        if not v1 or not v2:
            print(f"Unknown interaction parameters: {param1}, {param2}")
            return

        specs = generate_interaction_sweep(base_spec, param1, param2, v1, v2)
        print(f"Generated {len(specs)} interaction specs for {param1} x {param2}")

        results = driver.run_sweep(specs, args.timeout, args.resume)
        interaction = compute_interaction(results, param1, param2, v1, v2)

        interaction_path = output_dir / "interaction_report.json"
        with open(interaction_path, "w") as f:
            json.dump(interaction, f, indent=2)
        print(f"Saved interaction report to {interaction_path}")
    else:
        report = run_sensitivity_analysis(
            base_spec, args.params, output_dir, driver,
            args.timeout, args.seeds
        )


if __name__ == "__main__":
    main()