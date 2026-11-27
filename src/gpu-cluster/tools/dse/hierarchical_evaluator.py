#!/usr/bin/env python3
"""
Hierarchical Evaluator for Design Space Exploration.

Uses analytical surrogate for fast pruning of obviously poor configurations,
then evaluates remaining candidates with ns-3 for accurate results.

Goal: reduce ns-3 evaluation points by at least 50% while maintaining
result quality within 20% of full ns-3 sweep.
"""

import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analytical_surrogate import AnalyticalSurrogate
from dse_driver import DSEDriver, format_size, compute_config_hash


class HierarchicalEvaluator:
    """Two-level evaluation: analytical pruning + ns-3 detailed evaluation."""

    def __init__(self, surrogate: AnalyticalSurrogate, driver: DSEDriver,
                 pruning_threshold_pct: float = 20.0):
        """
        Args:
            surrogate: Analytical surrogate model for fast prediction
            driver: DSE driver for ns-3 execution
            pruning_threshold_pct: Configurations predicted >threshold% worse
                than the best are pruned without ns-3 evaluation
        """
        self.surrogate = surrogate
        self.driver = driver
        self.pruning_threshold_pct = pruning_threshold_pct
        self.pruned_configs = []
        self.evaluated_configs = []
        self.all_predictions = []

    def predict_all(self, specs: List[Dict], data_size: int) -> List[Dict]:
        """Get surrogate predictions for all configurations."""
        predictions = []
        for spec in specs:
            self.surrogate.configure(spec)
            pred = self.surrogate.predict_latency_us(data_size)
            pred["experimentId"] = spec.get("experimentId", "unknown")
            pred["configHash"] = compute_config_hash(spec)
            pred["spec"] = spec
            predictions.append(pred)
        self.all_predictions = predictions
        return predictions

    def prune(self, predictions: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """Prune configurations that are predicted to be significantly worse.

        Returns:
            (retained, pruned) - configs to evaluate with ns-3 vs configs to skip
        """
        if not predictions:
            return [], []

        # Find best predicted latency
        valid_preds = [p for p in predictions if p["p50"] > 0 and p["p50"] < float('inf')]
        if not valid_preds:
            return predictions, []

        best_p50 = min(p["p50"] for p in valid_preds)
        threshold = best_p50 * (1 + self.pruning_threshold_pct / 100)

        retained = []
        pruned = []
        for pred in predictions:
            if pred["p50"] <= 0 or pred["p50"] >= float('inf'):
                pruned.append(pred)  # Infinite/zero latency = definitely bad
            elif pred["p50"] <= threshold:
                retained.append(pred)  # Within threshold = evaluate with ns-3
            else:
                pruned.append(pred)  # Beyond threshold = prune

        self.pruned_configs = pruned
        self.evaluated_configs = retained
        return retained, pruned

    def evaluate_retained(self, retained: List[Dict], timeout: int = 120) -> List[Dict]:
        """Evaluate retained configurations with ns-3."""
        specs = [r.get("spec", {}) for r in retained]
        results = self.driver.run_sweep(specs, timeout)
        return results

    def evaluate_hierarchically(self, specs: List[Dict], data_size: int = 1048576,
                                 timeout: int = 120) -> Dict:
        """Full hierarchical evaluation pipeline.

        1. Predict all configurations with surrogate
        2. Prune obviously poor configurations
        3. Evaluate retained configurations with ns-3
        4. Combine results (pruned get surrogate prediction, retained get ns-3)
        """
        print("Step 1: Surrogate prediction for all configurations")
        predictions = self.predict_all(specs, data_size)
        print(f"  Predicted {len(predictions)} configurations")

        print("\nStep 2: Pruning with threshold={:.1f}%".format(
            self.pruning_threshold_pct))
        retained, pruned = self.prune(predictions)
        print(f"  Retained: {len(retained)} (will evaluate with ns-3)")
        print(f"  Pruned: {len(pruned)} (surrogate prediction only)")
        pruning_ratio = len(pruned) / max(1, len(predictions)) * 100
        print(f"  Pruning ratio: {pruning_ratio:.1f}%")

        print("\nStep 3: ns-3 evaluation of retained configurations")
        ns3_results = self.evaluate_retained(retained, timeout)
        successful = [r for r in ns3_results if r.get("status") == "success"]
        print(f"  ns-3 results: {len(successful)} successful, "
              f"{len(ns3_results) - len(successful)} failed")

        print("\nStep 4: Combining results")
        combined = []
        # Pruned configs: use surrogate prediction
        for pred in pruned:
            combined.append({
                "source": "surrogate",
                "experimentId": pred.get("experimentId", ""),
                "p50_us": pred["p50"],
                "p95_us": pred["p95"],
                "p99_us": pred["p99"],
                "configHash": pred.get("configHash", ""),
            })

        # Retained configs: use ns-3 results
        for r in ns3_results:
            if r.get("status") == "success":
                combined.append({
                    "source": "ns3",
                    "experimentId": r.get("experimentId", ""),
                    "simTimeUs": r.get("simTimeUs", 0),
                    "dataSize": r.get("dataSize", 0),
                    "seed": r.get("seed", 0),
                    "configHash": r.get("configHash", ""),
                })

        # Validate surrogate accuracy on evaluated configs
        validation = self._validate_surrogate(ns3_results, retained)
        print(f"  Surrogate validation: {validation['within_tolerance_pct']:.1f}% "
              f"within {self.pruning_threshold_pct}% tolerance")

        return {
            "predictions": predictions,
            "retained": retained,
            "pruned": pruned,
            "ns3_results": ns3_results,
            "combined": combined,
            "validation": validation,
            "pruning_ratio_pct": pruning_ratio,
        }

    def _validate_surrogate(self, ns3_results: List[Dict],
                            retained_predictions: List[Dict]) -> Dict:
        """Validate surrogate predictions against ns-3 results."""
        # Average ns-3 results per config
        by_config = {}
        for r in ns3_results:
            if r.get("status") != "success":
                continue
            key = r.get("configHash", "")
            if key not in by_config:
                by_config[key] = []
            by_config[key].append(r.get("simTimeUs", 0))

        avg_ns3 = {}
        for key, times in by_config.items():
            avg_ns3[key] = sum(times) / len(times)

        # Compare with surrogate predictions
        within_tolerance = 0
        total = 0
        errors = []
        for pred in retained_predictions:
            key = pred.get("configHash", "")
            if key in avg_ns3 and pred["p50"] > 0:
                actual = avg_ns3[key]
                error_pct = abs(pred["p50"] - actual) / actual * 100
                errors.append(error_pct)
                if error_pct <= self.pruning_threshold_pct:
                    within_tolerance += 1
                total += 1

        if total == 0:
            return {"within_tolerance_pct": 0, "avg_error_pct": 0, "total": 0}

        return {
            "within_tolerance_pct": within_tolerance / total * 100,
            "avg_error_pct": sum(errors) / len(errors),
            "max_error_pct": max(errors) if errors else 0,
            "total": total,
        }


def main():
    """Demo hierarchical evaluation."""
    from analytical_surrogate import AnalyticalSurrogate

    surrogate = AnalyticalSurrogate()
    driver = DSEDriver(Path("configs/results/hierarchical"))

    evaluator = HierarchicalEvaluator(surrogate, driver, pruning_threshold_pct=30)

    # Generate demo configs
    demo_configs = [
        {"experimentId": "baseline", "hardware": {"numGpus": 4, "profile": "a800"},
         "topology": {"type": "ring", "algorithm": "ring"},
         "collective": {"type": "allreduce", "dataSizes": [1048576]},
         "optical": {"ber": 0}, "fec": {"N": 0, "K": 0, "T": 0},
         "retry": {"enabled": False}},
        {"experimentId": "fec_sack_low_ber", "hardware": {"numGpus": 4, "profile": "a800"},
         "topology": {"type": "ring", "algorithm": "ring"},
         "collective": {"type": "allreduce", "dataSizes": [1048576]},
         "optical": {"ber": 1e-9}, "fec": {"N": 544, "K": 514, "T": 15},
         "retry": {"enabled": True, "mode": "sack"}},
        {"experimentId": "no_fec_high_ber", "hardware": {"numGpus": 4, "profile": "a800"},
         "topology": {"type": "ring", "algorithm": "ring"},
         "collective": {"type": "allreduce", "dataSizes": [1048576]},
         "optical": {"ber": 1e-6}, "fec": {"N": 0, "K": 0, "T": 0},
         "retry": {"enabled": False}},
    ]

    result = evaluator.evaluate_hierarchically(demo_configs)
    print(f"\nPruning ratio: {result['pruning_ratio_pct']:.1f}%")
    print(f"Surrogate accuracy: {result['validation']['within_tolerance_pct']:.1f}%")


if __name__ == "__main__":
    main()