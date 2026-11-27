#!/usr/bin/env python3
"""
Pareto Frontier Extraction for Multi-Objective DSE.

Extracts Pareto-optimal configurations from DSE results, balancing
latency (P99) against reliability (effective throughput) and cost
(bandwidth overhead from FEC, buffer cost from retry).

Produces Pareto frontier plot data and ranked Pareto-optimal set.
"""

import json
import math
import sys
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class ParetoFrontier:
    """Extract Pareto frontiers from multi-objective DSE results."""

    def __init__(self):
        self.results = []
        self.frontier = []

    def load_results(self, results_path: Path) -> List[Dict]:
        """Load DSE results from JSON file."""
        with open(results_path) as f:
            self.results = json.load(f)
        return self.results

    def compute_objectives(self, results: List[Dict]) -> List[Dict]:
        """Compute objective values for each configuration.

        Objectives:
        1. Latency (P99 or avg): minimize
        2. Effective throughput: maximize (considering FEC overhead and retry cost)
        3. Resource cost: minimize (FEC bandwidth overhead + retry buffer cost)
        """
        objectives = []

        # Group results by configuration
        by_config: Dict[str, List[Dict]] = {}
        for r in results:
            if r.get("status") != "success" or r.get("simTimeUs", 0) <= 0:
                continue
            key = r.get("configHash", r.get("experimentId", "unknown"))
            if key not in by_config:
                by_config[key] = []
            by_config[key].append(r)

        for key, runs in by_config.items():
            times = [r.get("simTimeUs", 0) for r in runs]
            if not times:
                continue

            avg_lat = sum(times) / len(times)
            p99_lat = sorted(times)[int(len(times) * 0.99)] if len(times) >= 100 else max(times)
            p95_lat = sorted(times)[int(len(times) * 0.95)] if len(times) >= 20 else max(times)

            # Get configuration parameters from first run
            first = runs[0]

            # Effective throughput: 1 / latency * bandwidth factor
            # Higher is better (more data per unit time)
            eff_throughput = 1.0 / avg_lat if avg_lat > 0 else 0

            # Resource cost: FEC bandwidth overhead + retry buffer overhead
            fec_overhead = 0
            fec_n = first.get("fecN", 0)
            fec_k = first.get("fecK", 0)
            if fec_k > 0:
                fec_overhead = (fec_n - fec_k) / fec_k  # Fractional overhead

            retry_buffer_cost = 0
            if first.get("llrEnabled", 0):
                buffer_size = first.get("llrBufferSize", 0)
                retry_buffer_cost = buffer_size / 1000  # Normalized cost

            resource_cost = fec_overhead + retry_buffer_cost

            # Reliability score: fraction of seeds that completed successfully
            total_seeds = len(runs)
            reliability = total_seeds / max(1, len([r for r in results
                                                     if r.get("configHash", r.get("experimentId", "")) == key]))

            objectives.append({
                "configKey": key,
                "avgLatency": avg_lat,
                "p95Latency": p95_lat,
                "p99Latency": p99_lat,
                "effectiveThroughput": eff_throughput,
                "resourceCost": resource_cost,
                "fecOverhead": fec_overhead,
                "retryBufferCost": retry_buffer_cost,
                "reliability": reliability,
                "numSeeds": len(runs),
            })

        return objectives

    def extract_frontier_2d(self, objectives: List[Dict],
                            obj1: str = "p99Latency",
                            obj2: str = "resourceCost",
                            direction1: str = "minimize",
                            direction2: str = "minimize") -> List[Dict]:
        """Extract 2D Pareto frontier.

        A point is Pareto-optimal if no other point is better in both objectives.
        """
        if not objectives:
            return []

        # Sort by objective 1
        sorted_objs = sorted(objectives, key=lambda x: x[obj1])

        frontier = []
        best_obj2 = float('inf')

        if direction2 == "minimize":
            for obj in sorted_objs:
                if obj[obj2] <= best_obj2:
                    frontier.append(obj)
                    best_obj2 = obj[obj2]
        else:  # maximize
            frontier = [sorted_objs[0]]
            best_obj2 = sorted_objs[0][obj2]
            for obj in sorted_objs[1:]:
                if obj[obj2] >= best_obj2:
                    frontier.append(obj)
                    best_obj2 = obj[obj2]

        self.frontier = frontier
        return frontier

    def extract_frontier_3d(self, objectives: List[Dict],
                            obj1: str = "p99Latency",
                            obj2: str = "resourceCost",
                            obj3: str = "reliability") -> List[Dict]:
        """Extract 3D Pareto frontier.

        A point is Pareto-optimal if no other point dominates it
        (better in all three objectives simultaneously).
        """
        if not objectives:
            return []

        frontier = []
        for candidate in objectives:
            dominated = False
            for other in objectives:
                if other == candidate:
                    continue
                # Check if other dominates candidate
                # Minimize latency, minimize cost, maximize reliability
                if (other[obj1] <= candidate[obj1] and
                    other[obj2] <= candidate[obj2] and
                    other[obj3] >= candidate[obj3] and
                    (other[obj1] < candidate[obj1] or
                     other[obj2] < candidate[obj2] or
                     other[obj3] > candidate[obj3])):
                    dominated = True
                    break
            if not dominated:
                frontier.append(candidate)

        self.frontier = frontier
        return frontier

    def rank_frontier(self, frontier: List[Dict],
                      weights: Dict[str, float] = None) -> List[Dict]:
        """Rank Pareto-optimal points by weighted composite score.

        Default weights: latency=0.4, cost=0.2, reliability=0.4
        """
        if weights is None:
            weights = {"p99Latency": 0.4, "resourceCost": 0.2, "reliability": 0.4}

        # Normalize objectives to [0, 1] range
        all_objs = frontier
        if not all_objs:
            return []

        ranges = {}
        for key in weights:
            vals = [obj[key] for obj in all_objs]
            min_val = min(vals)
            max_val = max(vals)
            ranges[key] = (min_val, max_val)

        ranked = []
        for obj in all_objs:
            score = 0
            for key, weight in weights.items():
                min_val, max_val = ranges[key]
                if max_val > min_val:
                    normalized = (obj[key] - min_val) / (max_val - min_val)
                else:
                    normalized = 0
                # For minimize objectives, invert normalization
                if key in ["p99Latency", "resourceCost"]:
                    normalized = 1 - normalized
                score += weight * normalized
            ranked.append({**obj, "compositeScore": score})

        ranked.sort(key=lambda x: x["compositeScore"], reverse=True)
        return ranked

    def save_frontier(self, frontier: List[Dict], output_path: Path):
        """Save frontier data to JSON."""
        with open(output_path, "w") as f:
            json.dump(frontier, f, indent=2)
        print(f"Saved Pareto frontier ({len(frontier)} points) to {output_path}")

    def print_frontier(self, frontier: List[Dict]):
        """Print frontier summary."""
        if not frontier:
            print("No Pareto-optimal points found")
            return

        print(f"\nPareto Frontier ({len(frontier)} optimal points)")
        print("=" * 80)
        print(f"{'Config':<25} {'P99(µs)':<10} {'Cost':<8} {'Reliability':<12} {'Score':<8}")
        print("-" * 80)

        for pt in frontier:
            config = pt.get("configKey", "unknown")[:25]
            p99 = pt.get("p99Latency", 0)
            cost = pt.get("resourceCost", 0)
            rel = pt.get("reliability", 0)
            score = pt.get("compositeScore", 0)
            print(f"{config:<25} {p99:<10.1f} {cost:<8.3f} {rel:<12.2f} {score:<8.3f}")


def main():
    """Demo Pareto frontier extraction."""
    frontier_extractor = ParetoFrontier()

    # Load baseline comparison results if available
    results_path = Path("configs/results/baseline_final/dse_results.json")
    if results_path.exists():
        results = frontier_extractor.load_results(results_path)
    else:
        # Generate synthetic results for demo
        print("No results file found, generating synthetic demo data")
        results = [
            {"status": "success", "simTimeUs": 189.9, "configHash": "baseline_ber0",
             "experimentId": "baseline", "fecN": 0, "fecK": 0, "llrEnabled": 0,
             "llrBufferSize": 0, "dataSize": 1048576, "seed": 1},
            {"status": "success", "simTimeUs": 189.9, "configHash": "baseline_ber0",
             "experimentId": "baseline", "fecN": 0, "fecK": 0, "llrEnabled": 0,
             "llrBufferSize": 0, "dataSize": 1048576, "seed": 2},
            {"status": "success", "simTimeUs": 195.4, "configHash": "fec_ber0",
             "experimentId": "fec_only", "fecN": 544, "fecK": 514, "llrEnabled": 0,
             "llrBufferSize": 0, "dataSize": 1048576, "seed": 1},
            {"status": "success", "simTimeUs": 195.4, "configHash": "fec_ber0",
             "experimentId": "fec_only", "fecN": 544, "fecK": 514, "llrEnabled": 0,
             "llrBufferSize": 0, "dataSize": 1048576, "seed": 2},
            {"status": "success", "simTimeUs": 205.7, "configHash": "retry_ber1e8",
             "experimentId": "retry_sack", "fecN": 0, "fecK": 0, "llrEnabled": 1,
             "llrBufferSize": 1000, "dataSize": 1048576, "seed": 1},
            {"status": "success", "simTimeUs": 195.4, "configHash": "fec_sack_ber1e8",
             "experimentId": "fec_sack", "fecN": 544, "fecK": 514, "llrEnabled": 1,
             "llrBufferSize": 1000, "dataSize": 1048576, "seed": 1},
        ]

    objectives = frontier_extractor.compute_objectives(results)
    print(f"Computed objectives for {len(objectives)} configurations")

    for obj in objectives:
        print(f"  {obj['configKey']}: P99={obj['p99Latency']:.1f}µs "
              f"Cost={obj['resourceCost']:.3f} Rel={obj['reliability']:.2f}")

    # Extract 2D frontier (latency vs cost)
    frontier_2d = frontier_extractor.extract_frontier_2d(
        objectives, "p99Latency", "resourceCost"
    )

    # Extract 3D frontier (latency vs cost vs reliability)
    frontier_3d = frontier_extractor.extract_frontier_3d(
        objectives, "p99Latency", "resourceCost", "reliability"
    )

    # Rank frontier points
    ranked = frontier_extractor.rank_frontier(frontier_3d)
    frontier_extractor.print_frontier(ranked)

    # Save
    output_dir = Path("configs/results/pareto")
    output_dir.mkdir(parents=True, exist_ok=True)
    frontier_extractor.save_frontier(ranked, output_dir / "pareto_frontier.json")


if __name__ == "__main__":
    main()