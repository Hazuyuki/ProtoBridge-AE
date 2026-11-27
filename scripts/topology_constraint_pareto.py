#!/usr/bin/env python3
"""Compute bisection bandwidth + constraint-sliced Pareto analysis (task35, AC-9.2).

Groups the 161 feasible topology configurations by constraint slices:
1. Equal cost (same total link count)
2. Equal link count per GPU
3. Equal bisection bandwidth range

Within each slice, computes Pareto frontiers on (latency, bisection_bw)
and identifies which topology types dominate.
"""

import json
import sys
import os
from pathlib import Path
from collections import defaultdict

NS3_DIR = Path("/share_data/zhuyu/ns-3.47")


def load_search_space():
    """Load topology search space configurations."""
    path = NS3_DIR / "configs/results/topology_search_space.json"
    with open(path) as f:
        data = json.load(f)
    return data["configurations"]


def compute_pareto(points, x_key, y_key, x_dir="min", y_dir="max"):
    """Compute Pareto frontier from a list of dicts.

    x_dir: 'min' means lower x is better, 'max' means higher x is better.
    y_dir: 'max' means higher y is better, 'min' means lower y is better.
    """
    if not points:
        return []

    sorted_pts = sorted(points, key=lambda p: p[x_key])
    if x_dir == "max":
        sorted_pts.reverse()

    pareto = []
    best_y = float("-inf") if y_dir == "max" else float("inf")

    for p in sorted_pts:
        y = p[y_key]
        if y_dir == "max" and y >= best_y:
            pareto.append(p)
            best_y = y
        elif y_dir == "min" and y <= best_y:
            pareto.append(p)
            best_y = y

    return pareto


def estimate_latency(config, data_size_mb=256):
    """Estimate AllReduce latency using analytical model.

    Simple model: latency = startup + data_size / effective_bw
    where effective_bw depends on topology and bisection bandwidth.
    """
    startup_us = 100  # ~100µs startup for ring algorithms
    bisection_bw = config.get("bisection_bw_GBps", 0)
    total_links = config.get("total_links", 1)
    max_hops = config.get("max_hops", 1)
    oversub = config.get("oversubscription_ratio", 1)
    topo = config["topology_type"]
    link_bw = config.get("link_bw_GBps", 0)
    per_gpu_if = config.get("per_gpu_interfaces", 1)
    n_gpu = config.get("gpu_scale", 72)

    # Effective BW: bisection BW divided by oversubscription
    # For AllReduce: algorithm bandwidth = min(aggregate_per_gpu * 2*(N-1)/N, bisection/N)
    if bisection_bw > 0:
        effective_bw = bisection_bw / n_gpu  # Per-GPU bisection share
    else:
        effective_bw = link_bw * per_gpu_if * 0.5  # Rough estimate

    # Ring algorithm: 2*(N-1)/N steps, each step transfers data/N
    # BW-limited latency: 2 * (N-1)/N * data / per_gpu_bw
    ring_steps_factor = 2 * (n_gpu - 1) / n_gpu

    # For switched/fat-tree: BW is aggregate per GPU
    if topo in ("switched", "fattree", "leafspine"):
        agg_bw = link_bw * per_gpu_if
        transfer_time_us = data_size_mb * 1e6 / (agg_bw * 1e3)  # MB / (GB/s) → ms → us
        latency_us = startup_us + transfer_time_us * ring_steps_factor
    elif topo == "fullmesh":
        # Fullmesh: single step, each GPU sends 1/N to all others
        agg_bw = link_bw * per_gpu_if
        transfer_time_us = data_size_mb * 1e6 / (agg_bw * 1e3)
        latency_us = startup_us + transfer_time_us * (n_gpu - 1) / n_gpu
    elif topo == "ring":
        # Ring: N-1 steps, each step transfers data/N
        per_link_bw = link_bw
        transfer_time_us = data_size_mb * 1e6 / (per_link_bw * 1e3)
        latency_us = startup_us + transfer_time_us * ring_steps_factor
    elif topo in ("torus", "mesh", "2dfullmesh", "ndfullmesh", "2dfullmeshclos"):
        # Multi-dimensional: use bisection BW as effective
        if effective_bw > 0:
            transfer_time_us = data_size_mb * 1e6 / (effective_bw * 1e3)
            latency_us = startup_us + transfer_time_us * ring_steps_factor
        else:
            latency_us = startup_us * 2  # Conservative
    else:
        latency_us = startup_us * 3  # Unknown topo

    # Hop penalty: each additional hop adds link_latency
    link_lat_ns = config.get("link_latency_ns", 100)
    hop_penalty_us = max_hops * link_lat_ns / 1000  # ns → µs
    latency_us += hop_penalty_us

    return round(latency_us, 1)


def run_constraint_pareto_analysis():
    """Run constraint-sliced Pareto analysis on topology configurations."""
    output_dir = NS3_DIR / "configs/results/topology_pareto"
    os.makedirs(output_dir, exist_ok=True)

    configs = load_search_space()
    print(f"Loaded {len(configs)} configurations")

    # Estimate latency for each configuration
    for c in configs:
        c["estimated_latency_us"] = estimate_latency(c, data_size_mb=256)
        c["estimated_latency_16mb_us"] = estimate_latency(c, data_size_mb=16)

    # Slice 1: By total link count (cost proxy)
    print("\n=== Slice 1: By Total Link Count (Cost Proxy) ===")
    link_groups = defaultdict(list)
    for c in configs:
        key = c["total_links"]
        link_groups[key].append(c)

    link_pareto = {}
    for link_count, group in sorted(link_groups.items()):
        pareto = compute_pareto(group, "estimated_latency_us", "bisection_bw_GBps",
                               x_dir="min", y_dir="max")
        link_pareto[link_count] = {
            "count": len(group),
            "pareto_count": len(pareto),
            "topo_types": sorted(set(p["topology_type"] for p in pareto)),
            "latency_range": [min(c["estimated_latency_us"] for c in group),
                            max(c["estimated_latency_us"] for c in group)],
            "bisection_range": [min(c["bisection_bw_GBps"] for c in group),
                              max(c["bisection_bw_GBps"] for c in group)],
        }
        print(f"  Links={link_count}: {len(group)} configs, "
              f"{len(pareto)} Pareto-optimal, types={link_pareto[link_count]['topo_types']}")

    # Slice 2: By link type
    print("\n=== Slice 2: By Link Type ===")
    link_type_groups = defaultdict(list)
    for c in configs:
        link_type_groups[c["link_type"]].append(c)

    link_type_pareto = {}
    for lt, group in sorted(link_type_groups.items()):
        pareto = compute_pareto(group, "estimated_latency_us", "bisection_bw_GBps",
                               x_dir="min", y_dir="max")
        link_type_pareto[lt] = {
            "count": len(group),
            "pareto_count": len(pareto),
            "topo_types": sorted(set(p["topology_type"] for p in pareto)),
        }
        print(f"  {lt}: {len(group)} configs, {len(pareto)} Pareto-optimal, "
              f"types={link_type_pareto[lt]['topo_types']}")

    # Slice 3: By bisection BW tier
    print("\n=== Slice 3: By Bisection BW Tier ===")
    def bw_tier(bw):
        if bw <= 0: return "none"
        elif bw < 1000: return "low (<1 TB/s)"
        elif bw < 10000: return "mid (1-10 TB/s)"
        else: return "high (>10 TB/s)"

    bw_groups = defaultdict(list)
    for c in configs:
        bw_groups[bw_tier(c["bisection_bw_GBps"])].append(c)

    bw_pareto = {}
    for tier, group in sorted(bw_groups.items()):
        pareto = compute_pareto(group, "estimated_latency_us", "bisection_bw_GBps",
                               x_dir="min", y_dir="max")
        bw_pareto[tier] = {
            "count": len(group),
            "pareto_count": len(pareto),
            "topo_types": sorted(set(p["topology_type"] for p in pareto)),
        }
        print(f"  {tier}: {len(group)} configs, {len(pareto)} Pareto-optimal, "
              f"types={bw_pareto[tier]['topo_types']}")

    # Global Pareto frontier
    print("\n=== Global Pareto Frontier ===")
    global_pareto = compute_pareto(configs, "estimated_latency_us", "bisection_bw_GBps",
                                   x_dir="min", y_dir="max")
    print(f"  {len(global_pareto)} Pareto-optimal configs from {len(configs)} total")
    for p in global_pareto:
        print(f"    {p['topology_type']:12s} {p['link_type']:8s} "
              f"lat={p['estimated_latency_us']:8.1f}us "
              f"bbw={p['bisection_bw_GBps']:8.0f}GB/s "
              f"links={p['total_links']}")

    # Save results
    output = {
        "description": "Constraint-sliced Pareto analysis for 72-GPU topology search",
        "total_configs": len(configs),
        "global_pareto_count": len(global_pareto),
        "link_count_pareto": link_pareto,
        "link_type_pareto": link_type_pareto,
        "bisection_tier_pareto": bw_pareto,
        "global_pareto": global_pareto,
    }

    result_path = output_dir / "constraint_sliced_pareto.json"
    with open(result_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {result_path}")

    return 0


if __name__ == "__main__":
    sys.exit(run_constraint_pareto_analysis())
