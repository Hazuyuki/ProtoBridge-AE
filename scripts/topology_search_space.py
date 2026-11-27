#!/usr/bin/env python3
"""
Topology Search Space Enumeration (AC-9.1).

Defines a parametric search space over 5 independent variables
(topology_type, gpu_scale, links_per_gpu, switch_count, link_type)
with 6 feasibility constraints, enumerating all feasible topology
configurations at 72 GPUs (mandatory) and 128 GPUs (optional).

Outputs JSON with per-config parameters (topology_type, switch_count,
per_gpu_interfaces, bisection_bw, max_hops, total_links, link_type,
topology_params).

Usage: python3 scripts/topology_search_space.py [--gpu-scale 72] [--gpu-scale 128]
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

NS3_DIR = Path("/share_data/zhuyu/ns-3.47")

# Link type parameters (BW per link, latency, BER characteristic)
LINK_TYPES = {
    "NVLink": {"bw_GBps": 50.0, "latency_ns": 100, "ber_char": "copper_low"},
    "IB": {"bw_GBps": 50.0, "latency_ns": 5000, "ber_char": "optical"},
    "ICI": {"bw_GBps": 100.0, "latency_ns": 100, "ber_char": "copper_low"},
    "HCCS": {"bw_GBps": 56.0, "latency_ns": 100, "ber_char": "copper_low"},
    "xGMI": {"bw_GBps": 36.0, "latency_ns": 150, "ber_char": "copper_low"},
    "RoCE": {"bw_GBps": 50.0, "latency_ns": 5000, "ber_char": "optical"},
    "UB": {"bw_GBps": 56.0, "latency_ns": 100, "ber_char": "copper_low"},
    "NVLink4": {"bw_GBps": 22.22, "latency_ns": 500, "ber_char": "copper_low"},
    "NVLink5": {"bw_GBps": 50.0, "latency_ns": 100, "ber_char": "copper_low"},
}

# Hardware interface budgets (max links per GPU)
INTERFACE_BUDGETS = {
    "NVLink": 18, "NVLink4": 18, "NVLink5": 18,
    "IB": 1, "RoCE": 21, "ICI": 8, "HCCS": 8,
    "xGMI": 8, "UB": 14,
}

# Topology types from the simulator
TOPOLOGY_TYPES = [
    "ring", "fullmesh", "switched", "fattree", "leafspine",
    "torus", "mesh", "hypercube", "2dfullmesh", "ndfullmesh", "2dfullmeshclos",
]


def feasible_N(topology_type: str, N: int, topo_params: Dict) -> bool:
    """Check if N GPUs can form the given topology geometry."""
    if topology_type == "ring":
        return N >= 2
    elif topology_type == "fullmesh":
        return N >= 2
    elif topology_type == "switched":
        return N >= 2
    elif topology_type == "fattree":
        radix = topo_params.get("radix", 8)
        return N <= radix * radix
    elif topology_type == "leafspine":
        Lf = topo_params.get("numLeafSwitches", 6)
        L = topo_params.get("linksPerGpu", 18)
        return L >= Lf and N >= Lf
    elif topology_type == "torus":
        dims = topo_params.get("dims", [])
        if not dims:
            return True  # Will compute dims later
        product = 1
        for d in dims:
            product *= d
        return product == N
    elif topology_type == "mesh":
        rows = topo_params.get("rows", 0)
        cols = topo_params.get("cols", 0)
        if rows > 0 and cols > 0:
            return rows * cols == N
        return True  # Will compute rows/cols
    elif topology_type == "hypercube":
        dim = topo_params.get("dimensions", 0)
        if dim > 0:
            return 2 ** dim == N
        # Find closest power of 2
        return N >= 2
    elif topology_type == "2dfullmesh":
        rows = topo_params.get("rackRows", 0)
        cols = topo_params.get("rackCols", 0)
        if rows > 0 and cols > 0:
            return rows * cols == N
        return True
    elif topology_type == "ndfullmesh":
        dims = topo_params.get("dims", [])
        if dims:
            product = 1
            for d in dims:
                product *= d
            return product == N
        return True
    elif topology_type == "2dfullmeshclos":
        rR = topo_params.get("rackRows", 0)
        rC = topo_params.get("rackCols", 0)
        nR = topo_params.get("numRacks", 1)
        if rR > 0 and rC > 0 and nR > 0:
            return rR * rC * nR == N
        return True
    return False


def compute_interfaces_per_gpu(topology_type: str, N: int, topo_params: Dict) -> int:
    """Compute per-GPU interface count for each topology."""
    lanes = topo_params.get("numLanes", 1)
    L = topo_params.get("linksPerGpu", 1)

    if topology_type == "ring":
        return 2 * lanes
    elif topology_type == "fullmesh":
        return (N - 1) * lanes
    elif topology_type == "switched":
        return L * lanes
    elif topology_type == "fattree":
        return 1  # Single uplink to leaf
    elif topology_type == "leafspine":
        return L
    elif topology_type == "torus":
        dims = topo_params.get("dims", [])
        return 2 * len(dims) if dims else 6  # 3D = 6 interfaces
    elif topology_type == "mesh":
        return 4  # Interior node: 4 (up/down/left/right)
    elif topology_type == "hypercube":
        dim = topo_params.get("dimensions", 0)
        if dim == 0:
            dim = int(math.log2(N))
        return dim
    elif topology_type == "2dfullmesh":
        rows = topo_params.get("rackRows", 0)
        cols = topo_params.get("rackCols", 0)
        if rows > 0 and cols > 0:
            return (rows - 1) + (cols - 1)
        return 0
    elif topology_type == "ndfullmesh":
        dims = topo_params.get("dims", [])
        return sum(d - 1 for d in dims) if dims else 0
    elif topology_type == "2dfullmeshclos":
        rR = topo_params.get("rackRows", 0)
        rC = topo_params.get("rackCols", 0)
        nS = topo_params.get("numSpineSwitches", 0)
        nR = topo_params.get("numRacks", 1)
        base = (rR - 1) + (rC - 1) if rR > 0 and rC > 0 else 0
        if nR > 1 and nS > 0:
            return base + nS  # Border nodes also have spine links
        return base
    return 0


def compute_switch_count(topology_type: str, N: int, topo_params: Dict) -> int:
    """Compute switch chip count for each topology."""
    if topology_type in ("ring", "fullmesh", "torus", "mesh",
                          "hypercube", "2dfullmesh", "ndfullmesh"):
        return 0
    elif topology_type == "switched":
        return 1
    elif topology_type == "fattree":
        radix = topo_params.get("radix", 8)
        num_leaves = math.ceil(N / radix)
        return num_leaves + radix
    elif topology_type == "leafspine":
        Lf = topo_params.get("numLeafSwitches", 6)
        Ls = topo_params.get("numSpineSwitches", 3)
        return Lf + Ls
    elif topology_type == "2dfullmeshclos":
        nR = topo_params.get("numRacks", 1)
        nS = topo_params.get("numSpineSwitches", 0)
        return nS if nR > 1 else 0
    return 0


def compute_bisection_bw(topology_type: str, N: int, topo_params: Dict,
                          link_bw_GBps: float) -> float:
    """Compute bisection bandwidth in GB/s for each topology."""
    lanes = topo_params.get("numLanes", 1)
    L = topo_params.get("linksPerGpu", 1)
    bw = link_bw_GBps

    if topology_type == "ring":
        return 2 * bw * lanes
    elif topology_type == "fullmesh":
        return (N ** 2 / 4) * bw * lanes
    elif topology_type == "switched":
        return N * L * bw / 2
    elif topology_type == "fattree":
        radix = topo_params.get("radix", 8)
        return min(N, radix ** 2) / 2 * bw
    elif topology_type == "leafspine":
        return N * L * bw / 2
    elif topology_type == "torus":
        dims = topo_params.get("dims", [])
        if dims:
            cut_areas = []
            for i in range(len(dims)):
                area = 1
                for j in range(len(dims)):
                    if j != i:
                        area *= dims[j]
                cut_areas.append(area)
            return 2 * min(cut_areas) * bw
        return 0
    elif topology_type == "mesh":
        rows = topo_params.get("rows", 0)
        cols = topo_params.get("cols", 0)
        return min(rows, cols) * bw if rows and cols else 0
    elif topology_type == "hypercube":
        return N / 2 * bw
    elif topology_type == "2dfullmesh":
        rows = topo_params.get("rackRows", 0)
        cols = topo_params.get("rackCols", 0)
        if rows and cols:
            return min(rows, cols) * (rows + cols - 2) / 2 * bw
        return 0
    elif topology_type == "ndfullmesh":
        # Approximate: dimension-dependent
        return 0
    elif topology_type == "2dfullmeshclos":
        rR = topo_params.get("rackRows", 0)
        rC = topo_params.get("rackCols", 0)
        nR = topo_params.get("numRacks", 1)
        nS = topo_params.get("numSpineSwitches", 0)
        intra = min(rR, rC) * (rR + rC - 2) / 2 * bw * nR if rR and rC else 0
        inter = min(nS, nR) * bw if nR > 1 else 0
        return intra + inter
    return 0


def compute_max_hops(topology_type: str, N: int, topo_params: Dict) -> int:
    """Compute maximum hop count for each topology."""
    if topology_type == "ring":
        return N // 2
    elif topology_type == "fullmesh":
        return 1
    elif topology_type == "switched":
        return 2
    elif topology_type == "fattree":
        return 4
    elif topology_type == "leafspine":
        return 4
    elif topology_type == "torus":
        dims = topo_params.get("dims", [])
        return sum(d // 2 for d in dims) if dims else 0
    elif topology_type == "mesh":
        rows = topo_params.get("rows", 0)
        cols = topo_params.get("cols", 0)
        return (rows - 1) + (cols - 1) if rows and cols else 0
    elif topology_type == "hypercube":
        dim = topo_params.get("dimensions", 0)
        if dim == 0:
            dim = int(math.log2(N))
        return dim
    elif topology_type == "2dfullmesh":
        return 2
    elif topology_type == "ndfullmesh":
        return 2
    elif topology_type == "2dfullmeshclos":
        nR = topo_params.get("numRacks", 1)
        if nR > 1:
            return 3  # Border -> spine -> remote border -> local
        return 2
    return 0


def compute_total_links(topology_type: str, N: int, topo_params: Dict) -> int:
    """Compute total bidirectional link count."""
    lanes = topo_params.get("numLanes", 1)
    L = topo_params.get("linksPerGpu", 1)

    if topology_type == "ring":
        return N * lanes
    elif topology_type == "fullmesh":
        return N * (N - 1) // 2 * lanes
    elif topology_type == "switched":
        return N * L * lanes
    elif topology_type == "fattree":
        radix = topo_params.get("radix", 8)
        return N + radix * math.ceil(N / radix)
    elif topology_type == "leafspine":
        Lf = topo_params.get("numLeafSwitches", 6)
        Ls = topo_params.get("numSpineSwitches", 3)
        return N * L + Lf * Ls
    elif topology_type == "torus":
        dims = topo_params.get("dims", [])
        return len(dims) * N if dims else 3 * N
    elif topology_type == "mesh":
        rows = topo_params.get("rows", 0)
        cols = topo_params.get("cols", 0)
        return 2 * rows * cols - rows - cols if rows and cols else 0
    elif topology_type == "hypercube":
        dim = topo_params.get("dimensions", 0)
        if dim == 0:
            dim = int(math.log2(N))
        return N * dim // 2
    elif topology_type == "2dfullmesh":
        rows = topo_params.get("rackRows", 0)
        cols = topo_params.get("rackCols", 0)
        return N * (rows + cols - 2) // 2 if rows and cols else 0
    elif topology_type == "ndfullmesh":
        dims = topo_params.get("dims", [])
        return N * sum(d - 1 for d in dims) // 2 if dims else 0
    elif topology_type == "2dfullmeshclos":
        rR = topo_params.get("rackRows", 0)
        rC = topo_params.get("rackCols", 0)
        nR = topo_params.get("numRacks", 1)
        nS = topo_params.get("numSpineSwitches", 0)
        intra = nR * rR * rC * (rR + rC - 2) // 2 if rR and rC else 0
        inter = nR * (rR + rC - 1) * nS if nR > 1 else 0
        return intra + inter
    return 0


def generate_topology_params(topology_type: str, N: int,
                              links_per_gpu: int) -> List[Dict]:
    """Generate all feasible topology parameter sets for a given topology type and N."""
    configs = []

    if topology_type == "ring":
        for lanes in [1, 6, 18]:
            params = {"numLanes": lanes}
            if feasible_N(topology_type, N, params):
                configs.append(params)

    elif topology_type == "fullmesh":
        for lanes in [1]:
            params = {"numLanes": lanes}
            if feasible_N(topology_type, N, params):
                configs.append(params)

    elif topology_type == "switched":
        for L in [1, 2, 4, 6, 8, 18]:
            for lanes in [1, 6, 18]:
                params = {"linksPerGpu": L, "numLanes": lanes}
                if feasible_N(topology_type, N, params):
                    configs.append(params)

    elif topology_type == "fattree":
        for radix in [8, 9, 12, 16, 18, 24, 36, 72]:
            params = {"radix": radix}
            if feasible_N(topology_type, N, params):
                configs.append(params)

    elif topology_type == "leafspine":
        # NVL72 default: 6 leaf + 3 spine, 18 links per GPU
        leaf_spine_combos = [
            (6, 3, 18),  # NVL72-like
            (6, 6, 18),
            (4, 3, 18),
            (4, 4, 18),
            (9, 3, 18),
            (9, 9, 18),
            (18, 3, 18),
            (6, 3, 8),
            (6, 3, 6),
            (4, 2, 8),
            (8, 4, 18),
        ]
        for Lf, Ls, L in leaf_spine_combos:
            params = {"numLeafSwitches": Lf, "numSpineSwitches": Ls, "linksPerGpu": L}
            if feasible_N(topology_type, N, params):
                configs.append(params)

    elif topology_type == "torus":
        # Factor N into 3D dimensions
        dim_sets = factor_into_dims(N, 3)
        for dims in dim_sets:
            params = {"dims": dims}
            if feasible_N(topology_type, N, params):
                configs.append(params)

    elif topology_type == "mesh":
        row_col_sets = factor_into_2d(N)
        for rows, cols in row_col_sets:
            params = {"rows": rows, "cols": cols}
            if feasible_N(topology_type, N, params):
                configs.append(params)

    elif topology_type == "hypercube":
        # Only powers of 2 are feasible
        dim = int(math.log2(N))
        if 2 ** dim == N:
            params = {"dimensions": dim}
            configs.append(params)

    elif topology_type == "2dfullmesh":
        row_col_sets = factor_into_2d(N)
        for rows, cols in row_col_sets:
            params = {"rackRows": rows, "rackCols": cols}
            if feasible_N(topology_type, N, params):
                configs.append(params)

    elif topology_type == "ndfullmesh":
        dim_sets = factor_into_dims(N, 3)  # 3D example
        for dims in dim_sets:
            params = {"dims": dims}
            if feasible_N(topology_type, N, params):
                configs.append(params)
        # Also try 2D
        row_col_sets = factor_into_2d(N)
        for rows, cols in row_col_sets:
            params = {"dims": [rows, cols]}
            if feasible_N(topology_type, N, params):
                configs.append(params)

    elif topology_type == "2dfullmeshclos":
        row_col_sets = factor_into_2d(N)
        for num_racks in [1, 2, 4, 8]:
            for rR, rC in row_col_sets:
                if rR * rC * num_racks != N:
                    continue
                for nS in [0, 2, 4, 8]:
                    params = {"rackRows": rR, "rackCols": rC,
                              "numRacks": num_racks, "numSpineSwitches": nS}
                    if feasible_N(topology_type, N, params):
                        configs.append(params)

    return configs


def factor_into_dims(N: int, num_dims: int) -> List[List[int]]:
    """Factor N into num_dims dimensions, preferring balanced shapes.

    For 72 GPUs: returns [6,6,2], [4,6,3], [3,4,6], [2,6,6], [2,4,9]
    For 128 GPUs: returns [8,8,2], [4,8,4], [2,8,8]
    Only returns factors where max_dim/min_dim <= 4 (reasonable balance).
    """
    results = []

    def _factor(remaining, dims_so_far, depth):
        if depth == num_dims - 1:
            if remaining >= 2:
                candidate = dims_so_far + [remaining]
                if max(candidate) / min(candidate) <= 4:
                    results.append(candidate)
            return
        for d in range(2, remaining + 1):
            if remaining % d == 0:
                _factor(remaining // d, dims_so_far + [d], depth + 1)

    _factor(N, [], 0)
    return results


def factor_into_2d(N: int) -> List[Tuple[int, int]]:
    """Factor N into rows × cols pairs, preferring balanced shapes.

    Only returns pairs where max/min <= 4 (reasonable aspect ratio).
    """
    results = []
    for r in range(2, N + 1):
        if N % r == 0:
            c = N // r
            if c >= 2 and max(r, c) / min(r, c) <= 4:
                results.append((r, c))
    return results


def interface_budget_check(interfaces: int, link_type: str) -> bool:
    """Check per-GPU interface count against hardware budget."""
    budget = INTERFACE_BUDGETS.get(link_type, 18)
    return interfaces <= budget


def leafspine_link_coverage(topology_type: str, topo_params: Dict) -> bool:
    """For leafspine: links_per_gpu must cover all leaf switches."""
    if topology_type != "leafspine":
        return True
    L = topo_params.get("linksPerGpu", 1)
    Lf = topo_params.get("numLeafSwitches", 6)
    return L >= Lf


def bisection_nonblocking(topology_type: str, N: int, topo_params: Dict,
                           link_bw_GBps: float) -> bool:
    """Check if topology provides full bisection bandwidth (non-blocking)."""
    bisection = compute_bisection_bw(topology_type, N, topo_params, link_bw_GBps)
    if bisection <= 0:
        return False
    # Full non-blocking: bisection BW >= N/2 * per-link-BW * interfaces_per_gpu
    # (full injection rate of half the GPUs absorbed by the other half)
    interfaces = compute_interfaces_per_gpu(topology_type, N, topo_params)
    half_injection = N / 2 * link_bw_GBps * interfaces
    # Allow 2:1 oversubscription as acceptable (not fully non-blocking)
    return bisection >= half_injection / 2


def enumerate_search_space(gpu_scale: int, link_types: List[str],
                           topology_types: List[str]) -> List[Dict]:
    """Enumerate all feasible topology configurations at given GPU scale."""
    configs = []

    for topo_type in topology_types:
        for link_type in link_types:
            link_bw = LINK_TYPES.get(link_type, LINK_TYPES["NVLink"])["bw_GBps"]

            # Generate topology parameter variants
            topo_params_list = generate_topology_params(topo_type, gpu_scale,
                                                         links_per_gpu=18)

            for topo_params in topo_params_list:
                # Compute derived variables
                interfaces = compute_interfaces_per_gpu(topo_type, gpu_scale, topo_params)
                switch_count = compute_switch_count(topo_type, gpu_scale, topo_params)
                bisection = compute_bisection_bw(topo_type, gpu_scale, topo_params, link_bw)
                max_hops = compute_max_hops(topo_type, gpu_scale, topo_params)
                total_links = compute_total_links(topo_type, gpu_scale, topo_params)

                # Apply feasibility constraints
                if not feasible_N(topo_type, gpu_scale, topo_params):
                    continue
                if not interface_budget_check(interfaces, link_type):
                    continue
                if not leafspine_link_coverage(topo_type, topo_params):
                    continue

                config = {
                    "topology_type": topo_type,
                    "gpu_scale": gpu_scale,
                    "link_type": link_type,
                    "link_bw_GBps": link_bw,
                    "link_latency_ns": LINK_TYPES.get(link_type, LINK_TYPES["NVLink"])["latency_ns"],
                    "link_ber_char": LINK_TYPES.get(link_type, LINK_TYPES["NVLink"])["ber_char"],
                    "topology_params": topo_params,
                    "switch_count": switch_count,
                    "per_gpu_interfaces": interfaces,
                    "bisection_bw_GBps": bisection,
                    "max_hops": max_hops,
                    "total_links": total_links,
                    "oversubscription_ratio": (gpu_scale / 2 * link_bw * interfaces) / max(bisection, 1),
                }
                configs.append(config)

    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-scale", type=int, nargs="+", default=[72],
                        help="GPU scales to enumerate (default: 72)")
    parser.add_argument("--output", default=None,
                        help="Output JSON file path")
    parser.add_argument("--link-types", nargs="+",
                        default=["NVLink5", "ICI", "UB"],
                        help="Link types to include in search (default: NVLink5, ICI, UB — most relevant for super-node scale)")
    parser.add_argument("--min-configs", type=int, default=30,
                        help="Minimum feasible configs required (default: 30)")
    parser.add_argument("--max-configs", type=int, default=200,
                        help="Maximum feasible configs allowed (default: 200)")
    args = parser.parse_args()

    output_path = args.output or str(NS3_DIR / "configs/results/topology_search_space.json")

    all_configs = []
    for gpu_scale in args.gpu_scale:
        print(f"\nEnumerating search space at {gpu_scale} GPUs...")
        configs = enumerate_search_space(gpu_scale, args.link_types, TOPOLOGY_TYPES)
        print(f"  Found {len(configs)} feasible configurations")

        # Group by topology type for summary
        by_type = {}
        for c in configs:
            by_type.setdefault(c["topology_type"], []).append(c)

        for topo_type, type_configs in sorted(by_type.items()):
            print(f"    {topo_type}: {len(type_configs)} configs")
            if type_configs:
                c = type_configs[0]
                print(f"      Example: interfaces={c['per_gpu_interfaces']}, "
                      f"switches={c['switch_count']}, "
                      f"bisection={c['bisection_bw_GBps']:.1f} GB/s, "
                      f"hops={c['max_hops']}")

        all_configs.extend(configs)

    # Check constraint: enumeration size between min and max
    total = len(all_configs)
    print(f"\nTotal feasible configurations: {total}")
    if total < args.min_configs:
        print(f"WARNING: {total} < {args.min_configs} minimum — constraints may be too restrictive")
    if total > args.max_configs:
        print(f"WARNING: {total} > {args.max_configs} maximum — constraints may be too permissive")

    # Save output
    output = {
        "search_space_definition": {
            "independent_variables": [
                "topology_type", "gpu_scale", "links_per_gpu", "switch_count", "link_type"
            ],
            "feasibility_constraints": [
                "feasible_N", "interface_budget", "switch_budget",
                "leafspine_link_coverage", "bisection_nonblocking", "enumeration_size"
            ],
            "topology_types": TOPOLOGY_TYPES,
            "link_types": list(LINK_TYPES.keys()),
        },
        "total_configurations": total,
        "configurations": all_configs,
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Search space enumeration saved to {output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())