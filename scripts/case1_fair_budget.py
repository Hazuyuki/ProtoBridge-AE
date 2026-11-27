#!/usr/bin/env python3
"""Physical bundle normalization for Case Study I.

Case I gives every GPU the same 18-link, 200-Gb/s directional budget.  A
topology edge may represent a bundle of those physical links.  This module is
shared by the analytical calibration and the packet-level validation driver so
that both paths use the same bundle rates.
"""

from __future__ import annotations

import math


LINKS_PER_GPU = 18
LINK_RATE_GBPS = 200.0
ENDPOINT_BANDWIDTH_GBPS = LINKS_PER_GPU * LINK_RATE_GBPS


def _factor_pair(n: int) -> tuple[int, int]:
    """Return a near-square factorization for a rebuilt direct topology."""
    n = max(1, int(n))
    row = max(
        value for value in range(1, math.isqrt(n) + 1) if n % value == 0
    )
    return row, n // row


def _rail_defaults(spec) -> tuple[int, int, int, int, int]:
    rails = int(spec.rail_count or 8)
    nodes_per_leaf = int(spec.rail_nodes_per_leaf or 32)
    n = max(1, int(spec.N))
    enclosures = math.ceil(n / rails)
    leaves = rails * math.ceil(enclosures / nodes_per_leaf)
    spines = int(spec.num_spine or 0)
    if spines <= 0:
        spines = next(
            value for value in (4, 8, 16, 32) if value >= math.ceil(leaves / 2)
        )
    links = int(spec.rail_links_per_spine or max(1, 32 // spines))
    cores = int(spec.rail_num_core or 0)
    return rails, nodes_per_leaf, spines, links, cores


def logical_bundle_rate_gbps(spec) -> float:
    """Return the rate of one logical edge bundle for ``spec``."""
    family = str(spec.family)
    if family == "ring":
        return ENDPOINT_BANDWIDTH_GBPS / 2.0
    if family == "mesh2d":
        return ENDPOINT_BANDWIDTH_GBPS / 4.0
    if family == "3d_torus":
        return ENDPOINT_BANDWIDTH_GBPS / 6.0
    if family == "hypercube":
        dimensions = max(1, int(spec.hypercube_dims or round(math.log2(spec.N))))
        return ENDPOINT_BANDWIDTH_GBPS / dimensions
    if family == "2dfullmesh":
        dimensions = tuple(value for value in spec.dims if value > 0)
        degree = max(1, sum(dimensions) - len(dimensions))
        return ENDPOINT_BANDWIDTH_GBPS / degree
    if family == "fullmesh":
        return ENDPOINT_BANDWIDTH_GBPS / max(1, int(spec.N) - 1)
    if family in {"railfattree", "fattree"}:
        return ENDPOINT_BANDWIDTH_GBPS
    if family == "nvl72":
        return ENDPOINT_BANDWIDTH_GBPS / max(1, int(spec.num_planes or 18))
    if family == "2dfullmeshclos":
        rows = max(1, int(spec.rack_rows or 1))
        cols = max(1, int(spec.rack_cols or 1))
        return ENDPOINT_BANDWIDTH_GBPS / max(1, rows + cols - 2)
    # Switched fabrics expose 18 GPU-facing physical links.  The logical
    # topology edge remains one 200-Gb/s link per switch plane or port.
    return LINK_RATE_GBPS


def fair_topology_cli(spec, participants: int | None = None) -> list[str]:
    """Emit topology arguments using the common 18-by-200-Gb/s budget."""
    n = int(participants or spec.N)
    # A collective may use a communicator smaller than the 128-GPU design.
    # Rebuild the concrete topology before emitting dimensions or switch
    # parameters; otherwise a changed --numGpus can be paired with stale
    # 128-GPU geometry.
    if n != int(spec.N) and hasattr(spec, "rebuild_at"):
        rebuilt = spec.rebuild_at(n)
        if rebuilt is not None:
            spec = rebuilt
    family = str(spec.family)
    topology = str(spec.ns3_topology)
    args = [
        f"--numGpus={n}",
        f"--topology={topology}",
        "--fabricType=NVLink",
        f"--bandwidth={int(ENDPOINT_BANDWIDTH_GBPS)}",
        "--numLanes=1",
    ]

    if family == "ring":
        args.append(f"--linkDataRate={int(logical_bundle_rate_gbps(spec))}")
    elif family == "mesh2d":
        rows, cols = tuple(spec.dims) if spec.dims else _factor_pair(n)
        args.extend(
            [
                f"--meshRows={int(rows)}",
                f"--meshCols={int(cols)}",
                f"--linkDataRate={int(logical_bundle_rate_gbps(spec))}",
            ]
        )
    elif family == "3d_torus":
        dims = tuple(spec.dims) if len(spec.dims) == 3 else (2, 2, max(1, n // 4))
        args.extend(
            [
                f"--torusDimX={int(dims[0])}",
                f"--torusDimY={int(dims[1])}",
                f"--torusDimZ={int(dims[2])}",
                f"--linkDataRate={int(logical_bundle_rate_gbps(spec))}",
            ]
        )
    elif family == "hypercube":
        dimensions = int(spec.hypercube_dims or round(math.log2(n)))
        args.extend(
            [
                f"--hypercubeDims={dimensions}",
                f"--linkDataRate={int(round(logical_bundle_rate_gbps(spec)))}",
            ]
        )
    elif family == "2dfullmesh":
        rows, cols = tuple(spec.dims) if spec.dims else _factor_pair(n)
        args.extend(
            [
                f"--rackRows={int(rows)}",
                f"--rackCols={int(cols)}",
                f"--linkDataRate={int(round(logical_bundle_rate_gbps(spec)))}",
            ]
        )
    elif family == "nvl72":
        planes = max(1, int(spec.num_planes or 18))
        args.extend(
            [
                f"--linksPerGpu={planes}",
                f"--nvl72SwitchPlanes={planes}",
                f"--nvl72GpusPerGroup={int(spec.nvl72_gpus_per_group or 8)}",
                f"--linkDataRate={int(round(ENDPOINT_BANDWIDTH_GBPS / planes))}",
            ]
        )
    elif family == "railfattree":
        rails, nodes_per_leaf, spines, links, cores = _rail_defaults(spec)
        args.extend(
            [
                "--linksPerGpu=1",
                f"--railCount={rails}",
                f"--railNodesPerLeaf={nodes_per_leaf}",
                f"--railSpineSwitches={spines}",
                f"--railLinksPerSpine={links}",
                f"--railCoreSwitches={cores}",
                f"--linkDataRate={int(ENDPOINT_BANDWIDTH_GBPS)}",
            ]
        )
    elif family == "fullmesh":
        args.append(f"--linkDataRate={int(round(logical_bundle_rate_gbps(spec)))}")
    elif family == "fattree":
        args.extend(
            [
                f"--fattreeRadix={int(spec.radix or 8)}",
                f"--linkDataRate={int(ENDPOINT_BANDWIDTH_GBPS)}",
            ]
        )
    elif family == "2dfullmeshclos":
        rows = max(1, int(spec.rack_rows or 1))
        cols = max(1, int(spec.rack_cols or 1))
        degree = max(1, rows + cols - 2)
        args.extend(
            [
                f"--numRacks={int(spec.num_racks or 1)}",
                f"--rackRows={rows}",
                f"--rackCols={cols}",
                "--numSpineSwitchesUb=0",
                f"--linkDataRate={int(round(ENDPOINT_BANDWIDTH_GBPS / degree))}",
            ]
        )
    else:
        # Switch and routed families use 18 separate GPU-facing 200-Gb/s
        # links.  Their internal links retain the configured 200-Gb/s rate.
        args.extend(
            [
                "--linksPerGpu=18",
                f"--linkDataRate={int(LINK_RATE_GBPS)}",
            ]
        )
        if family == "leafspine":
            args.extend(
                [
                    f"--leafSwitches={int(spec.num_leaf or 8)}",
                    f"--spineSwitches={int(spec.num_spine or 8)}",
                ]
            )
        elif family == "3levelhier":
            args.extend(
                [
                    f"--leafSwitches={int(spec.num_leaf or 8)}",
                    f"--hier3MidSwitches={int(spec.num_mid or 4)}",
                    f"--spineSwitches={int(spec.num_spine or 8)}",
                ]
            )
        elif family == "dragonflyplus":
            args.extend(
                [
                    f"--dflyGroups={int(spec.num_leaf or 8)}",
                    f"--dflyRoutersPerGroup={int(spec.dfly_routers_per_group or 1)}",
                ]
            )
        elif family == "multiplane":
            args.append(f"--multiPlaneCount={int(spec.num_planes or 4)}")
    return args


def fair_budget_metadata(spec) -> dict[str, object]:
    return {
        "physical_links_per_gpu": LINKS_PER_GPU,
        "physical_link_rate_gbps": LINK_RATE_GBPS,
        "endpoint_bandwidth_gbps": ENDPOINT_BANDWIDTH_GBPS,
        "logical_bundle_rate_gbps": logical_bundle_rate_gbps(spec),
        "family": str(spec.family),
    }
