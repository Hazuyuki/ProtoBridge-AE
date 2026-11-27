#!/usr/bin/env python3
"""Checks for the common Case I endpoint-link budget."""

from __future__ import annotations

import math
from pathlib import Path
import sys


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from case1_fair_budget import (  # noqa: E402
    ENDPOINT_BANDWIDTH_GBPS,
    fair_topology_cli,
    logical_bundle_rate_gbps,
)
from run_case1_h200_surrogate import Case1Spec  # noqa: E402
from topo_grammar import enumerate_128gpu_specs  # noqa: E402


def _logical_degree(spec: Case1Spec) -> int:
    if spec.family == "ring":
        return 2
    if spec.family == "mesh2d":
        return 4
    if spec.family == "3d_torus":
        return 6
    if spec.family == "hypercube":
        return int(spec.hypercube_dims or round(math.log2(spec.N)))
    if spec.family == "2dfullmesh":
        return sum(spec.dims) - len(spec.dims)
    if spec.family == "fullmesh":
        return spec.N - 1
    if spec.family == "nvl72":
        return int(spec.num_planes or 18)
    if spec.family == "2dfullmeshclos":
        return int(spec.rack_rows or 1) + int(spec.rack_cols or 1) - 2
    if spec.family in {"fattree", "railfattree"}:
        return 1
    return 18


def _cli_values(arguments: list[str]) -> dict[str, str]:
    return {
        argument[2:].split("=", 1)[0]: argument.split("=", 1)[1]
        for argument in arguments
        if argument.startswith("--") and "=" in argument
    }


def test_logical_bundles_preserve_endpoint_budget() -> None:
    for source in enumerate_128gpu_specs(128):
        spec = Case1Spec(source)
        if not spec.feasible:
            continue
        aggregate = _logical_degree(spec) * logical_bundle_rate_gbps(spec)
        assert math.isclose(aggregate, ENDPOINT_BANDWIDTH_GBPS, rel_tol=1e-12)


def test_participant_rebuilds_emit_the_common_budget() -> None:
    for source in enumerate_128gpu_specs(128):
        base = Case1Spec(source)
        if not base.feasible:
            continue
        for participants in (4, 8, 16, 32, 64, 128):
            values = _cli_values(fair_topology_cli(base, participants))
            assert int(values["numGpus"]) == participants
            assert float(values["bandwidth"]) == ENDPOINT_BANDWIDTH_GBPS


def test_roft_and_nvl_use_explicit_physical_bundles() -> None:
    specs = [Case1Spec(source) for source in enumerate_128gpu_specs(128)]
    roft = next(spec for spec in specs if spec.family == "railfattree")
    nvl = next(
        spec
        for spec in specs
        if spec.family == "nvl72" and int(spec.num_planes or 0) == 18
    )
    roft_values = _cli_values(fair_topology_cli(roft, 128))
    nvl_values = _cli_values(fair_topology_cli(nvl, 128))
    assert roft_values["linksPerGpu"] == "1"
    assert roft_values["linkDataRate"] == "3600"
    assert nvl_values["linksPerGpu"] == "18"
    assert nvl_values["linkDataRate"] == "200"


def test_packet_export_rebuilds_small_nvl_communicators() -> None:
    from run_case1_frontier_ns3_validation import topology_cli
    source = next(s for s in enumerate_128gpu_specs(128)
                  if s.family == "nvl72" and s.num_planes == 18)
    for n in (2, 4, 8, 16, 32, 64, 128):
        rebuilt = source.rebuild_at(n)
        assert rebuilt is not None
        assert n % rebuilt.nvl72_gpus_per_group == 0
        args, metadata = topology_cli(source, n)
        values = _cli_values(args)
        assert values["nvl72SwitchPlanes"] == "18"
        assert values["linksPerGpu"] == "18"
        assert values["linkDataRate"] == "200"
        assert int(values["nvl72GpusPerGroup"]) <= n
        assert metadata["ns3_topology"] == "nvl72"


def test_packet_export_supports_current_fat_tree_frontier() -> None:
    from run_case1_frontier_ns3_validation import topology_cli
    source = next(s for s in enumerate_128gpu_specs(128) if s.family == "fattree")
    for n in (2, 16, 128):
        args, metadata = topology_cli(source, n)
        values = _cli_values(args)
        assert metadata["family"] == "fattree"
        assert values["topology"] == "fattree"
        assert values["linkDataRate"] == "3600"
        assert values["linksPerGpu"] == "1"
