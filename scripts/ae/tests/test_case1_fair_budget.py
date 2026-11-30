"""Checks for the common Case I endpoint-link budget."""

from __future__ import annotations

import math

from scripts.ae.serving.case1_fair_budget import (
    ENDPOINT_BANDWIDTH_GBPS,
    fair_topology_cli,
    logical_bundle_rate_gbps,
)
from scripts.ae.serving.case1_model import Case1Spec
from scripts.ae.serving.topo_grammar import enumerate_128gpu_specs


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
