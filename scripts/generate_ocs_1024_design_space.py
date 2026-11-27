#!/usr/bin/env python3
"""Enumerate the graph-based 1024-GPU CPO, EPS, and OCS design space."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import pandas as pd

from topo_grammar import parametric_specs, topo_feasible


REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO / "configs/results/ocs_1024_design_space"

NUM_GPUS = 1024
LANE_RATE_GBPS = 200
LANE_BUDGETS = (8, 16, 32, 64)
LANES_PER_LOGICAL_EDGE = (1, 2, 4, 8)
MEDIA_POLICIES = ("reach_gated", "all_optical")

OCS_PROFILES = (
    {
        "id": "P1",
        "technology": "Palomar-like MEMS",
        "lanes_per_port": 1,
        "radix": 128,
        "port_switch_us": 5000.0,
        "reconfiguration_us": 5000.0,
        "reconfiguration_basis": "modeled point in published millisecond range",
    },
    {
        "id": "P2",
        "technology": "CALIENT S320",
        "lanes_per_port": 4,
        "radix": 320,
        "port_switch_us": 50000.0,
        "reconfiguration_us": 200000.0,
        "reconfiguration_basis": "conservative full-fabric upper bound",
    },
)

# Direct graphs have GPU vertices and no packet-switch vertices. An OCS may
# rewire their optical edges at job setup, but it does not forward packets.
DIRECT_TOPOLOGIES = (
    {"family": "ring", "shape": "1024", "degree": 2, "edges": 1024},
    {"family": "mesh2d", "shape": "32x32", "degree": 4, "edges": 1984},
    {"family": "3d_torus", "shape": "8x8x16", "degree": 6, "edges": 3072},
    {"family": "hypercube", "shape": "10D", "degree": 10, "edges": 5120},
    {
        "family": "2dfullmesh",
        "shape": "32x32",
        "degree": 62,
        "edges": 31744,
    },
)

# These families contain packet-forwarding switches. Their concrete variants
# and switch counts come from the repository's existing topology grammar.
PACKET_FAMILIES = {
    "railfattree",
    "fattree",
    "leafspine",
    "3levelhier",
    "dragonflyplus",
    "2dfullmeshclos",
}


def _empty_row() -> dict[str, object]:
    return {
        "candidate_id": "",
        "num_gpus": NUM_GPUS,
        "topology_class": "",
        "topology_family": "",
        "topology_variant": "",
        "logical_shape": "",
        "switching_realization": "",
        "switch_tiers": 0,
        "packet_switch_count": 0,
        "logical_edge_count": 0,
        "lane_budget_per_gpu": 0,
        "base_lanes_per_gpu": 0,
        "payload_lanes_per_gpu": 0,
        "lanes_per_logical_edge": 0,
        "used_lanes_per_gpu": 0,
        "unused_lanes_per_gpu": 0,
        "stranded_ocs_lanes_per_gpu": 0,
        "media_policy": "",
        "ocs_profile": "",
        "ocs_lanes_per_port": 0,
        "ocs_radix": 0,
        "ocs_port_switch_us": 0.0,
        "ocs_reconfiguration_us": 0.0,
        "ocs_reconfiguration_basis": "",
        "ocs_edge_scope": "",
        "ocs_ports_per_gpu": 0,
        "ocs_total_circuits": 0,
        "ocs_max_circuits_per_device": 0,
        "ocs_device_lower_bound": 0,
        "ocs_count_requires_placement": False,
        "ocs_assignment_required": False,
        "topology_parameters": "{}",
        "feasible": True,
        "infeasible_reason": "",
    }


def _switch_tiers(spec) -> int:
    if spec.family == "railfattree":
        return 3 if spec.rail_num_core else 2
    if spec.family in {"3levelhier", "fattree"}:
        return 3
    return 2


def _topology_parameters(spec) -> str:
    fields = {
        "radix": spec.radix,
        "num_leaf": spec.num_leaf,
        "num_mid": spec.num_mid,
        "num_spine": spec.num_spine,
        "routers_per_group": spec.dfly_routers_per_group,
        "num_racks": spec.num_racks,
        "rack_rows": spec.rack_rows,
        "rack_cols": spec.rack_cols,
        "rail_count": spec.rail_count,
        "rail_nodes_per_leaf": spec.rail_nodes_per_leaf,
        "rail_links_per_spine": spec.rail_links_per_spine,
        "rail_num_core": spec.rail_num_core,
    }
    return json.dumps({key: value for key, value in fields.items() if value})


def _apply_lane_check(row: dict[str, object]) -> None:
    used = int(row["used_lanes_per_gpu"])
    budget = int(row["lane_budget_per_gpu"])
    row["unused_lanes_per_gpu"] = max(0, budget - used)
    if used > budget:
        row["feasible"] = False
        row["infeasible_reason"] = (
            f"requires {used} lanes per GPU but the selected budget is {budget}"
        )


def _fixed_direct_rows() -> Iterable[dict[str, object]]:
    for topology in DIRECT_TOPOLOGIES:
        degree = int(topology["degree"])
        for budget in LANE_BUDGETS:
            for lanes_per_edge in LANES_PER_LOGICAL_EDGE:
                used = degree * lanes_per_edge
                for media_policy in MEDIA_POLICIES:
                    row = _empty_row()
                    row.update(
                        topology_class="direct_graph",
                        topology_family=topology["family"],
                        topology_variant=(
                            f"{topology['family']}-{topology['shape']}"
                        ),
                        logical_shape=topology["shape"],
                        switching_realization="fixed_direct",
                        logical_edge_count=topology["edges"],
                        lane_budget_per_gpu=budget,
                        base_lanes_per_gpu=used,
                        payload_lanes_per_gpu=used,
                        lanes_per_logical_edge=lanes_per_edge,
                        used_lanes_per_gpu=used,
                        media_policy=media_policy,
                    )
                    _apply_lane_check(row)
                    yield row


def _ocs_direct_rows() -> Iterable[dict[str, object]]:
    for topology in DIRECT_TOPOLOGIES:
        degree = int(topology["degree"])
        edge_count = int(topology["edges"])
        for budget in LANE_BUDGETS:
            for lanes_per_edge in LANES_PER_LOGICAL_EDGE:
                payload_lanes = degree * lanes_per_edge
                for media_policy in MEDIA_POLICIES:
                    for profile in OCS_PROFILES:
                        lanes_per_port = int(profile["lanes_per_port"])
                        ports_per_edge = math.ceil(
                            lanes_per_edge / lanes_per_port
                        )
                        ports_per_gpu = degree * ports_per_edge
                        reserved_lanes = ports_per_gpu * lanes_per_port
                        row = _empty_row()
                        row.update(
                            topology_class="direct_graph",
                            topology_family=topology["family"],
                            topology_variant=(
                                f"{topology['family']}-{topology['shape']}"
                            ),
                            logical_shape=topology["shape"],
                            switching_realization="ocs_reconfigurable",
                            logical_edge_count=edge_count,
                            lane_budget_per_gpu=budget,
                            base_lanes_per_gpu=payload_lanes,
                            payload_lanes_per_gpu=payload_lanes,
                            lanes_per_logical_edge=lanes_per_edge,
                            used_lanes_per_gpu=reserved_lanes,
                            stranded_ocs_lanes_per_gpu=(
                                reserved_lanes - payload_lanes
                            ),
                            media_policy=media_policy,
                            ocs_profile=profile["id"],
                            ocs_lanes_per_port=lanes_per_port,
                            ocs_radix=profile["radix"],
                            ocs_port_switch_us=profile["port_switch_us"],
                            ocs_reconfiguration_us=(
                                profile["reconfiguration_us"]
                            ),
                            ocs_reconfiguration_basis=profile[
                                "reconfiguration_basis"
                            ],
                            ocs_edge_scope="direct_graph_edges",
                            ocs_ports_per_gpu=ports_per_gpu,
                            ocs_max_circuits_per_device=(
                                int(profile["radix"]) // 2
                            ),
                            ocs_assignment_required=True,
                        )
                        if media_policy == "all_optical":
                            total_circuits = edge_count * ports_per_edge
                            row["ocs_total_circuits"] = total_circuits
                            row["ocs_device_lower_bound"] = math.ceil(
                                2 * total_circuits / int(profile["radix"])
                            )
                        else:
                            # Placement decides which graph edges exceed
                            # electrical reach and therefore terminate at OCS.
                            row["ocs_count_requires_placement"] = True
                        _apply_lane_check(row)
                        yield row


def _packet_rows() -> Iterable[dict[str, object]]:
    for spec in parametric_specs(NUM_GPUS):
        if spec.family not in PACKET_FAMILIES:
            continue
        topology_ok, topology_reason = topo_feasible(
            spec, NUM_GPUS, NUM_GPUS, NUM_GPUS
        )
        base_lanes = int(spec.links_per_gpu)
        for budget in LANE_BUDGETS:
            for media_policy in MEDIA_POLICIES:
                fixed_row = _empty_row()
                fixed_row.update(
                    topology_class="packet_fabric",
                    topology_family=spec.family,
                    topology_variant=spec.spec_id,
                    switching_realization="eps_fixed",
                    switch_tiers=_switch_tiers(spec),
                    packet_switch_count=int(spec.switch_count),
                    lane_budget_per_gpu=budget,
                    base_lanes_per_gpu=base_lanes,
                    payload_lanes_per_gpu=base_lanes,
                    used_lanes_per_gpu=base_lanes,
                    media_policy=media_policy,
                    topology_parameters=_topology_parameters(spec),
                )
                _apply_lane_check(fixed_row)
                if not topology_ok:
                    fixed_row["feasible"] = False
                    fixed_row["infeasible_reason"] = topology_reason
                yield fixed_row

                # An OCS can configure optical edges between packet-switch
                # ports. The EPS vertices still buffer and forward packets;
                # placement determines which inter-switch edges use the OCS.
                for profile in OCS_PROFILES:
                    ocs_row = fixed_row.copy()
                    ocs_row.update(
                        switching_realization="eps_with_ocs",
                        ocs_profile=profile["id"],
                        ocs_lanes_per_port=profile["lanes_per_port"],
                        ocs_radix=profile["radix"],
                        ocs_port_switch_us=profile["port_switch_us"],
                        ocs_reconfiguration_us=profile[
                            "reconfiguration_us"
                        ],
                        ocs_reconfiguration_basis=profile[
                            "reconfiguration_basis"
                        ],
                        ocs_edge_scope="optical_inter_switch_edges",
                        ocs_max_circuits_per_device=(
                            int(profile["radix"]) // 2
                        ),
                        ocs_count_requires_placement=True,
                        ocs_assignment_required=True,
                    )
                    yield ocs_row


def enumerate_designs() -> pd.DataFrame:
    rows = [*_fixed_direct_rows(), *_ocs_direct_rows(), *_packet_rows()]
    frame = pd.DataFrame(rows)
    sort_columns = [
        "topology_class",
        "topology_family",
        "topology_variant",
        "switching_realization",
        "media_policy",
        "lane_budget_per_gpu",
        "lanes_per_logical_edge",
        "ocs_profile",
    ]
    frame = frame.sort_values(sort_columns, kind="stable").reset_index(drop=True)
    frame["candidate_id"] = [f"c2-{index:05d}" for index in range(len(frame))]
    return frame


def _dimension_rows() -> list[dict[str, str]]:
    return [
        {"scope": "fixed", "dimension": "GPU count", "values": "1024"},
        {
            "scope": "endpoint",
            "dimension": "unidirectional lane rate",
            "values": "200 Gb/s",
        },
        {
            "scope": "endpoint",
            "dimension": "lane budget per GPU",
            "values": "8, 16, 32, 64",
        },
        {
            "scope": "direct graph",
            "dimension": "topology",
            "values": ", ".join(item["family"] for item in DIRECT_TOPOLOGIES),
        },
        {
            "scope": "packet fabric",
            "dimension": "topology",
            "values": ", ".join(sorted(PACKET_FAMILIES)),
        },
        {
            "scope": "switching",
            "dimension": "realization",
            "values": (
                "fixed direct links, OCS-reconfigurable direct graph, "
                "fixed EPS fabric, EPS fabric with OCS-configured optical edges"
            ),
        },
        {
            "scope": "media",
            "dimension": "placement policy",
            "values": "reach-gated electrical/optical, all optical",
        },
        {
            "scope": "OCS",
            "dimension": "source-anchored profile",
            "values": (
                "P1: 128 active ports, 1 lane/port, 5 ms modeled point; "
                "P2: 320 ports, 4 lanes/port, <50 ms port, <200 ms full fabric"
            ),
        },
    ]


def _constraint_rows() -> list[dict[str, str]]:
    return [
        {
            "constraint": "GPU lane budget",
            "condition": "reserved endpoint lanes <= selected lane budget",
            "enforcement": "enumerator",
        },
        {
            "constraint": "whole OCS port",
            "condition": "edge e reserves ceil(m_e / w) * w lanes",
            "enforcement": "enumerator for direct graphs; placement for EPS edges",
        },
        {
            "constraint": "OCS radix",
            "condition": "simultaneous circuits per device <= floor(R / 2)",
            "enforcement": "device-assignment validator",
        },
        {
            "constraint": "OCS port assignment",
            "condition": "both circuit endpoints are cabled to the assigned OCS path",
            "enforcement": "device-assignment validator",
        },
        {
            "constraint": "OCS matching",
            "condition": "each physical port appears in at most one active circuit",
            "enforcement": "circuit validator",
        },
        {
            "constraint": "OCS path continuity",
            "condition": "every multi-stage circuit has a continuous optical path",
            "enforcement": "circuit validator",
        },
        {
            "constraint": "reconfiguration",
            "condition": "delay follows the changed-port scope; a new circuit remains unavailable until completion",
            "enforcement": "ProtoBridge/ns-3",
        },
        {
            "constraint": "reach and loss",
            "condition": "each fiber segment satisfies reach and optical loss limits",
            "enforcement": "placement validator",
        },
        {
            "constraint": "failed-fiber connectivity",
            "condition": "the graph remains connected after removing the failed fiber",
            "enforcement": "failure-aware route and circuit validator",
        },
    ]


def _write_report(output: Path, frame: pd.DataFrame) -> None:
    feasible = frame[frame["feasible"]]
    summary = (
        frame.groupby(
            ["topology_class", "switching_realization"], dropna=False
        )
        .agg(candidates=("feasible", "size"), feasible=("feasible", "sum"))
        .reset_index()
    )
    lines = [
        "# Graph-Based 1024-GPU CPO, EPS, and OCS Design Space",
        "",
        "These files enumerate topology, lane-budget, media-policy, and edge-",
        "realization templates. Candidate completion then applies physical ",
        "placement, per-edge media assignment, and device checks. No universal ",
        "local/global hierarchy is assumed.",
        "",
        "EPS candidates contain packet-forwarding switch vertices. P1 or P2 ",
        "OCS devices may realize optical edges in either a direct graph or an ",
        "EPS fabric. An OCS has no packet queue and is never substituted for ",
        "an EPS vertex.",
        "",
        "## Dimensions",
        "",
        "| Scope | Dimension | Values |",
        "|---|---|---|",
    ]
    for row in _dimension_rows():
        lines.append(
            f"| {row['scope']} | {row['dimension']} | {row['values']} |"
        )
    lines.extend(
        [
            "",
            "## Constraints",
            "",
            "| Constraint | Condition | Enforcement |",
            "|---|---|---|",
        ]
    )
    for row in _constraint_rows():
        lines.append(
            f"| {row['constraint']} | {row['condition']} | "
            f"{row['enforcement']} |"
        )
    lines.extend(
        [
            "",
            "## Cardinality",
            "",
            "| Topology class | Switching realization | Enumerated | Pass preliminary checks |",
            "|---|---|---:|---:|",
        ]
    )
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.topology_class} | {row.switching_realization} | "
            f"{int(row.candidates):,} | {int(row.feasible):,} |"
        )
    lines.extend(
        [
            "",
            f"Total: {len(frame):,} structural candidates; "
            f"{len(feasible):,} satisfy the preliminary graph and lane checks.",
            "",
            "For reach-gated OCS candidates, OCS device count is completed only ",
            "after graph placement identifies the edges beyond electrical reach.",
            "",
            "## Output files",
            "",
            "* `design_space.csv`: all structural candidates, including rejected rows.",
            "* `feasible_design_space.csv`: rows admitted by preliminary checks.",
            "* `dimensions.csv`: compact design-space definition.",
            "* `constraints.csv`: feasibility conditions and enforcement stage.",
            "* `summary.json`: machine-readable cardinalities.",
            "",
        ]
    )
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    frame = enumerate_designs()
    feasible = frame[frame["feasible"]].copy()
    frame.to_csv(args.output / "design_space.csv", index=False)
    feasible.to_csv(args.output / "feasible_design_space.csv", index=False)
    pd.DataFrame(_dimension_rows()).to_csv(
        args.output / "dimensions.csv", index=False
    )
    pd.DataFrame(_constraint_rows()).to_csv(
        args.output / "constraints.csv", index=False
    )

    grouped = (
        frame.groupby(
            ["topology_class", "switching_realization"], dropna=False
        )
        .agg(candidates=("feasible", "size"), feasible=("feasible", "sum"))
        .reset_index()
    )
    payload = {
        "num_gpus": NUM_GPUS,
        "total_candidates": int(len(frame)),
        "feasible_candidates": int(len(feasible)),
        "groups": grouped.to_dict(orient="records"),
    }
    (args.output / "summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    _write_report(args.output, frame)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
