#!/usr/bin/env python3

import math
import unittest

import generate_ocs_1024_design_space as design_space


class OcsDesignSpaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = design_space.enumerate_designs()

    def test_candidate_cardinality(self):
        self.assertEqual(len(self.frame), 1536)
        self.assertEqual(int(self.frame.feasible.sum()), 1056)
        counts = (
            self.frame.groupby(["topology_class", "switching_realization"])
            .feasible.agg(["size", "sum"])
            .to_dict(orient="index")
        )
        self.assertEqual(
            counts,
            {
                ("direct_graph", "fixed_direct"): {"size": 160, "sum": 90},
                ("direct_graph", "ocs_reconfigurable"): {
                    "size": 320,
                    "sum": 162,
                },
                ("packet_fabric", "eps_fixed"): {"size": 352, "sum": 268},
                ("packet_fabric", "eps_with_ocs"): {
                    "size": 704,
                    "sum": 536,
                },
            },
        )

    def test_topology_library(self):
        direct = self.frame[self.frame.topology_class == "direct_graph"]
        self.assertEqual(
            set(direct.topology_family),
            {"ring", "mesh2d", "3d_torus", "hypercube", "2dfullmesh"},
        )

        packet = self.frame[self.frame.topology_class == "packet_fabric"]
        variants = packet.groupby("topology_family").topology_variant.nunique()
        self.assertEqual(
            variants.to_dict(),
            {
                "2dfullmeshclos": 4,
                "3levelhier": 18,
                "dragonflyplus": 6,
                "fattree": 3,
                "leafspine": 12,
                "railfattree": 1,
            },
        )

    def test_only_source_backed_ocs_profiles_are_enumerated(self):
        ocs = self.frame[self.frame.ocs_profile != ""]
        tuples = set(
            ocs[
                [
                    "ocs_profile",
                    "ocs_lanes_per_port",
                    "ocs_radix",
                    "ocs_port_switch_us",
                    "ocs_reconfiguration_us",
                    "ocs_reconfiguration_basis",
                ]
            ].itertuples(index=False, name=None)
        )
        self.assertEqual(
            tuples,
            {
                (
                    "P1",
                    1,
                    128,
                    5000.0,
                    5000.0,
                    "modeled point in published millisecond range",
                ),
                (
                    "P2",
                    4,
                    320,
                    50000.0,
                    200000.0,
                    "conservative full-fabric upper bound",
                ),
            },
        )

    def test_ocs_is_an_edge_realization_not_a_packet_switch(self):
        direct_ocs = self.frame[
            self.frame.switching_realization == "ocs_reconfigurable"
        ]
        self.assertTrue((direct_ocs.packet_switch_count == 0).all())
        self.assertTrue((direct_ocs.switch_tiers == 0).all())
        self.assertEqual(set(direct_ocs.ocs_edge_scope), {"direct_graph_edges"})
        self.assertTrue(direct_ocs.ocs_assignment_required.all())

        packet_ocs = self.frame[
            self.frame.switching_realization == "eps_with_ocs"
        ]
        self.assertTrue((packet_ocs.packet_switch_count > 0).all())
        self.assertEqual(
            set(packet_ocs.ocs_edge_scope), {"optical_inter_switch_edges"}
        )
        self.assertTrue(packet_ocs.ocs_assignment_required.all())

    def test_no_universal_local_global_schema(self):
        forbidden = {
            "local_switching",
            "global_switching",
            "local_domain_gpus",
            "global_ocs_profile",
            "local_ocs_profile",
        }
        self.assertFalse(forbidden.intersection(self.frame.columns))
        packet = self.frame[self.frame.topology_class == "packet_fabric"]
        self.assertEqual(set(packet.switch_tiers), {2, 3})

    def test_lane_budget_is_a_hard_feasibility_constraint(self):
        feasible = self.frame[self.frame.feasible]
        rejected = self.frame[~self.frame.feasible]
        self.assertTrue(
            (feasible.used_lanes_per_gpu <= feasible.lane_budget_per_gpu).all()
        )
        self.assertTrue(
            (rejected.used_lanes_per_gpu > rejected.lane_budget_per_gpu).all()
        )

    def test_ocs_lane_grouping_reserves_whole_ports(self):
        row = self.frame[
            (self.frame.topology_family == "hypercube")
            & (self.frame.switching_realization == "ocs_reconfigurable")
            & (self.frame.media_policy == "all_optical")
            & (self.frame.lane_budget_per_gpu == 32)
            & (self.frame.lanes_per_logical_edge == 1)
            & (self.frame.ocs_profile == "P2")
        ].iloc[0]
        self.assertEqual(row.payload_lanes_per_gpu, 10)
        self.assertEqual(row.ocs_ports_per_gpu, 10)
        self.assertEqual(row.used_lanes_per_gpu, 40)
        self.assertEqual(row.stranded_ocs_lanes_per_gpu, 30)
        self.assertFalse(row.feasible)

    def test_all_optical_direct_ocs_count_is_a_lower_bound(self):
        row = self.frame[
            (self.frame.topology_family == "ring")
            & (self.frame.switching_realization == "ocs_reconfigurable")
            & (self.frame.media_policy == "all_optical")
            & (self.frame.lane_budget_per_gpu == 8)
            & (self.frame.lanes_per_logical_edge == 4)
            & (self.frame.ocs_profile == "P2")
        ].iloc[0]
        expected_ports_per_gpu = 2 * math.ceil(4 / 4)
        expected_circuits = 1024 * math.ceil(4 / 4)
        expected_devices = math.ceil(2 * expected_circuits / 320)
        self.assertEqual(row.ocs_ports_per_gpu, expected_ports_per_gpu)
        self.assertEqual(row.ocs_total_circuits, expected_circuits)
        self.assertEqual(row.ocs_max_circuits_per_device, 160)
        self.assertEqual(row.ocs_device_lower_bound, expected_devices)
        self.assertFalse(row.ocs_count_requires_placement)

        reach_gated = self.frame[
            (self.frame.switching_realization == "ocs_reconfigurable")
            & (self.frame.media_policy == "reach_gated")
        ]
        self.assertTrue(reach_gated.ocs_count_requires_placement.all())

    def test_ocs_constraints_have_explicit_enforcement_stages(self):
        constraints = {
            row["constraint"]: row["enforcement"]
            for row in design_space._constraint_rows()
        }
        self.assertEqual(constraints["GPU lane budget"], "enumerator")
        self.assertEqual(
            constraints["OCS radix"], "device-assignment validator"
        )
        self.assertEqual(constraints["OCS matching"], "circuit validator")
        self.assertEqual(constraints["reconfiguration"], "ProtoBridge/ns-3")


if __name__ == "__main__":
    unittest.main()
