#!/usr/bin/env python3

import unittest

import failure_aware_routing as routing
import numpy as np
import pandas as pd
from calibrate_optical_link_failure_surrogate import fit_family_alpha
from failure_aware_routing import (
    failure_impact,
    failure_alpha_for_family,
    graph_for,
    select_loaded_optical_link,
)
from optical_route_exposure import (
    grouped_communication_pairs,
    grouped_route_exposure,
)
from topo_grammar import parametric_specs


class FailureAwareRoutingTest(unittest.TestCase):
    @staticmethod
    def spec(n: int, family: str):
        return next(spec for spec in parametric_specs(n) if spec.family == family)

    def test_forced_optical_graph_selects_a_physical_link(self):
        spec = self.spec(16, "fattree")
        graph = graph_for(spec, force_inter_switch_optical=True)
        failed = select_loaded_optical_link(
            spec,
            force_inter_switch_optical=True,
        )
        self.assertGreaterEqual(failed, 0)
        self.assertTrue(graph.edges[failed].optical)

    def test_redundant_fat_tree_remains_connected(self):
        spec = self.spec(32, "fattree")
        impact = failure_impact(
            spec,
            "tree",
            32,
            force_inter_switch_optical=True,
        )
        self.assertEqual(impact.reachable_fraction, 1.0)
        self.assertGreaterEqual(impact.raw_latency_scale, 1.0)
        self.assertGreater(impact.affected_fraction, 0.0)

    def test_parallel_rail_bundle_loses_one_capacity_unit(self):
        spec = self.spec(16, "railfattree")
        graph = graph_for(spec, force_inter_switch_optical=True)
        failed = select_loaded_optical_link(
            spec,
            force_inter_switch_optical=True,
        )
        self.assertEqual(graph.edges[failed].capacity, 8)
        impact = failure_impact(
            spec,
            "tree",
            16,
            force_inter_switch_optical=True,
        )
        self.assertEqual(impact.reachable_fraction, 1.0)
        self.assertGreater(impact.capacity_pressure, 1.0)

    def test_tiered_rail_reroutes_over_remaining_uplinks(self):
        spec = self.spec(4096, "railfattree")
        impact = failure_impact(spec, "tree", 4096)
        self.assertEqual(impact.reachable_fraction, 1.0)
        self.assertEqual(impact.path_stretch, 1.0)
        self.assertAlmostEqual(impact.capacity_pressure, 32.0 / 31.0)

    def test_physical_placement_can_have_no_optical_link(self):
        spec = self.spec(128, "fattree")
        impact = failure_impact(spec, "tree", 128)
        self.assertEqual(impact.failed_edge, -1)
        self.assertEqual(impact.raw_latency_scale, 1.0)

    def test_healthy_graph_matches_independent_route_exposure(self):
        for family in (
            "hypercube",
            "railfattree",
            "fattree",
            "leafspine",
            "3levelhier",
            "dragonflyplus",
        ):
            with self.subTest(family=family):
                spec = self.spec(512, family)
                source, destination = grouped_communication_pairs(
                    spec, "tree", 64
                )
                graph = routing._route_metrics(
                    graph_for(spec), source, destination
                )
                independent = grouped_route_exposure(spec, "tree", 64)
                self.assertAlmostEqual(
                    graph.transfer_fraction, independent.transfer_fraction
                )
                self.assertAlmostEqual(
                    graph.optical_hops, independent.optical_hops
                )
                self.assertAlmostEqual(
                    graph.work_fraction, independent.work_fraction
                )
                self.assertAlmostEqual(
                    graph.mean_hops, independent.mean_total_hops
                )

    def test_unfitted_family_uses_pooled_calibration(self):
        calibration = {
            "__default__": 0.17,
            "fattree": 0.03,
        }
        self.assertEqual(
            failure_alpha_for_family(calibration, "fattree"), 0.03
        )
        self.assertEqual(
            failure_alpha_for_family(calibration, "hypercube"), 0.17
        )

    def test_measured_zero_family_coefficient_is_not_replaced(self):
        frame = pd.DataFrame(
            {
                "raw_scale": [1.2, 1.3],
                "observed_scale": [1.0, 1.0],
            }
        )
        self.assertEqual(fit_family_alpha(frame, fallback=0.17), 0.0)

    def test_failed_route_keeps_healthy_exposure_for_monotone_evaluation(self):
        frame = pd.DataFrame(
            {
                "_bulk_opt": [0.6],
                "_bulk_hops": [2.0],
                "_bulk_opt_work": [0.5],
            }
        )
        impact = routing.FailureImpact(
            failed_edge=0,
            failed_link="optical-0",
            reachable_fraction=1.0,
            affected_fraction=0.25,
            path_stretch=1.0,
            capacity_pressure=1.0,
            raw_latency_scale=1.0,
            transfer_fraction=0.2,
            optical_hops=1.0,
            work_fraction=0.1,
            mean_hops=2.0,
            sampled_transfers=4,
        )
        routing._preserve_healthy_exposure(frame, "bulk")
        routing._store_impacts(frame, "bulk", [impact])
        np.testing.assert_allclose(frame._bulk_healthy_opt, [0.6])
        np.testing.assert_allclose(frame._bulk_healthy_hops, [2.0])
        np.testing.assert_allclose(frame._bulk_healthy_opt_work, [0.5])
        np.testing.assert_allclose(frame._bulk_opt, [0.2])
        np.testing.assert_allclose(frame._bulk_hops, [1.0])
        np.testing.assert_allclose(frame._bulk_opt_work, [0.1])


if __name__ == "__main__":
    unittest.main()
