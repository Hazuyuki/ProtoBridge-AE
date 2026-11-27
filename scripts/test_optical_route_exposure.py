#!/usr/bin/env python3

import unittest

import numpy as np

from optical_route_exposure import (
    grouped_pd_route_exposure,
    grouped_route_exposure,
    route_exposure,
    route_hops,
)
from optical_scale_cosearch import case2_specs


class OpticalRouteExposureTest(unittest.TestCase):
    @staticmethod
    def spec(num_gpus, family, predicate=lambda spec: True):
        return next(
            spec
            for spec in case2_specs(num_gpus)
            if spec.family == family and predicate(spec)
        )

    def test_hypercube_route_counts_cross_row_dimension(self):
        spec = self.spec(512, "hypercube")
        total, optical = route_hops(
            spec,
            np.array([0], dtype=np.int64),
            np.array([256], dtype=np.int64),
        )
        self.assertEqual(total[0], 1.0)
        self.assertEqual(optical[0], 1.0)

    def test_rail_fat_tree_route_counts_each_endpoint_link(self):
        spec = self.spec(1024, "railfattree")
        total, optical = route_hops(
            spec,
            np.array([0, 900], dtype=np.int64),
            np.array([900, 950], dtype=np.int64),
        )
        np.testing.assert_array_equal(total, np.array([4.0, 4.0]))
        np.testing.assert_array_equal(optical, np.array([2.0, 2.0]))

    def test_clos_routes_count_upper_tier_links(self):
        fat_tree = self.spec(512, "fattree", lambda spec: spec.radix == 8)
        total, optical = route_hops(
            fat_tree,
            np.array([0], dtype=np.int64),
            np.array([8], dtype=np.int64),
        )
        self.assertEqual((total[0], optical[0]), (4.0, 2.0))

        hierarchy = self.spec(
            512,
            "3levelhier",
            lambda spec: spec.num_leaf == 8 and spec.num_mid == 4,
        )
        total, optical = route_hops(
            hierarchy,
            np.array([0, 0], dtype=np.int64),
            np.array([64, 128], dtype=np.int64),
        )
        np.testing.assert_array_equal(total, np.array([4.0, 6.0]))
        np.testing.assert_array_equal(optical, np.array([0.0, 2.0]))

    def test_dragonfly_inter_group_route_uses_global_optical_link(self):
        spec = self.spec(
            512,
            "dragonflyplus",
            lambda item: item.num_leaf == 8 and item.dfly_routers_per_group == 1,
        )
        total, optical = route_hops(
            spec,
            np.array([0], dtype=np.int64),
            np.array([64], dtype=np.int64),
        )
        self.assertEqual((total[0], optical[0]), (3.0, 1.0))

    def test_schedule_changes_leaf_spine_optical_exposure(self):
        spec = self.spec(
            8192,
            "leafspine",
            lambda item: item.num_leaf == 8 and item.num_spine == 8,
        )
        ring = route_exposure(spec, "ring")
        all_to_all = route_exposure(spec, "alltoall")
        self.assertLess(ring.transfer_fraction, 0.01)
        self.assertGreater(all_to_all.transfer_fraction, 0.8)
        self.assertGreater(all_to_all.work_fraction, 0.4)

    def test_pd_cut_uses_full_topology_routes(self):
        spec = self.spec(
            1024,
            "leafspine",
            lambda item: item.num_leaf == 8 and item.num_spine == 8,
        )
        exposure = route_exposure(
            spec,
            "pd",
            prefill_ranks=512,
            decode_ranks=512,
        )
        self.assertGreater(exposure.transfer_fraction, 0.8)
        self.assertEqual(exposure.optical_hops, 2.0)

    def test_small_groups_keep_their_full_fabric_placement(self):
        spec = self.spec(1024, "railfattree")
        exposure = grouped_route_exposure(spec, "ring", 8)
        self.assertGreater(exposure.transfer_fraction, 0.4)
        self.assertGreater(exposure.work_fraction, 0.4)

    def test_replicated_pd_groups_keep_their_full_fabric_placement(self):
        spec = self.spec(1024, "railfattree")
        exposure = grouped_pd_route_exposure(spec, 8, 8)
        self.assertGreater(exposure.transfer_fraction, 0.4)
        self.assertGreater(exposure.work_fraction, 0.4)


if __name__ == "__main__":
    unittest.main()
