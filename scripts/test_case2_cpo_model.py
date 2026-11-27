#!/usr/bin/env python3

from __future__ import annotations

import unittest
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from case2_cpo_model import (
    CPO_ENDPOINT_CONVERSION_NS,
    CpoHardwareProfile,
    CpoOpticalLookup,
    assert_no_hard_fault,
    case2_specs,
    compute_cpo_physics,
)


class Case2CpoModelTest(unittest.TestCase):
    def test_marvell_anchor_is_only_the_full_optical_32x200_point(self) -> None:
        anchored = CpoHardwareProfile(32, 200, "cpo_full_optical")
        reach_gated = CpoHardwareProfile(32, 200, "oe_original")
        projected = CpoHardwareProfile(64, 200, "cpo_full_optical")
        self.assertTrue(anchored.product_anchor)
        self.assertFalse(reach_gated.product_anchor)
        self.assertFalse(projected.product_anchor)
        self.assertEqual(anchored.endpoint_bandwidth_gbps, 6400.0)
        self.assertEqual(anchored.endpoint_bandwidth_gbytes_per_s, 800.0)

    def test_surrogate_converts_physical_gbps_to_gbytes_per_second(self) -> None:
        profile = CpoHardwareProfile(32, 200, "cpo_full_optical")
        ring = next(
            spec for spec in case2_specs(1024, profile) if spec.family == "ring"
        )
        self.assertEqual(ring.endpoint_bandwidth_gbps, 6400.0)
        self.assertEqual(ring.endpoint_bandwidth_gbytes_per_s, 800.0)
        self.assertEqual(ring.logical_link_gbps, 3200.0)
        self.assertEqual(ring.logical_link_gbytes_per_s, 400.0)
        self.assertEqual(ring.bisection_bandwidth_gbps, 6400.0)
        self.assertEqual(ring.bisection_bw_gbps, 800.0)
        self.assertEqual(ring.bw_eff_gbps, 800.0)

    def test_channel_gate_admits_more_topologies_at_64_channels(self) -> None:
        narrow = case2_specs(
            1024, CpoHardwareProfile(32, 200, "cpo_full_optical")
        )
        wide = case2_specs(
            1024, CpoHardwareProfile(64, 200, "cpo_full_optical")
        )
        self.assertLess(len(narrow), len(wide))
        self.assertTrue(all(spec.logical_attachments <= 32 for spec in narrow))
        self.assertTrue(all(spec.logical_attachments <= 64 for spec in wide))

    def test_full_optical_profile_marks_every_modeled_edge_optical(self) -> None:
        profile = CpoHardwareProfile(32, 200, "cpo_full_optical")
        ring = next(spec for spec in case2_specs(1024, profile) if spec.family == "ring")
        physics = compute_cpo_physics(ring)
        self.assertEqual(physics.optical_fraction, 1.0)
        self.assertEqual(
            float(ring.profile.endpoint_bandwidth_gbps), 32.0 * 200.0
        )
        self.assertEqual(CPO_ENDPOINT_CONVERSION_NS, 10.0)

    def test_route_lookup_uses_all_optical_hops(self) -> None:
        profile = CpoHardwareProfile(32, 200, "cpo_full_optical")
        specs = case2_specs(1024, profile)
        ring = next(spec for spec in specs if spec.family == "ring")
        lookup = CpoOpticalLookup(specs, 1024)
        fraction, hops, work = lookup.one(ring.spec_id, 128, "ring")
        self.assertEqual(fraction, 1.0)
        self.assertGreaterEqual(hops, 1.0)
        self.assertEqual(work, 1.0)

    def test_two_rank_mesh_rebuilds_as_one_by_two(self) -> None:
        profile = CpoHardwareProfile(128, 800, "cpo_full_optical")
        mesh = next(
            spec for spec in case2_specs(1024, profile)
            if spec.source_spec_id == "par007"
        )
        rebuilt = mesh.rebuild_at(2)
        self.assertEqual(rebuilt.N, 2)
        self.assertEqual(rebuilt.dims, (1, 2))
        self.assertEqual(rebuilt.source.N, 2)

    def test_hard_fault_guard(self) -> None:
        assert_no_hard_fault(pd.DataFrame({"hard_link_failure": [False]}))
        with self.assertRaises(RuntimeError):
            assert_no_hard_fault(pd.DataFrame({"hard_link_failure": [True]}))


if __name__ == "__main__":
    unittest.main()
