#!/usr/bin/env python3

import math
import unittest

from ocs_model import (
    OcsFabric,
    estimate_direct_alltoall,
    estimate_rhd_allreduce,
    estimate_ring_allreduce,
)


class OcsFabricTest(unittest.TestCase):
    def test_tpu_v4_parallel_plane_count(self):
        # TPU v4 exposes 96 links from each of 64 cubes to 48 Palomar OCSes.
        # The 128 active ports accept two ports from every cube.
        fabric = OcsFabric(
            num_groups=64,
            ports_per_group=96,
            radix=128,
        )
        self.assertEqual(fabric.ports_per_group_per_switch, 2)
        self.assertEqual(fabric.switch_count, 48)

    def test_radix_must_cover_every_group(self):
        with self.assertRaisesRegex(ValueError, "cannot attach"):
            OcsFabric(num_groups=1024, ports_per_group=1, radix=512)

    def test_more_lanes_reduce_static_ring_transfer_time(self):
        narrow = OcsFabric(
            num_groups=32,
            ports_per_group=4,
            radix=320,
            lanes_per_port=4,
        )
        wide = OcsFabric(
            num_groups=32,
            ports_per_group=8,
            radix=320,
            lanes_per_port=4,
        )
        narrow_result = estimate_ring_allreduce(narrow, 256 * 1024 * 1024)
        wide_result = estimate_ring_allreduce(wide, 256 * 1024 * 1024)
        self.assertAlmostEqual(
            narrow_result.transfer_us / wide_result.transfer_us, 2.0
        )
        self.assertEqual(narrow_result.reconfiguration_events, 0)

    def test_round_matched_reconfiguration_count(self):
        fabric = OcsFabric(
            num_groups=32,
            ports_per_group=8,
            radix=320,
            lanes_per_port=4,
            reconfiguration_us=5.0,
        )
        result = estimate_rhd_allreduce(fabric, 256 * 1024 * 1024)
        dimensions = int(math.log2(fabric.num_groups))
        self.assertEqual(result.algorithm_steps, 2 * dimensions)
        self.assertEqual(result.reconfiguration_events, 2 * dimensions - 1)

    def test_static_hypercube_trades_bandwidth_for_no_runtime_changes(self):
        fabric = OcsFabric(
            num_groups=32,
            ports_per_group=10,
            radix=320,
            lanes_per_port=4,
        )
        dynamic = estimate_rhd_allreduce(fabric, 256 * 1024 * 1024)
        static = estimate_rhd_allreduce(
            fabric,
            256 * 1024 * 1024,
            mapping="static_hypercube",
            charge_initial_reconfiguration=False,
        )
        self.assertEqual(static.reconfiguration_events, 0)
        self.assertLess(static.active_bandwidth_gbps, dynamic.active_bandwidth_gbps)

    def test_alltoall_batches_peers_by_available_circuits(self):
        fabric = OcsFabric(
            num_groups=32,
            ports_per_group=8,
            radix=320,
            lanes_per_port=4,
        )
        result = estimate_direct_alltoall(fabric, 32 * 1024 * 1024)
        self.assertEqual(result.circuit_configurations, math.ceil(31 / 8))
        self.assertEqual(result.reconfiguration_events, result.circuit_configurations)


if __name__ == "__main__":
    unittest.main()
