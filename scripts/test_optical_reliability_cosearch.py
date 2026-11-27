#!/usr/bin/env python3

import unittest
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from optical_reliability_cosearch import (
    CalibratedReliabilityModel,
    ComponentResult,
    FEC_PROFILES,
    OpticalLookup,
    ReliabilityModel,
    _monotone_failure_result,
    _pipeline,
    prepare_candidates,
)


class ReliabilityModelTest(unittest.TestCase):
    def setUp(self):
        self.model = ReliabilityModel()
        self.base = np.array([1441.6])
        self.message = np.array([256 * 1024 * 1024.0])
        self.participants = np.array([1024.0])
        self.operations = np.array([1.0])
        self.hops = np.array([1.0])
        self.credits = np.array([128.0])

    def evaluate(self, profile, ber, mode="sack", buffer_bytes=1024 * 1024,
                 optical_fraction=0.5):
        return self.model.adjust(
            self.base,
            self.message,
            self.participants,
            self.operations,
            np.array([optical_fraction]),
            self.hops,
            self.credits,
            "tree",
            ber,
            FEC_PROFILES[profile],
            mode,
            buffer_bytes,
        )

    def test_reference_profile_is_identity(self):
        result = self.evaluate("rs544", 1e-9)
        self.assertAlmostEqual(result.latency_us[0], self.base[0], places=9)
        self.assertLess(result.expected_losses[0], 1e-20)

    def test_electrical_path_is_independent_of_protection(self):
        result = self.evaluate("off", 1e-3, optical_fraction=0.0)
        self.assertAlmostEqual(result.latency_us[0], self.base[0], places=9)
        self.assertEqual(result.expected_losses[0], 0.0)

    def test_stronger_fec_restores_high_ber_completion(self):
        weak = self.evaluate("rs528", 5e-4)
        kp4 = self.evaluate("rs544", 5e-4)
        self.assertGreater(weak.expected_losses[0], 0.5)
        self.assertLess(kp4.expected_losses[0], 0.5)

    def test_sack_reduces_retry_work(self):
        sack = self.evaluate("rs528", 3e-4, mode="sack")
        gbn = self.evaluate("rs528", 3e-4, mode="gobackn")
        self.assertLess(sack.latency_us[0], gbn.latency_us[0])

    def test_larger_retry_buffer_is_not_slower(self):
        small = self.evaluate("rs528", 3e-4, buffer_bytes=128 * 1024)
        large = self.evaluate("rs528", 3e-4, buffer_bytes=2 * 1024 * 1024)
        self.assertLessEqual(large.latency_us[0], small.latency_us[0])


class OpticalExposureTest(unittest.TestCase):
    def test_single_participant_is_local(self):
        fraction, hops, work_fraction = OpticalLookup(1024).one("par048", 1)
        self.assertEqual(fraction, 0.0)
        self.assertEqual(hops, 1.0)
        self.assertEqual(work_fraction, 0.0)

    def test_leaf_local_group_is_electrical(self):
        lookup = OpticalLookup(1024)
        leaf_spine = next(
            spec_id
            for spec_id, spec in lookup.specs.items()
            if spec.family == "leafspine"
        )
        self.assertEqual(lookup.one(leaf_spine, 4), (0.0, 1.0, 0.0))
        self.assertGreater(lookup.one(leaf_spine, 512)[0], 0.0)

    def test_decode_alltoall_uses_decode_pool_not_prefill_ep_degree(self):
        frame = pd.DataFrame(
            [
                {
                    "model": "deepseek-v3",
                    "context": "1m",
                    "spec_id": "par049",
                    "tp_p": 256,
                    "tp_d": 768,
                    "P": 256,
                    "ep": 1,
                    "D": 768,
                    "pcp": 16,
                    "dcp": 16,
                }
            ]
        )
        prepared = prepare_candidates(frame, OpticalLookup(1024)).iloc[0]
        self.assertEqual(prepared._prefill_ep_group, 1)
        self.assertEqual(prepared._prefill_ep_opt, 0.0)
        self.assertEqual(prepared._decode_ep_group, 768)
        self.assertGreater(prepared._decode_ep_opt, 0.0)


class ServingOverlapTest(unittest.TestCase):
    def test_retransmission_can_expose_a_hidden_communication_stage(self):
        baseline = _pipeline(
            [np.array([100.0]), np.array([20.0]), np.array([40.0]), np.array([20.0])],
            np.array([4.0]),
        )[0]
        delayed = _pipeline(
            [np.array([100.0]), np.array([200.0]), np.array([40.0]), np.array([20.0])],
            np.array([4.0]),
        )[0]
        self.assertEqual(baseline, 120.0)
        self.assertEqual(delayed, 240.0)

    def test_failed_route_cannot_improve_latency_or_reliability(self):
        failed = ComponentResult(
            latency_us=np.array([99.0, 103.0]),
            expected_losses=np.array([0.1, 0.3]),
        )
        healthy = ComponentResult(
            latency_us=np.array([100.0, 100.0]),
            expected_losses=np.array([0.2, 0.2]),
        )
        result = _monotone_failure_result(failed, healthy)
        np.testing.assert_allclose(result.latency_us, [100.0, 103.0])
        np.testing.assert_allclose(result.expected_losses, [0.2, 0.3])


class CalibratedReliabilityModelTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.surface = Path(self.tempdir.name) / "surface.csv"
        pd.DataFrame(
            [
                {
                    "spec_id": "par048",
                    "family": "3levelhier",
                    "ber": 1e-9,
                    "fec_profile": "rs576",
                    "retry_mode": "sack",
                    "retry_buffer_bytes": 2 * 1024 * 1024,
                    "reliable": True,
                    "permanentLosses_mean": 0.0,
                    "latency_scale": 1.0,
                },
                {
                    "spec_id": "par048",
                    "family": "3levelhier",
                    "ber": 1e-3,
                    "fec_profile": "rs576",
                    "retry_mode": "sack",
                    "retry_buffer_bytes": 2 * 1024 * 1024,
                    "reliable": True,
                    "permanentLosses_mean": 0.0,
                    "latency_scale": 1.5,
                }
            ]
        ).to_csv(self.surface, index=False)
        self.model = CalibratedReliabilityModel(
            self.surface, operation_surface_path=None
        )

    def tearDown(self):
        self.tempdir.cleanup()

    def test_calibration_scales_only_optical_work(self):
        result = self.model.adjust(
            base_us=np.array([100.0, 100.0]),
            message_bytes=np.array([256 * 1024 * 1024.0] * 2),
            participants=np.array([1024.0] * 2),
            operation_count=np.ones(2),
            optical_fraction=np.array([0.0, 0.5]),
            optical_hops=np.ones(2),
            credits=np.full(2, 128.0),
            collective="tree",
            ber=1e-3,
            profile=FEC_PROFILES["rs576"],
            retry_mode="sack",
            retry_buffer_bytes=2 * 1024 * 1024,
            spec_ids=np.array(["par048", "par048"]),
        )
        self.assertAlmostEqual(result.latency_us[0], 100.0)
        self.assertAlmostEqual(result.latency_us[1], 150.0)

    def test_excess_delay_scales_with_message_work(self):
        result = self.model.adjust(
            base_us=np.array([100.0]),
            message_bytes=np.array([128 * 1024 * 1024.0]),
            participants=np.array([1024.0]),
            operation_count=np.ones(1),
            optical_fraction=np.array([0.5]),
            optical_hops=np.ones(1),
            credits=np.full(1, 128.0),
            collective="tree",
            ber=1e-3,
            profile=FEC_PROFILES["rs576"],
            retry_mode="sack",
            retry_buffer_bytes=2 * 1024 * 1024,
            spec_ids=np.array(["par048"]),
        )
        self.assertAlmostEqual(result.latency_us[0], 125.0)

    def test_retry_curve_delays_the_whole_operation(self):
        operation_surface = Path(self.tempdir.name) / "operation_surface.csv"
        pd.DataFrame(
            [
                {
                    "spec_id": "par048",
                    "fec_profile": "rs576",
                    "retry_mode": "sack",
                    "retry_buffer_bytes": 2 * 1024 * 1024,
                    "data_size_bytes": 1024 * 1024,
                    "baseline_scale": 1.0,
                    "critical_path_fraction": 0.1,
                    "stress_reliable": True,
                },
                {
                    "spec_id": "par048",
                    "fec_profile": "rs576",
                    "retry_mode": "sack",
                    "retry_buffer_bytes": 2 * 1024 * 1024,
                    "data_size_bytes": 256 * 1024 * 1024,
                    "baseline_scale": 1.0,
                    "critical_path_fraction": 1.0,
                    "stress_reliable": True,
                },
            ]
        ).to_csv(operation_surface, index=False)
        model = CalibratedReliabilityModel(self.surface, operation_surface)
        result = model.adjust(
            base_us=np.array([100.0]),
            message_bytes=np.array([1024 * 1024.0]),
            participants=np.array([1024.0]),
            operation_count=np.ones(1),
            optical_fraction=np.array([0.5]),
            optical_hops=np.ones(1),
            credits=np.full(1, 128.0),
            collective="tree",
            ber=1e-3,
            profile=FEC_PROFILES["rs576"],
            retry_mode="sack",
            retry_buffer_bytes=2 * 1024 * 1024,
            spec_ids=np.array(["par048"]),
        )
        self.assertAlmostEqual(result.latency_us[0], 105.0)


if __name__ == "__main__":
    unittest.main()
