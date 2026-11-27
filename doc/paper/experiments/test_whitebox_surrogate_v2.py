#!/usr/bin/env python3

import math
import unittest

from whitebox_surrogate_v2 import make_1024_optical_fattree_theory, make_surrogate


class OpticalReliabilitySurrogateTest(unittest.TestCase):
    def setUp(self):
        self.model = make_surrogate("tree")
        self.base = dict(
            data_bytes=256 * 1024 * 1024,
            num_gpus=1024,
            algo="tree",
            credits=128,
            ber=3e-4,
            fec_enabled=True,
            llr_enabled=True,
            retry_buffer_bytes=1024 * 1024,
            optical_hops=2,
        )

    def test_packetization_sets_retry_buffer_requirement(self):
        self.assertEqual(
            self.model.required_retry_buffer_entries(
                self.base["data_bytes"], self.base["num_gpus"], "tree"),
            36,
        )
        self.assertEqual(
            self.model.required_retry_buffer_bytes(
                self.base["data_bytes"], self.base["num_gpus"], "tree"),
            559360,
        )

    def test_sack_retransmission_cost_is_below_gbn(self):
        fec = dict(fec_n=528, fec_k=514, fec_t=7)
        sack = self.model.predict(retry_mode="sack", **fec, **self.base)
        gbn = self.model.predict(retry_mode="gobackn", **fec, **self.base)
        self.assertLess(sack, gbn)

    def test_stronger_fec_reduces_residual_error(self):
        weak = self.model._post_fec_ber(3e-4, 528, 514, 7)
        kp4 = self.model._post_fec_ber(3e-4, 544, 514, 15)
        strong = self.model._post_fec_ber(3e-4, 576, 514, 31)
        self.assertGreater(weak, kp4)
        self.assertGreaterEqual(kp4, strong)

    def test_small_retry_buffer_adds_source_reload_cost(self):
        small = self.model.predict(
            fec_n=528,
            fec_k=514,
            fec_t=7,
            retry_mode="sack",
            retry_buffer_bytes=256 * 1024,
            strict_reliability=True,
            **{k: v for k, v in self.base.items() if k != "retry_buffer_bytes"},
        )
        full = self.model.predict(
            fec_n=528,
            fec_k=514,
            fec_t=7,
            retry_mode="sack",
            retry_buffer_bytes=560 * 1024,
            strict_reliability=True,
            **{k: v for k, v in self.base.items() if k != "retry_buffer_bytes"},
        )
        self.assertTrue(math.isfinite(small))
        self.assertGreater(small, full)

    def test_legacy_call_remains_finite(self):
        prediction = self.model.predict(
            256 * 1024 * 1024,
            8,
            "tree",
            128,
            ber=1e-9,
            fec_enabled=True,
            llr_enabled=True,
        )
        self.assertTrue(math.isfinite(prediction))

    def test_retry_limit_rejects_high_residual_error(self):
        model = make_1024_optical_fattree_theory()
        prediction = model.predict(
            fec_n=528,
            fec_k=514,
            fec_t=7,
            retry_mode="sack",
            retry_limit=16,
            strict_reliability=True,
            **{k: v for k, v in self.base.items() if k != "ber"},
            ber=5e-4,
        )
        self.assertTrue(math.isinf(prediction))


if __name__ == "__main__":
    unittest.main()
