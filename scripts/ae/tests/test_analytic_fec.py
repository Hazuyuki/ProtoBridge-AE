"""Independent probability checks for the four-algorithm surrogate's FEC."""
import math
from pathlib import Path
import sys
import unittest

from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parents[3] /
    "doc/paper/experiments/exp3_surrogate/scripts"))
import unified_analytic_surrogate_v2 as model


class AnalyticFecTest(unittest.TestCase):
    def test_ten_bit_symbol_binomial_tail(self):
        for ber in (1e-8, 1e-6, 1e-4, 1e-3, 1e-2, .1, .2, .8, .99):
            with self.subTest(ber=ber):
                p_symbol = -math.expm1(10 * math.log1p(-ber))
                expected = binom.sf(15, 544, p_symbol)
                self.assertAlmostEqual(model.codeword_failure_probability(ber) / expected, 1, places=10)

    def test_packet_codeword_count(self):
        ber = 1e-3
        p_codeword = binom.sf(15, 544, -math.expm1(10 * math.log1p(-ber)))
        words = math.ceil(8 * model.CHUNK / (10 * 514))
        expected = -math.expm1(words * math.log1p(-p_codeword))
        actual = -math.expm1(model.CHUNK * 8 * math.log1p(-model.post_fec_ber(ber)))
        self.assertAlmostEqual(actual / expected, 1, places=12)

    def test_boundaries_and_no_cancellation_floor(self):
        self.assertEqual(model.post_fec_ber(0), 0)
        self.assertEqual(model.post_fec_ber(1), 1)
        self.assertGreater(model.codeword_failure_probability(1e-8), 0)
        self.assertLess(model.codeword_failure_probability(1e-8), 1e-60)


if __name__ == "__main__":
    unittest.main()
