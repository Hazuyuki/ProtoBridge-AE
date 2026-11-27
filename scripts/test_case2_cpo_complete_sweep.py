#!/usr/bin/env python3

from __future__ import annotations

import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_case2_cpo_complete_sweep import controlled_strategies


class CompleteCpoSweepTest(unittest.TestCase):
    def test_controlled_tp_uses_all_gpus_through_replication(self) -> None:
        strategies = controlled_strategies(1024)
        self.assertEqual(
            sorted({value["tp_p"] for value in strategies.values()}),
            [32, 64, 128, 256, 512, 1024],
        )
        for value in strategies.values():
            self.assertEqual(value["P"], 1024)
            self.assertEqual(value["D"], 1024)
            self.assertEqual(value["tp_p"], value["tp_d"])
            self.assertEqual(1024 % (value["tp_p"] * value["ep"]), 0)

    def test_invalid_tp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            controlled_strategies(1024, (96,))


if __name__ == "__main__":
    unittest.main()
