#!/usr/bin/env python3
"""Measure four platforms and compare three ASTRA-sim backends."""
from common import options, stages


if __name__ == "__main__":
    args = options(9, __doc__, workers=16)
    stages(args, "build", "h200", "platform-calibration", "ub-simulator")
    stages(args, "ub-reference", "astra-baselines", "astra-calibration", workers=min(args.workers, 8), timeout=2400)
    stages(args, "fidelity-summary")
    print(args.output / "figures/fidelity-summary.json")
