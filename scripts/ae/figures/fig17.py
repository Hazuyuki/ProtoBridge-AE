#!/usr/bin/env python3
"""Run the optical-link simulations and verify latencies and packet counters."""
from common import options, stages


if __name__ == "__main__":
    args = options(17, __doc__, workers=10)
    stages(args, "build", "cpo-operations")
    print(args.output / "cpo/operations/summary.json")
