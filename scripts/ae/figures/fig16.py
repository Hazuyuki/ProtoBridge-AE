#!/usr/bin/env python3
"""Evaluate the serving model across pool bandwidths and fixed access latencies."""
import sys
from common import ROOT, options


if __name__ == "__main__":
    args = options(16, __doc__)
    sys.path.insert(0, str(ROOT / "scripts/ae"))
    from serving.pool_sensitivity import evaluate_sensitivity

    output = args.dest / "sensitivity.csv"
    evaluate_sensitivity(output)
    print(output)
