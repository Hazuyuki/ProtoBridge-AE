#!/usr/bin/env python3
"""Run SimAI and the serving surrogate for the nine TP and batch combinations."""
from common import options, stages


if __name__ == "__main__":
    args = options(13, __doc__, workers=16)
    stages(args, "simai")
    print(args.output / "simai/e2e.csv", args.output / "simai/summary.json")
