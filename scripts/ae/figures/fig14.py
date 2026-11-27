#!/usr/bin/env python3
"""Search the original pool candidates and select their Pareto frontier and both G1 endpoints with the frozen serving model."""
from common import options, stages


if __name__ == "__main__":
    args = options(14, __doc__, workers=8)
    stages(args, "figure14")
    print(args.dest / "designs.csv", args.dest / "frontier.csv", args.dest / "g1-selected.csv")
