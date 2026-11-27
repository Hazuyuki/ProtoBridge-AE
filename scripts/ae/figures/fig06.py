#!/usr/bin/env python3
"""Run the single and joint fabric mechanism experiments."""
from common import options, stages


if __name__ == "__main__":
    args = options(6, __doc__, workers=8)
    stages(args, "build", "mechanisms", "mechanism-formulas", "contention")
    print(args.output / "mechanisms/formula-validation.csv", args.output / "mechanisms/joint_validation.csv")
