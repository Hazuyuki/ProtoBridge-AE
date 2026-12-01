#!/usr/bin/env python3
"""Regenerate the packet observations for Figures 11 and 12."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from common import ROOT, SURROGATE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/paper")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output = args.output.resolve()
    sys.path[:0] = [str(ROOT / "scripts/ae"), str(SURROGATE)]
    import reproduce as ae
    from aggregate_rerun import aggregate_a2a, aggregate_ar
    from packet_parameters import SURROGATE_FIGURES

    ae.build(args)
    manifest = args.output / "binaries.json"
    exe = ae.binary(SimpleNamespace(output=args.output, binaries=manifest))
    dest = args.output / "surrogate-figures"
    commands = json.loads((ROOT / "configs/ae/surrogate-commands.json").read_text())
    jobs = [dict(config_id=row["config_id"], command=[exe, *row["argv"], *SURROGATE_FIGURES]) for row in commands]
    if len(jobs) != 2640 or len({job["config_id"] for job in jobs}) != 2640:
        raise ValueError("The packet command list is incomplete or contains duplicate seed IDs")
    run = SimpleNamespace(output=dest, workers=args.workers, timeout=300, resume=True, binaries=manifest)
    ae.run_jobs(run, "packets", jobs)
    results = dest / "packets/runs.csv"
    aggregate_ar(results, dest / "allreduce.csv")
    aggregate_a2a(results, dest / "alltoall.csv")
    print(dest)


if __name__ == "__main__":
    main()
