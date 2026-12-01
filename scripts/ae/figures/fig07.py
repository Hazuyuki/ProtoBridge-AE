#!/usr/bin/env python3
"""Run the Figure 7 AllReduce workloads and compare the two latency models."""
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from common import PAPER, ROOT, SURROGATE

sys.path[:0] = [str(ROOT / "scripts/ae"), str(SURROGATE), str(SURROGATE.parents[1])]
import reproduce as ae
from packet_parameters import ALLREDUCE_PREDICTION
from paper_plot_inputs import AR_PAT, latency_bandwidth_us
from whitebox_surrogate_v2 import make_surrogate


def read_rows(source):
    with source.open(newline="") as stream:
        return list(csv.DictReader(stream))


def acquire(output, workers, timeout, selected):
    args = SimpleNamespace(output=output, workers=workers, timeout=timeout, resume=True,
                           binaries=output / "binaries.json")
    ae.build(args)
    exe = ae.binary(args)
    commands = json.loads((ROOT / "configs/ae/surrogate-commands.json").read_text())
    jobs = [dict(config_id=row["config_id"], command=[exe, *row["argv"], *ALLREDUCE_PREDICTION])
            for row in commands if row["config_id"] in selected]
    if {job["config_id"] for job in jobs} != selected or len(jobs) != len(selected):
        raise ValueError("Figure 7 packet commands do not cover the reference seed list")
    return ae.run_jobs(args, "fig07/packets", jobs)


def analyze(rows, selected, dest):
    by_seed = {row["config_id"]: row for row in rows}
    if len(by_seed) != len(rows):
        raise ValueError("Duplicate packet seed")
    groups = defaultdict(list)
    for key in sorted(selected):
        row = by_seed.get(key)
        if row is None or row["status"] != "complete":
            raise ValueError(f"Missing completed Figure 7 packet measurement for {key}")
        latency = float(row["simTimeUs"])
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError(f"Invalid Figure 7 packet latency for {key}: {latency}")
        groups[key.rsplit("_r", 1)[0]].append(row)

    models = {name: make_surrogate(name) for name in ("ring", "tree", "nvls")}
    points = []
    for config_id, seeds in groups.items():
        row = seeds[0]
        n, name, size, ber, fec, llr, credits, _ = AR_PAT.fullmatch(row["config_id"]).groups()
        algo = {"rin": "ring", "tre": "tree", "nvl": "nvls"}[name]
        size, gpus = int(size), int(n)
        actual = mean(float(seed["simTimeUs"]) for seed in seeds)
        startup = float(row["startupLLNs"]) / 1000
        predicted = models[algo].predict(size, gpus, algo, int(credits), ber=float(ber),
                                         fec_enabled=bool(int(fec)), llr_enabled=bool(int(llr)),
                                         startup_us=startup)
        baseline = latency_bandwidth_us(size, gpus, algo)
        points.append(dict(config_id=config_id, algo=algo, data_size=size, actual_us=actual,
                           latency_bandwidth_us=baseline, surrogate_us=predicted,
                           latency_bandwidth_ape_pct=100 * abs(baseline / actual - 1),
                           surrogate_ape_pct=100 * abs(predicted / actual - 1)))
    ae.save_csv(dest / "predictions.csv", points)
    for key in ("algo", "data_size"):
        by_key = defaultdict(list)
        for point in points:
            by_key[point[key]].append(point)
        result = [
            {key: value,
             "latency_bandwidth_mape_pct": mean(p["latency_bandwidth_ape_pct"] for p in members),
             "surrogate_mape_pct": mean(p["surrogate_ape_pct"] for p in members)}
            for value, members in sorted(by_key.items())
        ]
        ae.save_csv(dest / f"{key}.csv", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/paper")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--timeout", type=int, default=450, help="time limit per packet simulation in seconds")
    parser.add_argument("--packet-runs", type=Path,
                        help="Analyze a recorded per-seed CSV instead of starting packet simulations")
    args = parser.parse_args()
    if min(args.workers, args.timeout) < 1:
        parser.error("--workers and --timeout must be positive")
    output = args.output.resolve()
    dest = output / "fig07"
    reference = PAPER / "fig07/packet-runs.csv"
    # The reference defines the same seed cohort in both modes. In simulation
    # mode the latency and startup fields used by analyze() come from the executable.
    reference_rows = read_rows(reference)
    selected = {row["config_id"] for row in reference_rows if row["status"] == "complete"}
    if not selected or len({row["config_id"] for row in reference_rows}) != len(reference_rows):
        raise ValueError("Figure 7 requires a nonempty seed cohort with unique run IDs")
    if args.packet_runs:
        source = args.packet_runs.resolve()
        rows = read_rows(source)
    else:
        rows = acquire(output, args.workers, args.timeout, selected)
        source = dest / "packets/runs.csv"
    analyze(rows, selected, dest)
    ae.save_json(dest / "measurement-source.json",
                 dict(mode="recorded" if args.packet_runs else "simulation",
                      path=os.path.relpath(source, dest), sha256=ae.sha(source)))
    print(dest / "algo.csv", dest / "data_size.csv")


if __name__ == "__main__":
    main()
