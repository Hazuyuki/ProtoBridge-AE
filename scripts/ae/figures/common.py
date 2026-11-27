"""Paths and command-line options shared by the standalone figure scripts."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "artifacts/paper"
DRIVER = ROOT / "scripts/ae/reproduce.py"
SURROGATE = ROOT / "doc/paper/experiments/exp3_surrogate/scripts"


def options(number, description, *, workers=None, packet_inputs=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/paper",
                        help="root for generated measurements")
    if workers is not None:
        parser.add_argument("--workers", type=int, default=workers)
    args = parser.parse_args()
    if workers is not None and args.workers < 1:
        parser.error("--workers must be positive")
    args.output = args.output.resolve()
    args.dest = args.output / f"fig{number:02d}"
    if packet_inputs:
        args.packet_inputs = args.output / "surrogate-figures"
        for name in ("packets/runs.csv", "packets/execution.json", "allreduce.csv", "alltoall.csv"):
            if not (args.packet_inputs / name).is_file():
                parser.error(f"Missing {name}. Run surrogate_packets.py with the same --output first.")
        execution = json.loads((args.packet_inputs / "packets/execution.json").read_text())
        used = 0
        for name in ("allreduce.csv", "alltoall.csv"):
            with (args.packet_inputs / name).open() as stream:
                used += sum(int(row["repeats"]) for row in csv.DictReader(stream))
        if execution["total"] != 2640 or not used or used != execution["statuses"].get("complete"):
            parser.error("Incomplete packet acquisition or inconsistent seed counts. Run surrogate_packets.py.")
    args.dest.mkdir(parents=True, exist_ok=True)
    # Set these before importing numerical libraries or launching model fits.
    os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(args.output / "cache/matplotlib"),
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return args


def stages(args, *names, workers=None, timeout=600):
    for name in names:
        subprocess.run([sys.executable, DRIVER, name, "--output", args.output, "--resume",
                        "--workers", str(workers or args.workers), "--timeout", str(timeout)],
                       check=True)
