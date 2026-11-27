#!/usr/bin/env python3
"""Generate manifest.json for an experiment.

Captures git state, build info, Python version, hostname, and
experiment parameters for reproducibility.

Usage:
    python3 manifest.py \
        --exp-dir doc/paper/experiments/exp1_protocolmodel \
        --params "scale=8,16,64 protocol=NCCL,UB,UALink"
"""

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from datetime import datetime


def get_git_info():
    """Get current git state."""
    info = {}
    try:
        info["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        info["branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        info["dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL
        ).decode().strip())
    except:
        info["commit"] = "unknown"
        info["branch"] = "unknown"
        info["dirty"] = True
    return info


def main():
    parser = argparse.ArgumentParser(description="Generate experiment manifest")
    parser.add_argument("--exp-dir", required=True, help="Experiment directory")
    parser.add_argument("--params", default="", help="Comma-separated key=value params")
    parser.add_argument("--notes", default="", help="Free-form notes")
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    manifest_path = exp_dir / "manifest.json"

    git_info = get_git_info()

    # Python packages
    try:
        pip_list = subprocess.check_output(
            [sys.executable, "-m", "pip", "list", "--format=json"],
            stderr=subprocess.DEVNULL
        ).decode()
        packages = {p["name"]: p["version"] for p in json.loads(pip_list)}
    except:
        packages = {}

    # CPU cores
    try:
        cpu_count = os.cpu_count() or 0
    except:
        cpu_count = 0

    manifest = {
        "git": git_info,
        "ns3_build": {
            "build_command": "./ns3 build",
            "binary_path": "build/scratch/ns3.47-gpu-cluster-sim",
        },
        "python": {
            "version": sys.version,
            "packages": packages,
        },
        "host": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "cpu_cores": cpu_count,
        },
        "timing": {
            "generated_at": datetime.now().isoformat(),
        },
        "notes": args.notes,
    }

    # Parse params
    if args.params:
        for pair in args.params.split(","):
            pair = pair.strip()
            if "=" in pair:
                k, v = pair.split("=", 1)
                manifest[k.strip()] = v.strip()

    exp_dir.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
