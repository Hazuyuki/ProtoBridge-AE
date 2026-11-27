#!/usr/bin/env python3
"""Parse ns-3 simulation output logs into structured CSV.

Extracts simTimeUs, status, topology, collective, algorithm, numGpus,
dataSize, and other result fields from ns-3 RESULT_START/RESULT_END blocks.

Usage:
    python3 parse_ns3_output.py \
        --log-dir exp2_fabric_state/logs \
        --out exp2_fabric_state/parsed/results.csv
"""

import argparse
import re
import csv
from pathlib import Path


def parse_log(log_path):
    """Parse a single ns-3 log file, return dict of result fields."""
    result = {"config_id": log_path.stem, "status": "missing"}
    try:
        with open(log_path) as f:
            content = f.read()
    except:
        return result

    # Find RESULT_START ... RESULT_END block
    match = re.search(r"RESULT_START\n(.*?)RESULT_END", content, re.DOTALL)
    if not match:
        # Check for error indicators
        if "ERROR" in content or "ABORT" in content:
            result["status"] = "error"
        elif "timeout" in content.lower():
            result["status"] = "timeout"
        else:
            result["status"] = "no_result_block"
        return result

    block = match.group(1)
    result["status"] = "complete"

    for line in block.strip().split("\n"):
        line = line.strip()
        if "=" in line:
            key, val = line.split("=", 1)
            result[key] = val

    return result


def main():
    parser = argparse.ArgumentParser(description="Parse ns-3 output logs")
    parser.add_argument("--log-dir", required=True, help="Directory with log files")
    parser.add_argument("--out", required=True, help="Output CSV path")
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for log_path in sorted(log_dir.glob("*.log")):
        result = parse_log(log_path)
        results.append(result)

    if not results:
        print("No log files found.")
        return

    # Collect all keys
    all_keys = set()
    for r in results:
        all_keys.update(r.keys())
    all_keys.discard("config_id")
    fieldnames = ["config_id"] + sorted(all_keys)

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    # Summary
    status_counts = {}
    for r in results:
        s = r.get("status", "unknown")
        status_counts[s] = status_counts.get(s, 0) + 1

    print(f"Parsed {len(results)} logs -> {out_path}")
    for s, c in sorted(status_counts.items()):
        print(f"  {s}: {c}")


if __name__ == "__main__":
    main()
