#!/usr/bin/env python3
"""Common ns-3 experiment runner.

Reads a command list CSV, runs each command with per-command timeout,
writes one log per config ID, tracks status, and never overwrites
existing raw results unless --force is set.

Usage:
    python3 run_ns3.py \
        --commands exp2_fabric_state/commands/main.csv \
        --out doc/paper/experiments/exp2_fabric_state \
        --jobs 16 \
        --timeout-sec 7200

Command CSV format:
    config_id,command
    c001,"./ns3 run gpu-cluster-sim -- --numGpus=8 ..."

Output:
    logs/<config_id>.log       — stdout+stderr per run
    raw/status.csv             — config_id,status,return_code,start,end,elapsed_s
    raw/timeouts.csv           — config_id,command,elapsed_s,last_lines (for timeouts)
"""

import argparse
import csv
import os
import subprocess
import sys
import time
import json
import signal
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed


def run_one(config_id, command, timeout_sec, log_dir):
    """Run a single ns-3 command, return result dict."""
    log_path = log_dir / f"{config_id}.log"
    start = time.time()
    status = "ok"
    return_code = 0

    try:
        with open(log_path, "w") as logf:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=Path(__file__).resolve().parents[4] if command.startswith("build/scratch/") else None,
                stdout=logf,
                stderr=subprocess.STDOUT,
                timeout=timeout_sec,
            )
            return_code = proc.returncode
            if return_code != 0:
                status = "failed"
    except subprocess.TimeoutExpired:
        status = "timeout"
        return_code = -1
        # Read last lines for timeout report
        last_lines = ""
        try:
            with open(log_path) as f:
                lines = f.readlines()
                last_lines = "".join(lines[-5:])
        except:
            pass
        # Write timeout info
        elapsed = time.time() - start
        return {
            "config_id": config_id,
            "status": status,
            "return_code": return_code,
            "start": start,
            "end": time.time(),
            "elapsed_s": elapsed,
            "last_lines": last_lines,
        }
    except Exception as e:
        status = "failed"
        return_code = -2

    elapsed = time.time() - start
    return {
        "config_id": config_id,
        "status": status,
        "return_code": return_code,
        "start": start,
        "end": time.time(),
        "elapsed_s": elapsed,
        "last_lines": "",
    }


def main():
    parser = argparse.ArgumentParser(description="Run ns-3 experiment commands")
    parser.add_argument("--commands", required=True, help="Path to commands CSV")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--jobs", type=int, default=4, help="Parallel workers")
    parser.add_argument("--timeout-sec", type=int, default=7200, help="Per-command timeout")
    parser.add_argument("--force", action="store_true", help="Overwrite existing results")
    args = parser.parse_args()

    out_dir = Path(args.out)
    log_dir = out_dir / "logs"
    raw_dir = out_dir / "raw"
    log_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Read commands
    commands = []
    with open(args.commands) as f:
        reader = csv.DictReader(f)
        for row in reader:
            commands.append((row["config_id"], row["command"]))

    # Filter already-completed unless --force
    status_path = raw_dir / "status.csv"
    completed = set()
    if status_path.exists() and not args.force:
        with open(status_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["status"] == "ok":
                    completed.add(row["config_id"])

    todo = [(cid, cmd) for cid, cmd in commands if cid not in completed]
    print(f"Total: {len(commands)}, Already done: {len(completed)}, To run: {len(todo)}")

    if not todo:
        print("Nothing to run.")
        return

    # Run
    results = []
    timeouts = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(run_one, cid, cmd, args.timeout_sec, log_dir): cid
            for cid, cmd in todo
        }
        for future in as_completed(futures):
            cid = futures[future]
            try:
                result = future.result()
            except Exception as e:
                result = {
                    "config_id": cid,
                    "status": "failed",
                    "return_code": -3,
                    "start": 0,
                    "end": 0,
                    "elapsed_s": 0,
                    "last_lines": str(e),
                }
            results.append(result)
            if result["status"] == "timeout":
                timeouts.append(result)

            done = len(results)
            ok = sum(1 for r in results if r["status"] == "ok")
            fail = sum(1 for r in results if r["status"] == "failed")
            tmo = sum(1 for r in results if r["status"] == "timeout")
            print(f"  [{done}/{len(todo)}] ok={ok} fail={fail} timeout={tmo} last={cid}")

    # Write status.csv
    all_results = []
    if status_path.exists() and not args.force:
        with open(status_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                all_results.append(row)

    fieldnames = ["config_id", "status", "return_code", "start", "end", "elapsed_s"]
    for r in results:
        all_results.append({
            "config_id": r["config_id"],
            "status": r["status"],
            "return_code": r["return_code"],
            "start": r.get("start", ""),
            "end": r.get("end", ""),
            "elapsed_s": f"{r.get('elapsed_s', 0):.1f}",
        })

    with open(status_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    # Write timeouts.csv
    if timeouts:
        with open(raw_dir / "timeouts.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["config_id", "elapsed_s", "last_lines"])
            writer.writeheader()
            for t in timeouts:
                writer.writerow({
                    "config_id": t["config_id"],
                    "elapsed_s": f"{t['elapsed_s']:.1f}",
                    "last_lines": t["last_lines"][:500],
                })

    print(f"\nDone. ok={ok} failed={fail} timeout={tmo} total={len(results)}")


if __name__ == "__main__":
    main()
