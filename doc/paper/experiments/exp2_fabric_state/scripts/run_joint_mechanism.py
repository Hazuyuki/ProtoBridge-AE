#!/usr/bin/env python3
"""Run the joint-mechanism ns-3 commands sequentially and record simTimeUs.

Reads commands CSV, runs each binary, parses the summary line, appends results.
"""
import csv, subprocess, sys, time
from pathlib import Path

REPO = Path("/share_data/zhuyu/ns-3.47")
CMDS = REPO / "doc/paper/experiments/exp2_fabric_state/commands/joint_mechanism_commands.csv"
OUT = REPO / "doc/paper/experiments/exp2_fabric_state/parsed/joint_mechanism_results.csv"
LOG = REPO / "doc/paper/experiments/exp2_fabric_state/logs/joint_mechanism_run.log"

def parse_output(text: str) -> dict:
    # ns-3 gpu-cluster-sim prints "key=value" summary lines between RESULT markers
    fields = {}
    for line in text.splitlines():
        line = line.strip()
        if "=" in line and not line.startswith("--"):
            key, val = line.split("=", 1)
            fields[key.strip()] = val.strip()
    return fields

def main() -> None:
    with CMDS.open(newline="", encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)

    done = 0
    t0 = time.time()
    with LOG.open("w", encoding="ascii") as log, OUT.open("w", newline="", encoding="ascii") as out:
        fieldnames = ["config_id", "simTimeUs", "status", "retransmittedPackets",
                      "retryMisses", "retrySourceReloads", "fecUncorrectable"]
        writer = csv.DictWriter(out, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            cid = row["config_id"]
            cmd = row["command"]
            try:
                proc = subprocess.run(cmd.split(), capture_output=True, text=True, timeout=120)
                fields = parse_output(proc.stdout)
                sim_us = fields.get("simTimeUs", "")
                rec = {
                    "config_id": cid,
                    "simTimeUs": sim_us,
                    "status": fields.get("status", "unknown"),
                    "retransmittedPackets": fields.get("retransmittedPackets", fields.get("Retransmitted packets", "")),
                    "retryMisses": fields.get("retryMisses", fields.get("Retry misses", "")),
                    "retrySourceReloads": fields.get("retrySourceReloads", fields.get("Retry source reloads", "")),
                    "fecUncorrectable": fields.get("fecUncorrectable", fields.get("FEC uncorrectable", "")),
                }
                writer.writerow(rec)
                done += 1
                if done % 30 == 0:
                    out.flush()
                    print(f"{done}/{len(rows)} done ({time.time()-t0:.0f}s)", flush=True)
                log.write(f"{cid}: {rec['status']} simTimeUs={rec['simTimeUs']}\n")
            except subprocess.TimeoutExpired:
                log.write(f"{cid}: TIMEOUT\n")
                writer.writerow({"config_id": cid, "simTimeUs": "", "status": "timeout"})
            except Exception as e:
                log.write(f"{cid}: ERROR {e}\n")
                writer.writerow({"config_id": cid, "simTimeUs": "", "status": "error"})
    print(f"Finished {done}/{len(rows)} in {time.time()-t0:.0f}s -> {OUT}")

if __name__ == "__main__":
    main()
