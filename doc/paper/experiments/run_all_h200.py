#!/usr/bin/env python3
"""Batch runner for all H200 experiments. Runs ns-3 commands in parallel."""
import csv, re, subprocess, sys, time, os, signal
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

EXPERIMENTS = [
    ("exp1_1", "doc/paper/experiments/exp1_protocolmodel/commands/exp1_1_commands.csv",
     "doc/paper/experiments/exp1_protocolmodel/logs"),
    ("exp1_2", "doc/paper/experiments/exp1_protocolmodel/commands/exp1_2_commands.csv",
     "doc/paper/experiments/exp1_protocolmodel/logs"),
    ("exp2_1", "doc/paper/experiments/exp2_fabric_state/commands/exp2_1_commands.csv",
     "doc/paper/experiments/exp2_fabric_state/logs"),
    ("exp2_2", "doc/paper/experiments/exp2_fabric_state/commands/exp2_2_commands.csv",
     "doc/paper/experiments/exp2_fabric_state/logs"),
    ("exp2_3", "doc/paper/experiments/exp2_fabric_state/commands/exp2_3_commands.csv",
     "doc/paper/experiments/exp2_fabric_state/logs"),
    ("exp3_1", "doc/paper/experiments/exp3_surrogate/commands/exp3_1_commands.csv",
     "doc/paper/experiments/exp3_surrogate/logs"),
    ("exp4",   "doc/paper/experiments/exp4_dse/commands/exp4_dse_commands.csv",
     "doc/paper/experiments/exp4_dse/logs"),
]

MAX_WORKERS = 12
TIMEOUT_SEC = 600  # 10 min per command
MIN_FREE_MEM_GB = 100  # Don't start new jobs if free mem below this


def get_free_mem_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // (1024 * 1024)
    except Exception:
        pass
    return 999  # Unknown — assume plenty


def run_one(cid, cmd, log_dir):
    # Wait for memory to be available before starting
    while get_free_mem_gb() < MIN_FREE_MEM_GB:
        time.sleep(5)

    log_path = Path(log_dir) / f"{cid}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(log_path, "w") as logf:
            proc = subprocess.Popen(cmd, shell=True, stdout=logf,
                                    stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                proc.wait(timeout=TIMEOUT_SEC)
            except subprocess.TimeoutExpired:
                # Kill the entire process group (shell + ns-3 child)
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    proc.kill()
                proc.wait()
                # Write timeout marker to log so resume skips it
                logf.write("\nRESULT_START\nstatus=timeout\nreason=runner_timeout\n")
                logf.flush()
                return (cid, "timeout", None, "timeout")
        with open(log_path) as f:
            content = f.read()
        m = re.search(r"simTimeUs=([\d.]+)", content)
        sim_time = float(m.group(1)) if m else None
        status_m = re.search(r"status=(\w+)", content)
        status = status_m.group(1) if status_m else "unknown"
        return (cid, status, sim_time, None)
    except Exception as e:
        return (cid, "error", None, str(e))


def run_experiment(name, csv_path, log_dir):
    commands = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            commands.append((row["config_id"], row["command"]))

    # Skip already completed: check both status.csv and existing log files
    completed = set()
    status_path = Path(log_dir) / "status.csv"
    if status_path.exists():
        with open(status_path) as f:
            for row in csv.DictReader(f):
                if row.get("status") == "complete":
                    completed.add(row["config_id"])

    # Also check existing log files for status=complete or status=timeout
    log_dir_path = Path(log_dir)
    for log_file in log_dir_path.glob("*.log"):
        if log_file.name == "status.log":
            continue
        cid = log_file.stem
        if cid in completed:
            continue
        try:
            with open(log_file) as f:
                content = f.read()
            if re.search(r"status=(complete|timeout)", content):
                completed.add(cid)
        except Exception:
            pass

    pending = [(cid, cmd) for cid, cmd in commands if cid not in completed]
    print(f"[{name}] {len(commands)} total, {len(completed)} done, {len(pending)} pending")

    if not pending:
        return

    results = []
    start = time.time()
    done_count = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(run_one, cid, cmd, log_dir): cid for cid, cmd in pending}
        for fut in as_completed(futures):
            results.append(fut.result())
            done_count += 1
            if done_count % 100 == 0:
                elapsed = time.time() - start
                rate = done_count / elapsed
                eta = (len(pending) - done_count) / rate if rate > 0 else 0
                print(f"  [{name}] {done_count}/{len(pending)} done, {rate:.1f}/s, ETA {eta:.0f}s")

    # Merge with existing status
    existing = []
    if status_path.exists():
        with open(status_path) as f:
            existing = list(csv.DictReader(f))
    existing_cids = {r["config_id"] for r in existing}
    merged = list(existing)
    for cid, status, sim_time, err in results:
        if cid not in existing_cids:
            merged.append({"config_id": cid, "status": status,
                           "simTimeUs": sim_time if sim_time else "",
                           "error": err or ""})

    with open(status_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["config_id", "status", "simTimeUs", "error"])
        writer.writeheader()
        for r in merged:
            writer.writerow(r)

    complete = sum(1 for r in results if r[1] == "complete")
    timeouts = sum(1 for r in results if r[1] == "timeout")
    errors = sum(1 for r in results if r[1] == "error")
    print(f"  [{name}] Done: {complete} complete, {timeouts} timeout, {errors} error ({time.time()-start:.0f}s)")


def main():
    exp_filter = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, csv_path, log_dir in EXPERIMENTS:
        if exp_filter != "all" and exp_filter != name:
            continue
        if not Path(csv_path).exists():
            print(f"[{name}] CSV not found: {csv_path}")
            continue
        run_experiment(name, csv_path, log_dir)


if __name__ == "__main__":
    main()
