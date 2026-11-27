#!/usr/bin/env python3
"""DSE Phase D3: Batch-run all unique ns-3 base configs × seeds.

Input:  ns3_base_runs.csv (336 unique base_key → cli_args)
Output: ns3_base_results.csv (base_key, seed, sim_time_us, wall_time_s)

Uses ProcessPoolExecutor with max_workers=8 (from memory: subprocess.run(shell=True,timeout)
leaves orphan ns-3 procs; use Popen+start_new_session+os.killpg).

Each run is given a 5-minute timeout; runs that timeout are recorded as -1.
"""
import csv, os, signal, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

BASE_CSV = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/ns3_base_runs.csv"
OUT_CSV = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/ns3_base_results.csv"
NS3_BIN = "/share_data/zhuyu/ns-3.47/ns3"
SEEDS = [1, 2, 3]
TIMEOUT_S = 300  # 5 min per run
MAX_WORKERS = 8


def run_one(args_tuple):
    base_key, cli_args, seed = args_tuple
    # Inject seed into CLI args (replace --RngRun=1 with --RngRun={seed})
    cli_args_seed = cli_args.replace("--RngRun=1", f"--RngRun={seed}")
    cmd = [NS3_BIN, "run", f"gpu-cluster-sim {cli_args_seed}"]
    t0 = time.time()
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True, text=True
        )
        try:
            stdout, _ = proc.communicate(timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait()
            return base_key, seed, -1.0, time.time() - t0
        # Parse simTimeUs from stdout
        sim_time = -1.0
        for line in stdout.splitlines():
            if line.startswith("simTimeUs="):
                sim_time = float(line.split("=")[1])
                break
        return base_key, seed, sim_time, time.time() - t0
    except Exception as e:
        return base_key, seed, -1.0, time.time() - t0


def main():
    base_rows = list(csv.DictReader(open(BASE_CSV)))
    print(f"Loaded {len(base_rows)} base runs")

    # Build task list
    tasks = []
    for row in base_rows:
        for seed in SEEDS:
            tasks.append((row["base_key"], row["cli_args"], seed))
    print(f"Total runs: {len(tasks)} ({len(base_rows)} configs × {len(SEEDS)} seeds)")
    print(f"Max workers: {MAX_WORKERS}")
    print(f"Timeout: {TIMEOUT_S}s per run")

    # Resume support: load existing results
    done = set()
    if os.path.exists(OUT_CSV):
        for row in csv.DictReader(open(OUT_CSV)):
            done.add((row["base_key"], int(row["seed"])))
        print(f"Resuming: {len(done)} runs already complete")
    tasks = [t for t in tasks if (t[0], t[2]) not in done]
    print(f"Remaining: {len(tasks)} runs")

    if not tasks:
        print("All runs complete.")
        return

    # Write header if new file
    write_header = not os.path.exists(OUT_CSV)
    out_f = open(OUT_CSV, "a", newline="")
    w = csv.DictWriter(out_f, fieldnames=["base_key", "seed", "sim_time_us", "wall_time_s"])
    if write_header:
        w.writeheader()

    t0 = time.time()
    completed = 0
    failed = 0
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(run_one, t): t for t in tasks}
        for fut in as_completed(futures):
            base_key, seed, sim_time, wall = fut.result()
            w.writerow({
                "base_key": base_key,
                "seed": seed,
                "sim_time_us": sim_time,
                "wall_time_s": round(wall, 2),
            })
            out_f.flush()
            completed += 1
            if sim_time < 0:
                failed += 1
            if completed % 50 == 0 or completed == len(tasks):
                elapsed = time.time() - t0
                rate = completed / elapsed
                eta = (len(tasks) - completed) / rate if rate > 0 else 0
                print(f"  [{completed}/{len(tasks)}] {elapsed:.0f}s elapsed, "
                      f"ETA {eta:.0f}s, {failed} failed")

    out_f.close()
    print(f"\nDone: {completed} runs, {failed} failed in {time.time()-t0:.0f}s")
    print(f"Results in {OUT_CSV}")


if __name__ == "__main__":
    main()
