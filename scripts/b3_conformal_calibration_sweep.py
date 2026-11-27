#!/usr/bin/env python3
"""B3: Conformal calibration set — 300 ns-3 runs at 8-GPU scale.

4 topologies (hier_2level, leaf_spine, 3d_torus, fat_tree)
  x 3 collectives (AR/AG/A2A)
  x 5 sizes (1MB/4MB/16MB/64MB/256MB)
  x 5 seeds
  = 300 runs

Output: doc/paper/experiments/exp4_dse/conformal_calibration_set.csv
Used by B4 (dse_conformal_epsilon.py) to compute the 90th-percentile initial epsilon.
"""
import subprocess, os, time, csv, sys
from concurrent.futures import ProcessPoolExecutor, as_completed

NS3 = "/share_data/zhuyu/ns-3.47"
OUT_CSV = f"{NS3}/doc/paper/experiments/exp4_dse/conformal_calibration_set.csv"
LOG_DIR = f"{NS3}/doc/paper/experiments/exp4_dse/raw/conformal"
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

# H200-like calibration (matches exp1_2 microbench validation)
BASE = (
    "--numGpus=8 --bandwidth=850 --linkDataRate=80 --latency=400 "
    "--startupLL=15000 --startupLL128=15000 --startupSIMPLE=15000 "
    "--llThreshold=8192 --ll128Threshold=2097152 "
    "--numLanes=18 --vcCredits=104857600 --sprayChunkSize=131072 "
    "--forceProtocol=1 --fecEnabled=0 --llrEnabled=0 --ber=0"
)

# Topology configs for 8-GPU scale
TOPOS = {
    "hier_2level":  "--topology=leafspine --leafSwitches=1 --spineSwitches=1 --linksPerGpu=4",
    "leaf_spine":   "--topology=leafspine --leafSwitches=2 --spineSwitches=2 --linksPerGpu=4",
    "3d_torus":     "--topology=torus --torusDimX=2 --torusDimY=2 --torusDimZ=2",
    "fat_tree":     "--topology=fattree --fattreeRadix=4",
}

COLLECTIVES = {
    "AR":  ("allreduce",  "ring"),
    "AG":  ("allgather",  "ring"),
    "A2A": ("alltoall",   "ring"),
}

SIZES = [
    ("1MB",   1048576),
    ("4MB",   4194304),
    ("16MB",  16777216),
    ("64MB",  67108864),
    ("256MB", 268435456),
]

SEEDS = [1, 2, 3, 4, 5]


def run_one(args):
    topo_name, coll_key, size_label, size_bytes, seed = args
    collective, algorithm = COLLECTIVES[coll_key]
    topo_flags = TOPOS[topo_name]
    timeout = 600 if size_bytes >= 67108864 else 180
    cmd = (
        f"{NS3}/ns3 run 'gpu-cluster-sim {BASE} {topo_flags} "
        f"--collective={collective} --algorithm={algorithm} "
        f"--dataSize={size_bytes} --RngRun={seed}'"
    )
    t0 = time.time()
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        output = r.stdout + r.stderr
        sim_time = None
        status = "complete"
        for line in output.split('\n'):
            if line.startswith("simTimeUs="):
                try:
                    sim_time = float(line.split("=")[1].strip())
                except ValueError:
                    pass
        if sim_time is None:
            status = "no_output"
    except subprocess.TimeoutExpired:
        sim_time = None
        status = "timeout"
    elapsed = time.time() - t0
    return {
        "topology": topo_name, "collective": coll_key,
        "size_label": size_label, "dataSizeBytes": size_bytes,
        "seed": seed, "simTimeUs": sim_time,
        "status": status, "elapsed_s": round(elapsed, 1),
    }


def main():
    jobs = []
    for topo in TOPOS:
        for coll in COLLECTIVES:
            for _, sz in SIZES:
                for seed in SEEDS:
                    jobs.append((topo, coll, _, sz, seed))

    print(f"B3: Conformal calibration set — {len(jobs)} ns-3 runs, 8-way parallel")
    results = []
    done = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(run_one, j): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            done += 1
            sim_str = f"{r['simTimeUs']:.1f}us" if r['simTimeUs'] else r['status']
            if done % 20 == 0 or done <= 5:
                pct = 100.0 * done / len(jobs)
                eta = (time.time() - t0) / done * (len(jobs) - done)
                print(f"  [{done}/{len(jobs)}] {r['topology']} {r['collective']} "
                      f"{r['size_label']} s{r['seed']}: {sim_str}  "
                      f"({pct:.0f}%, ETA {eta:.0f}s)")

    # Write CSV
    fields = ["topology", "collective", "size_label", "dataSizeBytes",
              "seed", "simTimeUs", "status", "elapsed_s"]
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in sorted(results, key=lambda x: (x["topology"], x["collective"],
                                                 x["dataSizeBytes"], x["seed"])):
            w.writerow(r)

    n_complete = sum(1 for r in results if r["status"] == "complete")
    n_timeout = sum(1 for r in results if r["status"] == "timeout")
    n_noout = sum(1 for r in results if r["status"] == "no_output")
    print(f"\nDone: {n_complete} complete, {n_timeout} timeout, {n_noout} no_output")
    print(f"Saved to {OUT_CSV}")


if __name__ == "__main__":
    main()
