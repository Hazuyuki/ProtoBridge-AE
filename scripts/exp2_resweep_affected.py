#!/usr/bin/env python3
"""Re-sweep only the configs affected by the bypass duplicate delivery bug.

Bug: In bypass reorder buffer mode, GBN retransmitted packets were delivered
as duplicates, causing the collective to advance progress on the same seqNum
twice, producing latency BELOW the BER=0 baseline.

Fix: Track (flowKey, seqNum) pairs in m_bypassDelivered and skip duplicates.

This script re-runs fec+retry and retry-only configs at BER points where
the old data showed suspicious sub-baseline latency.
"""
import subprocess, sys, json, os, time, math
from collections import defaultdict

NS3 = "/share_data/zhuyu/ns-3.47"
BASE = (
    "--numGpus=8 --topology=switched "
    "--bandwidth=80 --linkDataRate=80 --latency=100 --linksPerGpu=4 "
    "--startupLL=65000 --startupLL128=67000 --startupSIMPLE=95000 "
    "--llThreshold=8192 --ll128Threshold=262144 "
    "--vcCredits=104857600"
)

FEC_ARGS = "--fecEnabled=1 --fecN=544 --fecK=514 --fecT=15 --fecEncodeLatency=50 --fecDecodeLatency=80"
LLR_ARGS = "--llrEnabled=1 --llrMode=gobackn --llrRetryLimit=4294967295 --llrBufferSize=1000"

SEEDS = range(1, 11)
SIZES = [("1KB", 1024), ("4MB", 4194304)]
COLLECTIVES = [("allreduce", "tree"), ("alltoall", "ring")]

def make_extra_args(config, ber):
    if config == "fec+retry":
        return f"{FEC_ARGS} {LLR_ARGS} --ber={ber}"
    elif config == "retry-only":
        return f"--fecEnabled=0 {LLR_ARGS} --ber={ber}"
    else:
        raise ValueError(f"Unexpected config: {config}")

def timeout_for(config, size_label, ber):
    if config == "retry-only" and size_label == "4MB" and ber >= 1e-4:
        return 600
    if size_label == "4MB" and ber >= 5e-4:
        return 300
    return 120

# Only re-run fec+retry and retry-only
RE_SWEEP = [
    # (config, BERs to re-run for 1KB, BERs to re-run for 4MB)
    ("fec+retry",
     [0, 1e-9, 1e-8, 1e-7, 1e-6, 1e-4, 5e-4, 7e-4, 9e-4, 1e-3],
     [0, 1e-9, 1e-8, 1e-7, 1e-6, 1e-4, 5e-4, 7e-4, 9e-4, 1e-3]),
    ("retry-only",
     [0, 1e-9, 1e-8, 1e-7, 1e-6, 1e-4, 5e-4],
     [0, 1e-9, 1e-8, 1e-7, 1e-6]),
]

def run_one(collective, algorithm, size_label, size_bytes, config, ber, seed, timeout):
    extra = make_extra_args(config, ber)
    cmd = f"{NS3}/ns3 run 'gpu-cluster-sim {BASE} --collective={collective} --algorithm={algorithm} --dataSize={size_bytes} {extra} --RngRun={seed}'"
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        output = r.stdout + r.stderr
        sim_time = None
        for line in output.split('\n'):
            if line.startswith("simTimeUs="):
                try:
                    sim_time = float(line.split("=")[1].strip())
                except:
                    pass
        return {"config": config, "collective": collective, "algorithm": algorithm,
                "sizeLabel": size_label, "dataSizeBytes": size_bytes,
                "ber": ber, "seed": seed, "status": "complete" if sim_time else "error",
                "simTimeUs": sim_time}
    except subprocess.TimeoutExpired:
        return {"config": config, "collective": collective, "algorithm": algorithm,
                "sizeLabel": size_label, "dataSizeBytes": size_bytes,
                "ber": ber, "seed": seed, "status": "timeout", "simTimeUs": None}

# Load existing results
results_path = f"{NS3}/configs/results/exp2_tail_latency/exp2_tail_latency_results.json"
with open(results_path) as f:
    data = json.load(f)

old_raw = data["raw_results"]
old_stats = data["stats"]

# Remove old fec+retry and retry-only results from raw
keep_raw = [r for r in old_raw if r["config"] not in ("fec+retry", "retry-only")]
print(f"Keeping {len(keep_raw)} no-fec/fec-only results, replacing fec+retry/retry-only")

# Re-sweep
new_results = []
completed = 0
total = 0
for config, bers_1kb, bers_4mb in RE_SWEEP:
    for collective, algorithm in COLLECTIVES:
        for size_label, size_bytes in SIZES:
            bers = bers_1kb if size_label == "1KB" else bers_4mb
            for ber in bers:
                total += len(list(SEEDS))

print(f"Total re-sweep runs: {total}")

for config, bers_1kb, bers_4mb in RE_SWEEP:
    for collective, algorithm in COLLECTIVES:
        for size_label, size_bytes in SIZES:
            bers = bers_1kb if size_label == "1KB" else bers_4mb
            for ber in bers:
                to = timeout_for(config, size_label, ber)
                for seed in SEEDS:
                    r = run_one(collective, algorithm, size_label, size_bytes, config, ber, seed, to)
                    new_results.append(r)
                    completed += 1
                    if r["status"] == "complete":
                        print(f"  [{completed}/{total}] {config} {collective} {size_label} BER={ber} seed={seed}: {r['simTimeUs']:.1f}us")
                    else:
                        print(f"  [{completed}/{total}] {config} {collective} {size_label} BER={ber} seed={seed}: {r['status']}")

# Merge
all_raw = keep_raw + new_results

# Rebuild stats
stats = defaultdict(list)
for r in all_raw:
    if r["status"] == "complete" and r["simTimeUs"] is not None:
        # Filter stall results for fec-only
        if r["config"] == "fec-only" and r["simTimeUs"] > 1e9:
            continue
        key = str((r["config"], r["collective"], r["sizeLabel"], r["ber"]))
        stats[key].append(r["simTimeUs"])

data["raw_results"] = all_raw
data["stats"] = dict(stats)

with open(results_path, "w") as f:
    json.dump(data, f, indent=2)

print(f"\nDone. {completed} runs completed. Results saved to {results_path}")
