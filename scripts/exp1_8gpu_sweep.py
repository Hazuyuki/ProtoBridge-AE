#!/usr/bin/env python3
"""Exp-1 size sweep: 8-GPU switched topology, comparing ns-3 vs BW model.
Same config as Exp-2: numGpus=8, switched, linkDataRate=80, linksPerGpu=4."""
import subprocess, json, os, time

NS3 = "/share_data/zhuyu/ns-3.47"
BASE = (
    "--numGpus=8 --topology=switched "
    "--bandwidth=80 --linkDataRate=80 --latency=100 --linksPerGpu=4 "
    "--startupLL=65000 --startupLL128=67000 --startupSIMPLE=95000 "
    "--llThreshold=8192 --ll128Threshold=262144 "
    "--vcCredits=104857600 --fecEnabled=0 --llrEnabled=0 --ber=0"
)

SIZES = [
    ("1KB", 1024), ("64KB", 65536), ("1MB", 1048576), ("4MB", 4194304),
    ("16MB", 16777216), ("64MB", 67108864), ("256MB", 268435456), ("1GB", 1073741824)
]
COLLECTIVES = [("allreduce", "tree"), ("alltoall", "ring")]
SEEDS = range(1, 4)  # 3 seeds for quick sweep

results = []
total = len(SIZES) * len(COLLECTIVES) * len(SEEDS)
done = 0

for collective, algorithm in COLLECTIVES:
    for label, size_bytes in SIZES:
        times = []
        for seed in SEEDS:
            timeout = 300 if size_bytes >= 67108864 else 120
            cmd = f"{NS3}/ns3 run 'gpu-cluster-sim {BASE} --collective={collective} --algorithm={algorithm} --dataSize={size_bytes} --RngRun={seed}'"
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
                times.append(sim_time)
            except subprocess.TimeoutExpired:
                times.append(None)
            done += 1
        
        valid = [t for t in times if t is not None]
        avg = sum(valid) / len(valid) if valid else None
        results.append({
            "collective": collective, "algorithm": algorithm,
            "sizeLabel": label, "dataSizeBytes": size_bytes,
            "simTimeUs": avg, "n_valid": len(valid), "n_total": len(times)
        })
        status = f"{avg:.1f}us" if avg else "TIMEOUT"
        print(f"  [{done}/{total}] {collective} {label}: {status}")

out = f"{NS3}/configs/results/motivation_72gpu/exp1_8gpu_results.json"
with open(out, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {out}")
