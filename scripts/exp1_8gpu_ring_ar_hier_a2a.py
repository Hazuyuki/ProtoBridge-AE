#!/usr/bin/env python3
"""8-GPU switched sweep: ring AllReduce + hierarchical AlltoAll."""

import json, subprocess, os

NS3 = "/share_data/zhuyu/ns-3.47"
BASE_ARGS = (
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

CONFIGS = [
    ("allreduce", "ring"),
    ("alltoall", "hierarchical"),
]

results = []
total = len(CONFIGS) * len(SIZES)
done = 0

for collective, algorithm in CONFIGS:
    print(f"\n=== {collective} {algorithm} ===")
    for label, size_bytes in SIZES:
        timeout = 300 if size_bytes >= 67108864 else 120
        cmd = f"{NS3}/ns3 run 'gpu-cluster-sim {BASE_ARGS} --collective={collective} --algorithm={algorithm} --dataSize={size_bytes} --RngRun=1'"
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
        except subprocess.TimeoutExpired:
            sim_time = None
        except Exception as e:
            sim_time = None

        results.append({
            "collective": collective, "algorithm": algorithm,
            "sizeLabel": label, "dataSizeBytes": size_bytes,
            "simTimeUs": sim_time,
        })
        done += 1
        status = f"{sim_time:.1f}us" if sim_time else "FAILED"
        print(f"  [{done}/{total}] {label}: {status}")

out = f"{NS3}/configs/results/motivation_72gpu/exp1_8gpu_ring_ar_hier_a2a.json"
with open(out, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {out}")
