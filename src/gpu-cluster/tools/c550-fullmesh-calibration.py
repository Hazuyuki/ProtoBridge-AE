#!/usr/bin/env python3
"""Calibrate C550 fullmesh algorithm with per-GPU startup delays."""

from pathlib import Path
import subprocess
import json
import sys

NS3_DIR = str(Path(__file__).resolve().parents[3])
REF_DIR = f"{NS3_DIR}/src/gpu-cluster/configs/reference"

def run_sim(topology, collective, numGpus, dataSize, bandwidth, latency,
            startupLL, startupLL128, startupSIMPLE, startupPerGpuNs,
            llThreshold, ll128Threshold, algorithm):
    cmd = (
        f"{NS3_DIR}/ns3 run 'gpu-cluster-sim"
        f" --topology={topology} --collective={collective} --numGpus={numGpus}"
        f" --dataSize={dataSize} --protocolModel=ns3::NcclProtocolModel"
        f" --bandwidth={bandwidth} --latency={latency}"
        f" --startupLL={startupLL} --startupLL128={startupLL128}"
        f" --startupSIMPLE={startupSIMPLE} --startupPerGpuNs={startupPerGpuNs}"
        f" --llThreshold={llThreshold} --ll128Threshold={ll128Threshold}"
        f" --algorithm={algorithm}'"
    )
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    match = None
    for line in result.stdout.split('\n'):
        if 'simTimeUs=' in line:
            parts = line.split('simTimeUs=')
            match = float(parts[1].strip())
    return match

def load_ref(collective, numGpus):
    path = f"{REF_DIR}/c550-{collective}-{numGpus}gpu.json"
    with open(path) as f:
        data = json.load(f)
    return {int(k): v for k, v in data['measurements'].items()}

# Test sizes (key sizes across the range)
sizes = [8192, 65536, 131072, 524288, 1048576, 2097152]

# Per-GPU-count bandwidth (per-direction aggregate per GPU)
# compute_per_link_bandwidth divides by (N-1) for fullmesh algorithm
bw_by_gpu = {2: 58, 4: 86, 8: 112}

# Startup parameters: base=5000ns, perGpu=750ns
startup_base = 5000
perGpu = 750

ll_threshold = 65536  # 64KB: chunks below this use LL (50%), above use LL128/SIMPLE
ll128_threshold = 131072

collectives = ['allreduce']
gpu_counts = [2, 4, 8]

total_errors = []

for collective in collectives:
    ref = {}
    for ng in gpu_counts:
        ref[ng] = load_ref(collective, ng)

    for ng in gpu_counts:
        agg_bw = bw_by_gpu[ng]
        per_link_bw = agg_bw / (ng - 1)
        bw_gbps = int(per_link_bw * 8)
        startup = startup_base + perGpu * ng

        errors = []
        for sz in sizes:
            if sz not in ref[ng]:
                continue
            real_time = ref[ng][sz]

            sim_time = run_sim(
                'fullmesh', collective, ng, sz, bw_gbps, 500,
                startup_base, startup_base, startup_base, perGpu,
                ll_threshold, ll128_threshold, 'fullmesh'
            )
            if sim_time is None:
                continue

            error = abs(sim_time - real_time) / real_time * 100
            errors.append(error)
            print(f"  {ng}GPU {sz//1024}KB: sim={sim_time}µs real={real_time}µs error={error:.1f}%")

        avg_err = sum(errors) / len(errors) if errors else 0
        total_errors.extend(errors)
        print(f"  {ng}GPU avg={avg_err:.1f}%")

overall_avg = sum(total_errors) / len(total_errors) if total_errors else 0
print(f"\nOverall avg={overall_avg:.1f}%")