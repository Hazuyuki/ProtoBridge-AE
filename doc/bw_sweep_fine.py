#!/usr/bin/env python3 -u
"""Fine BW sweep around best values for Tree LL and LL128."""

import json, re, subprocess, sys
from pathlib import Path

NS3_DIR = Path("/share_data/zhuyu/ns-3.47")
REF_DIR = NS3_DIR / "src/gpu-cluster/configs/reference"

NUM_LANES = 18
LATENCY_NS = 400
LL_THRESHOLD = 65536
LL128_THRESHOLD = 2097152
SPRAY_CHUNK_SIZE = 131072
LINKS_PER_GPU = 18

STARTUP = {1: 15000, 2: 25000, 3: 46000}
STARTUP_NVLS = 23000

# Full sizes for fine sweep
ALL_SIZES = [
    1024, 2048, 4096, 8192, 16384, 32768, 65536,
    131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608, 16777216,
    67108864, 268435456, 1073741824
]

def load_ref(algo, collective, proto):
    fn = REF_DIR / f"h200-{algo}-{collective}-8gpu-{proto}.json"
    if not fn.exists():
        return None
    d = json.load(open(fn))
    return {int(k): v for k, v in d['measurements'].items()}

def run_sim(topology, collective, algorithm, data_size, bandwidth_gbps,
            startup_ns, force_protocol, links_per_gpu=18,
            cut_through_delay_ns=200, timeout=180):
    args = [
        f"--topology={topology}",
        f"--collective={collective}",
        f"--algorithm={algorithm}",
        f"--protocolModel=ns3::NcclProtocolModel",
        f"--numGpus=8",
        f"--dataSize={data_size}",
        f"--bandwidth={bandwidth_gbps}",
        f"--latency={LATENCY_NS}",
        f"--startupLL={startup_ns}",
        f"--startupLL128={startup_ns}",
        f"--startupSIMPLE={startup_ns}",
        f"--startupNVLS={STARTUP_NVLS}",
        f"--startupPerGpuNs=0",
        f"--llThreshold={LL_THRESHOLD}",
        f"--ll128Threshold={LL128_THRESHOLD}",
        f"--numLanes={NUM_LANES}",
        f"--vcCredits=104857600",
        f"--sprayChunkSize={SPRAY_CHUNK_SIZE}",
        f"--perStepSwOverhead=0",
        f"--forceProtocol={force_protocol}",
        f"--startupAlltoAll=0",
        f"--linksPerGpu={links_per_gpu}",
        f"--switchVoqDepth=10000",
        f"--switchArbInterval=100",
        f"--switchCutThroughDelay={cut_through_delay_ns}",
    ]
    if algorithm in ("nvls", "sharp"):
        args.append(f"--sharpAggregationDelay=500")

    args_str = " ".join(args)
    cmd = f"./ns3 run 'gpu-cluster-sim {args_str}'"
    wire_est = data_size * 2 if force_protocol == 1 else data_size
    t = max(60, min(300, wire_est // 10000000 + 30))
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                                timeout=t, cwd=str(NS3_DIR))
        match = re.search(r"simTimeUs=(\d+\.?\d*)", result.stdout)
        if match:
            return float(match.group(1))
    except subprocess.TimeoutExpired:
        pass
    return None

def fine_sweep(algo, collective, topology, proto_name, bw_range, startup_ns):
    proto_id = {"ll": 1, "ll128": 2, "simple": 3}[proto_name]
    ref = load_ref(algo, collective, proto_name)
    if ref is None:
        print(f"  No reference data", flush=True)
        return {}

    sizes = [s for s in ALL_SIZES if s in ref]
    results = {}

    for bw in bw_range:
        total_error = 0
        count = 0
        for sz in sizes:
            sim = run_sim(topology, collective, algo, sz, bw,
                          startup_ns, proto_id)
            ref_time = ref[sz]
            if sim is None:
                continue
            error = abs(sim - ref_time) / ref_time * 100
            total_error += error
            count += 1
            sz_str = f"{sz/1024:.0f}K" if sz < 1024*1024 else f"{sz/1024**2:.0f}M" if sz < 1024**3 else "1G"
            print(f"    bw={bw} {sz_str}: sim={sim:.1f} ref={ref_time:.1f} err={error:.1f}%", flush=True)

        if count > 0:
            avg = total_error / count
            results[bw] = (avg, count)
            print(f"  bw={bw}: avg={avg:.1f}% ({count} sizes)", flush=True)
    return results

print("=== Fine BW sweep: Tree AllReduce LL (700-950) ===", flush=True)
r = fine_sweep("tree", "allreduce", "switched", "ll",
               range(700, 950, 50), STARTUP[1])
if r:
    best_bw = min(r, key=lambda b: r[b][0])
    print(f"BEST: bw={best_bw}, avg_error={r[best_bw][0]:.1f}%", flush=True)

print("\n=== Fine BW sweep: Tree AllReduce LL128 (700-1100) ===", flush=True)
r = fine_sweep("tree", "allreduce", "switched", "ll128",
               range(700, 1100, 50), STARTUP[2])
if r:
    best_bw = min(r, key=lambda b: r[b][0])
    print(f"BEST: bw={best_bw}, avg_error={r[best_bw][0]:.1f}%", flush=True)