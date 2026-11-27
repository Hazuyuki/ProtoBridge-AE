#!/usr/bin/env python3 -u
"""Quick BW sweep for Tree AllReduce and AlltoAll with cut-through forwarding.
Only sweeps key sizes to find approximate best BW fast."""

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
CUT_THROUGH = 200

STARTUP = {1: 15000, 2: 25000, 3: 46000}
STARTUP_NVLS = 23000

# Key sizes for fast sweep
KEY_SIZES = [1024, 65536, 1048576, 16777216, 67108864, 1073741824]

def load_ref(algo, collective, proto):
    fn = REF_DIR / f"h200-{algo}-{collective}-8gpu-{proto}.json"
    if not fn.exists():
        return None
    d = json.load(open(fn))
    return {int(k): v for k, v in d['measurements'].items()}

def run_sim(topology, collective, algorithm, data_size, bandwidth_gbps,
            startup_ns, force_protocol, links_per_gpu=18,
            startup_alltoall_ns=0, startup_allgather_ns=0,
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
        f"--startupAlltoAll={startup_alltoall_ns}",
        f"--linksPerGpu={links_per_gpu}",
        f"--switchVoqDepth=10000",
        f"--switchArbInterval=100",
        f"--switchCutThroughDelay={cut_through_delay_ns}",
    ]
    if startup_allgather_ns > 0:
        args.append(f"--startupAllGather={startup_allgather_ns}")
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

def quick_sweep(algo, collective, topology, proto_name, bw_range,
                startup_ns, startup_alltoall=0, startup_allgather=0):
    proto_id = {"ll": 1, "ll128": 2, "simple": 3}[proto_name]
    ref = load_ref(algo, collective, proto_name)
    if ref is None:
        print(f"  No reference data for {algo}-{collective}-{proto_name}", flush=True)
        return {}

    sizes = [s for s in KEY_SIZES if s in ref]
    results = {}

    for bw in bw_range:
        total_error = 0
        count = 0
        per_size = {}
        for sz in sizes:
            sim = run_sim(topology, collective, algo, sz, bw,
                          startup_ns, proto_id,
                          startup_alltoall_ns=startup_alltoall,
                          startup_allgather_ns=startup_allgather)
            ref_time = ref[sz]
            if sim is None:
                print(f"    bw={bw} sz={sz}: TIMEOUT", flush=True)
                continue
            error = abs(sim - ref_time) / ref_time * 100
            total_error += error
            count += 1
            per_size[sz] = (sim, ref_time, error)
            sz_str = f"{sz/1024:.0f}K" if sz < 1024*1024 else f"{sz/1024**2:.0f}M" if sz < 1024**3 else "1G"
            print(f"    bw={bw} {sz_str}: sim={sim:.1f} ref={ref_time:.1f} err={error:.1f}%", flush=True)

        if count > 0:
            avg = total_error / count
            results[bw] = (avg, count, per_size)
            print(f"  bw={bw}: avg={avg:.1f}% ({count} sizes)", flush=True)
    return results

print("=" * 70, flush=True)
print("=== Tree AllReduce BW Sweep (with cut-through) ===", flush=True)
print("=" * 70, flush=True)

for proto_name, bw_range in [("ll", range(800, 2200, 200)),
                               ("ll128", range(800, 2200, 200)),
                               ("simple", range(600, 1800, 100))]:
    print(f"\n--- Tree AllReduce {proto_name.upper()} ---", flush=True)
    startup = STARTUP[{"ll": 1, "ll128": 2, "simple": 3}[proto_name]]
    r = quick_sweep("tree", "allreduce", "switched", proto_name, bw_range, startup)
    if r:
        best_bw = min(r, key=lambda b: r[b][0])
        print(f"  BEST: bw={best_bw}, avg_error={r[best_bw][0]:.1f}%", flush=True)

print("\n" + "=" * 70, flush=True)
print("=== AlltoAll BW Sweep (with cut-through) ===", flush=True)
print("=" * 70, flush=True)

for algo in ["ring", "collnetdirect"]:
    print(f"\n--- {algo.upper()} AlltoAll SIMPLE ---", flush=True)
    r = quick_sweep(algo, "alltoall", "switched", "simple",
                 range(2000, 3600, 200),
                 STARTUP[3], startup_alltoall=10000)
    if r:
        best_bw = min(r, key=lambda b: r[b][0])
        print(f"  BEST: bw={best_bw}, avg_error={r[best_bw][0]:.1f}%", flush=True)