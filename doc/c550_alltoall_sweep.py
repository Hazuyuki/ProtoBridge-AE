#!/usr/bin/env python3 -u
"""C550 AlltoAll startupAlltoAll sweep to reduce 86.8% avg error."""

import json, re, subprocess, sys, math
from pathlib import Path

NS3_DIR = Path("/share_data/zhuyu/ns-3.47")
REF_DIR = NS3_DIR / "src/gpu-cluster/configs/reference"

# C550 hardware params
NUM_LANES = 1
LATENCY_NS = 500
LL_THRESHOLD = 8192
LL128_THRESHOLD = 131072
SPRAY_CHUNK_SIZE = 4096
STARTUP_RAMP_FACTOR = 2

# Per-GPU-count aggregate BW (GB/s) and override
AGG_BW = {2: 87, 4: 135, 8: 265}
BW_OVERRIDE = {(2, "alltoall"): 47}

BASE_STARTUP_LL = 5000
BASE_STARTUP_LL128 = 5000
BASE_STARTUP_SIMPLE = 10000
PER_GPU_NS = 750

ALL_SIZES = [
    1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072,
    262144, 524288, 1048576, 2097152, 4194304, 8388608, 16777216,
    67108864, 268435456, 1073741824
]

def get_agg_bw(num_gpus, collective):
    override = BW_OVERRIDE.get((num_gpus, collective))
    return override if override else AGG_BW[num_gpus]

def get_bw_gbps(num_gpus, collective):
    agg_bw = get_agg_bw(num_gpus, collective)
    per_link_bw = agg_bw / (num_gpus - 1)
    return int(per_link_bw * 8)

def get_effective_startup_ns(data_size, num_gpus):
    """Apply SIMPLE startup ramp."""
    ramp_start = LL128_THRESHOLD * num_gpus
    ramp_end = STARTUP_RAMP_FACTOR * LL128_THRESHOLD * num_gpus
    if data_size <= LL_THRESHOLD:
        return BASE_STARTUP_LL
    elif data_size <= LL128_THRESHOLD:
        return BASE_STARTUP_LL128
    elif data_size <= ramp_start:
        return BASE_STARTUP_LL128
    elif data_size <= ramp_end:
        fraction = (data_size - ramp_start) / (ramp_end - ramp_start)
        return int(BASE_STARTUP_LL128 + fraction * (BASE_STARTUP_SIMPLE - BASE_STARTUP_LL128))
    else:
        return BASE_STARTUP_SIMPLE

def load_ref(num_gpus):
    fn = REF_DIR / f"c550-alltoall-{num_gpus}gpu.json"
    if not fn.exists():
        return None
    d = json.load(open(fn))
    return {int(k): v for k, v in d['measurements'].items()}

def run_sim(num_gpus, data_size, bw_gbps, startup_ns, startup_alltoall_ns=0, timeout=120):
    args = [
        f"--topology=fullmesh",
        f"--collective=alltoall",
        f"--algorithm=fullmesh",
        f"--protocolModel=ns3::NcclProtocolModel",
        f"--numGpus={num_gpus}",
        f"--dataSize={data_size}",
        f"--bandwidth={bw_gbps}",
        f"--latency={LATENCY_NS}",
        f"--startupLL={startup_ns}",
        f"--startupLL128={startup_ns}",
        f"--startupSIMPLE={startup_ns}",
        f"--startupPerGpuNs={PER_GPU_NS}",
        f"--llThreshold={LL_THRESHOLD}",
        f"--ll128Threshold={LL128_THRESHOLD}",
        f"--numLanes={NUM_LANES}",
        f"--vcCredits=104857600",
        f"--sprayChunkSize={SPRAY_CHUNK_SIZE}",
        f"--perStepSwOverhead=0",
        f"--startupAlltoAll={startup_alltoall_ns}",
    ]

    args_str = " ".join(args)
    cmd = f"./ns3 run 'gpu-cluster-sim {args_str}'"
    wire_est = data_size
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

def format_size(sz):
    if sz >= 1024**3: return f"{sz/1024**3:.0f}GB"
    elif sz >= 1024**2: return f"{sz/1024**2:.0f}MB"
    elif sz >= 1024: return f"{sz/1024:.0f}KB"
    return f"{sz}B"

def sweep_startup(num_gpus, startup_range):
    ref = load_ref(num_gpus)
    if ref is None:
        print(f"  No reference data for {num_gpus}-GPU", flush=True)
        return {}

    bw_gbps = get_bw_gbps(num_gpus, "alltoall")
    sizes = [s for s in ALL_SIZES if s in ref]
    results = {}

    print(f"\n  {num_gpus}-GPU AlltoAll (bw={bw_gbps}Gbps, aggBW={get_agg_bw(num_gpus, 'alltoall')}GB/s)", flush=True)

    # First run baseline (no startupAlltoAll)
    print(f"  --- Baseline (startupAlltoAll=0) ---", flush=True)
    total_err = 0
    count = 0
    baseline_data = {}
    for sz in sizes:
        startup = get_effective_startup_ns(sz, num_gpus)
        sim = run_sim(num_gpus, sz, bw_gbps, startup, startup_alltoall_ns=0)
        ref_time = ref[sz]
        if sim is None:
            print(f"    {format_size(sz):>8}: TIMEOUT", flush=True)
            continue
        err = abs(sim - ref_time) / ref_time * 100
        total_err += err
        count += 1
        baseline_data[sz] = (sim, ref_time, err, startup)
        print(f"    {format_size(sz):>8}: sim={sim:.1f} ref={ref_time:.1f} err={err:.1f}% (startup={startup}ns)", flush=True)
    if count > 0:
        avg = total_err / count
        results[0] = (avg, count, baseline_data)
        print(f"  Baseline avg error: {avg:.1f}% ({count} sizes)", flush=True)

    # Sweep startupAlltoAll values
    for startup_a2a in startup_range:
        print(f"  --- startupAlltoAll={startup_a2a}ns ({startup_a2a/1000:.0f}µs) ---", flush=True)
        total_err = 0
        count = 0
        per_size = {}
        for sz in sizes:
            # startupAlltoAll overrides the auto startup for alltoall
            sim = run_sim(num_gpus, sz, bw_gbps, startup_a2a, startup_alltoall_ns=startup_a2a)
            ref_time = ref[sz]
            if sim is None:
                print(f"    {format_size(sz):>8}: TIMEOUT", flush=True)
                continue
            err = abs(sim - ref_time) / ref_time * 100
            total_err += err
            count += 1
            per_size[sz] = (sim, ref_time, err)
            sz_str = format_size(sz)
            baseline_err = baseline_data.get(sz, (0,0,999))[2]
            print(f"    {sz_str:>8}: sim={sim:.1f} ref={ref_time:.1f} err={err:.1f}% (base:{baseline_err:.1f}%)", flush=True)
        if count > 0:
            avg = total_err / count
            results[startup_a2a] = (avg, count, per_size)
            base_avg = results[0][0]
            print(f"  Avg: {avg:.1f}% (baseline: {base_avg:.1f}%, delta: {avg-base_avg:+.1f}pp)", flush=True)
    return results

print("=" * 70, flush=True)
print("=== C550 AlltoAll startupAlltoAll Sweep ===", flush=True)
print("=" * 70, flush=True)

for num_gpus in [2, 4, 8]:
    # Sweep startup values: 0 (baseline), 2µs, 5µs, 8µs, 10µs, 15µs
    startup_range = [2000, 5000, 8000, 10000, 15000]
    r = sweep_startup(num_gpus, startup_range)
    if r:
        best = min(r, key=lambda k: r[k][0])
        print(f"\n  {num_gpus}-GPU BEST: startupAlltoAll={best}ns ({best/1000:.0f}µs), avg_error={r[best][0]:.1f}%", flush=True)