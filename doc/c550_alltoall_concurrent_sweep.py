#!/usr/bin/env python3 -u
"""C550 AlltoAll full sweep with concurrent mode + startupAlltoAll."""

import json, re, subprocess, sys, math
from pathlib import Path

NS3_DIR = Path("/share_data/zhuyu/ns-3.47")
REF_DIR = NS3_DIR / "src/gpu-cluster/configs/reference"

NUM_LANES = 1
LATENCY_NS = 500
LL_THRESHOLD = 8192
LL128_THRESHOLD = 131072
SPRAY_CHUNK_SIZE = 4096
STARTUP_RAMP_FACTOR = 2
PER_GPU_NS = 750

BASE_STARTUP_LL = 5000
BASE_STARTUP_LL128 = 5000
BASE_STARTUP_SIMPLE = 10000

AGG_BW = {2: 87, 4: 135, 8: 265}
BW_OVERRIDE = {(2, "alltoall"): 47}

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

def sweep(num_gpus, a2a_range, bw_offsets=None):
    """Sweep startupAlltoAll and optional BW offsets for a given GPU count."""
    ref = load_ref(num_gpus)
    if ref is None:
        return {}

    sizes = [s for s in ALL_SIZES if s in ref]
    base_bw = get_bw_gbps(num_gpus, "alltoall")
    results = {}

    for a2a_ns in a2a_range:
        for bw_offset in (bw_offsets or [0]):
            bw = base_bw + bw_offset
            total_err = 0
            count = 0
            per_size = {}
            for sz in sizes:
                startup = get_effective_startup_ns(sz, num_gpus)
                sim = run_sim(num_gpus, sz, bw, startup, startup_alltoall_ns=a2a_ns)
                ref_time = ref[sz]
                if sim is None:
                    continue
                err = abs(sim - ref_time) / ref_time * 100
                total_err += err
                count += 1
                per_size[sz] = (sim, ref_time, err)
                sz_str = format_size(sz)
                print(f"    {sz_str:>8}: sim={sim:.1f} ref={ref_time:.1f} err={err:.1f}%", flush=True)

            if count > 0:
                avg = total_err / count
                key = (a2a_ns, bw)
                results[key] = (avg, count, per_size)
                print(f"  a2a={a2a_ns}ns bw={bw}: avg={avg:.1f}% ({count} sizes)", flush=True)
    return results

# --- 8-GPU: main target, sweep startupAlltoAll + BW ---
print("=" * 70, flush=True)
print("=== C550 8-GPU AlltoAll CONCURRENT sweep ===", flush=True)
print("=" * 70, flush=True)

# Try startupAlltoAll values + BW fine-tuning
r8 = sweep(8,
    a2a_range=[0, 5000, 8000, 10000, 12000],
    bw_offsets=[0, 20, -20, 40, -40])
if r8:
    best = min(r8, key=lambda k: r8[k][0])
    print(f"\n  8-GPU BEST: a2a={best[0]}ns bw={best[1]} avg_error={r8[best][0]:.1f}%", flush=True)

# --- 4-GPU ---
print("\n" + "=" * 70, flush=True)
print("=== C550 4-GPU AlltoAll CONCURRENT sweep ===", flush=True)
print("=" * 70, flush=True)

r4 = sweep(4, a2a_range=[0, 5000, 8000, 10000])
if r4:
    best = min(r4, key=lambda k: r4[k][0])
    print(f"\n  4-GPU BEST: a2a={best[0]}ns bw={best[1]} avg_error={r4[best][0]:.1f}%", flush=True)

# --- 2-GPU ---
print("\n" + "=" * 70, flush=True)
print("=== C550 2-GPU AlltoAll CONCURRENT sweep ===", flush=True)
print("=" * 70, flush=True)

r2 = sweep(2, a2a_range=[0, 5000, 8000])
if r2:
    best = min(r2, key=lambda k: r2[k][0])
    print(f"\n  2-GPU BEST: a2a={best[0]}ns bw={best[1]} avg_error={r2[best][0]:.1f}%", flush=True)