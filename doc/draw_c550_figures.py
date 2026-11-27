#!/usr/bin/env python3
"""Generate 12 C550 comparison figures (4 collectives × 3 GPU counts) with fullmesh algorithm + per-GPU startup."""

from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import json
import subprocess
import sys

NS3_DIR = str(Path(__file__).resolve().parents[1])
BIN = f"{NS3_DIR}/build/scratch/ns3.47-gpu-cluster-sim"
REF_DIR = f"{NS3_DIR}/src/gpu-cluster/configs/reference"
OUT_DIR = f"{NS3_DIR}/doc/c550-figures"

SIZES = [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608, 16777216, 67108864, 268435456, 1073741824]
COLLECTIVES = ['allreduce', 'allgather', 'reducescatter', 'alltoall']
GPU_COUNTS = [2, 4, 8]

# Calibration parameters (from c550.json)
STARTUP_LL = 5000       # ns
STARTUP_LL128 = 5000    # ns
STARTUP_SIMPLE = 10000  # ns (increased to reduce SIMPLE regime underestimation)
STARTUP_RAMP_FACTOR = 2 # SIMPLE startup ramps from LL128→full over [threshold, factor*threshold] range
PER_GPU_NS = 750        # ns
LL_THRESHOLD = 8192
LL128_THRESHOLD = 131072

# Per-GPU-count bw (per-direction aggregate)
BW_BY_GPU = {2: 87, 4: 135, 8: 265}
# Per-(numGpus, collective) bw override — AlltoAll concurrent mode needs lower BW
BW_OVERRIDE = {(2, 'alltoall'): 47, (8, 'alltoall'): 229}

PROTO_COLORS = {'LL': '#E53935', 'LL128': '#7B1FA2', 'SIMPLE': '#1E88E5'}
COLLECTIVE_COLORS = {
    'allreduce': ('#1565C0', '#E65100'),
    'allgather': ('#2E7D32', '#FF6F00'),
    'reducescatter': ('#6A1B9A', '#D84315'),
    'alltoall': ('#0D47A1', '#BF360C'),
}


def run_sim(collective, numGpus, dataSize):
    agg_bw = BW_OVERRIDE.get((numGpus, collective), BW_BY_GPU[numGpus])
    per_link_bw = agg_bw / (numGpus - 1)
    bw_gbps = int(per_link_bw * 8)
    effective_startup = get_effective_startup_ns(dataSize, numGpus)
    startup_alltoall = 0  # C550 AlltoAll uses default startup (no separate a2a startup needed)

    cmd = (
        f"{BIN}"
        f" --topology=fullmesh --collective={collective} --numGpus={numGpus}"
        f" --dataSize={dataSize} --protocolModel=ns3::NcclProtocolModel"
        f" --bandwidth={bw_gbps} --latency=500"
        f" --startupLL={STARTUP_LL} --startupLL128={STARTUP_LL128}"
        f" --startupSIMPLE={effective_startup} --startupPerGpuNs={PER_GPU_NS}"
        f" --llThreshold={LL_THRESHOLD} --ll128Threshold={LL128_THRESHOLD}"
        f" --algorithm=fullmesh --startupAlltoAll={startup_alltoall}"
        f" --sprayChunkSize=4096"
    )
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    for line in result.stdout.split('\n'):
        if 'simTimeUs=' in line:
            parts = line.split('simTimeUs=')
            return float(parts[1].strip())
    return None


def load_ref(collective, numGpus):
    path = f"{REF_DIR}/c550-{collective}-{numGpus}gpu.json"
    with open(path) as f:
        data = json.load(f)
    return {int(k): v for k, v in data['measurements'].items()}


def get_protocol(dataSize, numGpus):
    chunkSize = dataSize // numGpus
    if chunkSize < LL_THRESHOLD:
        return 'LL'
    elif chunkSize < LL128_THRESHOLD:
        return 'LL128'
    else:
        return 'SIMPLE'


def get_effective_startup_ns(dataSize, numGpus):
    """Compute effective startup with gradual SIMPLE ramp.
    Near the LL128→SIMPLE boundary, startup ramps from LL128 value to SIMPLE value
    over [threshold, STARTUP_RAMP_FACTOR * threshold] range to avoid hard boundary spike."""
    proto = get_protocol(dataSize, numGpus)
    if proto == 'LL':
        return STARTUP_LL
    elif proto == 'LL128':
        return STARTUP_LL128
    else:
        # SIMPLE: ramp from LL128 startup to SIMPLE startup
        threshold = LL128_THRESHOLD * numGpus
        if dataSize >= STARTUP_RAMP_FACTOR * threshold:
            return STARTUP_SIMPLE
        ramp = (dataSize - threshold) / (STARTUP_RAMP_FACTOR * threshold - threshold)
        ramp = max(0.0, min(1.0, ramp))
        return int(STARTUP_LL128 + (STARTUP_SIMPLE - STARTUP_LL128) * ramp)


def draw_figure(collective, numGpus, sim_times_dict, ref_data):
    sizes = SIZES
    real_times = [ref_data.get(s, None) for s in sizes]
    sim_times = [sim_times_dict.get(s, None) for s in sizes]

    valid = [(s, r, si) for s, r, si in zip(sizes, real_times, sim_times)
             if r is not None and si is not None]
    if not valid:
        return None

    sizes_v = [v[0] for v in valid]
    real_v = [v[1] for v in valid]
    sim_v = [v[2] for v in valid]
    errors = [abs(si - r) / r * 100 for si, r in zip(sim_v, real_v)]
    avg_error = np.mean(errors)

    protocols = [get_protocol(s, numGpus) for s in sizes_v]
    size_labels = [f'{s/1024:.0f}KB' if s < 1048576 else f'{s/1048576:.0f}MB' for s in sizes_v]
    x_bytes = np.array(sizes_v)

    real_color, sim_color = COLLECTIVE_COLORS[collective]

    fig, ax = plt.subplots(figsize=(12, 6))

    ll_boundary = LL_THRESHOLD * numGpus
    ll128_boundary = LL128_THRESHOLD * numGpus
    min_x = min(sizes_v) * 0.7
    max_x = max(sizes_v) * 1.3

    ax.axvspan(min_x, ll_boundary, alpha=0.06, color='#E53935', zorder=0)
    ax.axvspan(ll_boundary, ll128_boundary, alpha=0.06, color='#7B1FA2', zorder=0)
    ax.axvspan(ll128_boundary, max_x, alpha=0.06, color='#1E88E5', zorder=0)
    ax.axvline(x=ll_boundary, color='#E53935', linestyle='--', alpha=0.4, linewidth=1)
    ax.axvline(x=ll128_boundary, color='#7B1FA2', linestyle='--', alpha=0.4, linewidth=1)

    ax.plot(x_bytes, real_v, '-', color=real_color, linewidth=2.5, marker='s',
            markersize=8, label='Real MCCL', zorder=3)
    ax.plot(x_bytes, sim_v, '-', color=sim_color, linewidth=2.5, marker='o',
            markersize=8, label='Simulation', zorder=4)

    for i, s in enumerate(sizes_v):
        proto = protocols[i]
        color = PROTO_COLORS[proto]
        top_y = max(sim_v[i], real_v[i])
        offset = 15 if i % 2 == 0 else -18
        ax.annotate(f'{proto} {errors[i]:.1f}%',
                    xy=(s, top_y), xytext=(0, offset), textcoords='offset points',
                    ha='center', va='bottom' if offset > 0 else 'top',
                    fontsize=7.5, fontweight='bold', color=color,
                    bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                              edgecolor=color, alpha=0.85, linewidth=1), zorder=6)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Data Size', fontsize=12)
    ax.set_ylabel('Latency (µs)', fontsize=12)
    ax.set_xticks(sizes_v)
    ax.set_xticklabels(size_labels, rotation=45, ha='right', fontsize=9)
    ax.grid(True, alpha=0.3, which='both')

    agg_bw = BW_OVERRIDE.get((numGpus, collective), BW_BY_GPU[numGpus])
    per_link_bw_val = agg_bw / (numGpus - 1)
    bw_note = f'per-link bw={per_link_bw_val:.1f} GB/s/dir'
    if (numGpus, collective) in BW_OVERRIDE:
        bw_note += f' (override: {agg_bw} GB/s agg vs default {BW_BY_GPU[numGpus]})'
    ax.set_title(
        f'C550 {numGpus}-GPU FullMesh {collective.capitalize()}: Sim vs Real MCCL\n'
        f'MetaXLink | startup: LL/LL128={STARTUP_LL/1000}µs SIMPLE={STARTUP_SIMPLE/1000}µs (ramp ×{STARTUP_RAMP_FACTOR}) + 750ns×{numGpus} | '
        f'{bw_note} | fullmesh algorithm',
        fontsize=10, fontweight='bold', pad=10)

    ax.legend(fontsize=10, loc='upper left', framealpha=0.9)
    ax.text(0.98, 0.05, f'Avg Error: {avg_error:.1f}%',
            transform=ax.transAxes, fontsize=12, fontweight='bold',
            ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#E8F5E9',
                      edgecolor='#4CAF50', linewidth=2))

    fig.subplots_adjust(bottom=0.15, top=0.85, left=0.08, right=0.95)
    outpath = f"{OUT_DIR}/c550-{collective}-{numGpus}gpu-fullmesh.png"
    plt.savefig(outpath, dpi=150)
    plt.close()
    return avg_error


# Main: run simulations and draw figures
print("Running C550 simulations and generating figures...")
all_errors = {}
all_sim_times = {}  # collect for JSON baseline

for collective in COLLECTIVES:
    for numGpus in GPU_COUNTS:
        ref = load_ref(collective, numGpus)
        sim_times = {}
        for sz in SIZES:
            sim = run_sim(collective, numGpus, sz)
            if sim is not None:
                sim_times[sz] = sim
                real = ref.get(sz, None)
                if real is not None:
                    err = abs(sim - real) / real * 100
                    print(f"  {collective} {numGpus}GPU {sz//1024}KB: sim={sim:.1f}µs real={real:.1f}µs err={err:.1f}%")

        key = f"{collective}-{numGpus}gpu"
        all_sim_times[key] = (sim_times, ref)

        avg_err = draw_figure(collective, numGpus, sim_times, ref)
        if avg_err is not None:
            all_errors[key] = avg_err
            print(f"  {key}: avg={avg_err:.1f}% → saved figure")

overall = np.mean(list(all_errors.values()))
print(f"\nOverall avg error: {overall:.1f}%")

# Emit JSON baseline (AC-6.3) using already-collected sim_times
import os
os.makedirs(OUT_DIR, exist_ok=True)
c550_baseline = {
    "platform": "c550",
    "topology": "fullmesh",
    "ll128_threshold": LL128_THRESHOLD,
    "overallAvgDeviationPercent": round(overall, 2),
    "configs": {}
}
for key, (sim_times, ref) in all_sim_times.items():
    collective, numGpus_str = key.split('-')
    numGpus = int(numGpus_str.replace('gpu', ''))
    config_points = []
    for sz in SIZES:
        s = sim_times.get(sz)
        r = ref.get(sz)
        if s is not None and r is not None:
            dev = abs(s - r) / r * 100
            config_points.append({
                "dataSizeBytes": sz,
                "simTimeUs": round(s, 2),
                "refTimeUs": round(r, 2),
                "deviationPercent": round(dev, 2),
                "protocol": get_protocol(sz, numGpus)
            })
    if config_points:
        max_dev = max(config_points, key=lambda p: p["deviationPercent"])["deviationPercent"]
        avg_dev = np.mean([p["deviationPercent"] for p in config_points])
        c550_baseline["configs"][key] = {
            "collective": collective,
            "numGpus": numGpus,
            "avgDeviationPercent": round(avg_dev, 2),
            "maxDeviationPercent": round(max_dev, 2),
            "points": config_points
        }

json_path = f"{OUT_DIR}/c550-fullmesh-baseline.json"
with open(json_path, 'w') as f:
    json.dump(c550_baseline, f, indent=2)
print(f"Saved JSON baseline: {json_path}")
print("Done.")