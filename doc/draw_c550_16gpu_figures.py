#!/usr/bin/env python3
"""Generate 16-GPU hierarchical calibration figures matching c550-figures style."""

from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import json
import subprocess

NS3_BIN = str(Path(__file__).resolve().parents[1] / 'build/scratch/ns3.47-gpu-cluster-sim-default')
OUT_DIR = "doc/c550-figures"
REF_DIR = "src/gpu-cluster/configs/results"

SIZES = [1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216,
         67108864, 268435456, 1073741824]

# Protocol thresholds (same as c550-figures)
LL_THRESHOLD = 8192
LL128_THRESHOLD = 131072

# Startup params (same as c550 single-node)
STARTUP_LL = 5000
STARTUP_LL128 = 5000
STARTUP_SIMPLE = 10000
PER_GPU_NS = 750

# Per-collective calibration params (Phase 14 — proportional compute model)
# compute = baseDelay(protocol) + perByte * chunkSize
# Fallback flat delays (localCD/interCD) kept for backward compat but not used when proportional params > 0
CAL_PARAMS = {
    'allreduce': {
        'interBW': 40, 'interLat': 20000,
        'localCD': 0, 'interCD': 0,
        'localComputeBaseLL': 0, 'localComputeBaseLL128': 2000, 'localComputeBaseSIMPLE': 10000,
        'interNodeComputeBaseLL': 0, 'interNodeComputeBaseLL128': 20000, 'interNodeComputeBaseSIMPLE': 20000,
        'localComputePerByte': 0, 'interNodeComputePerByte': 0,
        'fullmeshPerStepLL': 0, 'fullmeshPerStepLL128': 0, 'fullmeshPerStepSIMPLE': 0,
        'interNodeStartupLL': 0, 'interNodeStartupLL128': 5000, 'interNodeStartupSIMPLE': 10000,
        'localStartupLL': 0, 'localStartupLL128': 8000, 'localStartupSIMPLE': 17000,
        'algorithm': 'hierarchical',
    },
    'allgather': {
        'interBW': 300, 'interLat': 20000,
        'localCD': 0, 'interCD': 0,
        'localComputeBaseLL': 0, 'localComputeBaseLL128': 0, 'localComputeBaseSIMPLE': 0,
        'interNodeComputeBaseLL': 0, 'interNodeComputeBaseLL128': 0, 'interNodeComputeBaseSIMPLE': 0,
        'localComputePerByte': 0, 'interNodeComputePerByte': 0,
        'fullmeshPerStepLL': 0, 'fullmeshPerStepLL128': 0, 'fullmeshPerStepSIMPLE': 0,
        'interNodeStartupLL': 5000, 'interNodeStartupLL128': 5000, 'interNodeStartupSIMPLE': 10000,
        'localStartupLL': 15000, 'localStartupLL128': 8000, 'localStartupSIMPLE': 17000,
        'algorithm': 'hierarchical',
    },
    'reducescatter': {
        'interBW': 40, 'interLat': 20000,
        'localCD': 0, 'interCD': 0,
        'localComputeBaseLL': 0, 'localComputeBaseLL128': 0, 'localComputeBaseSIMPLE': 10000,
        'interNodeComputeBaseLL': 0, 'interNodeComputeBaseLL128': 20000, 'interNodeComputeBaseSIMPLE': 20000,
        'localComputePerByte': 0, 'interNodeComputePerByte': 0,
        'fullmeshPerStepLL': 0, 'fullmeshPerStepLL128': 0, 'fullmeshPerStepSIMPLE': 0,
        'interNodeStartupLL': 15000, 'interNodeStartupLL128': 5000, 'interNodeStartupSIMPLE': 10000,
        'localStartupLL': 15000, 'localStartupLL128': 8000, 'localStartupSIMPLE': 17000,
        'algorithm': 'hierarchical',
    },
    'alltoall': {
        'interBW': 50, 'interLat': 20000,
        'localCD': 0, 'interCD': 0,
        'localComputeBaseLL': 0, 'localComputeBaseLL128': 0, 'localComputeBaseSIMPLE': 0,
        'interNodeComputeBaseLL': 0, 'interNodeComputeBaseLL128': 0, 'interNodeComputeBaseSIMPLE': 0,
        'localComputePerByte': 0, 'interNodeComputePerByte': 0,
        'fullmeshPerStepLL': 0, 'fullmeshPerStepLL128': 0, 'fullmeshPerStepSIMPLE': 0,
        'interNodeStartupLL': 0, 'interNodeStartupLL128': 35000, 'interNodeStartupSIMPLE': 30000,
        'localStartupLL': 70000, 'localStartupLL128': 35000, 'localStartupSIMPLE': 40000,
        'algorithm': 'hierarchical',
    },
}

PROTO_COLORS = {'LL': '#E53935', 'LL128': '#7B1FA2', 'SIMPLE': '#1E88E5'}
COLLECTIVE_COLORS = {
    'allreduce': ('#1565C0', '#E65100'),
    'allgather': ('#2E7D32', '#FF6F00'),
    'reducescatter': ('#6A1B9A', '#D84315'),
    'alltoall': ('#00695C', '#BF360C'),
}

BASE_ARGS = (
    "--numGpus=16 --numNodes=2 --gpusPerNode=8 "
    "--intraNodeTopology=fullmesh --intraNodeAlgorithm=fullmesh "
    "--bandwidth=302 --latency=500 --fabricType=NVLink "
    f"--startupLL={STARTUP_LL} --startupLL128={STARTUP_LL128} "
    f"--startupSIMPLE={STARTUP_SIMPLE} --startupPerGpuNs={PER_GPU_NS} "
    f"--llThreshold={LL_THRESHOLD} --ll128Threshold={LL128_THRESHOLD} "
    "--interNodeFabricType=RoCE --interNodeStartup=0 "
    "--vcCredits=104857600 --sprayChunkSize=4096"
)


def run_sim(collective, dataSize):
    p = CAL_PARAMS[collective]
    # Build proportional compute args (only add when > 0)
    compute_args = ""
    if p.get('localComputeBaseLL', 0) > 0 or p.get('localComputeBaseLL128', 0) > 0 or p.get('localComputeBaseSIMPLE', 0) > 0:
        compute_args += f" --localComputeBaseLL={p['localComputeBaseLL']} --localComputeBaseLL128={p['localComputeBaseLL128']} --localComputeBaseSIMPLE={p['localComputeBaseSIMPLE']}"
    if p.get('interNodeComputeBaseLL', 0) > 0 or p.get('interNodeComputeBaseLL128', 0) > 0 or p.get('interNodeComputeBaseSIMPLE', 0) > 0:
        compute_args += f" --interNodeComputeBaseLL={p['interNodeComputeBaseLL']} --interNodeComputeBaseLL128={p['interNodeComputeBaseLL128']} --interNodeComputeBaseSIMPLE={p['interNodeComputeBaseSIMPLE']}"
    if p.get('localComputePerByte', 0) > 0:
        compute_args += f" --localComputePerByte={p['localComputePerByte']}"
    if p.get('interNodeComputePerByte', 0) > 0:
        compute_args += f" --interNodeComputePerByte={p['interNodeComputePerByte']}"
    cmd = (
        f"{NS3_BIN} {BASE_ARGS} "
        f"--collective={collective} --algorithm={p['algorithm']} "
        f"--interNodeBandwidth={p['interBW']} --interNodeLatency={p['interLat']} "
        f"--fullmeshPerStepLL={p['fullmeshPerStepLL']} "
        f"--fullmeshPerStepLL128={p['fullmeshPerStepLL128']} "
        f"--fullmeshPerStepSIMPLE={p['fullmeshPerStepSIMPLE']} "
        f"--interNodeStartupLL={p['interNodeStartupLL']} "
        f"--interNodeStartupLL128={p['interNodeStartupLL128']} "
        f"--interNodeStartupSIMPLE={p['interNodeStartupSIMPLE']} "
        f"--localStartupLL={p['localStartupLL']} "
        f"--localStartupLL128={p['localStartupLL128']} "
        f"--localStartupSIMPLE={p['localStartupSIMPLE']}"
        f"{compute_args} "
        f"--dataSize={dataSize}"
    )
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    for line in r.stdout.split('\n'):
        if 'simTimeUs=' in line:
            parts = line.split('simTimeUs=')
            return float(parts[1].strip())
    return None


def load_ref(collective):
    path = f"{REF_DIR}/c550-hierarchical-{collective}-16gpu-results.json"
    with open(path) as f:
        d = json.load(f)
    return {r['dataSize']: r['realTimeUs'] for r in d['results']}


def get_protocol(dataSize, numGpus=16):
    chunkSize = dataSize // numGpus
    if chunkSize < LL_THRESHOLD:
        return 'LL'
    elif chunkSize < LL128_THRESHOLD:
        return 'LL128'
    else:
        return 'SIMPLE'


def format_size(sz):
    if sz >= 1073741824: return f'{sz/1073741824:.0f}GB'
    if sz >= 1048576: return f'{sz/1048576:.0f}MB'
    if sz >= 1024: return f'{sz/1024:.0f}KB'
    return f'{sz}B'


def draw_figure(collective, sim_times, ref_data):
    sizes = SIZES
    real_times = [ref_data.get(s, None) for s in sizes]
    sim_times_list = [sim_times.get(s, None) for s in sizes]

    valid = [(s, r, si) for s, r, si in zip(sizes, real_times, sim_times_list)
             if r is not None and si is not None]
    if not valid:
        return None

    sizes_v = [v[0] for v in valid]
    real_v = [v[1] for v in valid]
    sim_v = [v[2] for v in valid]
    errors = [abs(si - r) / r * 100 for si, r in zip(sim_v, real_v)]
    avg_error = np.mean(errors)

    protocols = [get_protocol(s) for s in sizes_v]
    size_labels = [format_size(s) for s in sizes_v]
    x_bytes = np.array(sizes_v)

    real_color, sim_color = COLLECTIVE_COLORS[collective]

    fig, ax = plt.subplots(figsize=(12, 6))

    # Protocol region shading
    ll_boundary = LL_THRESHOLD * 16
    ll128_boundary = LL128_THRESHOLD * 16
    min_x = min(sizes_v) * 0.7
    max_x = max(sizes_v) * 1.3

    ax.axvspan(min_x, ll_boundary, alpha=0.06, color='#E53935', zorder=0)
    ax.axvspan(ll_boundary, ll128_boundary, alpha=0.06, color='#7B1FA2', zorder=0)
    ax.axvspan(ll128_boundary, max_x, alpha=0.06, color='#1E88E5', zorder=0)
    ax.axvline(x=ll_boundary, color='#E53935', linestyle='--', alpha=0.4, linewidth=1)
    ax.axvline(x=ll128_boundary, color='#7B1FA2', linestyle='--', alpha=0.4, linewidth=1)

    # Plot lines
    ax.plot(x_bytes, real_v, '-', color=real_color, linewidth=2.5, marker='s',
            markersize=8, label='Real MCCL', zorder=3)
    ax.plot(x_bytes, sim_v, '-', color=sim_color, linewidth=2.5, marker='o',
            markersize=8, label='Simulation', zorder=4)

    # Per-point protocol + error annotations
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

    # Title with calibration info
    p = CAL_PARAMS[collective]
    step_info = ''
    if p['fullmeshPerStepSIMPLE'] > 0:
        step_info = f' | per-step: LL={p["fullmeshPerStepLL"]/1000:.0f}µs LL128={p["fullmeshPerStepLL128"]/1000:.0f}µs SIMPLE={p["fullmeshPerStepSIMPLE"]/1000:.0f}µs'
    inter_startup_info = ''
    if p['interNodeStartupLL'] > 0 or p['interNodeStartupLL128'] > 0 or p['interNodeStartupSIMPLE'] > 0:
        inter_startup_info = f' | inter-startup: LL={p["interNodeStartupLL"]/1000:.0f}µs LL128={p["interNodeStartupLL128"]/1000:.0f}µs SIMPLE={p["interNodeStartupSIMPLE"]/1000:.0f}µs'
    local_startup_info = ''
    if p['localStartupLL'] > 0 or p['localStartupLL128'] > 0 or p['localStartupSIMPLE'] > 0:
        local_startup_info = f' | local-startup: LL={p["localStartupLL"]/1000:.0f}µs LL128={p["localStartupLL128"]/1000:.1f}µs SIMPLE={p["localStartupSIMPLE"]/1000:.0f}µs'
    compute_info = ''
    if p.get('localComputeBaseSIMPLE', 0) > 0 or p.get('interNodeComputeBaseSIMPLE', 0) > 0:
        local_parts = []
        if p.get('localComputeBaseLL', 0) > 0: local_parts.append(f'LL={p["localComputeBaseLL"]/1000:.0f}µs')
        if p.get('localComputeBaseLL128', 0) > 0: local_parts.append(f'LL128={p["localComputeBaseLL128"]/1000:.0f}µs')
        if p.get('localComputeBaseSIMPLE', 0) > 0: local_parts.append(f'SIMPLE={p["localComputeBaseSIMPLE"]/1000:.0f}µs')
        inter_parts = []
        if p.get('interNodeComputeBaseLL', 0) > 0: inter_parts.append(f'LL={p["interNodeComputeBaseLL"]/1000:.0f}µs')
        if p.get('interNodeComputeBaseLL128', 0) > 0: inter_parts.append(f'LL128={p["interNodeComputeBaseLL128"]/1000:.0f}µs')
        if p.get('interNodeComputeBaseSIMPLE', 0) > 0: inter_parts.append(f'SIMPLE={p["interNodeComputeBaseSIMPLE"]/1000:.0f}µs')
        compute_info = ' | compute: local=[' + ','.join(local_parts) + '] inter=[' + ','.join(inter_parts) + ']'
    ax.set_title(
        f'C550 16-GPU Hierarchical {collective.capitalize()}: Sim vs Real MCCL\n'
        f'MetaXLink intra + RoCE inter | interBW={p["interBW"]}Gbps lat={p["interLat"]/1000:.0f}µs'
        f'{compute_info}{local_startup_info}{inter_startup_info}{step_info} | hierarchical algorithm',
        fontsize=10, fontweight='bold', pad=10)

    ax.legend(fontsize=10, loc='upper left', framealpha=0.9)

    # Average error badge
    ax.text(0.98, 0.05, f'Avg Error: {avg_error:.1f}%',
            transform=ax.transAxes, fontsize=12, fontweight='bold',
            ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#E8F5E9',
                      edgecolor='#4CAF50', linewidth=2))

    fig.subplots_adjust(bottom=0.15, top=0.85, left=0.08, right=0.95)
    outpath = f"{OUT_DIR}/c550-{collective}-16gpu-hierarchical.png"
    plt.savefig(outpath, dpi=150)
    plt.close()
    return avg_error


# Main
print("Running C550 16-GPU hierarchical simulations and generating figures...")
all_errors = {}

for collective in ['allreduce', 'allgather', 'reducescatter', 'alltoall']:
    ref = load_ref(collective)
    sim_times = {}
    for sz in SIZES:
        sim = run_sim(collective, sz)
        if sim is not None:
            sim_times[sz] = sim
            real = ref.get(sz, None)
            if real is not None:
                err = abs(sim - real) / real * 100
                print(f"  {collective} 16GPU {format_size(sz)}: sim={sim:.1f}µs real={real:.1f}µs err={err:.1f}%")

    avg_err = draw_figure(collective, sim_times, ref)
    if avg_err is not None:
        all_errors[collective] = avg_err
        print(f"  {collective}: avg={avg_err:.1f}% → saved figures")

overall = np.mean(list(all_errors.values()))
print(f"\nOverall avg error: {overall:.1f}%")
print("Done.")