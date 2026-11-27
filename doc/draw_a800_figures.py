#!/usr/bin/env python3
"""Generate A800 ring AllReduce comparison figure (4GPU with numLanes=6 sub-lane spraying)."""

from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import json
import subprocess
import sys
import os

NS3_DIR = str(Path(__file__).resolve().parents[1])
BIN = f"{NS3_DIR}/build/scratch/ns3.47-gpu-cluster-sim"
REF_DIR = f"{NS3_DIR}/src/gpu-cluster/configs/reference"
OUT_DIR = f"{NS3_DIR}/doc/a800-figures"
os.makedirs(OUT_DIR, exist_ok=True)

SIZES = [65536, 131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608, 16777216, 33554432, 67108864, 268435456]

NUM_LANES = 6
BANDWIDTH_Gbps = 200
LATENCY_NS = 500
STARTUP_LL = 55000
STARTUP_LL128 = 55000
STARTUP_SIMPLE = 100000
LL_THRESHOLD = 8192
LL128_THRESHOLD = 2097152
PER_STEP_COMPUTE_NS = 0
SPRAY_CHUNK = 4096

PROTO_COLORS = {'LL': '#E53935', 'LL128': '#7B1FA2', 'SIMPLE': '#1E88E5'}


def get_protocol(dataSize, numGpus):
    chunkSize = dataSize // numGpus
    if chunkSize < LL_THRESHOLD:
        return 'LL'
    elif chunkSize < LL128_THRESHOLD:
        return 'LL128'
    else:
        return 'SIMPLE'


def run_sim(dataSize):
    cmd = (
        f"{BIN}"
        f" --topology=ring --collective=allreduce --numGpus=4"
        f" --dataSize={dataSize} --protocolModel=ns3::NcclProtocolModel"
        f" --bandwidth={BANDWIDTH_Gbps} --latency={LATENCY_NS}"
        f" --startupLL={STARTUP_LL} --startupLL128={STARTUP_LL128}"
        f" --startupSIMPLE={STARTUP_SIMPLE} --startupPerGpuNs=1500"
        f" --llThreshold={LL_THRESHOLD} --ll128Threshold={LL128_THRESHOLD}"
        f" --algorithm=ring --numLanes={NUM_LANES}"
        f" --sprayChunkSize={SPRAY_CHUNK}"
        f" --perStepSwOverhead={PER_STEP_COMPUTE_NS}"
    )
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=180)
    for line in result.stdout.split('\n'):
        if 'simTimeUs=' in line:
            return float(line.split('simTimeUs=')[1].strip())
    return None


def load_ref():
    with open(f"{REF_DIR}/a800-4gpu-allreduce.json") as f:
        data = json.load(f)
    return {int(k): v for k, v in data['measurements'].items()}


def draw_figure(sizes, sim_times, ref_data):
    real_times = [ref_data.get(s) for s in sizes]
    sim_vals = [sim_times.get(s) for s in sizes]

    valid = [(s, r, si) for s, r, si in zip(sizes, real_times, sim_vals)
             if r is not None and si is not None]

    sizes_v = [v[0] for v in valid]
    real_v = [v[1] for v in valid]
    sim_v = [v[2] for v in valid]
    errors = [abs(si - r) / r * 100 for si, r in zip(sim_v, real_v)]
    avg_error = np.mean(errors)

    protocols = [get_protocol(s, 4) for s in sizes_v]
    size_labels = [f'{s/1024:.0f}KB' if s < 1048576 else f'{s/1048576:.0f}MB' for s in sizes_v]
    x_bytes = np.array(sizes_v)

    ll_boundary = LL_THRESHOLD * 4
    ll128_boundary = LL128_THRESHOLD * 4
    min_x = min(sizes_v) * 0.7
    max_x = max(sizes_v) * 1.3

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.axvspan(min_x, ll_boundary, alpha=0.06, color='#E53935', zorder=0)
    ax.axvspan(ll_boundary, ll128_boundary, alpha=0.06, color='#7B1FA2', zorder=0)
    ax.axvspan(ll128_boundary, max_x, alpha=0.06, color='#1E88E5', zorder=0)
    ax.axvline(x=ll_boundary, color='#E53935', linestyle='--', alpha=0.4, linewidth=1)
    ax.axvline(x=ll128_boundary, color='#7B1FA2', linestyle='--', alpha=0.4, linewidth=1)

    ax.plot(x_bytes, real_v, '-', color='#1565C0', linewidth=2.5, marker='s',
            markersize=8, label='Real NCCL (A800 4-GPU)', zorder=3)
    ax.plot(x_bytes, sim_v, '-', color='#E65100', linewidth=2.5, marker='o',
            markersize=8, label=f'Simulation (numLanes={NUM_LANES})', zorder=4)

    for i, s in enumerate(sizes_v):
        proto = protocols[i]
        color = PROTO_COLORS[proto]
        top_y = max(sim_v[i], real_v[i])
        offset = 18 if i % 2 == 0 else -22
        ax.annotate(f'{proto} {errors[i]:.1f}%',
                    xy=(s, top_y), xytext=(0, offset), textcoords='offset points',
                    ha='center', va='bottom' if offset > 0 else 'top',
                    fontsize=7, fontweight='bold', color=color,
                    bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                              edgecolor=color, alpha=0.85, linewidth=1), zorder=6)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Data Size', fontsize=12)
    ax.set_ylabel('Latency (µs)', fontsize=12)
    ax.set_xticks(sizes_v)
    ax.set_xticklabels(size_labels, rotation=45, ha='right', fontsize=9)
    ax.grid(True, alpha=0.3, which='both')

    ax.set_title(
        f'A800 4-GPU Ring AllReduce: Sim vs Real NCCL (numLanes={NUM_LANES})\n'
        f'NVLink | bw={BANDWIDTH_Gbps}Gbps/dir | latency={LATENCY_NS}ns | '
        f'startup: LL/LL128={STARTUP_LL//1000}µs SIMPLE={STARTUP_SIMPLE//1000}µs | '
        f'compute={PER_STEP_COMPUTE_NS//1000}µs/step | sprayChunk={SPRAY_CHUNK}',
        fontsize=10, fontweight='bold', pad=10)

    ax.legend(fontsize=10, loc='upper left', framealpha=0.9)

    error_color = '#4CAF50' if avg_error < 10 else '#FF9800' if avg_error < 20 else '#E53935'
    ax.text(0.98, 0.05, f'Avg Error: {avg_error:.1f}%',
            transform=ax.transAxes, fontsize=12, fontweight='bold',
            ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#E8F5E9',
                      edgecolor=error_color, linewidth=2))

    fig.subplots_adjust(bottom=0.15, top=0.85, left=0.08, right=0.95)
    outpath = f"{OUT_DIR}/a800-4gpu-ring-allreduce-numLanes6.png"
    plt.savefig(outpath, dpi=150)
    plt.close()
    print(f"Saved figure: {outpath}")
    return avg_error


# Main
print("Running A800 4-GPU ring AllReduce simulations (numLanes=6)...")
ref = load_ref()
sim = {}
for sz in SIZES:
    s = run_sim(sz)
    if s is not None:
        sim[sz] = s
        r = ref.get(sz)
        if r is not None:
            err = abs(s - r) / r * 100
            proto = get_protocol(sz, 4)
            print(f"  {sz//1024}KB: sim={s:.1f}µs real={r:.1f}µs err={err:.1f}% ({proto})")

avg = draw_figure(SIZES, sim, ref)
print(f"\nAvg error: {avg:.1f}%")

# Emit JSON baseline (AC-6.1)
baseline = {
    "platform": "a800",
    "collective": "allreduce",
    "topology": "ring",
    "numGpus": 4,
    "numLanes": NUM_LANES,
    "ll128_threshold": LL128_THRESHOLD,
    "bandwidth_gbps": BANDWIDTH_Gbps,
    "latency_ns": LATENCY_NS,
    "avgDeviationPercent": round(avg, 2),
    "points": []
}
valid_sizes = [sz for sz in SIZES if sim.get(sz) is not None and ref.get(sz) is not None]
for sz in valid_sizes:
    s = sim[sz]
    r = ref[sz]
    dev = abs(s - r) / r * 100
    baseline["points"].append({
        "dataSizeBytes": sz,
        "simTimeUs": round(s, 2),
        "refTimeUs": round(r, 2),
        "deviationPercent": round(dev, 2),
        "protocol": get_protocol(sz, 4)
    })
max_dev = max(baseline["points"], key=lambda p: p["deviationPercent"])["deviationPercent"]
baseline["maxDeviationPercent"] = round(max_dev, 2)
baseline["maxAllowedDeviationPercent"] = 15.0

json_path = f"{OUT_DIR}/a800-4gpu-ring-allreduce-baseline.json"
with open(json_path, 'w') as f:
    json.dump(baseline, f, indent=2)
print(f"Saved JSON baseline: {json_path}")
print("Done.")