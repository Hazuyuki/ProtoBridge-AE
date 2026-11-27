#!/usr/bin/env python3
"""Generate 4-GPU ring AllReduce calibration plot — latency vs data size with protocol annotations."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Reference data (real NCCL measurements on A800 80GB 4-GPU node)
ref_data = {
    65536: 65.0,
    131072: 70.0,
    262144: 67.0,
    524288: 62.0,
    1048576: 69.0,
    2097152: 131.0,
    4194304: 143.0,
    8388608: 186.0,
    16777216: 289.0,
    33554432: 453.0,
    67108864: 832.0,
    268435456: 3080.0,
}

# Simulation results (A800: 137.5 GB/s/dir, dual protocol: startup by dataSize, wire by segmentSize)
# Params: ll=55µs, ll128=55µs, simple=85µs, ll128Threshold=2MB, perStepSwOverheadNs=2000
sim_data = {
    65536: 64.8,
    131072: 65.7,
    262144: 67.3,
    524288: 70.6,
    1048576: 77.2,
    2097152: 120.5,
    4194304: 147.0,
    8388608: 185.5,
    16777216: 277.0,
    33554432: 460.0,
    67108864: 826.1,
    268435456: 3022.4,
}

LL_THRESHOLD = 8192      # LL→LL128 boundary (bytes)
LL128_THRESHOLD = 2097152 # LL128→SIMPLE boundary (bytes) — updated to 2MB
NUM_GPUS = 4

sizes = sorted(ref_data.keys())
real_times = [ref_data[s] for s in sizes]
sim_times = [sim_data[s] for s in sizes]
errors = [abs(sim - real) / real * 100 for sim, real in zip(sim_times, real_times)]
avg_error = np.mean(errors)

# Wire protocol assignment per data size (segment = dataSize / numGpus determines wire protocol)
protocols = []
proto_colors = {'LL': '#E53935', 'LL128': '#7B1FA2', 'SIMPLE': '#1E88E5'}
for s in sizes:
    seg = s / NUM_GPUS
    if seg < LL_THRESHOLD:
        protocols.append('LL')
    elif seg < LL128_THRESHOLD:
        protocols.append('LL128')
    else:
        protocols.append('SIMPLE')

size_labels = [f'{s/1024:.0f}KB' if s < 1048576 else f'{s/1048576:.0f}MB' for s in sizes]
x_bytes = np.array(sizes)

# Region boundaries (in data size, not segment) — wire protocol regions
ll_boundary = LL_THRESHOLD * NUM_GPUS      # 32KB
ll128_boundary = LL128_THRESHOLD * NUM_GPUS # 8MB

# --- Plot ---
fig, ax = plt.subplots(figsize=(14, 7))

# Protocol region shading
ax.axvspan(min(sizes) * 0.7, ll_boundary, alpha=0.08, color='#E53935', zorder=0)
ax.axvspan(ll_boundary, ll128_boundary, alpha=0.08, color='#7B1FA2', zorder=0)
ax.axvspan(ll128_boundary, max(sizes) * 1.5, alpha=0.08, color='#1E88E5', zorder=0)

# Threshold boundary lines
ax.axvline(x=ll_boundary, color='#E53935', linestyle='--', alpha=0.5, linewidth=1.2, zorder=1)
ax.axvline(x=ll128_boundary, color='#7B1FA2', linestyle='--', alpha=0.5, linewidth=1.2, zorder=1)

# Plot real NCCL line
ax.plot(x_bytes, real_times, '-', color='#1565C0', linewidth=2.5, marker='s',
        markersize=9, label='Real NCCL', zorder=3)

# Plot simulation line
ax.plot(x_bytes, sim_times, '-', color='#E65100', linewidth=2.5, marker='o',
        markersize=9, label='Simulation', zorder=4)

# Annotate each point with wire protocol + error
y_offsets = [22, -22, 22, -28, -28,  # 64KB–1MB: stagger to avoid overlap
             22, 22, 22, 22, 22, 22, 22]  # 2MB–256MB: well separated

for i, s in enumerate(sizes):
    proto = protocols[i]
    color = proto_colors[proto]
    offset_y = y_offsets[i]
    top_y = max(sim_times[i], real_times[i])

    ax.annotate(f'{proto} {errors[i]:.1f}%',
                xy=(s, top_y),
                xytext=(0, offset_y), textcoords='offset points',
                ha='center', va='bottom' if offset_y > 0 else 'top',
                fontsize=8, fontweight='bold', color=color,
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                          edgecolor=color, alpha=0.85, linewidth=1),
                zorder=6)

# Axes configuration
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('Data Size', fontsize=13)
ax.set_ylabel('Latency (µs)', fontsize=13)
ax.set_xticks(sizes)
ax.set_xticklabels(size_labels, rotation=45, ha='right', fontsize=10)
ax.set_yticks([50, 100, 200, 500, 1000, 2000, 5000])
ax.set_yticklabels(['50', '100', '200', '500', '1000', '2000', '5000'], fontsize=10)
ax.grid(True, alpha=0.3, which='both')
ax.set_xlim(min(sizes) * 0.7, max(sizes) * 1.3)
ax.set_ylim(40, 5000)

# Legend
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles, labels, fontsize=11, loc='upper left', framealpha=0.9, ncol=2)

# Title
ax.set_title('4-GPU Ring AllReduce: Simulation vs Real NCCL\n'
             'A800 NVLink | eff. bw=137.5 GB/s/dir | dual proto: startup by dataSize, wire by segmentSize\n'
             'LL=55µs | LL128=55µs | SIMPLE=85µs | ll128Threshold=2MB | computeDelay=2µs/step',
             fontsize=11, fontweight='bold', pad=12)

# Avg error badge
ax.text(0.98, 0.05, f'Avg Error: {avg_error:.1f}%',
        transform=ax.transAxes, fontsize=13, fontweight='bold',
        ha='right', va='bottom',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='#E8F5E9', edgecolor='#4CAF50', linewidth=2))

fig.subplots_adjust(bottom=0.15, top=0.85, left=0.08, right=0.95)
plt.savefig('/share_data/zhuyu/ns-3.47/doc/calibration-4gpu-ring-allreduce.png', dpi=150)
print(f"Saved plot. Avg error: {avg_error:.1f}%")
print(f"Per-size: {[(size_labels[i], protocols[i], f'{errors[i]:.1f}%') for i in range(len(sizes))]}")