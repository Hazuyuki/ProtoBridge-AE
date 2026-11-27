#!/usr/bin/env python3
"""AlltoAll calibration with ring pipeline (ring topology) + concurrent (switched topology).

Fix A: AlltoAll-specific startup (8-13µs vs 46µs SIMPLE)
Fix B: Ring AlltoAll uses ring topology; CollNetDirect uses concurrent sends on switched
"""

import json, os, re, subprocess, math
from pathlib import Path

NS3_DIR = Path("/share_data/zhuyu/ns-3.47")
REF_DIR = NS3_DIR / "src/gpu-cluster/configs/reference"
FIG_DIR = NS3_DIR / "doc/h200-figures"

ALL_SIZES = [
    1024, 2048, 4096, 8192, 16384, 32768, 65536,
    131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608, 16777216,
    67108864, 268435456, 1073741824
]

X_MIN = 512
X_MAX = 2 * 1024**3

STARTUP = {1: 15000, 2: 25000, 3: 46000}
STARTUP_NVLS = 23000
PROTO_IDS = {"ll": 1, "ll128": 2, "simple": 3}
PROTO_NAMES = {1: "LL", 2: "LL128", 3: "SIMPLE"}
PROTO_COLORS = {1: '#E53935', 2: '#7B1FA2', 3: '#1E88E5'}

NUM_LANES = 18
LATENCY_NS = 400
LL_THRESHOLD = 65536
LL128_THRESHOLD = 2097152
SPRAY_CHUNK_SIZE = 131072
LINKS_PER_GPU = 18

# AlltoAll-specific startup candidates (ns) — ref shows ~8-13µs for small sizes
A2A_STARTUP_CANDIDATES = [5000, 8000, 10000, 12000, 15000, 20000]

# BW sweep candidates
BW_CANDIDATES = [2400, 2600, 2800, 3000, 3200, 3600, 4000]

# Targets: (algo, collective, topology, mode_label, protocols, links_per_gpu)
# H200 AlltoAll always uses NVSwitch (switched topology) — "ring" and "collnetdirect"
# are logical algorithms but both send through NVSwitch concurrently.
TARGETS = [
    ("ring",           "alltoall", "switched",  "concurrent",     ["ll", "ll128", "simple"], LINKS_PER_GPU),
    ("collnetdirect",  "alltoall", "switched",  "concurrent",     ["ll", "ll128", "simple"], LINKS_PER_GPU),
]


def format_size(sz):
    if sz >= 1024**3: return f"{sz/1024**3:.0f}GB"
    elif sz >= 1024**2: return f"{sz/1024**2:.0f}MB"
    elif sz >= 1024: return f"{sz/1024:.0f}KB"
    return f"{sz}B"


def load_ref_proto(algo, collective, proto):
    fn = REF_DIR / f"h200-{algo}-{collective}-8gpu-{proto}.json"
    if not fn.exists(): return None
    d = json.load(open(fn))
    return {int(k): v for k, v in d['measurements'].items()}


def run_sim(topology, collective, algorithm, data_size, bandwidth_gbps,
            startup_ns, force_protocol, startup_alltoall_ns, links_per_gpu, timeout=180):
    args = [
        f"--topology={topology}",
        f"--collective={collective}",
        f"--algorithm={algorithm}",
        "--protocolModel=ns3::NcclProtocolModel",
        f"--numGpus=8",
        f"--dataSize={data_size}",
        f"--bandwidth={bandwidth_gbps}",
        f"--latency={LATENCY_NS}",
        f"--startupLL={startup_ns}",
        f"--startupLL128={startup_ns}",
        f"--startupSIMPLE={startup_ns}",
        f"--startupNVLS={STARTUP_NVLS}",
        f"--startupAlltoAll={startup_alltoall_ns}",
        "--startupPerGpuNs=0",
        f"--llThreshold={LL_THRESHOLD}",
        f"--ll128Threshold={LL128_THRESHOLD}",
        f"--numLanes={NUM_LANES}",
        "--vcCredits=104857600",
        f"--sprayChunkSize={SPRAY_CHUNK_SIZE}",
        "--perStepSwOverhead=0",
        f"--forceProtocol={force_protocol}",
        f"--linksPerGpu={links_per_gpu}",
    ]
    if topology == "switched":
        args.append("--switchVoqDepth=10000")
        args.append("--switchArbInterval=100")

    cmd = f"./ns3 run 'gpu-cluster-sim {' '.join(args)}'"
    wire_est = data_size * 2 if force_protocol == 1 else data_size
    t = max(60, min(300, wire_est // 10000000 + 30))
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t, cwd=str(NS3_DIR))
        m = re.search(r"simTimeUs=(\d+\.?\d*)", result.stdout)
        if m: return float(m.group(1))
    except subprocess.TimeoutExpired:
        pass
    return None


def draw_figure(results, proto_id, topology, algorithm, mode_label, bandwidth_gbps,
                startup_ns, startup_alltoall_ns, avg_error):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    proto_tag = PROTO_NAMES[proto_id]
    proto_color = PROTO_COLORS[proto_id]
    sizes = [s for s, sim, ref, err in results if sim is not None and ref is not None]
    sim_v = [sim for s, sim, ref, err in results if sim is not None and ref is not None]
    ref_v = [ref for s, sim, ref, err in results if sim is not None and ref is not None]
    err_v = [err for s, sim, ref, err in results if sim is not None and ref is not None]
    if not sizes: return

    err_color = '#4CAF50' if avg_error < 10 else '#FF9800' if avg_error < 25 else '#E53935'
    bw_gb = bandwidth_gbps / 8
    startup_us = startup_alltoall_ns / 1000
    title = (
        f"H200 8-GPU {algorithm.upper()} AlltoAll ({topology}/{mode_label}) — {proto_tag} Protocol\n"
        f"BW={bw_gb:.0f} GB/s/dir | startupAlltoAll={startup_us:.0f}µs | "
        f"NVLink4 × {NUM_LANES} lanes | sprayChunk={SPRAY_CHUNK_SIZE//1024}KB"
    )

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.loglog(sizes, ref_v, 'o-', label='NCCL Reference', color='#1565C0', linewidth=2.5, markersize=7, zorder=3)
    ax.loglog(sizes, sim_v, 's--', label='ns-3 Simulation', color='#E65100', linewidth=2.5, markersize=7, zorder=4)

    for i, sz in enumerate(sizes):
        if err_v[i] is not None and len(sizes) <= 25:
            top_y = max(sim_v[i], ref_v[i])
            offset = 18 if i % 2 == 0 else -22
            ax.annotate(f'{err_v[i]:.0f}%', xy=(sz, top_y), xytext=(0, offset),
                        textcoords='offset points', ha='center',
                        va='bottom' if offset > 0 else 'top',
                        fontsize=7, fontweight='bold', color=proto_color,
                        bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                                  edgecolor=proto_color, alpha=0.85, linewidth=1), zorder=6)

    ax.set_xlim(X_MIN, X_MAX)
    y_min_val = min(min(ref_v), min(sim_v)) * 0.5
    y_max_val = max(max(ref_v), max(sim_v)) * 2
    ax.set_ylim(y_min_val, y_max_val)

    from matplotlib.ticker import FuncFormatter
    def size_fmt(x, pos):
        if x >= 1024**3: return f"{x/1024**3:.0f}GB"
        elif x >= 1024**2: return f"{x/1024**2:.0f}MB"
        elif x >= 1024: return f"{x/1024:.0f}KB"
        return f"{int(x)}B"
    secax = ax.secondary_xaxis('top', functions=(lambda x: x, lambda x: x))
    secax.xaxis.set_major_formatter(FuncFormatter(size_fmt))

    ax.set_xlabel("Data Size (bytes)", fontsize=12)
    ax.set_ylabel("Latency (µs)", fontsize=12)
    ax.grid(True, alpha=0.3, which='both')
    ax.set_title(title, fontsize=11, fontweight='bold', pad=12)
    ax.legend(fontsize=10, loc='upper left', framealpha=0.9)
    ax.text(0.98, 0.05, f'Avg Error: {avg_error:.1f}%',
            transform=ax.transAxes, fontsize=12, fontweight='bold',
            ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#E8F5E9',
                      edgecolor=err_color, linewidth=2))
    fig.subplots_adjust(bottom=0.12, top=0.88, left=0.08, right=0.95)

    fig_name = f"h200-{algorithm}-alltoall-8gpu-{topology}-{proto_tag}"
    fig.savefig(FIG_DIR / f"{fig_name}-loglog.png", dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"  Saved: {fig_name}-loglog.png")

    # Linear figure
    fig2, ax2 = plt.subplots(figsize=(14, 7))
    x_kb = [s/1024 for s in sizes]
    ax2.plot(x_kb, ref_v, 'o-', label='NCCL Reference', color='#1565C0', linewidth=2.5, markersize=7, zorder=3)
    ax2.plot(x_kb, sim_v, 's--', label='ns-3 Simulation', color='#E65100', linewidth=2.5, markersize=7, zorder=4)

    for i, sz in enumerate(sizes):
        if err_v[i] is not None and len(sizes) <= 25:
            top_y = max(sim_v[i], ref_v[i])
            offset = 18 if i % 2 == 0 else -22
            ax2.annotate(f'{err_v[i]:.0f}%', xy=(sz/1024, top_y), xytext=(0, offset),
                        textcoords='offset points', ha='center',
                        va='bottom' if offset > 0 else 'top',
                        fontsize=7, fontweight='bold', color=proto_color,
                        bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                                  edgecolor=proto_color, alpha=0.85, linewidth=1), zorder=6)

    ax2.set_xlim(X_MIN/1024, X_MAX/1024)
    y_min_lin = min(min(ref_v), min(sim_v)) * 0.8
    y_max_lin = max(max(ref_v), max(sim_v)) * 1.2
    ax2.set_ylim(y_min_lin, y_max_lin)

    tick_sizes_kb = [1, 8, 64, 512, 1024, 4096, 16384, 65536, 262144, 1048576]
    tick_labels = ['1KB', '8KB', '64KB', '512KB', '1MB', '4MB', '16MB', '64MB', '256MB', '1GB']
    ax2.set_xticks(tick_sizes_kb)
    ax2.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=9)

    ax2.set_xlabel("Data Size", fontsize=12)
    ax2.set_ylabel("Latency (µs)", fontsize=12)
    ax2.grid(True, alpha=0.3, which='both')
    ax2.set_title(title, fontsize=11, fontweight='bold', pad=12)
    ax2.legend(fontsize=10, loc='upper left', framealpha=0.9)
    ax2.text(0.98, 0.05, f'Avg Error: {avg_error:.1f}%',
            transform=ax2.transAxes, fontsize=12, fontweight='bold',
            ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#E8F5E9',
                      edgecolor=err_color, linewidth=2))
    fig2.subplots_adjust(bottom=0.15, top=0.88, left=0.08, right=0.95)
    fig2.savefig(FIG_DIR / f"{fig_name}-linear.png", dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"  Saved: {fig_name}-linear.png")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Delete old alltoall figures
    for old in FIG_DIR.glob("h200-*alltoall*.png"):
        old.unlink()
        print(f"  Deleted old: {old.name}")

    results_all = {}

    for algo, collective, topo, mode_label, protos, lpg in TARGETS:
        for proto_name in protos:
            proto_id = PROTO_IDS[proto_name]
            proto_tag = PROTO_NAMES[proto_id]

            ref = load_ref_proto(algo, collective, proto_name)
            if ref is None:
                print(f"\n[{algo} {proto_tag}] No reference data — skipping")
                continue

            startup = STARTUP[proto_id]

            print(f"\n{'='*70}")
            print(f"=== {algo.upper()} AlltoAll ({topo}/{mode_label}) — {proto_tag} ===")
            print(f"{'='*70}")

            # Phase 1: Sweep AlltoAll startup + BW on 4 key sizes
            coarse_sizes = [1024, 262144, 4194304, 1073741824]
            coarse_sizes = [s for s in coarse_sizes if s in ref]

            best_startup = None
            best_bw = None
            best_err = float('inf')

            print(f"\n  Phase 1: Startup × BW sweep ({len(coarse_sizes)} sizes)")
            for a2a_startup in A2A_STARTUP_CANDIDATES:
                for bw in BW_CANDIDATES:
                    total_err = 0
                    count = 0
                    for sz in coarse_sizes:
                        sim = run_sim(topo, collective, algo, sz, bw, startup, proto_id,
                                      a2a_startup, lpg)
                        if sim is None: continue
                        err = abs(sim - ref[sz]) / ref[sz] * 100
                        total_err += err
                        count += 1
                    if count > 0:
                        avg = total_err / count
                        if avg < best_err:
                            best_startup = a2a_startup
                            best_bw = bw
                            best_err = avg
                        print(f"    a2a={a2a_startup/1000:.0f}µs bw={bw} ({bw/8:.0f}GB/s/dir): avg_err={avg:.1f}%")

            print(f"\n  Phase 1 best: a2a_startup={best_startup/1000:.0f}µs bw={best_bw} ({best_bw/8:.0f}GB/s/dir), err={best_err:.1f}%")

            # Phase 2: Full calibration at best params
            full_sizes = [s for s in ALL_SIZES if s in ref]
            print(f"\n  Phase 2: Full calibration ({len(full_sizes)} sizes)")

            results = []
            total_error = 0
            count = 0

            for sz in full_sizes:
                sim = run_sim(topo, collective, algo, sz, best_bw, startup, proto_id,
                              best_startup, lpg)
                if sim is None:
                    results.append((sz, None, ref[sz], None))
                    print(f"    {format_size(sz):>8}: TIMEOUT")
                    continue
                err = abs(sim - ref[sz]) / ref[sz] * 100
                results.append((sz, sim, ref[sz], err))
                total_error += err
                count += 1
                print(f"    {format_size(sz):>8}: sim={sim:.1f}µs ref={ref[sz]:.1f}µs err={err:.1f}%")

            if count > 0:
                avg_error = total_error / count
                print(f"    AVG ERROR: {avg_error:.1f}% ({count} sizes)")
                draw_figure(results, proto_id, topo, algo, mode_label, best_bw,
                            startup, best_startup, avg_error)
                results_all[f"{algo}-alltoall-{proto_name}"] = {
                    "best_bw_gbps": best_bw,
                    "best_a2a_startup_ns": best_startup,
                    "avg_error_pct": round(avg_error, 1),
                    "num_sizes": count,
                    "topology": topo,
                    "mode": mode_label
                }

    # Update summary JSON
    summary_file = FIG_DIR / "h200-per-protocol-summary.json"
    existing = json.load(open(summary_file)) if summary_file.exists() else {}
    for key, val in results_all.items():
        existing[key] = val
    with open(summary_file, "w") as f:
        json.dump(existing, f, indent=2)

    print(f"\n{'='*70}")
    print("=== AlltoAll Calibration Complete ===")
    for key, val in results_all.items():
        print(f"  {key}: bw={val['best_bw_gbps']}Gbps, a2a_startup={val['best_a2a_startup_ns']/1000:.0f}µs, "
              f"avg_error={val['avg_error_pct']}%, {val['num_sizes']} sizes, {val['topology']}/{val['mode']}")


if __name__ == "__main__":
    main()
