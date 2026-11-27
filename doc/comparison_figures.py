#!/usr/bin/env python3 -u
"""Generate figures comparing Analytical, ns-3 Simulation, and NCCL Reference."""

import json, re, subprocess, math, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

NS3_DIR = Path("/share_data/zhuyu/ns-3.47")
REF_DIR = NS3_DIR / "src/gpu-cluster/configs/reference"
FIG_DIR = NS3_DIR / "doc/h200-figures"

N = 8
NUM_LANES = 18
LATENCY_NS = 400
LL_THRESHOLD = 65536
LL128_THRESHOLD = 2097152
SPRAY_CHUNK_SIZE = 131072
LINKS_PER_GPU = 18

STARTUP_NS = {1: 15000, 2: 25000, 3: 46000}
STARTUP_NVLS_NS = 23000
PROTO_IDS = {"ll": 1, "ll128": 2, "simple": 3}
PROTO_NAMES = {1: "LL", 2: "LL128", 3: "SIMPLE"}

ALL_SIZES = [
    1024, 2048, 4096, 8192, 16384, 32768, 65536,
    131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608, 16777216,
    67108864, 268435456, 1073741824
]

X_MIN = 512
X_MAX = 2*1024**3

# Targets with full config info
TARGETS = [
    # (algo, collective, topology, protos, bw_map, lpg, nvls_startup, a2a_startup, ag_startup, nvls_partitions)
    ("ring",    "allreduce",  "ring",     ["simple"],        {"simple": 2800}, None, 0, 0, 0, 0),
    ("ring",    "allreduce",  "ring",     ["ll"],            {"ll": 3000},     None, 0, 0, 0, 0),
    ("ring",    "allreduce",  "ring",     ["ll128"],         {"ll128": 3000},  None, 0, 0, 0, 0),
    ("ring",    "allgather",  "ring",     ["simple"],        {"simple": 2800}, None, 0, 0, 28000, 0),
    ("ring",    "allgather",  "ring",     ["ll"],            {"ll": 3000},     None, 0, 0, 28000, 0),
    ("ring",    "allgather",  "ring",     ["ll128"],         {"ll128": 3000},  None, 0, 0, 28000, 0),
    ("ring",    "alltoall",   "switched", ["simple"],        {"simple": 2400}, LINKS_PER_GPU, 0, 10000, 0, 0),
    ("collnetdirect", "alltoall", "switched", ["simple"],    {"simple": 2400}, LINKS_PER_GPU, 0, 10000, 0, 0),
    ("tree",    "allreduce",  "switched", ["ll"],            {"ll": 850},      LINKS_PER_GPU, 0, 0, 0, 0),
    ("tree",    "allreduce",  "switched", ["ll128"],         {"ll128": 900},   LINKS_PER_GPU, 0, 0, 0, 0),
    ("tree",    "allreduce",  "switched", ["simple"],        {"simple": 900},  LINKS_PER_GPU, 0, 0, 0, 0),
    ("nvls",    "allreduce",  "switched", ["simple"],        {"simple": 2400}, LINKS_PER_GPU, STARTUP_NVLS_NS, 0, 0, 8),
    ("nvls",    "allgather",  "switched", ["simple"],        {"simple": 3000}, LINKS_PER_GPU, STARTUP_NVLS_NS, 0, 20000, 0),
]

def format_size(sz):
    if sz >= 1024**3: return f"{sz/1024**3:.0f}GB"
    elif sz >= 1024**2: return f"{sz/1024**2:.0f}MB"
    elif sz >= 1024: return f"{sz/1024:.0f}KB"
    return f"{sz}B"

def bw_to_bytes_per_sec(bw_gbps):
    return bw_gbps / 8 * 1e9

def analytical_latency(algo, collective, data_size_bytes, bw_gbps, startup_us,
                      proto_name="simple"):
    bw_bps = bw_to_bytes_per_sec(bw_gbps)
    startup = startup_us

    # LL protocol: 39B header per 128B payload → wire factor ≈ 2x
    # LL128 protocol: 39B header per 128B payload but larger base unit → factor ≈ 1.3x
    # SIMPLE protocol: minimal header overhead → factor ≈ 1x
    if proto_name == "ll":
        wire_factor = 2.0
    elif proto_name == "ll128":
        wire_factor = 1.3
    else:
        wire_factor = 1.0

    effective_size = data_size_bytes * wire_factor

    if algo == "ring" and collective == "allreduce":
        return startup + 2.0 * (N-1) / N * effective_size / bw_bps * 1e6
    elif algo == "ring" and collective == "allgather":
        return startup + (N-1.0) / N * effective_size / bw_bps * 1e6
    elif (algo == "ring" or algo == "collnetdirect") and collective == "alltoall":
        chunk_size = effective_size / N
        return startup + (N-1) * chunk_size / bw_bps * 1e6
    elif algo == "tree" and collective == "allreduce":
        depth = int(math.log2(N))
        chunk_size = effective_size / N
        return startup + 2 * depth * chunk_size / bw_bps * 1e6
    elif algo == "nvls" and collective == "allreduce":
        return startup + (1.0 + 1.0/N) * effective_size / bw_bps * 1e6
    elif algo == "nvls" and collective == "allgather":
        chunk_size = effective_size / N
        return startup + chunk_size / bw_bps * 1e6 + effective_size / bw_bps * 1e6 + 0.5
    return None

def get_analytical_startup(algo, collective, proto_name, nvls_startup, a2a_startup, ag_startup):
    proto_id = PROTO_IDS[proto_name]
    base_startup_us = STARTUP_NS[proto_id] / 1000.0

    if algo == "nvls" and nvls_startup > 0:
        return nvls_startup / 1000.0
    elif collective == "alltoall" and a2a_startup > 0:
        return a2a_startup / 1000.0
    elif collective == "allgather" and ag_startup > 0 and proto_name == "simple":
        return ag_startup / 1000.0
    return base_startup_us

def load_ref(algo, collective, proto):
    fn = REF_DIR / f"h200-{algo}-{collective}-8gpu-{proto}.json"
    if not fn.exists():
        return None
    d = json.load(open(fn))
    return {int(k): v for k, v in d['measurements'].items()}

def run_sim(topology, collective, algorithm, data_size, bandwidth_gbps,
            startup_ns, force_protocol, links_per_gpu=18,
            startup_alltoall_ns=0, startup_allgather_ns=0,
            cut_through_delay_ns=200, nvls_num_partitions=0, timeout=180):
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
        f"--startupNVLS={STARTUP_NVLS_NS}",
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
        if nvls_num_partitions > 0:
            args.append(f"--nvlsNumPartitions={nvls_num_partitions}")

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

def draw_figure(results, topology, collective, algorithm, proto_id,
                bandwidth_gbps, startup_us, avg_err_ana, avg_err_ns3):
    """Draw log-log figure with 3 datasets: analytical, ns-3, reference."""
    proto_tag = PROTO_NAMES[proto_id]

    sizes = [s for s, ana, sim, ref, ea, en in results if sim is not None and ref is not None]
    ana_v = [ana for s, ana, sim, ref, ea, en in results if sim is not None and ref is not None]
    sim_v = [sim for s, ana, sim, ref, ea, en in results if sim is not None and ref is not None]
    ref_v = [ref for s, ana, sim, ref, ea, en in results if sim is not None and ref is not None]
    ea_v = [ea for s, ana, sim, ref, ea, en in results if sim is not None and ref is not None]
    en_v = [en for s, ana, sim, ref, ea, en in results if sim is not None and ref is not None]

    if not sizes:
        return

    # --- LOG-LOG figure ---
    fig, ax = plt.subplots(figsize=(14, 7))

    ax.loglog(sizes, ref_v, 'o-', label='NCCL Reference', color='#1565C0',
              linewidth=2.5, markersize=7, zorder=3)
    ax.loglog(sizes, sim_v, 's--', label='ns-3 Simulation', color='#E65100',
              linewidth=2.5, markersize=7, zorder=4)
    ax.loglog(sizes, ana_v, '^:', label='Analytical (BW+startup)', color='#2E7D32',
              linewidth=2.0, markersize=6, zorder=5)

    # Dual error annotations: Ana-Ref on top, ns3-Ref below
    for i, sz in enumerate(sizes):
        top_y = max(ana_v[i], sim_v[i], ref_v[i])
        ax.annotate(f'A:{ea_v[i]:.0f}%',
                    xy=(sz, top_y), xytext=(0, 16),
                    textcoords='offset points',
                    ha='center', va='bottom',
                    fontsize=6, fontweight='bold', color='#2E7D32',
                    bbox=dict(boxstyle='round,pad=0.12', facecolor='#E8F5E9',
                              edgecolor='#2E7D32', alpha=0.8, linewidth=0.8),
                    zorder=6)
        ax.annotate(f'N:{en_v[i]:.0f}%',
                    xy=(sz, top_y), xytext=(0, -18),
                    textcoords='offset points',
                    ha='center', va='top',
                    fontsize=6, fontweight='bold', color='#E65100',
                    bbox=dict(boxstyle='round,pad=0.12', facecolor='#FFF3E0',
                              edgecolor='#E65100', alpha=0.8, linewidth=0.8),
                    zorder=6)

    ax.set_xlim(X_MIN, X_MAX)
    y_min_val = min(min(ref_v), min(sim_v), min(ana_v)) * 0.5
    y_max_val = max(max(ref_v), max(sim_v), max(ana_v)) * 2
    ax.set_ylim(y_min_val, y_max_val)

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

    bw_gb = bandwidth_gbps / 8
    pipeline_tag = " | pipelined=8" if algorithm == "nvls" and collective == "allreduce" else ""
    title = (
        f"H200 8-GPU {algorithm.upper()} {collective.upper()} ({topology}) — {proto_tag} Protocol\n"
        f"BW={bw_gb:.0f} GB/s/dir | startup={startup_us:.0f}µs | "
        f"NVLink4 × {NUM_LANES} lanes | cut-through=200ns{pipeline_tag}"
    )
    ax.set_title(title, fontsize=11, fontweight='bold', pad=12)
    ax.legend(fontsize=10, loc='upper left', framealpha=0.9)

    # Dual error boxes
    err_color_ana = '#4CAF50' if avg_err_ana < 10 else '#FF9800' if avg_err_ana < 25 else '#E53935'
    err_color_ns3 = '#4CAF50' if avg_err_ns3 < 10 else '#FF9800' if avg_err_ns3 < 25 else '#E53935'

    ax.text(0.02, 0.05, f'Analytical avg: {avg_err_ana:.1f}%',
            transform=ax.transAxes, fontsize=11, fontweight='bold',
            ha='left', va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#E8F5E9',
                      edgecolor=err_color_ana, linewidth=2))
    ax.text(0.98, 0.05, f'ns-3 avg: {avg_err_ns3:.1f}%',
            transform=ax.transAxes, fontsize=11, fontweight='bold',
            ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFF3E0',
                      edgecolor=err_color_ns3, linewidth=2))

    fig.subplots_adjust(bottom=0.12, top=0.88, left=0.08, right=0.95)

    fig_name = f"h200-{algorithm}-{collective}-8gpu-{topology}-{proto_tag}-comparison"
    fig.savefig(FIG_DIR / f"{fig_name}-loglog.png", dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"  Saved: {fig_name}-loglog.png", flush=True)

    

def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    all_summary = {}

    for algo, collective, topology, protos, bw_map, lpg, nvls_start, a2a_start, ag_start, nvls_parts in TARGETS:
        print(f"\n{'='*70}", flush=True)
        print(f"=== {algo.upper()} {collective.upper()} (8GPU, {topology}) ===", flush=True)
        print(f"{'='*70}", flush=True)

        for proto_name in protos:
            proto_id = PROTO_IDS[proto_name]
            proto_tag = PROTO_NAMES[proto_id]

            ref = load_ref(algo, collective, proto_name)
            if ref is None:
                print(f"\n  [{proto_tag}] No reference data — skipping", flush=True)
                continue

            bw = bw_map.get(proto_name, 2800)
            ana_startup_us = get_analytical_startup(algo, collective, proto_name, nvls_start, a2a_start, ag_start)
            ns3_startup_ns = int(ana_startup_us * 1000)

            # For ns-3, nvls uses startupNVLS
            if algo == "nvls" and nvls_start > 0:
                ns3_startup_for_sim = STARTUP_NS[proto_id]
                nvls_start_for_sim = nvls_start
            else:
                ns3_startup_for_sim = ns3_startup_ns
                nvls_start_for_sim = STARTUP_NVLS_NS if nvls_start > 0 else ns3_startup_ns

            ag_startup_for_sim = ag_start if ag_start > 0 and proto_name == "simple" else 0

            print(f"\n  --- {proto_tag} (bw={bw}={bw/8:.0f}GB/s/dir, ana_startup={ana_startup_us:.0f}µs) ---", flush=True)

            sizes_to_run = [s for s in ALL_SIZES if s in ref]
            results = []
            total_err_ana = 0
            total_err_ns3 = 0
            count = 0

            for sz in sizes_to_run:
                ref_time = ref[sz]

                # Analytical
                ana_time = analytical_latency(algo, collective, sz, bw, ana_startup_us,
                                          proto_name)

                # ns-3 simulation
                sim_time = run_sim(topology, collective, algo, sz, bw,
                                   ns3_startup_for_sim, proto_id,
                                   links_per_gpu=lpg if lpg else LINKS_PER_GPU,
                                   startup_alltoall_ns=a2a_start,
                                   startup_allgather_ns=ag_startup_for_sim,
                                   cut_through_delay_ns=200 if topology == "switched" else 0,
                                   nvls_num_partitions=nvls_parts)

                if ana_time is None or sim_time is None:
                    results.append((sz, None, None, ref_time, None, None))
                    print(f"    {format_size(sz):>8}: TIMEOUT", flush=True)
                    continue

                err_ana = abs(ana_time - ref_time) / ref_time * 100
                err_ns3 = abs(sim_time - ref_time) / ref_time * 100
                results.append((sz, ana_time, sim_time, ref_time, err_ana, err_ns3))
                total_err_ana += err_ana
                total_err_ns3 += err_ns3
                count += 1

                sz_str = format_size(sz)
                print(f"    {sz_str:>8}: ana={ana_time:.1f}µs sim={sim_time:.1f}µs ref={ref_time:.1f}µs | A:{err_ana:.1f}% N:{err_ns3:.1f}%", flush=True)

            if count > 0:
                avg_err_ana = total_err_ana / count
                avg_err_ns3 = total_err_ns3 / count
                print(f"    AVG: Ana={avg_err_ana:.1f}% ns3={avg_err_ns3:.1f}% ({count} sizes)", flush=True)
                draw_figure(results, topology, collective, algo, proto_id,
                            bw, ana_startup_us, avg_err_ana, avg_err_ns3)
                all_summary[f"{algo}-{collective}-{proto_name}"] = {
                    "bw_gbps": bw,
                    "avg_err_analytical_pct": round(avg_err_ana, 1),
                    "avg_err_ns3_pct": round(avg_err_ns3, 1),
                    "num_sizes": count
                }
            else:
                print(f"    No successful simulations", flush=True)

    # Save summary
    with open(FIG_DIR / "h200-comparison-summary.json", "w") as f:
        json.dump(all_summary, f, indent=2)

    print(f"\n{'='*70}", flush=True)
    print("=== H200 Comparison Figures Complete ===", flush=True)
    print(f"{'='*70}", flush=True)
    for key, val in all_summary.items():
        winner = "ns-3" if val['avg_err_ns3_pct'] < val['avg_err_analytical_pct'] else "analytical"
        delta = val['avg_err_analytical_pct'] - val['avg_err_ns3_pct']
        print(f"  {key}: Ana={val['avg_err_analytical_pct']}%, ns3={val['avg_err_ns3_pct']}% → {winner} wins by {abs(delta):.1f}pp", flush=True)


if __name__ == "__main__":
    main()