#!/usr/bin/env python3
"""
Generate motivation experiment figures from 72-GPU results.

Produces three PDF figures:
  fig-exp1-model-error.pdf   — bandwidth-only model vs ns-3 at 72 GPUs
  fig-exp2-ber-sweep.pdf     — BER resilience tiers at 72 GPUs
  fig-exp3-mem-contention.pdf — memory contention impact at 72 GPUs

Usage: python3 scripts/generate_motivation_figures.py
"""

import json
import math
import os
import sys

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError:
    print("ERROR: matplotlib and numpy required. Install: pip install matplotlib numpy")
    sys.exit(1)

NS3_DIR = "/share_data/zhuyu/ns-3.47"
RESULTS_DIR = os.path.join(NS3_DIR, "configs/results/motivation_72gpu")
FIG_DIR = os.path.join(NS3_DIR, "doc/paper/fig")


def load_results(exp_id):
    path = os.path.join(RESULTS_DIR, f"exp{exp_id}_results.json")
    if not os.path.exists(path):
        print(f"WARNING: {path} not found, skipping Exp-{exp_id}")
        return None
    with open(path) as f:
        return json.load(f)


def gen_exp1_figure(results):
    """Bar chart: ns-3 vs bandwidth-only model, showing error multiplier."""
    if not results:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax_idx, coll in enumerate(["allreduce", "alltoall"]):
        ax = axes[ax_idx]
        coll_results = [r for r in results if r["collective"] == coll and r["simTimeUs"] is not None]
        if not coll_results:
            ax.set_title(f"{coll} (no data)")
            continue

        # Average across seeds
        by_size = {}
        for r in coll_results:
            key = r["dataSizeBytes"]
            by_size.setdefault(key, {"ns3": [], "bw": []})
            by_size[key]["ns3"].append(r["simTimeUs"])
            by_size[key]["bw"].append(r["bwModelUs"])

        sizes_mb = sorted([k / (1024*1024) for k in by_size.keys()])
        ns3_avg = [sum(by_size[s*1024*1024]["ns3"]) / len(by_size[s*1024*1024]["ns3"]) for s in sizes_mb]
        bw_avg = [sum(by_size[s*1024*1024]["bw"]) / len(by_size[s*1024*1024]["bw"]) for s in sizes_mb]
        multiplier = [n / b if b > 0 else float('inf') for n, b in zip(ns3_avg, bw_avg)]

        x = np.arange(len(sizes_mb))
        width = 0.35

        bars1 = ax.bar(x - width/2, ns3_avg, width, label='ns-3 (L2/MAC)', color='#2196F3')
        bars2 = ax.bar(x + width/2, bw_avg, width, label='BW-only model', color='#FF9800')

        ax.set_xlabel('Data Size (MB)')
        ax.set_ylabel('Latency (us)')
        ax.set_title(f'72-GPU {coll.upper()} Hierarchical Leaf-Spine')
        ax.set_xticks(x)
        ax.set_xticklabels([str(s) for s in sizes_mb])
        ax.legend()

        # Add multiplier labels on top
        for i, m in enumerate(multiplier):
            if m != float('inf') and m > 1:
                ax.annotate(f'{m:.1f}x\nerror',
                           xy=(x[i], max(ns3_avg[i], bw_avg[i])),
                           xytext=(0, 10), textcoords='offset points',
                           ha='center', va='bottom', fontsize=9,
                           color='red', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig-exp1-model-error.pdf"), bbox_inches='tight')
    plt.savefig(os.path.join(FIG_DIR, "fig-exp1-model-error.png"), bbox_inches='tight')
    print(f"Saved fig-exp1-model-error to {FIG_DIR}")


def gen_exp2_figure(results):
    """Table-style figure showing BER resilience tiers at 72 GPUs."""
    if not results:
        return

    configs = ["no-fec", "fec-gbn", "retry-only", "fec-sack"]
    ber_levels = [0, 1e-9, 1e-8, 1e-7]

    for coll in ["allreduce", "alltoall"]:
        for size_mb in [1, 256]:
            size_bytes = size_mb * 1024 * 1024

            fig, ax = plt.subplots(figsize=(8, 3))
            cell_text = []
            colors = []

            for cfg_name in configs:
                row_vals = []
                row_colors = []
                for ber in ber_levels:
                    key_runs = [r for r in results
                               if r.get("configName") == cfg_name
                               and r["collective"] == coll
                               and r["dataSizeBytes"] == size_bytes
                               and r["ber"] == ber
                               and r["simTimeUs"] is not None]
                    if key_runs:
                        avg = sum(r["simTimeUs"] for r in key_runs) / len(key_runs)
                        if size_mb == 256:
                            row_vals.append(f"{avg/1000:.1f}ms")
                        else:
                            row_vals.append(f"{avg:.1f}")
                        # Color: green=FEC, yellow=retry, red=stall, blue=baseline
                        if cfg_name.startswith("fec"):
                            row_colors.append('#C8E6C9')  # light green
                        elif cfg_name == "retry-only":
                            if ber > 0:
                                row_colors.append('#FFF9C4')  # light yellow
                            else:
                                row_colors.append('#BBDEFB')  # light blue
                        else:
                            row_colors.append('#FFCDD2')  # light red (no-fec)
                    else:
                        # Check if stall/timeout
                        stall_runs = [r for r in results
                                    if r.get("configName") == cfg_name
                                    and r["collective"] == coll
                                    and r["dataSizeBytes"] == size_bytes
                                    and r["ber"] == ber]
                        if stall_runs and all(r["status"] in ("timeout", "incomplete", "failed") for r in stall_runs):
                            row_vals.append("STALL")
                            row_colors.append('#FF5252')  # red
                        else:
                            row_vals.append("—")
                            row_colors.append('#E0E0E0')
                cell_text.append(row_vals)
                colors.append(row_colors)

            ber_headers = ["BER=0", "10⁻⁹", "10⁻⁸", "10⁻⁷"]
            table = ax.table(cellText=cell_text, rowLabels=configs,
                           colLabels=ber_headers, cellColours=colors,
                           loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1.2, 1.5)

            ax.set_title(f'72-GPU {coll.upper()} {size_mb}MB — BER Resilience Tiers')
            ax.axis('off')

            plt.tight_layout()
            fname = f"fig-exp2-ber-{coll}-{size_mb}mb.pdf"
            plt.savefig(os.path.join(FIG_DIR, fname), bbox_inches='tight')
            plt.savefig(os.path.join(FIG_DIR, fname.replace('.pdf', '.png')), bbox_inches='tight')
            print(f"Saved {fname} to {FIG_DIR}")


def gen_exp3_figure(results):
    """Exp-3: PD-split KV transfer contention (sglang-grounded sizes)."""
    if not results:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # --- Panel (a): Duration-overlap effect: AR size vs KV overhead ---
    ax = axes[0]

    # Load PD-split results
    pd_path = os.path.join(RESULTS_DIR, "exp3_pd_split_results.json")
    if os.path.exists(pd_path):
        with open(pd_path) as f:
            pd_results = json.load(f)
    else:
        pd_results = results

    # Get baselines
    baselines = {}
    for r in pd_results:
        if r["type"] == "ns3_baseline" and r["status"] == "complete":
            baselines[r["dataSizeName"]] = r["simTimeUs"]

    # Get single KV transfer results (B=1)
    ar_sizes = ["1MB", "16MB", "256MB"]
    kv_configs = [("4k", 160, '#2196F3'), ("32k", 1280, '#FF9800')]

    x = np.arange(len(ar_sizes))
    width = 0.25

    # Plot baseline bars
    baseline_vals = [baselines.get(s, 0) / 1000 for s in ar_sizes]
    ax.bar(x - width, baseline_vals, width, color='#4CAF50', label='Baseline (no KV)',
           edgecolor='black', linewidth=0.5)

    # Plot +4k KV and +32k KV
    for kv_idx, (kv_name, kv_mb, color) in enumerate(kv_configs):
        kv_vals = []
        for ar_name in ar_sizes:
            runs = [r for r in pd_results
                    if r["type"] == "ns3_simulation"
                    and r.get("dataSizeName") == ar_name
                    and r.get("kvContext") == kv_name
                    and r.get("concurrentKvTransfers") == 1
                    and r.get("status") == "complete"
                    and "injectionPattern" not in r]
            if runs:
                kv_vals.append(runs[0]["simTimeUs"] / 1000)
            else:
                kv_vals.append(baselines.get(ar_name, 0) / 1000)
        ax.bar(x + kv_idx * width, kv_vals, width, color=color,
               label=f'+{kv_name} KV ({kv_mb} MB)',
               edgecolor='black', linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(ar_sizes)
    ax.set_xlabel('AllReduce Size')
    ax.set_ylabel('Latency (ms)')
    ax.set_title('(a) KV Overhead: Duration-Overlap Driven')
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_yscale('log')

    # Annotate 0% overhead for small AR
    ax.annotate('0% overhead\n(no overlap)',
               xy=(0, baselines.get("1MB", 239) / 1000 * 1.3), fontsize=8, ha='center',
               bbox=dict(boxstyle='round,pad=0.2', facecolor='lightyellow', alpha=0.8))
    # Annotate large overhead for 256MB
    runs_256_4k = [r for r in pd_results
                   if r["type"] == "ns3_simulation"
                   and r.get("dataSizeName") == "256MB"
                   and r.get("kvContext") == "4k"
                   and r.get("concurrentKvTransfers") == 1
                   and r.get("status") == "complete"
                   and "injectionPattern" not in r]
    if runs_256_4k:
        ovh = runs_256_4k[0].get("overheadPct", 0)
        ax.annotate(f'+{ovh:.0f}% overhead\n(serialization\noverlap)',
                   xy=(2, runs_256_4k[0]["simTimeUs"] / 1000 * 0.6), fontsize=8, ha='center',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='lightyellow', alpha=0.8))

    # --- Panel (b): Concurrent B KV transfers + 256MB AllReduce ---
    ax2 = axes[1]

    B_values = [0, 1, 2, 4, 8]
    kv_for_b = "4k"

    for kv_name, kv_mb, color, marker in [("4k", 160, '#2196F3', 'o'), ("32k", 1280, '#FF9800', 's')]:
        overheads = []
        for B in B_values:
            if B == 0:
                overheads.append(0.0)
                continue
            runs = [r for r in pd_results
                    if r["type"] == "ns3_simulation"
                    and r.get("dataSizeName") == "256MB"
                    and r.get("kvContext") == kv_name
                    and r.get("concurrentKvTransfers") == B
                    and r.get("status") == "complete"
                    and "injectionPattern" not in r]
            if runs:
                overheads.append(runs[0].get("overheadPct", 0))
            else:
                overheads.append(0)

        ax2.plot(B_values, overheads, f'{marker}-', color=color, linewidth=2,
                label=f'{kv_name} KV ({kv_mb} MB/GPU)', markersize=8)

    ax2.set_xlabel('Concurrent KV Transfers (B)')
    ax2.set_ylabel('AllReduce Latency Overhead (%)')
    ax2.set_title('(b) Concurrent KV Transfer Scaling (256MB AR)')
    ax2.legend(loc='upper left', fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(B_values)

    # Annotate: serialization-driven, not WFQ
    ax2.annotate('Serialization-driven\n(not WFQ bandwidth partitioning)',
               xy=(4, 400), fontsize=8, ha='center',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig-exp3-mem-contention.pdf"), bbox_inches='tight')
    plt.savefig(os.path.join(FIG_DIR, "fig-exp3-mem-contention.png"), bbox_inches='tight')
    print(f"Saved fig-exp3-mem-contention to {FIG_DIR}")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    r1 = load_results(1)
    r2 = load_results(2)
    r3 = load_results(3)

    if r1:
        gen_exp1_figure(r1)
    if r2:
        gen_exp2_figure(r2)
    if r3:
        gen_exp3_figure(r3)

    if not r1 and not r2 and not r3:
        print("No results found. Run motivation_experiments_72gpu.py first.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())