#!/usr/bin/env python3
"""Analyze Exp 1.2 NCCL validation results.

Parses simulation output, compares against reference hardware data,
computes per-config and overall MAPE, generates comparison figures.

Usage:
    python3 analyze_exp1_2.py \
        --parsed doc/paper/experiments/exp1_protocolmodel/parsed/results.csv \
        --out doc/paper/experiments/exp1_protocolmodel
"""

import csv
import json
import re
import sys
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

FIG_DIR = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp1_protocolmodel/figures"
REF_DIR = "/share_data/zhuyu/nccl_scan_data/nccl_scan/summary"

# Config definitions matching gen_exp1_2_commands.py
CONFIGS = {
    "ring-ar-ll":     {"ref_op": "all_reduce", "ref_algo": "Ring", "ref_proto": "LL",
                       "label": "Ring AR LL"},
    "ring-ar-ll128":  {"ref_op": "all_reduce", "ref_algo": "Ring", "ref_proto": "LL128",
                       "label": "Ring AR LL128"},
    "ring-ar-simple": {"ref_op": "all_reduce", "ref_algo": "Ring", "ref_proto": "Simple",
                       "label": "Ring AR Simple"},
    "ring-ag-ll":     {"ref_op": "all_gather", "ref_algo": "Ring", "ref_proto": "LL",
                       "label": "Ring AG LL"},
    "ring-ag-ll128":  {"ref_op": "all_gather", "ref_algo": "Ring", "ref_proto": "LL128",
                       "label": "Ring AG LL128"},
    "ring-ag-simple": {"ref_op": "all_gather", "ref_algo": "Ring", "ref_proto": "Simple",
                       "label": "Ring AG Simple"},
    "tree-ar-ll":     {"ref_op": "all_reduce", "ref_algo": "Tree", "ref_proto": "LL",
                       "label": "Tree AR LL"},
    "tree-ar-ll128":  {"ref_op": "all_reduce", "ref_algo": "Tree", "ref_proto": "LL128",
                       "label": "Tree AR LL128"},
    "tree-ar-simple": {"ref_op": "all_reduce", "ref_algo": "Tree", "ref_proto": "Simple",
                       "label": "Tree AR Simple"},
    "nvls-ar-simple": {"ref_op": "all_reduce", "ref_algo": "NVLS", "ref_proto": "Simple",
                       "label": "NVLS AR Simple"},
    "nvls-ag-simple": {"ref_op": "all_gather", "ref_algo": "NVLS", "ref_proto": "Simple",
                       "label": "NVLS AG Simple"},
    "cnd-a2a-ll":     {"ref_op": "alltoall", "ref_algo": "CollNetDirect", "ref_proto": "LL",
                       "label": "CND A2A LL"},
    "cnd-a2a-ll128":  {"ref_op": "alltoall", "ref_algo": "CollNetDirect", "ref_proto": "LL128",
                       "label": "CND A2A LL128"},
    "cnd-a2a-simple": {"ref_op": "alltoall", "ref_algo": "CollNetDirect", "ref_proto": "Simple",
                       "label": "CND A2A Simple"},
}


def load_ref(op, algo, proto):
    fn = f"{REF_DIR}/op-{op}_algo-{algo}_proto-{proto}.csv"
    data = {}
    try:
        with open(fn) as f:
            for row in csv.DictReader(f):
                sz = int(row['size_B'])
                t = float(row['out_time_us'])
                data.setdefault(sz, []).append(t)
    except FileNotFoundError:
        return {}
    return {sz: sum(v)/len(v) for sz, v in data.items()}


def size_formatter(x, pos):
    if x >= 1024**3: return f'{x/1024**3:.0f}GB'
    elif x >= 1024**2: return f'{x/1024**2:.0f}MB'
    elif x >= 1024: return f'{x/1024:.0f}KB'
    return f'{int(x)}B'


def main():
    # Parse config_id -> (config_name, size, seed)
    parsed_path = sys.argv[1] if len(sys.argv) > 1 else \
        "doc/paper/experiments/exp1_protocolmodel/parsed/results.csv"
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else \
        Path("doc/paper/experiments/exp1_protocolmodel")

    # Load parsed results
    results = {}
    with open(parsed_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row["config_id"]
            # Parse config_id format: <config_name>_s<size>_r<seed>
            m = re.match(r'(.+)_s(\d+)_r(\d+)', cid)
            if not m:
                continue
            config_name = m.group(1)
            sz = int(m.group(2))
            seed = int(m.group(3))
            sim_time = float(row.get("simTimeUs", 0)) if row.get("simTimeUs") else 0
            if sim_time > 0:
                results[(config_name, sz, seed)] = sim_time

    # Load reference data
    ref_cache = {}
    for cname, cdef in CONFIGS.items():
        key = (cdef["ref_op"], cdef["ref_algo"], cdef["ref_proto"])
        if key not in ref_cache:
            ref_cache[key] = load_ref(*key)

    # Compute per-config metrics
    Path(FIG_DIR).mkdir(parents=True, exist_ok=True)
    summary = []

    for cname, cdef in sorted(CONFIGS.items()):
        ref = ref_cache.get((cdef["ref_op"], cdef["ref_algo"], cdef["ref_proto"]), {})
        if not ref:
            continue

        # Average sim across seeds
        sizes_data = defaultdict(list)
        for (cn, sz, seed), sim_t in results.items():
            if cn == cname and sz in ref:
                sizes_data[sz].append(sim_t)

        if not sizes_data:
            print(f"  {cname}: NO RESULTS")
            continue

        sizes = sorted(sizes_data.keys())
        sim_vals = [sum(sizes_data[s])/len(sizes_data[s]) for s in sizes]
        ref_vals = [ref[s] for s in sizes]
        errors = [abs(sim_vals[i] - ref_vals[i]) / ref_vals[i] * 100 for i in range(len(sizes))]
        avg_err = sum(errors) / len(errors)

        summary.append({
            "config": cname,
            "label": cdef["label"],
            "avg_mape": avg_err,
            "max_error": max(errors),
            "min_error": min(errors),
            "n_sizes": len(sizes),
        })

        print(f"  {cdef['label']:>20s}: MAPE={avg_err:.1f}%  max={max(errors):.1f}%  ({len(sizes)} sizes)")

        # Generate per-config figure
        color_map = {'ring': '#3b82f6', 'tree': '#10b981', 'nvls': '#f59e0b', 'cnd': '#8b5cf6'}
        color = color_map.get(cname.split('-')[0], '#6b7280')

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.loglog(sizes, ref_vals, 'o-', label='NCCL (H200)', color='#2563eb',
                  linewidth=2, markersize=5)
        ax.loglog(sizes, sim_vals, 's--', label='ns-3', color=color,
                  linewidth=2, markersize=5)
        for i, s in enumerate(sizes):
            ax.annotate(f'{errors[i]:.0f}%', (s, sim_vals[i]),
                        textcoords='offset points', xytext=(8, -4), fontsize=6.5, color='#666')
        ax.set_xlabel('Data Size (bytes)')
        ax.set_ylabel('Latency (µs)')
        ax.set_title(f'H200 {cdef["label"]} 8-GPU  avg err={avg_err:.1f}%', fontsize=11)
        ax.legend(loc='upper left')
        secax = ax.secondary_xaxis('top', functions=(lambda x: x, lambda x: x))
        secax.xaxis.set_major_formatter(mticker.FuncFormatter(size_formatter))
        ax.grid(True, alpha=0.3, which='both')
        fig.savefig(f"{FIG_DIR}/exp1_2_{cname}_comparison.pdf", dpi=150, bbox_inches='tight')
        plt.close('all')

    # Summary bar chart
    if summary:
        labels = [s["label"] for s in summary]
        mapes = [s["avg_mape"] for s in summary]
        colors = []
        color_map2 = {'ring': '#3b82f6', 'tree': '#10b981', 'nvls': '#f59e0b', 'cnd': '#8b5cf6'}
        for s in summary:
            prefix = s["config"].split('-')[0]
            colors.append(color_map2.get(prefix, '#6b7280'))

        fig, ax = plt.subplots(figsize=(14, 5))
        bars = ax.bar(range(len(labels)), mapes, color=colors, edgecolor='white', linewidth=0.5)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=7, rotation=30, ha='right')
        ax.set_ylabel('MAPE (%)')
        ax.set_title('Exp 1.2: NCCL ProtocolModel Validation (H200 8-GPU)')
        ax.axhline(y=10, color='red', linestyle='--', alpha=0.5, label='10% target')
        ax.axhline(y=15, color='orange', linestyle='--', alpha=0.5, label='15% target')
        ax.legend()
        for bar, mape in zip(bars, mapes):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{mape:.1f}%', ha='center', va='bottom', fontsize=7)
        fig.savefig(f"{FIG_DIR}/exp1_2_summary_mape.pdf", dpi=150, bbox_inches='tight')
        plt.close('all')

    # Write summary CSV
    out_csv = out_dir / "parsed" / "exp1_2_summary.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["config", "label", "avg_mape", "max_error", "min_error", "n_sizes"])
        writer.writeheader()
        writer.writerows(summary)

    overall_mape = sum(s["avg_mape"] for s in summary) / len(summary) if summary else 0
    print(f"\nOverall MAPE: {overall_mape:.1f}%")
    print(f"Summary CSV: {out_csv}")
    print(f"Figures: {FIG_DIR}/")


if __name__ == "__main__":
    main()
