#!/usr/bin/env python3
"""Analyze Exp 1.1 Cross-Protocol Behavior results.

Generates:
- exp1_1_protocol_latency.pdf: log-log latency vs data_size for 5 protocols
- exp1_1_protocol_ratio.pdf: ratio vs NCCL-Simple baseline
- exp1_1_protocol_rank_changes.pdf: rank changes across data sizes
- exp1_1_summary.csv: per-protocol avg latency, slope
"""

import csv
import re
import sys
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

FIG_DIR = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp1_protocolmodel/figures"


def size_fmt(sz):
    if sz >= 1024**3: return f'{sz/1024**3:.0f}GB'
    elif sz >= 1024**2: return f'{sz/1024**2:.0f}MB'
    elif sz >= 1024: return f'{sz/1024:.0f}KB'
    return f'{sz}B'


def parse_config_id(cid):
    """Parse config_id format: exp1_1_<name>_s<size>_r<seed>"""
    m = re.match(r'exp1_1_(.+)_s(\d+)_r(\d+)', cid)
    if not m:
        return None
    return {
        'protocol': m.group(1),
        'data_size': int(m.group(2)),
        'seed': int(m.group(3)),
    }


PROTOCOL_LABELS = {
    'nccl-ll': 'NCCL LL',
    'nccl-ll128': 'NCCL LL128',
    'nccl-simple': 'NCCL Simple',
    'ub': 'UB (Huawei)',
    'if-ualink': 'UALink (AMD)',
}

PROTOCOL_COLORS = {
    'nccl-ll': '#1f77b4',
    'nccl-ll128': '#ff7f0e',
    'nccl-simple': '#2ca02c',
    'ub': '#d62728',
    'if-ualink': '#9467bd',
}

PROTOCOL_MARKERS = {
    'nccl-ll': 'o',
    'nccl-ll128': 's',
    'nccl-simple': '^',
    'ub': 'D',
    'if-ualink': 'v',
}


def main():
    parsed_path = sys.argv[1] if len(sys.argv) > 1 else \
        "doc/paper/experiments/exp1_protocolmodel/parsed/results.csv"
    out_dir = Path(FIG_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load results
    results = []
    with open(parsed_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row.get("config_id", "").startswith("exp1_1_"):
                continue
            cfg = parse_config_id(row["config_id"])
            if not cfg:
                continue
            sim_time = float(row.get("simTimeUs", 0)) if row.get("simTimeUs") else 0
            status = row.get("status", "unknown")
            cfg['simTimeUs'] = sim_time
            cfg['status'] = status
            results.append(cfg)

    print(f"Loaded {len(results)} Exp 1.1 results")

    # Group by (protocol, data_size) across seeds
    groups = defaultdict(list)
    for r in results:
        if r['status'] != 'complete' or r['simTimeUs'] <= 0:
            continue
        key = (r['protocol'], r['data_size'])
        groups[key].append(r['simTimeUs'])

    # Compute mean per group
    means = {}
    for (proto, sz), times in groups.items():
        means[(proto, sz)] = sum(times) / len(times)

    # Get sorted sizes and protocols
    sizes = sorted(set(sz for (_, sz) in means.keys()))
    protocols = ['nccl-ll', 'nccl-ll128', 'nccl-simple', 'ub', 'if-ualink']

    # Figure 1: Log-log latency vs data size
    fig, ax = plt.subplots(figsize=(8, 5))
    for proto in protocols:
        pts = [(sz, means[(proto, sz)]) for sz in sizes if (proto, sz) in means]
        if not pts:
            continue
        pts.sort()
        sz_arr = [p[0] for p in pts]
        lat_arr = [p[1] for p in pts]
        label = PROTOCOL_LABELS.get(proto, proto)
        color = PROTOCOL_COLORS.get(proto, 'gray')
        marker = PROTOCOL_MARKERS.get(proto, 'o')
        ax.loglog(sz_arr, lat_arr, f'{marker}-', label=label, color=color,
                  markersize=5, linewidth=1.5)

    ax.set_xlabel('Data Size (bytes)')
    ax.set_ylabel('AllReduce Latency (µs)')
    ax.set_title('Exp 1.1: Cross-Protocol Latency on Same Substrate (8-GPU Switched)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which='both')
    ax.set_xscale('log', base=2)
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.set_xticks([1024, 65536, 4194304, 268435456, 1073741824])
    ax.set_xticklabels(['1KB', '64KB', '4MB', '256MB', '1GB'])
    fig.savefig(f"{FIG_DIR}/exp1_1_protocol_latency.pdf", dpi=150, bbox_inches='tight')
    plt.close('all')
    print("Saved exp1_1_protocol_latency.pdf")

    # Figure 2: Ratio vs NCCL Simple baseline
    fig, ax = plt.subplots(figsize=(8, 5))
    baseline_proto = 'nccl-simple'
    for proto in protocols:
        if proto == baseline_proto:
            continue
        pts = []
        for sz in sizes:
            if (proto, sz) in means and (baseline_proto, sz) in means:
                ratio = means[(proto, sz)] / means[(baseline_proto, sz)]
                pts.append((sz, ratio))
        if not pts:
            continue
        pts.sort()
        sz_arr = [p[0] for p in pts]
        ratio_arr = [p[1] for p in pts]
        label = PROTOCOL_LABELS.get(proto, proto)
        color = PROTOCOL_COLORS.get(proto, 'gray')
        marker = PROTOCOL_MARKERS.get(proto, 'o')
        ax.semilogx(sz_arr, ratio_arr, f'{marker}-', label=label, color=color,
                    markersize=5, linewidth=1.5)

    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='NCCL Simple baseline')
    ax.set_xlabel('Data Size (bytes)')
    ax.set_ylabel(f'Latency / NCCL Simple')
    ax.set_title('Exp 1.1: Protocol Latency Ratio vs NCCL Simple')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log', base=2)
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.set_xticks([1024, 65536, 4194304, 268435456, 1073741824])
    ax.set_xticklabels(['1KB', '64KB', '4MB', '256MB', '1GB'])
    fig.savefig(f"{FIG_DIR}/exp1_1_protocol_ratio.pdf", dpi=150, bbox_inches='tight')
    plt.close('all')
    print("Saved exp1_1_protocol_ratio.pdf")

    # Figure 3: Rank changes across data sizes
    # At each size, rank protocols by latency (1=fastest)
    fig, ax = plt.subplots(figsize=(8, 5))
    for proto in protocols:
        ranks = []
        valid_sizes = []
        for sz in sizes:
            latencies = []
            for p in protocols:
                if (p, sz) in means:
                    latencies.append((p, means[(p, sz)]))
            if len(latencies) < len(protocols):
                continue
            latencies.sort(key=lambda x: x[1])
            for rank, (p, _) in enumerate(latencies, 1):
                if p == proto:
                    ranks.append(rank)
                    valid_sizes.append(sz)
                    break
        if not valid_sizes:
            continue
        label = PROTOCOL_LABELS.get(proto, proto)
        color = PROTOCOL_COLORS.get(proto, 'gray')
        marker = PROTOCOL_MARKERS.get(proto, 'o')
        ax.plot(valid_sizes, ranks, f'{marker}-', label=label, color=color,
                markersize=5, linewidth=1.5)

    ax.set_xlabel('Data Size (bytes)')
    ax.set_ylabel('Latency Rank (1=fastest)')
    ax.set_title('Exp 1.1: Protocol Latency Rank by Data Size')
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_yticklabels(['1 (fastest)', '2', '3', '4', '5 (slowest)'])
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log', base=2)
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.set_xticks([1024, 65536, 4194304, 268435456, 1073741824])
    ax.set_xticklabels(['1KB', '64KB', '4MB', '256MB', '1GB'])
    fig.savefig(f"{FIG_DIR}/exp1_1_protocol_rank_changes.pdf", dpi=150, bbox_inches='tight')
    plt.close('all')
    print("Saved exp1_1_protocol_rank_changes.pdf")

    # Write summary
    summary = []
    for proto in protocols:
        proto_sizes = [(sz, means[(proto, sz)]) for sz in sizes if (proto, sz) in means]
        if not proto_sizes:
            continue
        avg_lat = sum(t for _, t in proto_sizes) / len(proto_sizes)
        # Compute bandwidth-dominated slope (large sizes)
        large = [(sz, t) for sz, t in proto_sizes if sz >= 4194304]
        if len(large) >= 2:
            slope = (large[-1][1] - large[0][1]) / (large[-1][0] - large[0][0])
        else:
            slope = 0
        summary.append({
            'protocol': proto,
            'label': PROTOCOL_LABELS.get(proto, proto),
            'avg_latency_us': avg_lat,
            'n_sizes': len(proto_sizes),
            'slope_us_per_byte': slope,
        })

    out_csv = Path(parsed_path).parent / "exp1_1_summary.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            'protocol', 'label', 'avg_latency_us', 'n_sizes', 'slope_us_per_byte'
        ])
        writer.writeheader()
        writer.writerows(summary)
    print(f"Summary: {out_csv}")

    # Print key observations
    print("\n=== Exp 1.1 Key Observations ===")
    for proto in protocols:
        proto_sizes = [(sz, means[(proto, sz)]) for sz in sizes if (proto, sz) in means]
        if not proto_sizes:
            print(f"  {PROTOCOL_LABELS[proto]}: NO DATA")
            continue
        small_lat = [t for sz, t in proto_sizes if sz <= 65536]
        large_lat = [t for sz, t in proto_sizes if sz >= 4194304]
        print(f"  {PROTOCOL_LABELS[proto]}: "
              f"small avg={sum(small_lat)/len(small_lat):.1f}µs, "
              f"large avg={sum(large_lat)/len(large_lat):.1f}µs")

    print(f"\nFigures: {FIG_DIR}/")


if __name__ == "__main__":
    main()
