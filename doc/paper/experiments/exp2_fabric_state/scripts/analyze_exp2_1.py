#!/usr/bin/env python3
"""Analyze Exp 2.1 Reliability-Credit Coupling results.

Generates:
- BER-credit heatmap (P50 latency)
- Credit-wait vs retry count scatter
- P50/P99 across BER for different credit depths
- Stall/timeout rate by BER and credit depth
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

FIG_DIR = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp2_fabric_state/figures"


def size_fmt(sz):
    if sz >= 1024**3: return f'{sz/1024**3:.0f}GB'
    elif sz >= 1024**2: return f'{sz/1024**2:.0f}MB'
    elif sz >= 1024: return f'{sz/1024:.0f}KB'
    return f'{sz}B'


def parse_config_id(cid):
    """Parse config_id format: [algo_]sz<bytes>_ber<ber>_fec<fec>_llr<llr>_cr<credits>_r<seed>"""
    m = re.match(r'(?:([a-z]+)_)?sz(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)_r(\d+)', cid)
    if not m:
        return None
    return {
        'algorithm': m.group(1) or 'tre',
        'data_size': int(m.group(2)),
        'ber': float(m.group(3)),
        'fec': int(m.group(4)),
        'llr': int(m.group(5)),
        'credits': int(m.group(6)),
        'seed': int(m.group(7)),
    }


def main():
    parsed_path = sys.argv[1] if len(sys.argv) > 1 else \
        "doc/paper/experiments/exp2_fabric_state/parsed/results.csv"
    out_dir = Path(FIG_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load results
    results = []
    with open(parsed_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row["config_id"]
            cfg = parse_config_id(cid)
            if not cfg:
                continue
            sim_time = float(row.get("simTimeUs", 0)) if row.get("simTimeUs") else 0
            status = row.get("status", "unknown")
            cfg['simTimeUs'] = sim_time
            cfg['status'] = status
            results.append(cfg)

    print(f"Loaded {len(results)} results")

    # Group by (data_size, ber, fec, llr, credits) across seeds
    groups = defaultdict(list)
    for r in results:
        key = (r['data_size'], r['ber'], r['fec'], r['llr'], r['credits'])
        groups[key].append(r)

    # Compute P50, P99, stall rate per group
    summary = []
    for key, runs in groups.items():
        sz, ber, fec, llr, credits = key
        completed = [r['simTimeUs'] for r in runs if r['status'] == 'complete' and r['simTimeUs'] > 0]
        timeouts = sum(1 for r in runs if r['status'] == 'timeout')
        total = len(runs)
        completion_rate = len(completed) / total if total > 0 else 0

        if completed:
            completed.sort()
            p50 = completed[len(completed)//2]
            p99_idx = int(len(completed) * 0.99)
            p99 = completed[min(p99_idx, len(completed)-1)]
        else:
            p50 = None
            p99 = None

        summary.append({
            'data_size': sz, 'ber': ber, 'fec': fec, 'llr': llr,
            'credits': credits, 'p50_us': p50, 'p99_us': p99,
            'completion_rate': completion_rate, 'n_completed': len(completed),
            'n_total': total, 'n_timeouts': timeouts,
        })

    # Write summary
    out_csv = Path(parsed_path).parent / "exp2_1_summary.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            'data_size', 'ber', 'fec', 'llr', 'credits',
            'p50_us', 'p99_us', 'completion_rate', 'n_completed', 'n_total', 'n_timeouts'
        ])
        writer.writeheader()
        writer.writerows(summary)
    print(f"Summary: {out_csv}")

    # --- Figures ---

    # Figure 1: BER vs P50 latency for different credit depths (4MB, FEC+GBN)
    fig_data = [s for s in summary
                if s['data_size'] == 4194304 and s['fec'] == 1 and s['llr'] == 1
                and s['p50_us'] is not None]
    if fig_data:
        fig, ax = plt.subplots(figsize=(8, 5))
        for credits in sorted(set(s['credits'] for s in fig_data)):
            pts = [(s['ber'], s['p50_us']) for s in fig_data if s['credits'] == credits]
            pts.sort()
            bers = [p[0] for p in pts]
            latencies = [p[1] for p in pts]
            ax.semilogx(bers, latencies, 'o-', label=f'credits={credits}')

        ax.set_xlabel('BER')
        ax.set_ylabel('P50 Latency (µs)')
        ax.set_title('Exp 2.1: BER vs P50 Latency (4MB AllReduce, FEC+GBN)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.savefig(f"{FIG_DIR}/exp2_1_ber_vs_p50_credits.pdf", dpi=150, bbox_inches='tight')
        plt.close('all')
        print("Saved exp2_1_ber_vs_p50_credits.pdf")

    # Figure 2: BER-credit heatmap for P50 (4MB, FEC+GBN)
    heatmap_data = [s for s in summary
                    if s['data_size'] == 4194304 and s['fec'] == 1 and s['llr'] == 1
                    and s['p50_us'] is not None]
    if heatmap_data:
        bers_sorted = sorted(set(s['ber'] for s in heatmap_data))
        credits_sorted = sorted(set(s['credits'] for s in heatmap_data))
        data = np.full((len(credits_sorted), len(bers_sorted)), np.nan)

        for s in heatmap_data:
            i = credits_sorted.index(s['credits'])
            j = bers_sorted.index(s['ber'])
            data[i][j] = s['p50_us']

        fig, ax = plt.subplots(figsize=(10, 4))
        im = ax.imshow(data, cmap='YlOrRd', aspect='auto')
        ax.set_xticks(range(len(bers_sorted)))
        ax.set_xticklabels([f'{b:.0e}' for b in bers_sorted], rotation=45, ha='right', fontsize=7)
        ax.set_yticks(range(len(credits_sorted)))
        ax.set_yticklabels([str(c) for c in credits_sorted])
        ax.set_xlabel('BER')
        ax.set_ylabel('Credit Depth')
        ax.set_title('P50 Latency (µs): 4MB AllReduce, FEC+GBN')
        fig.colorbar(im, ax=ax, label='µs')
        fig.savefig(f"{FIG_DIR}/exp2_1_ber_credit_heatmap.pdf", dpi=150, bbox_inches='tight')
        plt.close('all')
        print("Saved exp2_1_ber_credit_heatmap.pdf")

    # Figure 3: Completion rate heatmap
    if heatmap_data:
        comp_data = np.full((len(credits_sorted), len(bers_sorted)), np.nan)
        for s in heatmap_data:
            i = credits_sorted.index(s['credits'])
            j = bers_sorted.index(s['ber'])
            comp_data[i][j] = s['completion_rate'] * 100

        fig, ax = plt.subplots(figsize=(10, 4))
        im = ax.imshow(comp_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=100)
        ax.set_xticks(range(len(bers_sorted)))
        ax.set_xticklabels([f'{b:.0e}' for b in bers_sorted], rotation=45, ha='right', fontsize=7)
        ax.set_yticks(range(len(credits_sorted)))
        ax.set_yticklabels([str(c) for c in credits_sorted])
        ax.set_xlabel('BER')
        ax.set_ylabel('Credit Depth')
        ax.set_title('Completion Rate (%): 4MB AllReduce, FEC+GBN')
        fig.colorbar(im, ax=ax, label='%')
        fig.savefig(f"{FIG_DIR}/exp2_1_completion_rate_heatmap.pdf", dpi=150, bbox_inches='tight')
        plt.close('all')
        print("Saved exp2_1_completion_rate_heatmap.pdf")

    print(f"\nFigures: {FIG_DIR}/")


if __name__ == "__main__":
    main()
