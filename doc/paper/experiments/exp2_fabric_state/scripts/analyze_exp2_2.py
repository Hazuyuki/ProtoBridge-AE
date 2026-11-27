#!/usr/bin/env python3
"""Analyze Exp 2.2 Mixed-Traffic Coupling results.

Generates:
- Traffic mix slowdown curves (latency vs memory BW)
- WFQ weight comparison
- Credit-memory coupling heatmap
- Non-additivity evidence: memory-only + credit-only vs combined
"""

import csv
import re
import sys
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp2_fabric_state/figures"


def parse_config_id(cid):
    """Parse config_id: <topo>_sz<bytes>_mem<bw>_wfq<cw>_<mw>_<pw>_cr<cr>_ber<ber>_r<seed>"""
    m = re.match(
        r'(tre|nvl)_sz(\d+)_mem(\d+)_wfq([\d.]+)_([\d.]+)_([\d.]+)_cr(\d+)_ber([\d.e-]+)_r(\d+)',
        cid)
    if not m:
        return None
    return {
        'topology': m.group(1),
        'data_size': int(m.group(2)),
        'mem_bw': int(m.group(3)),
        'cw': float(m.group(4)),
        'mw': float(m.group(5)),
        'pw': float(m.group(6)),
        'credits': int(m.group(7)),
        'ber': float(m.group(8)),
        'seed': int(m.group(9)),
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

    # Group by (topology, data_size, mem_bw, cw, mw, pw, credits, ber) across seeds
    groups = defaultdict(list)
    for r in results:
        key = (r['topology'], r['data_size'], r['mem_bw'], r['cw'], r['mw'], r['pw'],
               r['credits'], r['ber'])
        groups[key].append(r)

    # Compute P50, completion rate per group
    summary = []
    for key, runs in groups.items():
        topo, sz, mem_bw, cw, mw, pw, credits, ber = key
        completed = [r['simTimeUs'] for r in runs
                     if r['status'] == 'complete' and r['simTimeUs'] > 0]
        total = len(runs)
        completion_rate = len(completed) / total if total > 0 else 0

        if completed:
            completed.sort()
            p50 = completed[len(completed) // 2]
        else:
            p50 = None

        summary.append({
            'topology': topo, 'data_size': sz, 'mem_bw': mem_bw, 'cw': cw,
            'mw': mw, 'pw': pw, 'credits': credits, 'ber': ber,
            'p50_us': p50, 'completion_rate': completion_rate,
            'n_completed': len(completed), 'n_total': total,
        })

    # Write summary
    out_csv = Path(parsed_path).parent / "exp2_2_summary.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            'topology', 'data_size', 'mem_bw', 'cw', 'mw', 'pw', 'credits', 'ber',
            'p50_us', 'completion_rate', 'n_completed', 'n_total'
        ])
        writer.writeheader()
        writer.writerows(summary)
    print(f"Summary: {out_csv}")

    # --- Figures ---
    # Figure 1: Slowdown vs memory BW for different credit depths (4MB, BER=0, default WFQ, tree)
    fig_data = [s for s in summary
                if s['topology'] == 'tre' and s['data_size'] == 4194304 and s['ber'] == 0
                and s['cw'] == 0.7 and s['mw'] == 0.2 and s['pw'] == 0.1
                and s['p50_us'] is not None]
    if fig_data:
        # Get baseline (mem_bw=0)
        fig, ax = plt.subplots(figsize=(8, 5))
        for credits in sorted(set(s['credits'] for s in fig_data)):
            pts = [(s['mem_bw'], s['p50_us']) for s in fig_data
                   if s['credits'] == credits]
            pts.sort()
            mem_bws = [p[0] for p in pts]
            latencies = [p[1] for p in pts]
            # Compute slowdown relative to mem_bw=0
            baseline = latencies[0] if latencies and mem_bws[0] == 0 else None
            if baseline:
                slowdown = [l / baseline for l in latencies]
                ax.plot(mem_bws, slowdown, 'o-', label=f'cr={credits}')

        ax.set_xlabel('Memory Traffic BW (GB/s per GPU)')
        ax.set_ylabel('Slowdown (vs collective-only)')
        ax.set_title('Exp 2.2: Memory Traffic Slowdown (4MB AllReduce)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.savefig(f"{FIG_DIR}/exp2_2_slowdown_vs_mem_bw.pdf", dpi=150, bbox_inches='tight')
        plt.close('all')
        print("Saved exp2_2_slowdown_vs_mem_bw.pdf")

    # Figure 2: WFQ weight comparison at high memory BW (4MB, cr=32, BER=0, tree)
    fig_data2 = [s for s in summary
                 if s['topology'] == 'tre' and s['data_size'] == 4194304 and s['credits'] == 32
                 and s['ber'] == 0 and s['mem_bw'] > 0
                 and s['p50_us'] is not None]
    if fig_data2:
        fig, ax = plt.subplots(figsize=(8, 5))
        for wfq_key in sorted(set((s['cw'], s['mw'], s['pw']) for s in fig_data2)):
            cw, mw, pw = wfq_key
            pts = [(s['mem_bw'], s['p50_us']) for s in fig_data2
                   if s['cw'] == cw and s['mw'] == mw and s['pw'] == pw]
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o-',
                    label=f'WFQ ({cw},{mw},{pw})')

        ax.set_xlabel('Memory Traffic BW (GB/s per GPU)')
        ax.set_ylabel('P50 Latency (µs)')
        ax.set_title('Exp 2.2: WFQ Weight Impact (4MB AllReduce, cr=32)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.savefig(f"{FIG_DIR}/exp2_2_wfq_comparison.pdf", dpi=150, bbox_inches='tight')
        plt.close('all')
        print("Saved exp2_2_wfq_comparison.pdf")

    # Figure 3: Credit-memory coupling heatmap (4MB, default WFQ, BER=0, tree)
    heatmap_data = [s for s in summary
                    if s['topology'] == 'tre' and s['data_size'] == 4194304 and s['ber'] == 0
                    and s['cw'] == 0.7 and s['mw'] == 0.2 and s['pw'] == 0.1
                    and s['p50_us'] is not None]
    if heatmap_data:
        # Compute slowdown vs baseline
        baselines = {}
        for s in heatmap_data:
            if s['mem_bw'] == 0:
                baselines[s['credits']] = s['p50_us']

        mem_bws_sorted = sorted(set(s['mem_bw'] for s in heatmap_data))
        credits_sorted = sorted(set(s['credits'] for s in heatmap_data))
        data = np.full((len(credits_sorted), len(mem_bws_sorted)), np.nan)

        for s in heatmap_data:
            i = credits_sorted.index(s['credits'])
            j = mem_bws_sorted.index(s['mem_bw'])
            base = baselines.get(s['credits'])
            if base and s['p50_us']:
                data[i][j] = s['p50_us'] / base

        fig, ax = plt.subplots(figsize=(10, 4))
        im = ax.imshow(data, cmap='YlOrRd', aspect='auto', vmin=1)
        ax.set_xticks(range(len(mem_bws_sorted)))
        ax.set_xticklabels([str(b) for b in mem_bws_sorted])
        ax.set_yticks(range(len(credits_sorted)))
        ax.set_yticklabels([str(c) for c in credits_sorted])
        ax.set_xlabel('Memory Traffic BW (GB/s)')
        ax.set_ylabel('Credit Depth')
        ax.set_title('Slowdown Heatmap: 4MB AllReduce (Default WFQ)')
        fig.colorbar(im, ax=ax, label='Slowdown ratio')
        fig.savefig(f"{FIG_DIR}/exp2_2_credit_mem_heatmap.pdf", dpi=150, bbox_inches='tight')
        plt.close('all')
        print("Saved exp2_2_credit_mem_heatmap.pdf")

    print(f"\nFigures: {FIG_DIR}/")


if __name__ == "__main__":
    main()
