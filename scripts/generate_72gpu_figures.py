#!/usr/bin/env python3
"""Regenerate 72-GPU motivation experiment figures from full sweep data."""

import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "/share_data/zhuyu/ns-3.47/configs/results/motivation_72gpu"
FIG_DIR = "/share_data/zhuyu/ns-3.47/doc/paper/fig"

def load_exp1():
    with open(os.path.join(RESULTS_DIR, "exp1_full_results.json")) as f:
        return json.load(f)

def load_exp2():
    with open(os.path.join(RESULTS_DIR, "exp2_full_results.json")) as f:
        return json.load(f)

# ── Exp-1: Model error figure ────────────────────────────────────────

def plot_exp1():
    data = load_exp1()
    from collections import defaultdict
    groups = defaultdict(list)
    for r in data:
        if r.get('simTimeUs') is not None:
            key = (r['dataSizeBytes'], r['collective'])
            groups[key].append(r)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    for ax, coll, color, marker in [(ax1, 'allreduce', '#2166ac', 'o'),
                                     (ax2, 'alltoall', '#b2182b', 's')]:
        sizes_us = []
        ns3 = []
        bw_pred = []
        phase_pred = []
        size_labels = []

        for (sz, c), runs in sorted(groups.items()):
            if c != coll:
                continue
            avg_ns3 = sum(r['simTimeUs'] for r in runs) / len(runs)
            avg_bw = runs[0]['bwModelUs']
            avg_phase = runs[0]['phaseModelUs']
            sizes_us.append(avg_ns3)
            ns3.append(avg_ns3)
            bw_pred.append(avg_bw)
            phase_pred.append(avg_phase)
            if sz < 1024*1024:
                size_labels.append(f"{sz/1024:.0f}KB")
            else:
                size_labels.append(f"{sz/(1024*1024):.0f}MB")

        x = np.arange(len(size_labels))
        width = 0.25

        ax.bar(x - width, ns3, width, label='ns-3', color=color, alpha=0.8)
        ax.bar(x, bw_pred, width, label='BW model', color='#bababa', edgecolor='#404040')
        ax.bar(x + width, phase_pred, width, label='Phase-aware', color='#f4a582', edgecolor='#404040')

        ax.set_yscale('log')
        ax.set_xticks(x)
        ax.set_xticklabels(size_labels, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('Latency (us)')
        ax.set_title(f'{coll.capitalize()} (72 GPUs)')
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.3)

        # Add error multipliers on top of ns-3 bars
        for i, (n, b, p) in enumerate(zip(ns3, bw_pred, phase_pred)):
            bw_err = n / b if b > 0 else 0
            ax.text(i - width, n * 1.15, f'{bw_err:.1f}x', ha='center', fontsize=6, color=color)

    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(os.path.join(FIG_DIR, f"fig-exp1-model-error.{ext}"), dpi=300)
    plt.close()
    print("Exp-1 figure saved")

# ── Exp-2: BER sweep figures ─────────────────────────────────────────

def plot_exp2():
    data = load_exp2()
    from collections import defaultdict
    groups = defaultdict(list)
    for r in data:
        if r.get('simTimeUs') is not None:
            key = (r.get('configName', ''), r['collective'],
                   r['dataSizeBytes'], r.get('ber', 0))
            groups[key].append(r['simTimeUs'])

    config_styles = {
        'no-fec':    {'color': '#d6604d', 'marker': 'x', 'linestyle': '--', 'label': 'No-FEC'},
        'retry-only': {'color': '#f4a582', 'marker': '^', 'linestyle': '-.', 'label': 'Retry-only'},
        'fec-gbn':   {'color': '#4393c3', 'marker': 'o', 'linestyle': '-', 'label': 'FEC+GBN'},
        'fec-sack':  {'color': '#2166ac', 'marker': 's', 'linestyle': '-', 'label': 'FEC+SACK'},
    }

    for size_mb in [1, 256]:
        fig, ax = plt.subplots(figsize=(6, 4))
        size_bytes = size_mb * 1024 * 1024

        for cfg_name in ['no-fec', 'retry-only', 'fec-gbn', 'fec-sack']:
            style = config_styles[cfg_name]
            bers = []
            lats = []

            for ber in [0, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6]:
                key = (cfg_name, 'allreduce', size_bytes, ber)
                if key in groups:
                    avg = sum(groups[key]) / len(groups[key])
                    # Filter out timeout results (120s = 1.2e8 us)
                    if avg < 1e8:
                        bers.append(ber if ber > 0 else 1e-16)
                        if size_mb == 256:
                            lats.append(avg / 1000)  # ms
                        else:
                            lats.append(avg)  # us
                    else:
                        bers.append(ber if ber > 0 else 1e-16)
                        lats.append(float('nan'))

            if len(bers) > 0:
                ax.semilogx(bers, lats, **{k: v for k, v in style.items() if k != 'marker'},
                           marker=style['marker'], markersize=5)

        ax.set_xlabel('BER')
        ylabel = 'Latency (ms)' if size_mb == 256 else 'Latency (us)'
        ax.set_ylabel(ylabel)
        ax.set_title(f'72-GPU {size_mb}MB AllReduce BER Resilience')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_xlim(1e-16, 2e-6)

        plt.tight_layout()
        for ext in ['pdf', 'png']:
            plt.savefig(os.path.join(FIG_DIR, f"fig-exp2-ber-allreduce-{size_mb}mb.{ext}"), dpi=300)
        plt.close()
        print(f"Exp-2 {size_mb}MB figure saved")

if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    plot_exp1()
    plot_exp2()
