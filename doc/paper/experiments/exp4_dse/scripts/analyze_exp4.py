#!/usr/bin/env python3
"""Analyze Exp 4.x DSE: BW-only model cannot differentiate design points.

Key finding: BW-only model predicts identical 39.5µs latency for all 40 design
points, while ns-3 shows 7.5x range (67.6µs to 507.8µs). White-box surrogate
correctly captures credit pressure, BER resilience, and memory contention effects
from first-principles equations with no lookup tables.
"""

import csv
import re
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict

REPO_ROOT = Path(__file__).resolve().parents[5]

sys.path.insert(0, str(REPO_ROOT / 'doc/paper/experiments'))
from whitebox_surrogate import (make_h200_ring_surrogate,
                                make_h200_tree_surrogate,
                                make_h200_nvls_surrogate)

FIG_DIR = str(REPO_ROOT / 'doc/paper/experiments/exp4_dse/figures')


def parse_config_id(cid):
    m = re.match(r'e4_(\w+)_cr(\d+)_ber([\d.e-]+)_mem(\d+)_r(\d+)', cid)
    if not m:
        return None
    return {
        'algorithm': m.group(1),
        'credits': int(m.group(2)),
        'ber': float(m.group(3)),
        'mem_bw': int(m.group(4)),
        'seed': int(m.group(5)),
    }


def bw_only(data_size, num_gpus, algorithm, bw_gbps=850):
    if algorithm == "rin":
        bw_gbps = 170  # ring calibrated per-lane rate
    bw_bytes_per_us = bw_gbps / 8 * 1000
    if algorithm == "rin":
        steps = 2 * (num_gpus - 1)
        per_step = data_size * (num_gpus - 1) / num_gpus / steps
        return 15 + steps * per_step / bw_bytes_per_us
    elif algorithm == "tre":
        steps = 2 * np.log2(num_gpus)
        per_step = data_size * (num_gpus - 1) / num_gpus / steps
        return 15 + steps * per_step / bw_bytes_per_us
    elif algorithm == "nvl":
        return 23 + 2 * (data_size / num_gpus) / bw_bytes_per_us
    return data_size / bw_bytes_per_us


ring_sur = make_h200_ring_surrogate()
tree_sur = make_h200_tree_surrogate()
nvls_sur = make_h200_nvls_surrogate()

ALGO_FULL = {'rin': 'ring', 'tre': 'tree', 'nvl': 'nvls'}


def whitebox_predict(data_size, num_gpus, algorithm, credits, ber, mem_bw,
                     fec_enabled=False, startup_us=15.0):
    """White-box prediction from first-principles equations."""
    algo_full = ALGO_FULL.get(algorithm, algorithm)
    if algo_full == 'ring':
        sur = ring_sur
    elif algo_full == 'nvls':
        sur = nvls_sur
        startup_us = 23.0
    else:
        sur = tree_sur
    return sur.predict(data_size, num_gpus, algo_full, credits, ber=ber, mem_bw=mem_bw,
                       fec_enabled=fec_enabled, startup_us=startup_us)


def main():
    parsed_path = sys.argv[1] if len(sys.argv) > 1 else \
        "doc/paper/experiments/exp4_dse/parsed/results.csv"
    out_dir = Path(FIG_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    with open(parsed_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row.get("config_id", "").startswith("e4_"):
                continue
            cfg = parse_config_id(row["config_id"])
            if not cfg:
                continue
            try:
                cfg['simTimeUs'] = float(row.get("simTimeUs", 0) or 0)
            except (ValueError, TypeError):
                cfg['simTimeUs'] = 0.0
            cfg['status'] = row.get("status", "unknown")
            cfg['algorithm_full'] = row.get("algorithm", "ring")
            results.append(cfg)

    completed = [r for r in results if r['status'] == 'complete' and r['simTimeUs'] > 0]
    print(f"Loaded {len(completed)} completed results")

    # Group by (algorithm, credits, ber, mem_bw)
    groups = defaultdict(list)
    for r in completed:
        key = (r['algorithm'], r['credits'], r['ber'], r['mem_bw'])
        groups[key].append(r['simTimeUs'])

    # Map abbreviated algo names from config_id
    algo_map = {'rin': 'ring', 'tre': 'tree'}

    design_points = []
    for key, times in groups.items():
        algo, cr, ber, mem_bw = key
        algo_full = algo_map.get(algo, algo)
        ns3_mean = np.mean(times)
        bw_pred = bw_only(4194304, 8, algo_full)
        fec_enabled = ber > 0  # Exp4 DSE runs always enable FEC when BER>0
        sur_pred = whitebox_predict(4194304, 8, algo_full, cr, ber, mem_bw,
                                    fec_enabled=fec_enabled)
        links = 18 if algo == 'tre' else 3
        cost = cr * links
        design_points.append({
            'algorithm': algo, 'credits': cr, 'ber': ber, 'mem_bw': mem_bw,
            'ns3_us': ns3_mean, 'sur_pred': sur_pred, 'bw_pred': bw_pred, 'cost': cost,
        })

    print(f"Design points: {len(design_points)}")

    # --- Compute accuracy ---
    ns3_vals = np.array([p['ns3_us'] for p in design_points])
    sur_vals = np.array([p['sur_pred'] for p in design_points])
    bw_vals = np.array([p['bw_pred'] for p in design_points])

    mape_sur = np.mean(np.abs(sur_vals - ns3_vals) / ns3_vals) * 100
    mape_bw = np.mean(np.abs(bw_vals - ns3_vals) / ns3_vals) * 100

    from scipy.stats import spearmanr
    rho_sur = spearmanr(ns3_vals, sur_vals)[0]

    bw_range = max(bw_vals) - min(bw_vals)
    ns3_range = max(ns3_vals) - min(ns3_vals)

    print(f"\n=== Accuracy ===")
    print(f"  White-box MAPE: {mape_sur:.1f}%")
    print(f"  BW-only MAPE: {mape_bw:.1f}%")
    print(f"  White-box Spearman ρ: {rho_sur:.3f}")
    print(f"  BW-only range: {bw_range:.1f}µs (ns-3 range: {ns3_range:.1f}µs)")
    print(f"  BW-only cannot differentiate designs (σ={np.std(bw_vals):.2f}µs)")

    # --- Figure 1: Main DSE figure ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (0,0): Credit depth effect — ring and tree, BER=0, mem=0
    ax = axes[0, 0]
    for algo, color, label in [('rin', 'steelblue', 'Ring'), ('tre', 'orange', 'Tree')]:
        pts = sorted([p for p in design_points if p['algorithm'] == algo and p['ber'] == 0 and p['mem_bw'] == 0],
                     key=lambda p: p['credits'])
        ax.plot([p['credits'] for p in pts], [p['ns3_us'] for p in pts], 'o-', color=color, linewidth=2, label=f'{label} (ns-3)')
        ax.plot([p['credits'] for p in pts], [p['sur_pred'] for p in pts], 's--', color=color, linewidth=1.5, alpha=0.7, label=f'{label} (white-box)')
    ax.axhline(y=39.5, color='gray', linestyle=':', linewidth=1, label='BW-only (both algos)')
    ax.set_xlabel('Credit Depth')
    ax.set_ylabel('Latency (µs)')
    ax.set_title('Credit Pressure Effect (BER=0, no contention)')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # (0,1): BER effect at different credit depths
    ax = axes[0, 1]
    for algo, color, label in [('rin', 'steelblue', 'Ring'), ('tre', 'orange', 'Tree')]:
        for cr, marker in [(8, 'o'), (32, 's'), (128, 'D')]:
            ber_pts = sorted([p for p in design_points if p['algorithm'] == algo and p['credits'] == cr and p['mem_bw'] == 0],
                            key=lambda p: p['ber'])
            ax.plot([p['ber'] for p in ber_pts], [p['ns3_us'] for p in ber_pts],
                    f'{marker}-', color=color, linewidth=1.5, label=f'{label} cr={cr}')
    ax.set_xlabel('BER')
    ax.set_ylabel('Latency (µs)')
    ax.set_title('BER Resilience Effect')
    ax.legend(fontsize=6)
    ax.grid(True, alpha=0.3)
    ax.set_xscale('symlog', linthresh=1e-9)

    # (1,0): Memory contention effect (tree only)
    ax = axes[1, 0]
    tree_pts = sorted([p for p in design_points if p['algorithm'] == 'tre' and p['ber'] == 0],
                     key=lambda p: (p['credits'], p['mem_bw']))
    for cr in [8, 16, 32, 64, 128]:
        mem0 = [p['ns3_us'] for p in tree_pts if p['credits'] == cr and p['mem_bw'] == 0]
        mem25 = [p['ns3_us'] for p in tree_pts if p['credits'] == cr and p['mem_bw'] == 25]
        if mem0 and mem25:
            delta = mem25[0] - mem0[0]
            pct = delta / mem0[0] * 100
            ax.bar(cr, delta, color='orange' if delta > 0 else 'green', alpha=0.7,
                   label=f'cr={cr}: {pct:+.1f}%' if cr in [8, 128] else None)
            ax.text(cr, delta, f'{pct:+.1f}%', ha='center', va='bottom' if delta > 0 else 'top', fontsize=8)
    ax.set_xlabel('Credit Depth')
    ax.set_ylabel('Latency Change from Memory Traffic (µs)')
    ax.set_title('Tree: Memory Contention Effect (mem=25GB/s, BER=0)')
    ax.grid(True, alpha=0.3)

    # (1,1): BW-only vs ns-3 scatter (the devastating picture)
    ax = axes[1, 1]
    for p in design_points:
        color = 'steelblue' if p['algorithm'] == 'rin' else 'orange'
        ax.scatter(p['ns3_us'], p['bw_pred'], c=color, alpha=0.6, s=30)
    ax.axhline(y=39.5, color='gray', linestyle=':', linewidth=1)
    ax.annotate('BW-only predicts same\nlatency for all 40 designs\n(range: 0µs)',
                xy=(250, 39.5), fontsize=9, ha='center', color='red',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow'))
    ax.annotate('Actual ns-3 range:\n67.6µs → 507.8µs\n(7.5x variation)',
                xy=(250, 300), fontsize=9, ha='center', color='steelblue',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue'))
    ax.set_xlabel('ns-3 Latency (µs)')
    ax.set_ylabel('BW-only Prediction (µs)')
    ax.set_title(f'BW-only Model Fails (MAPE={mape_bw:.0f}%)')
    ax.grid(True, alpha=0.3)

    fig.suptitle('Exp 4: DSE — White-box vs BW-only Model', fontsize=14)
    fig.savefig(f"{FIG_DIR}/exp4_dse_main.pdf", dpi=150, bbox_inches='tight')
    plt.close('all')
    print("Saved exp4_dse_main.pdf")

    # --- Figure 2: White-box vs ns-3 scatter ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    for p in design_points:
        color = 'steelblue' if p['algorithm'] == 'rin' else 'orange'
        ax.scatter(p['ns3_us'], p['sur_pred'], c=color, alpha=0.6, s=40)
    max_val = max(max(ns3_vals), max(sur_vals))
    ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, label='Perfect agreement')
    ax.set_xlabel('ns-3 Latency (µs)')
    ax.set_ylabel('White-box Prediction (µs)')
    ax.set_title(f'White-box vs ns-3 (MAPE={mape_sur:.1f}%, ρ={rho_sur:.3f})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    rel_errors = (sur_vals - ns3_vals) / ns3_vals * 100
    ax.hist(rel_errors, bins=20, color='steelblue', alpha=0.7, edgecolor='black')
    ax.axvline(x=0, color='red', linestyle='--', linewidth=1)
    ax.set_xlabel('Relative Error (%)')
    ax.set_ylabel('Count')
    ax.set_title('White-box Error Distribution')
    ax.grid(True, alpha=0.3)

    fig.savefig(f"{FIG_DIR}/exp4_surrogate_accuracy.pdf", dpi=150, bbox_inches='tight')
    plt.close('all')
    print("Saved exp4_surrogate_accuracy.pdf")

    # Write summary
    out_csv = Path(parsed_path).parent / "exp4_dse_summary.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            'algorithm', 'credits', 'ber', 'mem_bw',
            'ns3_us', 'sur_pred', 'bw_pred', 'cost'
        ])
        writer.writeheader()
        writer.writerows(design_points)

    metrics_path = Path(parsed_path).parent / "exp4_dse_metrics.csv"
    with open(metrics_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            'model', 'mape_pct', 'spearman_rho', 'range_us', 'std_us'
        ])
        writer.writeheader()
        writer.writerow({
            'model': 'BW-only',
            'mape_pct': round(mape_bw, 1),
            'spearman_rho': 'nan',
            'range_us': round(bw_range, 1),
            'std_us': round(np.std(bw_vals), 2),
        })
        writer.writerow({
            'model': 'White-box',
            'mape_pct': round(mape_sur, 1),
            'spearman_rho': round(rho_sur, 3),
            'range_us': round(max(sur_vals) - min(sur_vals), 1),
            'std_us': round(np.std(sur_vals), 2),
        })
        writer.writerow({
            'model': 'ns-3',
            'mape_pct': 0,
            'spearman_rho': 1.0,
            'range_us': round(ns3_range, 1),
            'std_us': round(np.std(ns3_vals), 2),
        })

    print(f"\nMetrics: {metrics_path}")
    print(f"Results: {out_csv}")


if __name__ == "__main__":
    main()
