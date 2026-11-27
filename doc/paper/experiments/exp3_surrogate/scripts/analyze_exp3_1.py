#!/usr/bin/env python3
"""Analyze Exp 3.1 Surrogate Dataset: evaluate white-box surrogate model.

Steps:
1. Parse ns-3 results into structured dataset
2. Evaluate white-box surrogate on full dataset
3. Compare vs BW-only and phase-aware baselines
4. Generate comparison figures
"""

import csv
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]

sys.path.insert(0, str(REPO_ROOT / 'doc/paper/experiments'))
from whitebox_surrogate import (make_h200_ring_surrogate,
                                make_h200_tree_surrogate,
                                make_h200_nvls_surrogate)

FIG_DIR = str(REPO_ROOT / 'doc/paper/experiments/exp3_surrogate/figures')

ALGO_MAP = {'rin': 'ring', 'tre': 'tree', 'nvl': 'nvls'}


def parse_config_id(cid):
    """Parse config_id: e3_n<gpu>_<algo>_s<size>_ber<ber>_fec<fec>_llr<llr>_cr<cr>_r<seed>"""
    m = re.match(r'e3_n(\d+)_(\w+)_s(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)_r(\d+)', cid)
    if not m:
        return None
    algo_abbr = m.group(2)
    return {
        'num_gpus': int(m.group(1)),
        'algorithm': algo_abbr,
        'algorithm_full': ALGO_MAP.get(algo_abbr, algo_abbr),
        'data_size': int(m.group(3)),
        'ber': float(m.group(4)),
        'fec': int(m.group(5)),
        'llr': int(m.group(6)),
        'credits': int(m.group(7)),
        'seed': int(m.group(8)),
    }


def bw_only_predict(data_size, num_gpus, algorithm, bw_gbps=850):
    if algorithm in ("rin", "ring"):
        bw_gbps = 170  # ring calibrated per-lane rate
    bw_bytes_per_us = bw_gbps / 8 * 1000
    if algorithm in ("rin", "ring"):
        steps = 2 * (num_gpus - 1)
        per_step = data_size * (num_gpus - 1) / num_gpus / steps
        return steps * per_step / bw_bytes_per_us
    elif algorithm in ("nvl", "nvls"):
        return 2 * (data_size / num_gpus) / bw_bytes_per_us
    else:
        return data_size / bw_bytes_per_us


def phase_aware_predict(data_size, num_gpus, algorithm, startup_us, bw_gbps=850):
    if algorithm in ("rin", "ring"):
        bw_gbps = 170
    bw_bytes_per_us = bw_gbps / 8 * 1000
    if algorithm in ("rin", "ring"):
        steps = 2 * (num_gpus - 1)
        per_step = data_size * (num_gpus - 1) / num_gpus / steps
        transfer = steps * per_step / bw_bytes_per_us
    elif algorithm in ("nvl", "nvls"):
        transfer = 2 * (data_size / num_gpus) / bw_bytes_per_us
    else:
        transfer = data_size / bw_bytes_per_us
    return startup_us + transfer


def main():
    parsed_path = sys.argv[1] if len(sys.argv) > 1 else \
        "doc/paper/experiments/exp3_surrogate/parsed/results.csv"
    out_dir = Path(FIG_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    ring_sur = make_h200_ring_surrogate()
    tree_sur = make_h200_tree_surrogate()
    nvls_sur = make_h200_nvls_surrogate()

    # Load results
    results = []
    with open(parsed_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row.get("config_id", "").startswith("e3_"):
                continue
            cfg = parse_config_id(row["config_id"])
            if not cfg:
                continue
            sim_time = float(row.get("simTimeUs", 0)) if row.get("simTimeUs") else 0
            status = row.get("status", "unknown")
            cfg['simTimeUs'] = sim_time
            cfg['status'] = status
            cfg['collective'] = row.get("collective", "allreduce")
            # Extract startup delay from parsed CSV (startupLLNs column)
            startup_ns_str = row.get("startupLLNs", "15000")
            startup_ns = float(startup_ns_str) if startup_ns_str else 15000.0
            cfg['startup_us'] = startup_ns / 1000.0
            results.append(cfg)

    print(f"Loaded {len(results)} Exp 3.1 results")
    completed = [r for r in results if r['status'] == 'complete' and r['simTimeUs'] > 0]
    print(f"  Completed: {len(completed)}")

    if not completed:
        print("No completed results yet. Exiting.")
        return

    # --- Evaluate all models ---
    eval_results = []
    for r in completed:
        sz = r['data_size']
        ngpus = r['num_gpus']
        algo_abbr = r['algorithm']
        algo_full = r['algorithm_full']
        ber = r['ber']
        fec = r['fec']
        llr = r['llr']
        credits = r['credits']
        ns3_us = r['simTimeUs']

        # BW-only prediction
        bw_pred = bw_only_predict(sz, ngpus, algo_abbr)

        # Phase-aware prediction
        pa_pred = phase_aware_predict(sz, ngpus, algo_abbr, 15.0)

        # White-box surrogate prediction
        if algo_full == 'ring':
            sur = ring_sur
        elif algo_full == 'nvls':
            sur = nvls_sur
        else:
            sur = tree_sur
        fec_enabled = fec > 0
        startup_us = r.get('startup_us', 15.0)
        sur_pred = sur.predict(sz, ngpus, algo_full, credits, ber=ber,
                               fec_enabled=fec_enabled, startup_us=startup_us)

        # Compute errors
        bw_err = abs(bw_pred - ns3_us) / ns3_us * 100 if ns3_us > 0 else None
        pa_err = abs(pa_pred - ns3_us) / ns3_us * 100 if ns3_us > 0 else None
        sur_err = abs(sur_pred - ns3_us) / ns3_us * 100 if ns3_us > 0 else None

        eval_results.append({
            'data_size': sz, 'num_gpus': ngpus, 'algorithm': algo_full,
            'ber': ber, 'fec': fec, 'llr': llr, 'credits': credits,
            'ns3_us': ns3_us,
            'bw_pred': bw_pred, 'bw_err': bw_err,
            'pa_pred': pa_pred, 'pa_err': pa_err,
            'sur_pred': sur_pred, 'sur_err': sur_err,
        })

    # Compute MAPE per model
    bw_errs = [r['bw_err'] for r in eval_results if r['bw_err'] is not None and r['bw_err'] < 1000]
    pa_errs = [r['pa_err'] for r in eval_results if r['pa_err'] is not None and r['pa_err'] < 1000]
    sur_errs = [r['sur_err'] for r in eval_results if r['sur_err'] is not None and r['sur_err'] < 1000]

    bw_mape = sum(bw_errs) / len(bw_errs) if bw_errs else float('inf')
    pa_mape = sum(pa_errs) / len(pa_errs) if pa_errs else float('inf')
    sur_mape = sum(sur_errs) / len(sur_errs) if sur_errs else float('inf')

    print(f"\n=== Model Comparison ===")
    print(f"  BW-only MAPE:     {bw_mape:.1f}%  (n={len(bw_errs)})")
    print(f"  Phase-aware MAPE: {pa_mape:.1f}%  (n={len(pa_errs)})")
    print(f"  White-box MAPE:   {sur_mape:.1f}%  (n={len(sur_errs)})")

    # Per-category breakdown
    for cat_name, cat_filter in [
        ("BER=0 baseline", lambda r: r['ber'] == 0),
        ("FEC+retry", lambda r: r['fec'] > 0 and r['llr'] > 0),
        ("FEC-only", lambda r: r['fec'] > 0 and r['llr'] == 0),
        ("Retry-only", lambda r: r['fec'] == 0 and r['llr'] > 0),
    ]:
        cat = [r for r in eval_results if cat_filter(r) and r['sur_err'] is not None and r['sur_err'] < 1000]
        if not cat:
            continue
        cat_sur = sum(r['sur_err'] for r in cat) / len(cat)
        cat_bw = sum(r['bw_err'] for r in cat if r['bw_err'] is not None and r['bw_err'] < 1000) / max(1, len([r for r in cat if r['bw_err'] is not None and r['bw_err'] < 1000]))
        print(f"  {cat_name}: White-box={cat_sur:.1f}%, BW-only={cat_bw:.1f}% (n={len(cat)})")

    # --- Figure 1: Prediction vs ns-3 scatter ---
    fig, ax = plt.subplots(figsize=(7, 7))
    valid = [r for r in eval_results if r['sur_pred'] is not None and r['sur_err'] is not None and r['sur_err'] < 500]
    if valid:
        ns3_vals = [r['ns3_us'] for r in valid]
        sur_vals = [r['sur_pred'] for r in valid]

        colors = []
        for r in valid:
            if r['ber'] == 0:
                colors.append('blue')
            elif r['fec'] > 0:
                colors.append('green')
            elif r['llr'] > 0:
                colors.append('red')
            else:
                colors.append('gray')

        ax.scatter(ns3_vals, sur_vals, c=colors, alpha=0.5, s=10)
        max_val = max(max(ns3_vals), max(sur_vals))
        ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.5, label='Perfect')
        ax.plot([0, max_val], [0, max_val * 1.1], 'r--', alpha=0.3, label='+10%')
        ax.plot([0, max_val], [0, max_val * 0.9], 'r--', alpha=0.3, label='-10%')
        ax.set_xlabel('ns-3 Latency (µs)')
        ax.set_ylabel('White-box Prediction (µs)')
        ax.set_title('Exp 3: White-box Prediction vs ns-3')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.savefig(f"{FIG_DIR}/exp3_pred_vs_sim.pdf", dpi=150, bbox_inches='tight')
        plt.close('all')
        print("Saved exp3_pred_vs_sim.pdf")

    # --- Figure 2: MAPE bar chart ---
    fig, ax = plt.subplots(figsize=(6, 4))
    models = ['BW-only', 'Phase-aware', 'White-box']
    mapes = [bw_mape, pa_mape, sur_mape]
    bars = ax.bar(models, mapes, color=['gray', 'orange', 'green'])
    ax.set_ylabel('MAPE (%)')
    ax.set_title('Exp 3: Model Accuracy Comparison')
    for bar, mape in zip(bars, mapes):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{mape:.1f}%', ha='center', va='bottom', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    fig.savefig(f"{FIG_DIR}/exp3_model_comparison.pdf", dpi=150, bbox_inches='tight')
    plt.close('all')
    print("Saved exp3_model_comparison.pdf")

    # Save evaluation results
    out_csv = Path(parsed_path).parent / "exp3_1_surrogate_eval.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            'data_size', 'num_gpus', 'algorithm', 'ber', 'fec', 'llr', 'credits',
            'ns3_us', 'bw_pred', 'bw_err', 'pa_pred', 'pa_err',
            'sur_pred', 'sur_err'
        ])
        writer.writeheader()
        writer.writerows(eval_results)
    print(f"Evaluation: {out_csv}")

    print(f"\nFigures: {FIG_DIR}/")


if __name__ == "__main__":
    main()
