#!/usr/bin/env python3
"""Analyze Exp 2.4: Fabric-State Latency Breakdown.

Derives where latency comes from in representative coupled cases by
decomposing the total latency into components using deltas from Exp 2.1-2.3:

Breakdown categories:
- Protocol startup: baseline startup delay
- Serialization: wire transfer time (baseline transfer)
- Credit/backpressure: delta between low credits and high credits at BER=0
- Retry/recovery: delta between BER>0 and BER=0 with same credits
- Memory contention: delta between with/without memory traffic
- Coupling amplification: actual combined - sum of individual deltas

Representative cases:
1. BER/retry dominated (BER=1e-8, FEC+GBN, cr=128, no contention)
2. Credit/backpressure dominated (BER=0, cr=8, no contention)
3. Mixed-traffic dominated (BER=0, cr=128, memBW=100)
4. Combined coupled (BER=1e-8, FEC+GBN, cr=8, memBW=50)
5. BW-only accurate case (BER=0, cr=128, no contention)
6. Additive failure case (BER=1e-8, FEC+GBN, cr=8, memBW=50)
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp2_fabric_state/figures"


def main():
    # Load Exp 2.1 summary
    e21_path = "doc/paper/experiments/exp2_fabric_state/parsed/exp2_1_summary.csv"
    e22_path = "doc/paper/experiments/exp2_fabric_state/parsed/exp2_2_summary.csv"
    e23_path = "doc/paper/experiments/exp2_fabric_state/parsed/exp2_3_summary.csv"
    out_dir = Path(FIG_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load summaries
    e21_rows = []
    with open(e21_path) as f:
        e21_rows = list(csv.DictReader(f))

    e22_rows = []
    with open(e22_path) as f:
        e22_rows = list(csv.DictReader(f))

    e23_rows = []
    with open(e23_path) as f:
        e23_rows = list(csv.DictReader(f))

    # Helper: get P50 from Exp 2.1 summary
    def get_e21(sz, ber, fec, llr, cr):
        for r in e21_rows:
            if r['data_size'] == str(sz) and float(r['ber']) == ber \
               and r['fec'] == str(fec) and r['llr'] == str(llr) \
               and r['credits'] == str(cr) and r['p50_us']:
                return float(r['p50_us'])
        return None

    # Helper: get P50 from Exp 2.2 summary (tree topology)
    def get_e22(sz, mem_bw, cw, mw, pw, cr, ber):
        for r in e22_rows:
            if r.get('topology') == 'tre' \
               and r['data_size'] == str(sz) and r['mem_bw'] == str(mem_bw) \
               and float(r['cw']) == cw and float(r['mw']) == mw and float(r['pw']) == pw \
               and r['credits'] == str(cr) and float(r['ber']) == ber and r['p50_us']:
                return float(r['p50_us'])
        return None

    # Helper: get P50 from Exp 2.3 summary (tree topology)
    def get_e23(name, sz):
        for r in e23_rows:
            if r.get('topology') == 'tre' \
               and r['name'] == name and r['data_size'] == str(sz) and r['p50_us']:
                return float(r['p50_us'])
        return None

    # 4MB breakdown
    sz = 4194304
    baseline = get_e21(sz, 0.0, 0, 0, 128)  # BER=0, cr=128
    if not baseline:
        print("No baseline found, skipping")
        return

    # Compute deltas
    delta_startup = 15.0  # Known: LL startup = 15µs
    delta_transfer = baseline - delta_startup  # Transfer time at cr=128
    delta_credit = (get_e21(sz, 0.0, 0, 0, 8) or 0) - baseline  # cr=8 vs cr=128
    delta_reliability = (get_e21(sz, 1e-8, 1, 1, 128) or 0) - baseline  # BER=1e-8 FEC+GBN vs BER=0
    delta_contention_50 = (get_e22(sz, 50, 0.5, 0.5, 0.0, 128, 0.0) or 0) - baseline
    delta_contention_100 = (get_e22(sz, 100, 0.5, 0.5, 0.0, 128, 0.0) or 0) - baseline

    # Get combined cases from Exp 2.3
    coupled_credit = get_e23('credit', sz) or 0
    coupled_rel_credit = get_e23('rel+credit', sz) or 0
    coupled_credit_cont = get_e23('cr+cont', sz) or 0
    coupled_all = get_e23('all', sz) or 0

    print(f"\n=== 4MB Latency Breakdown ===")
    print(f"  Baseline (BER=0, cr=128): {baseline:.1f}µs")
    print(f"  Startup: {delta_startup:.1f}µs ({delta_startup/baseline*100:.1f}%)")
    print(f"  Transfer: {delta_transfer:.1f}µs ({delta_transfer/baseline*100:.1f}%)")
    print(f"  delta_credit (cr=8→128): {delta_credit:.1f}µs")
    print(f"  delta_reliability (BER=1e-8 FEC+GBN): {delta_reliability:.1f}µs")
    print(f"  delta_contention_50: {delta_contention_50:.1f}µs")
    print(f"  delta_contention_100: {delta_contention_100:.1f}µs")

    # --- Figure: Stacked breakdown for 6 representative cases ---
    cases = [
        ("BW-only accurate", baseline, delta_startup, delta_transfer, 0, 0, 0),
        ("Credit pressure", coupled_credit, delta_startup, delta_transfer, delta_credit, 0, 0),
        ("Reliability", get_e23('reliability', sz) or 0, delta_startup, delta_transfer, 0, delta_reliability, 0),
        ("Contention", get_e23('contention', sz) or 0, delta_startup, delta_transfer, 0, 0, delta_contention_50),
        ("Credit+Contention", coupled_credit_cont, delta_startup, delta_transfer, delta_credit, 0, delta_contention_50),
        ("All combined", coupled_all, delta_startup, delta_transfer, delta_credit, delta_reliability, delta_contention_50),
    ]

    # Compute coupling amplification (excess beyond additive)
    additive_preds = [c[1] + c[4] + c[5] + c[6] for c in cases]  # baseline + individual deltas
    actual_vals = [c[1] for c in cases]
    coupling_amplification = [max(0, a - p) for a, p in zip(actual_vals, additive_preds)]

    fig, ax = plt.subplots(figsize=(12, 6))
    case_names = [c[0] for c in cases]

    # Stack bars: startup, transfer, credit, reliability, contention, coupling amplification
    startup_vals = [c[2] for c in cases]
    transfer_vals = [c[3] for c in cases]
    credit_vals = [abs(c[4]) for c in cases]  # credit pressure is positive delta
    reliability_vals = [abs(c[5]) for c in cases]
    contention_vals = [abs(c[6]) for c in cases]
    coupling_vals = coupling_amplification

    bottoms = np.zeros(len(cases))
    categories = [
        ('Startup', startup_vals, 'steelblue'),
        ('Transfer', transfer_vals, 'lightblue'),
        ('Credit pressure', credit_vals, 'orange'),
        ('Reliability overhead', reliability_vals, 'red'),
        ('Contention', contention_vals, 'purple'),
        ('Coupling amplification', coupling_vals, 'darkred'),
    ]

    for cat_name, vals, color in categories:
        ax.bar(range(len(cases)), vals, bottom=bottoms, label=cat_name, color=color)
        bottoms += vals

    ax.set_xticks(range(len(cases)))
    ax.set_xticklabels(case_names, fontsize=9)
    ax.set_ylabel('Latency contribution (µs)')
    ax.set_title('Exp 2.4: Latency Breakdown (4MB AllReduce)')
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

    # Annotate total latency
    for i, total in enumerate(actual_vals):
        ax.text(i, total + 10, f'{total:.1f}µs', ha='center', va='bottom', fontsize=8)

    fig.savefig(f"{FIG_DIR}/exp2_4_breakdown_stacked.pdf", dpi=150, bbox_inches='tight')
    plt.close('all')
    print("Saved exp2_4_breakdown_stacked.pdf")

    # Write breakdown CSV
    out_csv = Path("doc/paper/experiments/exp2_fabric_state/parsed/exp2_4_breakdown.csv")
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            'case', 'total_us', 'startup_us', 'transfer_us',
            'credit_pressure_us', 'reliability_us', 'contention_us',
            'coupling_amplification_us', 'additive_prediction_us'
        ])
        writer.writeheader()
        for i, c in enumerate(cases):
            writer.writerow({
                'case': c[0],
                'total_us': actual_vals[i],
                'startup_us': c[2],
                'transfer_us': c[3],
                'credit_pressure_us': abs(c[4]),
                'reliability_us': abs(c[5]),
                'contention_us': abs(c[6]),
                'coupling_amplification_us': coupling_amplification[i],
                'additive_prediction_us': additive_preds[i],
            })
    print(f"Breakdown: {out_csv}")


if __name__ == "__main__":
    main()
