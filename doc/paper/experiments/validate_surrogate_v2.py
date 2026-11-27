#!/usr/bin/env python3
"""Validate theory-derived v2 surrogate against ns-3 data and compare to v1.

Loads exp3_surrogate/parsed/results.csv (1898 complete runs across 5 sizes,
3 algorithms, 2 GPU counts, 2 credit levels, 5 BER levels, FEC on/off, LLR on/off).

Compares:
  - v1: empirical whitebox_surrogate.py (12 calibrated params, 5 magic numbers)
  - v2: theory-derived whitebox_surrogate_v2.py (all params from physics)

Reports per-factor MAPE breakdown and overall accuracy.
"""

import csv
import re
import sys
import math
import os
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from whitebox_surrogate import (
    make_h200_ring_surrogate as v1_ring,
    make_h200_tree_surrogate as v1_tree,
    make_h200_nvls_surrogate as v1_nvls,
)
from whitebox_surrogate_v2 import (
    make_h200_ring_theory as v2_ring,
    make_h200_tree_theory as v2_tree,
    make_h200_nvls_theory as v2_nvls,
)


ALGO_MAP = {'rin': 'ring', 'tre': 'tree', 'nvl': 'nvls'}


def load_exp3():
    rows = []
    with open('exp3_surrogate/parsed/results.csv') as f:
        for r in csv.DictReader(f):
            if r['status'] != 'complete':
                continue
            m = re.match(r'e3_n(\d+)_(\w+?)_s(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)',
                         r['config_id'])
            if not m:
                continue
            rows.append({
                'n': int(m.group(1)),
                'algo': ALGO_MAP[m.group(2)],
                'size': int(m.group(3)),
                'ber': float(m.group(4)),
                'fec': int(m.group(5)),
                'llr': int(m.group(6)),
                'cr': int(m.group(7)),
                'sim': float(r['simTimeUs']),
            })
    return rows


def mape(pred, actual):
    return abs(pred - actual) / max(actual, 1.0) * 100


def run_validation():
    rows = load_exp3()
    print(f"Loaded {len(rows)} complete runs from exp3\n")

    v1_models = {'ring': v1_ring(), 'tree': v1_tree(), 'nvls': v1_nvls()}
    v2_models = {'ring': v2_ring(), 'tree': v2_tree(), 'nvls': v2_nvls()}

    # Per-config-group analysis
    results = []
    for r in rows:
        algo = r['algo']
        v1m = v1_models[algo]
        v2m = v2_models[algo]

        # v1 prediction (v1 doesn't have llr_enabled param)
        try:
            p1 = v1m.predict(r['size'], r['n'], algo, r['cr'],
                             ber=r['ber'], fec_enabled=bool(r['fec']))
        except Exception as e:
            p1 = float('nan')

        # v2 prediction (v2 requires llr_enabled)
        try:
            p2 = v2m.predict(r['size'], r['n'], algo, r['cr'],
                             ber=r['ber'], fec_enabled=bool(r['fec']),
                             llr_enabled=bool(r['llr']))
        except Exception as e:
            p2 = float('nan')

        results.append({
            **r,
            'v1_pred': p1,
            'v2_pred': p2,
            'v1_mape': mape(p1, r['sim']) if not math.isnan(p1) else float('nan'),
            'v2_mape': mape(p2, r['sim']) if not math.isnan(p2) else float('nan'),
        })

    # Overall MAPE
    v1_maps = [x['v1_mape'] for x in results if not math.isnan(x['v1_mape'])]
    v2_maps = [x['v2_mape'] for x in results if not math.isnan(x['v2_mape'])]
    v1_avg = sum(v1_maps) / len(v1_maps) if v1_maps else float('nan')
    v2_avg = sum(v2_maps) / len(v2_maps) if v2_maps else float('nan')

    print("=" * 70)
    print(f"OVERALL MAPE (all {len(results)} runs):")
    print(f"  v1 (empirical, 12 calib params):     {v1_avg:.1f}%")
    print(f"  v2 (theory-derived, 0 calib params): {v2_avg:.1f}%")
    print(f"  Improvement: {v1_avg - v2_avg:+.1f} pp")
    print("=" * 70)

    # Per-algorithm breakdown
    for algo in ['ring', 'tree', 'nvls']:
        sub = [x for x in results if x['algo'] == algo]
        v1s = [x['v1_mape'] for x in sub if not math.isnan(x['v1_mape'])]
        v2s = [x['v2_mape'] for x in sub if not math.isnan(x['v2_mape'])]
        print(f"\n  {algo.upper()} ({len(sub)} runs):")
        print(f"    v1: {sum(v1s)/len(v1s):.1f}%   v2: {sum(v2s)/len(v2s):.1f}%"
              f"   delta: {sum(v1s)/len(v1s) - sum(v2s)/len(v2s):+.1f} pp")

    # Per-size breakdown
    print("\n  Per data size:")
    for size in sorted(set(r['size'] for r in results)):
        sub = [x for x in results if x['size'] == size]
        v1s = [x['v1_mape'] for x in sub if not math.isnan(x['v1_mape'])]
        v2s = [x['v2_mape'] for x in sub if not math.isnan(x['v2_mape'])]
        print(f"    {size:>12d} B: v1={sum(v1s)/len(v1s):5.1f}%  v2={sum(v2s)/len(v2s):5.1f}%"
              f"  ({len(sub)} runs)")

    # Per-BER breakdown (most important for theory validation)
    print("\n  Per BER level (key for GBN/FEC theory validation):")
    for ber in sorted(set(r['ber'] for r in results)):
        sub = [x for x in results if x['ber'] == ber]
        v1s = [x['v1_mape'] for x in sub if not math.isnan(x['v1_mape'])]
        v2s = [x['v2_mape'] for x in sub if not math.isnan(x['v2_mape'])]
        print(f"    ber={ber:<10g}: v1={sum(v1s)/len(v1s):5.1f}%  v2={sum(v2s)/len(v2s):5.1f}%"
              f"  ({len(sub)} runs)")

    # Per-credit breakdown
    print("\n  Per credit level (key for BDP theory validation):")
    for cr in sorted(set(r['cr'] for r in results)):
        sub = [x for x in results if x['cr'] == cr]
        v1s = [x['v1_mape'] for x in sub if not math.isnan(x['v1_mape'])]
        v2s = [x['v2_mape'] for x in sub if not math.isnan(x['v2_mape'])]
        print(f"    cr={cr:<4d}: v1={sum(v1s)/len(v1s):5.1f}%  v2={sum(v2s)/len(v2s):5.1f}%"
              f"  ({len(sub)} runs)")

    # Sample predictions for spot-checking
    print("\n  Sample predictions (first 5 per algo):")
    for algo in ['ring', 'tree', 'nvls']:
        sub = [x for x in results if x['algo'] == algo][:5]
        print(f"\n    {algo.upper()}:")
        for x in sub:
            print(f"      size={x['size']:>12d} cr={x['cr']:>3d} ber={x['ber']:<10g}"
                  f" fec={x['fec']} llr={x['llr']}  sim={x['sim']:8.2f}"
                  f"  v1={x['v1_pred']:8.2f}({x['v1_mape']:.0f}%)"
                  f"  v2={x['v2_pred']:8.2f}({x['v2_mape']:.0f}%)")

    return results, v1_avg, v2_avg


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    run_validation()
