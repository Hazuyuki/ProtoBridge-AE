#!/usr/bin/env python3
"""Analyze Exp 2.3 Non-Additivity Test results.

Compares coupled latency vs additive prediction:
  L_additive = L_base + delta_reliability + delta_credit + delta_contention

Generates:
- Bar chart comparing additive vs coupled latency
- Non-additivity ratio for each combined config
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
    """Parse config_id: e23_<topo>_<name>_sz<bytes>_cr<cr>_mem<mem>_ber<ber>_r<seed>"""
    m = re.match(r'e23_(tre|nvl)_([\w+-]+)_sz(\d+)_cr(\d+)_mem(\d+)_ber([\d.e-]+)_r(\d+)', cid)
    if not m:
        return None
    return {
        'topology': m.group(1),
        'name': m.group(2),
        'data_size': int(m.group(3)),
        'credits': int(m.group(4)),
        'mem_bw': int(m.group(5)),
        'ber': float(m.group(6)),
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

    # Group by (topology, name, data_size) across seeds
    groups = defaultdict(list)
    for r in results:
        key = (r['topology'], r['name'], r['data_size'])
        groups[key].append(r)

    # Compute P50 per group
    p50s = {}
    for key, runs in groups.items():
        topo, name, sz = key
        completed = [r['simTimeUs'] for r in runs
                     if r['status'] == 'complete' and r['simTimeUs'] > 0]
        if completed:
            completed.sort()
            p50s[key] = completed[len(completed) // 2]
        else:
            p50s[key] = None

    # Compute non-additivity (tree topology)
    for sz in [4194304, 268435456]:
        L_base = p50s.get(('tre', 'base', sz))
        L_rel = p50s.get(('tre', 'reliability', sz))
        L_cr = p50s.get(('tre', 'credit', sz))
        L_cont = p50s.get(('tre', 'contention', sz))

        if L_base is None:
            print(f"  4MB: No baseline, skipping")
            continue

        delta_rel = (L_rel - L_base) if L_rel else 0
        delta_cr = (L_cr - L_base) if L_cr else 0
        delta_cont = (L_cont - L_base) if L_cont else 0

        print(f"\n=== {sz/1024**2:.0f}MB Non-Additivity ===")
        print(f"  Base: {L_base:.1f}µs")
        print(f"  delta_rel: {delta_rel:.1f}µs, delta_cr: {delta_cr:.1f}µs, delta_cont: {delta_cont:.1f}µs")

        for combined_name, expected_sum_factors in [
            ("rel+credit", [delta_rel, delta_cr]),
            ("cr+cont", [delta_cr, delta_cont]),
            ("rel+cont", [delta_rel, delta_cont]),
            ("all", [delta_rel, delta_cr, delta_cont]),
        ]:
            L_coupled = p50s.get(('tre', combined_name, sz))
            if L_coupled:
                L_additive = L_base + sum(expected_sum_factors)
                non_add_ratio = L_coupled / L_additive if L_additive > 0 else None
                print(f"  {combined_name}: L_coupled={L_coupled:.1f}µs, "
                      f"L_additive={L_additive:.1f}µs, "
                      f"ratio={non_add_ratio:.2f}x")

    # --- Figure: Coupled vs Additive ---
    for sz in [4194304, 268435456]:
        sz_label = f"{sz/1024**2:.0f}MB"
        L_base = p50s.get(('tre', 'base', sz))
        if L_base is None:
            continue

        delta_rel = (p50s.get(('tre', 'reliability', sz)) or 0) - L_base
        delta_cr = (p50s.get(('tre', 'credit', sz)) or 0) - L_base
        delta_cont = (p50s.get(('tre', 'contention', sz)) or 0) - L_base

        names = ['Base', 'Rel only', 'Credit only', 'Contention only',
                 'Rel+Credit', 'Credit+Cont', 'Rel+Cont', 'All combined']

        # Coupled values
        coupled = [
            L_base,
            p50s.get(('tre', 'reliability', sz)),
            p50s.get(('tre', 'credit', sz)),
            p50s.get(('tre', 'contention', sz)),
            p50s.get(('tre', 'rel+credit', sz)),
            p50s.get(('tre', 'cr+cont', sz)),
            p50s.get(('tre', 'rel+cont', sz)),
            p50s.get(('tre', 'all', sz)),
        ]

        # Additive predictions
        additive = [
            L_base,
            L_base + delta_rel,
            L_base + delta_cr,
            L_base + delta_cont,
            L_base + delta_rel + delta_cr,
            L_base + delta_cr + delta_cont,
            L_base + delta_rel + delta_cont,
            L_base + delta_rel + delta_cr + delta_cont,
        ]

        # Filter out None values
        valid_idx = [i for i in range(len(names))
                     if coupled[i] is not None and additive[i] is not None]
        if not valid_idx:
            continue

        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(valid_idx))
        width = 0.35

        bars_coupled = ax.bar(x - width/2,
                              [coupled[i] for i in valid_idx],
                              width, label='Coupled (ns-3)', color='steelblue')
        bars_additive = ax.bar(x + width/2,
                               [additive[i] for i in valid_idx],
                               width, label='Additive prediction', color='orange')

        ax.set_xticks(x)
        ax.set_xticklabels([names[i] for i in valid_idx], fontsize=8)
        ax.set_ylabel('P50 Latency (µs)')
        ax.set_title(f'Exp 2.3: Coupled vs Additive Prediction ({sz_label} AllReduce)')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        # Annotate non-additivity ratio
        for i, idx in enumerate(valid_idx):
            if coupled[idx] and additive[idx] and additive[idx] > 0:
                ratio = coupled[idx] / additive[idx]
                ax.annotate(f'{ratio:.2f}x',
                            xy=(x[i], max(coupled[idx], additive[idx])),
                            ha='center', va='bottom', fontsize=7, color='red')

        fig.savefig(f"{FIG_DIR}/exp2_3_coupled_vs_additive_{sz_label}.pdf",
                    dpi=150, bbox_inches='tight')
        plt.close('all')
        print(f"Saved exp2_3_coupled_vs_additive_{sz_label}.pdf")

    # Write summary CSV
    out_csv = Path(parsed_path).parent / "exp2_3_summary.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            'topology', 'name', 'data_size', 'p50_us',
        ])
        writer.writeheader()
        for key in sorted(p50s.keys()):
            topo, name, sz = key
            writer.writerow({
                'topology': topo,
                'name': name,
                'data_size': sz,
                'p50_us': p50s[key] or '',
            })
    print(f"Summary: {out_csv}")


if __name__ == "__main__":
    main()
