#!/usr/bin/env python3
"""Export the COMPLETE plot-ready data for the paper's surrogate panels
(a)(b)(c) on the rerun dataset, following the paper's plot_paper_panels.py
style, plus the extra panels the current evaluation provides.

Outputs (parsed_rerun/plotdata_*.csv):
  plotdata_panel_a.csv     — MAPE + ranking (global & within-group) per model
  plotdata_panel_b.csv     — leave-group-out MAPE, ALL 5 models x 8 splits
  plotdata_panel_c.csv     — zero-regret budget curve data (budget vs
                              guaranteed/expected regret-free rate) + summary
  plotdata_scatter.csv     — per-config surrogate vs ns-3 (for scatter panel)
  plotdata_by_size.csv     — MAPE by data size per algorithm (bar panel)
  plotdata_ranking_curves.csv — ranking accuracy vs data size per model
All numbers computed from parsed_rerun/ with the unified v2 surrogate
(calculated-only) and the leak-free group-level protocol.
"""
import csv, math, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import argparse
from paper_plot_inputs import load_configs

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input", type=Path, help="directory with allreduce.csv and alltoall.csv")
parser.add_argument("--output", type=Path)
args = parser.parse_args()
legacy = Path(__file__).resolve().parents[1] / "parsed_rerun"
OUT = args.output or legacy
OUT.mkdir(parents=True, exist_ok=True)
ar = args.input / "allreduce.csv" if args.input else legacy / "results.csv"
a2a = args.input / "alltoall.csv" if args.input else legacy / "e3_a2a_cnd_runs.csv"

from surrogate_evaluation import budget_at_fraction, feats, fit_predict, gkey, make_tasks, paper_holdout_indices, rank_global, rank_within


configs = load_configs(ar, a2a)
X = np.array([feats(c) for c in configs], dtype=float)
y = np.array([c['actual_us'] for c in configs])


# ---------- Panel (a): group-level leak-free 80/20 ----------
tr_idx, te_idx = paper_holdout_indices(configs)
te_configs = [configs[i] for i in te_idx]
te_gk_full = [gkey(c) for c in te_configs]
te_gk_plot = [(c['collective'], c['algo'], c['num_gpus'], c['data_size'], c['ber'])
              for c in te_configs]

ML_NAMES = ['Random forest', 'XGBoost', 'MLP']
PLOT_NAMES = {'Surrogate': 'Surrogate', 'Latency-bandwidth': 'Lat.-BW',
              'Random forest': 'RF', 'XGBoost': 'XGBoost', 'MLP': 'MLP'}

panel_a_rows = []
preds_a = {}
# trivial baseline
pv = [c['data_size'] for c in te_configs]
av = [c['actual_us'] for c in te_configs]
gra, gp_, gc = rank_global(pv, av)
wra, wp_, wc, wt = rank_within(pv, av, te_gk_plot)
panel_a_rows.append(['Trivial (data size)', 'n/a', f'{gra:.2f}', gp_, gc,
                     'n/a', wp_, wc, wt])
for name, col in [('Surrogate', 'surrogate_us'), ('Latency-bandwidth', 'lbw_us')]:
    pv = [c[col] for c in te_configs]
    preds_a[name] = pv
    m = float(np.mean(np.abs(np.array(pv) - np.array(av)) / np.array(av) * 100))
    gra, gp_, gc = rank_global(pv, av)
    wra, wp_, wc, wt = rank_within(pv, av, te_gk_plot)
    panel_a_rows.append([PLOT_NAMES[name], f'{m:.2f}', f'{gra:.2f}', gp_, gc,
                         (f'{wra:.2f}' if np.isfinite(wra) else 'n/a'), wp_, wc, wt])
for name in ML_NAMES:
    pv = list(fit_predict(name, X, y, tr_idx, te_idx))
    preds_a[name] = pv
    m = float(np.mean(np.abs(np.array(pv) - np.array(av)) / np.array(av) * 100))
    gra, gp_, gc = rank_global(pv, av)
    wra, wp_, wc, wt = rank_within(pv, av, te_gk_plot)
    panel_a_rows.append([PLOT_NAMES[name], f'{m:.2f}', f'{gra:.2f}', gp_, gc,
                         (f'{wra:.2f}' if np.isfinite(wra) else 'n/a'), wp_, wc, wt])

with open(OUT / 'plotdata_panel_a.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['model', 'mape_pct', 'rank_global_pct', 'pairs_global', 'correct_global',
                'rank_within_group_pct', 'pairs_within', 'correct_within', 'pred_ties'])
    for r in panel_a_rows:
        w.writerow(r)

# ---------- Panel (b): leave-group-out, ALL models ----------
SPLITS = [('leave-ring-out', 'Ring', lambda c: c['algo'] == 'ring'),
          ('leave-tree-out', 'Tree', lambda c: c['algo'] == 'tree'),
          ('leave-nvls-out', 'NVLS', lambda c: c['algo'] == 'nvls'),
          ('leave-alltoall-out', 'AlltoAll', lambda c: c['algo'] == 'cnd'),
          ('leave-8gpu-out', '8 GPUs', lambda c: c['num_gpus'] == 8),
          ('leave-16gpu-out', '16 GPUs', lambda c: c['num_gpus'] == 16),
          ('leave-256mb-out', '256MB', lambda c: c['data_size'] == 268435456),
          ('leave-high-ber-out', 'High BER', lambda c: c['ber'] >= 1e-4)]

panel_b_rows = []
for split, label, fn in SPLITS:
    te = np.array([i for i, c in enumerate(configs) if fn(c)])
    tr = np.array([i for i, c in enumerate(configs) if not fn(c)])
    av = [configs[i]['actual_us'] for i in te]
    row = {'split': split, 'label': label, 'n_train': len(tr), 'n_test': len(te)}
    for name, col in [('Surrogate', 'surrogate_us'), ('Latency-bandwidth', 'lbw_us')]:
        pv = [configs[i][col] for i in te]
        row[name] = float(np.mean(np.abs(np.array(pv) - np.array(av)) / np.array(av) * 100))
    for name in ML_NAMES:
        pv = fit_predict(name, X, y, tr, te)
        row[name] = float(np.mean(np.abs(np.array(pv) - np.array(av)) / np.array(av) * 100))
    panel_b_rows.append(row)

with open(OUT / 'plotdata_panel_b.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['split', 'label', 'n_train', 'n_test',
                                      'Surrogate', 'Latency-bandwidth',
                                      'Random forest', 'XGBoost', 'MLP'])
    w.writeheader()
    for r in panel_b_rows:
        w.writerow({k: (f'{v:.2f}' if isinstance(v, float) else v) for k, v in r.items()})

# ---------- Panel (c): zero-regret budget CURVES (plot-ready) ----------
tasks = make_tasks(configs)
n_cands = [len(t) for t in tasks]
curve_rows = []
summary_c = {}
for model, col in [('Surrogate', 'surrogate_us'), ('Latency-bandwidth', 'lbw_us')]:
    best = 1.0
    # x = TARGET budget B on a UNIFORM 1% grid (plot-ready). Each task's
    # shortlist is the integer k_i = max(1, round(B * n_i)); the REALIZED mean
    # budget (mean of k_i/n_i) is reported alongside (it can differ from B by
    # <=0.6% because per-task counts must be integers — task sizes 59-66 for AR
    # and 21-22 for A2A, so a perfectly uniform realized grid is impossible;
    # the metric itself is a step function of the integer shortlists).
    for B in [i / 100.0 for i in range(2, 101)]:
        realized, gur, exp_ = budget_at_fraction(tasks, col, B)
        curve_rows.append([model, f'{B*100:.1f}', f'{realized*100:.2f}',
                           f'{gur*100:.2f}', f'{exp_*100:.2f}'])
        if gur >= 1.0 - 1e-12:
            best = min(best, realized)
    summary_c[model] = best

with open(OUT / 'plotdata_panel_c.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['model', 'target_budget_pct', 'realized_budget_pct',
                'guaranteed_zero_regret_pct', 'expected_zero_regret_pct'])
    for r in curve_rows:
        w.writerow(r)
with open(OUT / 'plotdata_panel_c_summary.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['model', 'zero_regret_budget_pct'])
    for k, v in summary_c.items():
        w.writerow([k, f'{v*100:.1f}'])

# ---------- Scatter panel: per-config surrogate vs ns-3 ----------
with open(OUT / 'plotdata_scatter.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['collective', 'algorithm', 'num_gpus', 'data_size_bytes', 'ber', 'fec',
                'llr', 'credits', 'ns3_us', 'surrogate_us', 'abs_err_pct', 'fec_on'])
    for c in configs:
        w.writerow([c['collective'], c['algo'], c['num_gpus'], c['data_size'], c['ber'],
                    c['fec'], c['llr'], c['credits'], f"{c['actual_us']:.2f}",
                    f"{c['surrogate_us']:.2f}",
                    f"{abs(c['surrogate_us']-c['actual_us'])/c['actual_us']*100:.2f}",
                    int(c['fec'] > 0)])

# ---------- MAPE by size x algorithm (bar panel) ----------
by = defaultdict(list)
for c in configs:
    if c['surrogate_us'] > 0 and np.isfinite(c['surrogate_us']):
        by[(c['algo'], c['data_size'])].append(
            abs(c['surrogate_us'] - c['actual_us']) / c['actual_us'] * 100)
with open(OUT / 'plotdata_by_size.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['algorithm', 'data_size_bytes', 'size_label', 'mape_pct', 'n_configs'])
    for (algo, sz) in sorted(by):
        lab = f'{sz//1048576}MB' if sz >= 1048576 else f'{sz//1024}KB'
        w.writerow([algo, sz, lab, f'{np.mean(by[(algo, sz)]):.2f}', len(by[(algo, sz)])])

# ---------- Ranking-accuracy curves by data size (global, test set) ----------
# te_configs[i] corresponds to preds_a entries index i (same ordering)
curve = []
for sz in sorted(set(c['data_size'] for c in te_configs)):
    pos = [i for i, c in enumerate(te_configs) if c['data_size'] == sz]
    if len(pos) < 3:
        continue
    av = [te_configs[i]['actual_us'] for i in pos]
    row = {'data_size': sz, 'n': len(pos)}
    for name in ['Surrogate', 'Latency-bandwidth'] + ML_NAMES:
        pv = [preds_a[name][i] for i in pos]
        ra, _, _ = rank_global(pv, av)
        row[name] = f'{ra:.2f}'
    curve.append(row)
with open(OUT / 'plotdata_ranking_curves.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['data_size', 'n', 'Surrogate',
                                      'Latency-bandwidth'] + ML_NAMES)
    w.writeheader()
    for r in curve:
        w.writerow(r)

# ---------- report ----------
print('=== plot data exported ===')
print('panel_a:')
for r in panel_a_rows:
    print('  ', r)
print('panel_b:')
for r in panel_b_rows:
    print(f"   {r['split']:20s} " + ' '.join(f"{k[:10]}={v:6.2f}" for k, v in r.items()
                                             if isinstance(v, float)))
print('panel_c summary:', {k: f'{v*100:.1f}%' for k, v in summary_c.items()})
print('scatter rows:', len(configs), ' by_size groups:', len(by),
      ' ranking curves:', len(curve))
