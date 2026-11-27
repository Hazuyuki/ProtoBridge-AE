#!/usr/bin/env python3
"""Fig 10 (a)(b) on the RERUN dataset (current binary) — DSE pruning incl. A2A.

Replaces the old fig10 (hierarchical_evaluator_validation.json, AR-only,
3 sizes x 160 configs) with the full exp3 rerun grid:
  AllReduce: ring / tree / nvls + AllToAll: cnd (A2A)
  N in {8,16} x sizes {4KB..256MB} x ber x fec x llr x credits

Methodology (faithful to the paper's hierarchical DSE):
  task      = (algorithm, num_gpus, data_size)          [20 tasks]
  candidate = (ber, fec, llr, credits) variant
  surrogate = unified analytic v2 (calculated-only, no fitted tables)
  pruning   = predicted latency > (1 + eps) x best predicted, eps = 0.15
  mispruned = pruned config's ACTUAL ns-3 latency within 15% of the best
              RETAINED actual latency (objective-based, identical to the old
              JSON's definition)

Panel (a): pruning ratio (%) per data size x algorithm (grouped bars, incl. A2A).
Panel (b): zero-mispruning validation — per algorithm x size, the minimum
           actual(pruned)/actual(best retained) ratio; the 1.15 line is the
           mispruning threshold (points above = safely pruned).

Outputs (parsed_rerun/):
  plotdata_fig10a.csv, plotdata_fig10b.csv
  fig10_dse_pruning_ab.pdf/.png (figures/)
"""
import csv, math, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, '/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp3_surrogate/scripts')
from unified_analytic_surrogate_v2 import predict as uas_predict

EXP = Path('/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp3_surrogate')
OUT = EXP / 'parsed_rerun'
FIG = EXP / 'figures'
AR_PAT = re.compile(r'e3_n(\d+)_(\w+)_s(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)_r(\d+)')


def load_configs():
    configs = []
    for r in csv.DictReader(open(OUT / 'results.csv')):
        m = AR_PAT.fullmatch(r['config_id'])
        if m and r['status'] == 'complete':
            n, sh, sz, ber, fec, llr, cr, _ = m.groups()
            algo = {'rin': 'ring', 'tre': 'tree', 'nvl': 'nvls'}[sh]
            startup = float(r.get('startupNVLSNs' if algo == 'nvls' else 'startupLLNs')
                            or (23000 if algo == 'nvls' else 15000)) / 1000.0
            pred = uas_predict(int(sz), int(n), algo, int(cr), ber=float(ber),
                               fec=int(fec) > 0, llr=int(llr) > 0,
                               startup_us=startup)
            configs.append({'algo': algo, 'num_gpus': int(n), 'data_size': int(sz),
                            'ber': float(ber), 'fec': int(fec), 'llr': int(llr),
                            'credits': int(cr), 'actual_us': float(r['simTimeUs']),
                            'surrogate_us': pred})
    for r in csv.DictReader(open(OUT / 'e3_a2a_cnd_runs.csv')):
        pred = uas_predict(int(r['data_size']), int(r['num_gpus']), 'cnd',
                           int(r['credits']), ber=float(r['ber']),
                           fec=int(r['fec']) > 0, llr=int(r['llr']) > 0,
                           startup_us=15.0)
        configs.append({'algo': 'cnd', 'num_gpus': int(r['num_gpus']),
                        'data_size': int(r['data_size']), 'ber': float(r['ber']),
                        'fec': int(r['fec']), 'llr': int(r['llr']),
                        'credits': int(r['credits']),
                        'actual_us': float(r['ns3_us']), 'surrogate_us': pred})
    return configs


EPS = 0.15  # pruning threshold on predicted latency (== mispruning threshold)
MISPRUNE_EPS = 0.15

configs = load_configs()
tasks = defaultdict(list)
for c in configs:
    tasks[(c['algo'], c['num_gpus'], c['data_size'])].append(c)

SIZES = [4096, 65536, 1048576, 16777216, 268435456]
ALGOS = ['ring', 'tree', 'nvls', 'cnd']

# ---------- core pruning + validation ----------
a_rows, b_rows = [], []
tot = ret = pru = mis = 0
per_algo = defaultdict(lambda: dict(total=0, pruned=0, mispruned=0,
                                    errs=[], min_margin=None))
for (algo, n, sz), cands in sorted(tasks.items()):
    if not cands:
        continue
    best_pred = min(c['surrogate_us'] for c in cands)
    retained = [c for c in cands if c['surrogate_us'] <= (1 + EPS) * best_pred]
    pruned = [c for c in cands if c['surrogate_us'] > (1 + EPS) * best_pred]
    best_ret_actual = min(c['actual_us'] for c in retained) if retained else float('inf')
    mispruned = [c for c in pruned
                 if c['actual_us'] <= (1 + MISPRUNE_EPS) * best_ret_actual]
    margin = (min(c['actual_us'] for c in pruned) / best_ret_actual
              if pruned and best_ret_actual > 0 else float('inf'))
    tot += len(cands); ret += len(retained); pru += len(pruned); mis += len(mispruned)
    pa = per_algo[algo]
    pa['total'] += len(cands); pa['pruned'] += len(pruned)
    pa['mispruned'] += len(mispruned)
    pa['errs'] += [abs(c['surrogate_us'] - c['actual_us']) / c['actual_us'] * 100
                   for c in retained]
    pa['min_margin'] = margin if pa['min_margin'] is None else min(pa['min_margin'], margin)
    a_rows.append([algo, n, sz, len(cands), len(retained), len(pruned),
                   f'{len(pruned) / len(cands) * 100:.2f}'])
    b_rows.append([algo, n, sz, len(pruned), len(mispruned),
                   (f'{margin:.3f}' if math.isfinite(margin) else 'inf'),
                   f'{best_ret_actual:.2f}'])

# aggregate per (algo, size): mean pruning ratio over the 2 N values
agg_a = defaultdict(list)
for r in a_rows:
    agg_a[(r[0], r[2])].append(float(r[6]))
with open(OUT / 'plotdata_fig10a.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['algorithm', 'data_size_bytes', 'size_label', 'pruning_ratio_pct',
                'per_task_pruning_pct', 'n_tasks'])
    for (algo, sz) in sorted(agg_a, key=lambda k: (k[1], k[0])):
        vals = agg_a[(algo, sz)]
        lab = f'{sz // 1048576}MB' if sz >= 1048576 else f'{sz // 1024}KB'
        w.writerow([algo, sz, lab, f'{np.mean(vals):.2f}',
                    ';'.join(f'{v:.1f}' for v in vals), len(vals)])
with open(OUT / 'plotdata_fig10b.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['algorithm', 'data_size_bytes', 'size_label', 'pruned_configs',
                'mispruned_configs', 'min_margin_ratio', 'best_retained_actual_us'])
    sz_lab = {s: (f'{s // 1048576}MB' if s >= 1048576 else f'{s // 1024}KB')
              for s in SIZES}
    for r in b_rows:
        w.writerow([r[0], r[1], sz_lab.get(r[2], ''), r[3], r[4], r[5], r[6]])
    w.writerow([])
    w.writerow(['algorithm', 'total', 'pruned', 'pruning_ratio_pct', 'mispruned',
                'retained_avg_err_pct', 'retained_max_err_pct', 'min_margin_ratio'])
    for algo in ALGOS:
        pa = per_algo[algo]
        if not pa['total']:
            continue
        w.writerow([algo, pa['total'], pa['pruned'],
                    f'{pa["pruned"] / pa["total"] * 100:.2f}', pa['mispruned'],
                    f'{np.mean(pa["errs"]):.2f}' if pa['errs'] else 'n/a',
                    f'{np.max(pa["errs"]):.2f}' if pa['errs'] else 'n/a',
                    (f'{pa["min_margin"]:.3f}' if pa['min_margin'] is not None and
                     math.isfinite(pa['min_margin']) else 'inf')])

print(f'tasks: {len(tasks)} | configs: {tot} | retained: {ret} | pruned: {pru} '
      f'({pru / tot * 100:.1f}%) | mispruned: {mis}')
for algo in ALGOS:
    pa = per_algo[algo]
    if pa['total']:
        print(f'  {algo:5s}: {pa["pruned"]}/{pa["total"]} pruned '
              f'({pa["pruned"] / pa["total"] * 100:.1f}%), mispruned={pa["mispruned"]}, '
              f'retained err avg={np.mean(pa["errs"]):.1f}% max={np.max(pa["errs"]):.1f}%')

# ---------- render figure ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 7.2, 'axes.labelsize': 7.4,
                     'xtick.labelsize': 6.6, 'ytick.labelsize': 6.8,
                     'legend.fontsize': 6.4, 'pdf.fonttype': 42})
COLORS = {'ring': '#3B6FB6', 'tree': '#00796B', 'nvls': '#B5475A', 'cnd': '#7D4E8C'}

fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.0, 2.45))
x = np.arange(len(SIZES))
width = 0.2
for i, algo in enumerate(ALGOS):
    vals = []
    for sz in SIZES:
        v = agg_a.get((algo, sz))
        vals.append(np.mean(v) if v else 0.0)
    bars = axa.bar(x + (i - 1.5) * width, vals, width, label=algo,
                   color=COLORS[algo], zorder=3)
    for xx, vv in zip(x + (i - 1.5) * width, vals):
        if vv > 0.5:
            axa.text(xx, vv + 0.8, f'{vv:.0f}', ha='center', va='bottom', fontsize=5.4)
axa.set_xticks(x)
axa.set_xticklabels(['4KB', '64KB', '1MB', '16MB', '256MB'])
axa.set_ylabel('Pruned configurations (%)')
axa.set_title('(a) Surrogate-guided pruning ratio', fontsize=7.6)
axa.legend(loc='upper left', frameon=False, ncol=2)
axa.grid(True, alpha=0.22, linewidth=0.55, axis='y')
axa.set_axisbelow(True)
axa.spines['top'].set_visible(False)
axa.spines['right'].set_visible(False)

# (b) mispruning validation: min margin ratio per (algo, size), 1.15 threshold
for i, algo in enumerate(ALGOS):
    xs, ys = [], []
    for j, sz in enumerate(SIZES):
        margins = [float(r[5]) for r in b_rows
                   if r[0] == algo and r[2] == sz and r[5] != 'inf']
        if margins:
            xs.append(j + (i - 1.5) * width * 1.2)
            ys.append(min(margins))
    if xs:
        axb.scatter(xs, ys, s=16, color=COLORS[algo], label=algo, zorder=3)
axb.axhline(1.15, color='k', linestyle='--', linewidth=0.9, zorder=2)
axb.text(0.02, 1.15 + 0.06, 'mispruning threshold (1.15x)', fontsize=5.8,
         transform=axb.get_yaxis_transform())
axb.set_xticks(x)
axb.set_xticklabels(['4KB', '64KB', '1MB', '16MB', '256MB'])
axb.set_ylabel('Min actual(pruned) / actual(best retained)')
axb.set_title('(b) Zero-mispruning validation', fontsize=7.6)
axb.grid(True, alpha=0.22, linewidth=0.55, axis='y')
axb.set_axisbelow(True)
axb.spines['top'].set_visible(False)
axb.spines['right'].set_visible(False)
axb.set_yscale('log')

fig.subplots_adjust(left=0.09, right=0.99, bottom=0.16, top=0.88, wspace=0.28)
FIG.mkdir(exist_ok=True)
fig.savefig(FIG / 'fig10_dse_pruning_ab.pdf', dpi=300)
fig.savefig(FIG / 'fig10_dse_pruning_ab.png', dpi=300)
plt.close(fig)
print(f'saved {FIG}/fig10_dse_pruning_ab.pdf/.png')
print(f'wrote {OUT}/plotdata_fig10a.csv, plotdata_fig10b.csv')
