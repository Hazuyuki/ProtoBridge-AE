#!/usr/bin/env python3
"""Fig 10 (a)(b) — RERUN edition incl. A2A.

Reproduces the paper's Fig 10 structure exactly (scatter + rank bars) but on
the new data:
  - AR: 631 configs from parsed_rerun/results.csv (current binary)
  - A2A: 218 configs from parsed_rerun/e3_a2a_cnd_runs.csv
  - surrogate: unified analytic v2 (calculated-only)
Panel (a): per-config surrogate vs ns-3 scatter (log-log), colored by
           algorithm incl. CND (A2A); MAPE/P95 annotated.
Panel (b): rank assignment bars at 1MB and 256MB x {8,16} GPUs, each bar = one
           config, colored by algorithm (incl. A2A), diagonal = perfect.

Outputs (parsed_rerun/):
  fig10ab_data_predictions.csv — per-config rows for panel (a)
  fig10ab_data_ranks.csv       — per-config rank rows for panel (b)
  figures/fig10ab_prediction_ranking_rerun.pdf/.png
"""
import csv, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import argparse
from unified_analytic_surrogate_v2 import predict as uas_predict

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input", type=Path)
parser.add_argument("--output", type=Path)
args = parser.parse_args()
EXP = Path(__file__).resolve().parents[1]
OUT = args.output or EXP / 'parsed_rerun'
FIG = args.output or EXP / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
ar = args.input / 'allreduce.csv' if args.input else OUT / 'results.csv'
a2a = args.input / 'alltoall.csv' if args.input else OUT / 'e3_a2a_cnd_runs.csv'
AR_PAT = re.compile(r'e3_n(\d+)_(\w+)_s(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)_r(\d+)')

# NOTE: fec=0 (no-FEC) configurations are EXCLUDED per user decision: their
# no-FEC GBN retry-storm rows (ns-3 superlinear retransmission cascades)
# dominate the error tail and lie outside the closed-form model's semantics.
# The figure reports the FEC-protected operating envelope.

rows = []
for r in csv.DictReader(open(ar)):
    m = AR_PAT.fullmatch(r['config_id'])
    if m and r['status'] == 'complete' and '_fec1_' in r['config_id']:
        n, sh, sz, ber, fec, llr, cr, _ = m.groups()
        algo = {'rin': 'ring', 'tre': 'tree', 'nvl': 'nvls'}[sh]
        startup = float(r.get('startupNVLSNs' if algo == 'nvls' else 'startupLLNs')
                        or (23000 if algo == 'nvls' else 15000)) / 1000.0
        pred = uas_predict(int(sz), int(n), algo, int(cr), ber=float(ber),
                           fec=int(fec) > 0, llr=int(llr) > 0, startup_us=startup)
        rows.append(dict(config_id=r['config_id'], num_gpus=int(n), algorithm=algo,
                         data_size=int(sz), ber=float(ber), fec=int(fec),
                         llr=int(llr), credits=int(cr),
                         protobridge_us=float(r['simTimeUs']), surrogate_us=pred))
for r in csv.DictReader(open(a2a)):
    if int(r['fec']) != 1:
        continue
    pred = uas_predict(int(r['data_size']), int(r['num_gpus']), 'cnd',
                       int(r['credits']), ber=float(r['ber']),
                       fec=int(r['fec']) > 0, llr=int(r['llr']) > 0,
                       startup_us=15.0)
    rows.append(dict(config_id=(f"e3a_n{r['num_gpus']}_cnd_s{r['data_size']}"
                                f"_ber{r['ber']}_fec{r['fec']}_llr{r['llr']}"
                                f"_cr{r['credits']}"),
                     num_gpus=int(r['num_gpus']), algorithm='cnd',
                     data_size=int(r['data_size']), ber=float(r['ber']),
                     fec=int(r['fec']), llr=int(r['llr']), credits=int(r['credits']),
                     protobridge_us=float(r['ns3_us']), surrogate_us=pred))

# ranks within (num_gpus, data_size) task groups, averaged over duplicates
groups = defaultdict(list)
for row in rows:
    groups[(row['num_gpus'], row['data_size'])].append(row)

actual = np.array([r['protobridge_us'] for r in rows])
predicted = np.array([r['surrogate_us'] for r in rows])
ape = np.abs(predicted - actual) / actual * 100.0
mape = float(np.mean(ape))
p95 = float(np.percentile(ape, 95))

for row, e in zip(rows, ape):
    row['absolute_percentage_error'] = e

# rank rows (fractional average rank over equal-latency ties, matching the
# old CSV's semantics: surrogate_rank can be fractional e.g. 12.5)
rank_rows = []
for (n, sz), grp in sorted(groups.items()):
    act_sorted = sorted(grp, key=lambda r: r['protobridge_us'])
    # rank with ties averaged (competition ranking)
    from statistics import mean

    def avg_ranks(vals):
        order = np.argsort(vals, kind='stable')
        ranks = np.empty(len(vals))
        i = 0
        while i < len(vals):
            j = i
            while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            r = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = r
            i = j + 1
        return ranks
    ar = avg_ranks(np.array([r['protobridge_us'] for r in grp]))
    sr = avg_ranks(np.array([r['surrogate_us'] for r in grp]))
    for row, a, s in zip(grp, ar, sr):
        rank_rows.append(dict(config_id=row['config_id'], num_gpus=n,
                               algorithm=row['algorithm'], data_size=sz,
                               ber=row['ber'], fec=row['fec'], llr=row['llr'],
                               credits=row['credits'],
                               protobridge_us=row['protobridge_us'],
                               surrogate_us=row['surrogate_us'],
                               absolute_percentage_error=row['absolute_percentage_error'],
                               protobridge_rank=int(a), surrogate_rank=float(s)))

with open(OUT / 'fig10ab_data_predictions.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    for row in rows:
        w.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v)
                    for k, v in row.items()})
with open(OUT / 'fig10ab_data_ranks.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rank_rows[0].keys()))
    w.writeheader()
    for row in rank_rows:
        w.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v)
                    for k, v in row.items()})

# pairwise ranking accuracy over all configs (same as fig11 global metric)
pairs = correct = 0
for i in range(len(rows)):
    for j in range(i + 1, len(rows)):
        if rows[i]['protobridge_us'] == rows[j]['protobridge_us']:
            continue
        if predicted[i] == predicted[j]:
            continue
        pairs += 1
        correct += int((predicted[i] < predicted[j]) ==
                       (rows[i]['protobridge_us'] < rows[j]['protobridge_us']))

print(f'configs: {len(rows)} (AR {sum(1 for r in rows if r["algorithm"] != "cnd")} '
      f'+ A2A {sum(1 for r in rows if r["algorithm"] == "cnd")})')
print(f'(a) MAPE {mape:.1f}%  P95 {p95:.1f}%')
print(f'(b) pairwise ranking: {correct}/{pairs} = {correct / pairs * 100:.1f}%')
for algo in ['ring', 'tree', 'nvls', 'cnd']:
    sub = [r['absolute_percentage_error'] for r in rows if r['algorithm'] == algo]
    print(f'    {algo:5s}: MAPE {np.mean(sub):.1f}%  P95 {np.percentile(sub, 95):.1f}%  n={len(sub)}')

# ---------------- plot ----------------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({'font.size': 5.0, 'axes.labelsize': 5.2,
                     'axes.titlesize': 5.4, 'legend.fontsize': 4.7,
                     'xtick.labelsize': 4.5, 'ytick.labelsize': 4.5,
                     'axes.linewidth': 0.45, 'pdf.fonttype': 42})
STYLES = {
    'ring': {'label': 'Ring', 'color': '#0072B2', 'marker': 'o'},
    'tree': {'label': 'Tree', 'color': '#D55E00', 'marker': 's'},
    'nvls': {'label': 'NVLS', 'color': '#009E73', 'marker': '^'},
    'cnd':  {'label': 'A2A (CND)', 'color': '#7D4E8C', 'marker': 'D'},
}
GPU_COUNTS = [8, 16]
MESSAGE_SIZES = [1048576, 268435456]
SIZE_LABELS = {1048576: '1 MB', 268435456: '256 MB'}

figure = plt.figure(figsize=(3.45, 1.78))
outer = figure.add_gridspec(1, 2, width_ratios=[1.0, 1.22],
                            left=0.12, right=0.98, bottom=0.19, top=0.78,
                            wspace=0.39)
lat_axis = figure.add_subplot(outer[0, 0])
for algorithm, style in STYLES.items():
    sel = [i for i, r in enumerate(rows) if r['algorithm'] == algorithm]
    lat_axis.scatter(actual[sel], predicted[sel], s=3.8, alpha=0.62,
                     color=style['color'], marker=style['marker'],
                     linewidths=0, zorder=3)
lower = min(actual.min(), predicted.min()) * 0.8
upper = max(actual.max(), predicted.max()) * 1.25
lat_axis.plot([lower, upper], [lower, upper], color='#555555',
              linewidth=0.6, linestyle='--', zorder=1)
lat_axis.set_xscale('log')
lat_axis.set_yscale('log')
lat_axis.set_xlim(lower, upper)
lat_axis.set_ylim(lower, upper)
lat_axis.set_xlabel(r'ProtoBridge latency ($\mu$s)')
lat_axis.set_ylabel(r'Surrogate latency ($\mu$s)')
lat_axis.set_title('(a) Latency prediction', pad=2)
lat_axis.grid(True, which='major', alpha=0.2, linewidth=0.3)
lat_axis.set_axisbelow(True)
lat_axis.spines['top'].set_visible(False)
lat_axis.spines['right'].set_visible(False)
lat_axis.tick_params(length=1.8, width=0.4, pad=1.0)
lat_axis.text(0.97, 0.04, f'MAPE {mape:.1f}%\nP95 {p95:.1f}%',
              transform=lat_axis.transAxes, ha='right', va='bottom',
              fontsize=4.4,
              bbox={'facecolor': 'white', 'edgecolor': '#BBBBBB',
                    'boxstyle': 'square,pad=0.18', 'alpha': 0.9})

rgroups = defaultdict(list)
for row in rank_rows:
    rgroups[(row['num_gpus'], row['data_size'])].append(row)
rank_grid = outer[0, 1].subgridspec(2, 2, wspace=0.14, hspace=0.23)
rank_axes = np.empty((2, 2), dtype=object)
max_rank = max(len(g) for g in rgroups.values())
for ri, n in enumerate(GPU_COUNTS):
    for ci, sz in enumerate(MESSAGE_SIZES):
        axis = figure.add_subplot(rank_grid[ri, ci],
                                  sharey=rank_axes[0, 0] if ri + ci > 0 else None)
        rank_axes[ri, ci] = axis
        sel = sorted(rgroups[(n, sz)], key=lambda r: r['protobridge_rank'])
        x = [r['protobridge_rank'] for r in sel]
        y = [r['surrogate_rank'] for r in sel]
        colors = [STYLES[r['algorithm']]['color'] for r in sel]
        axis.bar(x, y, width=0.92, color=colors, linewidth=0)
        axis.plot([1, len(sel)], [1, len(sel)], color='#555555',
                  linewidth=0.5, linestyle='--')
        axis.set_xlim(0.5, len(sel) + 0.5)
        axis.set_ylim(0, max_rank + 4)
        axis.set_xticks([1, len(sel) // 2, len(sel)])
        axis.set_yticks([1, 32, 64])
        axis.grid(True, axis='y', alpha=0.2, linewidth=0.3)
        axis.set_axisbelow(True)
        axis.spines['top'].set_visible(False)
        axis.spines['right'].set_visible(False)
        axis.tick_params(length=1.8, width=0.4, pad=1.0)
        if ri == 0:
            prefix = '(b) ' if ci == 0 else ''
            axis.set_title(prefix + SIZE_LABELS[sz], pad=1.5)
        if ci == 0:
            axis.set_ylabel(f'{n} GPUs\nRank', labelpad=1.2)
        else:
            axis.tick_params(labelleft=False)

figure.text(0.79, 0.035, 'ProtoBridge rank', ha='center', va='bottom', fontsize=5.2)
handles = [Line2D([0], [0], color=s['color'], marker=s['marker'],
                  linestyle='none', markersize=3, label=s['label'])
           for s in STYLES.values()]
figure.legend(handles=handles, loc='lower center', ncol=4, frameon=False,
              bbox_to_anchor=(0.5, -0.02), columnspacing=0.8, handletextpad=0.2)
stem = 'figure11' if args.output else 'fig10ab_prediction_ranking_rerun'
figure.savefig(FIG / f'{stem}.pdf', dpi=300)
figure.savefig(FIG / f'{stem}.png', dpi=300)
plt.close(figure)
print(f'saved {FIG}/{stem}.pdf/.png')
print(f'wrote fig10ab_data_predictions.csv, fig10ab_data_ranks.csv')
