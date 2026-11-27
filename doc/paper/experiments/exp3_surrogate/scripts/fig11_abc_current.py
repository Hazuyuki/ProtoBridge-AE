#!/usr/bin/env python3
"""Legacy exploratory panels using the historical seed-level 80/20 split.

This script does not implement the PDF's five-fold configuration-level protocol.
Use scripts/ae/evaluate_surrogate.py for strict three-seed aggregation,
configuration-level five-fold evaluation and exported split IDs.
"""
import csv, json, re, sys, subprocess, importlib.util
from collections import defaultdict
import numpy as np

sys.path.insert(0, '/share_data/zhuyu/ns-3.47/doc/paper/experiments')

EXP = '/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp3_surrogate'

def load_configs():
    rows = list(csv.DictReader(open(f'{EXP}/parsed/results.csv')))
    agg = defaultdict(list)
    for r in rows:
        m = re.match(r'e3_n(\d+)_(\w+)_s(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)_r(\d+)', r['config_id'])
        if m and r['status'] == 'complete' and float(r.get('simTimeUs') or 0) > 0:
            base = re.sub(r'_r\d+$', '', r['config_id'])
            agg[base].append((float(r['simTimeUs']), m, r))
    configs = []
    for cid, runs in sorted(agg.items()):
        n, algo, sz, ber, fec, llr, cr, _ = runs[0][1].groups()
        configs.append({
            'config_id': cid, 'num_gpus': int(n), 'algo': algo, 'data_size': int(sz),
            'ber': float(ber), 'fec': int(fec), 'llr': int(llr), 'credits': int(cr),
            'actual_us': float(np.mean([x[0] for x in runs])),
            'startup_us': float(runs[0][2].get('startupLLNs') or 15000) / 1000,
        })
    return configs

configs = load_configs()
print(f'configs: {len(configs)}')

# ---- Panel (a): model predictions ----
from whitebox_surrogate_v2 import make_h200_ring_theory, make_h200_tree_theory, make_h200_nvls_theory
sur = {'rin': make_h200_ring_theory(), 'tre': make_h200_tree_theory(), 'nvl': make_h200_nvls_theory()}
X, y = [], []
for c in configs:
    algo = {'rin': 'ring', 'tre': 'tree', 'nvl': 'nvls'}[c['algo']]
    pred = sur[c['algo']].predict(c['data_size'], c['num_gpus'], algo, c['credits'],
        ber=c['ber'], fec_enabled=c['fec'] > 0, llr_enabled=c['llr'] > 0,
        startup_us=c['startup_us'])
    bw = 170.0 if c['algo'] == 'rin' else 850.0
    wire = c['data_size'] * (c['num_gpus']-1)/c['num_gpus'] if c['algo'] == 'rin' else c['data_size']
    lbw = 15.0 + wire / (bw / 8.0 * 1000.0)
    X.append([c['data_size'], c['num_gpus'], 1 if c['algo'] == 'tre' else 0, c['ber'], c['fec'], c['llr'], c['credits'],
              np.log10(c['data_size']) if c['data_size'] > 0 else 0,
              np.log10(c['ber']) if c['ber'] > 0 else 0])
    y.append(c['actual_us'])
    c['surrogate_us'] = pred
    c['lbw_us'] = lbw

X = np.array(X, dtype=float)
y = np.array(y)

# ML baselines: paper procedure (analyze_exp3_2): seed-level rows, 80/20 random split
from sklearn.ensemble import RandomForestRegressor
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
from sklearn.neural_network import MLPRegressor

# reload raw seed-level rows
raw_rows = []
rr = list(csv.DictReader(open(f'{EXP}/parsed/results.csv')))
for r in rr:
    m = re.match(r'e3_n(\d+)_(\w+)_s(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)_r(\d+)', r['config_id'])
    if m and r['status'] == 'complete' and float(r.get('simTimeUs') or 0) > 0:
        raw_rows.append({
            'num_gpus': int(m.group(1)), 'data_size': int(m.group(3)), 'ber': float(m.group(4)),
            'fec': int(m.group(5)), 'llr': int(m.group(6)), 'credits': int(m.group(7)),
            'actual_us': float(r['simTimeUs']),
            'startup_us': float(r.get('startupLLNs') or 15000) / 1000,
            'algo': m.group(2),
        })
Xr = np.array([[c['data_size'], c['num_gpus'], 1 if c['algo'] == 'tre' else 0, c['ber'], c['fec'], c['llr'], c['credits'],
                np.log10(c['data_size']) if c['data_size'] > 0 else 0,
                np.log10(c['ber']) if c['ber'] > 0 else 0] for c in raw_rows], dtype=float)
yr = np.array([c['actual_us'] for c in raw_rows])
np.random.seed(42)
idx = np.arange(len(raw_rows)); np.random.shuffle(idx)
split = int(0.8 * len(raw_rows))
tr_i, te_i = idx[:split], idx[split:]
te_rows = [raw_rows[i] for i in te_i]

def ml_mape(make_model):
    m = make_model()
    m.fit(Xr[tr_i], np.log(yr[tr_i]))
    lp = np.clip(m.predict(Xr[te_i]), -20.0, 25.0)  # avoid exp overflow
    p = np.exp(lp)
    return float(np.mean(np.abs(p - yr[te_i]) / yr[te_i] * 100))

rf_mape = ml_mape(lambda: RandomForestRegressor(n_estimators=200, max_depth=None, min_samples_leaf=2, max_features='sqrt', n_jobs=-1, random_state=42))
# paper trains MLP on raw y (analyze_exp3_2 L207: mlp.fit(X_train, y_train))
m_mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
m_mlp.fit(Xr[tr_i], yr[tr_i])
p_mlp = np.clip(m_mlp.predict(Xr[te_i]), 1e-6, None)
mlp_mape = float(np.mean(np.abs(p_mlp - yr[te_i]) / yr[te_i] * 100))
xgb_mape = ml_mape(lambda: XGBRegressor(n_estimators=200, random_state=42)) if HAS_XGB else None
keep = te_i
print(f'panel (a) ML eval: train={len(tr_i)}, test={len(te_i)} (seed-level, 80/20 like analyze_exp3_2)')

# surrogate + lbw MAPE on the same kept set (paper computes on ALL; use all completed):
sur_errs = [abs(c['surrogate_us'] - c['actual_us']) / c['actual_us'] * 100 for c in configs if c['surrogate_us'] > 0]
lbw_errs = [abs(c['lbw_us'] - c['actual_us']) / c['actual_us'] * 100 for c in configs]

# ranking accuracy: pairwise ordering across all configs
pairs = correct = 0
for i in range(len(configs)):
    for j in range(i + 1, len(configs)):
        a, b = configs[i], configs[j]
        if a['surrogate_us'] == b['surrogate_us'] or a['actual_us'] == b['actual_us']:
            continue
        pairs += 1
        if (a['surrogate_us'] < b['surrogate_us']) == (a['actual_us'] < b['actual_us']):
            correct += 1
rank_acc = correct / pairs * 100

panel_a = {
    'Surrogate (white-box)': (float(np.mean(sur_errs)), rank_acc, len(configs)),
    'Latency-bandwidth': (float(np.mean(lbw_errs)), None, len(configs)),
    'Random forest': (rf_mape, None, len(keep)),
    'XGBoost': (xgb_mape, None, len(keep)),
    'MLP': (mlp_mape, None, len(keep)),
}

# ---- Panel (b): leave-X-out ----
# surrogate: zero-training -> MAPE on held-out group directly
# ML: train on rest, test on group
def group_mape(sel_fn, model_fn=None):
    test_idx = [i for i, c in enumerate(configs) if sel_fn(c)]
    train_idx = [i for i, c in enumerate(configs) if not sel_fn(c)]
    if model_fn is None:
        errs = [abs(configs[i]['surrogate_us'] - configs[i]['actual_us']) / configs[i]['actual_us'] * 100 for i in test_idx]
        return float(np.mean(errs)), len(train_idx), len(test_idx)
    m = model_fn()
    m.fit(X[train_idx], y[train_idx])
    p = m.predict(X[test_idx])
    return float(np.mean(np.abs(p - y[test_idx]) / y[test_idx] * 100)), len(train_idx), len(test_idx)

splits = [
    ('leave-ring-out', lambda c: c['algo'] == 'rin'),
    ('leave-tree-out', lambda c: c['algo'] == 'tre'),
    ('leave-8gpu-out', lambda c: c['num_gpus'] == 8),
    ('leave-16gpu-out', lambda c: c['num_gpus'] == 16),
    ('leave-256mb-out', lambda c: c['data_size'] == 268435456),
    ('leave-high-ber-out', lambda c: c['ber'] >= 1e-4),
]
panel_b = {}
for name, fn in splits:
    s_m, ntr, nte = group_mape(fn)
    def _rf_log():
        return None  # handled below with log-target
    import sklearn.base
    class RFLog:
        def fit(self, Xtr, ytr):
            from sklearn.ensemble import RandomForestRegressor
            self.m = RandomForestRegressor(n_estimators=200, max_depth=None, min_samples_leaf=2, max_features='sqrt', n_jobs=-1, random_state=42)
            self.m.fit(Xtr, np.log(ytr))
            return self
        def predict(self, Xte):
            return np.exp(self.m.predict(Xte))
    r_m, _, _ = group_mape(fn, RFLog)
    panel_b[name] = (s_m, r_m, ntr, nte)

# ---- Panel (c): design selection zero-regret budgets ----
# same procedure as analyze_design_selection but on current 577 configs
import math
def make_tasks(cs):
    grouped = defaultdict(list)
    for c in cs:
        grouped[('allreduce', c['num_gpus'], c['data_size'])].append(c)
    return [grouped[k] for k in sorted(grouped)]

def probability_at_least_one(total, winners, draws):
    if winners <= 0 or draws <= 0:
        return 0.0
    if draws > total - winners:
        return 1.0
    return 1.0 - math.comb(total - winners, draws) / math.comb(total, draws)

def evaluate_budget(tasks, col, target_fraction):
    budgets, shortlists, exp_r, gur_r, pos_r = [], [], [], [], []
    for candidates in tasks:
        requested = max(1, math.ceil(target_fraction * len(candidates)))
        scores = np.asarray([float(c[col]) for c in candidates])
        cutoff = float(np.partition(scores, requested - 1)[requested - 1])
        tol = max(1e-9, abs(cutoff) * 1e-10)
        lower = [c for c in candidates if float(c[col]) < cutoff - tol]
        tied = [c for c in candidates if abs(float(c[col]) - cutoff) <= tol]
        tied_slots = requested - len(lower)
        optimum = min(float(c['actual_us']) for c in candidates)
        optimal = [c for c in candidates if abs(float(c['actual_us']) - optimum) <= 1e-9]
        if any(c in optimal for c in lower):
            e = g = p = 1.0
        else:
            tw = sum(c in optimal for c in tied)
            e = probability_at_least_one(len(tied), tw, tied_slots)
            g = float(tw > 0 and tied_slots > len(tied) - tw)
            p = float(tw > 0 and tied_slots > 0)
        shortlists.append(requested)
        budgets.append(requested / len(candidates))
        exp_r.append(e); gur_r.append(g); pos_r.append(p)
    return {'budget': float(np.mean(budgets)), 'guaranteed': float(np.mean(gur_r)),
            'expected': float(np.mean(exp_r))}

tasks = make_tasks(configs)
print(f'panel (c) tasks: {len(tasks)} (sizes {[len(t) for t in tasks]})')
zero_regret = {}
for model, col in [('Surrogate', 'surrogate_us'), ('Latency-bandwidth', 'lbw_us')]:
    best = 1.0
    for frac in np.linspace(0.01, 1.0, 100):
        r = evaluate_budget(tasks, col, float(frac))
        if r['guaranteed'] >= 1.0 - 1e-12:
            best = min(best, r['budget'])
    zero_regret[model] = best

# ---- write CSV ----
out = '/tmp/rev_experiments/fig11_current_abc.csv'
with open(out, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['Fig 11 (a)(b)(c) reproduced on CURRENT data (2026-10-07)'])
    w.writerow(['Dataset', f'exp3_surrogate/parsed/results.csv, {len(configs)} successful-seed means; this legacy aggregation does not require all three seeds'])
    w.writerow(['Code', 'whitebox_surrogate_v2.py; ML baselines use the historical seed-level 80/20 split, not five-fold CV'])
    w.writerow([])
    w.writerow(['panel', 'entry', 'mape_pct', 'ranking_accuracy_pct', 'n_train', 'n_test', 'n_total'])
    for name, (m, ra, n) in panel_a.items():
        w.writerow(['a_error_and_ranking', name, f'{m:.2f}', f'{ra:.2f}' if ra else '', '', '', n])
    for name, (s, r, ntr, nte) in panel_b.items():
        w.writerow(['b_held_out_groups', f'{name} / Surrogate', f'{s:.2f}', '', ntr, nte, ''])
        w.writerow(['b_held_out_groups', f'{name} / Random forest', f'{r:.2f}', '', ntr, nte, ''])
    for model, b in zero_regret.items():
        w.writerow(['c_design_selection', f'{model} zero-regret budget', f'{b*100:.1f}%', '', '', '', ''])
    w.writerow([])
    w.writerow(['note', 'paper (figure11.csv) values for comparison: a) Surrogate 11.84/LBW 55.72/RF 41.78/XGB 81.85/MLP 47.15, rank 87.85, n=640; b) leave-ring 10.56, leave-tree 15.15, leave-8gpu 11.14, leave-high-ber 9.51; c) Surrogate 33.4%, LBW 68.5%'])

print()
print('=== Panel (a) ===')
for k, v in panel_a.items():
    print(f'  {k:25s} MAPE={v[0]:6.2f}%  rank={v[1] if v[1] else "-"}  n={v[2]}')
print(f'  (pairwise pairs: {pairs}, correct: {correct} -> {rank_acc:.1f}%)')
print('=== Panel (b) ===')
for k, v in panel_b.items():
    print(f'  {k:20s} surrogate={v[0]:6.2f}%  RF={v[1]:6.2f}%  (n_train={v[2]}, n_test={v[3]})')
print('=== Panel (c) ===')
for k, v in zero_regret.items():
    print(f'  {k}: zero-regret budget = {v*100:.1f}%')
print(f'\nsaved {out}')
