#!/usr/bin/env python3
"""Fig11 panel (a) with LEAK-FREE config-level split: train and test share NO configuration.
Also computes ranking accuracy for ML models (user request)."""
import csv, re, numpy as np, importlib.util
from collections import defaultdict
from sklearn.ensemble import RandomForestRegressor
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

EXP = '/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp3_surrogate'
raw = []
for r in csv.DictReader(open(f'{EXP}/parsed/results.csv')):
    m = re.match(r'e3_n(\d+)_(\w+)_s(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)_r(\d+)', r['config_id'])
    if m and r['status'] == 'complete' and float(r.get('simTimeUs') or 0) > 0:
        base = re.sub(r'_r\d+$', '', r['config_id'])
        raw.append({'base': base, 'n': int(m.group(1)), 'sz': int(m.group(3)), 'ber': float(m.group(4)),
                    'fec': int(m.group(5)), 'llr': int(m.group(6)), 'cr': int(m.group(7)),
                    'algo': m.group(2), 'y': float(r['simTimeUs']),
                    'startup': float(r.get('startupLLNs') or 15000) / 1000})

def feat(c):
    return [c['sz'], c['n'], 1 if c['algo'] == 'tre' else 0, c['ber'], c['fec'], c['llr'], c['cr'],
            np.log10(c['sz']), np.log10(c['ber']) if c['ber'] > 0 else 0]

# config-level aggregation for test targets; seed-mean
cfg = defaultdict(list)
for c in raw:
    cfg[c['base']].append(c)
bases = sorted(cfg.keys())
np.random.seed(42)
perm = np.random.permutation(len(bases))
n_test = int(0.2 * len(bases))
test_bases = set(bases[i] for i in perm[:n_test])
train_rows = [c for c in raw if c['base'] not in test_bases]
test_rows = [c for c in raw if c['base'] in test_bases]
print(f'config-level split: {len(cfg)-len(test_bases)} train configs ({len(train_rows)} rows), {len(test_bases)} test configs ({len(test_rows)} rows) — ZERO overlap')

Xtr = np.array([feat(c) for c in train_rows], dtype=float)
ytr = np.array([c['y'] for c in train_rows])
Xte = np.array([feat(c) for c in test_rows], dtype=float)
yte = np.array([c['y'] for c in test_rows])

# LBW + surrogate on test
spec = importlib.util.spec_from_file_location('v2', '/share_data/zhuyu/ns-3.47/doc/paper/experiments/whitebox_surrogate_v2.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sur = {'rin': mod.make_h200_ring_theory(), 'tre': mod.make_h200_tree_theory(), 'nvl': mod.make_h200_nvls_theory()}
algon = {'rin': 'ring', 'tre': 'tree', 'nvl': 'nvls'}

def lbw_pred(c):
    bw = 170.0 if c['algo'] == 'rin' else 850.0
    wire = c['sz'] * (c['n'] - 1) / c['n'] if c['algo'] == 'rin' else c['sz']
    return 15.0 + wire / (bw / 8.0 * 1000.0)

def sur_pred(c):
    return sur[c['algo']].predict(c['sz'], c['n'], algon[c['algo']], c['cr'],
        ber=c['ber'], fec_enabled=c['fec'] > 0, llr_enabled=c['llr'] > 0, startup_us=c['startup'])

def ranking(preds, actuals):
    preds, actuals = np.asarray(preds), np.asarray(actuals)
    pairs = correct = 0
    for i in range(len(preds)):
        for j in range(i + 1, len(preds)):
            if preds[i] == preds[j] or actuals[i] == actuals[j]:
                continue
            pairs += 1
            if (preds[i] < preds[j]) == (actuals[i] < actuals[j]):
                correct += 1
    return correct / pairs * 100 if pairs else 0

sur_p = [sur_pred(c) for c in test_rows]
lbw_p = [lbw_pred(c) for c in test_rows]

results = {}
results['Surrogate'] = (np.mean(np.abs(np.array(sur_p) - yte) / yte * 100), ranking(sur_p, yte))
results['Latency-bandwidth'] = (np.mean(np.abs(np.array(lbw_p) - yte) / yte * 100), ranking(lbw_p, yte))

rf = RandomForestRegressor(n_estimators=200, max_depth=None, min_samples_leaf=2, max_features='sqrt', n_jobs=-1, random_state=42)
rf.fit(Xtr, np.log(ytr))
rf_p = np.exp(rf.predict(Xte))
results['Random forest'] = (np.mean(np.abs(rf_p - yte) / yte * 100), ranking(rf_p, yte))

if HAS_XGB:
    xgb = XGBRegressor(n_estimators=200, random_state=42)
    xgb.fit(Xtr, np.log(ytr))
    xgb_p = np.exp(xgb.predict(Xte))
    results['XGBoost'] = (np.mean(np.abs(xgb_p - yte) / yte * 100), ranking(xgb_p, yte))

print()
print(f'{"model":25s} {"MAPE":>8s} {"ranking_acc":>12s}')
for k, (m, r) in results.items():
    print(f'{k:25s} {m:8.2f}% {r:11.2f}%')

with open('/tmp/rev_experiments/fig11a_configsplit.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['Fig 11(a) with CONFIG-LEVEL split (leak-free): train/test share no configuration'])
    w.writerow(['split', f'{len(cfg)-len(test_bases)} train configs / {len(test_bases)} test configs, seed rows'])
    w.writerow([])
    w.writerow(['model', 'mape_pct', 'ranking_accuracy_pct'])
    for k, (m, r) in results.items():
        w.writerow([k, f'{m:.2f}', f'{r:.2f}'])
print('\nsaved /tmp/rev_experiments/fig11a_configsplit.csv')
