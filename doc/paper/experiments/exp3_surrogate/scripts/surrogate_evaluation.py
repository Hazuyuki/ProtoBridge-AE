"""Model fitting, ranking metrics and candidate selection for the surrogate experiments."""
import math
from collections import defaultdict

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def feats(c):
    return [np.log10(c['data_size']) if c['data_size'] > 0 else 0,
            c['num_gpus'], 1 if c['algo'] == 'tree' else 0,
            1 if c['algo'] == 'cnd' else 0,
            np.log10(c['ber']) if c['ber'] > 0 else 0,
            c['fec'], c['llr'], c['credits']]


def fit_predict(model_name, X, y, tr_idx, te_idx):
    if model_name == 'MLP':
        sc = StandardScaler().fit(X[tr_idx])
        m = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=5000, random_state=42)
        log_y = np.log(y[tr_idx])
        m.fit(sc.transform(X[tr_idx]), log_y)
        lp = m.predict(sc.transform(X[te_idx]))
        lp = np.clip(lp, log_y.min() - 2.0, log_y.max() + 2.0)
        return np.exp(lp)
    if model_name == 'Random forest':
        m = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                  max_features='sqrt', n_jobs=-1, random_state=42)
    else:
        m = XGBRegressor(n_estimators=200, random_state=42)
    m.fit(X[tr_idx], np.log(y[tr_idx]))
    return np.exp(np.clip(m.predict(X[te_idx]), -20.0, 25.0))


def rank_global(pv, av):
    pairs = correct = 0
    for i in range(len(pv)):
        for j in range(i + 1, len(pv)):
            if pv[i] == pv[j] or av[i] == av[j]:
                continue
            pairs += 1
            if (pv[i] < pv[j]) == (av[i] < av[j]):
                correct += 1
    return (correct / pairs * 100 if pairs else float('nan')), pairs, correct


def rank_within(pv, av, gks):
    by = defaultdict(list)
    for i in range(len(pv)):
        by[gks[i]].append(i)
    pairs = correct = ties = 0
    for idx in by.values():
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                if av[i] == av[j]:
                    continue
                if pv[i] == pv[j]:
                    ties += 1
                    continue
                pairs += 1
                if (pv[i] < pv[j]) == (av[i] < av[j]):
                    correct += 1
    return ((correct / pairs * 100) if pairs else float('nan'),
            pairs, correct, ties)


def gkey(c):
    return (c['collective'], c['algo'], c['num_gpus'], c['data_size'], c['ber'],
            c['fec'], c['llr'])


def paper_holdout_indices(configs):
    """Return the original Figure 12(a) train/test rows in the author's fit order."""
    groups = defaultdict(list)
    for i, config in enumerate(configs):
        groups[gkey(config)].append(i)
    keys = sorted(groups)
    order = np.random.RandomState(42).permutation(len(keys))
    cut = int(0.8 * len(keys))

    def indices(selected):
        return np.array([row for idx in selected for row in groups[keys[idx]]], dtype=int)

    return indices(order[:cut]), indices(order[cut:])


def make_tasks(cs):
    g = defaultdict(list)
    for c in cs:
        g[(c['collective'], c['num_gpus'], c['data_size'])].append(c)
    return [g[k] for k in sorted(g)]

def probability_at_least_one(total, winners, draws):
    if winners <= 0 or draws <= 0:
        return 0.0
    if draws > total - winners:
        return 1.0
    return 1.0 - math.comb(total - winners, draws) / math.comb(total, draws)



def budget_at_fraction(tasks, col, fraction):
    stats = {'budgets': [], 'exp': [], 'gur': []}
    for candidates in tasks:
        n_i = len(candidates)
        requested = min(max(1, round(fraction * n_i)), n_i)
        scores = np.asarray([float(c[col]) for c in candidates])
        cutoff = float(np.partition(scores, requested - 1)[requested - 1])
        tol = max(1e-9, abs(cutoff) * 1e-10)
        lower = [c for c in candidates if float(c[col]) < cutoff - tol]
        tied = [c for c in candidates if abs(float(c[col]) - cutoff) <= tol]
        tied_slots = requested - len(lower)
        optimum = min(float(c['actual_us']) for c in candidates)
        optimal = [c for c in candidates
                   if abs(float(c['actual_us']) - optimum) <= 1e-9]
        if any(c in optimal for c in lower):
            e = g = 1.0
        else:
            tw = sum(c in optimal for c in tied)
            e = probability_at_least_one(len(tied), tw, tied_slots)
            g = float(tw > 0 and tied_slots > len(tied) - tw)
        stats['budgets'].append(requested / n_i)
        stats['exp'].append(e)
        stats['gur'].append(g)
    realized = float(np.mean(stats['budgets']))
    gur = float(np.mean(stats['gur']))
    exp_ = float(np.mean(stats['exp']))
    return realized, gur, exp_
