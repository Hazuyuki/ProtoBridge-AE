#!/usr/bin/env python3
"""Analyze Exp 3.2: White-box Surrogate vs ML Baselines.

Compares white-box analytical surrogate against:
- BW-only model
- Phase-aware model
- Random Forest (sklearn)
- XGBoost
- MLP (sklearn)

Metrics: MAPE, P95 error, max error, ranking accuracy, runtime.
"""

import csv
import re
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]

sys.path.insert(0, str(REPO_ROOT / 'doc/paper/experiments'))
from whitebox_surrogate import make_h200_ring_surrogate as make_ring_surrogate, make_h200_tree_surrogate as make_tree_surrogate, make_h200_nvls_surrogate as make_nvls_surrogate

FIG_DIR = str(REPO_ROOT / 'doc/paper/experiments/exp3_surrogate/figures')


def parse_config_id(cid):
    m = re.match(r'e3_n(\d+)_(\w+)_s(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)_r(\d+)', cid)
    if not m:
        return None
    return {
        'num_gpus': int(m.group(1)),
        'algorithm': m.group(2),
        'data_size': int(m.group(3)),
        'ber': float(m.group(4)),
        'fec': int(m.group(5)),
        'llr': int(m.group(6)),
        'credits': int(m.group(7)),
        'seed': int(m.group(8)),
    }


def bw_only_predict(data_size, num_gpus, algorithm, bw_gbps=850):
    if algorithm == "rin":
        bw_gbps = 170
    bw_bytes_per_us = bw_gbps / 8 * 1000
    if algorithm == "rin":
        steps = 2 * (num_gpus - 1)
        per_step = data_size * (num_gpus - 1) / num_gpus / steps
        return steps * per_step / bw_bytes_per_us
    else:
        return data_size / bw_bytes_per_us


def phase_aware_predict(data_size, num_gpus, algorithm, startup_us, bw_gbps=850):
    if algorithm == "rin":
        bw_gbps = 170
    bw_bytes_per_us = bw_gbps / 8 * 1000
    if algorithm == "rin":
        steps = 2 * (num_gpus - 1)
        per_step = data_size * (num_gpus - 1) / num_gpus / steps
        transfer = steps * per_step / bw_bytes_per_us
    else:
        transfer = data_size / bw_bytes_per_us
    return startup_us + transfer


def make_feature_vector(r):
    return [
        r['data_size'],
        r['num_gpus'],
        1 if r['algorithm'] == 'tre' else 0,
        r['ber'],
        r['fec'],
        r['llr'],
        r['credits'],
        np.log10(r['data_size']) if r['data_size'] > 0 else 0,
        np.log10(r['ber']) if r['ber'] > 0 else 0,
    ]


def main():
    parsed_path = sys.argv[1] if len(sys.argv) > 1 else \
        "doc/paper/experiments/exp3_surrogate/parsed/results.csv"
    out_dir = Path(FIG_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    ring_sur = make_ring_surrogate()
    tree_sur = make_tree_surrogate()
    nvls_sur = make_nvls_surrogate()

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
            cfg['algorithm_full'] = row.get("algorithm", "ring")
            cfg['collective'] = row.get("collective", "allreduce")
            # Extract startup delay from parsed CSV (startupLLNs column)
            startup_ns_str = row.get("startupLLNs", "15000")
            startup_ns = float(startup_ns_str) if startup_ns_str else 15000.0
            cfg['startup_us'] = startup_ns / 1000.0
            results.append(cfg)

    completed = [r for r in results if r['status'] == 'complete' and r['simTimeUs'] > 0]
    print(f"Loaded {len(completed)} completed results")

    if not completed:
        print("No completed results. Exiting.")
        return

    # --- Prepare ML datasets ---
    X = np.array([make_feature_vector(r) for r in completed])
    y = np.array([r['simTimeUs'] for r in completed])

    # Split 80/20
    n = len(completed)
    idx = np.arange(n)
    np.random.seed(42)
    np.random.shuffle(idx)
    split = int(0.8 * n)
    train_idx = idx[:split]
    test_idx = idx[split:]

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    test_results = [completed[i] for i in test_idx]

    # --- Evaluate models ---
    # 1. BW-only
    bw_preds = [bw_only_predict(r['data_size'], r['num_gpus'], r['algorithm']) for r in test_results]

    # 2. Phase-aware
    pa_preds = [phase_aware_predict(r['data_size'], r['num_gpus'], r['algorithm'], 15.0) for r in test_results]

    # 3. White-box surrogate
    sur_preds = []
    sur_start = time.time()
    for r in test_results:
        if r['algorithm_full'] == 'ring':
            sur = ring_sur
        elif r['algorithm_full'] == 'nvls':
            sur = nvls_sur
        else:
            sur = tree_sur
        fec_enabled = r['fec'] > 0
        startup_us = r.get('startup_us', 15.0)
        pred = sur.predict(r['data_size'], r['num_gpus'], r['algorithm_full'], r['credits'],
                           ber=r['ber'], fec_enabled=fec_enabled, startup_us=startup_us)
        sur_preds.append(pred)
    sur_time = time.time() - sur_start

    # 4. Random Forest (tuned, log-target)
    # Latency spans several orders of magnitude (4KB–256MB), so we train on
    # log(y) and predict exp(pred). This prevents the model from ignoring small
    # configurations.
    try:
        from sklearn.ensemble import RandomForestRegressor
        rf = RandomForestRegressor(
            n_estimators=200, max_depth=None, min_samples_leaf=2,
            max_features='sqrt', n_jobs=-1, random_state=42)
        rf_start = time.time()
        rf.fit(X_train, np.log(y_train))
        rf_preds = np.exp(rf.predict(X_test))
        rf_time = time.time() - rf_start
        rf_available = True
    except ImportError:
        rf_preds = None
        rf_time = 0
        rf_available = False

    # 5. XGBoost (tuned, log-target)
    try:
        from xgboost import XGBRegressor
        xgb = XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=2,
            n_jobs=-1, random_state=42)
        xgb_start = time.time()
        xgb.fit(X_train, np.log(y_train))
        xgb_preds = np.exp(xgb.predict(X_test))
        xgb_time = time.time() - xgb_start
        xgb_available = True
    except ImportError:
        xgb_preds = None
        xgb_time = 0
        xgb_available = False

    # 6. MLP
    try:
        from sklearn.neural_network import MLPRegressor
        mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
        mlp_start = time.time()
        mlp.fit(X_train, y_train)
        mlp_preds = mlp.predict(X_test)
        mlp_time = time.time() - mlp_start
        mlp_available = True
    except ImportError:
        mlp_preds = None
        mlp_time = 0
        mlp_available = False

    # --- Compute metrics ---
    def compute_metrics(y_true, y_pred, name):
        valid = [(t, p) for t, p in zip(y_true, y_pred) if p is not None and p > 0 and t > 0]
        if not valid:
            return {'mape': float('inf'), 'p95_err': float('inf'), 'max_err': float('inf'), 'n': 0}
        y_t, y_p = np.array([v[0] for v in valid]), np.array([v[1] for v in valid])
        errs = np.abs(y_p - y_t) / y_t * 100
        return {
            'mape': np.mean(errs),
            'p95_err': np.percentile(errs, 95),
            'max_err': np.max(errs),
            'n': len(valid),
        }

    models = {
        'BW-only': (y_test, bw_preds, 0),
        'Phase-aware': (y_test, pa_preds, 0),
        'White-box': (y_test, sur_preds, sur_time),
    }
    if rf_available:
        models['RF'] = (y_test, rf_preds, rf_time)
    if xgb_available:
        models['XGBoost'] = (y_test, xgb_preds, xgb_time)
    if mlp_available:
        models['MLP'] = (y_test, mlp_preds, mlp_time)

    print(f"\n=== Model Comparison (test set, n={len(y_test)}) ===")
    model_metrics = {}
    for name, (yt, yp, rt) in models.items():
        m = compute_metrics(yt, yp, name)
        m['runtime_s'] = rt
        model_metrics[name] = m
        print(f"  {name}: MAPE={m['mape']:.1f}%, P95={m['p95_err']:.1f}%, "
              f"max={m['max_err']:.1f}%, runtime={rt:.3f}s, n={m['n']}")

    # --- Ranking accuracy ---
    def ranking_accuracy(y_true, y_pred, name):
        valid_idx = [i for i in range(len(y_true))
                     if y_pred[i] is not None and y_pred[i] > 0 and y_true[i] > 0]
        if len(valid_idx) < 2:
            return 0
        pairs = 0
        correct = 0
        n = len(valid_idx)
        for _ in range(min(1000, n * (n-1) // 2)):
            i, j = np.random.choice(valid_idx, 2, replace=False)
            true_order = y_true[i] < y_true[j]
            pred_order = y_pred[i] < y_pred[j]
            if true_order == pred_order:
                correct += 1
            pairs += 1
        return correct / pairs if pairs > 0 else 0

    print(f"\n=== Ranking Accuracy ===")
    for name in models:
        yt, yp, _ = models[name]
        ra = ranking_accuracy(list(yt), list(yp), name)
        model_metrics[name]['ranking_accuracy'] = ra
        print(f"  {name}: {ra:.3f}")

    # --- Extrapolation: leave-one-size-out ---
    all_sizes = sorted(set(r['data_size'] for r in completed))
    print(f"\n=== Leave-One-Size-Out Extrapolation ===")

    extrapolation_results = []
    for held_out_sz in all_sizes:
        train_idx_loso = [i for i in range(n) if completed[i]['data_size'] != held_out_sz]
        test_idx_loso = [i for i in range(n) if completed[i]['data_size'] == held_out_sz]

        if len(test_idx_loso) < 5:
            continue

        X_train_loso = X[train_idx_loso]
        y_train_loso = y[train_idx_loso]
        X_test_loso = X[test_idx_loso]
        y_test_loso = y[test_idx_loso]
        test_results_loso = [completed[i] for i in test_idx_loso]

        # White-box surrogate (no retraining needed — it's analytical)
        sur_preds_loso = []
        for r in test_results_loso:
            if r['algorithm_full'] == 'ring':
                sur = ring_sur
            elif r['algorithm_full'] == 'nvls':
                sur = nvls_sur
            else:
                sur = tree_sur
            fec_enabled = r['fec'] > 0
            startup_us = r.get('startup_us', 15.0)
            pred = sur.predict(r['data_size'], r['num_gpus'], r['algorithm_full'], r['credits'],
                               ber=r['ber'], fec_enabled=fec_enabled, startup_us=startup_us)
            sur_preds_loso.append(pred)

        sur_valid = [(t, p) for t, p in zip(y_test_loso, sur_preds_loso) if t > 0]
        sur_mape = np.mean([abs(p - t) / t * 100 for t, p in sur_valid]) if sur_valid else float('inf')

        # RF (trained without held_out_sz, log-target)
        if rf_available:
            rf_loso = RandomForestRegressor(
                n_estimators=200, max_depth=None, min_samples_leaf=2,
                max_features='sqrt', n_jobs=-1, random_state=42)
            rf_loso.fit(X_train_loso, np.log(y_train_loso))
            rf_preds_loso = np.exp(rf_loso.predict(X_test_loso))
            rf_valid = [(t, p) for t, p in zip(y_test_loso, rf_preds_loso) if p > 0 and t > 0]
            rf_mape = np.mean([abs(p - t) / t * 100 for t, p in rf_valid]) if rf_valid else float('inf')
        else:
            rf_mape = float('inf')

        # XGBoost (trained without held_out_sz, log-target)
        if xgb_available:
            xgb_loso = XGBRegressor(
                n_estimators=300, max_depth=6, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8, min_child_weight=2,
                n_jobs=-1, random_state=42)
            xgb_loso.fit(X_train_loso, np.log(y_train_loso))
            xgb_preds_loso = np.exp(xgb_loso.predict(X_test_loso))
            xgb_valid = [(t, p) for t, p in zip(y_test_loso, xgb_preds_loso) if p > 0 and t > 0]
            xgb_mape = np.mean([abs(p - t) / t * 100 for t, p in xgb_valid]) if xgb_valid else float('inf')
        else:
            xgb_mape = float('inf')

        sz_str = f"{held_out_sz/1024**2:.0f}MB" if held_out_sz >= 1024**2 else f"{held_out_sz}B"
        print(f"  Held-out {sz_str}: White-box={sur_mape:.1f}%, RF={rf_mape:.1f}%, XGBoost={xgb_mape:.1f}% (n={len(test_idx_loso)})")

        extrapolation_results.append({
            'held_out_size': held_out_sz,
            'surrogate_mape': sur_mape,
            'rf_mape': rf_mape,
            'xgb_mape': xgb_mape,
            'n_test': len(test_idx_loso),
        })

    # Average extrapolation MAPE — no clipping; report all errors honestly.
    # Previously filtered `< 1000` which silently dropped RF's worst-case
    # extrapolation errors (e.g. 3649% at 256MB held-out). We now report the
    # mean over ALL held-out sizes, plus median and max for robustness.
    sur_ext = [r['surrogate_mape'] for r in extrapolation_results]
    rf_ext = [r['rf_mape'] for r in extrapolation_results]
    xgb_ext = [r['xgb_mape'] for r in extrapolation_results]
    avg_sur_ext = np.mean(sur_ext) if sur_ext else float('inf')
    avg_rf_ext = np.mean(rf_ext) if rf_ext else float('inf')
    avg_xgb_ext = np.mean(xgb_ext) if xgb_ext else float('inf')
    med_sur_ext = np.median(sur_ext) if sur_ext else float('inf')
    med_rf_ext = np.median(rf_ext) if rf_ext else float('inf')
    med_xgb_ext = np.median(xgb_ext) if xgb_ext else float('inf')
    max_sur_ext = np.max(sur_ext) if sur_ext else float('inf')
    max_rf_ext = np.max(rf_ext) if rf_ext else float('inf')
    max_xgb_ext = np.max(xgb_ext) if xgb_ext else float('inf')
    print(f"\n  Avg extrapolation: White-box={avg_sur_ext:.1f}%, RF={avg_rf_ext:.1f}%, XGBoost={avg_xgb_ext:.1f}%")
    print(f"  Med extrapolation: White-box={med_sur_ext:.1f}%, RF={med_rf_ext:.1f}%, XGBoost={med_xgb_ext:.1f}%")
    print(f"  Max extrapolation: White-box={max_sur_ext:.1f}%, RF={max_rf_ext:.1f}%, XGBoost={max_xgb_ext:.1f}%")

    # Write extrapolation results
    ext_csv = Path(parsed_path).parent / "exp3_2_extrapolation.csv"
    with open(ext_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=['held_out_size', 'surrogate_mape', 'rf_mape', 'xgb_mape', 'n_test'])
        writer.writeheader()
        writer.writerows(extrapolation_results)

    # --- Figure: MAPE bar chart ---
    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(model_metrics.keys())
    mapes = [model_metrics[n]['mape'] for n in names]
    colors = ['gray', 'orange', 'green', 'blue', 'red', 'purple']
    bars = ax.bar(range(len(names)), mapes, color=colors[:len(names)])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylabel('MAPE (%)')
    ax.set_title('Exp 3.2: White-box vs ML Baselines')
    for bar, mape in zip(bars, mapes):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{mape:.1f}%', ha='center', va='bottom', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    fig.savefig(f"{FIG_DIR}/exp3_2_model_comparison.pdf", dpi=150, bbox_inches='tight')
    plt.close('all')
    print("Saved exp3_2_model_comparison.pdf")

    # --- Figure: Prediction vs ns-3 scatter ---
    fig, ax = plt.subplots(figsize=(7, 7))
    for name, color in [('White-box', 'green'), ('RF', 'blue'), ('XGBoost', 'red'), ('MLP', 'purple')]:
        if name not in models:
            continue
        yt, yp, _ = models[name]
        valid = [(t, p) for t, p in zip(yt, yp) if p is not None and p > 0 and t > 0]
        if valid:
            ax.scatter([v[0] for v in valid], [v[1] for v in valid],
                       c=color, alpha=0.5, s=10, label=name)

    max_val = y_test.max()
    for name in models:
        yt, yp, _ = models[name]
        valid = [p for t, p in zip(yt, yp) if p is not None and p > 0]
        if valid:
            max_val = max(max_val, max(valid))
    ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.5, label='Perfect')
    ax.set_xlabel('ns-3 Latency (µs)')
    ax.set_ylabel('Prediction (µs)')
    ax.set_title('Exp 3.2: Prediction vs Simulation')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.savefig(f"{FIG_DIR}/exp3_2_pred_vs_sim_comparison.pdf", dpi=150, bbox_inches='tight')
    plt.close('all')
    print("Saved exp3_2_pred_vs_sim_comparison.pdf")

    # Write evaluation results
    out_csv = Path(parsed_path).parent / "exp3_2_model_eval.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=['model', 'mape', 'p95_err', 'max_err', 'runtime_s', 'ranking_accuracy', 'n'])
        writer.writeheader()
        for name, m in model_metrics.items():
            writer.writerow({'model': name, **m})
    print(f"Evaluation: {out_csv}")

    print(f"\nFigures: {FIG_DIR}/")


if __name__ == "__main__":
    main()
