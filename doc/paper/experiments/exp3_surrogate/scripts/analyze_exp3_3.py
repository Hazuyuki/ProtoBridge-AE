#!/usr/bin/env python3
"""Analyze Exp 3.3: White-box Surrogate Generalization Tests.

Leave-one-out splits:
- Leave-one-topology-out (hold ring, test on ring; hold tree, test on tree)
- Leave-one-scale-out (hold 8-GPU, test on 8-GPU; hold 16-GPU, test on 16-GPU)
- Leave-high-BER-out (train on BER<=1e-8, test on BER>=1e-4)

For each split, compare White-box, RF, and XGBoost.
"""

import csv
import re
import sys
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


def compute_mape(y_true, y_pred):
    valid = [(t, p) for t, p in zip(y_true, y_pred)
             if p is not None and p > 0 and t > 0]
    if not valid:
        return float('inf')
    errs = [abs(p - t) / t * 100 for t, p in valid]
    return np.mean(errs)


def evaluate_whitebox(results, config_filter_test):
    """Evaluate white-box surrogate on test data (no training needed)."""
    ring_sur = make_ring_surrogate()
    tree_sur = make_tree_surrogate()
    nvls_sur = make_nvls_surrogate()
    test_data = [r for r in results if config_filter_test(r)]

    preds = []
    for r in test_data:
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
        preds.append(pred)

    y_true = [r['simTimeUs'] for r in test_data]
    mape = compute_mape(y_true, preds)
    return mape, preds


def evaluate_ml(results, config_filter_train, config_filter_test, model_cls, **kwargs):
    """Train ML model on filtered data, predict on test data."""
    train_data = [r for r in results if config_filter_train(r)]
    test_data = [r for r in results if config_filter_test(r)]

    X_train = np.array([make_feature_vector(r) for r in train_data])
    y_train = np.array([r['simTimeUs'] for r in train_data])
    X_test = np.array([make_feature_vector(r) for r in test_data])
    y_test = np.array([r['simTimeUs'] for r in test_data])

    model = model_cls(**kwargs)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mape = compute_mape(list(y_test), list(preds))
    return mape, preds


def main():
    parsed_path = sys.argv[1] if len(sys.argv) > 1 else \
        "doc/paper/experiments/exp3_surrogate/parsed/results.csv"
    out_dir = Path(FIG_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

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

    from sklearn.ensemble import RandomForestRegressor
    from xgboost import XGBRegressor

    # --- Generalization tests ---
    splits = {
        'leave-ring-out': {
            'train': lambda r: r['algorithm'] != 'rin',
            'test': lambda r: r['algorithm'] == 'rin',
        },
        'leave-tree-out': {
            'train': lambda r: r['algorithm'] != 'tre',
            'test': lambda r: r['algorithm'] == 'tre',
        },
        'leave-8gpu-out': {
            'train': lambda r: r['num_gpus'] != 8,
            'test': lambda r: r['num_gpus'] == 8,
        },
        'leave-16gpu-out': {
            'train': lambda r: r['num_gpus'] != 16,
            'test': lambda r: r['num_gpus'] == 16,
        },
        'leave-high-ber-out': {
            'train': lambda r: r['ber'] <= 1e-8,
            'test': lambda r: r['ber'] >= 1e-4,
        },
    }

    gen_results = []
    print(f"\n=== Generalization Tests ===")
    for split_name, filters in splits.items():
        train_data = [r for r in completed if filters['train'](r)]
        test_data = [r for r in completed if filters['test'](r)]
        n_train = len(train_data)
        n_test = len(test_data)

        if n_train < 10 or n_test < 10:
            print(f"  {split_name}: insufficient data (train={n_train}, test={n_test}), skipping")
            continue

        # White-box: no training, just predict (key advantage of analytical model)
        sur_mape, _ = evaluate_whitebox(completed, filters['test'])

        # ML models: need training data
        rf_mape, _ = evaluate_ml(completed, filters['train'], filters['test'],
                                 RandomForestRegressor, n_estimators=100, random_state=42, max_depth=10)
        xgb_mape, _ = evaluate_ml(completed, filters['train'], filters['test'],
                                  XGBRegressor, n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)

        print(f"  {split_name}: White-box={sur_mape:.1f}%, RF={rf_mape:.1f}%, XGB={xgb_mape:.1f}% (train={n_train}, test={n_test})")

        gen_results.append({
            'split': split_name,
            'surrogate_mape': sur_mape,
            'rf_mape': rf_mape,
            'xgb_mape': xgb_mape,
            'n_train': n_train,
            'n_test': n_test,
        })

    # --- Figure: Generalization bar chart ---
    fig, ax = plt.subplots(figsize=(10, 5))
    names = [r['split'] for r in gen_results]
    sur_mapes = [r['surrogate_mape'] for r in gen_results]
    rf_mapes = [r['rf_mape'] for r in gen_results]
    xgb_mapes = [r['xgb_mape'] for r in gen_results]

    x = np.arange(len(names))
    width = 0.25

    ax.bar(x - width, sur_mapes, width, label='White-box', color='green')
    ax.bar(x, rf_mapes, width, label='RF', color='blue')
    ax.bar(x + width, xgb_mapes, width, label='XGBoost', color='red')

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel('MAPE (%)')
    ax.set_title('Exp 3.3: Generalization (Leave-One-Out)')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    for i, (s, r, x_) in enumerate(zip(sur_mapes, rf_mapes, xgb_mapes)):
        for val, pos in [(s, x[i]-width), (r, x[i]), (x_, x[i]+width)]:
            if val < 500:
                ax.text(pos, val, f'{val:.1f}', ha='center', va='bottom', fontsize=6)

    fig.savefig(f"{FIG_DIR}/exp3_3_generalization.pdf", dpi=150, bbox_inches='tight')
    plt.close('all')
    print("Saved exp3_3_generalization.pdf")

    # Write results
    out_csv = Path(parsed_path).parent / "exp3_3_generalization.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            'split', 'surrogate_mape', 'rf_mape', 'xgb_mape', 'n_train', 'n_test'])
        writer.writeheader()
        writer.writerows(gen_results)
    print(f"Results: {out_csv}")


if __name__ == "__main__":
    main()
