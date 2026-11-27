#!/usr/bin/env python3
"""B4: Compute conformal epsilon from the 8-GPU held-out calibration set.

Reads conformal_calibration_set.csv (300 runs = 60 unique configs x 5 identical
seeds, since BER=0 makes ns-3 deterministic).

Steps:
  1. Deduplicate to 60 unique (topology, collective, size) configs (mean of 5 seeds).
  2. 70/30 split: 42 train, 18 held-out (deterministic shuffle by seed=42).
  3. Fit a simple log-linear surrogate: log(latency) ~ topology + collective + log(size).
  4. Predict on held-out, compute absolute relative error |pred - actual| / actual.
  5. epsilon = 90th percentile of held-out errors.
  6. Emit epsilon + diagnostics.

Output: doc/paper/experiments/exp4_dse/conformal_epsilon.json
"""
import csv, json, math, os, random, sys
from collections import defaultdict

NS3 = "/share_data/zhuyu/ns-3.47"
IN_CSV = f"{NS3}/doc/paper/experiments/exp4_dse/conformal_calibration_set.csv"
OUT_JSON = f"{NS3}/doc/paper/experiments/exp4_dse/conformal_epsilon.json"


def load_unique_configs():
    """Return list of {topology, collective, dataSizeBytes, simTimeUs} (mean of 5 seeds)."""
    rows = list(csv.DictReader(open(IN_CSV)))
    groups = defaultdict(list)
    for r in rows:
        key = (r["topology"], r["collective"], int(r["dataSizeBytes"]))
        groups[key].append(float(r["simTimeUs"]))
    configs = []
    for (topo, coll, sz), times in sorted(groups.items()):
        configs.append({
            "topology": topo,
            "collective": coll,
            "dataSizeBytes": sz,
            "simTimeUs": sum(times) / len(times),
        })
    return configs


def featurize(cfg, topo_index, coll_index):
    """Feature vector: [one-hot topo (4), one-hot coll (3), log2(size_bytes)]."""
    x = [0.0] * (len(topo_index) + len(coll_index) + 1)
    x[topo_index[cfg["topology"]]] = 1.0
    x[coll_index[cfg["collective"]]] = 1.0
    x[-1] = math.log2(cfg["dataSizeBytes"])
    return x


def fit_linear_regression(X, y, ridge=1e-6):
    """Ordinary least squares with small ridge for numerical stability."""
    n, d = len(X), len(X[0])
    # Add bias term
    Xb = [[1.0] + row for row in X]
    # XtX
    XtX = [[0.0] * (d + 1) for _ in range(d + 1)]
    for i in range(d + 1):
        for j in range(d + 1):
            s = 0.0
            for k in range(n):
                s += Xb[k][i] * Xb[k][j]
            XtX[i][j] = s + (ridge if i == j else 0.0)
    Xty = [0.0] * (d + 1)
    for i in range(d + 1):
        s = 0.0
        for k in range(n):
            s += Xb[k][i] * y[k]
        Xty[i] = s
    # Solve XtX * beta = Xty via Gaussian elimination
    beta = [v for v in Xty]
    A = [row[:] for row in XtX]
    for i in range(d + 1):
        # Pivot
        max_row = i
        for k in range(i + 1, d + 1):
            if abs(A[k][i]) > abs(A[max_row][i]):
                max_row = k
        A[i], A[max_row] = A[max_row], A[i]
        beta[i], beta[max_row] = beta[max_row], beta[i]
        if abs(A[i][i]) < 1e-12:
            continue
        for k in range(i + 1, d + 1):
            factor = A[k][i] / A[i][i]
            for j in range(i, d + 1):
                A[k][j] -= factor * A[i][j]
            beta[k] -= factor * beta[i]
    # Back-substitute
    for i in range(d, -1, -1):
        for k in range(i + 1, d + 1):
            beta[i] -= A[i][k] * beta[k]
        if abs(A[i][i]) > 1e-12:
            beta[i] /= A[i][i]
    return beta


def predict(beta, x):
    return beta[0] + sum(beta[i + 1] * v for i, v in enumerate(x))


def main():
    configs = load_unique_configs()
    print(f"Loaded {len(configs)} unique configs from {IN_CSV}")

    topo_index = {t: i for i, t in enumerate(sorted({c["topology"] for c in configs}))}
    coll_index = {c: i for i, c in enumerate(sorted({c["collective"] for c in configs}))}
    print(f"Topologies: {list(topo_index)}")
    print(f"Collectives: {list(coll_index)}")

    # Deterministic 70/30 split (seed=42)
    rng = random.Random(42)
    indices = list(range(len(configs)))
    rng.shuffle(indices)
    n_train = int(0.7 * len(configs))
    train_idx = sorted(indices[:n_train])
    held_idx = sorted(indices[n_train:])
    print(f"Split: {n_train} train, {len(held_idx)} held-out")

    # Per-group log-linear surrogate: log2(latency) = alpha[g] + beta[g] * log2(size)
    # where g = (topology, collective). Fall back to global slope if group has < 2 train points.
    train_by_group = defaultdict(list)
    for i in train_idx:
        g = (configs[i]["topology"], configs[i]["collective"])
        train_by_group[g].append((math.log2(configs[i]["dataSizeBytes"]),
                                  math.log2(configs[i]["simTimeUs"])))

    # Global slope (pooled) for fallback
    all_x = [px for g in train_by_group for px in train_by_group[g]]
    if all_x:
        global_alpha, global_beta = fit_simple_linear(all_x)
    else:
        global_alpha, global_beta = 0.0, 1.0

    group_params = {}
    for g, pts in train_by_group.items():
        if len(pts) >= 2:
            a, b = fit_simple_linear(pts)
        else:
            # Single point: use global slope, solve for intercept
            if pts:
                a = pts[0][1] - global_beta * pts[0][0]
                b = global_beta
            else:
                a, b = global_alpha, global_beta
        group_params[g] = (a, b)

    # Predict on held-out
    errors = []
    print("\n=== Held-out predictions (per-group log-linear) ===")
    print(f"{'topology':14s} {'coll':4s} {'size':7s} {'actual_us':>12s} {'pred_us':>12s} {'err%':>7s}")
    for i in held_idx:
        g = (configs[i]["topology"], configs[i]["collective"])
        a, b = group_params.get(g, (global_alpha, global_beta))
        log_pred = a + b * math.log2(configs[i]["dataSizeBytes"])
        pred_us = 2 ** log_pred
        actual_us = configs[i]["simTimeUs"]
        rel_err = abs(pred_us - actual_us) / actual_us
        errors.append(rel_err)
        sz_label = f"{configs[i]['dataSizeBytes'] // 1048576}MB"
        print(f"{configs[i]['topology']:14s} {configs[i]['collective']:4s} {sz_label:7s} "
              f"{actual_us:12.1f} {pred_us:12.1f} {100*rel_err:6.1f}%")

    errors.sort()
    epsilon_90 = errors[int(0.9 * len(errors))] if len(errors) > 1 else errors[0]
    epsilon_75 = errors[int(0.75 * len(errors))] if len(errors) > 1 else errors[0]
    mape = sum(errors) / len(errors)

    print(f"\n=== Conformal epsilon ===")
    print(f"MAPE (mean): {100*mape:.1f}%")
    print(f"75th pct:    {100*epsilon_75:.1f}%")
    print(f"90th pct:    {100*epsilon_90:.1f}%  <- initial epsilon")
    print(f"Max error:   {100*max(errors):.1f}%")

    out = {
        "n_configs_total": len(configs),
        "n_train": n_train,
        "n_held_out": len(held_idx),
        "split_seed": 42,
        "mape": mape,
        "epsilon_75": epsilon_75,
        "epsilon_90": epsilon_90,
        "max_error": max(errors),
        "initial_epsilon": epsilon_90,
        "surrogate": "per-group log-linear (alpha[g] + beta[g]*log2(size), g=(topo,coll))",
        "note": "8-GPU conformal calibration set; initial epsilon for DSE Stage 1. "
                "Not a formal 128-GPU coverage bound (exchangeability does not hold). "
                "Stage 3 recalibration on 500 sampled 128-GPU configs gives the defensible bound.",
        "held_out_errors": [float(e) for e in errors],
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {OUT_JSON}")


def fit_simple_linear(pts):
    """Fit y = a + b*x via OLS for list of (x, y) tuples."""
    n = len(pts)
    if n == 0:
        return 0.0, 1.0
    if n == 1:
        return pts[0][1], 1.0
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] * p[0] for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    denom = n * sxx - sx * sx
    if abs(denom) < 1e-12:
        return sy / n, 1.0
    b = (n * sxy - sx * sy) / denom
    a = (sy - b * sx) / n
    return a, b


if __name__ == "__main__":
    main()
