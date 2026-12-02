"""Evaluate the latency models on the packet measurements used in Figures 7, 11 and 12."""
import json
import math
from collections import defaultdict
from statistics import mean

import numpy as np
import pandas as pd

from paper_plot_inputs import AR_PAT, latency_bandwidth_us
from reproduce import save_csv
from surrogate_evaluation import (
    budget_at_fraction, feats, fit_predict, make_tasks, paper_holdout_indices, rank_global, rank_within,
)
from whitebox_surrogate_v2 import make_surrogate


def allreduce_errors(rows, selected, dest):
    by_seed = {row["config_id"]: row for row in rows}
    if len(by_seed) != len(rows):
        raise ValueError("Duplicate packet seed")
    groups = defaultdict(list)
    for key in sorted(selected):
        row = by_seed.get(key)
        if row is None or row["status"] != "complete":
            raise ValueError(f"Missing completed Figure 7 packet measurement for {key}")
        latency = float(row["simTimeUs"])
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError(f"Invalid Figure 7 packet latency for {key}: {latency}")
        groups[key.rsplit("_r", 1)[0]].append(row)

    models = {name: make_surrogate(name) for name in ("ring", "tree", "nvls")}
    points = []
    for config_id, seeds in groups.items():
        row = seeds[0]
        n, name, size, ber, fec, llr, credits, _ = AR_PAT.fullmatch(row["config_id"]).groups()
        algo = {"rin": "ring", "tre": "tree", "nvl": "nvls"}[name]
        size, gpus = int(size), int(n)
        actual = mean(float(seed["simTimeUs"]) for seed in seeds)
        startup = float(row["startupLLNs"]) / 1000
        predicted = models[algo].predict(size, gpus, algo, int(credits), ber=float(ber),
                                         fec_enabled=bool(int(fec)), llr_enabled=bool(int(llr)),
                                         startup_us=startup)
        baseline = latency_bandwidth_us(size, gpus, algo)
        points.append(dict(config_id=config_id, algo=algo, data_size=size, actual_us=actual,
                           latency_bandwidth_us=baseline, surrogate_us=predicted,
                           latency_bandwidth_ape_pct=100 * abs(baseline / actual - 1),
                           surrogate_ape_pct=100 * abs(predicted / actual - 1)))
    save_csv(dest / "predictions.csv", points)
    for key in ("algo", "data_size"):
        by_key = defaultdict(list)
        for point in points:
            by_key[point[key]].append(point)
        result = [
            {key: value,
             "latency_bandwidth_mape_pct": mean(p["latency_bandwidth_ape_pct"] for p in members),
             "surrogate_mape_pct": mean(p["surrogate_ape_pct"] for p in members)}
            for value, members in sorted(by_key.items())
        ]
        save_csv(dest / f"{key}.csv", result)


def fec_latency_and_ranking(configs, dest):
    dest.mkdir(parents=True, exist_ok=True)
    rows = pd.DataFrame(configs)
    rows = rows[rows.fec == 1].copy()
    rows["ape_pct"] = 100 * (rows.surrogate_us / rows.actual_us - 1).abs()
    rows.to_csv(dest / "predictions.csv", index=False)
    groups = rows.groupby(["num_gpus", "data_size"])
    for field in ("actual_us", "surrogate_us"):
        rows[f"{field}_rank"] = groups[field].rank(method="average")
    rows[["config_id", "num_gpus", "data_size", "actual_us_rank", "surrogate_us_rank"]].to_csv(
        dest / "ranks.csv", index=False)

    actual = rows.actual_us.to_numpy()
    predicted = rows.surrogate_us.to_numpy()
    pairs = correct = 0
    for i in range(len(rows)):
        da = np.sign(actual[i + 1:] - actual[i])
        dp = np.sign(predicted[i + 1:] - predicted[i])
        comparable = (da != 0) & (dp != 0)
        pairs += np.count_nonzero(comparable)
        correct += np.count_nonzero(comparable & (da == dp))
    summary = dict(mape_pct=rows.ape_pct.mean(),
                   p95_ape_pct=rows.ape_pct.quantile(.95), correct_pairs=correct,
                   comparable_pairs=pairs, ranking_accuracy_pct=100 * correct / pairs)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def evaluate_model_baselines(configs, dest, reference):
    dest.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(configs)
    if data.config_id.duplicated().any():
        raise ValueError("Expected one seed mean per configuration")
    X = np.array([feats(c) for c in configs])
    y = data.actual_us.to_numpy()
    models = ["Random forest", "XGBoost", "MLP"]
    training, held_out = paper_holdout_indices(configs)
    observed = y[held_out]
    analytical = {"Surrogate": data.surrogate_us.to_numpy(), "Latency-bandwidth": data.lbw_us.to_numpy()}
    predictions = {name: values[held_out] for name, values in analytical.items()}
    for name in models:
        predictions[name] = fit_predict(name, X, y, training, held_out)

    # Preserve both row orders: fitting a seeded forest also depends on training order.
    split = pd.concat([data.iloc[idx][["config_id"]].assign(partition=part)
                       for part, idx in (("train", training), ("test", held_out))])
    split.to_csv(dest / "split.csv", index=False)
    detail = data.iloc[held_out][["config_id", "actual_us"]].copy()
    for name, values in predictions.items():
        detail[name + "_us"] = np.asarray(values, dtype=np.float64)
    detail.to_csv(dest / "test-predictions.csv", index=False)

    rank_columns = ["collective", "algo", "num_gpus", "data_size", "ber"]
    rank_groups = list(data.iloc[held_out][rank_columns].itertuples(index=False, name=None))
    metrics = []
    for name, values in predictions.items():
        global_pct, pairs, correct = rank_global(values, observed)
        within_pct, within_pairs, within_correct, ties = rank_within(values, observed, rank_groups)
        metrics.append(dict(model=name,
            mape_pct=100 * np.mean(np.abs(values / observed - 1)),
            global_rank_pct=global_pct, comparable_pairs=pairs, correct_pairs=correct,
            within_group_rank_pct=within_pct, within_group_pairs=within_pairs,
            within_group_correct=within_correct, within_group_prediction_ties=ties))
    # The original output is read only to check the newly fitted model errors.
    original = pd.read_csv(reference).set_index("model").mape_pct
    original = original.rename(index={"RF": "Random forest", "Lat.-BW": "Latency-bandwidth"})
    accuracy = pd.DataFrame(metrics)
    accuracy["original_mape_pct"] = original.loc[accuracy.model].to_numpy()
    accuracy["matches_original_2dp"] = accuracy.mape_pct.round(2) == accuracy.original_mape_pct
    accuracy.to_csv(dest / "accuracy.csv", index=False)

    holdouts = []
    for label, mask in (("ring", data.algo == "ring"), ("tree", data.algo == "tree"),
                        ("AllToAll", data.collective == "alltoall"), ("8 GPUs", data.num_gpus == 8),
                        ("high BER", data.ber >= 1e-4)):
        train, test = np.flatnonzero(~mask), np.flatnonzero(mask)
        for name in predictions:
            values = fit_predict(name, X, y, train, test) if name in models else analytical[name][test]
            holdouts.append(dict(held_out=label, model=name,
                                 mape_pct=100 * np.mean(np.abs(values / y[test] - 1))))
    pd.DataFrame(holdouts).to_csv(dest / "holdouts.csv", index=False)

    tasks = make_tasks(configs)
    budgets = []
    for name, field in (("Surrogate", "surrogate_us"), ("Latency-bandwidth", "lbw_us")):
        for percent in range(2, 101):
            realized, guaranteed, expected = budget_at_fraction(tasks, field, percent / 100)
            budgets.append(dict(model=name, target_budget_pct=percent, realized_budget_pct=100 * realized,
                guaranteed_zero_regret_pct=100 * guaranteed, expected_zero_regret_pct=100 * expected))
    budgets = pd.DataFrame(budgets)
    budgets.to_csv(dest / "budgets.csv", index=False)
    summary = budgets[budgets.guaranteed_zero_regret_pct == 100].groupby("model").realized_budget_pct.min()
    summary.to_csv(dest / "budget-summary.csv", header=["zero_regret_budget_pct"])
