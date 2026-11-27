#!/usr/bin/env python3
"""Fit the Figure 12 models on the original grouped holdout and evaluate holdouts and candidate budgets."""
import os
import sys

from common import PAPER, SURROGATE, options


def main():
    args = options(12, __doc__, packet_inputs=True)
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(SURROGATE))
    from paper_plot_inputs import load_configs
    from surrogate_evaluation import budget_at_fraction, feats, fit_predict, make_tasks, paper_holdout_indices, rank_global, rank_within

    src = args.packet_inputs
    configs = load_configs(src / "allreduce.csv", src / "alltoall.csv")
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
    split.to_csv(args.dest / "split.csv", index=False)
    detail = data.iloc[held_out][["config_id", "actual_us"]].copy()
    for name, values in predictions.items():
        detail[name + "_us"] = np.asarray(values, dtype=np.float64)
    detail.to_csv(args.dest / "test-predictions.csv", index=False)

    rank_columns = ["collective", "algo", "num_gpus", "data_size", "ber"]
    rank_groups = list(data.iloc[held_out][rank_columns].itertuples(index=False, name=None))
    metrics = []
    for name, values in predictions.items():
        global_pct, pairs, correct = rank_global(values, observed)
        within_pct, within_pairs, within_correct, ties = rank_within(values, observed, rank_groups)
        metrics.append(dict(model=name, n_train=len(training), n_test=len(held_out),
            mape_pct=100 * np.mean(np.abs(values / observed - 1)),
            global_rank_pct=global_pct, comparable_pairs=pairs, correct_pairs=correct,
            within_group_rank_pct=within_pct, within_group_pairs=within_pairs,
            within_group_correct=within_correct, within_group_prediction_ties=ties))
    # The original output is read only to check the newly fitted model errors.
    original = pd.read_csv(PAPER / "fig12/plotdata_panel_a.csv").set_index("model").mape_pct
    original = original.rename(index={"RF": "Random forest", "Lat.-BW": "Latency-bandwidth"})
    accuracy = pd.DataFrame(metrics)
    accuracy["original_mape_pct"] = original.loc[accuracy.model].to_numpy()
    accuracy["matches_original_2dp"] = accuracy.mape_pct.round(2) == accuracy.original_mape_pct
    accuracy.to_csv(args.dest / "accuracy.csv", index=False)

    holdouts = []
    for label, mask in (("ring", data.algo == "ring"), ("tree", data.algo == "tree"),
                        ("AllToAll", data.collective == "alltoall"), ("8 GPUs", data.num_gpus == 8),
                        ("high BER", data.ber >= 1e-4)):
        train, test = np.flatnonzero(~mask), np.flatnonzero(mask)
        for name in predictions:
            values = fit_predict(name, X, y, train, test) if name in models else analytical[name][test]
            holdouts.append(dict(held_out=label, model=name, n_train=len(train), n_test=len(test),
                                 mape_pct=100 * np.mean(np.abs(values / y[test] - 1))))
    pd.DataFrame(holdouts).to_csv(args.dest / "holdouts.csv", index=False)

    tasks = make_tasks(configs)
    budgets = []
    for name, field in (("Surrogate", "surrogate_us"), ("Latency-bandwidth", "lbw_us")):
        for percent in range(2, 101):
            realized, guaranteed, expected = budget_at_fraction(tasks, field, percent / 100)
            budgets.append(dict(model=name, target_budget_pct=percent, realized_budget_pct=100 * realized,
                guaranteed_zero_regret_pct=100 * guaranteed, expected_zero_regret_pct=100 * expected))
    budgets = pd.DataFrame(budgets)
    budgets.to_csv(args.dest / "budgets.csv", index=False)
    summary = budgets[budgets.guaranteed_zero_regret_pct == 100].groupby("model").realized_budget_pct.min()
    summary.to_csv(args.dest / "budget-summary.csv", header=["zero_regret_budget_pct"])
    print(f"Figure 12(a): {len(training)} training and {len(held_out)} test configurations. Results in {args.dest}")


if __name__ == "__main__":
    main()
