#!/usr/bin/env python3
"""Compare analytical predictions and measured packet latencies for FEC-enabled configurations."""
import json
import sys
from common import SURROGATE, options


if __name__ == "__main__":
    args = options(11, __doc__, packet_inputs=True)
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(SURROGATE))
    from paper_plot_inputs import load_configs

    src = args.packet_inputs
    rows = pd.DataFrame(load_configs(src / "allreduce.csv", src / "alltoall.csv"))
    rows = rows[rows.fec == 1].copy()
    rows["ape_pct"] = 100 * (rows.surrogate_us / rows.actual_us - 1).abs()
    rows.to_csv(args.dest / "predictions.csv", index=False)
    groups = rows.groupby(["num_gpus", "data_size"])
    for field in ("actual_us", "surrogate_us"):
        rows[f"{field}_rank"] = groups[field].rank(method="average")
    rows[["config_id", "num_gpus", "data_size", "actual_us_rank", "surrogate_us_rank"]].to_csv(
        args.dest / "ranks.csv", index=False)

    actual = rows.actual_us.to_numpy()
    predicted = rows.surrogate_us.to_numpy()
    pairs = correct = 0
    for i in range(len(rows)):
        da = np.sign(actual[i + 1:] - actual[i])
        dp = np.sign(predicted[i + 1:] - predicted[i])
        comparable = (da != 0) & (dp != 0)
        pairs += np.count_nonzero(comparable)
        correct += np.count_nonzero(comparable & (da == dp))
    summary = dict(configurations=len(rows), mape_pct=rows.ape_pct.mean(),
                   p95_ape_pct=rows.ape_pct.quantile(.95), correct_pairs=correct,
                   comparable_pairs=pairs, ranking_accuracy_pct=100 * correct / pairs)
    (args.dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
