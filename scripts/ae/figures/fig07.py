#!/usr/bin/env python3
"""Compute latency-bandwidth and surrogate MAPE from the AllReduce packet runs."""
import sys
from common import SURROGATE, options


if __name__ == "__main__":
    args = options(7, __doc__, packet_inputs=True)
    import pandas as pd
    sys.path.insert(0, str(SURROGATE))
    from paper_plot_inputs import load_configs

    src = args.packet_inputs
    configs = pd.DataFrame(load_configs(src / "allreduce.csv", src / "alltoall.csv"))
    ar = configs[configs.collective == "allreduce"].copy()
    for label, field in (("latency_bandwidth_mape_pct", "lbw_us"), ("surrogate_mape_pct", "surrogate_us")):
        ar[label] = 100 * (ar[field] / ar.actual_us - 1).abs()
    for key in ("algo", "data_size"):
        summary = ar.groupby(key).agg(configurations=("actual_us", "size"),
            latency_bandwidth_mape_pct=("latency_bandwidth_mape_pct", "mean"),
            surrogate_mape_pct=("surrogate_mape_pct", "mean"))
        summary.to_csv(args.dest / f"{key}.csv")
        print(summary)
