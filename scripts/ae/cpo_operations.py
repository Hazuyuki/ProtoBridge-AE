"""Aggregate Figure 17 packet measurements by operation and optical link profile."""
import pandas as pd


def summarize_operations(tasks: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    completed = runs[runs.status.eq("ok")].copy()
    if len(completed) != len(runs):
        failed = runs[~runs.status.eq("ok")]
        raise RuntimeError(
            f"{len(failed)} packet runs failed: "
            f"{failed[['run_id', 'status']].to_dict('records')}"
        )
    summary = (
        completed.groupby("task_id", as_index=False)
        .agg(
            operation_time_us=("sim_time_us", "median"),
            operation_time_min_us=("sim_time_us", "min"),
            operation_time_max_us=("sim_time_us", "max"),
            retransmitted_packets=("retransmittedPackets", "sum"),
            wall_time_s=("wall_seconds", "sum"),
        )
        .merge(tasks, on="task_id", how="left")
    )
    summary["operation_time_per_mib_us"] = (
        summary.operation_time_us
        / (summary.size_bytes / float(1024**2))
    )
    baseline = summary[
        summary.profile.eq("oe_original_18x400g")
    ][["model", "component", "operation_time_us"]].rename(
        columns={"operation_time_us": "oe_operation_time_us"}
    )
    summary = summary.merge(
        baseline, on=["model", "component"], how="left"
    )
    summary["speedup_vs_oe"] = (
        summary.oe_operation_time_us / summary.operation_time_us
    )
    summary["latency_normalized_to_oe"] = (
        summary.operation_time_us / summary.oe_operation_time_us
    )
    return summary.sort_values(["model", "component", "profile"])
