#!/usr/bin/env python3
"""Search the original Fig. 14 candidate space and select the GLM-5.2 G1 endpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

REFERENCE = Path(__file__).resolve().parents[2] / "artifacts/paper/fig14"
DESIGN = ["model", "spec_id", "context", "batch", "strategy", "prefill_batch", "decode_batch",
          "pcp", "dcp", "moe_backend", "pool_tier", "pool_nodes", "pool_content", "pool_fanout"]
METRICS = ["ttft_us", "tpot_us", "interactivity_per_s", "tgs_tok_s"]


def partition_candidates(case, out):
    candidates = pd.read_csv(case.DEFAULT_INPUT, dtype=str, keep_default_na=False)
    candidates["pool_nodes"] = candidates.pool_nodes.astype(int)
    eligible = case._valid_design_candidates(candidates)
    jobs = []
    for model, group in eligible[eligible.context.eq("1m")].groupby("model"):
        # Canonicalize over the full topology set before partitioning. Keep all
        # parallelism choices for an outer design in the same model invocation.
        topologies = case.canonical_specs(group.spec_id.unique())
        group = group[group.spec_id.isin(topologies)]
        bundles = group.groupby(case.PARALLELISM_OPTIMIZATION_KEYS, sort=False).groups.values()
        partitions = [[] for _ in range(8)]
        for indices in sorted(bundles, key=len, reverse=True):
            min(partitions, key=len).extend(indices)
        for index, rows in enumerate(partitions):
            if rows:
                job = out / "search" / model / str(index)
                job.mkdir(parents=True, exist_ok=True)
                candidates.loc[sorted(rows)].to_csv(job / "input.csv", index=False)
                jobs.append(job)
    return jobs


def run_partition(source, job):
    argv = [sys.executable, str(source / "scripts/run_case1_h200_surrogate.py"),
            "--input", str(job / "input.csv"), "--output", str(job / "results.parquet"),
            "--plot-points", str(job / "points.csv.gz"), "--frontier", str(job / "frontier.csv"),
            "--summary", str(job / "summary.json"), "--input-tokens", "8192",
            "--kv-context-tokens", "1048576", "--output-tokens", "1024"]
    (job / "command.json").write_text(json.dumps(argv, indent=2) + "\n")
    with (job / "run.log").open("w") as stream:
        subprocess.run(argv, cwd=source, stdout=stream, stderr=subprocess.STDOUT, check=True)
    print(f"Finished {job.parent.name}/{job.name}", flush=True)


def select_g1(designs, frontier):
    def active_pool(rows):
        return (rows.pool_tier != "none") & (rows.pool_content != "none") & (rows.pool_storage_gb > 0)

    glm = designs[designs.model == "glm-5.2"]
    no_pool = glm[~active_pool(glm)]
    baseline = no_pool.loc[no_pool.tgs_tok_s.idxmax()]
    winners = frontier[(frontier.model == "glm-5.2") & active_pool(frontier)
                       & (frontier.interactivity_per_s > baseline.interactivity_per_s)]
    g1 = winners.loc[winners.tgs_tok_s.idxmax()]
    columns = ["spec_id", "strategy", "pool_tier", "pool_nodes", "interactivity_per_s", "tgs_tok_s"]
    selected = pd.DataFrame([g1, baseline])[columns].copy()
    selected.insert(0, "point", ["G1", "no-pool maximum"])
    selected["spec_id"] = selected.spec_id.str.removesuffix("_h200_18x200")
    return selected


def count_matches(rows, reference_name):
    expected = pd.read_csv(REFERENCE / reference_name).set_index(DESIGN)[METRICS].sort_index()
    actual = rows.set_index(DESIGN)[METRICS].sort_index()
    if not actual.index.equals(expected.index):
        raise ValueError(f"Figure 14 design identities differ from {reference_name}")
    return int(np.isclose(actual, expected, rtol=1e-9, atol=1e-9).all(axis=1).sum())


def summarize(case, out, jobs):
    designs = pd.concat([pd.read_csv(job / "points.csv.gz") for job in jobs], ignore_index=True)
    frontier = pd.concat([case._upper_right_frontier(group) for _, group in designs.groupby("model")])
    designs.to_csv(out / "designs.csv", index=False)
    frontier.to_csv(out / "frontier.csv", index=False)
    select_g1(designs, frontier).to_csv(out / "g1-selected.csv", index=False)
    feasible = {}
    for job in jobs:
        counts = json.loads((job / "summary.json").read_text())["one_million_context_feasible"]
        for model, count in counts.items():
            feasible[model] = feasible.get(model, 0) + count
    # Compare only after the complete search and both endpoint selections.
    measured = count_matches(designs, "plot-points.csv.gz")
    frontier_matches = count_matches(frontier, "frontier.csv")
    reference = json.loads((REFERENCE / "summary.json").read_text())
    summary = dict(feasible_before_optimization=feasible, total_feasible=sum(feasible.values()),
                   selected_designs=len(designs), feasible_designs=int(designs.status.eq("ok").sum()),
                   frontier_points=len(frontier), matching_all_four_metrics=measured,
                   reference_frontier_points=reference["frontier_points"], matching_frontier_points=frontier_matches)
    (out / "sweep-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
    if (feasible != reference["one_million_context_feasible"]
            or measured != reference["optimized_points"] or frontier_matches != reference["frontier_points"]):
        raise ValueError("Figure 14 search measurements differ from the original sweep")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    source, out = args.source.resolve(), args.output.resolve()
    sys.path.insert(0, str(source / "scripts"))
    import run_case1_h200_surrogate as case

    jobs = partition_candidates(case, out)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_partition, source, job) for job in jobs]
        for future in futures:
            future.result()
    summarize(case, out, jobs)


if __name__ == "__main__":
    main()
