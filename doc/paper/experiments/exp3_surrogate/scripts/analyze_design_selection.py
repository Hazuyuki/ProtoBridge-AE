#!/usr/bin/env python3
"""Measure how latency models affect protocol-configuration selection.

Each selection task fixes only the communication workload: collective,
participant count, and message size.  The candidates span collective schedule,
credit depth, FEC, link-level retransmission, and BER.  A model first ranks the
full candidate set; completed ProtoBridge runs then select the fastest
candidate within a fixed-size shortlist.

When candidates receive the same prediction, the analysis computes exact
winner-retention probability under a uniform ordering of the tied candidates.
This exposes the ambiguity of a model that omits a candidate dimension without
using an arbitrary favorable or unfavorable tie order.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO = Path(__file__).resolve().parents[5]
EXPERIMENT_DIR = REPO / "doc/paper/experiments/exp3_surrogate"
RESULTS_CSV = EXPERIMENT_DIR / "parsed/results.csv"
OUT_CSV = EXPERIMENT_DIR / "parsed/exp3_design_selection_curve.csv"
OUT_JSON = EXPERIMENT_DIR / "parsed/exp3_design_selection_summary.json"
OUT_FIG = EXPERIMENT_DIR / "figures/exp3_design_selection.pdf"

sys.path.insert(0, str(REPO / "doc/paper/experiments"))
from whitebox_surrogate_v2 import (  # noqa: E402
    make_h200_nvls_theory,
    make_h200_ring_theory,
    make_h200_tree_theory,
)


CONFIG_RE = re.compile(
    r"e3_n(\d+)_(\w+)_s(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)_r(\d+)"
)


def load_configurations(path: Path) -> list[dict[str, object]]:
    """Aggregate repeated seeds into one latency per configuration."""
    runs: dict[str, list[tuple[dict[str, str], re.Match[str]]]] = defaultdict(list)
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            match = CONFIG_RE.fullmatch(row.get("config_id", ""))
            sim_time = float(row.get("simTimeUs") or 0.0)
            if match is None or row.get("status") != "complete" or sim_time <= 0:
                continue
            base_id = re.sub(r"_r\d+$", "", row["config_id"])
            runs[base_id].append((row, match))

    surrogate = {
        "rin": make_h200_ring_theory(),
        "tre": make_h200_tree_theory(),
        "nvl": make_h200_nvls_theory(),
    }
    configurations: list[dict[str, object]] = []
    for config_id, repeated in sorted(runs.items()):
        row, match = repeated[0]
        num_gpus, algorithm, data_size, ber, fec, llr, credits, _ = match.groups()
        num_gpus = int(num_gpus)
        data_size = int(data_size)
        ber = float(ber)
        fec = int(fec)
        llr = int(llr)
        credits = int(credits)
        actual_us = float(np.mean([float(item[0]["simTimeUs"]) for item in repeated]))

        # This is the latency-bandwidth baseline used by analyze_exp3_2.py.
        bandwidth_gbps = 170.0 if algorithm == "rin" else 850.0
        wire_bytes = (
            data_size * (num_gpus - 1) / num_gpus
            if algorithm == "rin"
            else data_size
        )
        latency_bandwidth_us = 15.0 + wire_bytes / (bandwidth_gbps / 8.0 * 1000.0)

        startup_us = float(row.get("startupLLNs") or 15000.0) / 1000.0
        surrogate_us = surrogate[algorithm].predict(
            data_size,
            num_gpus,
            row.get("algorithm", "ring"),
            credits,
            ber=ber,
            fec_enabled=fec > 0,
            llr_enabled=llr > 0,
            startup_us=startup_us,
        )
        configurations.append(
            {
                "config_id": config_id,
                "collective": row.get("collective", "allreduce"),
                "num_gpus": num_gpus,
                "data_size": data_size,
                "ber": ber,
                "algorithm": algorithm,
                "fec": fec,
                "llr": llr,
                "credits": credits,
                "actual_us": actual_us,
                "latency_bandwidth_us": latency_bandwidth_us,
                "surrogate_us": surrogate_us,
                "num_seeds": len(repeated),
            }
        )
    return configurations


def make_tasks(configurations: list[dict[str, object]]) -> list[list[dict[str, object]]]:
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    for config in configurations:
        key = (
            config["collective"],
            config["num_gpus"],
            config["data_size"],
        )
        grouped[key].append(config)
    return [grouped[key] for key in sorted(grouped)]


def probability_at_least_one(total: int, winners: int, draws: int) -> float:
    """Probability that a uniform sample contains at least one winner."""
    if winners <= 0 or draws <= 0:
        return 0.0
    if draws > total - winners:
        return 1.0
    return 1.0 - math.comb(total - winners, draws) / math.comb(total, draws)


def evaluate_budget(
    tasks: list[list[dict[str, object]]], model_column: str, target_fraction: float
) -> dict[str, float]:
    budget_fractions = []
    shortlist_sizes = []
    expected_recall = []
    guaranteed_recall = []
    possible_recall = []

    for candidates in tasks:
        requested = max(1, math.ceil(target_fraction * len(candidates)))
        scores = np.asarray([float(candidate[model_column]) for candidate in candidates])
        cutoff = float(np.partition(scores, requested - 1)[requested - 1])
        tolerance = max(1e-9, abs(cutoff) * 1e-10)
        lower = [
            candidate
            for candidate in candidates
            if float(candidate[model_column]) < cutoff - tolerance
        ]
        tied = [
            candidate
            for candidate in candidates
            if abs(float(candidate[model_column]) - cutoff) <= tolerance
        ]
        tied_slots = requested - len(lower)

        optimum = min(float(candidate["actual_us"]) for candidate in candidates)
        optimal = [
            candidate
            for candidate in candidates
            if abs(float(candidate["actual_us"]) - optimum) <= 1e-9
        ]
        if any(candidate in optimal for candidate in lower):
            expected = guaranteed = possible = 1.0
        else:
            tied_winners = sum(candidate in optimal for candidate in tied)
            expected = probability_at_least_one(len(tied), tied_winners, tied_slots)
            guaranteed = float(
                tied_winners > 0 and tied_slots > len(tied) - tied_winners
            )
            possible = float(tied_winners > 0 and tied_slots > 0)

        shortlist_sizes.append(requested)
        budget_fractions.append(requested / len(candidates))
        expected_recall.append(expected)
        guaranteed_recall.append(guaranteed)
        possible_recall.append(possible)

    return {
        "requested_fraction": target_fraction,
        "mean_budget_fraction": float(np.mean(budget_fractions)),
        "mean_shortlist_size": float(np.mean(shortlist_sizes)),
        "expected_winner_recall": float(np.mean(expected_recall)),
        "guaranteed_winner_recall": float(np.mean(guaranteed_recall)),
        "possible_winner_recall": float(np.mean(possible_recall)),
    }


def zero_regret_point(rows: list[dict[str, object]], model: str) -> dict[str, object]:
    valid = [
        row
        for row in rows
        if row["model"] == model
        and float(row["guaranteed_winner_recall"]) >= 1.0 - 1e-12
    ]
    if not valid:
        raise RuntimeError(f"No zero-regret shortlist found for {model}")
    return min(valid, key=lambda row: float(row["mean_budget_fraction"]))


def row_at_budget(rows: list[dict[str, object]], model: str, fraction: float) -> dict[str, object]:
    return min(
        (row for row in rows if row["model"] == model),
        key=lambda row: abs(float(row["requested_fraction"]) - fraction),
    )


def plot_curve(rows: list[dict[str, object]], summary: dict[str, object]) -> None:
    styles = {
        "Latency-bandwidth": {"color": "#7A7A7A", "marker": "s"},
        "Surrogate": {"color": "#00796B", "marker": "o"},
    }
    fig, ax = plt.subplots(figsize=(3.35, 2.25))
    for model, style in styles.items():
        model_rows = [row for row in rows if row["model"] == model]
        x = [100.0 * float(row["mean_budget_fraction"]) for row in model_rows]
        y = [100.0 * float(row["expected_winner_recall"]) for row in model_rows]
        ax.plot(
            x,
            y,
            color=style["color"],
            marker=style["marker"],
            markevery=max(1, len(x) // 7),
            markersize=3.2,
            linewidth=1.35,
            label=model,
            zorder=3,
        )
        point = summary["zero_regret"][model]
        px = 100.0 * float(point["mean_budget_fraction"])
        py = 100.0
        ax.scatter(
            [px], [py], s=28, color=style["color"], marker=style["marker"],
            edgecolor="white", linewidth=0.55, zorder=5,
        )
        ax.annotate(
            f"{px:.1f}%",
            xy=(px, py),
            xytext=(-3 if model == "Surrogate" else 3,
                    -12 if model == "Surrogate" else -23),
            textcoords="offset points",
            ha="right" if model == "Surrogate" else "left",
            va="top",
            fontsize=6.4,
            color=style["color"],
            fontweight="bold" if model == "Surrogate" else "normal",
        )

    ax.set_xlabel("Candidates simulated (%)", fontsize=7.3)
    ax.set_ylabel("Workloads finding best design (%)", fontsize=7.3)
    ax.set_xlim(0, 101)
    ax.set_ylim(0, 104)
    ax.tick_params(axis="both", labelsize=6.6)
    ax.grid(True, alpha=0.22, linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=6.4, loc="lower right")
    fig.subplots_adjust(left=0.18, right=0.99, bottom=0.20, top=0.98)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)


def main() -> None:
    configurations = load_configurations(RESULTS_CSV)
    tasks = make_tasks(configurations)
    if len(configurations) != 640 or len(tasks) != 10:
        raise RuntimeError(
            f"Expected 640 configurations and 10 tasks, got "
            f"{len(configurations)} and {len(tasks)}"
        )

    rows: list[dict[str, object]] = []
    models = {
        "Latency-bandwidth": "latency_bandwidth_us",
        "Surrogate": "surrogate_us",
    }
    for requested_fraction in np.linspace(0.01, 1.0, 100):
        for model, column in models.items():
            row = evaluate_budget(tasks, column, float(requested_fraction))
            row["model"] = model
            rows.append(row)

    summary = {
        "completed_seed_independent_configurations": len(configurations),
        "selection_tasks": len(tasks),
        "selection_task_sizes": [len(task) for task in tasks],
        "task_definition": ["collective", "num_gpus", "data_size"],
        "candidate_dimensions": ["algorithm", "credits", "fec", "llr", "ber"],
        "tie_policy": (
            "fixed-size shortlist; report exact expected winner retention under "
            "a uniform ordering of candidates with equal predictions"
        ),
        "reference_budget_40pct": {
            model: row_at_budget(rows, model, 0.40) for model in models
        },
        "zero_regret": {
            model: zero_regret_point(rows, model) for model in models
        },
    }

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with OUT_JSON.open("w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    plot_curve(rows, summary)

    print(f"Configurations: {len(configurations)}")
    print(f"Selection tasks: {len(tasks)}")
    for model, point in summary["zero_regret"].items():
        retained = 100.0 * float(point["mean_budget_fraction"])
        pruned = 100.0 - retained
        print(
            f"{model}: zero regret at {retained:.1f}% retained "
            f"({pruned:.1f}% pruned), mean shortlist "
            f"{float(point['mean_shortlist_size']):.2f}"
        )
    for model, point in summary["reference_budget_40pct"].items():
        print(
            f"{model}: expected winner retention at 40% budget = "
            f"{100.0 * float(point['expected_winner_recall']):.1f}%"
        )
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_FIG}")


if __name__ == "__main__":
    main()
