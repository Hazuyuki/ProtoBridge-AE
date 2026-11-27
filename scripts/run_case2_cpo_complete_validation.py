#!/usr/bin/env python3
"""Packet-validate selected points from the complete CPO surrogate sweep."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import case2_cpo_model as cpo
import run_case2_cpo_ns3_validation as packet
import run_case2_cpo_complete_sweep as sweep


REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "configs/results/case2_cpo_complete_sweep"
OUTPUT = REPO / "configs/results/case2_cpo_complete_validation"
FIGURE = REPO / "doc/paper/figures/fig-case2-cpo-complete-validation.pdf"


def load_inputs(source: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected = pd.read_csv(source / "validation_points.csv")
    base = pd.read_csv(source / "candidate_base.csv.gz")
    wanted = set(selected.candidate_id.astype(str))
    base = base[base.candidate_id.astype(str).isin(wanted)].copy()
    missing = wanted - set(base.candidate_id.astype(str))
    if missing:
        raise RuntimeError(f"missing candidate rows: {sorted(missing)}")
    return selected, base


def load_specs(selected: pd.DataFrame) -> dict[str, cpo.CpoSpec]:
    specs = {}
    profile_keys = selected[
        ["media_policy", "channels", "serdes_gbps"]
    ].drop_duplicates()
    for row in profile_keys.itertuples(index=False):
        profile = cpo.CpoHardwareProfile(
            int(row.channels), int(row.serdes_gbps), str(row.media_policy)
        )
        specs.update(
            {
                spec.spec_id: spec
                for spec in cpo.case2_specs(packet.NUM_GPUS, profile)
            }
        )
    return specs


def summarize_runs(
    tasks: dict[str, dict[str, object]],
    results: dict[str, dict[str, object]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    run_rows = []
    for task_id, task in tasks.items():
        for seed_text, command in task["commands"].items():
            run_id = packet.stable_id(
                {"task_id": task_id, "seed": int(seed_text)}
            )
            result = results.get(run_id, {})
            run_rows.append(
                {
                    "run_id": run_id,
                    "task_id": task_id,
                    "seed": int(seed_text),
                    "status": result.get("status", "pending"),
                    "simulator_status": result.get("simulator_status", ""),
                    "sim_time_us": result.get("sim_time_us", np.nan),
                    "wall_seconds": result.get("wall_seconds", np.nan),
                    "retransmitted_packets": result.get(
                        "retransmittedPackets", np.nan
                    ),
                    "retry_buffer_overflows": result.get(
                        "retryBufferOverflows", np.nan
                    ),
                    "retry_misses": result.get("retryMisses", np.nan),
                    "source_reloads": result.get("retrySourceReloads", np.nan),
                    "fec_correctable": result.get("fecCorrectable", np.nan),
                    "fec_uncorrectable": result.get("fecUncorrectable", np.nan),
                    "command": json.dumps(command),
                }
            )
    runs = pd.DataFrame(run_rows)
    summaries = []
    for task_id, task in tasks.items():
        group = runs[runs.task_id.eq(task_id)]
        successful = group[group.status.eq("ok")]
        row = {key: value for key, value in task.items() if key != "commands"}
        row["status"] = (
            "ok"
            if len(successful) == len(group) and len(group) > 0
            else "incomplete"
        )
        row["successful_seeds"] = len(successful)
        row["total_seeds"] = len(group)
        row["median_sim_time_us"] = (
            float(successful.sim_time_us.median())
            if not successful.empty
            else np.nan
        )
        if np.isfinite(row["median_sim_time_us"]):
            startup_us = 15.0
            scale = float(task.get("participant_scale_factor", 1.0))
            row["effective_sim_time_us"] = (
                startup_us
                + max(0.0, row["median_sim_time_us"] - startup_us) * scale
            )
        else:
            row["effective_sim_time_us"] = np.nan
        summaries.append(row)
    return runs, pd.DataFrame(summaries)


def plot_errors(points: pd.DataFrame, output: Path) -> None:
    complete = points[points.validation_status.eq("complete")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.45))
    media_styles = {
        "oe_original": ("#6b7280", "o", "O/E"),
        "cpo_full_optical": ("#0072b2", "s", "CPO"),
    }
    ber_styles = {
        min(sweep.BERS): ("none", "low BER"),
        max(sweep.BERS): ("full", "high BER"),
    }
    for axis, metric, label in (
        (axes[0], "interactivity_absolute_percentage_error", "Interactivity"),
        (axes[1], "tgs_absolute_percentage_error", "TGS"),
    ):
        if metric in complete.columns and not complete.empty:
            for media_policy, (color, marker, _) in media_styles.items():
                for ber, (fill, _) in ber_styles.items():
                    subset = complete[
                        complete.media_policy.eq(media_policy)
                        & np.isclose(complete.ber, ber)
                    ]
                    if subset.empty:
                        continue
                    positions = subset.tp_degree.map(
                        {tp: index for index, tp in enumerate(sweep.TP_DEGREES)}
                    ).to_numpy(float)
                    jitter = (
                        -0.10 if media_policy == "oe_original" else 0.10
                    )
                    face = color if fill == "full" else "white"
                    axis.scatter(
                        positions + jitter,
                        subset[metric],
                        s=12,
                        marker=marker,
                        facecolors=face,
                        edgecolors=color,
                        linewidths=0.7,
                        zorder=3,
                    )
        else:
            axis.text(
                0.5,
                0.5,
                "Packet runs pending",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
        axis.set_xticks(
            np.arange(len(sweep.TP_DEGREES)),
            [str(tp) for tp in sweep.TP_DEGREES],
            rotation=30,
        )
        axis.set_xlabel("Tensor parallel degree")
        axis.set_ylabel(f"{label} error (%)")
        axis.set_yscale("symlog", linthresh=10)
        axis.set_ylim(bottom=0)
        axis.grid(True, axis="y", which="both", alpha=0.2, linewidth=0.45)
        axis.spines[["top", "right"]].set_visible(False)
    handles = [
        plt.Line2D(
            [], [], color=color, marker=marker, linestyle="none",
            markerfacecolor=color, label=label,
        )
        for color, marker, label in media_styles.values()
    ]
    handles.extend(
        [
            plt.Line2D(
                [], [], color="#444444", marker="o", linestyle="none",
                markerfacecolor="white", label="BER $10^{-9}$",
            ),
            plt.Line2D(
                [], [], color="#444444", marker="o", linestyle="none",
                markerfacecolor="#444444", label="BER $10^{-3}$",
            ),
        ]
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=4,
        frameon=False,
        fontsize=6.0,
        columnspacing=0.7,
        handletextpad=0.3,
    )
    fig.subplots_adjust(left=0.16, right=0.99, bottom=0.30, top=0.79, wspace=0.42)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def validation_breakdown(points: pd.DataFrame) -> pd.DataFrame:
    complete = points[points.validation_status.eq("complete")].copy()
    rows = []
    group_columns = ["model", "media_policy", "ber", "tp_degree"]
    for key, group in complete.groupby(group_columns, sort=True):
        row = dict(zip(group_columns, key))
        row.update(
            {
                "points": len(group),
                "interactivity_median_ape_pct": float(
                    group.interactivity_absolute_percentage_error.median()
                ),
                "interactivity_max_ape_pct": float(
                    group.interactivity_absolute_percentage_error.max()
                ),
                "tgs_median_ape_pct": float(
                    group.tgs_absolute_percentage_error.median()
                ),
                "tgs_max_ape_pct": float(
                    group.tgs_absolute_percentage_error.max()
                ),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def write_report(
    output: Path,
    points: pd.DataFrame,
    runs: pd.DataFrame,
    summary: dict[str, object],
) -> None:
    complete = points[points.validation_status.eq("complete")].copy()
    if complete.empty:
        text = "# CPO Packet Validation\n\nPacket runs are incomplete.\n"
        (output / "REPORT.md").write_text(text, encoding="ascii")
        return
    low = complete[np.isclose(complete.ber, min(sweep.BERS))]
    high = complete[np.isclose(complete.ber, max(sweep.BERS))]
    high_cpo_tp1024 = high[
        high.media_policy.eq("cpo_full_optical")
        & high.tp_degree.eq(1024)
    ]

    def stats(frame: pd.DataFrame, column: str) -> tuple[float, float, float]:
        return (
            float(frame[column].median()),
            float(frame[column].quantile(0.9)),
            float(frame[column].max()),
        )

    all_i = stats(complete, "interactivity_absolute_percentage_error")
    all_t = stats(complete, "tgs_absolute_percentage_error")
    low_i = stats(low, "interactivity_absolute_percentage_error")
    low_t = stats(low, "tgs_absolute_percentage_error")
    high_i = stats(high, "interactivity_absolute_percentage_error")
    high_t = stats(high, "tgs_absolute_percentage_error")
    tail_i = stats(
        high_cpo_tp1024, "interactivity_absolute_percentage_error"
    )
    tail_t = stats(high_cpo_tp1024, "tgs_absolute_percentage_error")
    lines = [
        "# CPO Packet Validation",
        "",
        f"- Selected serving points: {len(complete):,}",
        f"- Packet tasks: {summary['unique_tasks']:,}",
        f"- Seeded ns-3 runs: {len(runs):,}",
        "- TP degrees: 32, 256, and 1024.",
        "- BER values: 1e-9 and 1e-3.",
        "",
        "## Accuracy",
        "",
        f"- All points, interactivity APE median/p90/max: "
        f"{all_i[0]:.2f}% / {all_i[1]:.2f}% / {all_i[2]:.2f}%.",
        f"- All points, TGS APE median/p90/max: "
        f"{all_t[0]:.2f}% / {all_t[1]:.2f}% / {all_t[2]:.2f}%.",
        f"- BER=1e-9, interactivity APE median/p90/max: "
        f"{low_i[0]:.2f}% / {low_i[1]:.2f}% / {low_i[2]:.2f}%.",
        f"- BER=1e-9, TGS APE median/p90/max: "
        f"{low_t[0]:.2f}% / {low_t[1]:.2f}% / {low_t[2]:.2f}%.",
        f"- BER=1e-3, interactivity APE median/p90/max: "
        f"{high_i[0]:.2f}% / {high_i[1]:.2f}% / {high_i[2]:.2f}%.",
        f"- BER=1e-3, TGS APE median/p90/max: "
        f"{high_t[0]:.2f}% / {high_t[1]:.2f}% / {high_t[2]:.2f}%.",
        "",
        "## Validation Boundary",
        "",
        "The analytical reliability term does not capture the completion-path "
        "amplification of retransmissions for every large-TP topology. At "
        "BER=1e-3 and TP=1024, the three selected CPO points have "
        f"interactivity APE median/p90/max of {tail_i[0]:.2f}% / "
        f"{tail_i[1]:.2f}% / {tail_i[2]:.2f}% and TGS APE of "
        f"{tail_t[0]:.2f}% / {tail_t[1]:.2f}% / {tail_t[2]:.2f}%. "
        "Those surrogate points must not support paper claims without "
        "packet-derived correction or additional validation.",
    ]
    (output / "REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="ascii"
    )


def write_outputs(
    output: Path,
    paper_output: Path | None,
    selected: pd.DataFrame,
    base: pd.DataFrame,
    mappings: pd.DataFrame,
    tasks: dict[str, dict[str, object]],
    results: dict[str, dict[str, object]],
    figure: Path,
) -> dict[str, object]:
    runs, task_summary = summarize_runs(tasks, results)
    points = packet.packet_adjusted_points(
        selected, base, mappings, task_summary
    )
    directories = packet.table_directories(output, paper_output)
    frames = {
        "selected_points.csv": selected,
        "candidate_base.csv": base,
        "operation_map.csv": mappings,
        "raw_runs.csv": runs,
        "task_summary.csv": task_summary,
        "packet_adjusted_points.csv": points,
        "validation_error_summary.csv": validation_breakdown(points),
    }
    for directory in directories:
        for name, frame in frames.items():
            frame.to_csv(directory / name, index=False)
    plot_errors(points, figure)
    complete = points[points.validation_status.eq("complete")]
    summary = {
        "selected_points": len(selected),
        "unique_tasks": len(tasks),
        "runs": len(runs),
        "completed_runs": int(runs.status.eq("ok").sum()),
        "completed_points": len(complete),
        "median_interactivity_ape_pct": (
            float(complete.interactivity_absolute_percentage_error.median())
            if not complete.empty
            else None
        ),
        "median_tgs_ape_pct": (
            float(complete.tgs_absolute_percentage_error.median())
            if not complete.empty
            else None
        ),
        "p90_interactivity_ape_pct": (
            float(complete.interactivity_absolute_percentage_error.quantile(0.9))
            if not complete.empty
            else None
        ),
        "p90_tgs_ape_pct": (
            float(complete.tgs_absolute_percentage_error.quantile(0.9))
            if not complete.empty
            else None
        ),
        "max_interactivity_ape_pct": (
            float(complete.interactivity_absolute_percentage_error.max())
            if not complete.empty
            else None
        ),
        "max_tgs_ape_pct": (
            float(complete.tgs_absolute_percentage_error.max())
            if not complete.empty
            else None
        ),
    }
    for directory in directories:
        packet.atomic_json(directory / "summary.json", summary)
    write_report(output, points, runs, summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--paper-output", type=Path, help="Also export tables to this directory")
    parser.add_argument("--figure", type=Path, default=FIGURE)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--retry-timeout", type=int, default=3600)
    parser.add_argument("--max-runs", type=int, default=0)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not packet.NATIVE.exists():
        raise FileNotFoundError(f"native simulator is missing: {packet.NATIVE}")
    selected, base = load_inputs(args.source.resolve())
    specs = load_specs(selected)
    tasks, mappings = packet.build_tasks(
        selected,
        base,
        specs,
        tuple(sorted(set(args.seeds))),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "checkpoint.json"
    results = {} if args.force else packet.load_checkpoint(checkpoint)
    valid_run_ids = {
        packet.stable_id({"task_id": task_id, "seed": int(seed)})
        for task_id, task in tasks.items()
        for seed in task["commands"]
    }
    results = {
        run_id: result
        for run_id, result in results.items()
        if run_id in valid_run_ids
    }
    summary = write_outputs(
        args.output_dir,
        args.paper_output,
        selected,
        base,
        mappings,
        tasks,
        results,
        args.figure,
    )
    print(
        f"prepared {len(selected)} points, {len(tasks)} tasks, "
        f"{len(valid_run_ids)} seeded runs",
        flush=True,
    )
    if args.prepare_only:
        print(json.dumps(summary, indent=2), flush=True)
        return 0

    pending = []
    for task_id, task in tasks.items():
        for seed_text, command in task["commands"].items():
            run_id = packet.stable_id(
                {"task_id": task_id, "seed": int(seed_text)}
            )
            if not args.force and results.get(run_id, {}).get("status") in packet.TERMINAL:
                continue
            pending.append(
                {
                    "run_id": run_id,
                    "task_id": task_id,
                    "seed": int(seed_text),
                    "command": command,
                }
            )
    pending.sort(key=lambda value: value["run_id"])
    if args.max_runs > 0:
        pending = pending[: args.max_runs]
    print(
        f"running {len(pending)} ns-3 jobs with {args.workers} workers",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                packet.run_once,
                run,
                args.timeout,
                args.retry_timeout,
                str(log_dir),
            ): run
            for run in pending
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            results[str(result["run_id"])] = result
            if completed % 10 == 0 or completed == len(futures):
                packet.atomic_json(checkpoint, results)
            if completed == 1 or completed % 50 == 0 or completed == len(futures):
                summary = write_outputs(
                    args.output_dir,
                    args.paper_output,
                    selected,
                    base,
                    mappings,
                    tasks,
                    results,
                    args.figure,
                )
                print(
                    f"[{completed}/{len(futures)}] {result['status']}; "
                    f"{summary['completed_points']}/{len(selected)} points complete",
                    flush=True,
                )
    summary = write_outputs(
        args.output_dir,
        args.paper_output,
        selected,
        base,
        mappings,
        tasks,
        results,
        args.figure,
    )
    (args.output_dir / "DONE").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="ascii"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
