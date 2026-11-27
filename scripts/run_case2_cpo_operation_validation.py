#!/usr/bin/env python3
"""Compare real serving operations across O/E and CPO endpoint bandwidths."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

import case2_cpo_model as cpo
import run_case2_cpo_ns3_validation as validation
import run_case2_cpo_surrogate as case2_runner


REPO = Path(__file__).resolve().parents[1]
VALIDATION_DIR = REPO / "configs/results/case2_cpo_ns3_validation"
SURROGATE_DIR = REPO / "configs/results/case2_cpo_surrogate_gb200"
OUTPUT_DIR = REPO / "configs/results/case2_cpo_operation_validation"
PAPER_DIR = REPO / "doc/paper/experiments/case2_cpo_operation_validation"
FIGURE = REPO / "doc/paper/figures/fig-case2-cpo-operation-breakdown.pdf"
BER = 1e-9
SEEDS = (1, 2, 3)
COMPONENTS = (
    "prefill_bulk",
    "prefill_pcp_output",
    "prefill_pcp_kv",
    "decode_allreduce",
    "decode_dcp_query",
    "decode_dcp_lse",
    "decode_dcp_output",
    "decode_ep_dispatch",
    "decode_ep_combine",
)
PROFILES = (
    cpo.CpoHardwareProfile(18, 400, "oe_original"),
    *tuple(
        cpo.CpoHardwareProfile(channels, rate, "cpo_full_optical")
        for channels in (32, 64, 128)
        for rate in (200, 400, 800)
    ),
)
MODEL_LABELS = validation.MODEL_LABELS
COMPONENT_LABELS = {
    "prefill_bulk": ("Prefill", "AR"),
    "prefill_pcp_output": ("Prefill PCP out", "AG"),
    "prefill_pcp_kv": ("Prefill PCP KV", "AG"),
    "decode_allreduce": ("Decode", "AR"),
    "decode_dcp_query": ("Decode DCP query", "AG"),
    "decode_dcp_lse": ("Decode DCP LSE", "AG"),
    "decode_dcp_output": ("Decode DCP out", "collective"),
    "decode_ep_dispatch": ("Decode EP", "A2A"),
    "decode_ep_combine": ("Decode EP combine", "A2A"),
}
COMPONENT_SHORT = {
    "prefill_bulk": "P-AR",
    "prefill_pcp_output": "P-AGout",
    "prefill_pcp_kv": "P-AGkv",
    "decode_allreduce": "D-AR",
    "decode_dcp_query": "D-AGq",
    "decode_dcp_lse": "D-AGlse",
    "decode_dcp_output": "D-Cout",
    "decode_ep_dispatch": "D-A2Ad",
    "decode_ep_combine": "D-A2Ac",
}


def format_size(size_bytes: int) -> str:
    if size_bytes >= 1024**3:
        return f"{size_bytes / 1024**3:.3g} GiB"
    if size_bytes >= 1024**2:
        value = size_bytes / 1024**2
        return f"{value:.0f} MiB" if value >= 10 else f"{value:.2g} MiB"
    if size_bytes >= 1024:
        return f"{size_bytes / 1024:.3g} KiB"
    return f"{size_bytes} B"


def format_size_compact(size_bytes: int) -> str:
    if size_bytes >= 1024**3:
        return f"{size_bytes / 1024**3:.3g}G"
    if size_bytes >= 1024**2:
        value = size_bytes / 1024**2
        return f"{value:.0f}M" if value >= 10 else f"{value:.2g}M"
    if size_bytes >= 1024:
        return f"{size_bytes / 1024:.3g}K"
    return f"{size_bytes}B"


def selected_operation_rows() -> pd.DataFrame:
    headlines = pd.read_csv(VALIDATION_DIR / "headline_comparison.csv")
    mappings = pd.read_csv(VALIDATION_DIR / "operation_map.csv")
    tasks = pd.read_csv(VALIDATION_DIR / "task_summary.csv")

    rows = []
    for model in validation.MODELS:
        headline = headlines[
            headlines.model.eq(model) & np.isclose(headlines.ber, BER)
        ].iloc[0]
        point_id = str(headline.packet_cpo_point_id)
        operations = mappings[
            mappings.validation_point_id.astype(str).eq(point_id)
            & mappings.component.isin(COMPONENTS)
        ].merge(tasks, on="task_id", suffixes=("", "_task"))
        for component in COMPONENTS:
            match = operations[operations.component.eq(component)]
            if match.empty:
                raise RuntimeError(f"{model} lacks {component}")
            row = match.iloc[0]
            rows.append(
                {
                    "model": model,
                    "component": component,
                    "collective": row.collective,
                    "participants": int(row.get("target_participants", row.participants))
                    if pd.notna(row.get("target_participants", row.participants))
                    else int(row.participants),
                    "size_bytes": int(row.size_bytes),
                    "vc_buffer_bytes": int(row.vc_buffer_bytes),
                }
            )
    return pd.DataFrame(rows)


def select_profile_points() -> pd.DataFrame:
    """Select the best design meeting the common O/E interactivity target."""
    selected = []
    for model in validation.MODELS:
        target, _ = validation.oe_target(SURROGATE_DIR, model, BER)
        for profile in PROFILES:
            frontier = pd.read_csv(
                validation.profile_path(SURROGATE_DIR, model, profile)
            )
            frontier = frontier[np.isclose(frontier.ber, BER)].copy()
            eligible = frontier[
                frontier.interactivity_per_s >= target * (1.0 - 1e-12)
            ].sort_values(
                ["tgs_tok_s", "interactivity_per_s"], ascending=False
            )
            if eligible.empty:
                eligible = frontier.sort_values(
                    ["interactivity_per_s", "tgs_tok_s"], ascending=False
                )
            point = eligible.iloc[0].copy()
            point["profile"] = profile.key
            point["target_interactivity_per_s"] = target
            selected.append(point)
    return pd.DataFrame(selected)


def profile_spec(
    profile: cpo.CpoHardwareProfile, source_spec_id: str
) -> cpo.CpoSpec:
    case2_runner.configure_profile(profile)
    matches = [
        spec
        for spec in cpo.case2_specs(validation.NUM_GPUS, profile)
        if spec.source_spec_id == source_spec_id
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"expected one {source_spec_id} spec for {profile.key}, "
            f"found {len(matches)}"
        )
    return matches[0]


def build_runs(
    operations: pd.DataFrame,
    profile_points: pd.DataFrame,
    seeds: tuple[int, ...],
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    selected = {
        (str(row.model), str(row.profile)): pd.Series(row._asdict())
        for row in profile_points.itertuples(index=False)
    }
    task_rows = []
    runs = []
    for profile in PROFILES:
        media = profile.media_policy
        for model in validation.MODELS:
            base_point = selected[(model, profile.key)]
            source_id = str(base_point["source_spec_id"])
            spec = profile_spec(profile, source_id)
            point = base_point.copy()
            point["media_policy"] = media
            point["ber"] = BER
            protection_args, protection_meta = validation.protection_cli(point)
            for operation in operations[operations.model.eq(model)].itertuples(
                index=False
            ):
                topology_args, topology_meta = validation.topology_cli(
                    spec, int(operation.participants)
                )
                task_payload = {
                    "model": model,
                    "component": str(operation.component),
                    "profile": profile.key,
                    "source_spec_id": source_id,
                    "participants": int(operation.participants),
                    "size_bytes": int(operation.size_bytes),
                }
                task_id = validation.stable_id(task_payload)
                task_rows.append(
                    {
                        **task_payload,
                        **topology_meta,
                        **protection_meta,
                        "task_id": task_id,
                        "source_spec_id": source_id,
                        "collective": str(operation.collective),
                        "vc_buffer_bytes": int(operation.vc_buffer_bytes),
                        "endpoint_bandwidth_gbps": profile.endpoint_bandwidth_gbps,
                    }
                )
                for seed in seeds:
                    command = [
                        str(validation.NATIVE),
                        *topology_args,
                        *validation.common_cli(
                            str(operation.collective),
                            int(operation.size_bytes),
                            int(operation.vc_buffer_bytes),
                            int(topology_meta["link_latency_ns"]),
                            seed,
                        ),
                        *protection_args,
                    ]
                    run_payload = {**task_payload, "seed": seed}
                    runs.append(
                        {
                            **run_payload,
                            "task_id": task_id,
                            "run_id": validation.stable_id(run_payload),
                            "command": command,
                        }
                    )
    return pd.DataFrame(task_rows).drop_duplicates("task_id"), runs


def execute_runs(
    runs: list[dict[str, object]],
    output_dir: Path,
    workers: int,
    timeout: int,
) -> pd.DataFrame:
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                validation.run_once,
                run,
                timeout,
                timeout,
                str(log_dir),
            ): run
            for run in runs
        }
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)
            if index % 12 == 0 or index == len(futures):
                complete = sum(row["status"] == "ok" for row in results)
                print(
                    f"[operation-validation] {index}/{len(futures)} "
                    f"finished, {complete} complete",
                    flush=True,
                )
    return pd.DataFrame(results)


def summarize(tasks: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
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
        summary.profile.eq(PROFILES[0].key)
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


def plot(summary: pd.DataFrame, figure: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "legend.fontsize": 6.5,
            "xtick.labelsize": 6,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(
        len(validation.MODELS),
        len(COMPONENTS),
        figsize=(7.0, 3.75),
        sharey=True,
        squeeze=False,
    )
    profile_colors = {
        PROFILES[0].key: "#303030",
        PROFILES[1].key: "#C9D9EB",
        PROFILES[2].key: "#7EA6D1",
        PROFILES[3].key: "#2F6FAE",
        PROFILES[4].key: "#F5D0B5",
        PROFILES[5].key: "#E79A62",
        PROFILES[6].key: "#C65D20",
        PROFILES[7].key: "#CBE3C4",
        PROFILES[8].key: "#7DBB72",
        PROFILES[9].key: "#2F8738",
    }
    y_max = max(
        1.1,
        float(summary.latency_normalized_to_oe.max()) * 1.07,
    )

    for model_index, model in enumerate(validation.MODELS):
        model_rows = summary[summary.model.eq(model)]
        for component_index, component in enumerate(COMPONENTS):
            axis = axes[model_index, component_index]
            component_rows = model_rows[model_rows.component.eq(component)]
            for profile_index, profile in enumerate(PROFILES):
                row = component_rows[
                    component_rows.profile.eq(profile.key)
                ].iloc[0]
                axis.bar(
                    profile_index,
                    row.latency_normalized_to_oe,
                    width=0.78,
                    color=profile_colors[profile.key],
                    edgecolor="#303030",
                    linewidth=0.2,
                    zorder=3,
                )

            axis.axhline(
                1.0,
                color="#555555",
                linewidth=0.55,
                linestyle=(0, (2, 1.5)),
                zorder=2,
            )
            axis.set_ylim(0.0, y_max)
            axis.set_yticks([0.0, 0.5, 1.0, 1.5])
            axis.set_xlim(-0.65, len(PROFILES) - 0.35)
            axis.set_xticks([])
            row = component_rows.iloc[0]
            axis.set_xlabel(
                f"{COMPONENT_SHORT[component]}-{int(row.participants)}\n"
                f"{format_size_compact(int(row.size_bytes))}",
                fontsize=5.2,
                labelpad=1,
                linespacing=0.82,
            )
            axis.grid(axis="y", color="#D9D9D9", linewidth=0.45, zorder=0)
            axis.set_axisbelow(True)
            if component_index < 3:
                axis.set_facecolor("#EEF4F8")
            axis.tick_params(axis="y", labelsize=5.2, pad=1, length=2)
        axes[model_index, 0].text(
            -0.24,
            1.16,
            MODEL_LABELS[model],
            transform=axes[model_index, 0].transAxes,
            fontsize=8.5,
            ha="left",
            va="bottom",
        )
    fig.text(
        0.006,
        0.48,
        "Latency normalized to O/E",
        rotation=90,
        va="center",
        fontsize=8,
    )
    handles = [
        Patch(
            facecolor=profile_colors[profile.key],
            edgecolor="#303030",
            linewidth=0.3,
            label=(
                r"O/E 18$\times$400"
                if profile.media_policy == "oe_original"
                else rf"CPO {profile.channels}$\times${profile.serdes_gbps}"
            ),
        )
        for profile in PROFILES
    ]
    fig.legend(
        handles,
        [handle.get_label() for handle in handles],
        loc="upper center",
        ncol=10,
        frameon=False,
        bbox_to_anchor=(0.53, 1.008),
        fontsize=5.6,
        handlelength=0.9,
        handletextpad=0.25,
        columnspacing=0.45,
        borderaxespad=0,
    )
    fig.subplots_adjust(
        left=0.075,
        right=0.995,
        bottom=0.09,
        top=0.89,
        wspace=0.14,
        hspace=0.76,
    )
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, bbox_inches="tight")
    fig.savefig(figure.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_report(summary: pd.DataFrame, output_dir: Path) -> None:
    lines = [
        "# CPO Operation-Level Packet Validation",
        "",
        "The experiment uses real operations from the packet-validated "
        "1024-GPU serving configurations. CPO uses pre-FEC BER 1e-9, "
        "the selected FEC and retransmission policy, and a 15-us protocol "
        "startup. O/E uses the selected electrical configuration without "
        "optical errors.",
        "",
        "| Model | Operation | Payload | Endpoint | Topology | Time (us) | "
        "Time/MiB (us) | Speedup | Retransmissions |",
        "|---|---|---:|---|---|---:|---:|---:|---:|",
    ]
    for model in validation.MODELS:
        for component in COMPONENTS:
            rows = summary[
                summary.model.eq(model) & summary.component.eq(component)
            ]
            phase, collective = COMPONENT_LABELS[component]
            size = int(rows.iloc[0].size_bytes)
            for profile in PROFILES:
                row = rows[rows.profile.eq(profile.key)].iloc[0]
                endpoint = (
                    r"O/E 18x400"
                    if profile.media_policy == "oe_original"
                    else f"CPO {profile.channels}x{profile.serdes_gbps}"
                )
                lines.append(
                    f"| {MODEL_LABELS[model]} | {phase} {collective} | "
                    f"{format_size(size)} | {endpoint} | {row.family} | "
                    f"{row.operation_time_us:.2f} | "
                    f"{row.operation_time_per_mib_us:.3f} | "
                    f"{row.speedup_vs_oe:.2f}x | "
                    f"{int(row.retransmitted_packets)} |"
                )
    (output_dir / "REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="ascii"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--figure", type=Path, default=FIGURE)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()

    if not validation.NATIVE.exists():
        raise FileNotFoundError(validation.NATIVE)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    operations = selected_operation_rows()
    profile_points = select_profile_points()
    tasks, runs = build_runs(operations, profile_points, SEEDS)
    tasks.to_csv(args.output_dir / "tasks.csv", index=False)
    operations.to_csv(args.output_dir / "operations.csv", index=False)
    profile_points.to_csv(args.output_dir / "profile_points.csv", index=False)
    raw_path = args.output_dir / "raw_runs.csv"
    if args.reuse and raw_path.exists():
        existing = pd.read_csv(raw_path)
        expected = {str(run["run_id"]) for run in runs}
        existing = existing[
            existing.run_id.astype(str).isin(expected)
            & existing.status.eq("ok")
        ].copy()
        complete_ids = set(existing.run_id.astype(str))
        pending = [
            run for run in runs if str(run["run_id"]) not in complete_ids
        ]
        new = (
            execute_runs(pending, args.output_dir, args.workers, args.timeout)
            if pending
            else pd.DataFrame()
        )
        raw = pd.concat([existing, new], ignore_index=True)
        raw = raw.drop_duplicates("run_id", keep="last")
    else:
        raw = execute_runs(runs, args.output_dir, args.workers, args.timeout)
    raw.to_csv(raw_path, index=False)
    summary = summarize(tasks, raw)
    summary.to_csv(args.output_dir / "operation_summary.csv", index=False)
    plot(summary, args.figure)
    write_report(summary, args.output_dir)

    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    for name in (
        "operations.csv",
        "profile_points.csv",
        "operation_summary.csv",
        "REPORT.md",
    ):
        (PAPER_DIR / name).write_bytes((args.output_dir / name).read_bytes())
    metadata = {
        "ber": BER,
        "seeds": list(SEEDS),
        "operations": len(operations),
        "operation_profile_points": len(summary),
        "profiles": [profile.key for profile in PROFILES],
        "runs": len(raw),
        "completed_runs": int(raw.status.eq("ok").sum()),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )
    (PAPER_DIR / "summary.json").write_bytes(
        (args.output_dir / "summary.json").read_bytes()
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
