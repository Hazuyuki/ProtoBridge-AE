#!/usr/bin/env python3
"""Controlled CPO sweep over serving parallelism and link protection.

The first stage sweeps every topology and hardware profile while varying TP,
PCP, DCP, batch size, and virtual-channel capacity. A small set of protection
anchors identifies each TP-specific Pareto region. The second stage expands
all BER, FEC, retransmission, and retransmission-buffer choices only in those
regions. This preserves the complete design dimensions without evaluating the
full Cartesian product for candidates that are already dominated.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import case2_cpo_model as cpo
import optical_reliability_cosearch as reliability
import optical_scale_cosearch as scale_search
import run_case2_cpo_surrogate as case2


REPO = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO / "configs/results/case2_cpo_complete_sweep"
PAPER_DIR = REPO / "doc/paper/experiments/case2_cpo_complete_sweep"
FIGURE_DIR = REPO / "doc/paper/figures"
NUM_GPUS = 1024
MODELS = ("deepseek-v3", "glm-5.2", "qwen3-235b")
TP_DEGREES = (32, 64, 128, 256, 512, 1024)
EP_DEGREES = (1, 8, 32)
BATCHES = (1, 8, 32, 128, 512)
VC_LABELS = ("buf4M", "buf64M", "buf256M")
OUTPUT_TOKENS = 1024
DECODE_STEPS = OUTPUT_TOKENS - 1
BERS = tuple(reliability.DEFAULT_BERS)
RETRY_BUFFERS = tuple(reliability.DEFAULT_RETRY_BUFFERS)
RETRY_MODES = ("gobackn", "sack")
SHORTLIST_PER_TP = 48
MODEL_LABELS = {
    "deepseek-v3": "DeepSeek-V3",
    "glm-5.2": "GLM-5.2",
    "qwen3-235b": "Qwen3-235B",
}


def hardware_profiles() -> tuple[cpo.CpoHardwareProfile, ...]:
    return (
        cpo.CpoHardwareProfile(18, 400, "oe_original"),
        *tuple(
            cpo.CpoHardwareProfile(channels, rate, "cpo_full_optical")
            for channels in (32, 64, 128)
            for rate in (200, 400, 800)
        ),
    )


def controlled_strategies(
    num_gpus: int,
    tp_degrees: tuple[int, ...] = TP_DEGREES,
    ep_degrees: tuple[int, ...] = EP_DEGREES,
) -> dict[str, dict[str, int]]:
    strategies = {}
    for tp in tp_degrees:
        if tp <= 0 or tp > num_gpus or num_gpus % tp:
            raise ValueError(f"TP={tp} must divide N={num_gpus}")
        for ep in ep_degrees:
            group = tp * ep
            if ep <= 0 or group > num_gpus or num_gpus % group:
                continue
            strategies[f"controlled_tp{tp}_ep{ep}"] = {
                "N": num_gpus,
                "P": num_gpus,
                "D": num_gpus,
                "tp_p": tp,
                "tp_d": tp,
                "ep": ep,
                "pp": 1,
                "replicas": 1,
            }
    return strategies


def _stable_id(values: dict[str, object]) -> str:
    payload = json.dumps(values, sort_keys=True, default=str).encode("ascii")
    return hashlib.sha1(payload).hexdigest()[:20]


def _job_paths(
    output_dir: Path,
    model: str,
    profile: cpo.CpoHardwareProfile,
) -> dict[str, Path]:
    stem = f"{model}_{profile.key}"
    return {
        "base": output_dir / f"candidate_base_{stem}.csv.gz",
        "stage1": output_dir / f"stage1_frontier_{stem}.csv.gz",
        "tp": output_dir / f"tp_frontier_{stem}.csv.gz",
        "profile": output_dir / f"profile_frontier_{stem}.csv.gz",
        "topology": output_dir / f"topology_{profile.key}.csv",
        "summary": output_dir / f"summary_{stem}.json",
    }


def _add_tp(frame: pd.DataFrame, prepared: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    lookup = prepared.set_index("candidate_id")
    result = frame.copy()
    for column in (
        "tp_p",
        "tp_d",
        "pcp",
        "dcp",
        "batch",
        "effective_replicas",
        "vc_buffer",
    ):
        if column not in result.columns:
            result[column] = result.candidate_id.map(lookup[column])
    result["tp_degree"] = result.candidate_id.map(lookup.tp_p).astype(int)
    return result


def _sample_front(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    if len(frame) <= limit:
        return frame
    ordered = frame.sort_values("interactivity_per_s").reset_index(drop=True)
    indexes = set(np.linspace(0, len(ordered) - 1, limit, dtype=int).tolist())
    score = (
        ordered.interactivity_per_s
        / max(float(ordered.interactivity_per_s.max()), 1e-30)
        * ordered.tgs_tok_s
        / max(float(ordered.tgs_tok_s.max()), 1e-30)
    )
    indexes.update(
        {
            int(score.idxmax()),
            int(ordered.tgs_tok_s.idxmax()),
            int(ordered.interactivity_per_s.idxmax()),
            int(ordered.ttft_us.idxmin()),
        }
    )
    return ordered.iloc[sorted(indexes)].head(limit).copy()


def _protection_anchors() -> tuple[tuple[float, str, str, int], ...]:
    anchors = [(1e-9, "rs544", "sack", max(RETRY_BUFFERS))]
    for fec in reliability.FEC_PROFILES:
        for retry_mode in RETRY_MODES:
            for retry_buffer in (min(RETRY_BUFFERS), max(RETRY_BUFFERS)):
                anchors.append((max(BERS), fec, retry_mode, retry_buffer))
    return tuple(dict.fromkeys(anchors))


def _shortlist(
    prepared: pd.DataFrame,
    protection_anchors: tuple[tuple[float, str, str, int], ...],
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    model = reliability.ReliabilityModel()
    fronts = []
    evaluations = 0
    for ber, fec_name, retry_mode, retry_buffer in protection_anchors:
        result = reliability.evaluate_configuration(
            prepared,
            model,
            ber,
            reliability.FEC_PROFILES[fec_name],
            retry_mode,
            retry_buffer,
            decode_steps=DECODE_STEPS,
            output_tokens=OUTPUT_TOKENS,
            end_to_end_tgs=True,
        )
        result = _add_tp(result[result.reliable], prepared)
        if result.empty:
            evaluations += len(prepared)
            continue
        for _, group in result.groupby("tp_degree", sort=True):
            fronts.append(reliability._pareto(group))
        evaluations += len(prepared)
    stage1 = pd.concat(fronts, ignore_index=True)
    sampled = []
    for _, group in stage1.groupby("tp_degree", sort=True):
        merged = reliability._pareto(group.drop_duplicates("candidate_id"))
        sampled.append(_sample_front(merged, SHORTLIST_PER_TP))
    selected = pd.concat(sampled, ignore_index=True)
    ids = set(selected.candidate_id.astype(str))
    return prepared[prepared.candidate_id.astype(str).isin(ids)].copy(), stage1, evaluations


def _full_reliability(
    prepared: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    model = reliability.ReliabilityModel()
    tp_parts: list[pd.DataFrame] = []
    profile_parts: list[pd.DataFrame] = []
    evaluations = 0
    for ber in BERS:
        for fec in reliability.FEC_PROFILES.values():
            for retry_mode in RETRY_MODES:
                for retry_buffer in RETRY_BUFFERS:
                    result = reliability.evaluate_configuration(
                        prepared,
                        model,
                        ber,
                        fec,
                        retry_mode,
                        retry_buffer,
                        decode_steps=DECODE_STEPS,
                        output_tokens=OUTPUT_TOKENS,
                        end_to_end_tgs=True,
                    )
                    result = _add_tp(result[result.reliable], prepared)
                    if not result.empty:
                        profile_parts.append(reliability._pareto(result))
                        for _, group in result.groupby("tp_degree", sort=True):
                            tp_parts.append(reliability._pareto(group))
                    evaluations += len(prepared)

    tp_candidates = pd.concat(tp_parts, ignore_index=True)
    tp_fronts = []
    for _, group in tp_candidates.groupby(["ber", "tp_degree"], sort=True):
        tp_fronts.append(reliability._pareto(group))
    profile_candidates = pd.concat(profile_parts, ignore_index=True)
    profile_fronts = []
    for _, group in profile_candidates.groupby("ber", sort=True):
        profile_fronts.append(reliability._pareto(group))
    return (
        pd.concat(tp_fronts, ignore_index=True),
        pd.concat(profile_fronts, ignore_index=True),
        evaluations,
    )


def run_job(
    model: str,
    profile: cpo.CpoHardwareProfile,
    output_dir: Path,
    force: bool,
    max_specs: int | None,
) -> dict[str, object]:
    paths = _job_paths(output_dir, model, profile)
    if (
        not force
        and all(path.exists() for path in paths.values())
        and json.loads(paths["summary"].read_text()).get("model_version")
        == cpo.CASE2_MODEL_VERSION
    ):
        print(f"[cpo-complete] reuse {model} {profile.key}", flush=True)
        return json.loads(paths["summary"].read_text())

    started = time.perf_counter()
    case2.configure_profile(profile)
    specs = cpo.case2_specs(NUM_GPUS, profile)
    if max_specs is not None:
        specs = specs[:max_specs]
    topology = cpo.profile_metadata(specs)
    original_specs = scale_search.case2_specs
    scale_search.case2_specs = lambda _n, values=tuple(specs): list(values)
    try:
        candidates, generation = scale_search.serving_candidates(
            model,
            NUM_GPUS,
            max_specs=max_specs,
            decode_steps=DECODE_STEPS,
            strategies_override=controlled_strategies(NUM_GPUS),
            batches_override=BATCHES,
            vc_labels_override=VC_LABELS,
        )
    finally:
        scale_search.case2_specs = original_specs

    prepared = reliability.prepare_candidates(
        candidates,
        cpo.CpoOpticalLookup(specs, NUM_GPUS),
        decode_steps=DECODE_STEPS,
    )
    shortlist, stage1, stage1_evaluations = _shortlist(
        prepared, _protection_anchors()
    )
    tp_front, profile_front, stage2_evaluations = _full_reliability(shortlist)
    stage1 = case2._add_profile_columns(stage1, profile, topology)
    tp_front = case2._add_profile_columns(tp_front, profile, topology)
    profile_front = case2._add_profile_columns(profile_front, profile, topology)
    shortlist = case2._add_profile_columns(shortlist, profile, topology)

    summary = {
        **generation,
        "profile": profile.key,
        "model_version": cpo.CASE2_MODEL_VERSION,
        "tp_degrees": list(TP_DEGREES),
        "ep_degrees": list(EP_DEGREES),
        "batches": list(BATCHES),
        "vc_labels": list(VC_LABELS),
        "protection_anchors": len(_protection_anchors()),
        "stage1_evaluations": stage1_evaluations,
        "shortlisted_candidates": len(shortlist),
        "stage2_evaluations": stage2_evaluations,
        "tp_frontier_rows": len(tp_front),
        "profile_frontier_rows": len(profile_front),
        "runtime_s": time.perf_counter() - started,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    shortlist.to_csv(paths["base"], index=False, compression="gzip")
    stage1.to_csv(paths["stage1"], index=False, compression="gzip")
    tp_front.to_csv(paths["tp"], index=False, compression="gzip")
    profile_front.to_csv(paths["profile"], index=False, compression="gzip")
    topology.to_csv(paths["topology"], index=False)
    paths["summary"].write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )
    print(
        f"[cpo-complete] {model} {profile.key}: "
        f"{len(candidates):,} base, {len(shortlist):,} shortlisted, "
        f"{stage2_evaluations:,} protection evaluations in "
        f"{summary['runtime_s']:.1f}s",
        flush=True,
    )
    return summary


def _run_job(payload: tuple[object, ...]) -> tuple[int, dict[str, object]]:
    index, model, profile, output_dir, force, max_specs = payload
    return int(index), run_job(
        str(model), profile, Path(output_dir), bool(force), max_specs
    )


def _merge_outputs(
    output_dir: Path,
    paper_dir: Path,
    profiles: tuple[cpo.CpoHardwareProfile, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    bases = []
    tp_fronts = []
    profile_fronts = []
    summaries = []
    for profile in profiles:
        for model in MODELS:
            paths = _job_paths(output_dir, model, profile)
            bases.append(pd.read_csv(paths["base"]))
            tp_fronts.append(pd.read_csv(paths["tp"]))
            profile_fronts.append(pd.read_csv(paths["profile"]))
            summaries.append(json.loads(paths["summary"].read_text()))
    base = pd.concat(bases, ignore_index=True)
    tp_frame = pd.concat(tp_fronts, ignore_index=True)
    profile_frame = pd.concat(profile_fronts, ignore_index=True)

    media_parts = []
    for _, group in tp_frame.groupby(
        ["model", "ber", "tp_degree", "media_policy"], sort=True
    ):
        media_parts.append(reliability._pareto(group))
    media = pd.concat(media_parts, ignore_index=True)

    global_parts = []
    for _, group in profile_frame.groupby(["model", "ber"], sort=True):
        global_parts.append(reliability._pareto(group))
    global_front = pd.concat(global_parts, ignore_index=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    paper_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "candidate_base.csv.gz": base,
        "tp_frontiers.csv.gz": tp_frame,
        "media_tp_frontiers.csv.gz": media,
        "global_frontiers.csv": global_front,
        "run_summary.csv": pd.DataFrame(summaries),
    }
    for name, frame in outputs.items():
        compression = "gzip" if name.endswith(".gz") else None
        frame.to_csv(output_dir / name, index=False, compression=compression)
        frame.to_csv(paper_dir / name, index=False, compression=compression)
    return base, media


def _knee(frame: pd.DataFrame) -> pd.Series:
    score = (
        frame.interactivity_per_s
        / max(float(frame.interactivity_per_s.max()), 1e-30)
        * frame.tgs_tok_s
        / max(float(frame.tgs_tok_s.max()), 1e-30)
    )
    return frame.loc[score.idxmax()]


def select_validation_points(
    media: pd.DataFrame,
    tp_values: tuple[int, ...] = (32, 256, 1024),
) -> pd.DataFrame:
    selected = []
    for (model, ber, tp, media_policy), group in media.groupby(
        ["model", "ber", "tp_degree", "media_policy"], sort=True
    ):
        if int(tp) not in tp_values or not (
            np.isclose(float(ber), min(BERS))
            or np.isclose(float(ber), max(BERS))
        ):
            continue
        row = _knee(group).to_frame().T
        row["selection_reason"] = "tp-specific-knee"
        row["validation_point_id"] = row.apply(
            lambda value: _stable_id(
                {
                    "candidate": value.candidate_id,
                    "ber": float(value.ber),
                    "fec": value.fec_profile,
                    "retry": value.retry_mode,
                    "buffer": int(value.retry_buffer_bytes),
                }
            ),
            axis=1,
        )
        selected.append(row)
    result = pd.concat(selected, ignore_index=True)
    return result.drop_duplicates("validation_point_id").reset_index(drop=True)


def plot_frontiers(media: pd.DataFrame, output: Path) -> None:
    colors = plt.get_cmap("viridis")(
        np.linspace(0.05, 0.95, len(TP_DEGREES))
    )
    color_by_tp = dict(zip(TP_DEGREES, colors))
    plt.rcParams.update(
        {
            "font.size": 7.0,
            "axes.labelsize": 7.2,
            "axes.titlesize": 7.5,
            "xtick.labelsize": 6.3,
            "ytick.labelsize": 6.3,
            "legend.fontsize": 6.1,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(7.05, 3.6), sharex=False)
    for row_index, ber in enumerate((min(BERS), max(BERS))):
        for column_index, model in enumerate(MODELS):
            axis = axes[row_index, column_index]
            subset = media[
                media.model.eq(model) & np.isclose(media.ber, ber)
            ]
            for tp in TP_DEGREES:
                for media_policy, marker, linestyle in (
                    ("oe_original", "o", "--"),
                    ("cpo_full_optical", "s", "-"),
                ):
                    group = subset[
                        subset.tp_degree.eq(tp)
                        & subset.media_policy.eq(media_policy)
                    ].sort_values("interactivity_per_s")
                    if group.empty:
                        continue
                    axis.plot(
                        group.interactivity_per_s,
                        group.tgs_tok_s,
                        color=color_by_tp[tp],
                        marker=marker,
                        fillstyle=(
                            "none" if media_policy == "oe_original" else "full"
                        ),
                        markersize=2.0,
                        linewidth=0.75,
                        linestyle=linestyle,
                    )
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.grid(True, which="major", alpha=0.2, linewidth=0.45)
            axis.spines[["top", "right"]].set_visible(False)
            if row_index == 0:
                axis.set_title(MODEL_LABELS[model])
            if column_index == 0:
                axis.set_ylabel(
                    f"TGS (tokens/GPU/s)\nBER={ber:.0e}"
                )
            if row_index == 1:
                axis.set_xlabel("Interactivity = 1/TPOT (tokens/s)")
    handles = [
        plt.Line2D(
            [], [], color=color_by_tp[tp], marker="o", linewidth=0.8, label=f"TP {tp}"
        )
        for tp in TP_DEGREES
    ]
    handles.extend(
        [
            plt.Line2D([], [], color="#555555", marker="o", fillstyle="none",
                       linestyle="--", label="O/E"),
            plt.Line2D([], [], color="#555555", marker="s", linestyle="-",
                       label="CPO"),
        ]
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=8,
        frameon=False,
        columnspacing=0.7,
        handlelength=1.3,
    )
    fig.subplots_adjust(
        left=0.09, right=0.995, bottom=0.12, top=0.88, wspace=0.28, hspace=0.32
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def write_report(
    output_dir: Path,
    media: pd.DataFrame,
    selected: pd.DataFrame,
) -> None:
    summaries = pd.read_csv(output_dir / "run_summary.csv")
    base = pd.read_csv(output_dir / "candidate_base.csv.gz")
    cpo_front = media[media.media_policy.eq("cpo_full_optical")].copy()
    cpo_front["hardware_profile"] = (
        cpo_front.channels.astype(int).astype(str)
        + "x"
        + cpo_front.serdes_gbps.astype(int).astype(str)
        + "g"
    )
    profile_counts = cpo_front.hardware_profile.value_counts()
    protection = (
        cpo_front.groupby("ber", sort=True)
        .agg(
            fec_profile=("fec_profile", lambda values: values.mode().iat[0]),
            retry_mode=("retry_mode", lambda values: values.mode().iat[0]),
            retry_buffer_kb=(
                "retry_buffer_kb",
                lambda values: int(values.mode().iat[0]),
            ),
        )
        .reset_index()
    )
    lines = [
        "# Expanded CPO Surrogate Sweep",
        "",
        "The sweep covers TP at 32, 64, 128, 256, 512, and 1024; EP at "
        "1, 8, and 32 where the product divides 1024 GPUs; PCP, DCP, batch, "
        "topology, virtual-channel capacity, CPO channel count, SerDes rate, "
        "BER, FEC, retransmission strategy, and retransmission-buffer "
        "capacity.",
        "",
        f"- Serving candidates: {int(summaries.serving_candidates.sum()):,}",
        f"- Protection-anchor evaluations: "
        f"{int(summaries.stage1_evaluations.sum()):,}",
        f"- Candidates retained for the full protection sweep: "
        f"{int(summaries.shortlisted_candidates.sum()):,}",
        f"- Full protection evaluations: "
        f"{int(summaries.stage2_evaluations.sum()):,}",
        f"- TP-specific media-frontier rows: {len(media):,}",
        f"- Points selected for packet validation: {len(selected):,}",
        "",
        "The full BER, FEC, retransmission, and buffer Cartesian product is "
        "evaluated on a TP-specific Pareto shortlist. It is not evaluated "
        "for serving candidates already dominated at the protection anchors.",
        "",
        "Packet-derived accuracy is reported in "
        "`../case2_cpo_complete_validation/REPORT.md`.",
        "",
        "## Sweep Observations",
        "",
        f"- Every CPO media-frontier point uses "
        f"{profile_counts.index[0]} ({int(profile_counts.iloc[0])} points). "
        "The sweep has no power, area, or shoreline budget, so lower-bandwidth "
        "CPO profiles are dominated rather than traded against implementation "
        "cost.",
        f"- Every shortlisted serving point uses EP=1 "
        f"({int(base.ep.eq(1).sum())} of {len(base)} points).",
        "- The modal protection choice changes with BER:",
    ]
    lines.extend(
        f"  - BER={row.ber:g}: {row.fec_profile}, {row.retry_mode}, "
        f"{int(row.retry_buffer_kb)} KiB."
        for row in protection.itertuples(index=False)
    )
    (output_dir / "REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="ascii"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--paper-dir", type=Path, default=PAPER_DIR)
    parser.add_argument("--figure-dir", type=Path, default=FIGURE_DIR)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-specs", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    unknown = set(args.models) - set(MODELS)
    if unknown:
        raise ValueError(f"unsupported models: {sorted(unknown)}")
    profiles = hardware_profiles()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (
            index,
            model,
            profile,
            args.output_dir,
            args.force,
            args.max_specs,
        )
        for index, (profile, model) in enumerate(
            (profile, model)
            for profile in profiles
            for model in args.models
        )
    ]
    if args.workers > 1:
        completed = {}
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(_run_job, job): job[0] for job in jobs}
            for future in as_completed(futures):
                index, summary = future.result()
                completed[index] = summary
        if len(completed) != len(jobs):
            raise RuntimeError("not all CPO sweep jobs completed")
    else:
        for job in jobs:
            _run_job(job)

    if set(args.models) != set(MODELS):
        print("[cpo-complete] subset run finished; skip aggregate outputs")
        return
    _, media = _merge_outputs(args.output_dir, args.paper_dir, profiles)
    selected = select_validation_points(media)
    selected.to_csv(args.output_dir / "validation_points.csv", index=False)
    selected.to_csv(args.paper_dir / "validation_points.csv", index=False)
    plot_frontiers(
        media, args.figure_dir / "fig-case2-cpo-complete-tp-sweep.pdf"
    )
    write_report(args.output_dir, media, selected)
    (args.paper_dir / "REPORT.md").write_text(
        (args.output_dir / "REPORT.md").read_text(encoding="ascii"),
        encoding="ascii",
    )
    print(
        f"[cpo-complete] wrote {len(media):,} media/TP frontier rows and "
        f"{len(selected):,} packet-validation points",
        flush=True,
    )


if __name__ == "__main__":
    main()
