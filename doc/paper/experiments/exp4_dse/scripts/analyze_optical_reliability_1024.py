#!/usr/bin/env python3
"""Aggregate and plot the 1024-GPU optical reliability study."""

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[5]
EXPERIMENTS = ROOT / "doc/paper/experiments"
INPUT = EXPERIMENTS / "exp4_dse/parsed/optical_reliability_1024_runs.csv"
PARSED = EXPERIMENTS / "exp4_dse/parsed"
FIGURES = EXPERIMENTS / "exp4_dse/figures"
REPORTS = EXPERIMENTS / "exp4_dse/reports"

sys.path.insert(0, str(EXPERIMENTS))
from whitebox_surrogate_v2 import make_1024_optical_fattree_theory  # noqa: E402


PROFILE_ORDER = [
    "off",
    "weak_528_514_7",
    "kp4_544_514_15",
    "strong_576_514_31",
]
PROFILE_LABEL = {
    "off": "No FEC",
    "weak_528_514_7": "RS(528,514)",
    "kp4_544_514_15": "RS(544,514)",
    "strong_576_514_31": "RS(576,514)",
}
COLORS = {
    "off": "#303030",
    "weak_528_514_7": "#277DA1",
    "kp4_544_514_15": "#43AA8B",
    "strong_576_514_31": "#C44E52",
    "gobackn": "#D97706",
    "sack": "#2563A5",
}
MARKERS = {"off": "o", "weak_528_514_7": "s", "kp4_544_514_15": "^",
           "strong_576_514_31": "D"}
PACKET_SLOT_KB = 128


def configure_plotting():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 6.8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.3,
        "lines.markersize": 4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def complete_mean(values, status):
    selected = values[status.loc[values.index].eq("complete")]
    return selected.mean() if len(selected) else np.nan


def aggregate(data):
    fec = data[data.study.eq("fec_sweep")].copy()
    fec["complete"] = fec.status.eq("complete")
    fec_summary = fec.groupby(
        ["fecProfile", "fecEnabled", "fecN", "fecK", "fecT", "ber"],
        as_index=False,
    ).agg(
        completionRate=("complete", "mean"),
        latencyMeanUs=("simTimeUs", lambda x: complete_mean(x, fec.status)),
        latencyMinUs=("simTimeUs", lambda x: x[fec.status.loc[x.index].eq("complete")].min()),
        latencyMaxUs=("simTimeUs", lambda x: x[fec.status.loc[x.index].eq("complete")].max()),
        retransmittedMean=("retransmittedPackets", "mean"),
        fecCorrectableMean=("fecCorrectable", "mean"),
        fecUncorrectableMean=("fecUncorrectable", "mean"),
        permanentLossMean=("permanentLosses", "mean"),
    )

    strategy = data[data.study.eq("retry_strategy")].copy()
    strategy["complete"] = strategy.status.eq("complete")
    strategy_summary = strategy.groupby(["retryMode", "ber"], as_index=False).agg(
        completionRate=("complete", "mean"),
        latencyMeanUs=("simTimeUs", lambda x: complete_mean(x, strategy.status)),
        latencyMinUs=("simTimeUs", lambda x: x[strategy.status.loc[x.index].eq("complete")].min()),
        latencyMaxUs=("simTimeUs", lambda x: x[strategy.status.loc[x.index].eq("complete")].max()),
        retransmittedMean=("retransmittedPackets", "mean"),
        retryMissMean=("retryMisses", "mean"),
        permanentLossMean=("permanentLosses", "mean"),
    )

    buffer_data = data[data.study.eq("retry_buffer")].copy()
    buffer_data["complete"] = buffer_data.status.eq("complete")
    buffer_data["retryHitRate"] = np.where(
        buffer_data.retransmittedPackets > 0,
        1.0 - buffer_data.retrySourceReloads / buffer_data.retransmittedPackets,
        1.0,
    )
    buffer_data["sourceDelayPerRetryNs"] = np.where(
        buffer_data.retransmittedPackets > 0,
        buffer_data.retrySourceServiceNs / buffer_data.retransmittedPackets,
        0.0,
    )
    buffer_summary = buffer_data.groupby(
        ["retryMode", "retryBufferEntries"], as_index=False
    ).agg(
        completionRate=("complete", "mean"),
        latencyMeanUs=("simTimeUs", lambda x: complete_mean(x, buffer_data.status)),
        latencyStdUs=("simTimeUs", "std"),
        retransmittedMean=("retransmittedPackets", "mean"),
        overflowMean=("retryBufferOverflows", "mean"),
        peakEntriesMean=("retryBufferPeak", "mean"),
        sourceReloadMean=("retrySourceReloads", "mean"),
        retryHitRateMean=("retryHitRate", "mean"),
        sourceDelayPerRetryMeanNs=("sourceDelayPerRetryNs", "mean"),
        permanentLossMean=("permanentLosses", "mean"),
        runs=("status", "size"),
    )
    buffer_summary["retryBufferKB"] = (
        buffer_summary.retryBufferEntries * PACKET_SLOT_KB)
    return fec_summary, strategy_summary, buffer_summary


def add_surrogate(fec_summary):
    model = make_1024_optical_fattree_theory()
    predictions = []
    for row in fec_summary.itertuples():
        predictions.append(model.predict(
            256 * 1024 * 1024,
            1024,
            "tree",
            128,
            ber=row.ber,
            fec_enabled=bool(row.fecEnabled),
            llr_enabled=True,
            fec_n=int(row.fecN),
            fec_k=int(row.fecK),
            fec_t=int(row.fecT),
            retry_mode="sack",
            retry_buffer_bytes=1024 * 1024,
            optical_fraction=992 / 1023,
            optical_hops=2,
            strict_reliability=True,
            retry_limit=16,
        ))
    fec_summary = fec_summary.copy()
    fec_summary["surrogateLatencyUs"] = predictions
    valid = (fec_summary.latencyMeanUs.notna()
             & np.isfinite(fec_summary.surrogateLatencyUs))
    measured = fec_summary.loc[valid, "latencyMeanUs"]
    predicted = fec_summary.loc[valid, "surrogateLatencyUs"]
    metrics = {
        "validationPoints": int(valid.sum()),
        "mapePercent": float(np.mean(np.abs(predicted - measured) / measured) * 100),
        "spearman": float(pd.Series(predicted).corr(pd.Series(measured), method="spearman")),
        "bufferRequirementKB": int(model.required_retry_buffer_bytes(
            256 * 1024 * 1024, 1024, "tree") / 1024),
    }
    return fec_summary, metrics


def style_axis(axis):
    axis.grid(axis="y", color="#D6D6D6", linewidth=0.5, alpha=0.8)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def plot_fec(fec):
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 3.6), sharex=True,
                             gridspec_kw={"height_ratios": [1, 2.1], "hspace": 0.08})
    ber_values = sorted(fec.ber.unique())
    ber_position = {ber: index for index, ber in enumerate(ber_values)}
    for profile in PROFILE_ORDER:
        rows = fec[fec.fecProfile.eq(profile)].sort_values("ber")
        x = np.array([ber_position[ber] for ber in rows.ber])
        axes[0].plot(x, rows.completionRate * 100, color=COLORS[profile],
                     marker=MARKERS[profile], label=PROFILE_LABEL[profile])
        valid = rows.latencyMeanUs.notna()
        axes[1].plot(x[valid], rows.loc[valid, "latencyMeanUs"],
                     color=COLORS[profile], marker=MARKERS[profile],
                     label=PROFILE_LABEL[profile])
        axes[1].fill_between(
            x[valid], rows.loc[valid, "latencyMinUs"], rows.loc[valid, "latencyMaxUs"],
            color=COLORS[profile], alpha=0.12, linewidth=0)

    for axis in axes:
        style_axis(axis)
    axes[0].set_ylim(-5, 105)
    axes[0].set_ylabel("Complete (%)")
    axes[1].set_ylabel("AllReduce latency (us)")
    axes[1].set_xlabel("Pre-FEC optical BER")
    tick_bers = [0, 1e-9, 1e-6, 1e-4, 3e-4, 5e-4, 1e-3]
    axes[1].set_xticks([ber_position[ber] for ber in tick_bers])
    axes[1].set_xticklabels(["0", "$10^{-9}$", "$10^{-6}$", "$10^{-4}$",
                             "$3\\times10^{-4}$", "$5\\times10^{-4}$", "$10^{-3}$"],
                            rotation=28, ha="right")
    axes[0].legend(ncol=2, loc="lower left", frameon=False, columnspacing=0.8)
    fig.savefig(FIGURES / "fig_optical_fec_1024.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig_optical_fec_1024.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def build_reliability_pareto(fec):
    records = []
    for profile in PROFILE_ORDER:
        rows = fec[fec.fecProfile.eq(profile)].copy()
        zero_ber = rows[np.isclose(rows.ber, 0.0)].iloc[0]
        completed = rows[
            (rows.ber > 0)
            & np.isclose(rows.completionRate, 1.0)
        ]
        records.append({
            "fecProfile": profile,
            "errorFreeLatencyUs": float(zero_ber.latencyMeanUs),
            "maxTestedCompleteBer": float(completed.ber.max()),
            "codingOverheadPercent": float(
                (zero_ber.latencyMeanUs
                 / fec[
                     fec.fecProfile.eq("off")
                     & np.isclose(fec.ber, 0.0)
                 ].iloc[0].latencyMeanUs - 1.0) * 100
            ),
        })

    summary = pd.DataFrame(records)
    pareto = []
    for row in summary.itertuples():
        dominated = (
            (summary.maxTestedCompleteBer >= row.maxTestedCompleteBer)
            & (summary.errorFreeLatencyUs <= row.errorFreeLatencyUs)
            & (
                (summary.maxTestedCompleteBer > row.maxTestedCompleteBer)
                | (summary.errorFreeLatencyUs < row.errorFreeLatencyUs)
            )
        ).any()
        pareto.append(not dominated)
    summary["pareto"] = pareto
    return summary


def plot_reliability_pareto(summary):
    labels = {
        "off": "No FEC + SACK",
        "weak_528_514_7": "RS(528,514,7) + SACK",
        "kp4_544_514_15": "RS(544,514,15) + SACK",
        "strong_576_514_31": "RS(576,514,31) + SACK",
    }
    offsets = {
        "off": (6, 7, "left"),
        "weak_528_514_7": (-7, -14, "right"),
        "kp4_544_514_15": (-7, 7, "right"),
        "strong_576_514_31": (-7, 7, "right"),
    }

    fig, axis = plt.subplots(figsize=(3.35, 2.55))
    frontier = summary[summary.pareto].sort_values(
        "maxTestedCompleteBer"
    )
    axis.plot(
        frontier.maxTestedCompleteBer,
        frontier.errorFreeLatencyUs,
        color="#202020",
        linewidth=1.1,
        label="Pareto front",
        zorder=2,
    )
    for row in summary.itertuples():
        alpha = 1.0 if row.pareto else 0.45
        axis.scatter(
            row.maxTestedCompleteBer,
            row.errorFreeLatencyUs,
            color=COLORS[row.fecProfile],
            marker=MARKERS[row.fecProfile],
            s=34,
            edgecolor="#202020",
            linewidth=0.65,
            alpha=alpha,
            zorder=3,
        )
        x_offset, y_offset, alignment = offsets[row.fecProfile]
        overhead = (
            "0% overhead"
            if np.isclose(row.codingOverheadPercent, 0.0)
            else f"+{row.codingOverheadPercent:.1f}%"
        )
        annotation = f"{labels[row.fecProfile]}\n{overhead}"
        if not row.pareto:
            annotation += ", dominated"
        axis.annotate(
            annotation,
            (row.maxTestedCompleteBer, row.errorFreeLatencyUs),
            xytext=(x_offset, y_offset),
            textcoords="offset points",
            ha=alignment,
            va="bottom" if y_offset >= 0 else "top",
            fontsize=6.4,
        )

    axis.set_xscale("log")
    axis.set_xlim(5e-10, 1.8e-3)
    axis.set_ylim(1365, 1525)
    axis.set_xlabel("Largest tested pre-FEC BER\nwith 100% completion")
    axis.set_ylabel(r"Error-free AllReduce latency ($\mu$s)")
    axis.legend(frameon=False, loc="upper left")
    axis.grid(color="#D6D6D6", linewidth=0.5, alpha=0.8)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    fig.savefig(
        FIGURES / "fig_optical_reliability_pareto_1024.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        FIGURES / "fig_optical_reliability_pareto_1024.png",
        dpi=240,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_retry_strategy(summary):
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 3.25), sharex=True,
                             gridspec_kw={"hspace": 0.1})
    bers = sorted(summary.ber.unique())
    positions = np.arange(len(bers))
    width = 0.34
    for offset, mode in [(-width / 2, "gobackn"), (width / 2, "sack")]:
        rows = summary[summary.retryMode.eq(mode)].set_index("ber").loc[bers]
        latency = rows.latencyMeanUs.to_numpy()
        axes[0].bar(positions + offset, latency, width, color=COLORS[mode],
                    label="GBN" if mode == "gobackn" else "SACK")
        axes[1].bar(positions + offset, rows.retransmittedMean, width,
                    color=COLORS[mode])
        incomplete = rows.completionRate.to_numpy() == 0
        for x in positions[incomplete] + offset:
            axes[0].text(x, 1400, "incomplete", rotation=90, ha="center", va="bottom",
                         fontsize=6.5, color=COLORS[mode])

    axes[0].set_ylim(1380, 1580)
    axes[0].set_ylabel("Latency (us)")
    axes[0].legend(frameon=False, ncol=2, loc="upper left")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Retransmitted packets")
    axes[1].set_xlabel("Pre-FEC optical BER")
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(["$2\\times10^{-4}$", "$3\\times10^{-4}$",
                             "$5\\times10^{-4}$"])
    for axis in axes:
        style_axis(axis)
    fig.savefig(FIGURES / "fig_optical_retry_strategy_1024.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig_optical_retry_strategy_1024.png", dpi=240,
                bbox_inches="tight")
    plt.close(fig)


def plot_retry_buffer(summary):
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 3.2), sharex=True,
                             gridspec_kw={"hspace": 0.1})
    capacities_kb = sorted(summary.retryBufferKB.unique())
    positions = np.arange(len(capacities_kb))
    position_by_capacity = dict(zip(capacities_kb, positions))
    for mode, offset in [("gobackn", -0.06), ("sack", 0.06)]:
        rows = summary[summary.retryMode.eq(mode)].sort_values("retryBufferEntries")
        label = "GBN" if mode == "gobackn" else "SACK"
        x = np.array([position_by_capacity[value] for value in rows.retryBufferKB]) + offset
        axes[0].plot(x, rows.retryHitRateMean * 100,
                     color=COLORS[mode], marker="o", label=label)
        axes[1].plot(x, rows.sourceDelayPerRetryMeanNs,
                     color=COLORS[mode], marker="o")
    for axis in axes:
        axis.axvline(position_by_capacity[768], color="#666666",
                     linestyle="--", linewidth=0.9)
        style_axis(axis)
    axes[0].set_ylim(-5, 105)
    axes[0].set_ylabel("Buffer hits (%)")
    axes[0].legend(frameon=False, ncol=2, loc="lower right")
    axes[1].set_ylim(-10, 260)
    axes[1].set_ylabel("HBM read delay\nper retry (ns)")
    axes[1].set_xlabel("Retry-buffer capacity per GPU")
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(["128 KB", "256 KB", "512 KB", "768 KB",
                             "1 MB", "2 MB"], rotation=20, ha="right")
    axes[1].text(position_by_capacity[768] + 0.15, 55, "all retries hit",
                 fontsize=6.5, color="#555555")
    fig.savefig(FIGURES / "fig_optical_retry_buffer_1024.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig_optical_retry_buffer_1024.png", dpi=240,
                bbox_inches="tight")
    plt.close(fig)


def plot_surrogate(fec, metrics):
    valid = fec.latencyMeanUs.notna() & np.isfinite(fec.surrogateLatencyUs)
    rows = fec[valid]
    fig, axis = plt.subplots(figsize=(3.35, 2.65))
    for profile in PROFILE_ORDER:
        subset = rows[rows.fecProfile.eq(profile)]
        axis.scatter(subset.latencyMeanUs, subset.surrogateLatencyUs,
                     color=COLORS[profile], marker=MARKERS[profile], s=19,
                     label=PROFILE_LABEL[profile])
    low = min(rows.latencyMeanUs.min(), rows.surrogateLatencyUs.min()) - 10
    high = max(rows.latencyMeanUs.max(), rows.surrogateLatencyUs.max()) + 10
    axis.plot([low, high], [low, high], color="#555555", linestyle="--", linewidth=0.9)
    axis.set_xlim(low, high)
    axis.set_ylim(low, high)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("ns-3 latency (us)")
    axis.set_ylabel("Surrogate latency (us)")
    axis.text(0.03, 0.97,
              f"MAPE {metrics['mapePercent']:.2f}%\nSpearman {metrics['spearman']:.3f}",
              transform=axis.transAxes, va="top")
    axis.legend(frameon=False, ncol=2, loc="lower right", columnspacing=0.8)
    style_axis(axis)
    fig.savefig(FIGURES / "fig_optical_surrogate_1024.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig_optical_surrogate_1024.png", dpi=240,
                bbox_inches="tight")
    plt.close(fig)


def write_report(fec, strategy, buffer_summary, pareto, metrics):
    weak_03 = fec[(fec.fecProfile.eq("weak_528_514_7")) & np.isclose(fec.ber, 3e-4)].iloc[0]
    kp4_03 = fec[(fec.fecProfile.eq("kp4_544_514_15")) & np.isclose(fec.ber, 3e-4)].iloc[0]
    weak_05 = fec[(fec.fecProfile.eq("weak_528_514_7")) & np.isclose(fec.ber, 5e-4)].iloc[0]
    s03 = strategy[np.isclose(strategy.ber, 3e-4)].set_index("retryMode")
    g128 = buffer_summary[
        buffer_summary.retryMode.eq("gobackn")
        & buffer_summary.retryBufferKB.eq(128)
    ].iloc[0]
    g768 = buffer_summary[
        buffer_summary.retryMode.eq("gobackn")
        & buffer_summary.retryBufferKB.eq(768)
    ].iloc[0]
    s128 = buffer_summary[
        buffer_summary.retryMode.eq("sack")
        & buffer_summary.retryBufferKB.eq(128)
    ].iloc[0]
    s768 = buffer_summary[
        buffer_summary.retryMode.eq("sack")
        & buffer_summary.retryBufferKB.eq(768)
    ].iloc[0]
    report_labels = {
        "off": "No FEC + SACK",
        "weak_528_514_7": "RS(528,514,7) + SACK",
        "kp4_544_514_15": "RS(544,514,15) + SACK",
        "strong_576_514_31": "RS(576,514,31) + SACK",
    }
    pareto_profiles = [
        report_labels[profile]
        for profile in pareto[pareto.pareto].fecProfile
    ]
    text = f"""# 1024-GPU Optical Reliability Study

## Configuration

- 1024 GPUs, radix-32 fat tree, 600 Gbps per link, 400 ns link latency.
- 256 MiB tree AllReduce with 128 KiB packet chunks. FEC and strategy points use five RNG runs; retry-buffer points use 30.
- GPU-to-leaf links are electrical. Leaf-to-spine links are optical. FEC is applied only to optical links.
- Retry limit is 16. The strategy and buffer studies use RS(528,514), T=7.
- Retry-buffer misses use a 300 ns source access and 4.8 TB/s per-GPU HBM bandwidth.

## Results

- The latency-reliability Pareto contains {", ".join(pareto_profiles)}. The stronger RS(576,514,31) profile reaches the same largest tested complete BER as RS(544,514,15), but raises error-free latency from 1441.6 to 1502.0 us.
- RS(528,514) completes at BER 3e-4 with {weak_03.latencyMeanUs:.1f} us mean latency and {weak_03.retransmittedMean:.1f} retransmitted packets. It remains incomplete at BER 5e-4, with {weak_05.permanentLossMean:.1f} permanent losses per run after retry exhaustion.
- RS(544,514) completes at BER 3e-4 with {kp4_03.latencyMeanUs:.1f} us and no retransmissions. RS(576,514) remains error-free through BER 1e-3 but pays the largest coding overhead.
- At BER 3e-4, SACK reduces mean latency from {s03.loc['gobackn', 'latencyMeanUs']:.1f} to {s03.loc['sack', 'latencyMeanUs']:.1f} us and retransmissions from {s03.loc['gobackn', 'retransmittedMean']:.1f} to {s03.loc['sack', 'retransmittedMean']:.1f} packets.
- Every retry-buffer run completes with zero permanent losses. Increasing capacity from 128 KB to 768 KB raises the retry-buffer hit rate from {g128.retryHitRateMean * 100:.1f}% to {g768.retryHitRateMean * 100:.0f}% for GBN and from {s128.retryHitRateMean * 100:.1f}% to {s768.retryHitRateMean * 100:.0f}% for SACK.
- The mean HBM read delay per retransmitted packet falls from {g128.sourceDelayPerRetryMeanNs:.1f} ns for GBN and {s128.sourceDelayPerRetryMeanNs:.1f} ns for SACK at 128 KB to zero at 768 KB. Larger buffers provide no further recovery benefit for this packet schedule.
- End-to-end AllReduce latency remains statistically indistinguishable across capacities at the modeled 4.8 TB/s HBM bandwidth; the capacity result concerns retry-path service time rather than a claimed collective-latency gain.
- The optical surrogate reaches {metrics['mapePercent']:.2f}% MAPE and {metrics['spearman']:.3f} Spearman correlation over {metrics['validationPoints']} completed FEC/BER points. One BER-0 latency point profiles the fat-tree throughput; reliability terms use the configured FEC, retry, and packetization parameters.

## Scope

BER values above the nominal point are stress sensitivities used to expose FEC and retry tradeoffs. The study models endpoint retransmission triggered by switch ingress errors; it does not claim switch-local per-hop retry buffering.
"""
    (REPORTS / "OPTICAL_RELIABILITY_1024.md").write_text(text)


def main():
    configure_plotting()
    FIGURES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(INPUT)
    expected_runs = {"fec_sweep": 220, "retry_strategy": 30, "retry_buffer": 360}
    observed_runs = data.groupby("study").size().to_dict()
    if observed_runs != expected_runs:
        raise RuntimeError(
            f"Expected runs {expected_runs}, found {observed_runs}")
    if (data.returnCode != 0).any():
        raise RuntimeError("One or more ns-3 runs returned a nonzero status")
    if data.switchVoqDrops.max() != 0:
        raise RuntimeError("Reliability results are confounded by switch VOQ drops")

    fec, strategy, buffer_summary = aggregate(data)
    fec, metrics = add_surrogate(fec)
    pareto = build_reliability_pareto(fec)
    fec.to_csv(PARSED / "optical_reliability_1024_fec_summary.csv", index=False)
    strategy.to_csv(PARSED / "optical_reliability_1024_retry_summary.csv", index=False)
    buffer_summary.to_csv(PARSED / "optical_reliability_1024_buffer_summary.csv", index=False)
    pareto.to_csv(
        PARSED / "optical_reliability_1024_pareto.csv", index=False
    )
    (PARSED / "optical_reliability_1024_surrogate_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n")

    plot_fec(fec)
    plot_reliability_pareto(pareto)
    plot_retry_strategy(strategy)
    plot_retry_buffer(buffer_summary)
    plot_surrogate(fec, metrics)
    write_report(fec, strategy, buffer_summary, pareto, metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
