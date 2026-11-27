#!/usr/bin/env python3
"""Evaluate Case Study I pool bandwidth and latency sensitivity around G1."""

from __future__ import annotations

import copy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import pool_params
import run_case1_h200_surrogate as case1
from pdsplit_strategies import STRATEGIES
from prefill_bulk_model import load_profile as load_surrogate_profile
from serving_parallelism import load_parallelism_profile, parallel_variants
from serving_roofline import load_model_profile


REPO = Path(__file__).resolve().parents[1]
CSV_OUTPUT = (
    REPO
    / "doc/paper/experiments/dse_results/case1_pool_sensitivity.csv"
)
FIGURE_OUTPUT = REPO / "doc/paper/figures/fig-case1-pool-sensitivity.pdf"

MODEL = "glm-5.2"
CONTEXT = "1m"
BATCH = 64
STRATEGY = "tp16_full"
SPEC_ID = "topo061"
POOL_NODES = 46
BASE_BANDWIDTH_GBPS = 3_200.0
BASE_LATENCY_US = 20.0
BANDWIDTHS_GBPS = (50, 100, 200, 400, 800, 1_600, 3_200, 6_400)
LATENCIES_US = (1, 5, 20, 100, 500, 1_000, 5_000, 10_000, 20_000)


def select_source_row() -> pd.Series:
    source = pd.read_csv(case1.DEFAULT_INPUT)
    selected = source[
        source["model"].eq(MODEL)
        & source["context"].eq(CONTEXT)
        & source["batch"].eq(BATCH)
        & source["strategy"].eq(STRATEGY)
        & source["spec_id"].eq(SPEC_ID)
        & source["pool_tier"].eq("hbf")
        & source["pool_nodes"].eq(POOL_NODES)
        & source["pool_content"].eq("kv")
        & source["pool_fanout"].eq("sidecar")
    ]
    if len(selected) != 1:
        raise RuntimeError(f"expected one G1 source row, found {len(selected)}")
    return selected.iloc[0]


def main(output=CSV_OUTPUT, *, render=True) -> None:
    row = select_source_row()
    spec = case1.canonical_specs([SPEC_ID])[SPEC_ID]
    strategy = STRATEGIES[STRATEGY]
    parallelism_profile = load_parallelism_profile()
    model = load_model_profile(MODEL)
    variants = parallel_variants(strategy, model, parallelism_profile)
    variant = next(
        item for item in variants if item.pcp == 16 and item.dcp == 16
    )
    surrogate_profile = load_surrogate_profile(case1.DEFAULT_PROFILE, context_path=None)
    prefill = case1.prefill_communication(
        row,
        strategy,
        variant,
        spec,
        surrogate_profile,
        chunk_tokens=case1.DEFAULT_PREFILL_CHUNK_TOKENS,
        input_tokens=8192,
        kv_context_tokens=case1.CONTEXTS[CONTEXT],
    )
    decode = case1.decode_communication(
        row,
        strategy,
        variant,
        spec,
        surrogate_profile,
        case1.DEFAULT_OUTPUT_TOKENS - 1,
    )
    kv_transfer = case1.kv_transfer_us(row, strategy, spec)

    def pool_cap(active_gpus: int) -> float:
        active = spec.rebuild_at(active_gpus)
        return min(
            active_gpus * case1.ENDPOINT_BANDWIDTH_GBPS_BYTES,
            active.bisection_bw_gbps / 8.0,
        )

    original_tier = copy.deepcopy(pool_params.STORAGE_TIERS["hbf"])

    def evaluate(bandwidth_gbps: float, latency_us: float) -> dict[str, float]:
        pool_params.STORAGE_TIERS["hbf"]["read_bw_gbps"] = bandwidth_gbps
        pool_params.STORAGE_TIERS["hbf"]["read_latency_ns"] = latency_us * 1e3
        case1.roofline.remote_memory_service.cache_clear()
        result = case1.roofline._evaluate(
            row,
            strategy,
            variant,
            prefill,
            decode,
            kv_transfer,
            "hbf",
            POOL_NODES,
            "kv",
            "sidecar",
            parallelism_profile,
            pool_bandwidth_cap_fn=pool_cap,
            decode_steps=case1.DEFAULT_OUTPUT_TOKENS - 1,
            prefill_batch=BATCH,
            prefill_chunk_tokens=case1.DEFAULT_PREFILL_CHUNK_TOKENS,
            prefill_input_tokens=8192,
            kv_context_tokens=case1.CONTEXTS[CONTEXT],
            prefill_kv_shards=variant.pcp,
        )
        tgs = case1.end_to_end_tgs_per_gpu(
            input_tokens=8192,
            output_tokens=case1.DEFAULT_OUTPUT_TOKENS,
            prefill_time_us=float(result["prefill_total_us"]),
            decode_time_us=float(result["d_decode_us"]),
            replicas=int(result["effective_replicas"]),
            batch=BATCH,
            gpus=case1.CASE1_GPUS,
            disaggregated=bool(result["strategy_mode"] == "disaggregated"),
        )
        return {
            "tgs_tok_gpu_s": tgs,
            "interactivity_tok_s": float(result["interactivity_per_s"]),
            "effective_pool_bandwidth_gbps": float(
                result["decode_pool_bandwidth_gbps"]
            ),
        }

    try:
        baseline = evaluate(BASE_BANDWIDTH_GBPS, BASE_LATENCY_US)
        rows: list[dict[str, float | str]] = []
        for bandwidth in BANDWIDTHS_GBPS:
            result = evaluate(float(bandwidth), BASE_LATENCY_US)
            rows.append(
                {
                    "sweep": "bandwidth",
                    "value": float(bandwidth),
                    "bandwidth_gbps_per_node": float(bandwidth),
                    "latency_us": BASE_LATENCY_US,
                    **result,
                }
            )
        for latency in LATENCIES_US:
            result = evaluate(BASE_BANDWIDTH_GBPS, float(latency))
            rows.append(
                {
                    "sweep": "latency",
                    "value": float(latency),
                    "bandwidth_gbps_per_node": BASE_BANDWIDTH_GBPS,
                    "latency_us": float(latency),
                    **result,
                }
            )
    finally:
        pool_params.STORAGE_TIERS["hbf"].update(original_tier)
        case1.roofline.remote_memory_service.cache_clear()

    frame = pd.DataFrame(rows)
    frame["normalized_tgs"] = (
        frame["tgs_tok_gpu_s"] / baseline["tgs_tok_gpu_s"]
    )
    frame["normalized_interactivity"] = (
        frame["interactivity_tok_s"]
        / baseline["interactivity_tok_s"]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    if not render:
        return

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 6.5,
            "axes.labelsize": 6.5,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "lines.linewidth": 1.1,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(3.45, 1.48))
    styles = (
        ("normalized_tgs", "TGS", "#00796b", "o"),
        ("normalized_interactivity", "Interactivity", "#555555", "s"),
    )
    for axis, sweep, xlabel, baseline_value in (
        (axes[0], "bandwidth", "Read bandwidth/node (GB/s)", BASE_BANDWIDTH_GBPS),
        (axes[1], "latency", "Fixed latency ($\\mu$s)", BASE_LATENCY_US),
    ):
        subset = frame[frame["sweep"].eq(sweep)].sort_values("value")
        for column, label, color, marker in styles:
            axis.plot(
                subset["value"],
                subset[column],
                label=label,
                color=color,
                marker=marker,
                markersize=2.8,
            )
        axis.axvline(
            baseline_value, color="#999999", linestyle=":", linewidth=0.8
        )
        axis.set_xscale("log")
        axis.set_xlabel(xlabel)
        axis.set_ylim(0.3, 1.06)
        axis.grid(axis="y", color="#dddddd", linewidth=0.5)
    axes[0].set_ylabel("Normalized metric")
    axes[0].set_title("(a) Bandwidth")
    axes[1].set_title("(b) Latency")
    axes[1].legend(
        loc="lower left",
        frameon=False,
        borderaxespad=0.2,
        handlelength=1.5,
    )
    figure.subplots_adjust(left=0.13, right=0.995, bottom=0.25, top=0.84, wspace=0.28)
    FIGURE_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_OUTPUT)
    plt.close(figure)


if __name__ == "__main__":
    main()
