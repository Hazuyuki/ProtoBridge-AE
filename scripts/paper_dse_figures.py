#!/usr/bin/env python3
"""Generate paper DSE figures and a machine-readable claim ledger.

All plots are derived from committed raw sweep tables.  The script keeps the
original tables immutable and records the filters used for each headline.
"""

from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from pool_params import STORAGE_TIERS  # noqa: E402
from scale_placement import compute_physics  # noqa: E402
from serving_roofline import DECODE_TOKENS  # noqa: E402
from topo_grammar import parametric_specs  # noqa: E402


POOL_CSV = REPO / "configs/results/pool_dse/pool_dse_sweep_e2e.csv"
NODE_CSV = REPO / "configs/results/pool_dse/nodecount_saturation.csv"
VERIFY_CSV = REPO / "configs/results/pool_dse/decodefetch_verification.csv"
NVIDIA_JSON = REPO / "doc/paper/experiments/dse_results/nvidia_pool_comparison.json"
VERIFIED_CSV = REPO / "configs/results/near_pareto_validation/candidate_results.csv"
PHASE_RESULTS_CSV = REPO / "configs/results/near_pareto_validation/phase_results.csv"
PHASE_ACCURACY_CSV = REPO / "configs/results/near_pareto_validation/phase_accuracy_summary.csv"
PARALLELISM_JSON = REPO / "configs/results/frontier_parallelism_ablation.json"
PREFILL_PROFILE_JSON = REPO / "configs/results/prefill_bulk_profile.json"
PREFILL_VALIDATION_JSON = REPO / "configs/results/prefill_bulk_validation.json"
DECODE_DIRECT_CSV = REPO / "configs/results/scale_oe_dse/decode_allreduce_direct.csv"
SCALE_GLOB = str(REPO / "configs/results/scale_oe_dse/scale_oe_pdsplit_e2e_*.csv")
FIG_DIR = REPO / "doc/paper/figures"
DATA_DIR = REPO / "doc/paper/experiments/dse_results"
CURRENT_POOL_SUMMARY = DATA_DIR / "case1_h200_18x200_summary.json"
CURRENT_POOL_FRONTIER = DATA_DIR / "case1_h200_18x200_frontier.csv"

REF_COLOR = "#497A2B"
DESIGN_COLOR = "#C74732"
NO_POOL_COLOR = "#64748B"
POOL_COLOR = "#D97706"
MODEL_COLORS = {
    "deepseek-v3": "#2F6B9A",
    "glm-5.2": "#C74732",
    "qwen3-235b": "#438A68",
}
MODEL_LABELS = {
    "deepseek-v3": "DeepSeek-V3",
    "glm-5.2": "GLM-5.2",
    "qwen3-235b": "Qwen3-235B",
}
POOL_BATCHES = (1, 8, 32, 64, 128, 256, 512)
GROUP_COLORS = {
    "Sparse direct": "#2F6B9A",
    "Dense switched": "#C74732",
    "Hierarchical": "#6B5B95",
}
FAMILY_COLORS = {
    "ring": "#355C7D",
    "hypercube": "#2F6B9A",
    "mesh2d": "#78A6C8",
    "multiplane": "#A889C1",
    "nvl72": "#6B5B95",
    "leafspine": "#D97706",
    "switched": "#C74732",
    "fattree": "#438A68",
    "3levelhier": "#8A6D3B",
    "dragonflyplus": "#8B5E83",
    "railfattree": "#A65E2E",
}
FAMILY_LABELS = {
    "ring": "Ring",
    "hypercube": "Hypercube",
    "mesh2d": "2D mesh",
    "multiplane": "Multiplane",
    "nvl72": "NVL-style",
    "leafspine": "Leaf-spine",
    "switched": "Switched",
    "fattree": "Fat tree",
    "3levelhier": "3-level",
    "dragonflyplus": "Dragonfly+",
    "railfattree": "Rail fat tree",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.2,
            "axes.labelsize": 8.2,
            "axes.titlesize": 8.6,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.2,
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.6,
            "lines.linewidth": 1.6,
            "lines.markersize": 4.5,
        }
    )


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG_DIR / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def pareto_2d(data: pd.DataFrame, cost: str, benefit: str) -> pd.DataFrame:
    x = data.sort_values([cost, benefit], ascending=[True, False]).copy()
    best = -math.inf
    keep = []
    for idx, row in x.iterrows():
        value = float(row[benefit])
        if value > best:
            keep.append(idx)
            best = value
    return x.loc[keep]


def lower_left_frontier(
    data: pd.DataFrame,
    x_metric: str,
    y_metric: str,
) -> pd.DataFrame:
    """Return points that strictly improve y as x increases."""
    ranked = data.sort_values([x_metric, y_metric]).copy()
    best_y = math.inf
    keep = []
    for index, row in ranked.iterrows():
        value = float(row[y_metric])
        if value < best_y - 1e-12:
            keep.append(index)
            best_y = value
    return ranked.loc[keep]


def upper_right_frontier(
    data: pd.DataFrame,
    x_metric: str,
    y_metric: str,
) -> pd.DataFrame:
    """Return points that strictly improve y as x decreases."""
    ranked = data.sort_values(
        [x_metric, y_metric], ascending=[False, False]
    ).copy()
    best_y = -math.inf
    keep = []
    for index, row in ranked.iterrows():
        value = float(row[y_metric])
        if value > best_y + 1e-12:
            keep.append(index)
            best_y = value
    return ranked.loc[keep].sort_values(x_metric)


def canonical_pool_rows(data: pd.DataFrame) -> pd.DataFrame:
    return data[
        (data["status"] == "ok")
        & (
            (data["pool_tier"] == "none")
            | ((data["pool_tier"] != "none") & (data["pool_content"] == "kv"))
        )
    ].copy()


def load_verified(study: str) -> pd.DataFrame:
    data = pd.read_csv(VERIFIED_CSV)
    return data[
        (data["study"] == study)
        & (data["validation_complete"] == True)  # noqa: E712
    ].copy()


def plot_pool_mechanism(pool: pd.DataFrame, claim: dict) -> None:
    node = pd.read_csv(NODE_CSV)
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 4.65))

    ax = axes[0]
    lines = [
        ("pddp_24_8_x4", "8 decode GPUs", "#438A68"),
        ("pddp_8_24_x4", "24 decode GPUs", "#C74732"),
        ("pd_32_96", "96 decode GPUs", "#2F6B9A"),
    ]
    for strategy, label, color in lines:
        x = node[node["strategy"] == strategy].sort_values("nodes")
        ax.plot(x["nodes"], x["sim_time_us"] / 1000, marker="o", label=label, color=color)
    ax.axvline(22, color="#555555", linestyle=":", linewidth=1)
    ax.text(22.7, 5.0, "24-GPU\nbandwidth knee", ha="left", va="bottom", fontsize=7.2)
    ax.set_yscale("log")
    ax.set_xlabel("Pool nodes")
    ax.set_ylabel("Pool-service time (ms)")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("(a) Bandwidth saturation")

    ax = axes[1]
    nodes = np.array([1, 2, 4, 8, 16, 22, 32, 46])
    cap_tb = nodes * STORAGE_TIERS["hbf"]["capacity_gb"] / 1000
    target = pool[
        (pool["model"] == "glm-5.2")
        & (pool["context"] == "1m")
        & (pool["batch"] == claim["batch"])
        & (pool["strategy"] == claim["strategy"])
        & (pool["spec_id"] == "topo027")
        & (pool["pcp"] == claim["pcp"])
        & (pool["dcp"] == claim["dcp"])
        & (pool["pool_tier"] == "hbf")
        & (pool["pool_nodes"] == 46)
        & (pool["pool_content"] == "kv")
        & (pool["status"] == "ok")
    ].iloc[0]
    required_tb = float(target["pool_storage_gb"] / 1000)
    capacity_line, = ax.plot(
        nodes, cap_tb, marker="o", color=DESIGN_COLOR, label="HBF capacity"
    )
    ax.axhline(required_tb, color="#333333", linestyle="--", linewidth=1.1)
    feasible_nodes = nodes[cap_tb >= required_tb]
    threshold = int(feasible_nodes[0]) if len(feasible_nodes) else int(nodes[-1])
    ax.axvline(threshold, color="#555555", linestyle=":", linewidth=1)
    ax.set_xlabel("Pool nodes")
    ax.set_ylabel("Capacity (TB)")
    ax.set_ylim(0, max(cap_tb) * 1.15)
    ax.text(
        3.0,
        required_tb - 1.8,
        f"Required: {required_tb:.1f} TB",
        ha="left",
        va="top",
        fontsize=7.0,
    )
    ax.text(
        threshold - 0.8,
        required_tb * 0.63,
        f"{threshold}-node\nthreshold",
        ha="right",
        va="center",
        fontsize=7.0,
    )
    ax.legend(handles=[capacity_line], frameon=False, loc="lower right")
    ax.set_title("(b) Selected pool capacity")

    fig.subplots_adjust(hspace=0.43)
    save(fig, "fig-dse-pool-mechanism.pdf")


def _active_pool_mask(data: pd.DataFrame) -> pd.Series:
    """Identify pool rows that actually place overflow in the pool."""
    mask = data["pool_tier"].ne("none") & data["pool_content"].eq("kv")
    for column in ("pool_storage_gb", "pool_required_gb"):
        if column in data:
            values = pd.to_numeric(data[column], errors="coerce").fillna(0.0)
            mask &= values.gt(0.0)
    return mask


def pool_batch_summary(
    sweep: pd.DataFrame,
    frontier_candidates: pd.DataFrame | None = None,
) -> pd.DataFrame:
    data = sweep[
        (sweep["status"] == "ok")
        & (
            (sweep["pool_tier"] == "none")
            | (
                (sweep["pool_tier"] != "none")
                & (sweep["pool_content"] == "kv")
            )
        )
    ].copy()
    value_column = (
        "verified_tgs_tok_s" if "verified_tgs_tok_s" in data else "tgs_tok_s"
    )
    frontier = frontier_candidates if frontier_candidates is not None else data
    rows = []
    for model in MODEL_COLORS:
        for batch in [1, 8, 32, 64, 128, 256, 512]:
            x = data[(data["model"] == model) & (data["context"] == "1m") & (data["batch"] == batch)]
            no_pool = x[x["pool_tier"] == "none"]
            active_pool = x[_active_pool_mask(x)]
            # "Pool allowed" is an optional architectural feature. Its best
            # point must be selected from the union with the no-pool rows;
            # comparing against active-pool rows alone can manufacture a
            # regression by construction.
            pool_allowed = x
            best_no_pool = (
                no_pool[value_column].max() if len(no_pool) else np.nan
            )
            best_allowed = (
                pool_allowed[value_column].max() if len(pool_allowed) else np.nan
            )
            if (
                np.isfinite(best_no_pool)
                and np.isfinite(best_allowed)
                and best_allowed + 1e-9 < best_no_pool
            ):
                raise AssertionError(
                    "allowing a pool cannot lower the best TGS: "
                    f"model={model}, batch={batch}, "
                    f"allowed={best_allowed}, no_pool={best_no_pool}"
                )
            front = frontier[
                (frontier["model"] == model)
                & (frontier["context"] == "1m")
                & (frontier["batch"] == batch)
            ]
            rows.append(
                {
                    "model": model,
                    "batch": batch,
                    "best_no_pool_tgs": best_no_pool,
                    "best_pool_tgs": best_allowed,
                    "best_active_pool_tgs": (
                        active_pool[value_column].max()
                        if len(active_pool)
                        else np.nan
                    ),
                    "pool_allowed_points": int(len(pool_allowed)),
                    "active_pool_points": int(len(active_pool)),
                    "pool_option_includes_no_pool": bool(len(no_pool)),
                    "pool_front_points": int(
                        (
                            (front["verified_cost_throughput_front"] == True)  # noqa: E712
                            & (front["pool_tier"] != "none")
                        ).sum()
                    ) if "verified_cost_throughput_front" in front else 0,
                }
            )
    return pd.DataFrame(rows)


def plot_pool_batch(summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(3.45, 4.75), sharex=True)
    for ax, model in zip(axes, MODEL_COLORS):
        x = summary[summary["model"] == model]
        ax.plot(x["batch"], x["best_no_pool_tgs"], marker="o", color=NO_POOL_COLOR, linestyle="--", label="No pool")
        ax.plot(x["batch"], x["best_pool_tgs"], marker="o", color=POOL_COLOR, label="Pool allowed")
        on_front = x[
            (x["pool_front_points"] > 0)
            & x["best_active_pool_tgs"].notna()
        ]
        ax.scatter(
            on_front["batch"],
            on_front["best_active_pool_tgs"],
            s=48,
            facecolors="none",
            edgecolors="#111111",
            linewidths=0.9,
            zorder=5,
        )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([1, 8, 32, 128, 512], ["1", "8", "32", "128", "512"])
        ax.text(
            0.98,
            0.92,
            MODEL_LABELS[model],
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontweight="bold",
        )
    axes[-1].set_xlabel("Per-replica batch")
    fig.supylabel("Best TGS (tokens/GPU/s)", x=0.015)
    legend_marker = Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markeredgecolor="#111111",
        markerfacecolor="none",
        label="Pool on cost-TGS frontier",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles + [legend_marker],
        labels + [legend_marker.get_label()],
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=2,
        handletextpad=0.4,
        columnspacing=0.9,
    )
    fig.subplots_adjust(hspace=0.20, bottom=0.22, left=0.22)
    save(fig, "fig-dse-pool-batch-sensitivity.pdf")


def pool_frontier_designs(candidates: pd.DataFrame) -> pd.DataFrame:
    data = candidates[
        (candidates["context"] == "1m")
        & (candidates["verified_cost_throughput_front"] == True)  # noqa: E712
    ].copy()
    rows = []
    for (model, batch), group in data.groupby(["model", "batch"]):
        pool_front = group[group["pool_tier"] != "none"]
        if pool_front.empty:
            continue
        row = pool_front.loc[pool_front["verified_tgs_tok_s"].idxmax()]
        rows.append(
            {
                "model": model,
                "batch": int(batch),
                "front_pool_points": int(len(pool_front)),
                "pool_tier": row["pool_tier"],
                "pool_nodes": int(row["pool_nodes"]),
                "pool_fanout": row["pool_fanout"],
                "family": row["family"],
                "strategy": row["strategy"],
                "tgs_tok_s": float(row["verified_tgs_tok_s"]),
                "tco_usd": float(row["tco_usd"]),
            }
        )
    return pd.DataFrame(rows)


def pool_frontier_rows(candidates: pd.DataFrame) -> pd.DataFrame:
    front = candidates[candidates["verified_cost_throughput_front"] == True].copy()  # noqa: E712
    front["tgs_tok_s"] = front["verified_tgs_tok_s"]
    front["interactivity_us"] = front["verified_interactivity_us"]
    front["front_model"] = front["model"]
    front["front_context"] = front["context"]
    front["front_batch"] = front["batch"].astype(int)
    return front


def plot_pool_frontier_map(frontier: pd.DataFrame) -> None:
    batches = [1, 8, 32, 64, 128, 256, 512]
    model_order = ["deepseek-v3", "glm-5.2", "qwen3-235b"]
    y_position = {model: len(model_order) - 1 - i for i, model in enumerate(model_order)}
    tier_style = {
        "hbf": ("o", "#D97706", "HBF"),
        "nvme_ssd": ("s", "#2F6B9A", "NVMe SSD"),
        "lpddr5x": ("^", "#438A68", "LPDDR5X"),
    }

    fig, ax = plt.subplots(figsize=(3.45, 2.25))
    for tier, (marker, color, label) in tier_style.items():
        group = frontier[frontier["pool_tier"] == tier]
        if group.empty:
            continue
        x = [batches.index(int(batch)) for batch in group["batch"]]
        y = [y_position[model] for model in group["model"]]
        sizes = 28 + 62 * group["pool_nodes"].to_numpy() / 46
        ax.scatter(x, y, s=sizes, marker=marker, color=color, edgecolor="#222222", linewidth=0.6, label=label, zorder=3)
        for x_value, y_value, nodes in zip(x, y, group["pool_nodes"]):
            ax.text(x_value, y_value, str(int(nodes)), ha="center", va="center", color="white", fontsize=6.2, fontweight="bold", zorder=4)
    ax.set_xticks(range(len(batches)), [str(batch) for batch in batches])
    ax.set_yticks([y_position[model] for model in model_order], [MODEL_LABELS[model] for model in model_order])
    ax.set_xlabel("Per-replica batch")
    ax.set_title("Pool designs on the cost-TGS frontier")
    ax.set_xlim(-0.45, len(batches) - 0.55)
    ax.set_ylim(-0.55, len(model_order) - 0.45)
    ax.grid(axis="x", alpha=0.2)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.22), handletextpad=0.3, columnspacing=0.8)
    save(fig, "fig-dse-pool-frontier-map.pdf")


def _plot_pool_pareto_glm_detail(
    pool: pd.DataFrame,
    verified: pd.DataFrame,
    claim: dict,
) -> pd.DataFrame:
    """Plot the complete pool DSE and an interpretable fixed-load skyline."""
    full_mask = (
        (pool["status"] == "ok")
        & np.isfinite(pool["interactivity_us"])
        & np.isfinite(pool["d_decode_us"])
        & (pool["interactivity_us"] > 0)
        & (pool["d_decode_us"] > 0)
    )
    full_ttft_s = pool.loc[full_mask, "interactivity_us"] / 1e6
    full_tpot_ms = (
        pool.loc[full_mask, "d_decode_us"] / DECODE_TOKENS / 1000
    )

    slice_mask = (
        (pool["status"] == "ok")
        & (pool["model"] == "glm-5.2")
        & (pool["context"] == "1m")
        & np.isclose(
            pool["batch"] * pool["effective_replicas"],
            claim["system_batch"],
        )
    )
    search = pool.loc[slice_mask].copy()
    search["ttft_s"] = search["interactivity_us"] / 1e6
    search["tpot_ms"] = search["d_decode_us"] / DECODE_TOKENS / 1000
    search = search[
        np.isfinite(search["ttft_s"])
        & np.isfinite(search["tpot_ms"])
        & (search["ttft_s"] > 0)
        & (search["tpot_ms"] > 0)
    ]

    ranked = search.sort_values(["ttft_s", "tpot_ms", "tco_usd"])
    best_tpot = math.inf
    frontier_rows = []
    for idx, row in ranked.iterrows():
        if row["tpot_ms"] < best_tpot - 1e-12:
            frontier_rows.append(idx)
            best_tpot = float(row["tpot_ms"])
    frontier = ranked.loc[frontier_rows].copy()
    frontier["system_batch"] = (
        frontier["batch"] * frontier["effective_replicas"]
    ).astype(int)

    verified_mask = (
        (verified["status"] == "ok")
        & (verified["validation_success"] == True)  # noqa: E712
        & (verified["validation_complete"] == True)  # noqa: E712
        & (verified["model"] == "glm-5.2")
        & (verified["context"] == "1m")
        & np.isclose(
            verified["batch"] * verified["effective_replicas"],
            claim["system_batch"],
        )
        & (
            (verified["pool_tier"] == "none")
            | (
                (verified["pool_tier"] != "none")
                & (verified["pool_content"] == "kv")
            )
        )
    )
    checked = verified.loc[verified_mask].copy()
    checked["ttft_s"] = checked["verified_interactivity_us"] / 1e6
    checked["tpot_ms"] = (
        checked["verified_d_decode_us"] / DECODE_TOKENS / 1000
    )

    no_pool = search[search["pool_tier"] == "none"]
    kv_pool = search[
        (search["pool_tier"] != "none") & (search["pool_content"] == "kv")
    ]
    other_attached = search[
        (search["pool_tier"] != "none") & (search["pool_content"] != "kv")
    ]
    # Keep this composite within one IEEE column: the complete search sits
    # above the interpretable fixed-workload slice so neither panel is shrunk
    # to half-column width.
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 4.75))

    full_ax = axes[0]
    density = full_ax.hexbin(
        full_ttft_s.to_numpy(),
        full_tpot_ms.to_numpy(),
        xscale="log",
        yscale="log",
        gridsize=70,
        mincnt=1,
        bins="log",
        cmap="Blues",
        linewidths=0,
        rasterized=True,
    )
    full_ax.set_xlabel("TTFT (s)")
    full_ax.set_ylabel("TPOT (ms)")
    full_ax.set_title("(a) Complete feasible pool DSE")
    full_ax.text(
        0.03,
        0.96,
        f"{int(full_mask.sum()):,} candidates\ndarker = higher density",
        transform=full_ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.8,
        color="#202020",
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.78,
            "pad": 1.4,
        },
    )

    ax = axes[1]
    ax.scatter(
        no_pool["ttft_s"],
        no_pool["tpot_ms"],
        s=7,
        alpha=0.13,
        color=NO_POOL_COLOR,
        linewidths=0,
        rasterized=True,
        label="No pool",
    )
    ax.scatter(
        kv_pool["ttft_s"],
        kv_pool["tpot_ms"],
        s=7,
        alpha=0.13,
        color=POOL_COLOR,
        linewidths=0,
        rasterized=True,
        label="KV-pool candidate",
    )
    ax.scatter(
        other_attached["ttft_s"],
        other_attached["tpot_ms"],
        s=7,
        alpha=0.13,
        color="#2F6B9A",
        linewidths=0,
        rasterized=True,
        label="Other attached placement",
    )
    ax.scatter(
        checked["ttft_s"],
        checked["tpot_ms"],
        s=15,
        facecolors="none",
        edgecolors="#202020",
        linewidths=0.45,
        alpha=0.55,
        zorder=4,
        label="Directly reranked",
    )
    ax.plot(
        frontier["ttft_s"],
        frontier["tpot_ms"],
        color="#202020",
        linewidth=1.25,
        zorder=5,
        label="_nolegend_",
    )
    topology_markers = {"switched": "s", "nvl72": "D"}
    for family, marker in topology_markers.items():
        group = frontier[frontier["family"] == family]
        if group.empty:
            continue
        colors = [
            POOL_COLOR if tier != "none" else NO_POOL_COLOR
            for tier in group["pool_tier"]
        ]
        ax.scatter(
            group["ttft_s"],
            group["tpot_ms"],
            s=34,
            marker=marker,
            c=colors,
            edgecolor="#202020",
            linewidth=0.7,
            zorder=6,
            label=(
                "Switched frontier"
                if family == "switched"
                else "NVL-style frontier"
            ),
        )

    replica_labels = [
        (1, "R1", (-6, 7)),
        (2, "R2", (-6, 7)),
        (4, "R4", (-6, 8)),
        (8, "R8", (7, -1)),
    ]
    pooled_frontier = frontier[frontier["pool_tier"] != "none"]
    for replicas, label, offset in replica_labels:
        group = pooled_frontier[
            pooled_frontier["effective_replicas"] == replicas
        ]
        if group.empty:
            continue
        anchor = group.iloc[-1]
        ax.annotate(
            label,
            (anchor["ttft_s"], anchor["tpot_ms"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=6.7,
            color="#202020",
            ha="right" if offset[0] < 0 else "left",
            va="bottom" if offset[1] >= 0 else "top",
            zorder=7,
        )

    no_pool_front = frontier[frontier["pool_tier"] == "none"].iloc[0]
    ax.annotate(
        "No pool\nR1/TP128",
        (no_pool_front["ttft_s"], no_pool_front["tpot_ms"]),
        xytext=(8, -7),
        textcoords="offset points",
        fontsize=6.7,
        color="#202020",
    )

    baseline_x = claim["baseline_ttft_us"] / 1e6
    baseline_y = claim["baseline_tpot_us"] / 1000
    design_x = claim["design_ttft_us"] / 1e6
    design_y = claim["design_checked_tpot_us"] / 1000
    ax.plot(
        [baseline_x, design_x],
        [baseline_y, design_y],
        color=DESIGN_COLOR,
        linestyle=":",
        linewidth=1.2,
        zorder=7,
    )
    ax.scatter(
        [baseline_x],
        [baseline_y],
        marker="*",
        s=85,
        color=REF_COLOR,
        edgecolor="white",
        linewidth=0.6,
        zorder=8,
        label="Matched no-pool",
    )
    ax.annotate(
        f'{claim["throughput_improvement"]:.2f}$\\times$ lower TPOT',
        (design_x, math.sqrt(baseline_y * design_y)),
        xytext=(22, 3),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=6.7,
        color=DESIGN_COLOR,
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(bottom=12)
    ax.set_xlabel("TTFT (s)")
    ax.set_ylabel("TPOT (ms)")
    ax.set_title("(b) Fixed-load GLM-5.2 slice")
    ax.text(
        0.98,
        0.96,
        f"1M; system batch 512\n{len(search):,} candidates\nlower is better",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.7,
        color="#555555",
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.72,
            "pad": 1.2,
        },
    )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=2,
        columnspacing=0.8,
        handletextpad=0.35,
    )
    fig.subplots_adjust(hspace=0.40, bottom=0.225)
    save(fig, "fig-dse-pool-pareto.pdf")
    return frontier


def plot_pool_pareto(
    pool: pd.DataFrame,
    verified: pd.DataFrame,
    claim: dict,
) -> pd.DataFrame:
    """Compare global interactivity--TGS frontiers across models."""
    pool = pool.copy()
    search_mask = (
        (pool["status"] == "ok")
        & (pool["context"] == "1m")
        & (pool["family"] != "switched")
        & pool["batch"].isin(POOL_BATCHES)
        & np.isfinite(pool["interactivity_us"])
        & np.isfinite(pool["tgs_tok_s"])
        & (pool["interactivity_us"] > 0)
        & (pool["tgs_tok_s"] > 0)
    )
    search = pool.loc[search_mask].copy()
    search["interactivity_per_s"] = 1e6 / search["interactivity_us"]

    verified = verified.copy()
    checked_mask = (
        (verified["status"] == "ok")
        & (verified["validation_success"] == True)  # noqa: E712
        & (verified["validation_complete"] == True)  # noqa: E712
        & (verified["context"] == "1m")
        & (verified["family"] != "switched")
        & verified["batch"].isin(POOL_BATCHES)
        & (
            (verified["pool_tier"] == "none")
            | (
                (verified["pool_tier"] != "none")
                & (verified["pool_content"] == "kv")
            )
        )
    )
    checked = verified.loc[checked_mask].copy()
    checked["interactivity_per_s"] = (
        1e6 / checked["verified_interactivity_us"]
    )
    checked["tgs_tok_s"] = checked["verified_tgs_tok_s"]
    checked = checked[
        np.isfinite(checked["interactivity_per_s"])
        & np.isfinite(checked["tgs_tok_s"])
        & (checked["interactivity_per_s"] > 0)
        & (checked["tgs_tok_s"] > 0)
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.35), sharex=False)
    analytical_frontiers = []
    panel_labels = ("(a)", "(b)", "(c)")
    color_map = plt.get_cmap("viridis")
    batch_colors = {
        batch: color_map(index / (len(POOL_BATCHES) - 1))
        for index, batch in enumerate(POOL_BATCHES)
    }
    for axis, model, panel_label in zip(axes, MODEL_COLORS, panel_labels):
        model_data = search[search["model"] == model].copy()
        direct = checked[checked["model"] == model].copy()
        for batch in POOL_BATCHES:
            color = batch_colors[batch]
            batch_data = model_data[model_data["batch"] == batch]
            axis.scatter(
                batch_data["interactivity_per_s"],
                batch_data["tgs_tok_s"],
                s=1.2,
                color=color,
                alpha=0.045,
                linewidths=0,
                rasterized=True,
                zorder=1,
            )

        analytical_front = upper_right_frontier(
            model_data, "interactivity_per_s", "tgs_tok_s"
        ).copy()
        analytical_front["frontier_model"] = model
        analytical_frontiers.append(analytical_front)
        direct_front = upper_right_frontier(
            direct, "interactivity_per_s", "tgs_tok_s"
        )
        axis.plot(
            analytical_front["interactivity_per_s"],
            analytical_front["tgs_tok_s"],
            color="#666666",
            linewidth=1.1,
            linestyle="--",
            zorder=3,
        )
        axis.plot(
            direct_front["interactivity_per_s"],
            direct_front["tgs_tok_s"],
            color="#111111",
            linewidth=1.25,
            zorder=4,
        )
        for _, row in direct_front.iterrows():
            pooled = row["pool_tier"] != "none"
            marker = "D" if pooled else "o"
            color = batch_colors[int(row["batch"])]
            axis.scatter(
                row["interactivity_per_s"],
                row["tgs_tok_s"],
                s=22,
                marker=marker,
                facecolor=color if pooled else "white",
                edgecolor=color if not pooled else "#111111",
                linewidth=0.75,
                zorder=5,
            )

        if model == claim["model"]:
            baseline_x = 1e6 / claim["baseline_ttft_us"]
            design_x = 1e6 / claim["design_ttft_us"]
            baseline_y = claim["baseline_tgs_tok_s"]
            design_y = claim["design_checked_tgs_tok_s"]
            pair_color = batch_colors[int(claim["batch"])]
            axis.scatter(
                baseline_x,
                baseline_y,
                s=29,
                marker="o",
                facecolor="white",
                edgecolor=pair_color,
                linewidth=1.15,
                zorder=7,
            )
            axis.scatter(
                design_x,
                design_y,
                s=31,
                marker="D",
                facecolor=pair_color,
                edgecolor="#111111",
                linewidth=0.9,
                zorder=7,
            )
            pair_x = math.sqrt(baseline_x * design_x)
            pair_y = math.sqrt(baseline_y * design_y)
            axis.annotate(
                "",
                xy=(pair_x, design_y),
                xytext=(pair_x, baseline_y),
                arrowprops={
                    "arrowstyle": "<->",
                    "color": "#111111",
                    "linewidth": 0.8,
                    "shrinkA": 3,
                    "shrinkB": 3,
                },
                zorder=6,
            )
            axis.text(
                pair_x * 0.82,
                pair_y,
                f'{claim["throughput_improvement"]:.2f}$\\times$ TGS',
                ha="right",
                va="center",
                fontsize=7.0,
                fontweight="bold",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.82,
                    "pad": 0.6,
                },
                zorder=8,
            )

        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel(r"Interactivity (s$^{-1}$)")
        axis.set_title(f"{panel_label} {MODEL_LABELS[model]}")

    axes[0].set_ylabel("TGS (tokens/GPU/s)")

    batch_handles = [
        Line2D(
            [0],
            [0],
            color=batch_colors[batch],
            marker="o",
            linewidth=0,
            markersize=3.5,
            label=f"B{batch}",
        )
        for batch in POOL_BATCHES
    ]
    style_handles = [
        Line2D(
            [0],
            [0],
            color="#555555",
            linewidth=0.9,
            linestyle="--",
            label="Surrogate",
        ),
        Line2D(
            [0],
            [0],
            color="#111111",
            linewidth=1.2,
            label="Direct-reranked",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="white",
            markeredgecolor="#555555",
            label="No pool",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor="#777777",
            markeredgecolor="#555555",
            label="HBF pool",
        ),
    ]
    style_handles[1].set_label("Direct")
    fig.legend(
        handles=batch_handles + style_handles,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.06),
        ncol=11,
        columnspacing=0.55,
        handlelength=0.8,
        handletextpad=0.2,
    )
    fig.subplots_adjust(wspace=0.25, bottom=0.22)
    save(fig, "fig-dse-pool-pareto.pdf")
    return pd.concat(analytical_frontiers, ignore_index=True)


def plot_pool_validation(claim: dict) -> dict:
    verify = pd.read_csv(PHASE_RESULTS_CSV)
    verify = verify[
        (verify["study"] == "pool")
        & (verify["phase"] == "decode-pool-fetch")
        & (verify["status"] == "ok")
        & (verify["predicted_us"] > 0)
        & (verify["sim_time_us"] > 0)
    ].copy()
    verify["analytical_fetch_us"] = verify["predicted_us"]
    verify["timing_path_us"] = verify["sim_time_us"]
    verify["ape"] = (
        (verify["timing_path_us"] - verify["analytical_fetch_us"]).abs()
        / verify["timing_path_us"]
        * 100
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.35))
    ax = axes[0]
    for model, group in verify.groupby("model"):
        ax.scatter(group["analytical_fetch_us"], group["timing_path_us"], s=18, alpha=0.72, color=MODEL_COLORS[model], label=MODEL_LABELS[model])
    lo = min(verify["analytical_fetch_us"].min(), verify["timing_path_us"].min())
    hi = max(verify["analytical_fetch_us"].max(), verify["timing_path_us"].max())
    ax.plot([lo, hi], [lo, hi], color="#333333", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Broad-model pool service ($\mu$s/token)")
    ax.set_ylabel(r"Simulator timing path ($\mu$s/token)")
    ax.set_title("(a) Implementation consistency")
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    values = np.sort(verify["ape"].to_numpy())
    cdf = np.arange(1, len(values) + 1) / len(values)
    ax.plot(values, cdf, color="#6B5B95")
    ax.axvline(np.median(values), color="#333333", linestyle="--", linewidth=1)
    ax.text(
        0.06,
        0.16,
        f"median {np.median(values):.3f}%",
        transform=ax.transAxes,
        fontsize=7.4,
    )
    ax.set_xlabel("Absolute timing difference (\%)")
    ax.set_ylabel("CDF")
    ax.set_ylim(0, 1.02)
    ax.set_title("(b) Timing-path difference")
    fig.subplots_adjust(wspace=0.32)
    save(fig, "fig-dse-pool-validation.pdf")
    return {
        "n_timing_checks": len(verify),
        "mape": float(np.mean(values)),
        "median_ape": float(np.median(values)),
        "p95_ape": float(np.quantile(values, 0.95)),
        "max_ape": float(np.max(values)),
    }


def load_scale() -> pd.DataFrame:
    frames = []
    for path in sorted(glob.glob(SCALE_GLOB)):
        frame = pd.read_csv(path)
        frame["source_file"] = Path(path).name
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    return data[(data["status"] == "ok") & (data["a2a_status"] == "real")].copy()


def family_group(family: str) -> str | None:
    if family in {"ring", "hypercube", "mesh2d"}:
        return "Sparse direct"
    if family in {"switched", "nvl72", "multiplane"}:
        return "Dense switched"
    if family in {"leafspine", "3levelhier", "fattree", "dragonflyplus"}:
        return "Hierarchical"
    return None


def oe_summary(scale: pd.DataFrame) -> pd.DataFrame:
    admitted = scale[["N", "spec_id", "family"]].drop_duplicates()
    spec_maps = {n: {s.spec_id: s for s in parametric_specs(int(n))} for n in sorted(admitted["N"].unique())}
    rows = []
    for row in admitted.itertuples(index=False):
        group = family_group(row.family)
        spec = spec_maps[int(row.N)].get(row.spec_id)
        if group is None or spec is None:
            continue
        reach = compute_physics(spec, "reach_gated")
        rows.append(
            {
                "N": int(row.N),
                "spec_id": row.spec_id,
                "family": row.family,
                "group": group,
                "optical_fraction": reach.optical_fraction,
                "electrical_links": int(
                    reach.link_count_by_medium.get("copper", 0)
                    + reach.link_count_by_medium.get("aec", 0)
                ),
                "optical_links": int(reach.link_count_by_medium.get("optical", 0)),
            }
        )
    return pd.DataFrame(rows)


def no_optical_comparison(candidates: pd.DataFrame) -> pd.DataFrame:
    """Compare 1024-GPU mixed-media winners with the no-optical scale limit.

    Under the placement model, admitted 512-GPU switched designs can remain
    within copper/AEC reach, whereas every admitted 1024-GPU topology needs at
    least one optical link.  Each row compares the best admitted throughput at
    those two scales for the same model and context.
    """
    data = candidates[candidates["validation_complete"] == True].copy()  # noqa: E712
    spec_maps = {
        n: {s.spec_id: s for s in parametric_specs(int(n))}
        for n in sorted(data["N"].unique())
    }
    physics = {}
    for n, spec_id in data[["N", "spec_id"]].drop_duplicates().itertuples(index=False):
        spec = spec_maps[int(n)].get(spec_id)
        if spec is not None:
            physics[(int(n), spec_id)] = compute_physics(spec, "reach_gated")
    data["optical_fraction"] = [
        physics[(int(n), spec_id)].optical_fraction
        for n, spec_id in data[["N", "spec_id"]].itertuples(index=False)
    ]

    no_optical = data[np.isclose(data["optical_fraction"], 0.0)]
    largest_no_optical_n = int(no_optical["N"].max())
    if largest_no_optical_n != 512:
        raise RuntimeError(
            f"expected the no-optical scale limit at 512 GPUs, got {largest_no_optical_n}"
        )
    if np.isclose(data[data["N"] == 1024]["optical_fraction"], 0.0).any():
        raise RuntimeError("the 1024-GPU comparison unexpectedly contains a no-optical design")

    rows = []
    for model in MODEL_COLORS:
        for context in ("128k", "1m"):
            baseline_group = no_optical[
                (no_optical["N"] == largest_no_optical_n)
                & (no_optical["model"] == model)
                & (no_optical["context"] == context)
            ]
            hybrid_group = data[
                (data["N"] == 1024)
                & (data["model"] == model)
                & (data["context"] == context)
            ]
            baseline = baseline_group.loc[baseline_group["verified_tgs_tok_s"].idxmax()]
            hybrid = hybrid_group.loc[hybrid_group["verified_tgs_tok_s"].idxmax()]
            rows.append(
                {
                    "model": model,
                    "context": context,
                    "baseline_gpu_count": largest_no_optical_n,
                    "baseline_family": baseline["family"],
                    "baseline_spec_id": baseline["spec_id"],
                    "baseline_strategy": baseline["strategy"],
                    "baseline_batch": int(baseline["batch"]),
                    "baseline_optical_fraction": float(baseline["optical_fraction"]),
                    "baseline_tgs_tok_s": float(baseline["verified_tgs_tok_s"]),
                    "baseline_ttft_us": float(baseline["verified_interactivity_us"]),
                    "hybrid_gpu_count": 1024,
                    "hybrid_family": hybrid["family"],
                    "hybrid_spec_id": hybrid["spec_id"],
                    "hybrid_strategy": hybrid["strategy"],
                    "hybrid_batch": int(hybrid["batch"]),
                    "hybrid_optical_fraction": float(hybrid["optical_fraction"]),
                    "hybrid_tgs_tok_s": float(hybrid["verified_tgs_tok_s"]),
                    "hybrid_ttft_us": float(hybrid["verified_interactivity_us"]),
                    "throughput_improvement": float(
                        hybrid["verified_tgs_tok_s"] / baseline["verified_tgs_tok_s"]
                    ),
                }
            )
    return pd.DataFrame(rows)


def plot_oe_media(summary: pd.DataFrame, comparison: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.5))
    for group, color in GROUP_COLORS.items():
        med = summary[summary["group"] == group].groupby("N").agg(
            opt_med=("optical_fraction", "median"),
            opt_min=("optical_fraction", "min"),
            opt_max=("optical_fraction", "max"),
        ).reset_index()
        axes[0].plot(med["N"], med["opt_med"] * 100, marker="o", color=color, label=group)
        axes[0].fill_between(med["N"], med["opt_min"] * 100, med["opt_max"] * 100, color=color, alpha=0.12)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks([128, 256, 512, 1024], ["128", "256", "512", "1024"])
    axes[0].set_xlabel("GPU count")
    axes[0].set_ylabel("Optical links (\%)")
    axes[0].set_title("(a) Reach-gated media composition")
    axes[0].legend(frameon=False, loc="upper left")

    order = [
        ("deepseek-v3", "128k"),
        ("deepseek-v3", "1m"),
        ("glm-5.2", "128k"),
        ("glm-5.2", "1m"),
        ("qwen3-235b", "128k"),
        ("qwen3-235b", "1m"),
    ]
    ordered = pd.concat(
        [comparison[(comparison["model"] == model) & (comparison["context"] == context)] for model, context in order],
        ignore_index=True,
    )
    x = np.arange(len(ordered))
    width = 0.36
    axes[1].bar(
        x - width / 2,
        ordered["baseline_tgs_tok_s"],
        width,
        color=NO_POOL_COLOR,
        label="512 GPUs, no optical",
    )
    axes[1].bar(
        x + width / 2,
        ordered["hybrid_tgs_tok_s"],
        width,
        color=DESIGN_COLOR,
        label="1024 GPUs, mixed E/O",
    )
    for index, row in ordered.iterrows():
        axes[1].text(
            index,
            row["hybrid_tgs_tok_s"] * 1.12,
            f'{row["throughput_improvement"]:.1f}$\\times$',
            ha="center",
            va="bottom",
            fontsize=6.5,
        )
    axes[1].set_yscale("log")
    axes[1].set_xticks(x, ["DS\n128k", "DS\n1M", "GLM\n128k", "GLM\n1M", "Qwen\n128k", "Qwen\n1M"])
    axes[1].set_ylabel("Best TGS (tokens/GPU/s)")
    axes[1].set_title("(b) TGS beyond electrical reach")
    axes[1].legend(frameon=False, loc="upper right", fontsize=6.5)
    fig.subplots_adjust(wspace=0.34)
    save(fig, "fig-dse-oe-media.pdf")


def scale_best_summary(candidates: pd.DataFrame) -> pd.DataFrame:
    data = candidates[candidates["validation_complete"] == True].copy()  # noqa: E712
    idx = data.groupby(["model", "context", "N"])["verified_tgs_tok_s"].idxmax()
    best = data.loc[idx, [
        "model", "context", "N", "family", "spec_id", "strategy",
        "effective_replicas", "verified_tgs_tok_s", "verified_interactivity_us",
        "pcp", "dcp", "moe_backend",
    ]].copy()
    best["tgs_tok_s"] = best["verified_tgs_tok_s"]
    best["interactivity_us"] = best["verified_interactivity_us"]
    return best.sort_values(["context", "model", "N"])


def plot_scale_best(best: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.35), sharey=True)
    for ax, context in zip(axes, ["128k", "1m"]):
        for model, color in MODEL_COLORS.items():
            x = best[(best["context"] == context) & (best["model"] == model)]
            ax.plot(x["N"], x["tgs_tok_s"], marker="o", color=color, label=MODEL_LABELS[model])
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([128, 256, 512, 1024], ["128", "256", "512", "1024"])
        ax.set_xlabel("GPU count")
        ax.set_title(f"{context} context")
    axes[0].set_ylabel("Best admitted TGS (tokens/GPU/s)")
    axes[0].legend(frameon=False, loc="lower right")
    fig.subplots_adjust(wspace=0.15)
    save(fig, "fig-dse-scale-best.pdf")


def plot_scale_pareto(scale: pd.DataFrame, verified: pd.DataFrame) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.35), sharex=True)
    front_counts = {}
    for ax, model in zip(axes, MODEL_COLORS):
        x = scale[(scale["model"] == model) & (scale["context"] == "1m") & (scale["N"] == 1024)].copy()
        front = verified[
            (verified["model"] == model)
            & (verified["context"] == "1m")
            & (verified["N"] == 1024)
            & (verified["verified_cost_throughput_front"] == True)  # noqa: E712
        ].copy()
        front_counts[model] = len(front)
        for group, color in GROUP_COLORS.items():
            families = [f for f in x["family"].unique() if family_group(f) == group]
            g = x[x["family"].isin(families)]
            ax.scatter(g["cost_usd"] / 1e6, g["tgs_tok_s"], s=9, alpha=0.22, color=color, label=group)
        f = front.sort_values("cost_usd")
        ax.plot(f["cost_usd"] / 1e6, f["verified_tgs_tok_s"], color="#111111", linewidth=1.1, marker="o", markersize=2.6, label="direct-reranked frontier")
        ax.set_yscale("log")
        ax.set_xlabel("Fabric cost (million USD)")
        ax.set_title(MODEL_LABELS[model])
    axes[0].set_ylabel("TGS (tokens/GPU/s)")
    handles, labels = axes[2].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(
        by_label.values(),
        by_label.keys(),
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
    )
    fig.subplots_adjust(wspace=0.25, bottom=0.22)
    save(fig, "fig-dse-scale-pareto-1024.pdf")
    return front_counts


def plot_scale_interactivity_pareto(
    scale: pd.DataFrame,
    verified: pd.DataFrame,
) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.55), sharey=True)
    front_counts = {}
    for ax, model in zip(axes, MODEL_COLORS):
        data = scale[(scale["model"] == model) & (scale["context"] == "1m") & (scale["N"] == 1024)].copy()
        front = verified[
            (verified["model"] == model)
            & (verified["context"] == "1m")
            & (verified["N"] == 1024)
            & (verified["verified_latency_throughput_front"] == True)  # noqa: E712
        ].copy()
        front_counts[model] = len(front)
        for group, color in GROUP_COLORS.items():
            families = [family for family in data["family"].unique() if family_group(family) == group]
            points = data[data["family"].isin(families)]
            ax.scatter(1e6 / points["interactivity_us"], points["tgs_tok_s"], s=9, alpha=0.2, color=color, label=group)
        ordered = front.sort_values("verified_interactivity_us", ascending=False)
        ax.plot(1e6 / ordered["verified_interactivity_us"], ordered["verified_tgs_tok_s"], color="#111111", linewidth=1.1, marker="o", markersize=2.6, label="direct-reranked frontier")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"Interactivity (s$^{-1}$)")
        ax.set_title(MODEL_LABELS[model])
    axes[0].set_ylabel("TGS (tokens/GPU/s)")
    handles, labels = axes[2].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(
        by_label.values(),
        by_label.keys(),
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.03),
        ncol=4,
    )
    fig.subplots_adjust(wspace=0.12, bottom=0.25)
    save(fig, "fig-dse-scale-interactivity-tgs.pdf")
    return front_counts


def scale_frontier_rows(verified: pd.DataFrame) -> pd.DataFrame:
    front = verified[verified["verified_latency_throughput_front"] == True].copy()  # noqa: E712
    front["tgs_tok_s"] = front["verified_tgs_tok_s"]
    front["interactivity_us"] = front["verified_interactivity_us"]
    front["front_model"] = front["model"]
    front["front_context"] = front["context"]
    front["front_N"] = front["N"].astype(int)
    return front


def plot_scale_frontier_families(front: pd.DataFrame) -> None:
    order = list(FAMILY_COLORS)
    gpu_counts = [128, 256, 512, 1024]
    counts = pd.crosstab(front["front_N"], front["family"]).reindex(index=gpu_counts, columns=order, fill_value=0)
    fig, ax = plt.subplots(figsize=(3.45, 2.45))
    bottom = np.zeros(len(gpu_counts))
    for family in order:
        values = counts[family].to_numpy()
        ax.bar(range(len(gpu_counts)), values, bottom=bottom, width=0.68, color=FAMILY_COLORS[family], label=FAMILY_LABELS[family])
        for x_value, value, base in zip(range(len(gpu_counts)), values, bottom):
            if value >= 4:
                ax.text(x_value, base + value / 2, str(int(value)), ha="center", va="center", color="white", fontsize=6.2, fontweight="bold")
        bottom += values
    ax.set_xticks(range(len(gpu_counts)), [str(value) for value in gpu_counts])
    ax.set_xlabel("GPU count")
    ax.set_ylabel("Interactivity-TGS frontier points")
    ax.set_title("Topology composition of selected frontiers")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=6.2, columnspacing=0.7, handletextpad=0.3)
    save(fig, "fig-dse-scale-frontier-families.pdf")


def plot_scale_best_map(best: pd.DataFrame) -> None:
    rows = [
        ("deepseek-v3", "128k", "DeepSeek, 128k"),
        ("deepseek-v3", "1m", "DeepSeek, 1m"),
        ("glm-5.2", "128k", "GLM, 128k"),
        ("glm-5.2", "1m", "GLM, 1m"),
        ("qwen3-235b", "128k", "Qwen, 128k"),
        ("qwen3-235b", "1m", "Qwen, 1m"),
    ]
    gpu_counts = [128, 256, 512, 1024]
    family_order = list(FAMILY_COLORS)
    matrix = np.zeros((len(rows), len(gpu_counts)), dtype=int)
    labels = [["" for _ in gpu_counts] for _ in rows]
    for row_index, (model, context, _) in enumerate(rows):
        for col_index, gpu_count in enumerate(gpu_counts):
            point = best[(best["model"] == model) & (best["context"] == context) & (best["N"] == gpu_count)].iloc[0]
            family = point["family"]
            matrix[row_index, col_index] = family_order.index(family)
            labels[row_index][col_index] = f'{FAMILY_LABELS[family]}\nR{int(point["effective_replicas"])}'

    from matplotlib.colors import ListedColormap

    cmap = ListedColormap([FAMILY_COLORS[family] for family in family_order])
    fig, ax = plt.subplots(figsize=(3.45, 2.85))
    ax.imshow(matrix, cmap=cmap, vmin=-0.5, vmax=len(family_order) - 0.5, aspect="auto")
    for row_index in range(len(rows)):
        for col_index in range(len(gpu_counts)):
            ax.text(col_index, row_index, labels[row_index][col_index], ha="center", va="center", color="white", fontsize=5.8, fontweight="bold")
    ax.set_xticks(range(len(gpu_counts)), [str(value) for value in gpu_counts])
    ax.set_yticks(range(len(rows)), [label for _, _, label in rows])
    ax.set_xlabel("GPU count")
    ax.set_title("Highest-TGS admitted design")
    ax.tick_params(length=0)
    ax.grid(False)
    save(fig, "fig-dse-scale-best-map.pdf")


def plot_roofline_breakdown(pool: pd.DataFrame) -> None:
    rows = []
    for model in MODEL_COLORS:
        selected = pool[
            (pool["status"] == "ok")
            & (pool["model"] == model)
            & (pool["context"] == "1m")
            & (pool["batch"] == 128)
            & (pool["strategy"] == "tp_full")
            & (pool["spec_id"] == "topo027")
            & (pool["pool_tier"] == "none")
        ].iloc[0]
        rows.append(selected)
    data = pd.DataFrame(rows)
    labels = [MODEL_LABELS[model] for model in data["model"]]
    x = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    components = [
        ("decode_compute_us", "Roofline compute", "#2F6B9A"),
        ("decode_comm_us", "Packet communication", "#C74732"),
        ("decode_memory_us", "Remote memory", "#D97706"),
    ]
    bottom = np.zeros(len(data))
    total = data["decode_no_overlap_us"].to_numpy()
    for column, label, color in components:
        value = data[column].to_numpy() / total * 100
        ax.bar(x, value, bottom=bottom, color=color, width=0.68, label=label)
        bottom += value
    ax.set_xticks(x, labels, rotation=12)
    ax.set_ylabel("Serialized decode time (\%)")
    ax.set_title("H200 roofline and communication breakdown")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1)
    save(fig, "fig-dse-roofline-breakdown.pdf")


def _cdf(ax: plt.Axes, values: pd.Series, label: str, color: str) -> None:
    values = np.sort(values[np.isfinite(values) & (values >= 1.0)].to_numpy())
    if not len(values):
        return
    ax.plot(values, np.arange(1, len(values) + 1) / len(values), color=color, label=label)


def plot_overlap_sensitivity(pool: pd.DataFrame, scale: pd.DataFrame) -> dict:
    pool_ok = pool[pool["status"] == "ok"].copy()
    scale_ok = scale[scale["status"] == "ok"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.35))
    for data, label, color in [
        (pool_ok, "Memory-pool study", POOL_COLOR),
        (scale_ok, "Reach-aware study", "#6B5B95"),
    ]:
        _cdf(axes[0], data["ttft_no_overlap_us"] / data["interactivity_us"], label, color)
        _cdf(axes[1], data["decode_no_overlap_us"] / data["d_decode_us"], label, color)
    axes[0].set_xlabel("Prefill time without overlap / pipelined prefill time")
    axes[1].set_xlabel("Decode time without overlap / pipelined decode time")
    for ax, title in zip(axes, ["(a) KV-transfer pipeline", "(b) Remote-memory prefetch"]):
        ax.set_ylabel("CDF")
        ax.set_ylim(0, 1.02)
        ax.set_title(title)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}"))
    axes[0].set_xlim(0.995, 1.46)
    axes[1].set_xlim(0.995, 2.02)
    axes[0].legend(frameon=False, loc="lower right")
    fig.subplots_adjust(wspace=0.32)
    save(fig, "fig-dse-overlap-sensitivity.pdf")
    def summarize(values: pd.Series) -> dict[str, float]:
        values = values[np.isfinite(values) & (values >= 1.0)]
        return {
            "median": float(values.median()),
            "p90": float(values.quantile(0.90)),
            "p99": float(values.quantile(0.99)),
            "max": float(values.max()),
            "fraction_over_1pct": float((values > 1.01).mean()),
        }

    return {
        "pool_ttft": summarize(pool_ok["ttft_no_overlap_us"] / pool_ok["interactivity_us"]),
        "pool_decode": summarize(pool_ok["decode_no_overlap_us"] / pool_ok["d_decode_us"]),
        "scale_ttft": summarize(scale_ok["ttft_no_overlap_us"] / scale_ok["interactivity_us"]),
        "scale_decode": summarize(scale_ok["decode_no_overlap_us"] / scale_ok["d_decode_us"]),
    }


def current_pool_claims() -> dict:
    """Load the authoritative H200 memory-pool sweep into the aggregate ledger."""
    summary = json.loads(CURRENT_POOL_SUMMARY.read_text(encoding="ascii"))
    frontier = pd.read_csv(CURRENT_POOL_FRONTIER)
    models = {}
    one_million = summary["one_million_context_feasible"]
    plot_points = summary["parallelism_optimized_plot_points"]
    for model, total in summary["frontier_points"].items():
        rows = frontier[frontier["frontier_model"] == model]
        models[model] = {
            "full_slice_points": int(one_million[model]),
            "parallelism_optimized_plot_points": int(plot_points[model]),
            "analytical_frontier_points": int(total),
            "no_pool_frontier_points": int((rows["pool_tier"] == "none").sum()),
            "hbf_frontier_points": int((rows["pool_tier"] == "hbf").sum()),
        }

    gain = summary["controlled_pool_gain"]["glm-5.2"]
    return {
        "source": str(CURRENT_POOL_FRONTIER.relative_to(REPO)),
        "full_feasible_points": int(sum(one_million.values())),
        "context": "1m",
        "per_replica_batches": list(POOL_BATCHES),
        "models": models,
        "controlled_pool_gain": {
            "model": "glm-5.2",
            "pool_storage_tb": float(gain["pool_storage_gb"] / 1000),
            "pool_required_tb": float(gain["pool_required_gb"] / 1000),
            "pool_kv_handoff_fraction": float(gain["pool_kv_handoff_fraction"]),
            "baseline_interactivity_per_s": float(gain["baseline_interactivity_per_s"]),
            "pool_interactivity_per_s": float(gain["pool_interactivity_per_s"]),
            "baseline_tgs_tokens_per_gpu_s": float(gain["baseline_tgs_tok_s"]),
            "pool_tgs_tokens_per_gpu_s": float(gain["pool_tgs_tok_s"]),
            "tgs_gain": float(gain["tgs_gain"]),
            "interactivity_gain": float(gain["interactivity_gain"]),
        },
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()

    pool = pd.read_csv(POOL_CSV)
    pool_verified = load_verified("pool")
    claim = json.loads(NVIDIA_JSON.read_text(encoding="ascii"))
    plot_pool_mechanism(pool, claim)
    pool_interactivity_tgs_front = plot_pool_pareto(
        pool, pool_verified, claim
    )
    pool_interactivity_tgs_front.to_csv(
        DATA_DIR / "pool_interactivity_tgs_frontier.csv", index=False
    )
    validation = plot_pool_validation(claim)
    plot_roofline_breakdown(pool)

    scale = load_scale()
    scale_verified = load_verified("scale")
    decode_direct = pd.read_csv(DECODE_DIRECT_CSV)
    oe = oe_summary(scale)
    oe.to_csv(DATA_DIR / "oe_media_summary.csv", index=False)
    oe_no_optical = no_optical_comparison(scale_verified)
    oe_no_optical.to_csv(DATA_DIR / "oe_no_optical_comparison.csv", index=False)
    plot_oe_media(oe, oe_no_optical)
    best = scale_best_summary(scale_verified)
    best.to_csv(DATA_DIR / "scale_best_real_a2a.csv", index=False)
    plot_scale_best(best)
    interactivity_fronts = plot_scale_interactivity_pareto(
        scale, scale_verified
    )
    scale_front = scale_frontier_rows(scale_verified)
    scale_front.to_csv(DATA_DIR / "scale_frontier_rows.csv", index=False)
    plot_scale_frontier_families(scale_front)
    plot_scale_best_map(best)
    overlap = plot_overlap_sensitivity(pool, scale)

    ledger = {
        "raw_pool_sweep": str(POOL_CSV.relative_to(REPO)),
        "raw_pool_rows": int(len(pool)),
        "nvidia_comparison": {
            key: value
            for key, value in claim.items()
            if "tco" not in key.lower() and "cost" not in key.lower()
        },
        "prefill_bulk_profile": json.loads(PREFILL_PROFILE_JSON.read_text(encoding="ascii")),
        "prefill_bulk_validation": json.loads(PREFILL_VALIDATION_JSON.read_text(encoding="ascii")),
        "decode_allreduce_direct": {
            "raw_results": str(DECODE_DIRECT_CSV.relative_to(REPO)),
            "enumerated_tasks": int(len(decode_direct)),
            "completed_tasks": int((decode_direct["status"] == "ok").sum()),
            "failed_tasks": int((decode_direct["status"] != "ok").sum()),
            "admitted_scale_rows": int(len(scale)),
            "admitted_distinct_tasks": int(scale["decode_ar_task_id"].nunique()),
            "admitted_direct_rows": int(
                scale["decode_comm_source"].str.contains("direct-allreduce", na=False).sum()
            ),
        },
        "pool_validation": validation,
        "near_pareto_phase_accuracy": pd.read_csv(PHASE_ACCURACY_CSV).to_dict(orient="records"),
        "frontier_parallelism": json.loads(PARALLELISM_JSON.read_text(encoding="ascii")),
        "overlap_sensitivity": overlap,
        "raw_scale_files": [str(Path(p).relative_to(REPO)) for p in sorted(glob.glob(SCALE_GLOB))],
        "raw_scale_rows": int(sum(len(pd.read_csv(p)) for p in glob.glob(SCALE_GLOB))),
        "admitted_real_a2a_rows": int(len(scale)),
        "oe_no_optical_comparison": oe_no_optical.to_dict(orient="records"),
        "scale_1024_interactivity_tgs_pareto_points": interactivity_fronts,
        "pool_interactivity_tgs_frontier": {
            "source": "doc/paper/experiments/dse_results/pool_interactivity_tgs_frontier.csv",
            "full_feasible_points": int((pool["status"] == "ok").sum()),
            "context": "1m",
            "per_replica_batches": list(POOL_BATCHES),
            "qwen_hbf_capacity_exclusion": {
                "minimum_required_tb": float(
                    pool.loc[
                        (pool["model"] == "qwen3-235b")
                        & (pool["context"] == "1m")
                        & np.isclose(
                            pool["batch"] * pool["effective_replicas"],
                            claim["system_batch"],
                        )
                        & (pool["pool_tier"] == "hbf")
                        & (pool["pool_content"] == "kv"),
                        "pool_storage_gb",
                    ].min()
                    / 1000
                ),
                "maximum_modeled_hbf_tb": float(
                    46 * STORAGE_TIERS["hbf"]["capacity_gb"] / 1000
                ),
                "feasible_hbf_kv_candidates": int(
                    (
                        (pool["status"] == "ok")
                        & (pool["model"] == "qwen3-235b")
                        & (pool["context"] == "1m")
                        & np.isclose(
                            pool["batch"] * pool["effective_replicas"],
                            claim["system_batch"],
                        )
                        & (pool["pool_tier"] == "hbf")
                        & (pool["pool_content"] == "kv")
                    ).sum()
                ),
            },
            "models": {
                model: {
                    "full_slice_points": int(
                        (
                            (pool["status"] == "ok")
                            & (pool["model"] == model)
                            & (pool["context"] == "1m")
                            & pool["batch"].isin(POOL_BATCHES)
                        ).sum()
                    ),
                    "direct_reranked_points": int(
                        (
                            (pool_verified["model"] == model)
                            & (pool_verified["context"] == "1m")
                            & pool_verified["batch"].isin(POOL_BATCHES)
                        ).sum()
                    ),
                    "analytical_frontier_points": int(
                        (pool_interactivity_tgs_front["frontier_model"] == model).sum()
                    ),
                    "no_pool_frontier_points": int(
                        (
                            (pool_interactivity_tgs_front["frontier_model"] == model)
                            & (pool_interactivity_tgs_front["pool_tier"] == "none")
                        ).sum()
                    ),
                    "hbf_frontier_points": int(
                        (
                            (pool_interactivity_tgs_front["frontier_model"] == model)
                            & (pool_interactivity_tgs_front["pool_tier"] == "hbf")
                        ).sum()
                    ),
                }
                for model in MODEL_COLORS
            },
        },
        "scale_all_frontier_points": int(len(scale_front)),
        "filters": {
            "pool": "roofline end-to-end rows with status=ok; no-pool rows or pool_content=kv",
            "pool_interactivity_tgs": "three model panels with status=ok and 1m context; each frontier merges per-replica batches {1,8,32,64,128,256,512}; direct frontiers use successful selected timing runs for no-pool and KV-pool candidates",
            "scale": "status=ok and a2a_status=real",
            "nvidia_reference": "128 GPUs; glm-5.2, 1m, system batch=512, topo027, tp16_full, eight replicas, PCP=16, DCP=16, no pool",
            "selected_pool_design": "same controlled configuration plus a 46-node HBF KV pool with sidecar attachment",
            "no_optical_reference": "best admitted TGS at N=512 among placements with optical_fraction=0",
            "mixed_media_design": "best admitted TGS at N=1024; every admitted placement requires optical links",
        },
    }
    ledger["pool_interactivity_tgs_frontier"] = current_pool_claims()
    (DATA_DIR / "dse_claim_ledger.json").write_text(json.dumps(ledger, indent=2) + "\n", encoding="ascii")
    print(json.dumps(ledger, indent=2))


if __name__ == "__main__":
    main()
