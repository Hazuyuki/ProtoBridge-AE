#!/usr/bin/env python3
"""DSE Pareto curve figures: visualize all scanned design points.

Generates 4 figures:
  fig_dse_pareto_full.pdf       — Full 137,760-config surrogate space, colored by
                                  topology, with epsilon-Pareto frontier overlaid.
  fig_dse_pareto_retained.pdf   — Stage-1 retained (27,316) vs pruned (110,444),
                                  shows the pruning effect.
  fig_dse_actual_vs_surrogate.pdf — Actual ns-3 (342) vs surrogate predictions,
                                  highlights mispruned configs.
  fig_dse_mispruning.pdf        — Mispruned configs (78) that were pruned in
                                  Stage 1 but are on the actual 128-GPU Pareto.

Cost (USD) on x-axis, goodput (tokens/sec) on y-axis. Log-log scale.
"""
import csv, json, math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict, Counter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = f"{REPO}/doc/paper/experiments/exp4_dse"
OUT_DIR = f"{REPO}/doc/paper/figures"

# Topology colors (consistent across all figures)
TOPO_COLORS = {
    "3d_torus":       "#1f77b4",
    "hypercube":      "#ff7f0e",
    "hier_2level":    "#2ca02c",
    "hier_3level":    "#d62728",
    "fat_tree_k8":    "#9467bd",
    "dragonfly_plus": "#8c564b",
    "leaf_spine":     "#e377c2",
    "multi_plane":    "#7f7f7f",
    "fullmesh_clos":  "#bcbd22",
}
TOPO_MARKERS = {
    "3d_torus":       "o",
    "hypercube":      "s",
    "hier_2level":    "^",
    "hier_3level":    "D",
    "fat_tree_k8":    "v",
    "dragonfly_plus": "P",
    "leaf_spine":     "X",
    "multi_plane":    "<",
    "fullmesh_clos":  ">",
}


def load_surrogate():
    rows = []
    for r in csv.DictReader(open(f"{BASE}/surrogate_enumeration.csv")):
        rows.append({
            "config_id": r["config_id"],
            "topology": r["topology"],
            "goodput": float(r["goodput_tok_s"]),
            "cost": float(r["cost_usd"]),
            "latency": float(r["latency_us"]),
        })
    return rows


def load_retained_pruned():
    retained_ids = set()
    for r in csv.DictReader(open(f"{BASE}/retained_configs.csv")):
        retained_ids.add(r["config_id"])
    pruned_ids = set()
    for r in csv.DictReader(open(f"{BASE}/pruned_configs.csv")):
        pruned_ids.add(r["config_id"])
    return retained_ids, pruned_ids


def load_actual():
    rows = []
    for r in csv.DictReader(open(f"{BASE}/d5_actual_pareto.csv")):
        rows.append({
            "config_id": r["config_id"],
            "topology": r["topology"],
            "actual_goodput": float(r["actual_goodput_tok_s"]),
            "actual_latency": float(r["actual_latency_us"]),
            "cost": float(r["cost_usd"]),
            "surrogate_goodput": float(r["surrogate_goodput_tok_s"]),
            "surrogate_latency": float(r["surrogate_latency_us"]),
            "was_retained": r["was_retained_stage1"] == "True",
        })
    return rows


def load_mispruned():
    with open(f"{BASE}/d5_mispruning_report.json") as f:
        return json.load(f)


def load_nvl72():
    p = f"{BASE}/nvl72_reference.json"
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def load_e2e_pareto():
    """Phase F e2e points (model, topology, cost, goodput) for Pareto overlay."""
    p = f"{REPO}/configs/results/parallelism_e2e128/e2e_pareto.csv"
    if not os.path.exists(p):
        return []
    rows = []
    for r in csv.DictReader(open(p)):
        rows.append({"model": r["model"], "topology": r["topology"],
                     "strategy": r.get("strategy", "tp"),
                     "cost": float(r["cost_usd"]),
                     "goodput": float(r["goodput_tok_s"]),
                     "sim_us": float(r["sim_time_us"])})
    return rows


MODEL_MARKERS = {"deepseek-v3": "o", "glm-5.2": "s", "qwen3-235b": "^"}
MODEL_COLORS = {"deepseek-v3": "#1f77b4", "glm-5.2": "#ff7f0e",
                "qwen3-235b": "#2ca02c"}
# Strategy marker + color for the strategy Pareto (Phase G2).
# tp_full = collocated 128-GPU tp; pdsplit = PD-disaggregation;
# dp = data-parallel replicas; ep = expert-parallel (MoE all-to-all);
# pp = pipeline-parallel (inter-stage P2P); ep_dp = EP replicated across DP
# replicas; pdsplit_dp = pdsplit pod replicated across DP replicas.
STRATEGY_MARKERS = {"tp_full": "o", "pdsplit": "D", "tp": "^",
                    "dp": "s", "ep": "v", "pp": "P",
                    "ep_dp": "X", "pdsplit_dp": "*"}
STRATEGY_COLORS = {"tp_full": "#1f77b4", "pdsplit": "#d62728", "tp": "#7f7f7f",
                   "dp": "#2ca02c", "ep": "#9467bd", "pp": "#8c564b",
                   "ep_dp": "#e377c2", "pdsplit_dp": "#17becf"}


def load_pdsplit_pareto():
    """Phase G2 strategy Pareto (pdsplit ratios vs tp_full) points."""
    p = f"{REPO}/configs/results/pdsplit_e2e128/pdsplit_pareto.csv"
    if not os.path.exists(p):
        return []
    rows = []
    for r in csv.DictReader(open(p)):
        rows.append({"model": r["model"], "topology": r["topology"],
                     "strategy": r["strategy"], "ratio": r.get("ratio", ""),
                     "cost": float(r["cost_usd"]),
                     "goodput": float(r["goodput_tok_s"]),
                     "e2e_us": float(r["e2e_us"])})
    return rows




def plot_e2e_markers(ax, e2e, label_prefix="Phase F e2e", zorder=6):
    """Overlay Phase F e2e points as large starred markers (model=marker)."""
    if not e2e:
        return
    seen = set()
    for r in e2e:
        key = r["model"]
        lab = f"{label_prefix} {r['model']} ({r['strategy']})" if key not in seen else None
        seen.add(key)
        ax.scatter([r["cost"]], [r["goodput"]],
                   c=MODEL_COLORS.get(r["model"], "black"),
                   marker=MODEL_MARKERS.get(r["model"], "o"),
                   s=180, edgecolors="black", linewidths=1.2,
                   label=lab, zorder=zorder)


def plot_nvl72_marker(ax, nvl72, label_suffix="", zorder=5):
    """Overlay NVL72 reference as a star marker."""
    if nvl72 is None:
        return
    ax.scatter([nvl72["cost_usd"]], [nvl72["goodput_tok_s"]],
               c="red", marker="*", s=400, edgecolors="black", linewidths=1.2,
               label=f"NVL72 (actual, 72-GPU){label_suffix}", zorder=zorder)


def compute_pareto_frontier(configs, cost_key, gp_key, eps_g=0.0, eps_c=0.0):
    """Compute the (epsilon-)Pareto frontier."""
    sorted_c = sorted(configs, key=lambda c: (c[cost_key], -c[gp_key]))
    frontier = []
    max_gp = 0
    for c in sorted_c:
        if c[gp_key] > max_gp * (1 + eps_g):
            frontier.append(c)
            max_gp = c[gp_key]
    return frontier


def fig1_full_surrogate(surrogate, retained_ids, nvl72, e2e=None):
    """Full 137,760-config surrogate space, colored by topology."""
    fig, ax = plt.subplots(figsize=(10, 7))

    # Plot pruned configs as small gray dots (background)
    pruned = [c for c in surrogate if c["config_id"] not in retained_ids]
    if pruned:
        ax.scatter([c["cost"] for c in pruned],
                   [c["goodput"] for c in pruned],
                   c="lightgray", s=1, alpha=0.15, label=f"Pruned (n={len(pruned):,})",
                   zorder=1)

    # Plot retained configs by topology
    retained = [c for c in surrogate if c["config_id"] in retained_ids]
    by_topo = defaultdict(list)
    for c in retained:
        by_topo[c["topology"]].append(c)

    for topo in sorted(by_topo):
        configs = by_topo[topo]
        ax.scatter([c["cost"] for c in configs],
                   [c["goodput"] for c in configs],
                   c=TOPO_COLORS.get(topo, "black"),
                   s=4, alpha=0.4, label=f"{topo} (n={len(configs):,})",
                   zorder=2)

    # Compute and plot the surrogate Pareto frontier
    frontier = compute_pareto_frontier(surrogate, "cost", "goodput")
    ax.plot([c["cost"] for c in frontier],
            [c["goodput"] for c in frontier],
            "k-", linewidth=1.5, label=f"Pareto frontier (n={len(frontier)})",
            zorder=3)

    plot_nvl72_marker(ax, nvl72)
    plot_e2e_markers(ax, e2e)

    ax.set_xlabel("Cost (USD)", fontsize=13)
    ax.set_ylabel("Goodput (tokens/sec)", fontsize=13)
    ax.set_title("DSE Surrogate Space: 137,760 configs (Stage-1 retained colored, pruned gray)",
                 fontsize=12)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=7, loc="lower right", ncol=2, framealpha=0.9)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    out = f"{OUT_DIR}/fig_dse_pareto_full.pdf"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")
    plt.close()


def fig2_retained_vs_pruned(surrogate, retained_ids, nvl72, e2e=None):
    """Stage-1 retained vs pruned — shows the pruning effect."""
    fig, ax = plt.subplots(figsize=(10, 7))

    retained = [c for c in surrogate if c["config_id"] in retained_ids]
    pruned = [c for c in surrogate if c["config_id"] not in retained_ids]

    ax.scatter([c["cost"] for c in pruned],
               [c["goodput"] for c in pruned],
               c="lightgray", s=1, alpha=0.2,
               label=f"Pruned (n={len(pruned):,})", zorder=1)

    # Color retained by topology
    by_topo = defaultdict(list)
    for c in retained:
        by_topo[c["topology"]].append(c)
    for topo in sorted(by_topo):
        configs = by_topo[topo]
        ax.scatter([c["cost"] for c in configs],
                   [c["goodput"] for c in configs],
                   c=TOPO_COLORS.get(topo, "black"),
                   s=6, alpha=0.5, label=f"{topo} (n={len(configs):,})",
                   zorder=2)

    # Pareto frontier
    frontier = compute_pareto_frontier(surrogate, "cost", "goodput")
    ax.plot([c["cost"] for c in frontier],
            [c["goodput"] for c in frontier],
            "k-", linewidth=2, label=f"Pareto frontier (n={len(frontier)})",
            zorder=3)

    plot_nvl72_marker(ax, nvl72)
    plot_e2e_markers(ax, e2e)

    ax.set_xlabel("Cost (USD)", fontsize=13)
    ax.set_ylabel("Goodput (tokens/sec)", fontsize=13)
    ax.set_title(f"Stage-1 Epsilon-Pareto Pruning: {len(retained):,} retained / "
                 f"{len(pruned):,} pruned (epsilon=32.1%)", fontsize=12)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=8, loc="lower right", ncol=2, framealpha=0.9)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    out = f"{OUT_DIR}/fig_dse_pareto_retained.pdf"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")
    plt.close()


def fig3_actual_vs_surrogate(actual, nvl72):
    """Actual ns-3 (342) vs surrogate predictions — shows the gap."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # Left: surrogate predictions for the 342 configs
    by_topo = defaultdict(list)
    for c in actual:
        by_topo[c["topology"]].append(c)
    for topo in sorted(by_topo):
        configs = by_topo[topo]
        ax1.scatter([c["cost"] for c in configs],
                    [c["surrogate_goodput"] for c in configs],
                    c=TOPO_COLORS.get(topo, "black"),
                    marker=TOPO_MARKERS.get(topo, "o"),
                    s=30, alpha=0.6, label=topo, zorder=2)
    # Surrogate frontier (for these 342)
    sf = compute_pareto_frontier(actual, "cost", "surrogate_goodput")
    ax1.plot([c["cost"] for c in sf],
             [c["surrogate_goodput"] for c in sf],
             "k--", linewidth=1.5, label="Surrogate Pareto", zorder=3)
    ax1.set_xlabel("Cost (USD)", fontsize=13)
    ax1.set_ylabel("Surrogate Goodput (tokens/sec)", fontsize=13)
    ax1.set_title("Surrogate Predictions (342 configs)", fontsize=12)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.legend(fontsize=7, loc="lower right", ncol=2, framealpha=0.9)
    ax1.grid(True, which="both", alpha=0.3)

    # Right: actual ns-3 for the same 342 configs
    for topo in sorted(by_topo):
        configs = by_topo[topo]
        ax2.scatter([c["cost"] for c in configs],
                    [c["actual_goodput"] for c in configs],
                    c=TOPO_COLORS.get(topo, "black"),
                    marker=TOPO_MARKERS.get(topo, "o"),
                    s=30, alpha=0.6, label=topo, zorder=2)
    af = compute_pareto_frontier(actual, "cost", "actual_goodput")
    ax2.plot([c["cost"] for c in af],
             [c["actual_goodput"] for c in af],
             "k-", linewidth=2, label="Actual Pareto", zorder=3)
    plot_nvl72_marker(ax2, nvl72, label_suffix=" [72-GPU]")
    ax2.set_xlabel("Cost (USD)", fontsize=13)
    ax2.set_ylabel("Actual Goodput (tokens/sec)", fontsize=13)
    ax2.set_title("ns-3 Actual (342 configs, 128-GPU)", fontsize=12)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.legend(fontsize=7, loc="lower right", ncol=2, framealpha=0.9)
    ax2.grid(True, which="both", alpha=0.3)

    plt.suptitle("Surrogate vs Actual: the prediction gap at 128-GPU", fontsize=14, y=1.02)
    plt.tight_layout()
    out = f"{OUT_DIR}/fig_dse_actual_vs_surrogate.pdf"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")
    plt.close()


def fig4_mispruning(actual, mispruned_report):
    """Mispruned configs — pruned in Stage 1 but on actual Pareto."""
    fig, ax = plt.subplots(figsize=(10, 7))

    # Plot all 342 actual configs, colored by retained status
    retained_actual = [c for c in actual if c["was_retained"]]
    mispruned_actual = [c for c in actual if not c["was_retained"]]

    ax.scatter([c["cost"] for c in retained_actual],
               [c["actual_goodput"] for c in retained_actual],
               c="steelblue", s=20, alpha=0.4,
               label=f"Retained (n={len(retained_actual)})", zorder=2)

    ax.scatter([c["cost"] for c in mispruned_actual],
               [c["actual_goodput"] for c in mispruned_actual],
               c="red", marker="X", s=50, alpha=0.7,
               label=f"Mispruned (n={len(mispruned_actual)})", zorder=3)

    # Actual Pareto frontier
    af = compute_pareto_frontier(actual, "cost", "actual_goodput")
    ax.plot([c["cost"] for c in af],
            [c["actual_goodput"] for c in af],
            "k-", linewidth=2, label="Actual Pareto frontier", zorder=4)

    ax.set_xlabel("Cost (USD)", fontsize=13)
    ax.set_ylabel("Actual Goodput (tokens/sec)", fontsize=13)
    n_mp = mispruned_report.get("n_mispruned", len(mispruned_actual))
    rate = mispruned_report.get("mispruning_rate", 0)
    ax.set_title(f"Mispruning: {n_mp} configs pruned in Stage 1 but on actual Pareto "
                 f"({rate*100:.1f}% mispruning rate)", fontsize=11)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=10, loc="lower right", framealpha=0.9)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    out = f"{OUT_DIR}/fig_dse_mispruning.pdf"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")
    plt.close()


def fig6_pareto_e2e128(e2e, actual):
    """Phase G1: real cost-goodput Pareto for the 128-GPU e2e points.

    cost (x, log) vs goodput (y, log). One marker per model, color per topology.
    Overlays: the e2e Pareto frontier + the Phase D actual 128-GPU Pareto
    frontier (d5_actual_pareto) for context. Shows that in the latency-bound
    regime, the cheap direct-connect (hypercube) dominates while high-radix
    topologies (hier_3level) are strictly dominated (16x cost, 0 latency gain).
    """
    if not e2e:
        print("fig6_pareto: skip (no e2e_pareto.csv)")
        return
    fig, ax = plt.subplots(figsize=(11, 7))

    # Phase D actual Pareto frontier (context) -- 128-GPU synthetic-workload
    if actual:
        af = compute_pareto_frontier(actual, "cost", "actual_goodput")
        ax.plot([c["cost"] for c in af], [c["actual_goodput"] for c in af],
                "k--", linewidth=1.5, alpha=0.6,
                label=f"Phase D Pareto (synthetic, n={len(af)})", zorder=2)

    # e2e points: color by topology, marker by model
    for r in e2e:
        ax.scatter([r["cost"]], [r["goodput"]],
                   c=TOPO_COLORS.get(r["topology"], "black"),
                   marker=MODEL_MARKERS.get(r["model"], "o"),
                   s=130, edgecolors="black", linewidths=0.8, zorder=4)

    # Per-model Pareto frontier: within a model, switched topos give identical
    # goodput (latency-bound) but cost spans 16x; the frontier is the cheapest
    # topo at each goodput level. Connecting per-model points makes the
    # "flat goodput vs rising cost" latency-bound pattern visible.
    by_model = defaultdict(list)
    for r in e2e:
        by_model[r["model"]].append(r)
    for m, pts in by_model.items():
        pts.sort(key=lambda r: r["cost"])
        ax.plot([p["cost"] for p in pts], [p["goodput"] for p in pts],
                "-", color=MODEL_COLORS.get(m, "gray"), linewidth=1.5,
                alpha=0.7, zorder=3)

    # Topology legend (color)
    for topo in sorted({r["topology"] for r in e2e}):
        ax.scatter([], [], c=TOPO_COLORS.get(topo, "black"), marker="s", s=60,
                   label=f"topo: {topo}")
    # Model legend (marker)
    for m in sorted({r["model"] for r in e2e}):
        ax.scatter([], [], c="gray", marker=MODEL_MARKERS.get(m, "o"), s=60,
                   label=f"model: {m} (frontier line)")

    # e2e Pareto frontier
    ef = compute_pareto_frontier(e2e, "cost", "goodput")
    ax.plot([c["cost"] for c in ef], [c["goodput"] for c in ef],
            "r*", markersize=16, label=f"global Pareto (n={len(ef)})",
            zorder=5)

    ax.set_xlabel("Cost (USD, log)", fontsize=13)
    ax.set_ylabel("Goodput (tokens/sec, log)", fontsize=13)
    ax.set_title("Phase F: 128-GPU H200 e2e cost-goodput Pareto "
                 "(SGLang trace, bufferless, 3 MoE models x 6 topos)", fontsize=11)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=8, loc="lower right", ncol=2, framealpha=0.9)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    out = f"{OUT_DIR}/fig6_pareto_e2e128.pdf"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")
    plt.close()


def fig6_parallelism_e2e128():
    """Phase F: real 128-GPU end-to-end ns-3 latency per (model x topology).

    Grouped bars: one group per topology, one bar per model, height=simTimeUs
    (us). Log-y. Pareto frontier (lowest-simTimeUs across topologies per model)
    overlaid as a black line. Only rows with status==ok are plotted; timed-out
    / failed runs are noted in the legend count.
    """
    csv_path = f"{REPO}/configs/results/parallelism_e2e128/e2e_summary.csv"
    if not os.path.exists(csv_path):
        print(f"fig6: skip (no e2e_summary.csv at {csv_path})")
        return
    rows = list(csv.DictReader(open(csv_path)))
    ok = [r for r in rows if r.get("status") == "ok" and float(r.get("sim_time_us", -1)) > 0]
    if not ok:
        print(f"fig6: skip (no ok rows yet; {len(rows)} total)")
        return
    models = sorted({r["model"] for r in ok})
    topos = sorted({r["topology"] for r in ok})
    # latency matrix [topo][model]
    lat = {(r["topology"], r["model"]): float(r["sim_time_us"]) for r in ok}

    fig, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(len(topos))
    w = 0.8 / max(1, len(models))
    for i, m in enumerate(models):
        vals = [lat.get((t, m), np.nan) for t in topos]
        ax.bar(x + i * w, vals, w, label=m)
    ax.set_xticks(x + w * (len(models) - 1) / 2)
    ax.set_xticklabels(topos, rotation=30, ha="right")
    ax.set_ylabel("End-to-end latency (us, log)", fontsize=13)
    ax.set_title("Phase F: 128-GPU H200 e2e latency (SGLang trace, ring, bufferless)",
                 fontsize=12)
    ax.set_yscale("log")
    n_bad = len(rows) - len(ok)
    ax.legend(fontsize=9, title=f"model (ok={len(ok)}" + (f", failed/timeout={n_bad}" if n_bad else "") + ")")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    plt.tight_layout()
    out = f"{OUT_DIR}/fig6_parallelism_e2e128.pdf"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")
    plt.close()


def fig7_pareto_strategy():
    """Phase G2: pdsplit P:D-ratio sweep vs tp_full on the cost-goodput plane.

    All points share the SAME 128-GPU H200+NVLink fabric cost per topology
    (x overlaps by topo). pdsplit is swept over P:D ratios (64+64, 96+32,
    32+96, ...) -> multiple pdsplit points per topo at the same cost,
    different goodput. marker=strategy (pdsplit=diamond, tp_full=circle),
    color=topology; per-topology connector links the pdsplit ratios to the
    tp_full point, visualizing the goodput delta disaggregation buys. Global
    Pareto (across all strategies+rations) overlaid.
    """
    rows = load_pdsplit_pareto()
    if not rows:
        print("fig7: skip (no pdsplit_pareto.csv)")
        return
    fig, ax = plt.subplots(figsize=(12, 7.5))

    # points: marker=strategy, color=topology
    for r in rows:
        ax.scatter([r["cost"]], [r["goodput"]],
                   c=TOPO_COLORS.get(r["topology"], "black"),
                   marker=STRATEGY_MARKERS.get(r["strategy"], "o"),
                   s=140, edgecolors="black", linewidths=0.8, zorder=4)

    # per-topology connector: link ALL strategies/ratios at the same cost
    # (sorted by goodput) so the vertical span shows the strategy envelope.
    by_topo = defaultdict(list)
    for r in rows:
        by_topo[r["topology"]].append(r)
    for topo, pts in by_topo.items():
        chain = sorted(pts, key=lambda p: p["goodput"])
        if len(chain) >= 2:
            ax.plot([c["cost"] for c in chain],
                    [c["goodput"] for c in chain],
                    "--", color=TOPO_COLORS.get(topo, "gray"),
                    linewidth=1.0, alpha=0.45, zorder=3)

    # global Pareto across all strategies + ratios
    pf = compute_pareto_frontier(rows, "cost", "goodput")
    ax.plot([c["cost"] for c in pf], [c["goodput"] for c in pf],
            "r*", markersize=16, label=f"global Pareto (n={len(pf)})", zorder=5)

    # legends: topology (color) + strategy (marker, only those present)
    for topo in sorted(by_topo):
        ax.scatter([], [], c=TOPO_COLORS.get(topo, "black"), marker="s", s=60,
                   label=f"topo: {topo}")
    for s in sorted({r["strategy"] for r in rows}):
        ax.scatter([], [], c="gray", marker=STRATEGY_MARKERS.get(s, "o"),
                   s=60, label=f"strategy: {s}")

    # annotate the headline win (best non-tp_full vs best tp_full goodput)
    best_pd = max((r for r in rows if r["strategy"] != "tp_full"),
                  key=lambda r: r["goodput"], default=None)
    best_tp = max((r for r in rows if r["strategy"] == "tp_full"),
                  key=lambda r: r["goodput"], default=None)
    if best_pd and best_tp and best_tp["goodput"] > 0:
        ratio = best_pd["goodput"] / best_tp["goodput"]
        n_strat = len({r["strategy"] for r in rows})
        ax.set_title(f"Phase G2: strategy sweep ({n_strat} strategies) "
                     f"vs tp_full (128-GPU H200, SGLang dsv3); "
                     f"best {best_pd['strategy']}/{best_pd['ratio']} "
                     f"{ratio:.2f}x tp_full", fontsize=11)
    else:
        ax.set_title("Phase G2: strategy sweep vs tp_full "
                     "(128-GPU H200, SGLang dsv3)", fontsize=11)

    ax.set_xlabel("Cost (USD, log)", fontsize=13)
    ax.set_ylabel("Goodput (tokens/sec, log)", fontsize=13)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=8, loc="lower right", ncol=2, framealpha=0.9)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    out = f"{OUT_DIR}/fig7_pareto_strategy.pdf"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")
    plt.close()


def fig8_pareto_topo_algo():
    """G3.5: topology×algorithm×size search on the cost×latency plane.

    All 444 surrogate-enumerated points (47 feasible TopoSpecs × admissible
    algos × {4KB,1MB,256MB}), colored by family, marker by resolved algorithm.
    The cost×latency epsilon-Pareto frontier (28 points) overlaid. Validated
    top-K ns-3 points shown as actual-vs-predicted (median over seeds).

    Cost (USD) on x-axis, comm latency (us) on y-axis, log-log. Lower-right is
    the latency-bound frontier; direct-connect families dominate it (switched
    fabrics cost more for equal startup-bound latency).
    """
    enum_csv = f"{BASE}/topo_search_enumeration.csv"
    pareto_csv = f"{BASE}/topo_retained_configs.csv"
    val_csv = f"{BASE}/topo_validated_topk.csv"
    if not os.path.exists(enum_csv):
        print("fig8: skip (no topo_search_enumeration.csv)")
        return

    FAM_COLORS = {
        "ring": "#1f77b4", "fullmesh": "#17becf", "hypercube": "#ff7f0e",
        "3d_torus": "#aec7e8", "mesh2d": "#2ca02c", "2dfullmesh": "#98df8a",
        "switched": "#d62728", "nvl72": "#e377c2", "multiplane": "#7f7f7f",
        "leafspine": "#8c564b", "3levelhier": "#9467bd", "fattree": "#bcbd22",
        "dragonflyplus": "#393b79", "2dfullmeshclos": "#525252",
    }
    ALGO_MARKERS = {"ring": "o", "tree": "s", "nvls": "^", "sharp": "D",
                    "fullmesh": "P", "auto": "*"}

    enum = list(csv.DictReader(open(enum_csv)))
    cost_by_cid = {r["config_id"]: float(r["cost_usd"]) for r in enum}
    fig, ax = plt.subplots(figsize=(13, 8))
    for r in enum:
        ax.scatter([float(r["cost_usd"])], [float(r["latency_us"])],
                   c=FAM_COLORS.get(r["family"], "black"),
                   marker=ALGO_MARKERS.get(r["resolved_algo"], "o"),
                   s=28, alpha=0.55, edgecolors="none")
    # Pareto frontier points only (no connecting line, per request). Drawn as
    # hollow red squares so the frontier is visible without a covering line.
    if os.path.exists(pareto_csv):
        pf = list(csv.DictReader(open(pareto_csv)))
        ax.scatter([float(c["cost_usd"]) for c in pf],
                   [float(c["latency_us"]) for c in pf],
                   c="none", marker="s", s=55, linewidths=1.4,
                   edgecolors="red", zorder=5,
                   label=f"cost×latency Pareto (n={len(pf)})")
    # Validated actual-vs-predicted: at each validated config's COST (x), the
    # blue ring marks the surrogate PREDICTED latency (y) and the black x marks
    # the ns-3 ACTUAL latency (y); a vertical blue connector shows the error.
    if os.path.exists(val_csv):
        val = list(csv.DictReader(open(val_csv)))
        by_cfg = {}
        for v in val:
            if v["status"] != "ok":
                continue
            by_cfg.setdefault(v["config_id"], []).append(
                (float(v["predicted_us"]), float(v["actual_us"])))
        shown_pred = shown_act = False
        for cid, pts in by_cfg.items():
            cost = cost_by_cid.get(cid)
            if cost is None:
                continue
            pred = sorted(p[0] for p in pts)[len(pts) // 2]
            act = sorted(p[1] for p in pts)[len(pts) // 2]
            ax.scatter([cost], [pred], c="none", marker="o", s=150,
                       linewidths=1.6, edgecolors="blue", zorder=6,
                       label="surrogate predicted" if not shown_pred else None)
            shown_pred = True
            ax.scatter([cost], [act], c="black", marker="x", s=80,
                       linewidths=1.9, zorder=7,
                       label="ns-3 actual" if not shown_act else None)
            shown_act = True
            ax.plot([cost, cost], [pred, act], "-", color="blue",
                    linewidth=0.7, alpha=0.6, zorder=5)

    # legends: family (color) + algo (marker)
    for fam in sorted({r["family"] for r in enum}):
        ax.scatter([], [], c=FAM_COLORS.get(fam, "black"), marker="s", s=55,
                   label=f"family: {fam}")
    for a in sorted({r["resolved_algo"] for r in enum}):
        ax.scatter([], [], c="gray", marker=ALGO_MARKERS.get(a, "o"), s=55,
                   label=f"algo: {a}")

    ax.set_xlabel("Cost (USD, log)", fontsize=13)
    ax.set_ylabel("Comm latency (us, log)", fontsize=13)
    ax.set_xscale("log")
    ax.set_yscale("log")
    n_spec = len({r["spec_id"] for r in enum})
    ax.set_title(f"G3.5: topology×algorithm×size search "
                 f"({len(enum)} points, {n_spec} feasible TopoSpecs, 14 families) "
                 f"on cost×latency; adaptive auto=tree→ring→nvls", fontsize=11)
    ax.grid(True, which="both", alpha=0.3)
    # Legend OUTSIDE the axes (right side) so it never covers the data cloud,
    # whose densest region is the lower-left (cheap, low-latency) frontier.
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0),
              ncol=1, framealpha=0.95)
    plt.tight_layout()
    out = f"{OUT_DIR}/fig8_pareto_topo_algo.pdf"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")
    plt.close()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Loading data...")
    surrogate = load_surrogate()
    retained_ids, pruned_ids = load_retained_pruned()
    actual = load_actual()
    mispruned_report = load_mispruned()
    nvl72 = load_nvl72()
    e2e = load_e2e_pareto()
    print(f"  Surrogate: {len(surrogate):,} configs")
    print(f"  Retained: {len(retained_ids):,}, Pruned: {len(pruned_ids):,}")
    print(f"  Actual ns-3: {len(actual)} configs")
    print(f"  Mispruned: {mispruned_report['n_mispruned']}")
    print(f"  Phase F e2e points: {len(e2e)}")
    if nvl72:
        print(f"  NVL72 ref: cost=${nvl72['cost_usd']:,.0f}, "
              f"goodput={nvl72['goodput_tok_s']:.0f} tok/s, "
              f"latency={nvl72['actual_latency_us']:.1f}us")

    print("\nGenerating figures...")
    fig1_full_surrogate(surrogate, retained_ids, nvl72, e2e)
    fig2_retained_vs_pruned(surrogate, retained_ids, nvl72, e2e)
    fig3_actual_vs_surrogate(actual, nvl72)
    fig4_mispruning(actual, mispruned_report)
    fig6_parallelism_e2e128()
    fig6_pareto_e2e128(e2e, actual)
    fig7_pareto_strategy()
    fig8_pareto_topo_algo()

    print(f"\nAll figures saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
