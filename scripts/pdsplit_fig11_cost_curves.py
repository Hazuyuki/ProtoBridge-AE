#!/usr/bin/env python3
"""G4.3b: per-model fig11 (TGS vs interactivity) with one curve per cost tier.

Two changes vs the combined fig11:
  1. Each of the 3 models gets its OWN figure (3 figures, not one).
  2. Instead of a single per-model epsilon-Pareto front, points are binned into
     5 cost tiers (capex bands) and a separate epsilon-Pareto curve is drawn
     per tier -- so each curve is the best (interactivity, TGS) tradeoff
     achievable at roughly that cost budget.

Plane: x = interactivity_us (TTFT, lower better), y = tgs_tok_s (higher better).
Cost tiers (capex, $) -- log-ish budget bands, each well-populated (>=294 pts):
  T1 <=60K       (ring, 2dfullmesh)
  T2 60-400K
  T3 400-900K    (the dense mid-band)
  T4 0.9-1.5M
  T5 >1.5M

Reuses pareto2d/eps_dominates (eps=0.10) from pdsplit_three_pareto.py.
"""
import csv, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SWEEP_CSV = (sys.argv[1] if len(sys.argv) > 1
             else f"{REPO}/configs/results/pdsplit_longctx/pdsplit_longctx_sweep.csv")
OUT_DIR = f"{REPO}/doc/paper/figures"
EPS = 0.10

MODELS = ["deepseek-v3", "glm-5.2", "qwen3-235b"]
MODEL_FILES = {"deepseek-v3": "fig11a_dsv3_cost_curves",
               "glm-5.2": "fig11b_glm_cost_curves",
               "qwen3-235b": "fig11c_qwen3_cost_curves"}

COST_TIERS = [
    ("T1  <=\$60K",    0,       60000),
    ("T2  \$60-400K",  60000,   400000),
    ("T3  \$400-900K", 400000,  900000),
    ("T4  \$0.9-1.5M", 900000,  1500000),
    ("T5  >\$1.5M",    1500000, 1e15),
]
TIER_COLORS = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]


def load_points():
    pts = []
    for r in csv.DictReader(open(SWEEP_CSV)):
        if r.get("status") != "ok":
            continue
        try:
            inter = float(r["interactivity_us"])
            tgs = float(r["tgs_tok_s"])
            cost = float(r["cost_usd"])
        except (ValueError, KeyError):
            continue
        if inter <= 0 or tgs <= 0 or cost <= 0:
            continue
        pts.append({
            "model": r["model"], "family": r["family"],
            "spec_id": r["spec_id"], "context": r["context"],
            "batch": int(r["batch"]), "strategy": r["strategy"],
            "cost": cost, "interactivity": inter, "tgs": tgs,
        })
    return pts


def _better_eq(a, b, d):
    return a <= b * (1 + EPS) if d == "min" else a >= b * (1 - EPS)

def _strictly(a, b, d):
    return a < b * (1 - EPS) if d == "min" else a > b * (1 + EPS)

def eps_dominates(q, p, xk, xd, yk, yd):
    return (_better_eq(q[xk], p[xk], xd) and _better_eq(q[yk], p[yk], yd)
            and (_strictly(q[xk], p[xk], xd) or _strictly(q[yk], p[yk], yd)))

def pareto2d(pts, xk, xd, yk, yd):
    return [p for p in pts
            if not any(q is not p and eps_dominates(q, p, xk, xd, yk, yd)
                       for q in pts)]

def _tier_of(cost):
    for (name, lo, hi) in COST_TIERS:
        if lo <= cost < hi:
            return name
    return COST_TIERS[-1][0]


def _one_model(model, pts):
    mpts = [p for p in pts if p["model"] == model]
    fig, ax = plt.subplots(figsize=(9, 6.5))
    # cloud + per-tier front curve
    for (name, lo, hi), color in zip(COST_TIERS, TIER_COLORS):
        tier_pts = [p for p in mpts if lo <= p["cost"] < hi]
        if not tier_pts:
            continue
        # faint cloud of all tier points
        ax.scatter([p["interactivity"] for p in tier_pts],
                   [p["tgs"] for p in tier_pts],
                   c=color, marker=".", s=12, alpha=0.25,
                   edgecolors="none", zorder=2)
        # epsilon-Pareto front for this tier
        front = pareto2d(tier_pts, "interactivity", "min", "tgs", "max")
        front = sorted(front, key=lambda p: p["interactivity"])
        n_fp = len(front)
        if n_fp >= 2:
            ax.plot([p["interactivity"] for p in front],
                    [p["tgs"] for p in front],
                    linestyle="-", color=color, linewidth=1.8,
                    alpha=0.9, zorder=5)
        ax.scatter([p["interactivity"] for p in front],
                   [p["tgs"] for p in front],
                   facecolor="none", edgecolors=color, marker="o",
                   s=85, linewidths=1.8, zorder=6,
                   label=f"{name}  (front n={n_fp})")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Interactivity: prefill+KV TTFT (us, lower better)", fontsize=11)
    ax.set_ylabel("TGS: tokens/s (higher better)", fontsize=11)
    ax.set_title(f"{model}: TGS vs Interactivity by cost tier  "
                 f"(per-tier e-Pareto, eps={EPS})", fontsize=12)
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(fontsize=8, loc="best", title="capex tier", framealpha=0.9)
    fig.tight_layout()
    out = f"{OUT_DIR}/{MODEL_FILES[model]}.pdf"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    if not os.path.exists(SWEEP_CSV):
        print(f"[err] {SWEEP_CSV} not found")
        sys.exit(1)
    pts = load_points()
    if not pts:
        print("[err] no completed points")
        sys.exit(1)
    print(f"[G4.3b] {len(pts)} points, "
          f"{len(set(p['model'] for p in pts))} models")
    outs = []
    for m in MODELS:
        if not any(p["model"] == m for p in pts):
            continue
        outs.append(_one_model(m, pts))
    print("[G4.3b] wrote:")
    for o in outs:
        print("  " + o)


if __name__ == "__main__":
    main()
