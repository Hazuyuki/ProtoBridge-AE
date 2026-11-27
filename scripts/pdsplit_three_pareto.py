#!/usr/bin/env python3
"""G4.3: three pairwise epsilon-Pareto plots over the PD-split long-ctx sweep.

Reads configs/results/pdsplit_longctx/pdsplit_longctx_sweep.csv and plots the
three 2D projections of the three-metric space (per-model epsilon-Pareto
fronts, hollow model-colored markers; cloud colored by family):

  fig9_pdsplit_cost_tgs.pdf            cost (min)  vs TGS (max)
  fig10_pdsplit_cost_interactivity.pdf  cost (min) vs interactivity (min)
  fig11_pdsplit_tgs_interactivity.pdf   interactivity (min) vs TGS (max)

Unlike the prior G3.7 sweep (where all three fronts collapsed to a single
ring/topo000 point because batch-1 seq=512 ARs were latency-bound and
topology-invariant), the PD-split long-ctx sweep sources the three metrics
from different pools with distinct topology levers, so these fronts are
non-degenerate and non-redundant.

Because the grid is (model x ctx x batch x strategy x spec), the cloud is
large; we plot ALL completed points and compute per-MODEL fronts (each model
has its own compute load). The per-(model,ctx,batch,strategy) point is the
BEST (lowest-cost / Pareto-best) spec for that combination is NOT assumed;
every point is plotted and the front emerges from dominance.
"""
import csv, os, sys, bisect
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SWEEP_CSV = (sys.argv[1] if len(sys.argv) > 1
             else f"{REPO}/configs/results/pdsplit_longctx/pdsplit_longctx_sweep.csv")
OUT_DIR = f"{REPO}/doc/paper/figures"
EPS = 0.10

FAM_COLORS = {
    "ring": "#1f77b4", "fullmesh": "#17becf", "hypercube": "#ff7f0e",
    "mesh2d": "#2ca02c", "2dfullmesh": "#98df8a",
    "switched": "#d62728", "nvl72": "#e377c2", "multiplane": "#7f7f7f",
    "leafspine": "#8c564b", "3levelhier": "#9467bd", "fattree": "#bcbd22",
    "dragonflyplus": "#393b79", "2dfullmeshclos": "#525252",
}
MODEL_MARKERS = {"deepseek-v3": "o", "glm-5.2": "s", "qwen3-235b": "^"}
MODEL_COLORS = {"deepseek-v3": "#1f77b4", "glm-5.2": "#ff7f0e",
                "qwen3-235b": "#2ca02c"}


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
    """O(n log n) 2D epsilon-Pareto front.

    eps-dominance decomposes as (better_eq_x AND strictly_y) OR
    (strictly_x AND better_eq_y), since strict implies better_eq. Each
    disjunct is a prefix-extremum query on a sort-by-x sweep:
      condA(p) = exists q!=p with x[q] better_eq x[p]*(1+/-e) AND y[q]
                 strictly-better than y[p]*(1-/+e)
      condB(p) = exists q!=p with x[q] strictly-better than x[p]*(1-/+e)
                 AND y[q] better_eq y[p]*(1+/-e)
    p is on the eps-front iff neither holds. Both x-threshold ranges are
    left prefixes of the x-sorted order, so a running prefix-min/max-y over
    sorted x answers every point in O(log n) (bisect) after an O(n) prefix
    build. Self-inclusion is harmless: if p is its own prefix extremum, the
    strict compare against p's own (1-e)-scaled value is false.
    """
    if not pts:
        return []
    n = len(pts)
    if n == 1:
        return [pts[0]]
    # sort by x ascending (xd is always 'min' in the three figures: cost or
    # interactivity); assert to catch any future mixed-axis figure.
    assert xd == "min", f"pareto2d fast path assumes xd=='min', got {xd}"
    order = sorted(range(n), key=lambda i: pts[i][xk])
    Xs = [pts[i][xk] for i in order]
    Ys = [pts[i][yk] for i in order]
    # prefix-extremum of y: pref[i] = best y over Xs[0:i] (exclusive), for
    # the 'better' direction of y.
    pref = [None] * (n + 1)
    pref[0] = (float("inf") if yd == "min" else float("-inf"))
    for i in range(n):
        y = Ys[i]
        best = pref[i]
        pref[i + 1] = y if (yd == "min" and y < best) or (yd == "max" and y > best) else best

    def _query(thresh_x, strict):
        # best-y over points with Xs strictly/weakly < thresh_x.
        if strict:
            idx = bisect.bisect_left(Xs, thresh_x)   # count of Xs < thresh_x
        else:
            idx = bisect.bisect_right(Xs, thresh_x)  # count of Xs <= thresh_x
        return pref[idx]

    front = []
    for j in range(n):
        x, y = Xs[j], Ys[j]
        # condA: x-better_eq (q.x <= p.x*(1+e)), y-strictly (q.y < p.y*(1-e))
        if yd == "min":
            bestA = _query(x * (1 + EPS), strict=False)
            condA = bestA < y * (1 - EPS)
            bestB = _query(x * (1 - EPS), strict=True)
            condB = bestB <= y * (1 + EPS)
        else:  # yd == "max"
            bestA = _query(x * (1 + EPS), strict=False)
            condA = bestA > y * (1 + EPS)
            bestB = _query(x * (1 - EPS), strict=True)
            condB = bestB >= y * (1 - EPS)
        if not (condA or condB):
            front.append(pts[order[j]])
    return front


def _one_plot(pts, xk, xd, yk, yd, xlabel, ylabel, title, outname):
    fig, ax = plt.subplots(figsize=(9, 6.5))
    # batch the cloud scatter by (model, family) -> one scatter call per group,
    # not one per point (40k pts -> 39 calls, not 40k; ~1000x faster).
    groups = {}
    for p in pts:
        key = (p["model"], p["family"])
        groups.setdefault(key, ([], []))[0].append(p[xk])
        groups[key][1].append(p[yk])
    for (m, fam), (xs, ys) in groups.items():
        ax.scatter(xs, ys, c=FAM_COLORS.get(fam, "black"),
                   marker=MODEL_MARKERS.get(m, "o"),
                   s=14, alpha=0.45, edgecolors="none", zorder=2)
    for m in MODEL_MARKERS:
        mpts = [p for p in pts if p["model"] == m]
        if not mpts:
            continue
        front = pareto2d(mpts, xk, xd, yk, yd)
        front = sorted(front, key=lambda p: p[xk])
        ax.plot([p[xk] for p in front], [p[yk] for p in front],
                linestyle=":", color=MODEL_COLORS[m], linewidth=1.0,
                alpha=0.75, zorder=4)
        ax.scatter([p[xk] for p in front], [p[yk] for p in front],
                   facecolor="none", edgecolors=MODEL_COLORS[m],
                   marker=MODEL_MARKERS[m], s=100, linewidths=1.7, zorder=6,
                   label=f"{m} Pareto (n={len(front)})")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(xlabel, fontsize=11); ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    leg1 = ax.legend(fontsize=8, loc="upper left",
                     bbox_to_anchor=(1.01, 1.0), framealpha=0.9)
    handles = [plt.Line2D([], [], marker="s", linestyle="", color=c,
                          markersize=7, label=f)
              for f, c in FAM_COLORS.items() if any(p["family"] == f for p in pts)]
    ax.legend(handles=handles, fontsize=7, loc="lower left",
              bbox_to_anchor=(1.01, 0.0), title="family", framealpha=0.9)
    ax.add_artist(leg1)
    fig.tight_layout()
    out = f"{OUT_DIR}/{outname}"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    if not os.path.exists(SWEEP_CSV):
        print(f"[err] {SWEEP_CSV} not found -- run run_pdsplit_longctx_sweep.py first")
        sys.exit(1)
    pts = load_points()
    if not pts:
        print("[err] no completed points in sweep CSV")
        sys.exit(1)
    print(f"[G4.3] {len(pts)} points across "
          f"{len(set(p['model'] for p in pts))} models, "
          f"{len(set(p['family'] for p in pts))} families, "
          f"{len(set(p['strategy'] for p in pts))} strategies")

    f1 = _one_plot(pts, "cost", "min", "tgs", "max",
                   "Cost ($, lower better)", "TGS: tokens/s (higher better)",
                   f"Cost vs Throughput  (PD-split long-ctx, per-model e-Pareto, eps={EPS})",
                   "fig9_pdsplit_cost_tgs.pdf")
    f2 = _one_plot(pts, "cost", "min", "interactivity", "min",
                   "Cost ($, lower better)",
                   "Interactivity: prefill+KV TTFT us (lower better)",
                   f"Cost vs Interactivity  (PD-split long-ctx, per-model e-Pareto, eps={EPS})",
                   "fig10_pdsplit_cost_interactivity.pdf")
    f3 = _one_plot(pts, "interactivity", "min", "tgs", "max",
                   "Interactivity: prefill+KV TTFT us (lower better)",
                   "TGS: tokens/s (higher better)",
                   f"Interactivity vs Throughput  (PD-split long-ctx, per-model e-Pareto, eps={EPS})",
                   "fig11_pdsplit_tgs_interactivity.pdf")
    print(f"[G4.3] wrote {f1}\n       {f2}\n       {f3}")

    front_csv = f"{REPO}/configs/results/pdsplit_longctx/pdsplit_three_pareto_fronts.csv"
    with open(front_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure", "model", "spec_id", "family", "context", "batch",
                    "strategy", "cost_usd", "interactivity_us", "tgs_tok_s"])
        for label, (xk, xd, yk, yd) in [
            ("cost_vs_tgs", ("cost", "min", "tgs", "max")),
            ("cost_vs_interactivity", ("cost", "min", "interactivity", "min")),
            ("tgs_vs_interactivity", ("interactivity", "min", "tgs", "max")),
        ]:
            for m in MODEL_MARKERS:
                mpts = [p for p in pts if p["model"] == m]
                for p in pareto2d(mpts, xk, xd, yk, yd):
                    w.writerow([label, m, p["spec_id"], p["family"], p["context"],
                                p["batch"], p["strategy"], round(p["cost"], 1),
                                round(p["interactivity"], 1), round(p["tgs"], 1)])
    print(f"[G4.3] fronts -> {front_csv}")


if __name__ == "__main__":
    main()
