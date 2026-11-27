#!/usr/bin/env python3
"""Pool-DSE: three pairwise epsilon-Pareto plots over the storage-tier sweep.

Reads configs/results/pool_dse/pool_dse_sweep.csv and plots the three 2D
projections of the three-metric space (per-model epsilon-Pareto fronts,
hollow model-colored markers; cloud colored by POOL_TIER -- the new design
dimension this experiment explores):

  fig_pool_cost_tgs.pdf            TCO (min)  vs TGS (max)
  fig_pool_cost_interactivity.pdf  TCO (min) vs interactivity (min)
  fig_pool_tgs_interactivity.pdf   interactivity (min) vs TGS (max)

The three metrics trade off: a faster pool (LPDDR/HBF) cuts interactivity
(KV pool-read replaces the P->D migration) but raises TCO (pool capex +
power); SSD is cheap but slow. The fronts show which (tier, nodes, fanout,
content, strategy, topo) combos are Pareto-optimal for each model.

Reuses the O(n log n) prefix-extremum eps-Pareto from pdsplit_three_pareto.
"""
import csv, os, sys, bisect
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = "/share_data/zhuyu/ns-3.47"
SWEEP_CSV = (sys.argv[1] if len(sys.argv) > 1
             else f"{REPO}/configs/results/pool_dse/pool_dse_sweep.csv")
OUT_PREFIX = sys.argv[2] if len(sys.argv) > 2 else "fig_pool"
OUT_DIR = f"{REPO}/doc/paper/figures"
EPS = 0.10

POOL_COLORS = {"no-pool": "#7f7f7f", "pool": "#d62728"}
MODEL_LEG = {"deepseek-v3": "DSV3", "glm-5.2": "GLM", "qwen3-235b": "Qwen3"}
MODEL_ORDER = ["deepseek-v3", "glm-5.2", "qwen3-235b"]


def load_points():
    pts = []
    for r in csv.DictReader(open(SWEEP_CSV)):
        if r.get("status") != "ok":
            continue
        try:
            inter = float(r["interactivity_us"])
            tgs = float(r["tgs_tok_s"])
            tco = float(r["tco_usd"])
        except (ValueError, KeyError):
            continue
        if inter <= 0 or tgs <= 0 or tco <= 0:
            continue
        pts.append({
            "model": r["model"], "tier": r["pool_tier"],
            "pooled": r["pool_tier"] != "none",
            "nodes": r["pool_nodes"], "content": r["pool_content"],
            "fanout": r["pool_fanout"], "family": r["family"],
            "spec_id": r["spec_id"], "context": r["context"],
            "batch": int(r["batch"]), "strategy": r["strategy"],
            "tco": tco, "interactivity": inter, "tgs": tgs,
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
    """O(n log n) 2D epsilon-Pareto front (prefix-extremum decomposition)."""
    if not pts:
        return []
    n = len(pts)
    if n == 1:
        return [pts[0]]
    assert xd == "min", f"pareto2d fast path assumes xd=='min', got {xd}"
    order = sorted(range(n), key=lambda i: pts[i][xk])
    Xs = [pts[i][xk] for i in order]
    Ys = [pts[i][yk] for i in order]
    pref = [None] * (n + 1)
    pref[0] = (float("inf") if yd == "min" else float("-inf"))
    for i in range(n):
        y = Ys[i]; best = pref[i]
        pref[i + 1] = y if (yd == "min" and y < best) or (yd == "max" and y > best) else best

    def _query(thresh_x, strict):
        idx = bisect.bisect_left(Xs, thresh_x) if strict else bisect.bisect_right(Xs, thresh_x)
        return pref[idx]

    front = []
    for j in range(n):
        x, y = Xs[j], Ys[j]
        if yd == "min":
            condA = _query(x * (1 + EPS), strict=False) < y * (1 - EPS)
            condB = _query(x * (1 - EPS), strict=True) <= y * (1 + EPS)
        else:
            condA = _query(x * (1 + EPS), strict=False) > y * (1 + EPS)
            condB = _query(x * (1 - EPS), strict=True) >= y * (1 - EPS)
        if not (condA or condB):
            front.append(pts[order[j]])
    return front


def _subplot(ax, mpts, xk, xd, yk, yd, xl, yl, mtitle):
    """One model's subplot: cloud + Pareto front, colored by with/without pool."""
    # cloud: two colors (no-pool grey, pool red)
    for pooled, color, lbl in [(False, POOL_COLORS["no-pool"], "no-pool"),
                               (True, POOL_COLORS["pool"], "with-pool")]:
        sub = [p for p in mpts if p["pooled"] == pooled]
        if not sub:
            continue
        ax.scatter([p[xk] for p in sub], [p[yk] for p in sub],
                   c=color, marker="o", s=10, alpha=0.35,
                   edgecolors="none", zorder=2,
                   label=f"{lbl} cloud (n={len(sub)})")
    # full (pool+no-pool) epsilon-Pareto front, hollow, colored by pooled
    front = pareto2d(mpts, xk, xd, yk, yd)
    front = sorted(front, key=lambda p: p[xk])
    if len(front) > 1:
        ax.plot([p[xk] for p in front], [p[yk] for p in front],
                linestyle=":", color="#444444", linewidth=1.0,
                alpha=0.6, zorder=4)
    n_np = sum(1 for p in front if not p["pooled"])
    n_p = sum(1 for p in front if p["pooled"])
    for pooled, color, lbl in [(False, POOL_COLORS["no-pool"], "no-pool"),
                               (True, POOL_COLORS["pool"], "with-pool")]:
        fsub = [p for p in front if p["pooled"] == pooled]
        if not fsub:
            continue
        ax.scatter([p[xk] for p in fsub], [p[yk] for p in fsub],
                   facecolor="none", edgecolors=color, marker="o",
                   s=95, linewidths=1.9, zorder=6,
                   label=f"{lbl} Pareto (n={len(fsub)})")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(xl, fontsize=10); ax.set_ylabel(yl, fontsize=10)
    ax.set_title(f"{mtitle}  (front: {n_np} no-pool / {n_p} pool)",
                 fontsize=10)
    ax.legend(loc="best", fontsize=7, framealpha=0.85)
    return len(front)


def main():
    pts = load_points()
    print(f"[pool-pareto] {len(pts)} valid points from {SWEEP_CSV}")
    os.makedirs(OUT_DIR, exist_ok=True)

    # metrics: (xkey, xdir, ykey, ydir, xlabel, ylabel, title, filestem)
    metrics = [
        ("tco", "min", "tgs", "max", "TCO (USD, 4yr)", "TGS (tok/s)",
         "Pool-DSE: TCO vs Throughput", "{pfx}_cost_tgs"),
        ("tco", "min", "interactivity", "min", "TCO (USD, 4yr)",
         "Interactivity / TTFT (us, lower better)",
         "Pool-DSE: TCO vs Interactivity", "{pfx}_cost_interactivity"),
        ("interactivity", "min", "tgs", "max",
         "Interactivity / TTFT (us, lower better)", "TGS (tok/s)",
         "Pool-DSE: Interactivity vs Throughput", "{pfx}_tgs_interactivity"),
    ]
    ctxs = sorted(set(p["context"] for p in pts))
    front_rows = []

    for (xk, xd, yk, yd, xl, yl, title, stem) in metrics:
        stem = stem.format(pfx=OUT_PREFIX)
        for ctx in ctxs:
            cpts = [p for p in pts if p["context"] == ctx]
            if not cpts:
                continue
            fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), sharey=False)
            fig.suptitle(f"{title}  [{ctx} context]", fontsize=13)
            for ax, m in zip(axes, MODEL_ORDER):
                mpts = [p for p in cpts if p["model"] == m]
                if not mpts:
                    ax.axis("off"); continue
                _subplot(ax, mpts, xk, xd, yk, yd, xl, yl, MODEL_LEG[m])
            from matplotlib.lines import Line2D
            key = [Line2D([0], [0], marker="o", color="w",
                          markerfacecolor=POOL_COLORS["no-pool"],
                          markersize=9, label="no-pool"),
                   Line2D([0], [0], marker="o", color="w",
                          markerfacecolor=POOL_COLORS["pool"],
                          markersize=9, label="with-pool"),
                   Line2D([0], [0], marker="o", color="w", markerfacecolor="w",
                          markeredgecolor="#444444", markersize=10,
                          markeredgewidth=1.8, label="epsilon-Pareto front")]
            fig.legend(handles=key, loc="lower center", ncol=3, fontsize=9,
                       framealpha=0.9, bbox_to_anchor=(0.5, -0.02))
            fig.tight_layout(rect=[0, 0.04, 1, 0.96])
            outname = f"{OUT_DIR}/{stem}_{ctx}.pdf"
            fig.savefig(outname, dpi=140, bbox_inches="tight")
            plt.close(fig)
            sizes = {}
            for m in MODEL_ORDER:
                mpts = [p for p in cpts if p["model"] == m]
                front = pareto2d(mpts, xk, xd, yk, yd) if mpts else []
                sizes[MODEL_LEG[m]] = {
                    "total": len(front),
                    "no-pool": sum(1 for p in front if not p["pooled"]),
                    "pool": sum(1 for p in front if p["pooled"]),
                }
                for p in front:
                    front_rows.append({"figure": os.path.basename(outname),
                                       "model": m, "context": ctx,
                                       "pooled": "yes" if p["pooled"] else "no",
                                       "tier": p["tier"],
                                       "nodes": p["nodes"], "content": p["content"],
                                       "fanout": p["fanout"], "strategy": p["strategy"],
                                       "spec_id": p["spec_id"], "batch": p["batch"],
                                       "tco": p["tco"], "interactivity": p["interactivity"],
                                       "tgs": p["tgs"]})
            print(f"  {os.path.basename(outname)}: front sizes = {sizes}")

    front_csv = f"{REPO}/configs/results/pool_dse/pool_dse_pareto_fronts.csv"
    with open(front_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["figure", "model", "context", "pooled",
                          "tier", "nodes", "content", "fanout", "strategy",
                          "spec_id", "batch", "tco", "interactivity", "tgs"])
        w.writeheader()
        for r in front_rows:
            w.writerow(r)
    print(f"[pool-pareto] wrote {len(front_rows)} front rows -> {front_csv}")


if __name__ == "__main__":
    main()
