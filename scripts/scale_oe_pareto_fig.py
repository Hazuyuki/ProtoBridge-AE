#!/usr/bin/env python3
"""Phase S figures (pool-style): 3 pairwise epsilon-Pareto fronts per scale N.

Mirrors the visual style of pool_pareto.py (fig_pool_overflow_*):
  - dense grey cloud of ALL sampled real points (small filled dots, alpha)
  - HOLLOW family-colored Pareto-front markers (thick edges, large)
  - dotted connecting line through the sorted front
  - per-subplot legend (cloud count + per-family front counts)
  - shared bottom legend (cloud + epsilon-Pareto front)

Reads scale_oe_pareto_fronts.csv + scale_oe_dse_sweep.csv, plots the three
pairwise fronts (cost-vs-tgs, cost-vs-inter, inter-vs-tgs) per scale N.
PDFs -> doc/paper/figures/.
"""
import csv, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__) or ".", "."))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO = "/share_data/zhuyu/ns-3.47"
FRONT_CSV = f"{REPO}/configs/results/scale_oe_dse/scale_oe_pareto_fronts.csv"
SWEEP_CSV = f"{REPO}/configs/results/scale_oe_dse/scale_oe_dse_sweep.csv"
FIG_DIR = f"{REPO}/doc/paper/figures"

# Cloud is grey (matches pool_pareto's no-pool grey); the FRONT is colored by
# family so the densification insight (which families populate the front) is
# preserved on the hollow markers.
CLOUD_COLOR = "#7f7f7f"
FAM_COLOR = {"ring": "tab:gray", "switched": "tab:blue", "nvl72": "tab:green",
             "multiplane": "tab:orange", "fattree": "tab:purple",
             "fullmesh": "tab:red", "mesh2d": "tab:brown",
             "hypercube": "tab:pink", "2dfullmesh": "tab:olive",
             "leafspine": "tab:cyan", "3levelhier": "mediumseagreen",
             "dragonflyplus": "gold", "2dfullmeshclos": "darkgray"}
FAM_MARKER = {"ring": "o", "switched": "s", "nvl72": "D", "multiplane": "^",
               "fattree": "P", "fullmesh": "*", "mesh2d": "X",
               "hypercube": "h", "2dfullmesh": "v", "leafspine": "<",
               "3levelhier": ">", "dragonflyplus": "p", "2dfullmeshclos": "d"}


def load():
    fronts = list(csv.DictReader(open(FRONT_CSV)))
    sweep = [r for r in csv.DictReader(open(SWEEP_CSV)) if r["a2a_status"] == "real"]
    return fronts, sweep


def plot_one(ax, front_pts, all_pts, fxk, fyk, sxk, syk, title, xlab, ylab):
    # cloud: ALL real points, small grey filled dots (pool-style dense cloud)
    ax.scatter([float(r[sxk]) for r in all_pts],
               [float(r[syk]) for r in all_pts],
               c=CLOUD_COLOR, marker="o", s=10, alpha=0.35,
               edgecolors="none", zorder=2,
               label=f"sampled configs (n={len(all_pts)})")
    # front: hollow family-colored markers + dotted connecting line
    byfam = {}
    for r in front_pts:
        byfam.setdefault(r["family"], []).append(r)
    # dotted line through the whole front sorted by x (pool-style)
    if len(front_pts) > 1:
        sfront = sorted(front_pts, key=lambda r: float(r[fxk]))
        ax.plot([float(r[fxk]) for r in sfront],
                [float(r[fyk]) for r in sfront],
                linestyle=":", color="#444444", linewidth=1.0,
                alpha=0.6, zorder=4)
    for fam, pts in byfam.items():
        c = FAM_COLOR.get(fam, "k")
        m = FAM_MARKER.get(fam, "o")
        ax.scatter([float(r[fxk]) for r in pts],
                   [float(r[fyk]) for r in pts],
                   facecolor="none", edgecolors=c, marker=m,
                   s=95, linewidths=1.9, zorder=6,
                   label=f"{fam} Pareto (n={len(pts)})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlab, fontsize=10)
    ax.set_ylabel(ylab, fontsize=10)
    ax.set_title(f"{title}  (front: {len(front_pts)} pts)", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best", fontsize=7, framealpha=0.85)


def main():
    fronts, sweep = load()
    # (label, front_x, front_y, sweep_x, sweep_y, xlab, ylab)
    figs = [("cost-vs-tgs", "cost", "tgs", "cost_usd", "tgs_tok_s",
             "Cost (USD)", "TGS (tok/s)"),
            ("cost-vs-inter", "cost", "interactivity", "cost_usd", "interactivity_us",
             "Cost (USD)", "Interactivity / TTFT (us, lower better)"),
            ("inter-vs-tgs", "interactivity", "tgs", "interactivity_us", "tgs_tok_s",
             "Interactivity / TTFT (us, lower better)", "TGS (tok/s)")]
    scales = sorted(set(int(r["N"]) for r in sweep))
    os.makedirs(FIG_DIR, exist_ok=True)
    for N in scales:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), sharey=False)
        sf = [r for r in sweep if int(r["N"]) == N]
        fig.suptitle(f"Scale-OE DSE: topology x buffer Pareto  [N={N}]",
                     fontsize=13)
        for ax, (label, fxk, fyk, sxk, syk, xlab, ylab) in zip(axes, figs):
            front_pts = [r for r in fronts if int(r["N"]) == N and r["figure"] == label]
            plot_one(ax, front_pts, sf, fxk, fyk, sxk, syk,
                     f"N={N}  {label}", xlab, ylab)
        # shared bottom legend (pool-style): grey cloud + hollow front
        key = [Line2D([0], [0], marker="o", color="w",
                      markerfacecolor=CLOUD_COLOR, markersize=9,
                      label="sampled configs (cloud)"),
               Line2D([0], [0], marker="o", color="w", markerfacecolor="w",
                      markeredgecolor="#444444", markersize=10,
                      markeredgewidth=1.8, label="epsilon-Pareto front")]
        fig.legend(handles=key, loc="lower center", ncol=2, fontsize=9,
                   framealpha=0.9, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=[0, 0.04, 1, 0.96])
        out = f"{FIG_DIR}/fig_scale_oe_pareto_N{N}.pdf"
        fig.savefig(out, dpi=140, bbox_inches="tight")
        print(f"wrote {out}")
        plt.close(fig)


if __name__ == "__main__":
    main()
