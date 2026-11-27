#!/usr/bin/env python3
"""Phase S-v4: 3-metric epsilon-Pareto fronts + figures for the scale-OE
PD-split + hybrid-parallelism strategy sweep.

Mirrors scale_oe_pareto(.py) + scale_oe_pareto_fig(.py) but the FRONT markers
are colored by STRATEGY (the new axis introduced in S-v4), not family. The
inter-vs-tgs figure is the central R-S7 un-collapse check: at N>=512 the prior
scale-OE front collapsed to ~4 switched points (interactivity = 99.9% prefill
AllReduce, per-link-bandwidth-bound -> switched NVLS wins both axes). PD-split
makes the prefill run at a small P-pool -> for Clos topologies (ring/tree path,
NOT NVLS) the prefill latency decouples from the full-N fabric -> the front
spreads across (strategy, topology). Switched stays NVLS-invariant (correct
NVSwitch physics: per-GPU bw is pool-size-independent).

Reads scale_oe_pdsplit_sweep.csv -> emits scale_oe_pdsplit_fronts.csv +
fig_scale_oe_pdsplit_N{N}.pdf (3 pairwise fronts per scale, strategy-colored).
"""
import csv, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__) or ".", "."))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pdsplit_three_pareto import pareto2d, EPS  # noqa

REPO = "/share_data/zhuyu/ns-3.47"
IN_CSV = f"{REPO}/configs/results/scale_oe_dse/scale_oe_pdsplit_sweep.csv"
OUT_DIR = f"{REPO}/configs/results/scale_oe_dse"
FIG_DIR = f"{REPO}/doc/paper/figures"

CLOUD_COLOR = "#9a9a9a"
# strategy palette: tp_full (anchor) black; PD-ratios blues; pddp greens; EP/PP reds/purple
STRAT_COLOR = {
    "tp_full": "#000000", "tp8_full": "#8c0000", "tp32_full": "#b30000",
    "pd_half_half_tp32": "#2171b5",
    "pd_8_": "#08519c", "pd_32_": "#3182bd", "pd_128_": "#6baed6",
    "pd_256_": "#9ecae1", "pd_512_": "#c6dbef", "pd_768_": "#deebf7",
    "pddp_": "#006d2c", "ep": "#ec7014", "pp": "#9933cc",
}
STRAT_MARKER = {
    "tp_full": "o", "tp8_full": "o", "tp32_full": "o",
    "pd_": "s", "pddp_": "^", "ep": "D", "pp": "P",
}


def strat_color(s):
    for k, v in STRAT_COLOR.items():
        if s.startswith(k):
            return v
    return "#555555"


def strat_marker(s):
    for k, v in STRAT_MARKER.items():
        if s.startswith(k):
            return v
    return "o"


def load():
    """Read ALL per-(model,ctx) sweep CSVs (glob scale_oe_pdsplit_sweep_*.csv
    + the legacy unsuffixed glm file) and carry the `model` field so fronts can
    be split per-model (a qwen3 point and a glm point are not directly
    comparable on one Pareto front -- different workloads)."""
    import glob
    pts = []
    paths = sorted(glob.glob(f"{OUT_DIR}/scale_oe_pdsplit_sweep_*.csv"))
    legacy = f"{OUT_DIR}/scale_oe_pdsplit_sweep.csv"
    if os.path.exists(legacy) and legacy not in paths:
        paths.append(legacy)
    for path in paths:
        with open(path) as f:
            for r in csv.DictReader(f):
                if r.get("status") != "ok" or r.get("a2a_status") != "real":
                    continue
                try:
                    pts.append({
                        "model": r.get("model", "glm-5.2"),
                        "context": r.get("context", "1m"),
                        "N": int(r["N"]), "family": r["family"],
                        "spec_id": r["spec_id"], "strategy": r["strategy"],
                        "P": int(r["P"]), "D": int(r["D"]),
                        "vc_buffer": r["vc_buffer"], "batch": int(r["batch"]),
                        "cost": float(r["cost_usd"]), "tgs": float(r["tgs_tok_s"]),
                        "inter": float(r["interactivity_us"]),
                    })
                except (KeyError, ValueError):
                    continue
    return pts


def front_summary(front, xk, yk):
    if not front:
        return "EMPTY"
    xs = sorted(set(round(p[xk], 3) for p in front))
    ys = sorted(set(round(p[yk], 3) for p in front))
    return (f"{len(front)} pts; {xk}:[{xs[0]:.3g}..{xs[-1]:.3g}] "
            f"{yk}:[{ys[0]:.3g}..{ys[-1]:.3g}]; "
            f"strats={sorted(set(p['strategy'] for p in front))}")


def plot_one(ax, front_pts, all_pts, xk, yk, title, xlab, ylab):
    # cloud: ALL real points (normalized keys cost/tgs/inter), small grey dots
    ax.scatter([float(r[xk]) for r in all_pts],
               [float(r[yk]) for r in all_pts],
               c=CLOUD_COLOR, marker="o", s=8, alpha=0.30,
               edgecolors="none", zorder=2,
               label=f"sampled (n={len(all_pts)})")
    if len(front_pts) > 1:
        sfront = sorted(front_pts, key=lambda r: float(r[xk]))
        ax.plot([float(r[xk]) for r in sfront],
                [float(r[yk]) for r in sfront],
                linestyle=":", color="#333333", linewidth=1.0,
                alpha=0.6, zorder=4)
    for p in front_pts:
        ax.scatter([float(p[xk])], [float(p[yk])],
                   facecolor="none", edgecolors=strat_color(p["strategy"]),
                   marker=strat_marker(p["strategy"]),
                   s=90, linewidths=1.9, zorder=6)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(xlab, fontsize=10); ax.set_ylabel(ylab, fontsize=10)
    ax.set_title(f"{title}  (front: {len(front_pts)} pts)", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)


def main():
    pts = load()
    if not pts:
        print("No real-ns3 points in", OUT_DIR); return 1
    print(f"Loaded {len(pts)} real-ns3 points; EPS={EPS}")
    models = sorted(set(p["model"] for p in pts))
    scales = sorted(set(p["N"] for p in pts))
    figs = [("cost", "min", "tgs", "max", "Cost (USD)", "TGS (tok/s)"),
            ("cost", "min", "inter", "min", "Cost (USD)",
             "Interactivity/TTFT (us, lower)"),
            ("inter", "min", "tgs", "max", "Interactivity/TTFT (us, lower)",
             "TGS (tok/s)")]
    rows_out = []
    os.makedirs(FIG_DIR, exist_ok=True)
    contexts = sorted(set(p["context"] for p in pts))
    for model in models:
      for N in scales:
        for ctx in contexts:
        # split per-context: a 128k point (8x smaller KV/prefill -> ~7.5x lower
        # interactivity, ctx-independent TGS) would otherwise DOMINATE every 1m
        # point off a combined inter-vs-tgs front, hiding the 1m regime entirely.
        # A 128k design is not a valid candidate for a 1m deployment, so each
        # context gets its own front.
          sp = [p for p in pts if p["N"] == N and p["model"] == model
                and p["context"] == ctx]
          if not sp:
              continue
          print(f"\n=== {model} N={N} ctx={ctx} ({len(sp)} pts) ===")
          fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))
          fig.suptitle(f"Scale-OE PD-split DSE [{model} N={N} ctx={ctx}]  "
                       f"(front by strategy)", fontsize=13)
          for ax, (xk, xd, yk, yd, xlab, ylab) in zip(axes, figs):
              front = pareto2d(sp, xk, xd, yk, yd)
              label = f"{xk}-vs-{yk}"
              print(f"  {label:22} {front_summary(front, xk, yk)}")
              for p in front:
                  rows_out.append({"model": model, "N": N, "context": ctx,
                                   "figure": label,
                                   "family": p["family"], "strategy": p["strategy"],
                                   "spec_id": p["spec_id"], "P": p["P"], "D": p["D"],
                                   "vc_buffer": p["vc_buffer"], "batch": p["batch"],
                                   "cost": p["cost"], "tgs": p["tgs"],
                                   "interactivity": p["inter"]})
              front_csv = [{"family": p["family"], "strategy": p["strategy"],
                            xk: p[xk], yk: p[yk], "spec_id": p["spec_id"]}
                           for p in front]
              plot_one(ax, front_csv, sp, xk, yk,
                       f"{model} N={N} {ctx}  {label}", xlab, ylab)
          # bottom legend: cloud + per-strategy hollow marker
          front_strats = sorted(set(r["strategy"] for r in rows_out
                                    if r["N"] == N and r["model"] == model
                                    and r["context"] == ctx))
          handles = [Line2D([0], [0], marker="o", color="w",
                            markerfacecolor=CLOUD_COLOR, markersize=8,
                            label="sampled (cloud)")]
          for s in front_strats:
              handles.append(Line2D([0], [0], marker=strat_marker(s), color="w",
                                    markerfacecolor="w",
                                    markeredgecolor=strat_color(s), markersize=9,
                                    markeredgewidth=1.7, label=s))
          fig.legend(handles=handles, loc="lower center", ncol=min(8, len(handles)),
                     fontsize=7, framealpha=0.9, bbox_to_anchor=(0.5, -0.03))
          fig.tight_layout(rect=[0, 0.05, 1, 0.96])
          out = (f"{FIG_DIR}/fig_scale_oe_pdsplit_"
                 f"{model.replace('-','')}_N{N}_{ctx}.pdf")
          fig.savefig(out, dpi=140, bbox_inches="tight")
          print(f"  wrote {out}")
          plt.close(fig)

    out = f"{OUT_DIR}/scale_oe_pdsplit_fronts.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "N", "context", "figure",
                                          "family",
                                          "strategy", "spec_id", "P", "D",
                                          "vc_buffer", "batch", "cost", "tgs",
                                          "interactivity"])
        w.writeheader()
        for r in rows_out:
            w.writerow(r)
    print(f"\nWrote {len(rows_out)} front points -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
