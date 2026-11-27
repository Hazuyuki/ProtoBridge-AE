#!/usr/bin/env python3
"""Phase S-T6: 3-metric epsilon-Pareto fronts per scale N.

Reads the Phase S sweep CSV (scripts/run_scale_oe_dse.py output) and emits
three pairwise epsilon-Pareto fronts PER SCALE N, plus a per-scale non-
degeneracy report. Reuses the O(n log n) pareto2d from pdsplit_three_pareto.

Three figures (each per-scale):
  cost-vs-tgs            (cost min, tgs max)
  cost-vs-interactivity  (cost min, interactivity min)
  interactivity-vs-tgs   (interactivity min, tgs max)

Success criterion (vs the prior degenerate single-point fronts): each front
has >=3 points and the three fronts have distinct membership.
"""
import csv, sys, os, bisect
sys.path.insert(0, os.path.join(os.path.dirname(__file__) or ".", "."))
from pdsplit_three_pareto import pareto2d, EPS  # noqa

REPO = "/share_data/zhuyu/ns-3.47"
IN_CSV = f"{REPO}/configs/results/scale_oe_dse/scale_oe_dse_sweep.csv"
OUT_DIR = f"{REPO}/configs/results/scale_oe_dse"


def load():
    pts = []
    with open(IN_CSV) as f:
        for r in csv.DictReader(f):
            if r.get("status") != "ok":
                continue
            # AR is always surrogate (bandwidth-bound); A2A is real ns-3
            # (credit/topology-dependent). Include real-A2A points; surrogate-
            # fallback A2A (ring@576 timeout) excluded from honest fronts.
            if r.get("a2a_status") != "real":
                continue
            try:
                pts.append({
                    "model": r["model"], "N": int(r["N"]), "family": r["family"],
                    "spec_id": r["spec_id"], "oe": r["oe"], "vc_buffer": r["vc_buffer"],
                    "vc_credits": int(r["vc_credits"]) if r.get("vc_credits") else 0,
                    "batch": int(r["batch"]),
                    "cost": float(r["cost_usd"]),
                    "tgs": float(r["tgs_tok_s"]),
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
    return f"{len(front)} pts; {xk}:[{xs[0]:.3g}..{xs[-1]:.3g}] {yk}:[{ys[0]:.3g}..{ys[-1]:.3g}]"


def main():
    pts = load()
    if not pts:
        print("No real-ns3 points found in", IN_CSV); return 1
    print(f"Loaded {len(pts)} real-ns3 points")
    scales = sorted(set(p["N"] for p in pts))
    figs = [("cost", "min", "tgs", "max"),
            ("cost", "min", "inter", "min"),
            ("inter", "min", "tgs", "max")]
    rows_out = []
    nondeg = True
    for N in scales:
        sp = [p for p in pts if p["N"] == N]
        print(f"\n=== N={N} ({len(sp)} pts) ===")
        membership = {}
        for (xk, xd, yk, yd) in figs:
            front = pareto2d(sp, xk, xd, yk, yd)
            label = f"{xk}-vs-{yk}"
            print(f"  {label:22} {front_summary(front, xk, yk)}")
            membership[label] = set((p["family"], p["vc_buffer"], p["batch"]) for p in front)
            for p in front:
                rows_out.append({"N": N, "figure": label,
                                 "family": p["family"], "oe": p["oe"],
                                 "vc_buffer": p["vc_buffer"],
                                 "vc_credits": p["vc_credits"],
                                 "batch": p["batch"], "spec_id": p["spec_id"],
                                 "cost": p["cost"], "tgs": p["tgs"],
                                 "interactivity": p["inter"]})
            if len(front) < 3:
                nondeg = False
                print(f"    !! degenerate (<3 pts)")
        # non-redundancy: distinct membership across the 3 figures
        labels = list(membership.keys())
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                ov = membership[labels[i]] & membership[labels[j]]
                if len(ov) == len(membership[labels[i]]) and len(membership[labels[i]]) > 0:
                    print(f"    !! redundant: {labels[i]} == {labels[j]}")

    os.makedirs(OUT_DIR, exist_ok=True)
    out = f"{OUT_DIR}/scale_oe_pareto_fronts.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["N", "figure", "family", "oe",
                                          "vc_buffer", "vc_credits",
                                          "batch", "spec_id", "cost", "tgs",
                                          "interactivity"])
        w.writeheader()
        for r in rows_out:
            w.writerow(r)
    print(f"\nWrote {len(rows_out)} front points -> {out}")
    print(f"Non-degenerate (>=3 pts/fig): {nondeg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
