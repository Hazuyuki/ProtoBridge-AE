#!/usr/bin/env python3
"""Phase F6: analytical parallelism surrogate calibrated to real 128-GPU e2e.

The ns-3 e2e sweep (configs/results/parallelism_e2e128/e2e_summary.csv) shows
that at 128-GPU ring allreduce over LLM prefill comm (small per-collective
payloads), the end-to-end latency is latency-bound: every switched topology
gives the SAME per-collective step time (~355us), independent of the topology
graph or message size. Hypercube (direct-connect, no switch hop) is ~10% faster.

Model:
  e2e(model, link_tech) = sum_i [ t_step[link_tech] + size_i / bw[link_tech] ]
                          + compute_us[model]
where the sum is over the model's per-collective payloads (from the ns-3 trace
config). For these traces the bandwidth term is negligible (messages are small),
so e2e ~= n_collectives * t_step[link_tech] + compute_us.

Calibration: fit (t_step, bw) per link-tech group (switched / fat_tree / direct)
to the 21 real e2e points via least squares, report MAPE (target <15%), and
emit a per-(model, topology) predicted-vs-actual table.

Usage:
  python3 dse_parallelism.py            # calibrate + print table + MAPE
  python3 dse_parallelism.py --json     # also write configs/results/parallelism_e2e128/surrogate_fit.json
"""
from pathlib import Path
import argparse, csv, json, os, sys
from collections import defaultdict

REPO = str(Path(__file__).resolve().parents[1])
E2E_CSV = f"{REPO}/configs/results/parallelism_e2e128/e2e_summary.csv"
CFG_DIR = f"{REPO}/configs/ns3_configs/parallelism_e2e128"
OUT_JSON = f"{REPO}/configs/results/parallelism_e2e128/surrogate_fit.json"

# Link-tech group per topology (matches run_parallelism_e2e128.LINK_TECH).
# switched = xccl_optical (NVLink fabric, 1 switch hop); direct = direct_electrical
# (hypercube, no switch hop); fat_tree is switched but its radix changes the ring
# hop count, so give it its own group.
TOPO_GROUP = {
    "hypercube": "direct",
    "hier_2level": "switched", "hier_3level": "switched",
    "leaf_spine": "switched", "dragonfly_plus": "switched",
    "multi_plane": "switched",
    "fat_tree_k8": "fat_tree",
}
GROUPS = ["switched", "fat_tree", "direct"]


def load_trace_stats(model):
    """Per-collective sizes (bytes) + total compute us for a model's ns-3 config."""
    path = f"{CFG_DIR}/{model}_tp128_prefill_h200_auto_emulator_ns3.json"
    wp = json.load(open(path))["workload_phases"]
    sizes, compute_us = [], 0.0
    for p in wp:
        if p.get("is_compute"):
            compute_us += float(p.get("duration_us", 0))
        else:
            sizes.append(float(p.get("data_size", 0)))
    return sizes, compute_us


def load_e2e():
    """[(model, topology, sim_us)] for ok rows."""
    out = []
    for r in csv.DictReader(open(E2E_CSV)):
        if r["status"] == "ok" and float(r["sim_time_us"]) > 0:
            out.append((r["model"], r["topology"], float(r["sim_time_us"])))
    return out


def predict(sizes, compute_us, t_step, bw):
    """Sum of (t_step + size/bw) over collectives + compute."""
    comm = sum(t_step + s / bw for s in sizes)
    return comm + compute_us


def calibrate():
    """Fit (t_step, bw) per group via per-group closed-form + 1D refinement.

    For each group, collect points (model, sim_us). The model is linear in the
    n_collectives-equivalent: sim = n*t_step + (sum_sizes/bw) + compute. With
    small sizes the bw term is near-degenerate; we 1D-fit t_step holding bw at
    the link's nominal rate, then check bw sensitivity. This is robust (no
    ill-conditioned 2-param fit) and matches the latency-bound regime.
    """
    e2e = load_e2e()
    stats = {m: load_trace_stats(m) for m in {r[0] for r in e2e}}
    # nominal bw (bytes/us) per group: switched/direct/fat_tree all NVLink-class
    # (600 GB/s switched, 100 GB/s direct). 1 GB/s = 1000 bytes/us.
    nominal_bw = {"switched": 600e3, "fat_tree": 600e3, "direct": 100e3}

    by_group = defaultdict(list)  # group -> [(sizes, compute_us, actual)]
    for model, topo, sim in e2e:
        g = TOPO_GROUP.get(topo)
        if g is None:
            continue
        sizes, compute_us = stats[model]
        by_group[g].append((sizes, compute_us, sim))

    fit = {}
    for g in GROUPS:
        pts = by_group.get(g, [])
        if not pts:
            continue
        bw = nominal_bw[g]
        # 1D: minimize sum |n*t + compute + sum/bw - actual| via median of per-point
        # implied t (robust to outliers). t_i = (actual - compute - sum/bw) / n.
        ts = []
        for sizes, compute_us, sim in pts:
            n = len(sizes)
            sum_sizes = sum(sizes)
            t_i = (sim - compute_us - sum_sizes / bw) / max(n, 1)
            ts.append(t_i)
        ts.sort()
        t_step = ts[len(ts) // 2]  # median
        fit[g] = {"t_step_us": t_step, "bw_bytes_per_us": bw, "n_points": len(pts)}
    return fit, stats, e2e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    fit, stats, e2e = calibrate()

    print("=== Phase F6 surrogate fit (per link-tech group) ===")
    for g in GROUPS:
        if g in fit:
            print(f"  {g:10s} t_step={fit[g]['t_step_us']:.2f}us/collective  "
                  f"bw={fit[g]['bw_bytes_per_us']:.0f} B/us  n={fit[g]['n_points']}")
    print()

    rows, errs = [], []
    print(f"{'model':14s} {'topology':16s} {'group':9s} {'actual_us':>12s} "
          f"{'pred_us':>12s} {'ape%':>7s}")
    for model, topo, sim in sorted(e2e):
        g = TOPO_GROUP.get(topo, "?")
        sizes, compute_us = stats[model]
        if g in fit:
            pred = predict(sizes, compute_us, fit[g]["t_step_us"],
                           fit[g]["bw_bytes_per_us"])
        else:
            pred = float("nan")
        ape = abs(pred - sim) / sim * 100 if pred == pred else float("nan")
        errs.append(ape)
        rows.append({"model": model, "topology": topo, "group": g,
                     "actual_us": sim, "pred_us": round(pred, 1),
                     "ape_pct": round(ape, 2)})
        print(f"{model:14s} {topo:16s} {g:9s} {sim:12.1f} {pred:12.1f} {ape:7.2f}")

    mape = sum(errs) / len(errs) if errs else float("nan")
    print(f"\nMAPE = {mape:.2f}%  ({'PASS' if mape < 15 else 'FAIL'} <15% target) "
          f"over {len(errs)} points")

    if a.json:
        os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
        json.dump({"fit": fit, "mape_pct": round(mape, 2),
                   "rows": rows}, open(OUT_JSON, "w"), indent=2)
        print(f"wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
