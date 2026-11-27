#!/usr/bin/env python3
"""G3.4: topology-aware surrogate for collective latency.

Decomposes the previously-overfit per-group `t_step` constant into physical
terms so the model generalizes to NEW (topology, algorithm, message size)
combinations in the G3.5 search without needing a per-topology fit.

Model (per collective):
  ring (pipelined):
    latency = startup + step_count * (hop*LINK_LAT + chunk/(bw_eff*proto_eff) + sw_ring)
    step_count = 2*(N-1); chunk = size/N
  tree / nvls / sharp / fullmesh (concurrent broadcast/reduce):
    latency = startup + hop*LINK_LAT + size/(bw_eff*proto_eff) + sw_flat
    The critical path is O(1) switch traversals, NOT step_count sequential
    hops — ns-3 tree completes small-msg ARs in ~1us comm after startup, far
    below step_count*hop, so a sequential model overestimates ~14x. sw_flat is
    a per-collective (not per-step) overhead.
  proto_eff: LL 0.5, LL128 0.9375, SIMPLE 1.0.

Only sw_ring (per-step, ring) and sw_flat (per-collective, tree/nvls) are
re-fit (per {direct, switched, fat_tree} group, median of per-point implied
residual); hop_count, bw_eff, step_count are COMPUTED from the TopoSpec /
algorithm. Kept the old dse_parallelism.py per-group t_step model as an A/B
fallback.

Calibration: 18 existing 128-GPU e2e points (algo=ring) -> sw_ring; 7 auto
re-run points (small ARs -> tree) -> sw_flat.
Validation: re-run with --algorithm=auto and confirm the model predicts the
auto regime (small ARs -> tree, ~10x faster than ring).

Usage:
  python3 dse_topo_surrogate.py              # fit + MAPE + A/B vs old model
  python3 dse_topo_surrogate.py --validate   # also validate vs auto re-runs
"""
from pathlib import Path
import argparse, csv, json, os, sys
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import importlib.util as _ilu

# Reuse the old model + trace loader + e2e loader.
_spec = _ilu.spec_from_file_location("_par", os.path.join(_HERE, "dse_parallelism.py"))
_par = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_par)

from topo_grammar import enumerate_128gpu_specs, TopoSpec
from algo_selector import step_count, select_algorithm

REPO = str(Path(__file__).resolve().parents[1])
E2E_CSV = f"{REPO}/configs/results/parallelism_e2e128/e2e_summary.csv"
OUT_JSON = f"{REPO}/configs/results/parallelism_e2e128/topo_surrogate_fit.json"

LINK_LATENCY_NS = 400          # --latency=400
LINK_LATENCY_US = LINK_LATENCY_NS / 1000.0
PROTO_EFF = {"LL": 0.5, "LL128": 0.9375, "SIMPLE": 1.0}
PROTO_STARTUP_US = {"LL": 15.0, "LL128": 15.0, "SIMPLE": 65.0}
# The runners force protocol LL128 (--forceProtocol=1).
FORCE_PROTO = "LL128"

# e2e topology name -> (grammar family, link_tech). The e2e sweep used H200
# presets: switched-class fabrics = xccl_optical (600 GB/s NVLink); hypercube =
# direct_electrical (100 GB/s).
E2E_TOPO_TO_SPEC = {
    "hypercube":     ("hypercube",     "direct_electrical"),
    "hier_2level":   ("leafspine",     "xccl_optical"),
    "hier_3level":   ("3levelhier",    "xccl_optical"),
    "leaf_spine":    ("leafspine",     "xccl_optical"),
    "dragonfly_plus":("dragonflyplus", "xccl_optical"),
    "fat_tree_k8":   ("fattree",       "xccl_optical"),
    "multi_plane":   ("multiplane",    "xccl_optical"),
}
# Surrogate group (for sw_overhead fit): direct vs switched vs fat_tree.
E2E_TOPO_GROUP = {
    "hypercube": "direct", "hier_2level": "switched", "hier_3level": "switched",
    "leaf_spine": "switched", "dragonfly_plus": "switched", "multi_plane": "switched",
    "fat_tree_k8": "fat_tree",
}
GROUPS = ["direct", "switched", "fat_tree"]


def _spec_for_e2e_topo(topo):
    """Return the matching feasible TopoSpec for an e2e topology name."""
    fam, lt = E2E_TOPO_TO_SPEC[topo]
    for s in enumerate_128gpu_specs(128):
        if s.feasible and s.family == fam and s.link_tech == lt:
            return s
    return None


def chunk_per_step(algo, size, N):
    if algo == "ring":
        return size / N
    if algo == "tree":
        return size / 2          # halves each tree level (approx)
    return size                  # nvls / sharp / fullmesh


def per_step_latency_us(spec, chunk_bytes, proto, sw_overhead_us):
    hop = spec.hop_count
    bw_GBs = spec.bw_eff_gbps if spec.bw_eff_gbps > 0 else 1.0
    proto_eff = PROTO_EFF[proto]
    ser_us = chunk_bytes / (bw_GBs * 1000.0 * proto_eff)
    return hop * LINK_LATENCY_US + ser_us + sw_overhead_us


def collective_latency_us(spec, algo, size_bytes, N, proto, sw_ring_us,
                          sw_flat_us=0.0):
    """Per-collective latency.

    Ring is pipelined: step_count sequential steps, each carrying chunk=size/N.
    Tree / nvls / sharp / fullmesh are concurrent broadcast/reduce: the critical
    path is O(1) switch traversals, so model as startup + full-size serialization
    + a flat per-collective overhead (sw_flat). (The ns-3 tree injector completes
    small-message ARs in ~1us of comm after startup — far below step_count*hop,
    confirming concurrency; a sequential 14-step model overestimates ~14x.)
    """
    startup = PROTO_STARTUP_US[proto]
    bw_GBs = spec.bw_eff_gbps if spec.bw_eff_gbps > 0 else 1.0
    proto_eff = PROTO_EFF[proto]
    if algo == "ring":
        sc = step_count("ring", N)
        chunk = chunk_per_step("ring", size_bytes, N)
        ser_us = chunk / (bw_GBs * 1000.0 * proto_eff)
        return startup + sc * (spec.hop_count * LINK_LATENCY_US + ser_us + sw_ring_us)
    # tree / nvls / sharp / fullmesh: concurrent broadcast.
    ser_us = size_bytes / (bw_GBs * 1000.0 * proto_eff)
    return startup + spec.hop_count * LINK_LATENCY_US + ser_us + sw_flat_us


def trace_e2e_us(spec, sizes, compute_us, algo_mode, sw_ring_us, sw_flat_us=0.0,
                 N=128):
    """Sum collective latencies + compute over a trace.

    algo_mode: "ring" (force ring, matches the 18-point calibration) or "auto"
    (resolve per-collective via algo_selector — small -> tree, large -> ring,
    nvls on switched).
    """
    proto = FORCE_PROTO
    total = 0.0
    for s in sizes:
        if algo_mode == "auto":
            a = select_algorithm(spec, s, N, "allreduce") if spec is not None else "ring"
        else:
            a = "ring"
        total += collective_latency_us(spec, a, s, N, proto, sw_ring_us, sw_flat_us)
    return total + compute_us


def calibrate():
    """Fit sw_ring per group on the 18 ring-based e2e points (pipelined model).

    Returns (fit_ring, stats, e2e). sw_ring is the per-step residual for the
    RING algorithm; tree/nvls use a flat overhead fit separately.
    """
    e2e = _par.load_e2e()
    stats = {m: _par.load_trace_stats(m) for m in {r[0] for r in e2e}}
    by_group = defaultdict(list)
    for model, topo, sim in e2e:
        g = E2E_TOPO_GROUP.get(topo)
        if g is None:
            continue
        sizes, compute = stats[model]
        spec = _spec_for_e2e_topo(topo)
        by_group[g].append((spec, sizes, compute, sim))

    fit = {}
    for g in GROUPS:
        pts = by_group.get(g, [])
        if not pts:
            continue
        # Implied sw_ring per point: trace_e2e(ring) = C0 + sw*sum(step_count)
        sws = []
        for spec, sizes, compute, sim in pts:
            sum_sc = 0.0
            c0 = 0.0
            for s in sizes:
                sc = step_count("ring", 128)
                chunk = chunk_per_step("ring", s, 128)
                c0 += PROTO_STARTUP_US[FORCE_PROTO] + sc * (
                    spec.hop_count * LINK_LATENCY_US
                    + chunk / (spec.bw_eff_gbps * 1000.0 * PROTO_EFF[FORCE_PROTO]))
                sum_sc += sc
            c0 += compute
            if sum_sc > 0:
                sws.append((sim - c0) / sum_sc)
        sws.sort()
        sw = sws[len(sws) // 2]
        fit[g] = {"sw_ring_us": sw, "n_points": len(pts)}
    return fit, stats, e2e


def calibrate_flat(fit_ring, stats):
    """Fit sw_flat per group for the concurrent (tree/nvls) algorithms, against
    --algorithm=auto re-run points (small ARs -> tree). Returns {group: sw_flat}."""
    auto_csv = f"{REPO}/configs/results/parallelism_e2e128/e2e_auto_validation.csv"
    if not os.path.exists(auto_csv):
        return {}
    by_group = defaultdict(list)
    for r in csv.DictReader(open(auto_csv)):
        if r["status"] != "ok":
            continue
        topo = r["topology"]
        g = E2E_TOPO_GROUP.get(topo)
        if g is None:
            continue
        spec = _spec_for_e2e_topo(topo)
        sizes, compute = stats.get("deepseek-v3", ([], 0.0))
        by_group[g].append((spec, sizes, compute, float(r["sim_time_us"])))
    flat = {}
    for g in GROUPS:
        pts = by_group.get(g, [])
        if not pts:
            continue
        # auto: all small -> tree. trace_e2e(auto) = C0 + sw_flat*n_comm
        sws = []
        for spec, sizes, compute, sim in pts:
            n = 0
            c0 = 0.0
            for s in sizes:
                c0 += PROTO_STARTUP_US[FORCE_PROTO] + spec.hop_count * LINK_LATENCY_US
                n += 1
            c0 += compute
            if n > 0:
                sws.append((sim - c0) / n)
        sws.sort()
        flat[g] = sws[len(sws) // 2]
    return flat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true",
                    help="also validate vs auto re-run e2e points")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    fit, stats, e2e = calibrate()
    flat = calibrate_flat(fit, stats)
    print("=== G3.4 topology-aware surrogate fit ===")
    print("  ring (pipelined, per-step sw_ring):")
    for g in GROUPS:
        if g in fit:
            print(f"    {g:9s} sw_ring={fit[g]['sw_ring_us']:.3f}us/step  "
                  f"n={fit[g]['n_points']}")
    print("  tree/nvls (concurrent, flat sw_flat):")
    for g in GROUPS:
        if g in flat:
            print(f"    {g:9s} sw_flat={flat[g]:.3f}us/collective")
    # Groups without a flat fit fall back to the ring sw_ring as flat overhead.
    flat_default = {g: fit.get(g, {}).get("sw_ring_us", 0.0) for g in GROUPS}

    # --- A: new physical model vs the 18 ring points ---
    print("\n=== A. Physical model vs 18 ring-based e2e points ===")
    rows, errs = [], []
    print(f"{'model':14s} {'topology':16s} {'group':9s} {'actual':>10s} "
          f"{'phys':>10s} {'old':>10s} {'ape%':>6s}")
    old_fit, _, _ = _par.calibrate()  # old per-group t_step model
    for model, topo, sim in sorted(e2e):
        g = E2E_TOPO_GROUP.get(topo, "?")
        sizes, compute = stats[model]
        spec = _spec_for_e2e_topo(topo)
        if g in fit and spec is not None:
            pred = trace_e2e_us(spec, sizes, compute, "ring",
                                fit[g]["sw_ring_us"])
        else:
            pred = float("nan")
        # old model prediction
        if g in old_fit:
            old_pred = _par.predict(sizes, compute, old_fit[g]["t_step_us"],
                                    old_fit[g]["bw_bytes_per_us"])
        else:
            old_pred = float("nan")
        ape = abs(pred - sim) / sim * 100 if pred == pred else float("nan")
        errs.append(ape)
        rows.append({"model": model, "topology": topo, "group": g,
                     "actual_us": sim, "phys_us": round(pred, 1),
                     "old_us": round(old_pred, 1), "ape_pct": round(ape, 2)})
        print(f"{model:14s} {topo:16s} {g:9s} {sim:10.1f} {pred:10.1f} "
              f"{old_pred:10.1f} {ape:6.2f}")
    mape = sum(errs) / len(errs) if errs else float("nan")
    print(f"\nMAPE(physical,ring) = {mape:.2f}%  "
          f"({'PASS' if mape < 15 else 'FAIL'} <15%) over {len(errs)} points")

    out = {"fit_ring": fit, "fit_flat": flat, "mape_ring_pct": round(mape, 2),
           "rows": rows, "link_latency_ns": LINK_LATENCY_NS,
           "force_proto": FORCE_PROTO}

    # --- B: validate vs auto re-runs (small ARs -> tree) ---
    if a.validate:
        print("\n=== B. Validation vs --algorithm=auto re-runs (dsv3) ===")
        auto_csv = f"{REPO}/configs/results/parallelism_e2e128/e2e_auto_validation.csv"
        if os.path.exists(auto_csv):
            vrows, verrs = [], []
            print(f"{'topology':16s} {'actual_auto':>12s} {'phys_auto':>12s} "
                  f"{'phys_ring':>12s} {'ape%':>6s}")
            for r in csv.DictReader(open(auto_csv)):
                if r["status"] != "ok":
                    continue
                topo = r["topology"]
                sim = float(r["sim_time_us"])
                g = E2E_TOPO_GROUP.get(topo, "?")
                sizes, compute = stats.get("deepseek-v3", ([], 0.0))
                spec = _spec_for_e2e_topo(topo)
                if g in fit and spec is not None:
                    swf = flat.get(g, flat_default.get(g, 0.0))
                    pred_auto = trace_e2e_us(spec, sizes, compute, "auto",
                                             fit[g]["sw_ring_us"], swf)
                    pred_ring = trace_e2e_us(spec, sizes, compute, "ring",
                                             fit[g]["sw_ring_us"], swf)
                else:
                    pred_auto = pred_ring = float("nan")
                ape = abs(pred_auto - sim) / sim * 100 if pred_auto == pred_auto else float("nan")
                verrs.append(ape)
                vrows.append({"topology": topo, "actual_auto_us": sim,
                              "phys_auto_us": round(pred_auto, 1),
                              "phys_ring_us": round(pred_ring, 1),
                              "ape_pct": round(ape, 2)})
                print(f"{topo:16s} {sim:12.1f} {pred_auto:12.1f} "
                      f"{pred_ring:12.1f} {ape:6.2f}")
            vmape = sum(verrs) / len(verrs) if verrs else float("nan")
            print(f"\nMAPE(auto) = {vmape:.2f}%  "
                  f"({'PASS' if vmape < 15 else 'FAIL'} <15%) over {len(verrs)} points")
            out["auto_validation"] = {"mape_pct": round(vmape, 2), "rows": vrows}
        else:
            print(f"  {auto_csv} not found — run with --validate after generating it")

    if a.json:
        os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
        json.dump(out, open(OUT_JSON, "w"), indent=2)
        print(f"\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()
