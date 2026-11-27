#!/usr/bin/env python3
"""DSE Phase D4b: Per-topology bias correction + log-scale conformal epsilon.

The white-box surrogate has systematic per-topology bias at 128-GPU (extrapolated
from 8-GPU B4 calibration). This script:
  1. Computes per-topology median correction factor = median(actual / predicted)
  2. Applies the correction to all surrogate predictions
  3. Computes conformal epsilon using log2-scale residuals (more appropriate for
     latency data spanning orders of magnitude)

Input:  ns3_config_latencies.csv (actual)
        surrogate_enumeration.csv (predicted)
Output: d4b_corrected_epsilon.json
        d4b_corrected_comparison.csv
        d4b_topology_corrections.json
"""
import csv, json, math, os, random, statistics
from collections import defaultdict, Counter

ACTUAL_CSV = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/ns3_config_latencies.csv"
SURROGATE_CSV = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/surrogate_enumeration.csv"
OUT_JSON = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/d4b_corrected_epsilon.json"
OUT_CSV = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/d4b_corrected_comparison.csv"
OUT_CORR = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/d4b_topology_corrections.json"

SEED = 42
TRAIN_FRAC = 0.80


def main():
    # Load actual
    actual = {}
    actual_topo = {}
    for row in csv.DictReader(open(ACTUAL_CSV)):
        if row["feasible"] == "True" and row["total_latency_us"]:
            actual[row["config_id"]] = float(row["total_latency_us"])
    # Load surrogate
    predicted = {}
    pred_topo = {}
    for row in csv.DictReader(open(SURROGATE_CSV)):
        predicted[row["config_id"]] = float(row["latency_us"])
        pred_topo[row["config_id"]] = row["topology"]

    # Compute per-topology correction factor
    ratios_by_topo = defaultdict(list)
    for cid in actual:
        if cid in predicted and actual[cid] > 0:
            ratio = actual[cid] / predicted[cid]
            ratios_by_topo[pred_topo[cid]].append(ratio)

    corrections = {}
    print("Per-topology correction factors (actual/predicted):")
    for topo, ratios in sorted(ratios_by_topo.items()):
        med = statistics.median(ratios)
        corrections[topo] = med
        print(f"  {topo:18s}: median={med:.4f}  (n={len(ratios)}, min={min(ratios):.4f}, max={max(ratios):.4f})")

    # Apply correction: corrected_pred = pred * correction[topo]
    corrected_pred = {}
    for cid in predicted:
        topo = pred_topo[cid]
        corr = corrections.get(topo, 1.0)
        corrected_pred[cid] = predicted[cid] * corr

    # Compute log2-scale residuals on actual-vs-corrected
    residuals = []
    for cid in actual:
        if cid in corrected_pred:
            a = actual[cid]
            p = corrected_pred[cid]
            if a > 0 and p > 0:
                res = math.log2(p / a)
                residuals.append((cid, res, a, p))

    # 80/20 split
    rng = random.Random(SEED)
    rng.shuffle(residuals)
    n_train = int(len(residuals) * TRAIN_FRAC)
    train = residuals[:n_train]
    held_out = residuals[n_train:]
    print(f"\nSplit: {len(train)} train, {len(held_out)} held-out")

    # Epsilon = 90th percentile of |residual| on held-out
    abs_res = sorted([abs(r[1]) for r in held_out])
    p90 = abs_res[int(0.90 * len(abs_res))] if abs_res else 0
    p50 = abs_res[int(0.50 * len(abs_res))] if abs_res else 0

    # Also compute MAPE on corrected
    mape_held = sum(abs(r[1]) for r in held_out) / max(len(held_out), 1)
    # Convert log2 residual to relative error: |2^res - 1|
    rel_errs = [abs(2**r[1] - 1) for r in held_out]
    mape_held_rel = sum(rel_errs) / max(len(rel_errs), 1)

    print(f"\n=== D4b Corrected Conformal Epsilon (128-GPU) ===")
    print(f"Log2-scale residuals (held-out):")
    print(f"  Median |residual|: {p50:.3f} (factor {2**p50:.2f}x)")
    print(f"  90th pct |residual|: {p90:.3f} (factor {2**p90:.2f}x)")
    print(f"Relative MAPE (held-out): {mape_held_rel*100:.1f}%")
    print(f"Previous epsilon (B4, 8-GPU): 32.1% (log2 factor {math.log2(1.321):.3f})")

    # Write per-config comparison
    fields = ["config_id", "topology", "actual_us", "predicted_raw_us",
              "predicted_corrected_us", "log2_residual", "correction_factor"]
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for cid, res, a, p in residuals:
            topo = pred_topo[cid]
            corr = corrections.get(topo, 1.0)
            w.writerow({
                "config_id": cid,
                "topology": topo,
                "actual_us": round(a, 1),
                "predicted_raw_us": round(predicted[cid], 1),
                "predicted_corrected_us": round(p, 1),
                "log2_residual": round(res, 4),
                "correction_factor": round(corr, 4),
            })

    # Summary
    summary = {
        "n_configs": len(residuals),
        "n_train": len(train),
        "n_held_out": len(held_out),
        "topology_corrections": corrections,
        "log2_median_abs_residual": round(p50, 4),
        "log2_p90_abs_residual": round(p90, 4),
        "log2_p90_factor": round(2**p90, 2),
        "relative_mape_held_out": round(mape_held_rel, 4),
        "previous_epsilon_b4_8gpu": 0.321,
        "previous_log2_factor": round(math.log2(1.321), 4),
        "seed": SEED,
        "note": "Per-topology median correction applied. Epsilon is 90th pct of "
                "|log2(corrected_pred / actual)| on held-out 20%. "
                "A log2 residual of 1.0 = 2x factor = 100% relative error.",
    }
    json.dump(summary, open(OUT_JSON, "w"), indent=2)
    json.dump(corrections, open(OUT_CORR, "w"), indent=2)
    print(f"\nSaved epsilon summary to {OUT_JSON}")
    print(f"Saved per-config comparison to {OUT_CSV}")
    print(f"Saved topology corrections to {OUT_CORR}")


if __name__ == "__main__":
    main()
