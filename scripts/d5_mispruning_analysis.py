#!/usr/bin/env python3
"""DSE Phase D5: Mispruning analysis + final Pareto re-filter.

Compares the Stage-1 epsilon-Pareto retained set (using surrogate predictions)
against the ACTUAL ns-3 latencies from Stage-3. Identifies:
  1. Mispruned configs: configs that were PRUNED in Stage 1 but would be on the
     actual Pareto frontier given ns-3 latency.
  2. Misretained configs: configs that were RETAINED in Stage 1 but are actually
     dominated given ns-3 latency.
  3. Re-filters the Pareto set using the D4 recalibrated epsilon.

Input:  ns3_config_latencies.csv (actual latencies)
        surrogate_enumeration.csv (surrogate predictions + cost)
        retained_configs.csv (Stage-1 retained set)
        pruned_configs.csv (Stage-1 pruned set)
        d4_conformal_epsilon.json (new epsilon)
Output: d5_mispruning_report.json
        d5_actual_pareto.csv (re-filtered Pareto set)
"""
import csv, json, math, os, sys
from collections import Counter

ACTUAL_CSV = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/ns3_config_latencies.csv"
SURROGATE_CSV = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/surrogate_enumeration.csv"
RETAINED_CSV = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/retained_configs.csv"
PRUNED_CSV = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/pruned_configs.csv"
EPSILON_JSON = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/d4_conformal_epsilon.json"
OUT_JSON = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/d5_mispruning_report.json"
OUT_PARETO = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/d5_actual_pareto.csv"

BATCH = 16
TOKENS_PER_ITER = 128
COMPUTE_TIME_US = 50000


def goodput_from_latency(latency_us):
    """Compute goodput from latency (tokens/sec)."""
    total = latency_us + COMPUTE_TIME_US
    return BATCH * TOKENS_PER_ITER / (total / 1e6)


def main():
    # Load new epsilon
    if os.path.exists(EPSILON_JSON):
        eps_data = json.load(open(EPSILON_JSON))
        eps_g = eps_data.get("weighted_p90_epsilon", 0.321)
        print(f"Using D4 epsilon (goodput): {eps_g*100:.1f}%")
    else:
        eps_g = 0.321
        print(f"D4 epsilon not found, using B4 default: {eps_g*100:.1f}%")
    eps_c = 0.10

    # Load actual latencies
    actual = {}
    for row in csv.DictReader(open(ACTUAL_CSV)):
        if row["feasible"] == "True" and row["total_latency_us"]:
            actual[row["config_id"]] = float(row["total_latency_us"])
    print(f"Loaded {len(actual)} actual latencies")

    # Load surrogate predictions (all 137,760 configs)
    surrogate = {}
    for row in csv.DictReader(open(SURROGATE_CSV)):
        surrogate[row["config_id"]] = {
            "latency": float(row["latency_us"]),
            "goodput": float(row["goodput_tok_s"]),
            "cost": float(row["cost_usd"]),
            "topology": row["topology"],
        }
    print(f"Loaded {len(surrogate)} surrogate predictions")

    # Load retained + pruned
    retained_ids = set()
    for row in csv.DictReader(open(RETAINED_CSV)):
        retained_ids.add(row["config_id"])
    pruned_ids = set()
    for row in csv.DictReader(open(PRUNED_CSV)):
        pruned_ids.add(row["config_id"])
    print(f"Stage-1 retained: {len(retained_ids)}, pruned: {len(pruned_ids)}")

    # Build actual goodput for configs with ns-3 data
    actual_configs = []
    for cid, lat in actual.items():
        if cid in surrogate:
            actual_configs.append({
                "config_id": cid,
                "actual_latency": lat,
                "actual_goodput": goodput_from_latency(lat),
                "cost": surrogate[cid]["cost"],
                "topology": surrogate[cid]["topology"],
                "surrogate_latency": surrogate[cid]["latency"],
                "surrogate_goodput": surrogate[cid]["goodput"],
                "was_retained": cid in retained_ids,
            })
    print(f"\nConfigs with both actual & surrogate: {len(actual_configs)}")

    # Find actual Pareto frontier (using ns-3 latencies)
    # Sort by cost ascending, find frontier where goodput increases
    sorted_actual = sorted(actual_configs, key=lambda c: (c["cost"], -c["actual_goodput"]))
    frontier = []
    max_gp = 0
    for c in sorted_actual:
        if c["actual_goodput"] > max_gp:
            frontier.append(c)
            max_gp = c["actual_goodput"]
    print(f"Actual Pareto frontier (ns-3): {len(frontier)} points")

    # Epsilon-Pareto on actual data
    sorted_by_gp = sorted(actual_configs, key=lambda c: -c["actual_goodput"])
    n = len(sorted_by_gp)
    prefix_min = [0.0] * n
    prefix_min[0] = sorted_by_gp[0]["cost"]
    for i in range(1, n):
        prefix_min[i] = min(prefix_min[i-1], sorted_by_gp[i]["cost"])
    actual_pareto = []
    for i, c in enumerate(sorted_by_gp):
        threshold_gp = c["actual_goodput"] * (1 + eps_g)
        lo, hi = 0, i - 1
        j = -1
        while lo <= hi:
            mid = (lo + hi) // 2
            if sorted_by_gp[mid]["actual_goodput"] > threshold_gp:
                j = mid
                lo = mid + 1
            else:
                hi = mid - 1
        if j >= 0 and prefix_min[j] < c["cost"] * (1 - eps_c):
            continue
        actual_pareto.append(c)
    print(f"Actual epsilon-Pareto (eps_g={eps_g*100:.1f}%): {len(actual_pareto)} configs")

    # Mispruning analysis
    actual_pareto_ids = {c["config_id"] for c in actual_pareto}
    mispruned = [c for c in actual_pareto if not c["was_retained"]]
    misretained = [c for c in actual_configs if c["was_retained"] and c["config_id"] not in actual_pareto_ids]
    print(f"\n=== Mispruning Analysis ===")
    print(f"Mispruned (pruned in Stage 1, on actual Pareto): {len(mispruned)}")
    print(f"Misretained (retained in Stage 1, not on actual Pareto): {len(misretained)}")

    # Topology breakdown of mispruned
    topo_mispruned = Counter(c["topology"] for c in mispruned)
    topo_actual_pareto = Counter(c["topology"] for c in actual_pareto)
    print(f"\nActual Pareto by topology:")
    for t, n in sorted(topo_actual_pareto.items()):
        mp = topo_mispruned.get(t, 0)
        print(f"  {t:18s}: {n:3d} total, {mp:3d} mispruned")

    # Latency error distribution
    errors = []
    for c in actual_configs:
        if c["actual_latency"] > 0 and c["actual_latency"] < 3.5e9:
            err = abs(c["surrogate_latency"] - c["actual_latency"]) / max(c["actual_latency"], 0.001)
            errors.append((c["config_id"], err, c["actual_latency"], c["surrogate_latency"]))
    errors.sort(key=lambda x: -x[1])
    print(f"\nTop 5 overestimated (surrogate >> actual):")
    for cid, err, act, pred in errors[:5]:
        print(f"  {cid[:55]:55s} actual={act:.0f}µs pred={pred:.0f}µs err={err*100:.0f}%")
    print(f"\nTop 5 underestimated (surrogate << actual):")
    for cid, err, act, pred in errors[-5:]:
        print(f"  {cid[:55]:55s} actual={act:.0f}µs pred={pred:.0f}µs err={err*100:.0f}%")

    # Write actual Pareto
    fields = ["config_id", "topology", "actual_latency_us", "actual_goodput_tok_s",
              "cost_usd", "surrogate_latency_us", "surrogate_goodput_tok_s",
              "was_retained_stage1"]
    with open(OUT_PARETO, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for c in actual_pareto:
            w.writerow({
                "config_id": c["config_id"],
                "topology": c["topology"],
                "actual_latency_us": round(c["actual_latency"], 1),
                "actual_goodput_tok_s": round(c["actual_goodput"], 2),
                "cost_usd": round(c["cost"], 0),
                "surrogate_latency_us": round(c["surrogate_latency"], 1),
                "surrogate_goodput_tok_s": round(c["surrogate_goodput"], 2),
                "was_retained_stage1": c["was_retained"],
            })

    # Write summary
    summary = {
        "epsilon_goodput": eps_g,
        "epsilon_cost": eps_c,
        "n_configs_with_actual": len(actual_configs),
        "n_actual_pareto": len(actual_pareto),
        "n_mispruned": len(mispruned),
        "n_misretained": len(misretained),
        "mispruning_rate": len(mispruned) / max(len(actual_pareto), 1),
        "topology_breakdown_actual_pareto": dict(topo_actual_pareto),
        "topology_breakdown_mispruned": dict(topo_mispruned),
        "note": "Mispruned = pruned in Stage 1 but on actual Pareto. "
                "Misretained = retained in Stage 1 but not on actual Pareto.",
    }
    json.dump(summary, open(OUT_JSON, "w"), indent=2)
    print(f"\nSaved mispruning report to {OUT_JSON}")
    print(f"Saved actual Pareto ({len(actual_pareto)} configs) to {OUT_PARETO}")


if __name__ == "__main__":
    main()
