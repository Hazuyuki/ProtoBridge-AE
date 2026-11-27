#!/usr/bin/env python3
"""DSE epsilon-Pareto filtering: retain non-dominated configs + 5% random dominated.

A config is epsilon-dominated by another if the other is better by >epsilon in
ALL objectives (goodput higher, cost lower). Configs NOT epsilon-dominated by
any other are the epsilon-Pareto set.

Also retain 5% of dominated configs, sampled uniformly at random with ex-ante
probability 0.05 for every dominated config (per the DSE plan v10 Issue 2).

Input:  doc/paper/experiments/exp4_dse/surrogate_enumeration.csv (137,760 rows)
Output: doc/paper/experiments/exp4_dse/retained_configs.csv (~12,100 rows)
        doc/paper/experiments/exp4_dse/pruned_configs.csv (~125,660 rows)

Epsilon (goodput) = 32.1% (from B4 conformal calibration, 90th pct of held-out error)
Epsilon (cost)    = 10%  (from DSE plan)
"""
import csv, json, math, os, random, sys

IN_CSV = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/surrogate_enumeration.csv"
OUT_RETAINED = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/retained_configs.csv"
OUT_PRUNED = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/pruned_configs.csv"
OUT_SUMMARY = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/epsilon_pareto_summary.json"

EPSILON_GOODPUT = 0.321  # 32.1% from B4
EPSILON_COST = 0.10      # 10% from plan
RANDOM_DOMINATED_FRAC = 0.05  # 5%
SEED = 42


def load_configs():
    rows = list(csv.DictReader(open(IN_CSV)))
    configs = []
    for r in rows:
        configs.append({
            "config_id": r["config_id"],
            "topology": r["topology"],
            "link_tech": r["link_tech"],
            "vc_buf_kb": int(r["vc_buf_kb"]),
            "llr_buf_mb": int(r["llr_buf_mb"]),
            "rel_policy": r["rel_policy"],
            "pd_pct": int(r["pd_pct"]),
            "ber_intra_node": float(r["ber_intra_node"]),
            "ber_intra_rack": float(r["ber_intra_rack"]),
            "ber_inter_rack": float(r["ber_inter_rack"]),
            "latency_us": float(r["latency_us"]),
            "goodput": float(r["goodput_tok_s"]),
            "cost": float(r["cost_usd"]),
        })
    return configs


def epsilon_dominates(a, b, eps_g, eps_c):
    """Return True if config a epsilon-dominates config b.

    a epsilon-dominates b if:
      a.goodput * (1 + eps_g) >= b.goodput  (a is better by >= epsilon in goodput)
      a.cost * (1 - eps_c) <= b.cost        (a is better by >= epsilon in cost)
    and at least one is strictly better (no equal configs dominate each other).
    """
    # Goodput: higher is better. a dominates if a.goodput * (1+eps) > b.goodput
    # Cost: lower is better. a dominates if a.cost * (1-eps) < b.cost
    g_better = a["goodput"] * (1 + eps_g) >= b["goodput"]
    c_better = a["cost"] * (1 - eps_c) <= b["cost"]
    g_strict = a["goodput"] * (1 + eps_g) > b["goodput"]
    c_strict = a["cost"] * (1 - eps_c) < b["cost"]
    return g_better and c_better and (g_strict or c_strict)


def find_pareto_set(configs, eps_g, eps_c):
    """Find the epsilon-Pareto set: configs not epsilon-dominated by any other.

    A config c is epsilon-dominated if there exists another config a such that:
      a.goodput > c.goodput * (1 + eps_g)  (a is better by >epsilon in goodput)
      a.cost < c.cost * (1 - eps_c)        (a is better by >epsilon in cost)

    Algorithm: sort by goodput descending, compute prefix min of cost.
    For each config c, binary-search the threshold index where goodput drops
    below c.goodput * (1+eps_g). The prefix min up to that threshold gives the
    best cost among configs that could dominate c on goodput.
    """
    sorted_configs = sorted(configs, key=lambda c: -c["goodput"])
    n = len(sorted_configs)

    # Prefix min of cost: prefix_min[i] = min(cost[0..i])
    prefix_min = [0.0] * n
    prefix_min[0] = sorted_configs[0]["cost"]
    for i in range(1, n):
        prefix_min[i] = min(prefix_min[i - 1], sorted_configs[i]["cost"])

    pareto = []
    for i, c in enumerate(sorted_configs):
        threshold_goodput = c["goodput"] * (1 + eps_g)
        # Binary search for the largest index j where sorted_configs[j].goodput > threshold
        lo, hi = 0, i - 1
        j = -1
        while lo <= hi:
            mid = (lo + hi) // 2
            if sorted_configs[mid]["goodput"] > threshold_goodput:
                j = mid
                lo = mid + 1
            else:
                hi = mid - 1

        if j >= 0:
            if prefix_min[j] < c["cost"] * (1 - eps_c):
                continue  # c is epsilon-dominated

        pareto.append(c)

    return pareto


def main():
    configs = load_configs()
    print(f"Loaded {len(configs):,} configs from surrogate enumeration")
    print(f"Epsilon (goodput): {EPSILON_GOODPUT*100:.1f}%")
    print(f"Epsilon (cost):    {EPSILON_COST*100:.1f}%")

    # Find epsilon-Pareto set
    pareto = find_pareto_set(configs, EPSILON_GOODPUT, EPSILON_COST)
    pareto_ids = {c["config_id"] for c in pareto}
    dominated = [c for c in configs if c["config_id"] not in pareto_ids]
    print(f"\nEpsilon-Pareto set: {len(pareto):,} configs")
    print(f"Dominated pool:     {len(dominated):,} configs")

    # Sample 5% of dominated configs uniformly at random
    rng = random.Random(SEED)
    n_sample = int(RANDOM_DOMINATED_FRAC * len(dominated))
    sampled_dominated = rng.sample(dominated, n_sample)
    print(f"Random dominated sample (5%): {n_sample:,} configs")

    # Retained = Pareto + sampled dominated
    retained = pareto + sampled_dominated
    retained_ids = {c["config_id"] for c in retained}
    pruned = [c for c in configs if c["config_id"] not in retained_ids]
    print(f"\nRetained (Pareto + 5% random dom): {len(retained):,} configs")
    print(f"Pruned:                            {len(pruned):,} configs")

    # Write retained
    fields = list(configs[0].keys())
    with open(OUT_RETAINED, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for c in retained:
            w.writerow(c)
    with open(OUT_PRUNED, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for c in pruned:
            w.writerow(c)

    # Summary
    summary = {
        "total_configs": len(configs),
        "epsilon_goodput": EPSILON_GOODPUT,
        "epsilon_cost": EPSILON_COST,
        "pareto_count": len(pareto),
        "dominated_count": len(dominated),
        "random_dominated_sampled": n_sample,
        "random_dominated_frac": RANDOM_DOMINATED_FRAC,
        "retained_count": len(retained),
        "pruned_count": len(pruned),
        "seed": SEED,
        "note": "Ex-ante pi_i^Stage1: pareto=1, dominated=0.05 (all dominated configs)",
    }
    with open(OUT_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved retained to {OUT_RETAINED}")
    print(f"Saved pruned to   {OUT_PRUNED}")
    print(f"Saved summary to  {OUT_SUMMARY}")

    # Topology breakdown of retained
    from collections import Counter
    topo_counts = Counter(c["topology"] for c in retained)
    print(f"\nRetained by topology:")
    for t, n in sorted(topo_counts.items()):
        print(f"  {t:18s}: {n:5,}")


if __name__ == "__main__":
    main()
