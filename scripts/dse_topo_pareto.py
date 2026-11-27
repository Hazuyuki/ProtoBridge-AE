#!/usr/bin/env python3
"""G3.5: epsilon-Pareto filtering of the topo×algo×size search.

The 137,760-config DSE prunes on (cost, goodput). That objective is NOT
discriminative for this search: at 128-GPU decode, 50ms compute swamps the
15us–3ms comm latency, so goodput is ~identical (40947 tok/s) across most
configs and epsilon-domination (which needs a goodput gap) prunes nothing.

The discriminative objective for a topology×algorithm comm search is comm
LATENCY, not end-to-end goodput. So we prune on (cost, latency) — both
lower-better — with the same prefix-min algorithm as
dse_epsilon_pareto.find_pareto_set, adapted for lower-better latency. Cost
epsilon 10% (DSE plan); latency epsilon 10%.

Input:  topo_search_enumeration.csv
Output: topo_retained_configs.csv   (epsilon-Pareto set on cost×latency)
        topo_pareto_summary.json
"""
import csv, json, os, sys
from collections import Counter

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import dse_epsilon_pareto as ep

REPO = "/share_data/zhuyu/ns-3.47"
IN_CSV = f"{REPO}/doc/paper/experiments/exp4_dse/topo_search_enumeration.csv"
OUT_RETAINED = f"{REPO}/doc/paper/experiments/exp4_dse/topo_retained_configs.csv"
OUT_SUMMARY = f"{REPO}/doc/paper/experiments/exp4_dse/topo_pareto_summary.json"

EPS_COST = ep.EPSILON_COST     # 10%
EPS_LAT = 0.10                 # 10% latency


def find_pareto_min_min(configs, eps_lat, eps_cost):
    """Epsilon-Pareto for (latency lower-better, cost lower-better).

    a epsilon-dominates c if  a.lat*(1-eps_lat) <= c.lat  AND
    a.cost*(1-eps_cost) <= c.cost, with at least one strict.

    Sort by latency ascending; prefix-min of cost. For each c, find configs
    with lat <= c.lat/(1-eps_lat) (i.e. lat*(1-eps_lat) <= c.lat); if the
    min cost among them is < c.cost*(1-eps_cost), c is dominated.
    """
    s = sorted(configs, key=lambda c: c["latency"])
    n = len(s)
    prefix_min = [0.0] * n
    prefix_min[0] = s[0]["cost"]
    for i in range(1, n):
        prefix_min[i] = min(prefix_min[i - 1], s[i]["cost"])
    pareto = []
    for i, c in enumerate(s):
        thresh = c["latency"] / (1 - eps_lat)  # dominator lat <= thresh
        # binary search largest j<i with s[j].latency <= thresh
        lo, hi, j = 0, i - 1, -1
        while lo <= hi:
            mid = (lo + hi) // 2
            if s[mid]["latency"] <= thresh:
                j = mid
                lo = mid + 1
            else:
                hi = mid - 1
        if j >= 0 and prefix_min[j] < c["cost"] * (1 - eps_cost):
            continue  # dominated
        pareto.append(c)
    return pareto


def main():
    rows = list(csv.DictReader(open(IN_CSV)))
    configs = [{
        "config_id": r["config_id"], "family": r["family"],
        "topology": r["topology"], "link_tech": r["link_tech"],
        "algorithm": r["algorithm"], "resolved_algo": r["resolved_algo"],
        "msg_size": r["msg_size"],
        "latency": float(r["latency_us"]),
        "goodput": float(r["goodput_tok_s"]),
        "cost": float(r["cost_usd"]),
    } for r in rows]
    print(f"Loaded {len(configs)} search points")
    print(f"Epsilon (latency): {EPS_LAT*100:.1f}%   Epsilon (cost): {EPS_COST*100:.1f}%")

    pareto = find_pareto_min_min(configs, EPS_LAT, EPS_COST)
    pareto_ids = {c["config_id"] for c in pareto}
    dominated = [c for c in configs if c["config_id"] not in pareto_ids]
    print(f"Epsilon-Pareto set: {len(pareto)} points")
    print(f"Dominated:          {len(dominated)} points")

    # Write retained = Pareto set (carry the full surrogate row for validation).
    full = {r["config_id"]: r for r in rows}
    fields = list(rows[0].keys())
    with open(OUT_RETAINED, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for c in sorted(pareto, key=lambda c: c["cost"]):
            w.writerow(full[c["config_id"]])

    summary = {
        "total_points": len(configs), "epsilon_latency": EPS_LAT,
        "epsilon_cost": EPS_COST, "pareto_count": len(pareto),
        "dominated_count": len(dominated),
        "pareto_by_family": dict(Counter(c["family"] for c in pareto)),
        "pareto_by_algo": dict(Counter(c["resolved_algo"] for c in pareto)),
        "pareto_by_size": dict(Counter(c["msg_size"] for c in pareto)),
    }
    with open(OUT_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nPareto by family: {summary['pareto_by_family']}")
    print(f"Pareto by algo:   {summary['pareto_by_algo']}")
    print(f"Pareto by size:   {summary['pareto_by_size']}")
    print(f"\nSaved {OUT_RETAINED}")
    print(f"Saved {OUT_SUMMARY}")

    # Top-K candidates: pick K points spread along the cost axis (every config
    # is single-shot allreduce, so validation = ns-3 --collective=allreduce).
    # Sort Pareto by cost, take evenly-spaced K=20 to cover the frontier.
    K = 20
    sp = sorted(pareto, key=lambda c: c["cost"])
    step = max(1, len(sp) // K)
    top = sp[::step][:K]
    print(f"\nTop-{len(top)} (cost-spread Pareto) for validation:")
    print(f"{'config_id':28s} {'family':14s} {'algo':8s} {'size':6s} "
          f"{'lat_us':>8s} {'cost$':>9s}")
    for c in top:
        print(f"{c['config_id']:28s} {c['family']:14s} {c['resolved_algo']:8s} "
              f"{c['msg_size']:6s} {c['latency']:8.1f} {c['cost']:9.0f}")


if __name__ == "__main__":
    main()
