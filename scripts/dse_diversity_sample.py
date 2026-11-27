#!/usr/bin/env python3
"""DSE Stage 2: Stratified diversity sampling from retained set → 500 configs.

Per the DSE plan:
  - 150 boundary configs (within +/-10% of epsilon-Pareto boundary, stratified by topology)
  - 200 k-medoid-stratified random (uniform within each cluster)
  - 100 random dominated (from pruned/dominated pool)
  - 50 cost-stratified (extreme cost tertiles)
  = 500 configs

Positivity-preserving design: every retained config has positive inclusion
probability pi_i^Stage2 = 1 - prod_s (1 - f_s) over all strata it belongs to.

Input:  retained_configs.csv (27,316 rows)
        pruned_configs.csv (110,444 rows)
Output: sampled_500_configs.csv
        sampling_weights.json (per-config pi_i^Stage2)
"""
import csv, json, math, os, random, sys
from collections import defaultdict, Counter

IN_RETAINED = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/retained_configs.csv"
IN_PRUNED = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/pruned_configs.csv"
OUT_SAMPLED = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/sampled_500_configs.csv"
OUT_WEIGHTS = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/sampling_weights.json"

SEED = 42
N_BOUNDARY = 150
N_KMEDOID = 200
N_RANDOM_DOM = 100
N_COST = 50
TOTAL_TARGET = N_BOUNDARY + N_KMEDOID + N_RANDOM_DOM + N_COST  # 500

EPSILON_GOODPUT = 0.321
EPSILON_COST = 0.10


def load_csv(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        r["vc_buf_kb"] = int(r["vc_buf_kb"])
        r["llr_buf_mb"] = int(r["llr_buf_mb"])
        r["pd_pct"] = int(r["pd_pct"])
        r["ber_intra_node"] = float(r["ber_intra_node"])
        r["ber_intra_rack"] = float(r["ber_intra_rack"])
        r["ber_inter_rack"] = float(r["ber_inter_rack"])
        r["latency_us"] = float(r["latency_us"])
        r["goodput"] = float(r["goodput"]) if "goodput" in r else float(r["goodput_tok_s"])
        r["cost"] = float(r["cost"]) if "cost" in r else float(r["cost_usd"])
    return rows


def find_pareto_frontier(retained):
    """Return the set of (cost, goodput) points on the Pareto frontier."""
    # Sort by cost ascending; the frontier is where goodput increases as cost increases
    sorted_c = sorted(retained, key=lambda c: (c["cost"], -c["goodput"]))
    frontier = []
    max_gp = 0
    for c in sorted_c:
        if c["goodput"] > max_gp:
            frontier.append((c["cost"], c["goodput"]))
            max_gp = c["goodput"]
    return frontier


def is_near_boundary(config, frontier, eps_g=0.10, eps_c=0.10):
    """Check if config is within +/-10% of the Pareto boundary in both objectives."""
    cost, gp = config["cost"], config["goodput"]
    for fc, fg in frontier:
        # Config is near boundary if its cost is within 10% of a frontier cost
        # AND its goodput is within 10% of that frontier point's goodput
        if abs(cost - fc) / max(fc, 1) <= eps_c and abs(gp - fg) / max(fg, 0.01) <= eps_g:
            return True
    return False


def kmedoid_cluster(configs, k, rng):
    """Simple k-medoid clustering using feature vectors.

    Features: [log2(goodput), log2(cost), topology_one_hot, link_tech_one_hot]
    Uses k-medoid++ initialization and 10 iterations of Lloyd's algorithm.
    """
    if len(configs) <= k:
        return list(range(len(configs))), [configs]

    # Build feature vectors
    topos = sorted({c["topology"] for c in configs})
    techs = sorted({c["link_tech"] for c in configs})
    topo_idx = {t: i for i, t in enumerate(topos)}
    tech_idx = {t: i for i, t in enumerate(techs)}

    def feat(c):
        f = [0.0] * (len(topos) + len(techs) + 2)
        f[topo_idx[c["topology"]]] = 1.0
        f[tech_idx[c["link_tech"]] + len(topos)] = 1.0
        f[-2] = math.log2(max(c["goodput"], 0.01))
        f[-1] = math.log2(max(c["cost"], 1.0))
        return f

    feats = [feat(c) for c in configs]

    def dist(a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    # K-medoid++ init
    medoids = [rng.randrange(len(configs))]
    for _ in range(k - 1):
        dists = []
        for i in range(len(configs)):
            d = min(dist(feats[i], feats[m]) for m in medoids)
            dists.append(d ** 2)
        total = sum(dists)
        if total == 0:
            medoids.append(rng.randrange(len(configs)))
        else:
            r = rng.random() * total
            cum = 0
            for i, d in enumerate(dists):
                cum += d
                if cum >= r:
                    medoids.append(i)
                    break

    # Lloyd iterations
    for _ in range(10):
        clusters = defaultdict(list)
        for i, f in enumerate(feats):
            best_m = min(medoids, key=lambda m: dist(f, feats[m]))
            clusters[best_m].append(i)
        # Update medoids: pick the point in each cluster with min total distance
        new_medoids = []
        for m in medoids:
            if m not in clusters:
                new_medoids.append(m)
                continue
            members = clusters[m]
            best = min(members, key=lambda i: sum(dist(feats[i], feats[j]) for j in members))
            new_medoids.append(best)
        if set(new_medoids) == set(medoids):
            break
        medoids = new_medoids

    # Final clusters
    clusters = defaultdict(list)
    for i, f in enumerate(feats):
        best_m = min(medoids, key=lambda m: dist(f, feats[m]))
        clusters[best_m].append(i)
    return medoids, list(clusters.values())


def main():
    rng = random.Random(SEED)
    retained = load_csv(IN_RETAINED)
    pruned = load_csv(IN_PRUNED)
    print(f"Loaded {len(retained):,} retained, {len(pruned):,} pruned configs")

    # Find the Pareto frontier (unique (cost, goodput) points)
    frontier = find_pareto_frontier(retained)
    print(f"Pareto frontier: {len(frontier)} unique (cost, goodput) points")

    # --- Stratum 1: Boundary configs (150), stratified by topology ---
    boundary_pool = [c for c in retained if is_near_boundary(c, frontier)]
    # Stratify by topology
    boundary_by_topo = defaultdict(list)
    for c in boundary_pool:
        boundary_by_topo[c["topology"]].append(c)
    print(f"\nBoundary pool: {len(boundary_pool):,} configs near frontier")
    n_topos = len(boundary_by_topo)
    per_topo = max(1, N_BOUNDARY // n_topos) if n_topos > 0 else 0
    sampled_boundary = []
    for topo, pool in boundary_by_topo.items():
        n = min(per_topo, len(pool))
        sampled_boundary.extend(rng.sample(pool, n))
    # If under 150, top up from remaining boundary pool
    if len(sampled_boundary) < N_BOUNDARY:
        remaining = [c for c in boundary_pool if c not in sampled_boundary]
        extra = min(N_BOUNDARY - len(sampled_boundary), len(remaining))
        sampled_boundary.extend(rng.sample(remaining, extra))
    print(f"  Sampled {len(sampled_boundary)} boundary configs across {n_topos} topologies")

    # --- Stratum 2: K-medoid-stratified random (200) ---
    # Cluster all retained configs into k=40 clusters, sample 5 per cluster
    n_clusters = 40
    medoids, clusters = kmedoid_cluster(retained, n_clusters, rng)
    print(f"\nK-medoid: {n_clusters} clusters")
    sampled_kmedoid = []
    for cluster_indices in clusters:
        if not cluster_indices:
            continue
        # Sample 5 per cluster (200/40 = 5)
        n = min(5, len(cluster_indices))
        sampled_indices = rng.sample(cluster_indices, n)
        sampled_kmedoid.extend(retained[i] for i in sampled_indices)
    print(f"  Sampled {len(sampled_kmedoid)} k-medoid configs from {n_clusters} clusters")

    # --- Stratum 3: Random dominated (100) from pruned pool ---
    # Pruned pool is the dominated configs (not in retained)
    # Use pruned configs that are NOT random-dominated-sampled (already in retained)
    # Actually pruned = configs NOT in retained (neither Pareto nor random-dom)
    sampled_random_dom = rng.sample(pruned, min(N_RANDOM_DOM, len(pruned)))
    print(f"\n  Sampled {len(sampled_random_dom)} random dominated configs from pruned pool")

    # --- Stratum 4: Cost-stratified (50), extreme cost tertiles ---
    costs = sorted([c["cost"] for c in retained])
    t1 = costs[len(costs) // 3]
    t2 = costs[2 * len(costs) // 3]
    low_cost = [c for c in retained if c["cost"] <= t1]
    high_cost = [c for c in retained if c["cost"] >= t2]
    n_low = min(25, len(low_cost))
    n_high = min(25, len(high_cost))
    sampled_cost = rng.sample(low_cost, n_low) + rng.sample(high_cost, n_high)
    print(f"  Sampled {len(sampled_cost)} cost-stratified configs (low={n_low}, high={n_high})")

    # --- Combine and deduplicate ---
    all_sampled = sampled_boundary + sampled_kmedoid + sampled_random_dom + sampled_cost
    seen_ids = set()
    final_sampled = []
    for c in all_sampled:
        if c["config_id"] not in seen_ids:
            seen_ids.add(c["config_id"])
            final_sampled.append(c)
    print(f"\nTotal sampled (pre-dedup): {len(all_sampled)}")
    print(f"Total sampled (post-dedup): {len(final_sampled)}")
    if len(final_sampled) < TOTAL_TARGET:
        # Top up from retained (uniform)
        remaining = [c for c in retained if c["config_id"] not in seen_ids]
        extra = min(TOTAL_TARGET - len(final_sampled), len(remaining))
        final_sampled.extend(rng.sample(remaining, extra))
        print(f"  Topped up {extra} from uniform retained")

    print(f"Final sample: {len(final_sampled)} configs")

    # --- Compute sampling weights (pi_i^Stage2) ---
    # For each retained config, pi_i = 1 - prod(1 - f_s) over strata it belongs to
    # f_boundary = 150 / |boundary_pool|
    # f_kmedoid (per cluster k) = n_k / |cluster_k|
    # f_random_dom (for pruned) = 100 / |pruned|
    # f_cost (per tertile) = 25 / |tertile|
    f_boundary = N_BOUNDARY / max(len(boundary_pool), 1)
    cluster_fracs = {}
    for ci, cluster_indices in enumerate(clusters):
        if cluster_indices:
            cluster_fracs[ci] = 5 / len(cluster_indices)
    f_random_dom = N_RANDOM_DOM / max(len(pruned), 1)
    f_cost_low = 25 / max(len(low_cost), 1)
    f_cost_high = 25 / max(len(high_cost), 1)

    # Compute pi_i for each retained config
    weights = {}
    for i, c in enumerate(retained):
        p = 1.0
        if c in boundary_pool:
            p *= (1 - f_boundary)
        # Find which cluster this config belongs to
        for ci, cluster_indices in enumerate(clusters):
            if i in cluster_indices:
                p *= (1 - cluster_fracs.get(ci, 0))
                break
        if c in low_cost:
            p *= (1 - f_cost_low)
        if c in high_cost:
            p *= (1 - f_cost_high)
        pi_i = 1 - p
        weights[c["config_id"]] = max(pi_i, 1e-6)

    # For pruned configs in random-dom sample
    for c in sampled_random_dom:
        if c["config_id"] not in weights:
            weights[c["config_id"]] = f_random_dom

    # Write sampled configs
    fields = list(final_sampled[0].keys())
    with open(OUT_SAMPLED, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for c in final_sampled:
            w.writerow(c)

    # Write weights summary
    weight_summary = {
        "n_sampled": len(final_sampled),
        "n_boundary": len(sampled_boundary),
        "n_kmedoid": len(sampled_kmedoid),
        "n_random_dominated": len(sampled_random_dom),
        "n_cost_stratified": len(sampled_cost),
        "f_boundary": f_boundary,
        "f_random_dominated": f_random_dom,
        "f_cost_low": f_cost_low,
        "f_cost_high": f_cost_high,
        "n_clusters": n_clusters,
        "n_retained": len(retained),
        "n_pruned": len(pruned),
        "seed": SEED,
        "note": "pi_i^Stage2 = 1 - prod(1 - f_s) over strata config belongs to. "
                "Every retained config has pi_i > 0 (positivity preserved).",
    }
    with open(OUT_WEIGHTS, "w") as f:
        json.dump(weight_summary, f, indent=2)

    print(f"\nSaved sampled to {OUT_SAMPLED}")
    print(f"Saved weights to {OUT_WEIGHTS}")

    # Topology breakdown
    topo_counts = Counter(c["topology"] for c in final_sampled)
    print(f"\nSampled by topology:")
    for t, n in sorted(topo_counts.items()):
        print(f"  {t:18s}: {n:4d}")


if __name__ == "__main__":
    main()
