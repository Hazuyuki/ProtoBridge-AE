#!/usr/bin/env python3
"""G3.5: enumerate the topology × algorithm × message-size search space.

For each feasible TopoSpec (scripts/topo_grammar.py) × admissible algorithm ×
representative message size, predict (latency, goodput, cost) with the G3.4
topology-aware surrogate (scripts/dse_topo_surrogate.py) and emit a CSV row.

Reliability is fixed at best-case defaults (fec_llr_retry, vc=1024KB,
llr=256MB, pd=0, ber=1e-15) — the existing 137,760-config space already
covers the reliability axis; this search isolates the (topology, algorithm,
size) axis the user asked for.

Algorithms per spec (admissibility):
  - ring, tree, auto: always
  - nvls, sharp: only when spec.supports_nvls (single-NVSwitch `switched`)
  - fullmesh: only when spec.family == "fullmesh" (physical all-to-all)

Message sizes: 4KB (latency-bound), 1MB (mixed), 256MB (bandwidth-bound).

Output: doc/paper/experiments/exp4_dse/topo_search_enumeration.csv
"""
import csv, json, os, sys, time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from topo_grammar import enumerate_128gpu_specs
from algo_selector import select_algorithm, step_count
import dse_topo_surrogate as sur

REPO = "/share_data/zhuyu/ns-3.47"
OUT_CSV = f"{REPO}/doc/paper/experiments/exp4_dse/topo_search_enumeration.csv"
FIT_JSON = f"{REPO}/configs/results/parallelism_e2e128/topo_surrogate_fit.json"

# Surrogate group per family (must match dse_topo_surrogate.GROUPS fit keys).
FAMILY_GROUP = {
    "ring": "direct", "fullmesh": "direct", "hypercube": "direct",
    "3d_torus": "direct", "mesh2d": "direct", "2dfullmesh": "direct",
    "switched": "switched", "nvl72": "switched", "multiplane": "switched",
    "leafspine": "switched", "3levelhier": "switched",
    "dragonflyplus": "switched", "2dfullmeshclos": "switched",
    "fattree": "fat_tree",
}

MSG_SIZES = [("4KB", 4 * 1024), ("1MB", 1 << 20), ("256MB", 256 * 1024 * 1024)]

# Goodput model (consistent with dse_surrogate_enumerate.py).
BATCH = 16
TOKENS_PER_ITER = 128
COMPUTE_TIME_US = 50000.0  # 50ms compute per iter (Llama-70B decode, batch=16)


def load_fit():
    """Load the G3.4 fitted sw_ring / sw_flat per group."""
    j = json.load(open(FIT_JSON))
    sw_ring = {g: j["fit_ring"][g]["sw_ring_us"] for g in j["fit_ring"]}
    sw_flat = {g: j["fit_flat"].get(g, sw_ring.get(g, 0.0)) for g in j["fit_flat"]}
    # Fall back any missing group to its sw_ring as a flat overhead.
    for g in sur.GROUPS:
        sw_flat.setdefault(g, sw_ring.get(g, 0.0))
    return sw_ring, sw_flat


def admissible_algos(spec):
    out = ["ring", "tree", "auto"]
    if spec.supports_nvls:
        out += ["nvls", "sharp"]
    if spec.family == "fullmesh":
        out += ["fullmesh"]
    return out


def resolve_algo(spec, algo, size_bytes):
    """The concrete algorithm that actually runs for this (spec, algo, size)."""
    if algo == "auto":
        return select_algorithm(spec, size_bytes, spec.N, "allreduce")
    return algo


def main():
    specs = [s for s in enumerate_128gpu_specs(128) if s.feasible]
    print(f"Feasible TopoSpecs: {len(specs)}")
    sw_ring, sw_flat = load_fit()
    print(f"Loaded G3.4 fit: sw_ring={ {k: round(v,3) for k,v in sw_ring.items()} }")
    print(f"                sw_flat={ {k: round(v,3) for k,v in sw_flat.items()} }")

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    fields = [
        "config_id", "spec_id", "family", "topology", "link_tech",
        "algorithm", "resolved_algo", "msg_size", "msg_bytes",
        "hop_count", "bw_eff_gbps", "step_count", "switch_count",
        "latency_us", "goodput_tok_s", "cost_usd",
    ]
    t0 = time.time()
    n = 0
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for spec in specs:
            g = FAMILY_GROUP.get(spec.family, "switched")
            sw_r = sw_ring.get(g, 0.0)
            sw_f = sw_flat.get(g, 0.0)
            cost = spec.to_cost()["total"]
            for algo in admissible_algos(spec):
                for size_label, size_bytes in MSG_SIZES:
                    concrete = resolve_algo(spec, algo, size_bytes)
                    lat = sur.collective_latency_us(
                        spec, concrete, size_bytes, spec.N, sur.FORCE_PROTO,
                        sw_r, sw_f)
                    total = lat + COMPUTE_TIME_US
                    gp = BATCH * TOKENS_PER_ITER / (total / 1e6)
                    gp = max(gp, 0.01)
                    cid = f"{spec.spec_id}_{algo}_{size_label}"
                    w.writerow({
                        "config_id": cid, "spec_id": spec.spec_id,
                        "family": spec.family, "topology": spec.ns3_topology,
                        "link_tech": spec.link_tech, "algorithm": algo,
                        "resolved_algo": concrete, "msg_size": size_label,
                        "msg_bytes": size_bytes, "hop_count": spec.hop_count,
                        "bw_eff_gbps": round(spec.bw_eff_gbps, 1),
                        "step_count": step_count(concrete, spec.N),
                        "switch_count": spec.switch_count,
                        "latency_us": round(lat, 2),
                        "goodput_tok_s": round(gp, 2),
                        "cost_usd": round(cost, 0),
                    })
                    n += 1
    print(f"\nEnumerated {n} (spec×algo×size) rows in {time.time()-t0:.1f}s")
    print(f"Saved {OUT_CSV}")

    # Quick distribution
    from collections import Counter
    rows = list(csv.DictReader(open(OUT_CSV)))
    print(f"\nBy algorithm: {dict(Counter(r['algorithm'] for r in rows))}")
    print(f"By resolved:  {dict(Counter(r['resolved_algo'] for r in rows))}")
    lats = [float(r["latency_us"]) for r in rows]
    print(f"Latency (us): min={min(lats):.1f} max={max(lats):.1f}")


if __name__ == "__main__":
    main()
