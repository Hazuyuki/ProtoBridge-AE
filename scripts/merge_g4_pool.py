#!/usr/bin/env python3
"""Merge the former G4 pdsplit-longctx sweep (40608 pts) as the FULL no-pool
baseline onto the pool-DSE TCO basis, and concatenate the pool sweep's pooled
rows.

Why: the pool-DSE restricted the no-pool grid to 2 topos / 6 strats / 2 batches
(1584 pts, ~4% of G4) AND the former G4 used network-fabric capex as cost
while the pool-DSE uses full TCO. This merge lifts every G4 point to the same
TCO basis (no ns-3 re-run -- p_prefill/d_decode/kv_us/interactivity/tgs are
already in the G4 CSV; only the cost is recomputed via tco_cluster_usd) so the
pool points are judged against the TRUE former frontier, not a reduced slice.

Output: configs/results/pool_dse/pool_dse_sweep_full.csv
  = 40608 no-pool (full G4, TCO-recomputed) + 4752 pooled (pool sweep).
"""
from pathlib import Path
import csv, os, sys

REPO = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, f"{REPO}/scripts")
from topo_grammar import enumerate_128gpu_specs
import pool_params as PP

G4_CSV = f"{REPO}/configs/results/pdsplit_longctx/pdsplit_longctx_sweep.csv"
POOL_CSV = f"{REPO}/configs/results/pool_dse/pool_dse_sweep.csv"
OUT_CSV = f"{REPO}/configs/results/pool_dse/pool_dse_sweep_full.csv"

FIELDNAMES = ["model", "spec_id", "family", "link_tech", "context", "batch",
              "strategy", "P", "D", "replicas", "pool_tier", "pool_nodes",
              "pool_content", "pool_fanout", "p_prefill_us", "expert_pool_us",
              "kv_us", "kv_status", "d_decode_us", "interactivity_us",
              "tgs_tok_s", "tco_usd", "cost_capex", "status"]


def main():
    specs = {s.spec_id: s for s in enumerate_128gpu_specs(128) if s.feasible}
    tco_cache = {}
    def tco_for(sid):
        if sid not in tco_cache:
            s = specs[sid]; c = s.to_cost()
            tco_cache[sid] = PP.tco_cluster_usd(s.N, s.switch_count, 0, "none",
                                               c["link_cost"], years=4)
        return tco_cache[sid]

    rows = []
    # ---- 40608 G4 points as no-pool, TCO-recomputed ----
    n_g4 = 0
    for r in csv.DictReader(open(G4_CSV)):
        if r.get("status") != "ok":
            continue
        sid = r["spec_id"]
        if sid not in specs:
            continue
        tco = tco_for(sid)
        rows.append({
            "model": r["model"], "spec_id": sid, "family": r["family"],
            "link_tech": r["link_tech"], "context": r["context"],
            "batch": r["batch"], "strategy": r["strategy"],
            "P": r["P"], "D": r["D"], "replicas": r["replicas"],
            "pool_tier": "none", "pool_nodes": "0", "pool_content": "none",
            "pool_fanout": "sidecar",
            "p_prefill_us": r["p_prefill_us"], "expert_pool_us": "0",
            "kv_us": r["kv_us"], "kv_status": "g4-analytical",
            "d_decode_us": r["d_decode_us"],
            "interactivity_us": r["interactivity_us"],
            "tgs_tok_s": r["tgs_tok_s"],
            "tco_usd": round(tco["tco_usd"], 1),
            "cost_capex": round(tco["capex_total"], 1), "status": "ok",
        })
        n_g4 += 1

    # ---- 4752 pooled rows from the pool sweep (tier != none) ----
    n_pool = 0
    for r in csv.DictReader(open(POOL_CSV)):
        if r.get("pool_tier") == "none":
            continue  # already covered by the full G4 grid above
        rows.append({k: r.get(k, "") for k in FIELDNAMES})
        n_pool += 1

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[merge] {n_g4} no-pool (full G4, TCO-recomputed) + {n_pool} pooled "
          f"= {len(rows)} rows -> {OUT_CSV}")


if __name__ == "__main__":
    main()
