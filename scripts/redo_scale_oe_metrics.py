#!/usr/bin/env python3
"""Re-derive the scale-OE pdsplit sweep metrics under the PHYSICAL switch-
constraint gates (topo_feasible + the NVLS-domain gate in algo_selector).

Why a post-processor (not a runner re-run): the only ns-3 subsim in a point is
the D-pool A2A, whose result is already cached in the CSV (a2a_one_us /
a2a_status). P-prefill and decode-AR are ANALYTICAL (surrogate), so changing
the surrogate's NVLS routing and adding the fabric/port-budget gate only
changes the analytical metrics -- no new ns-3 subsims needed. (Also sidesteps
the runner's resume label-mismatch bug, R-S12.)

For each row: re-derive the at-N TopoSpec from (N, spec_id), recompute the
point via run_scale_oe_pdsplit_dse.compute_point (now using the gated surrogate
+ the memory gate already inside compute_point), then additionally apply
topo_grammar.topo_feasible(spec, P, D, N) to kill impossible fabrics. Rewrite
the CSV in place (backup .pretopo).
"""
import csv, os, sys, shutil

REPO = "/share_data/zhuyu/ns-3.47"
sys.path.insert(0, f"{REPO}/scripts")

from topo_grammar import parametric_specs, topo_feasible
import run_pdsplit_longctx_sweep as G4
import run_scale_oe_pdsplit_dse as S4
import run_scale_oe_dse as OE
from scale_placement import compute_physics
from scale_pdsplit_strategies import scale_strategies

CSV = f"{REPO}/configs/results/scale_oe_dse/scale_oe_pdsplit_sweep.csv"
BAK = CSV + ".pretopo"


def main(model="glm-5.2", ctx="1m"):
    shutil.copyfile(CSV, BAK)
    arch = S4.arch_of(model)
    rows_in = list(csv.DictReader(open(CSV)))

    # spec_id -> TopoSpec per N (at-N specs, the cluster topology).
    spec_cache = {}
    def get_spec(N, spec_id):
        key = (N, spec_id)
        if key not in spec_cache:
            d = {s.spec_id: s for s in parametric_specs(N)}
            spec_cache[key] = d
        return spec_cache[key].get(spec_id)

    out_fields = None
    n_topo_kill = n_mem_kill = n_ok = n_recompute = 0
    rows_out = []
    for r in rows_in:
        N = int(r["N"])
        spec = get_spec(N, r["spec_id"])
        if spec is None:                    # spec not in current grammar -> keep as-is
            rows_out.append(r); continue
        s = scale_strategies(N).get(r["strategy"])
        if s is None:
            rows_out.append(r); continue
        P, D = s["P"], s["D"]
        # physical fabric/port-budget gate
        ok_topo, why = topo_feasible(spec, P, D, N)
        if not ok_topo:
            r["status"] = "topo_infeasible"
            r["interactivity_us"] = "0"; r["tgs_tok_s"] = "0"
            r["mem_needs_gb"] = r.get("mem_needs_gb", "")
            n_topo_kill += 1
            rows_out.append(r); continue
        # recompute analytical metrics via the gated surrogate (memory gate is
        # applied INSIDE compute_point, so mem-infeasible rows get zeroed too).
        a2a_us = float(r["a2a_one_us"]) if r.get("a2a_one_us") else -1.0
        a2a_st = "ok" if r.get("a2a_status") == "real" else r.get("a2a_status", "")
        phys = compute_physics(spec, OE.OE_POLICY)
        try:
            row = S4.compute_point(model, arch, ctx, N, spec, phys, r["vc_buffer"],
                                   int(r["batch"]), r["strategy"], a2a_us, a2a_st)
            n_recompute += 1
            if row["status"] == "mem_infeasible":
                n_mem_kill += 1
            else:
                n_ok += 1
            rows_out.append(row)
            if out_fields is None:
                out_fields = list(row.keys())
        except Exception as e:
            r["status"] = f"recompute_err:{e}"
            rows_out.append(r)

    if out_fields is None:
        out_fields = list(rows_in[0].keys())
    # union of fields seen
    seen = set()
    for r in rows_out:
        seen.update(r.keys())
    for k in rows_in[0].keys():
        if k not in out_fields:
            out_fields = out_fields + [k]
    # ensure mem_needs_gb present
    if "mem_needs_gb" not in out_fields:
        out_fields.append("mem_needs_gb")

    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_fields)
        w.writeheader()
        for r in rows_out:
            w.writerow({k: r.get(k, "") for k in out_fields})
    print(f"rows={len(rows_out)} recomputed={n_recompute} topo_infeasible={n_topo_kill} "
          f"mem_infeasible={n_mem_kill} ok={n_ok} backup={BAK}")


if __name__ == "__main__":
    main()
