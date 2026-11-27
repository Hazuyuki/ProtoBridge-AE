#!/usr/bin/env python3
"""Derive a (model, ctx) sweep CSV from a SOURCE CSV's real-A2A latencies without
re-running ns-3. The D-pool A2A message size = AR_PER_LAYER*batch*hidden*DTYPE/D
-- it has NO ctx dependence, so a (model) sweep at ctx=128k reuses the A2A
latencies from the same model's ctx=1m run (same N/spec/strategy/vc/batch ->
same D -> same spec@D -> same A2A). Only the ctx-dependent analytical terms
(prefill surrogate, KV migration, memory gate) change.

For each source row: recompute run_scale_oe_pdsplit_dse.compute_point(model,
arch, ctx, ...) with the source row's cached a2a_one_us / a2a_status, apply
topo_grammar.topo_feasible, write to out_csv_path(model, ctx).
"""
import csv, os, sys

REPO = "/share_data/zhuyu/ns-3.47"
sys.path.insert(0, f"{REPO}/scripts")

from topo_grammar import parametric_specs, topo_feasible
import run_scale_oe_pdsplit_dse as S4
import run_scale_oe_dse as OE
from scale_placement import compute_physics
from scale_pdsplit_strategies import scale_strategies


def main(model, ctx, a2a_from):
    arch = S4.arch_of(model)
    rows_in = list(csv.DictReader(open(a2a_from)))
    spec_cache = {}

    def get_spec(N, spec_id):
        key = (N, spec_id)
        if key not in spec_cache:
            spec_cache[key] = {s.spec_id: s for s in parametric_specs(N)}
        return spec_cache[key].get(spec_id)

    rows_out = []
    n_topo = n_mem = n_ok = 0
    for r in rows_in:
        N = int(r["N"])
        spec = get_spec(N, r["spec_id"])
        if spec is None:
            rows_out.append(r); continue
        s = scale_strategies(N).get(r["strategy"])
        if s is None:
            rows_out.append(r); continue
        P, D = s["P"], s["D"]
        ok_topo, _ = topo_feasible(spec, P, D, N)
        if not ok_topo:
            r = dict(r); r["status"] = "topo_infeasible"
            r["interactivity_us"] = "0"; r["tgs_tok_s"] = "0"
            n_topo += 1; rows_out.append(r); continue
        a2a_us = float(r["a2a_one_us"]) if r.get("a2a_one_us") else -1.0
        src_st = r.get("a2a_status", "")
        # S4.compute_point treats a2a_D_st=="ok" as a REAL ns-3 latency and
        # reuses the cached value (sets a2a_status="real"). The source CSV
        # stores "real" for converged A2A subsims; translate so the cached
        # latency is REUSED at the derived ctx (A2A message size is
        # AR_PER_LAYER*batch*hidden*DTYPE/D -- ctx-independent, so the same
        # (spec,D,vc,batch) subsim gives the same A2A at 128k as at 1m). Without
        # this, every real row demotes to surrogate-fallback and derive is
        # pointless (just re-derives the surrogate, not the real ns-3 A2A).
        a2a_st = "ok" if src_st == "real" else src_st
        phys = compute_physics(spec, OE.OE_POLICY)
        try:
            row = S4.compute_point(model, arch, ctx, N, spec, phys, r["vc_buffer"],
                                   int(r["batch"]), r["strategy"], a2a_us, a2a_st)
            if row["status"] == "mem_infeasible":
                n_mem += 1
            else:
                n_ok += 1
            rows_out.append(row)
        except Exception as e:
            r = dict(r); r["status"] = f"recompute_err:{e}"; rows_out.append(r)

    out_csv = S4.out_csv_path(model, ctx)
    fields = list(rows_in[0].keys()) if rows_in else []
    seen = set()
    for r in rows_out:
        seen.update(r.keys())
    for k in seen:
        if k not in fields:
            fields.append(k)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows_out:
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"derive {model} {ctx} from {a2a_from}: rows={len(rows_out)} "
          f"ok={n_ok} mem_infeasible={n_mem} topo_infeasible={n_topo} -> {out_csv}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctx", required=True)
    ap.add_argument("--a2a-from", required=True,
                    help="source CSV with real A2A (e.g. ..._qwen3-235b_1m.csv)")
    a = ap.parse_args()
    main(a.model, a.ctx, a.a2a_from)
