#!/usr/bin/env python3
"""Apply the D-pool KV-memory feasibility gate to an existing scale-OE pdsplit
sweep CSV IN PLACE (all raw metrics are already present per row; this only
re-derives the feasibility flag and zeroes infeasible rows).

Mirrors run_scale_oe_pdsplit_dse.compute_point's gate: a core/non-core PD-split
strategy's decode pool must hold its share of weights + the persistent KV cache
(batch concurrent decodes of ctx tokens). Infeasible rows get status=
mem_infeasible and zeroed interactivity_us / tgs_tok_s so they drop out of the
Pareto front (load() keeps only status==ok). Cost (capex) is left intact.

Restores the same column order as the runner's emit, appending mem_needs_gb.
"""
import csv, os, sys, shutil

REPO = "/share_data/zhuyu/ns-3.47"
sys.path.insert(0, f"{REPO}/scripts")
from pdsplit_strategies import memory_feasible
import run_pdsplit_longctx_sweep as G4

CSV = f"{REPO}/configs/results/scale_oe_dse/scale_oe_pdsplit_sweep.csv"
BAK = CSV + ".pregate"

CONTEXTS = G4.CONTEXTS   # {"128k":..., "1m":...}


def main():
    shutil.copyfile(CSV, BAK)
    rows = list(csv.DictReader(open(CSV)))
    fields = list(rows[0].keys())
    if "mem_needs_gb" not in fields:
        fields = fields[:-1] + ["mem_needs_gb", "status"] if fields[-1] == "status" \
                 else fields + ["mem_needs_gb"]
    # ensure mem_needs_gb placed before status (match runner emit order)
    if "mem_needs_gb" not in fields:
        fields.append("mem_needs_gb")

    n_inf = 0
    n_ok = 0
    for r in rows:
        model = r.get("model", "glm-5.2")
        ctx = r.get("context", "1m")
        ctx_len = CONTEXTS.get(ctx, CONTEXTS.get("1m"))
        try:
            P = int(r["P"]); D = int(r["D"]); tp_p = int(r["tp_p"]); tp_d = int(r["tp_d"])
            batch = int(r["batch"])
        except (KeyError, ValueError):
            r["mem_needs_gb"] = ""
            continue
        ok, needs_gb, _cap = memory_feasible(P, D, model, ctx_len, batch, tp_p, tp_d)
        r["mem_needs_gb"] = round(needs_gb, 1)
        if not ok:
            r["status"] = "mem_infeasible"
            r["interactivity_us"] = "0"
            r["tgs_tok_s"] = "0"
            n_inf += 1
        else:
            if r.get("status") != "mem_infeasible":
                n_ok += 1 if r.get("status") == "ok" else 0

    # canonical field order: runner's emit order + mem_needs_gb before status
    runner_fields = ["model", "N", "family", "spec_id", "oe", "vc_buffer",
                     "vc_buf_bytes", "vc_credits", "context", "batch", "strategy",
                     "P", "D", "tp_p", "tp_d", "ep", "pp", "replicas",
                     "ar_one_us", "p_prefill_us", "kv_us", "a2a_one_us", "a2a_status",
                     "p_status", "d_decode_us", "interactivity_us", "tgs_tok_s",
                     "cost_usd", "switch_cost", "link_cost", "voq_buf_cost",
                     "mem_needs_gb", "status"]
    out_fields = [f for f in runner_fields if f in fields] + \
                 [f for f in fields if f not in runner_fields]

    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in out_fields})
    print(f"rows={len(rows)} mem_infeasible={n_inf} ok_kept={n_ok} backup={BAK}")


if __name__ == "__main__":
    main()
