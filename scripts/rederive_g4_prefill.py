#!/usr/bin/env python3
"""Re-derive the `interactivity_us` (TTFT) column of the G4 PD-split sweep CSV
with the R-S20 aggregate-bandwidth prefill fix, preserving the REAL-ns3-cached
`d_decode_us` / `tgs_tok_s` / `d_status` / `cost_usd` columns (no ns-3 re-run:
G4 prefill is 100% surrogate-analytical).

The bug (R-S20): G4's prefill used `surrogate_pool_us` whose concurrent branch
serialized size/per_gpu_bw (no /P) and demoted switched->ring at N>8, making
TTFT GROW with P (inverted). Fix: prefill_latency_us = 2*total_AR/agg_bw,
agg_bw=min(P*per_gpu, bisection@P) -> 1/P on bisection fabrics.

Run apply_pool_overflow_tax.py + pool_pareto.py after this to refresh
fig_pool_overflow_* (the pool figure's interactivity = this base + ttft_tax).
"""
import csv, os, sys
REPO = "/share_data/zhuyu/ns-3.47"
sys.path.insert(0, f"{REPO}/scripts")
import run_pdsplit_longctx_sweep as G4
from topo_grammar import enumerate_128gpu_specs

CSV = f"{REPO}/configs/results/pdsplit_longctx/pdsplit_longctx_sweep.csv"

_spec_map = {s.spec_id: s for s in enumerate_128gpu_specs(128)}
_arch_cache = {}


def arch_of(model):
    if model not in _arch_cache:
        _arch_cache[model] = G4.load_arch(model)
    return _arch_cache[model]


def main():
    rows = list(csv.DictReader(open(CSV)))
    fields = list(rows[0].keys()) if rows else []
    n_fix = 0
    for r in rows:
        if r.get("status") != "ok":
            continue
        model = r["model"]
        strat = r["strategy"]
        spec = _spec_map.get(r["spec_id"])
        if strat not in G4.STRATEGIES or spec is None:
            continue
        try:
            arch = arch_of(model)
            ctx = r["context"]
            batch = int(r["batch"])
            strat = r["strategy"]
            tp_p = G4.STRATEGIES[strat]["tp_p"]
            # Mirror compute_point: use the trace's workload_phases if the
            # trace file exists, else the closed-form reconstruction.
            p_trace = G4.trace_path(model, ctx, batch, strat, "P")
            p_phases = G4.phases_of(p_trace)
            if p_phases is None:
                p_phases = G4._reconstruct_prefill_phases(arch, ctx, batch, G4.STRATEGIES[strat])
            P_one = G4.prefill_latency_us(spec, p_phases, tp_p, arch, ctx, batch, G4.STRATEGIES[strat])
            p_prefill = P_one * arch["layers"]
            kv_us = float(r["kv_us"]) if r.get("kv_us") else 0.0
            r["p_prefill_us"] = f"{p_prefill:.1f}"
            r["interactivity_us"] = f"{p_prefill + kv_us:.1f}"
            n_fix += 1
        except Exception as e:
            # leave the row's interactivity as-is on error; do not corrupt.
            continue
    tmp = CSV + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    os.replace(tmp, CSV)
    print(f"rederive_g4_prefill: fixed interactivity on {n_fix}/{len(rows)} ok rows -> {CSV}")


if __name__ == "__main__":
    main()
