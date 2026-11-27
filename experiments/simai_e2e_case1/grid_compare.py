#!/usr/bin/env python3
"""Grid comparison: our surrogate vs SimAI-Analytical over batch x TP.

Uses the real SimAI sweep results (ds_sweep_simai.json) and computes our
surrogate's per-op latency at the same (batch, TP, bytes) points, then the
end-to-end metrics with the identical serving evaluator.
"""
import sys, json
sys.path.insert(0, "/share_data/zhuyu/ns-3.47/scripts")
from run_case1_h200_surrogate import Case1Spec
from prefill_bulk_model import load_profile, predict_collective_us
from topo_grammar import enumerate_128gpu_specs

HIDDEN, LAYERS, CHUNK = 7168, 61, 8192
PREFILL_TOKENS, DECODE_TOKENS, GPUS = 1_048_576, 1024, 128
N_PF_AR = LAYERS * (PREFILL_TOKENS // CHUNK)   # 7808
N_DC_AR = LAYERS * (DECODE_TOKENS - 1)         # 62403

profile = load_profile()
specs = {s.spec_id: Case1Spec(s) for s in enumerate_128gpu_specs()}
base_map = {tp: specs["topo002"].rebuild_at(tp) for tp in (8, 16, 32)}

simai = json.load(open(
    "/share_data/zhuyu/ns-3.47/experiments/simai_e2e_case1/ds_sweep_simai.json"))

def replicas_for(tp):
    return GPUS // tp

# Paper D1 row components (batch 8, tp16): used to anchor the evaluator's
# non-comm terms (compute/memory pipeline), scaled by batch for other points.
# Anchors from parquet row (pcp16/dcp16):
ANCH_BATCH = 8
non_pf = 2_596_875_096.0 - 1_404_701.0    # prefill non-comm (us), batch 8
non_dc = 19_278_570.0 - 9_209_035.0       # decode non-comm (us), batch 8
pf_comm_anchor, dc_comm_anchor = 1_404_701.0, 9_209_035.0

rows = []
for r in simai:
    tp, batch = r["tp"], r["batch"]
    pf_bytes, dc_bytes = r["pf_ar_bytes"], r["dc_ar_bytes"]
    base = base_map[tp]
    ours_pf = predict_collective_us(base, pf_bytes, tp, profile, "allreduce")
    ours_dc = predict_collective_us(base, dc_bytes, tp, profile, "allreduce")
    s_pf, s_dc = r["simai_pf_us"], r["simai_dc_us"]

    # scale non-comm terms by batch (roofline compute/memory scale ~linearly
    # in batch; comm terms fully replaced by per-op models below)
    b_scale = batch / ANCH_BATCH
    non_pf_b = non_pf * b_scale
    non_dc_b = non_dc * b_scale
    # paper comm at anchor already includes pcp-allgather terms; at other
    # batches scale them too, then ADD TP-AR traffic per both models
    pf_others = pf_comm_anchor * b_scale
    dc_others = dc_comm_anchor * b_scale

    def e2e(ar_pf_total, ar_dc_total):
        pf = non_pf_b + pf_others + ar_pf_total
        dd = non_dc_b + dc_others + ar_dc_total
        tpot = dd / (DECODE_TOKENS - 1)
        inter = 1e6 / tpot
        R = replicas_for(tp)
        lam = R * batch / ((pf + dd) / 1e6)
        tgs = lam * (PREFILL_TOKENS + DECODE_TOKENS) / GPUS
        return dict(ttft_s=pf / 1e6, tpot_ms=tpot / 1e3,
                    inter=inter, tgs=tgs)

    ours = e2e(ours_pf * N_PF_AR, ours_dc * N_DC_AR)
    sim = e2e(s_pf * N_PF_AR, s_dc * N_DC_AR)
    rows.append(dict(
        tp=tp, batch=batch,
        pf_gb=pf_bytes / 1e9, dc_kb=dc_bytes / 1e3,
        ours_pf_us=round(ours_pf, 1), simai_pf_us=s_pf,
        ours_dc_us=round(ours_dc, 2), simai_dc_us=s_dc,
        pf_ratio=round(ours_pf / s_pf, 3) if s_pf else None,
        dc_ratio=round(ours_dc / s_dc, 3) if s_dc else None,
        ours_tgs=round(ours["tgs"], 2), simai_tgs=round(sim["tgs"], 2),
        tgs_ratio=round(ours["tgs"] / sim["tgs"], 3),
        ours_ttft_s=round(ours["ttft_s"], 2), simai_ttft_s=round(sim["ttft_s"], 2),
        ttft_ratio=round(ours["ttft_s"] / sim["ttft_s"], 3),
        ours_tpot_ms=round(ours["tpot_ms"], 3), simai_tpot_ms=round(sim["tpot_ms"], 3),
        tpot_ratio=round(ours["tpot_ms"] / sim["tpot_ms"], 3),
        ours_inter=round(ours["inter"], 2), simai_inter=round(sim["inter"], 2),
    ))

with open("/share_data/zhuyu/ns-3.47/experiments/simai_e2e_case1/ds_grid_compare.json", "w") as f:
    json.dump(rows, f, indent=1)

print(f"{'tp':>3}{'batch':>6} | {'pf AR':>7} {'ours':>9} {'SimAI':>9} {'x':>6} | "
      f"{'dc AR':>7} {'ours':>7} {'SimAI':>6} {'x':>6} | {'TGS o/s':>14} {'x':>6} | {'TTFT o/s':>14} {'x':>6}")
for r in rows:
    print(f"{r['tp']:>3}{r['batch']:>6} | {r['pf_gb']:7.3f} {r['ours_pf_us']:9.1f} "
          f"{r['simai_pf_us']:9.1f} {r['pf_ratio']:6.3f} | {r['dc_kb']:7.1f} "
          f"{r['ours_dc_us']:7.2f} {r['simai_dc_us']:6.1f} {r['dc_ratio']:6.3f} | "
          f"{r['ours_tgs']:7.2f}/{r['simai_tgs']:7.2f} {r['tgs_ratio']:6.3f} | "
          f"{r['ours_ttft_s']:7.2f}/{r['simai_ttft_s']:7.2f} {r['ttft_ratio']:6.3f}")

# summary stats
import statistics as st
tgs_r = [r["tgs_ratio"] for r in rows]
ttft_r = [r["ttft_ratio"] for r in rows]
print(f"\nTGS ratio ours/SimAI: mean {st.mean(tgs_r):.3f}, range "
      f"[{min(tgs_r):.3f}, {max(tgs_r):.3f}]")
print(f"TTFT ratio ours/SimAI: mean {st.mean(ttft_r):.3f}, range "
      f"[{min(ttft_r):.3f}, {max(ttft_r):.3f}]")
