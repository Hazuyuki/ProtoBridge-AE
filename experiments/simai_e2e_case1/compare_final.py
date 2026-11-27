#!/usr/bin/env python3
"""Final Case Study I D1 TP-only e2e comparison (byte-fair, our convention).

Byte convention: our pipeline AR bytes = 2*batch*tokens*hidden*2.
  prefill chunk AR = 1.879 GB -> SimAI 34907 us, ours (per-op at same bytes)
  decode step AR   = 229 KB   -> SimAI 66 us (small-msg table), ours

E2E: identical serving evaluator (our Case I pipeline), swap TP-AR comm only.
Uses the pcp=16/dcp=16 D1 row: prefill_comm 1.4047e6, decode_comm 9.209035e6,
prefill_total 2.596875e9, d_decode 19.278570e6.
"""
import sys
sys.path.insert(0, "/share_data/zhuyu/ns-3.47/scripts")
from run_case1_h200_surrogate import Case1Spec
from prefill_bulk_model import load_profile, predict_collective_us
from serving_roofline import load_model_profile
from topo_grammar import enumerate_128gpu_specs

HIDDEN, LAYERS, TP, REPLICAS = 7168, 61, 16, 8
CHUNK, PREFILL_TOKENS, DECODE_TOKENS, BATCH, GPUS = 8192, 1_048_576, 1024, 8, 128
N_PREFILL_AR = LAYERS * (PREFILL_TOKENS // CHUNK)   # 7808
N_DECODE_AR = LAYERS * (DECODE_TOKENS - 1)          # 62403

profile = load_profile()
model = load_model_profile("deepseek-v3")
for s in enumerate_128gpu_specs():
    if s.spec_id == "topo002":
        base = Case1Spec(s).rebuild_at(TP)

pf_bytes = 2 * BATCH * CHUNK * HIDDEN * 2     # 1.879 GB
dc_bytes = 2 * BATCH * HIDDEN * 2             # 229 KB
ours_pf = predict_collective_us(base, pf_bytes, TP, profile, "allreduce")
ours_dc = predict_collective_us(base, dc_bytes, TP, profile, "allreduce")
simai_pf, simai_dc = 34907.0, 66.0            # measured SimAI runs

# paper D1 row (pcp16/dcp16)
pf_comm, dc_comm = 1_404_701.0, 9_209_035.118
pf_total, d_decode = 2_596_875_096.0, 19_278_570.0
non_pf, non_dc = pf_total - pf_comm, d_decode - dc_comm

# Decompose our comm: at pcp16 prefill bulk-AR = 0 (attention_tp=1), so the
# D1 paper row's prefill comm is entirely pcp-allgather (not TP-AR).
# For TP-only comparison we ADD the TP-AR term to both sides on top of the
# paper row (which omitted it): both pipelines carry the same AR traffic.
def e2e(ar_per_pf, ar_per_dc):
    pf = pf_total + ar_per_pf * N_PREFILL_AR
    dd = d_decode + ar_per_dc * N_DECODE_AR
    tpot = dd / (DECODE_TOKENS - 1)
    inter = 1e6 / tpot
    lam = REPLICAS * BATCH / ((pf + dd) / 1e6)
    tgs = lam * (PREFILL_TOKENS + DECODE_TOKENS) / GPUS
    return dict(ttft_us=pf, d_decode_us=dd, tpot_us=tpot, interactivity=inter, tgs=tgs)

ours = e2e(ours_pf, ours_dc)
simai = e2e(simai_pf, simai_dc)

print("=" * 76)
print("Case Study I D1 TP-only e2e — SimAI-Analytical vs our surrogate")
print("(byte-fair: identical AR bytes 2*batch*tokens*hidden*2 per op,")
print(" identical serving evaluator, identical compute/memory pipeline)")
print("=" * 76)
print(f"\nPer-op TP16 AllReduce:")
print(f"  prefill chunk {pf_bytes/1e9:.3f} GB: ours {ours_pf:9.1f} us | SimAI {simai_pf:9.1f} us | ratio {ours_pf/simai_pf:.3f}x")
print(f"  decode step  {dc_bytes/1e3:.0f} KB : ours {ours_dc:9.2f} us | SimAI {simai_dc:9.1f} us | ratio {ours_dc/simai_dc:.3f}x")
print(f"\nAR counts: {N_PREFILL_AR} prefill, {N_DECODE_AR} decode")
print(f"\nEnd-to-end:")
print(f"{'metric':18s}{'ours':>16s}{'SimAI':>16s}{'ratio':>9s}")
for k in ("ttft_us", "d_decode_us", "tpot_us", "interactivity", "tgs"):
    o, s = ours[k], simai[k]
    print(f"{k:18s}{o:16.5g}{s:16.5g}{o/s:9.3f}")
print(f"\nPaper D1 row (no TP-AR term): TTFT 1.461e9, TPOT 2.557e6, TGS 200.60")
