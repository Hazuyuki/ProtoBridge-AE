#!/usr/bin/env python3
"""Case Study I D1 TP-only end-to-end comparison: SimAI-Analytical vs our surrogate.

Setup (paper Case Study I, D1 point, TP-only subset):
- 128 H200 GPUs, 8 replicas x TP16 colocated
- DeepSeek-V3 (61 layers, hidden 7168)
- 1M input tokens, 1024 output tokens, batch 8, 8192-token prefill chunks
- No memory pool, no EP dispatch (TP-only comparison)

Communication models compared per-op (identical byte convention: hidden*tokens*2):
  - SimAI-Analytical: busbw=94 GB/s calibrated (large msgs), 66us fixed (small msgs)
  - Our surrogate:    calibrated profile, topo-aware (hypercube links 18x200)

Both feed the SAME serving pipeline (our Case I evaluator) so the difference
is purely the communication-latency model — this is the TP-only common subset.
"""
import sys
sys.path.insert(0, "/share_data/zhuyu/ns-3.47/scripts")
from run_case1_h200_surrogate import Case1Spec
from prefill_bulk_model import load_profile, predict_collective_us
from serving_roofline import load_model_profile
from topo_grammar import enumerate_128gpu_specs

# ---- D1 configuration (paper Case Study I) ----
HIDDEN = 7168
LAYERS = 61
TP = 16
REPLICAS = 8
CHUNK = 8192
PREFILL_TOKENS = 1_048_576
DECODE_TOKENS = 1024
BATCH = 8
GPUS = 128

profile = load_profile()
model = load_model_profile("deepseek-v3")
for s in enumerate_128gpu_specs():
    if s.spec_id == "topo002":
        case1 = Case1Spec(s)
base = case1.rebuild_at(TP)

def our_ar_us(tokens):
    return predict_collective_us(base, HIDDEN * tokens * 2, TP, profile, "allreduce")

# SimAI-Analytical measured (from SimAI runs: -nv 94 -g 128 -g_p_s 16)
simai_prefill_chunk_us = 2182.0  # 117.4MB AR at busbw 94 GB/s
simai_decode_step_us = 66.0      # <1MB: fixed table 66000ns (nranks=16)

# ---- per-op comparison ----
ours_prefill_chunk = our_ar_us(CHUNK)
ours_decode_step = our_ar_us(BATCH)

n_prefill_ar = LAYERS * (PREFILL_TOKENS // CHUNK)       # 7808
n_decode_ar = LAYERS * (DECODE_TOKENS - 1)              # 62403

# ---- e2e: identical serving pipeline, swap comm times ----
# D1 pcp=16/dcp=16 row from our pipeline (surrogate-only timing):
#   prefill_comm_us = 1_404_701  decode_comm_us = 9_209_035 (includes non-TP terms =0 for pcp16/dcp16 tp-only? no)
# For TP-only comparison we rebuild comm totals from per-op values.
ours_prefill_total = ours_prefill_chunk * n_prefill_ar
ours_decode_total = ours_decode_step * n_decode_ar
simai_prefill_total = simai_prefill_chunk_us * n_prefill_ar
simai_decode_total = simai_decode_step_us * n_decode_ar

# Paper D1 row (from parquet, our full pipeline w/ pcp/dcp comm):
paper = dict(prefill_comm_us=1_404_701, decode_comm_us=9_209_035,
             ttft_us=1_460_759_000, tpot_us=2_557_335, d_decode_us=19_278_570,
             tgs=200.599863)

# E2E reconstruction with the same evaluator (case1 pipeline):
# TTFT = prefill_total with comm swapped; D(pipeline) = same compute + comm
# From the D1 row: prefill_total_us = 2_596_875_096 with prefill_comm=1_404_701
# -> non-comm prefill part = 2_596_875_096 - 1_404_701 = 2_595_470_395
# d_decode = 19_278_570 with decode_comm=9_209_035 -> non-comm decode = 10_069_535
non_comm_prefill = 2_596_875_096 - 1_404_701
non_comm_decode = 19_278_570 - 9_209_035

def e2e(prefill_comm_us, decode_comm_us):
    ttft = non_comm_prefill + prefill_comm_us
    d_decode = non_comm_decode + decode_comm_us
    tpot = d_decode / (DECODE_TOKENS - 1)
    interactivity = 1e6 / tpot  # us -> tokens/s
    # colocated: lambda = R*B/(Tp+Td); TGS = lambda*(P+O)/G
    Tp = ttft
    Td = d_decode
    lam = REPLICAS * BATCH / ((Tp + Td) / 1e6)
    tgs = lam * (PREFILL_TOKENS + DECODE_TOKENS) / GPUS
    return dict(ttft_us=ttft, d_decode_us=d_decode, tpot_us=tpot,
                interactivity=interactivity, tgs=tgs)

ours_e2e = e2e(ours_prefill_total, ours_decode_total)
simai_e2e = e2e(simai_prefill_total, simai_decode_total)
paper_e2e = e2e(paper["prefill_comm_us"], paper["decode_comm_us"])

print("=" * 72)
print("Case Study I D1 TP-only: SimAI-Analytical vs Our Surrogate")
print("=" * 72)
print(f"\nPer-op TP16 AllReduce ({HIDDEN}*tokens*2 bytes):")
print(f"{'':24s}{'ours':>14s}{'SimAI':>14s}")
print(f"{'prefill chunk (117MB)':24s}{ours_prefill_chunk:14.1f}{simai_prefill_chunk_us:14.1f}  us")
print(f"{'decode step (115KB)':24s}{ours_decode_step:14.2f}{simai_decode_step_us:14.1f}  us")
print(f"\nComm totals ({n_prefill_ar} prefill ARs, {n_decode_ar} decode ARs):")
print(f"{'':24s}{'ours':>14s}{'SimAI':>14s}")
print(f"{'prefill comm (s)':24s}{ours_prefill_total/1e6:14.2f}{simai_prefill_total/1e6:14.2f}")
print(f"{'decode comm (s)':24s}{ours_decode_total/1e6:14.2f}{simai_decode_total/1e6:14.2f}")

print(f"\nEnd-to-end (identical serving evaluator, comm swapped):")
hdr = f"{'metric':24s}{'ours':>16s}{'SimAI':>16s}{'ratio':>10s}"
print(hdr)
for k in ("ttft_us", "d_decode_us", "tpot_us", "interactivity", "tgs"):
    o, s = ours_e2e[k], simai_e2e[k]
    r = o / s if s else float("nan")
    print(f"{k:24s}{o:16.4g}{s:16.4g}{r:10.3f}")

print(f"\nPaper D1 (full pipeline row): TTFT={paper['ttft_us']:.4g} us, "
      f"TPOT={paper['tpot_us']:.4g} us, TGS={paper['tgs']:.4f}")
print(f"ours-e2e vs paper: TTFT {ours_e2e['ttft_us']/paper['ttft_us']:.3f}x, "
      f"TGS {ours_e2e['tgs']/paper['tgs']:.3f}x")
