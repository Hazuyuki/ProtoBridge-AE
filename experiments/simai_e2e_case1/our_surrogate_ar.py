#!/usr/bin/env python3
"""Extract our surrogate's per-op TP AllReduce latency for D1 comparison.

D1: deepseek-v3, topo002 (7-D hypercube), TP16, batch 8, 1M context, chunk 8192.
Compares against SimAI-Analytical's TP AllReduce (hidden * tokens * 2 bytes).
"""
import sys, json, math
sys.path.insert(0, "/share_data/zhuyu/ns-3.47/scripts")
from prefill_bulk_model import load_profile as load_surrogate_profile, predict_collective_us
from serving_roofline import load_model_profile
from topo_grammar import LINK_TECH_MAP

REPO = "/share_data/zhuyu/ns-3.47"
LINK_PROFILE = "case1_h200_200g"
LINK_TECH_MAP.setdefault(LINK_PROFILE, {
    "fabric": "NVLink", "bw_gbps": 200.0, "link_data_rate": 200.0,
})

model = load_model_profile("deepseek-v3")
profile = load_surrogate_profile()

# Rebuild topo002 7-D hypercube spec at participants=16 like Case1Spec does
from topo_grammar import TopoSpec, enumerate_128gpu_specs
specs = enumerate_128gpu_specs()
spec = None
for s in specs:
    if s.spec_id == "topo002":
        spec = s
        break
print("topo002:", spec.family, "N =", spec.N, "hop_count =", spec.hop_count,
      "bisection =", spec.bisection_bw_gbps, "bw_eff =", spec.bw_eff_gbps)

# D1 strategy tp16_full with pcp=16: TP AR participants = tp/pcp
# Vidur-style TP AR bytes: hidden * tokens * 2
HIDDEN = model.hidden
TP = 16
CHUNK = 8192
BATCH = 8

def our_ar_us(tokens):
    """Our surrogate AllReduce for the full TP16 group (Vidur byte convention)."""
    size = HIDDEN * tokens * 2
    # Use tp16 spec view: links_per_gpu from source spec fields
    base = spec.rebuild_at(TP)
    return predict_collective_us(base, size, TP, profile, "allreduce")

prefill_ar = our_ar_us(CHUNK)
decode_ar = our_ar_us(BATCH)
print(f"\nOur surrogate TP16 AllReduce (topo002 hypercube):")
print(f"  prefill chunk ({CHUNK} tok, {HIDDEN*CHUNK*2/1e6:.1f} MB): {prefill_ar:.2f} us")
print(f"  decode step  ({BATCH} tok, {HIDDEN*BATCH*2/1e3:.1f} KB): {decode_ar:.2f} us")

# SimAI-Analytical numbers from the runs above
simai_prefill = 2182.0   # us, busbw=94 GB/s calibrated, g=128 g_p_s=16
simai_decode = 66.0      # us, small-message lookup (nranks=16 -> 66000 ns)

print(f"\nSimAI-Analytical TP16 AllReduce (busbw 94 GB/s):")
print(f"  prefill chunk: {simai_prefill:.1f} us")
print(f"  decode step:   {simai_decode:.1f} us")

print(f"\nPer-op ratio (ours/SimAI):")
print(f"  prefill: {prefill_ar/simai_prefill:.3f}x")
print(f"  decode:  {decode_ar/simai_decode:.3f}x")

# Now e2e: D1 full metrics from our parquet (paper pipeline) vs
# SimAI-based estimate using same serving model but SimAI comm times.
# Our D1 row (pcp=16, dcp=16): prefill_comm_us=1.4047e6, decode_comm_us=9.209e6
# Vidur byte-convention per-op: 61 layers * (1M/8192 chunks) = 61*128 = 7808 ARs prefill
# decode: 61 layers * 1023 steps = 62403 ARs
n_prefill_ar = model.layers * (PREFILL_TOKENS := 1048576) // CHUNK
n_decode_ar = model.layers * 1023
print(f"\nAR counts: prefill {n_prefill_ar}, decode {n_decode_ar}")
simai_prefill_total = simai_prefill * n_prefill_ar
simai_decode_total = simai_decode * n_decode_ar
print(f"SimAI comm totals: prefill {simai_prefill_total/1e6:.1f} s, decode {simai_decode_total/1e6:.1f} s")
