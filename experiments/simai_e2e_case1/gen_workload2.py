#!/usr/bin/env python3
"""Byte-fair TP-only workloads: match our pipeline's AR byte convention.
Our AR bytes per chunk per layer = 2*batch*tokens*hidden*2 (batch=8: 1.879GB).
Also decode: 2*batch*hidden*2 = 229KB (not Vidur's 115KB)."""
WL = "/share_data/zhuyu/SimAI/tmp_simai_inference_workload"
import os; os.makedirs(WL, exist_ok=True)
HIDDEN, LAYERS, TP, CHUNK, BATCH = 7168, 61, 16, 8192, 8
def wl(path, ar_bytes):
    with open(path,"w") as f:
        f.write(f"HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: {TP} ep: 1 pp: 1 vpp: {LAYERS} ga: 1 all_gpus: 128 checkpoints: 0 checkpoint_initiates: 0 pp_comm 0\n1\n")
        f.write(f"layer0 -1 1 ALLREDUCE {ar_bytes} 1 NONE 0 1 NONE 0 100\n")
    return ar_bytes
p = wl(f"{WL}/d1_prefill_ourconv.txt", 2*BATCH*CHUNK*HIDDEN*2)   # 1.879GB
d = wl(f"{WL}/d1_decode_ourconv.txt", 2*BATCH*HIDDEN*2)          # 229KB
print(f"prefill AR = {p/1e9:.3f} GB, decode AR = {d/1e3:.1f} KB")
