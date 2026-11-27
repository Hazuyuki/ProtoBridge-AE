#!/usr/bin/env python3
"""Generate SimAI-Analytical workload + run Vidur end-to-end for Case Study I D1.

DeepSeek-V3, TP16, 128 GPUs (8 replicas x TP16 colocated), 1M input / 1024 output.
TP-only comparison (no HBF pool, no EP dispatch in SimAI path).
"""
import subprocess, os, sys, time, json, hashlib

SIMAI = "/share_data/zhuyu/SimAI"
VIDUR = f"{SIMAI}/vidur-alibabacloud"
OUT = "/share_data/zhuyu/ns-3.47/experiments/simai_e2e_case1"
WL_DIR = f"{SIMAI}/tmp_simai_inference_workload"
os.makedirs(WL_DIR, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

# DeepSeek-V3 model dims (from ns-3.47 serving_roofline, matches vidur DeepseekV3ModelConfig)
HIDDEN = 7168
LAYERS = 61
TP = 16
CHUNK = 8192          # prefill chunk tokens (paper: 8,192-token chunks)
PREFILL_TOKENS = 1048576
DECODE_TOKENS = 1024
BATCH = 8

def workload_bytes(tokens):
    # Vidur TP AllReduce per layer: hidden * num_tokens * 2 (bf16)
    return HIDDEN * tokens * 2

def write_workload(path, tokens_per_item, name):
    ar_bytes = workload_bytes(tokens_per_item)
    lines = []
    # header: HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group ep pp vpp ga all_gpus checkpoints checkpoint_initiates pp_comm
    lines.append(f"HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: {TP} ep: 1 pp: 1 vpp: {LAYERS} ga: 1 all_gpus: {128} checkpoints: 0 checkpoint_initiates: 0 pp_comm 0")
    lines.append("1")
    lines.append(f"{name} -1 1 ALLREDUCE {ar_bytes} 1 NONE 0 1 NONE 0 100")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return ar_bytes

# Prefill: one chunk worth of AllReduce
prefill_wl = f"{WL_DIR}/d1_prefill_chunk_tp16.txt"
prefill_bytes = write_workload(prefill_wl, CHUNK, "layer0")

# Decode: batch tokens per step
decode_wl = f"{WL_DIR}/d1_decode_step_tp16.txt"
decode_bytes = write_workload(decode_wl, BATCH, "layer0")

print(f"prefill chunk AR bytes = {prefill_bytes}")
print(f"decode step AR bytes   = {decode_bytes}")
print(f"workloads written:")
print(f"  {prefill_wl}")
print(f"  {decode_wl}")
