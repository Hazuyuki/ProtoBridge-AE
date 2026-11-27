#!/usr/bin/env python3
"""Sweep SimAI-Analytical over batch x TP grid — 8192-token input (Case I D1-8k).

Same protocol as sweep_simai.py, but PREFILL_TOKENS = 8192 (single chunk):
  - prefill AR count  = LAYERS * (8192/8192) = 61 (one chunk only)
  - decode AR count   = LAYERS * (DECODE_TOKENS - 1)
Byte convention identical: AR bytes = 2*batch*tokens*hidden*2.
Calibration matched: -nv 94 (paper H200 BWeff), -nic 50.
Grid: batch {1, 8, 32, 64} x TP {8, 16, 32}, 3 runs each, real binary.
"""
import subprocess, os, csv, json, time

SIMAI = "/share_data/zhuyu/SimAI"
WL = f"{SIMAI}/tmp_simai_inference_workload"
RES = f"{SIMAI}/results"
OUT = "/share_data/zhuyu/ns-3.47/experiments/simai_e2e_case1"
os.makedirs(WL, exist_ok=True)

HIDDEN, LAYERS, CHUNK, PREFILL_TOKENS, DECODE_TOKENS = 7168, 61, 8192, 8192, 1024
BATCHES = [1, 8, 32, 64]
TPS = [8, 16, 32]
GPUS = 128

def wl_path(tp, phase):
    return f"{WL}/sw8k_{phase}_tp{tp}.txt"

def write_wl(tp, ar_bytes, phase):
    p = wl_path(tp, phase)
    with open(p, "w") as f:
        f.write(f"HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: {tp} "
                f"ep: 1 pp: 1 vpp: {LAYERS} ga: 1 all_gpus: {GPUS} "
                f"checkpoints: 0 checkpoint_initiates: 0 pp_comm 0\n1\n")
        f.write(f"layer0 -1 1 ALLREDUCE {ar_bytes} 1 NONE 0 1 NONE 0 100\n")
    return p

def run_simai(wl, tp, tag):
    out_csv = f"{RES}/{tag}EndToEnd.csv"
    if os.path.exists(out_csv):
        os.remove(out_csv)
    r = subprocess.run(
        [f"{SIMAI}/bin/SimAI_analytical", "-w", wl, "-g", str(GPUS),
         "-g_p_s", str(tp), "-r", tag, "-nv", "94", "-nic", "50",
         "-n_p_s", "1", "-g_type", "H100"],
        capture_output=True, text=True, cwd=SIMAI)
    if r.returncode != 0:
        return None, None
    for _ in range(100):
        if os.path.exists(out_csv):
            break
        time.sleep(0.05)
    if not os.path.exists(out_csv):
        return None, None
    with open(out_csv) as f:
        rows = list(csv.reader(f))
    layer_row = rows[3]
    fwd_total_comm_us = float(layer_row[8])
    return fwd_total_comm_us, None

results = []
t_start = time.time()
for tp in TPS:
    for batch in BATCHES:
        # 8192-token input: ONE prefill chunk; AR = 2*batch*8192*hidden*2
        pf_bytes = 2 * batch * PREFILL_TOKENS * HIDDEN * 2
        dc_bytes = 2 * batch * HIDDEN * 2
        pf_wl = write_wl(tp, pf_bytes, "prefill")
        dc_wl = write_wl(tp, dc_bytes, "decode")

        pf_us_list, dc_us_list, walls = [], [], []
        for i in range(3):
            tag_p = f"s8k_pf_tp{tp}_b{batch}_r{i}_"
            t0 = time.time()
            v, _ = run_simai(pf_wl, tp, tag_p)
            walls.append(time.time() - t0)
            if v is not None:
                pf_us_list.append(v)
            tag_d = f"s8k_dc_tp{tp}_b{batch}_r{i}_"
            v2, _ = run_simai(dc_wl, tp, tag_d)
            if v2 is not None:
                dc_us_list.append(v2)

        if not pf_us_list or not dc_us_list:
            print(f"TP{tp} batch{batch}: FAILED")
            continue
        pf_us = sum(pf_us_list) / len(pf_us_list)
        dc_us = sum(dc_us_list) / len(dc_us_list)
        row = dict(tp=tp, batch=batch, input_tokens=PREFILL_TOKENS,
                   pf_ar_count=LAYERS, dc_ar_count=LAYERS * (DECODE_TOKENS - 1),
                   pf_ar_bytes=pf_bytes, dc_ar_bytes=dc_bytes,
                   simai_pf_us=pf_us, simai_dc_us=dc_us,
                   simai_var_pf=[round(x, 1) for x in pf_us_list],
                   simai_var_dc=[round(x, 1) for x in dc_us_list])
        results.append(row)
        print(f"TP{tp:2d} batch{batch:3d}: prefill AR {pf_bytes/1e6:8.3f} MB -> "
              f"{pf_us:10.1f} us | decode AR {dc_bytes/1e3:8.1f} KB -> "
              f"{dc_us:8.1f} us")

with open(f"{OUT}/ds_sweep_simai_8k.json", "w") as f:
    json.dump(results, f, indent=1)
print(f"\n{len(results)} configs written to ds_sweep_simai_8k.json "
      f"(total {time.time()-t_start:.0f}s)")
