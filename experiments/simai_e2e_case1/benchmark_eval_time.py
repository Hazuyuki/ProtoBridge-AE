#!/usr/bin/env python3
"""Benchmark ProtoBridge surrogate vs SimAI analytical on the matched 12-point grid.

Measures one prefill and one decode operation per configuration. Each trial runs
all 24 operations; SimAI uses a fresh process per operation, matching its public
CLI evaluation path. Raw per-operation wall times and aggregate summaries are
written for reproducibility.
"""
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

REPO = Path("/share_data/zhuyu/ns-3.47")
SIMAI = Path("/share_data/zhuyu/SimAI")
EXP = REPO / "experiments/simai_e2e_case1"
RAW = EXP / "runtime_raw.csv"
SUMMARY = EXP / "runtime_summary.json"
WL = SIMAI / "tmp_simai_inference_workload"
RES = SIMAI / "results"
BINARY = SIMAI / "bin/SimAI_analytical"

sys.path.insert(0, str(REPO / "scripts"))
from prefill_bulk_model import load_profile, predict_collective_us
from topo_grammar import enumerate_128gpu_specs

HIDDEN = 7168
LAYERS = 61
CHUNK = 8192
BATCHES = [1, 8, 32, 64]
TPS = [8, 16, 32]
GPUS = 128
REPEATS = 10

WL.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)
profile = load_profile()
specs = {s.spec_id: s for s in enumerate_128gpu_specs()}
base_map = {tp: specs["topo002"].rebuild_at(tp) for tp in TPS}


def write_workload(tp, ar_bytes, phase):
    path = WL / f"runtime_{phase}_tp{tp}.txt"
    path.write_text(
        f"HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: {tp} "
        f"ep: 1 pp: 1 vpp: {LAYERS} ga: 1 all_gpus: {GPUS} "
        "checkpoints: 0 checkpoint_initiates: 0 pp_comm 0\n1\n"
        f"layer0 -1 1 ALLREDUCE {ar_bytes} 1 NONE 0 1 NONE 0 100\n"
    )
    return path


def run_simai(workload, tp, tag):
    out_csv = RES / f"{tag}EndToEnd.csv"
    if out_csv.exists():
        out_csv.unlink()
    t0 = time.perf_counter_ns()
    r = subprocess.run(
        [str(BINARY), "-w", str(workload), "-g", str(GPUS),
         "-g_p_s", str(tp), "-r", tag, "-nv", "94", "-nic", "50",
         "-n_p_s", "1", "-g_type", "H100"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=SIMAI)
    wall_ns = time.perf_counter_ns() - t0
    if r.returncode != 0 or not out_csv.exists():
        raise RuntimeError(f"SimAI failed: tp={tp}, tag={tag}, rc={r.returncode}")
    return wall_ns


def run_surrogate(base, nbytes, tp):
    t0 = time.perf_counter_ns()
    predict_collective_us(base, nbytes, tp, profile, "allreduce")
    return time.perf_counter_ns() - t0


# Warm both paths outside measured trials.
for tp in TPS:
    base = base_map[tp]
    nbytes = 2 * BATCHES[0] * CHUNK * HIDDEN * 2
    run_surrogate(base, nbytes, tp)
    w = write_workload(tp, nbytes, "warm")
    run_simai(w, tp, f"runtime_warm_tp{tp}_")

rows = []
for repeat in range(REPEATS):
    for tp in TPS:
        base = base_map[tp]
        for batch in BATCHES:
            for phase, tokens in (("prefill", CHUNK), ("decode", 1)):
                nbytes = 2 * batch * tokens * HIDDEN * 2
                workload = write_workload(tp, nbytes, phase)
                surr_ns = run_surrogate(base, nbytes, tp)
                tag = f"runtime_r{repeat}_tp{tp}_b{batch}_{phase}_"
                simai_ns = run_simai(workload, tp, tag)
                rows.append({
                    "repeat": repeat,
                    "tp": tp,
                    "batch": batch,
                    "phase": phase,
                    "bytes": nbytes,
                    "surrogate_wall_ns": surr_ns,
                    "simai_wall_ns": simai_ns,
                })

with RAW.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

surr = [r["surrogate_wall_ns"] for r in rows]
simai = [r["simai_wall_ns"] for r in rows]
summary = {
    "scope": "matched 12 configurations x prefill/decode operation",
    "repeats": REPEATS,
    "operation_measurements_per_method": len(rows),
    "surrogate": {
        "median_us_per_operation": statistics.median(surr) / 1e3,
        "mean_us_per_operation": statistics.mean(surr) / 1e3,
        "p95_us_per_operation": sorted(surr)[int(0.95 * len(surr)) - 1] / 1e3,
    },
    "simai_analytical_cli": {
        "median_us_per_operation": statistics.median(simai) / 1e3,
        "mean_us_per_operation": statistics.mean(simai) / 1e3,
        "p95_us_per_operation": sorted(simai)[int(0.95 * len(simai)) - 1] / 1e3,
    },
}
summary["speedup_simai_over_surrogate"] = {
    "median_ratio": summary["simai_analytical_cli"]["median_us_per_operation"] / summary["surrogate"]["median_us_per_operation"],
    "mean_ratio": summary["simai_analytical_cli"]["mean_us_per_operation"] / summary["surrogate"]["mean_us_per_operation"],
}
SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
