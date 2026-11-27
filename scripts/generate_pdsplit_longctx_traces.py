#!/usr/bin/env python3
"""G4.1: Formula-derived ns-3 `workload_phases` traces for the PD-split
long-context 3-metric full-topology sweep.

Emits ns-3-native trace JSON (the `workload_phases` schema that
scratch/gpu-cluster-sim.cc:ParseTracePhases requires) for deepseek-v3,
glm-5.2, qwen3-235b at 128k/1M context, batch {1,8,32}, across the hybrid
parallelism strategy set (tp_full / pdsplit ratios / pdsplit+dp / ep / pp).

Why formula-derived (not emulator capture): qwen3/glm pdsplit captures are
0-op (R-F7 disaggregation hooking gap) and 1M-context capture is infeasible.
Collective sizes come from real model arch configs, so this is a faithful
comm-volume model, not a bare synthetic single-shot AR.

Each trace encodes ONE representative unit (one layer's collectives for
prefill; one layer × one decode step for decode). The sweep runner scales
analytically (× layers, × layers×tokens) — this keeps ns-3 sims fast (one
collective per subsim) and avoids the packet explosion of simulating
layers×tokens large ARs at 1M context (surrogate handles 1M prefill).

Comm-only (no compute) — consistent with G2 run_pdsplit_e2e128.py: the
simulator is an L2 fabric model; interactivity = prefill_comm + KV_comm,
TGS = decode_comm goodput.
"""
import json, os, sys
from pathlib import Path
from uuid import uuid4

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{REPO}/scripts")
from pdsplit_strategies import STRATEGIES, load_arch   # single source of truth (48 strats)

OUT_DIR = f"{REPO}/configs/ns3_configs/pdsplit_longctx"

DTYPE = 2                 # bf16
AR_PER_LAYER = 2          # attn-output AR + MLP-output AR per transformer block
CONTEXTS = {"128k": 131072, "1m": 1048576}
BATCHES = [1, 8, 32, 64, 128, 256, 512]
DECODE_TOKENS = 128       # TOKENS_PER_ITER (matches G2)
POOL_PREFILL = 1.0        # one layer unit
# feasibility cap: a single per-layer AR > this is infeasible to sim/surrogate.
# b1/128k prefill (dsv3) = 2*1*131072*7168*2 = 3.76 GiB -> fits under 4 GiB.
MAX_PER_LAYER_AR = 4 * 1024 * 1024 * 1024  # 4 GiB


def write_trace(path, trace, *, indent=2):
    """Publish complete JSON so another sweep can read it during generation."""
    path = Path(path)
    data = json.dumps(trace, indent=indent).encode()
    if path.is_file() and path.read_bytes() == data:
        return
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _phase(collective, size):
    return {"is_compute": "false", "is_memory": "false",
            "collective": collective, "data_size": int(max(1, size))}


def build_trace(model, arch, ctx_name, batch, pool, strat):
    """pool in {'P','D'}; returns (trace_dict, meta) or None if infeasible."""
    s = STRATEGIES[strat]
    seq = CONTEXTS[ctx_name]
    tp = s["tp_p"] if pool == "P" else s["tp_d"]
    ep, pp = s["ep"], s["pp"]
    layers, hidden = arch["layers"], arch["hidden"]

    phases = []
    if pool == "P":
        # one layer's prefill comm: AR (attn+MLP) + EP alltoall + PP stage p2p.
        # data_size = FULL activation (ns-3 treats data_size as the TOTAL tensor
        # across the collective's ranks; chunkSize=data_size/N handles per-rank
        # sharding). The subsim runs at N=tp_p, so chunkSize=AR/tp_p = per-rank
        # size -- matches NCCL. Do NOT divide by tp here.
        ar = AR_PER_LAYER * batch * seq * hidden * DTYPE
        if ar > MAX_PER_LAYER_AR:
            return None, {"reason": f"prefill_ar {ar} > {MAX_PER_LAYER_AR}"}
        phases.append(_phase("allreduce", ar))
        if ep > 1:
            phases.append(_phase("alltoall", 2 * batch * seq * hidden * DTYPE // ep))
        if pp > 1:
            phases.append(_phase("p2p", batch * seq * hidden * DTYPE))
        unit = "layer"
        scale = layers
    else:
        # one decode step's comm (one token): AR + EP alltoall + PP p2p.
        # Full decode activation (no //tp); subsim at N=tp_d chunks per-rank.
        ar = AR_PER_LAYER * batch * hidden * DTYPE
        phases.append(_phase("allreduce", ar))
        if ep > 1:
            phases.append(_phase("alltoall", 2 * batch * hidden * DTYPE // ep))
        if pp > 1:
            phases.append(_phase("p2p", batch * hidden * DTYPE))
        unit = "step"
        scale = layers * DECODE_TOKENS

    trace = {
        "model_name": model,
        "phase": f"pdsplit_longctx_{pool}_{strat}_{ctx_name}_b{batch}",
        "description": (f"PD-split long-ctx {pool}-pool {strat} {model} "
                        f"{ctx_name} batch={batch}; one {unit} unit, runner "
                        f"scales x{scale}"),
        "workload_phases": phases,
    }
    meta = {"unit": unit, "scale": scale, "tp": tp, "ar": phases[0]["data_size"]}
    return trace, meta


def generate_traces():
    os.makedirs(OUT_DIR, exist_ok=True)
    n = 0
    skip = 0
    for model in ["deepseek-v3", "glm-5.2", "qwen3-235b"]:
        arch = load_arch(model)
        print(f"\n{model}: layers={arch['layers']} hidden={arch['hidden']} "
              f"kv_per_token={arch['kv_per_token']}")
        for ctx in CONTEXTS:
            for batch in BATCHES:
                for strat in STRATEGIES:
                    for pool in ["P", "D"]:
                        trace, meta = build_trace(model, arch, ctx, batch, pool, strat)
                        if trace is None:
                            skip += 1
                            continue
                        fn = f"{model}_{ctx}_b{batch}_{strat}_{pool}.json"
                        write_trace(os.path.join(OUT_DIR, fn), trace)
                        n += 1
    print(f"\nGenerated {n} traces, skipped {skip} infeasible -> {OUT_DIR}")


if __name__ == "__main__":
    generate_traces()
