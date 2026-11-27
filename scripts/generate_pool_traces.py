#!/usr/bin/env python3
"""Pool-DSE: pool-aware ns-3 `workload_phases` traces.

Extends generate_pdsplit_longctx_traces.py with a `pool_content` dimension
{none, kv, experts, both}. When the pool stores KV / experts, some fabric
collectives become shared-memory reads from the pool node (an is_memory
phase with remoteMemFraction=1.0), modeling the user's observation that
"some communications can be avoided by using this shared memory."

Pool-content model (strategy-gated):
  kv      : meaningful only for PD-split (P!=D). The one-time P->D KV
            migration is REPLACED by a pool read. Emitted as a separate
            `*_kvload.json` trace = one is_memory phase of size
            kv_per_token*ctx (TOTAL; sim divides by N=D -> per-D-GPU shard).
            The runner runs this ONCE per request and adds it to
            interactivity, setting kv_us=0. Per-step attention KV stays
            HBM-local (hot pages cached) -- only the initial load crosses
            the fabric, matching "shared memory avoids the migration."
  experts : meaningful only when ep>1. The EP all-toall (per-layer/step) is
            REPLACED by an is_memory read of the SAME size (expert weights
            live in the pool; read every MoE layer). Taxes every step.
  both    : pdsplit AND ep>1 (the hybrid ep*_pd* strategies) -> kvload
            trace + expert-swapped P/D traces.

Pool media / fanout / node-count are RUNNER-side ns-3 CLI flags
(--memServiceBandwidth, --memNodeBandwidth, --memServiceLatency,
--numMemoryNodes), NOT trace-side -- the trace only carries is_memory
phases; the runner configures the pool tier. Clean separation of concerns.

Comm-only (no compute), consistent with G4.
"""
import os, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{REPO}/scripts")
from generate_pdsplit_longctx_traces import write_trace
from pdsplit_strategies import STRATEGIES, load_arch

OUT_DIR = f"{REPO}/configs/ns3_configs/pool_dse"

DTYPE = 2                 # bf16
AR_PER_LAYER = 2
CONTEXTS = {"128k": 131072, "1m": 1048576}
BATCHES = [1, 8, 32]
DECODE_TOKENS = 128       # TOKENS_PER_ITER (matches G2/G4)
MAX_PER_LAYER_AR = 4 * 1024 * 1024 * 1024  # 4 GiB


def _phase(coll, size, is_memory=False, mem_type=None):
    p = {"is_compute": "false", "is_memory": "true" if is_memory else "false",
         "collective": coll, "data_size": int(max(1, size))}
    if mem_type:
        p["memory_type"] = mem_type
    return p


def _is_pdsplit(s):
    return s["P"] != s["D"]


def _has_ep(s):
    return s["ep"] > 1


def build_phasic(model, arch, ctx_name, batch, pool, strat, expert_pool):
    """Build the per-unit collective phases; if expert_pool, replace the EP
    alltoall with an is_memory read of the same size. Returns (phases, unit,
    scale, meta) or (None, ..., reason)."""
    s = STRATEGIES[strat]
    seq = CONTEXTS[ctx_name]
    ep, pp = s["ep"], s["pp"]
    layers, hidden = arch["layers"], arch["hidden"]

    phases = []
    if pool == "P":
        ar = AR_PER_LAYER * batch * seq * hidden * DTYPE
        if ar > MAX_PER_LAYER_AR:
            return None, None, None, {"reason": f"prefill_ar {ar} > {MAX_PER_LAYER_AR}"}
        phases.append(_phase("allreduce", ar))
        if ep > 1:
            a2a = 2 * batch * seq * hidden * DTYPE // ep
            # expert pool: alltoall -> pool read (same volume, different mechanism)
            phases.append(_phase("memory" if expert_pool else "alltoall", a2a,
                                 is_memory=expert_pool, mem_type="experts" if expert_pool else None))
        if pp > 1:
            phases.append(_phase("p2p", batch * seq * hidden * DTYPE))
        return phases, "layer", layers, {"ar": phases[0]["data_size"]}
    else:  # D decode
        ar = AR_PER_LAYER * batch * hidden * DTYPE
        phases.append(_phase("allreduce", ar))
        if ep > 1:
            a2a = 2 * batch * hidden * DTYPE // ep
            phases.append(_phase("memory" if expert_pool else "alltoall", a2a,
                                 is_memory=expert_pool, mem_type="experts" if expert_pool else None))
        if pp > 1:
            phases.append(_phase("p2p", batch * hidden * DTYPE))
        return phases, "step", layers * DECODE_TOKENS, {"ar": phases[0]["data_size"]}


def build_kvload(model, arch, ctx_name, strat):
    """One-time KV pool read (replaces P->D migration). Size = full sequence KV
    (TOTAL; sim /N=D -> per-D-GPU shard). pdsplit only."""
    s = STRATEGIES[strat]
    seq = CONTEXTS[ctx_name]
    kv_bytes = arch["kv_per_token"] * seq   # full sequence KV, batch-independent
    phases = [_phase("memory", kv_bytes, is_memory=True, mem_type="kv")]
    trace = {
        "model_name": model,
        "phase": f"pool_dse_kvload_{strat}_{ctx_name}",
        "description": (f"Pool-DSE one-time KV pool read {strat} {model} {ctx_name}; "
                        f"replaces P->D migration; size=kv_per_token*ctx={kv_bytes}B, "
                        f"sim /N=D gives per-D-GPU shard"),
        "workload_phases": phases,
    }
    return trace, {"kv_bytes": kv_bytes, "D": s["D"]}


def build_trace(model, arch, ctx_name, batch, pool, strat, expert_pool):
    phases, unit, scale, meta = build_phasic(model, arch, ctx_name, batch, pool, strat, expert_pool)
    if phases is None:
        return None, meta
    s = STRATEGIES[strat]
    tag = "experts" if expert_pool else "none"
    trace = {
        "model_name": model,
        "phase": f"pool_dse_{pool}_{strat}_{ctx_name}_b{batch}_exp{int(expert_pool)}",
        "description": (f"Pool-DSE {pool}-pool {strat} {model} {ctx_name} b{batch} "
                        f"[expert_pool={expert_pool}]; one {unit} unit, runner x{scale}"),
        "workload_phases": phases,
    }
    meta.update({"unit": unit, "scale": scale, "tp": s["tp_p"] if pool == "P" else s["tp_d"]})
    return trace, meta


def generate_traces():
    os.makedirs(OUT_DIR, exist_ok=True)
    n_phasic = 0
    n_kvload = 0
    skip = 0
    for model in ["deepseek-v3", "glm-5.2", "qwen3-235b"]:
        arch = load_arch(model)
        print(f"\n{model}: layers={arch['layers']} hidden={arch['hidden']} "
              f"kv_per_token={arch['kv_per_token']}")
        for ctx in CONTEXTS:
            # ---- kvload traces: pdsplit strategies only ----
            for strat, s in STRATEGIES.items():
                if not _is_pdsplit(s):
                    continue
                tr, _ = build_kvload(model, arch, ctx, strat)
                fn = f"{model}_{ctx}_b0_{strat}_kvload.json"  # b0 = batch-independent
                write_trace(os.path.join(OUT_DIR, fn), tr)
                n_kvload += 1

            for batch in BATCHES:
                for strat, s in STRATEGIES.items():
                    # expert-pool phasic traces: ep>1 only
                    expert_pool = _has_ep(s)
                    for pool in ["P", "D"]:
                        tr, meta = build_trace(model, arch, ctx, batch, pool, strat, expert_pool)
                        if tr is None:
                            skip += 1
                            continue
                        fn = f"{model}_{ctx}_b{batch}_{strat}_{pool}{'_exppool' if expert_pool else ''}.json"
                        write_trace(os.path.join(OUT_DIR, fn), tr)
                        n_phasic += 1
    print(f"\nGenerated {n_kvload} kvload traces + {n_phasic} phasic traces "
          f"({skip} skipped) -> {OUT_DIR}")


if __name__ == "__main__":
    generate_traces()
