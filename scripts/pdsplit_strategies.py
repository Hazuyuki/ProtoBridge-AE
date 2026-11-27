#!/usr/bin/env python3
"""Single source of truth for the PD-split long-ctx hybrid-parallelism strategy set.

Imported by both generate_pdsplit_longctx_traces.py (trace emission) and
run_pdsplit_longctx_sweep.py (sweep), so the two never drift.

A strategy fixes the prefill-pool size (P), decode-pool size (D), the attention
tensor-parallel degree within each pool (tp_p, tp_d), expert-parallel degree
(ep, decode MoE dispatch), pipeline-parallel degree (pp, stage count), and the
data-parallel replication factor (replicas). Each (P,D,tp_p,tp_d,ep,pp,replicas)
tuple is validity-checked at generation time.

CORE_STRATS = strategies whose collectives are a single full-pool allreduce on
BOTH pools (tp_p==P, tp_d==D, ep==1, pp==1). These run in REAL ns-3 at N=D
(decode AR is 28 KB-917 KB, tree, feasible). All others (EP/PP/internal-TP,
which add alltoall/p2p phases or shard the pool) use the topology-aware
surrogate for decode.

Expansion: 7 -> 48 strategies (6.8x). Categories:
  1. PD ratios (full-pool TP, rep=1): 15  -- P in 8..120 step 8, D=128-P
  2. PD + DP replication (full-pool TP): 11 -- (P+D)*rep=128, sums in {16,32,64}
  3. monolithic anchor: 1 -- tp_full (P=D=128)
  4. EP at P=D=64: 6 -- ep in {2,4,8,16,32,64}
  5. EP at P=96,D=32: 2 -- ep in {4,4} x tp{4,8}
  6. PP at P=D=64: 4 -- pp in {2,4,8,16}
  7. internal-TP monolithic (P=D=128): 4 -- tp in {8,16,32,64}
  8. hybrid PD + EP: 3 -- ep on pdsplit ratios
  9. PD ratio + internal TP (sharded pool): 2
"""

def _valid(P, D, tp_p, tp_d, ep, pp, rep):
    if P < 8 or D < 8:
        return False
    if tp_p > P or tp_d > D:
        return False
    if P % tp_p != 0 or D % tp_d != 0:
        return False
    if ep > 1 and pp > 1:                # don't combine EP and PP
        return False
    if ep > 1 and ep * tp_d > D:        # EP shards within non-TP decode ranks
        return False
    if pp > 1 and pp * tp_d > D:        # PP stages each tp_d-wide
        return False
    if P == D:                          # monolithic: pool reused, not disjoint
        if rep * P > 128:
            return False
    else:                               # disaggregated: P,D disjoint pools
        if rep * (P + D) > 128:
            return False
    return True


def _add(S, name, P, D, tp_p, tp_d, ep, pp, rep):
    if _valid(P, D, tp_p, tp_d, ep, pp, rep):
        S[name] = {"P": P, "D": D, "tp_p": tp_p, "tp_d": tp_d,
                   "ep": ep, "pp": pp, "replicas": rep}


def gen_strategies():
    S = {}
    # 1. PD ratios, full-pool TP, rep=1
    for P in range(8, 121, 8):
        D = 128 - P
        _add(S, f"pd_{P}_{D}", P, D, P, D, 1, 1, 1)
    # 2. PD + DP replication (disjoint pools, (P+D)*rep=128)
    for rep, psize in [(8, 16), (4, 32), (2, 64)]:
        for P in range(8, psize - 7, 8):
            D = psize - P
            _add(S, f"pddp_{P}_{D}_x{rep}", P, D, P, D, 1, 1, rep)
    # 3. monolithic anchor
    _add(S, "tp_full", 128, 128, 128, 128, 1, 1, 1)
    # 4. EP at P=D=64
    for ep, tp in [(2, 32), (4, 16), (8, 8), (16, 4), (32, 2), (64, 1)]:
        _add(S, f"ep{ep}_tp{tp}", 64, 64, 8, tp, ep, 1, 1)
    # 5. EP at P=96, D=32
    for ep, tp in [(4, 4), (4, 8)]:
        _add(S, f"ep{ep}_tp{tp}_96_32", 96, 32, 8, tp, ep, 1, 1)
    # 6. PP at P=D=64
    for pp, tp in [(2, 32), (4, 16), (8, 8), (16, 4)]:
        _add(S, f"pp{pp}_tp{tp}", 64, 64, 16, tp, 1, pp, 1)
    # 7. internal-TP monolithic (P=D=128, vary tp)
    for tp in [8, 16, 32, 64]:
        _add(S, f"tp{tp}_full", 128, 128, tp, tp, 1, 1, 1)
    # 8. hybrid PD + EP
    _add(S, "ep8_pd32_96", 32, 96, 32, 8, 8, 1, 1)
    _add(S, "ep16_pd32_96", 32, 96, 32, 4, 16, 1, 1)
    _add(S, "ep8_pd96_32", 96, 32, 96, 4, 8, 1, 1)
    # 9. PD ratio + internal TP (sharded pool, still single allreduce per pool)
    _add(S, "pd_64_64_tp32", 64, 64, 32, 32, 1, 1, 1)
    _add(S, "pd_96_32_tp48_16", 96, 32, 48, 16, 1, 1, 1)
    return S


STRATEGIES = gen_strategies()

# Full-pool allreduce on BOTH pools -> real ns-3 decode subsim feasible.
CORE_STRATS = {k for k, v in STRATEGIES.items()
               if v["tp_p"] == v["P"] and v["tp_d"] == v["D"]
               and v["ep"] == 1 and v["pp"] == 1}


# ---------------------------------------------------------------------------
# HBM capacity feasibility (memory-fit gate)
# ---------------------------------------------------------------------------
# The comm-only ns-3 model does not natively see GPU HBM capacity. This gate
# mirrors the ns-3 GpuMemoryModel so the DSE can flag strategies whose working
# set (model weights + KV cache) does not fit in per-GPU HBM. Overflow spills to
# host-DRAM/SSD over PCIe (a SEPARATE path that does NOT traverse the scale-up
# fabric); a scale-up LPDDR pool exists but is gated off in the current DSE.

import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_CFG_DIR = f"{REPO}/configs/model_configs"
DTYPE = 2  # bf16

# H200 per-GPU HBM capacity (GB). Per-GPU weights + KV must fit in this.
H200_HBM_GB = 141

# Authoritative bf16 weight footprint (GB) — the bytes that load into GPU HBM.
# Sourced from each model's HuggingFace safetensors index metadata.total_size
# (zai-org/GLM-5.2, deepseek-ai/DeepSeek-V3, Qwen/Qwen3-235B-A22B). The
# config-derived estimator below is the fallback for unknown models (within
# ~1.5% of these; it undershoots GLM-5.2's indexing-attention + MTP layers).
MODEL_WEIGHT_GB_AUTH = {
    "deepseek-v3": 1369062772000 / 1e9,
    "glm-5.2":      1506659919872 / 1e9,
    "qwen3-235b":   470187269120 / 1e9,
}


def load_arch(model):
    """Return {layers, hidden, kv_per_token} for a model name."""
    cfg = json.load(open(f"{MODEL_CFG_DIR}/{model}/config.json"))
    layers = cfg["num_hidden_layers"]
    hidden = cfg["hidden_size"]
    if "kv_lora_rank" in cfg:  # MLA (deepseek-v3, glm-5.2)
        kv_per_token = layers * (cfg["kv_lora_rank"] + cfg.get("qk_rope_head_dim", 0)) * DTYPE
    else:  # GQA (qwen3-235b)
        kv_per_token = 2 * layers * cfg["num_key_value_heads"] * cfg["head_dim"] * DTYPE
    return {"layers": layers, "hidden": hidden, "kv_per_token": kv_per_token}


def estimate_weight_params(cfg):
    """Rough total parameter count from a model config.

    MoE-aware: dense layers use intermediate_size; MoE layers use
    n_routed_experts * moe_intermediate_size (+ shared experts). Cross-checked
    against DeepSeek-V3 (config gives ~6.7e11 vs published 671B).
    """
    H = cfg["hidden_size"]
    L = cfg["num_hidden_layers"]
    V = cfg.get("vocab_size", 0)
    inter = cfg.get("intermediate_size", 4 * H)
    moe_inter = cfg.get("moe_intermediate_size", inter)
    # DeepSeek-style configs use n_routed_experts; Qwen3-style use num_experts.
    n_exp = cfg.get("n_routed_experts") or cfg.get("num_experts") or 1
    n_shared = cfg.get("n_shared_experts", 0)
    first_dense = cfg.get("first_k_dense_replace", 0)
    moe_layers = L - first_dense

    p = 0
    p += (0 if cfg.get("tie_word_embeddings") else 2 * V * H)  # embed + lm_head
    p += L * 4 * H * H                                            # attention (q,k,v,o proxy)
    p += first_dense * 3 * H * inter                             # dense MLP layers
    p += moe_layers * (n_exp * 3 * H * moe_inter
                       + n_shared * 3 * H * moe_inter)          # MoE layers
    return p


def model_weights_gb(model):
    """Total model weights in GB (bf16) — the HBM-resident weight footprint."""
    if model in MODEL_WEIGHT_GB_AUTH:
        return MODEL_WEIGHT_GB_AUTH[model]
    cfg = json.load(open(f"{MODEL_CFG_DIR}/{model}/config.json"))
    return estimate_weight_params(cfg) * DTYPE / 1e9


def memory_feasible(P, D, model, ctx, batch, tp_p=None, tp_d=None):
    """Check per-GPU HBM fit for BOTH the prefill (P) and decode (D) pools.

    Persistent model weights (sharded by each pool's TP) are the hard HBM floor
    on BOTH pools -- they cannot be served from host without crippling perf, so a
    small-P strategy whose weights/tp_p exceeds capacity is physically impossible
    (e.g. pddp_8_* / pd_8_* on a 1.5 TB model: 1507/8 = 188 GB > 141). The prior
    gate checked ONLY the decode pool (tp_d), so these small-P strategies passed
    and became false low-interactivity dominators -- their A2A subsims then hung
    (non-buildable / OOM) and they were silently filtered from the front, masking
    the bug.

    KV cache is persistent on the DECODE pool (batch concurrent decodes of `ctx`
    tokens): kv_per_token * ctx * batch / tp_d. On the PREFILL pool KV is
    TRANSIENT -- the prefill pool streams KV to the decode pool and holds only the
    in-flight prefill (1 sequence, matching the b=1 TTFT semantics), so its KV
    term uses 1, not `batch`.

        needs_p = weights/tp_p + kv_per_token*ctx*1 / tp_p
        needs_d = weights/tp_d + kv_per_token*ctx*batch / tp_d
    Feasible only if BOTH fit. Returns (feasible, needs_gb=max, capacity_gb).
    """
    arch = load_arch(model)
    if tp_p is None:
        tp_p = P
    if tp_d is None:
        tp_d = D
    w_gb = model_weights_gb(model)
    kv_one = arch["kv_per_token"] * ctx                       # one sequence of ctx
    needs_p = w_gb / tp_p + kv_one / tp_p / 1e9               # prefill: weights + 1 in-flight KV
    needs_d = w_gb / tp_d + kv_one * batch / tp_d / 1e9       # decode: weights + persistent KV
    needs = max(needs_p, needs_d)
    return (needs <= H200_HBM_GB, needs, H200_HBM_GB)


if __name__ == "__main__":
    print(f"total strategies: {len(STRATEGIES)}")
    print(f"core (real ns-3): {len(CORE_STRATS)}")
    print(f"surrogate (EP/PP/internal-TP): {len(STRATEGIES) - len(CORE_STRATS)}")
    for k, v in STRATEGIES.items():
        tag = "CORE" if k in CORE_STRATS else "surr"
        print(f"  [{tag}] {k:22s} P={v['P']:>3} D={v['D']:>3} "
              f"tp_p={v['tp_p']:>3} tp_d={v['tp_d']:>3} "
              f"ep={v['ep']:>2} pp={v['pp']:>2} rep={v['replicas']}")
