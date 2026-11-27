#!/usr/bin/env python3
"""Wire the HBM-overflow cliff into the pool-DSE (R-Pool-5 / Finding 6 follow-up).

The pool-DSE no-pool baseline reused the UNTAXED G4 analytical decode, which
assumes KV fits HBM and is never penalized for the overflow that actually
occurs at long context. This script applies the overflow-aware tax to every
point AND synthesizes the kv-pool points for non-pdsplit strategies that the
is_pdsplit gate excluded -- the configs that actually overflow HBM (small tp_d:
pddp / tp_full / ep / pp) and where a fabric-attached pool serves the overflow
over fast media instead of slow PCIe host-DRAM.

Model (post-processing, no ns-3 re-run). Faithful: the one-time kvload was
VALIDATED to be exactly bytes/pool_aggregate_bw (HBF n4 = 73.69GB/4TB/s = 18.43ms
== measured 18.43ms; LPDDR n1 = 73.69/512 = 144ms == measured 143.9ms), so the
overflow read -- the same pool, same mechanism -- is computable analytically.

  per-GPU overflow = max(0, weights_fp8/tp_d + kv/tp_d - HBM_141GB)   [memory_hierarchy]
  no-pool  decode tax/token = _cascade_read(overflow_per_gpu)          [PCIe 64/7 GB/s]
  kv-pool  decode tax/token = (overflow_per_gpu * D) / pool_bw         [media*nodes | 50*nodes]
  decode_tax_total = tax/token * 128
  d_decode' = d_decode + decode_tax_total
  TGS'      = replicas * batch * 128 / (d_decode'/1e6)
  interactivity' = interactivity + ttft_tax   (one-time overflow WRITE; 0 for kv-pool)
  weights-fit check: weights_fp8/tp_d > HBM -> mem_infeasible (metrics zeroed).

Synthesis: for each (model, ctx, batch, strat, topo, tier, nodes, fanout) where
strat is NOT pdsplit (P==D) -- the kv-pool configs the sweep gate excluded --
build the kv-pool point from the G4 baseline + analytical pool read. Only
synthesized for strats that actually overflow at that (model,ctx,batch) (the
rest are dead-pool: tax=0, identical to no-pool).

Output: configs/results/pool_dse/pool_dse_sweep_full_overflow.csv
"""
import csv, os, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{REPO}/scripts")
from pdsplit_strategies import STRATEGIES, load_arch, model_weights_gb
from memory_hierarchy import (per_gpu_residency, _cascade_read_us, HBM_GB,
                              WEIGHT_DTYPE_FACTOR)
import pool_params as PP

IN_CSV  = f"{REPO}/configs/results/pool_dse/pool_dse_sweep_full.csv"
G4_CSV  = f"{REPO}/configs/results/pdsplit_longctx/pdsplit_longctx_sweep.csv"
OUT_CSV = f"{REPO}/configs/results/pool_dse/pool_dse_sweep_full_overflow.csv"

CONTEXTS = {"128k": 131072, "1m": 1048576}
DECODE_TOKENS = 128

# H200 NVLink per-GPU aggregate ingress: 18 NVLinks x 50 GB/s unidirectional =
# 900 GB/s (R-Pool-10). The pool drains into the D GPUs through the NVSwitch
# fabric; once the pool's aggregate media BW exceeds D*900, each GPU's own
# NVLink recv rate caps the drain (the fabric-bisection saturation knee at
# n ~= D*900/media). Matches the sim's per-GPU cap (gpu-cluster-sim.cc
# perGpuLinkGBps=900). Was UNCAPPED (media*nodes) -> over-claimed pool BW past
# the knee and was inconsistent with the capped one-time kvload sim.
H200_NVLINK_PER_GPU_GBPS = 900.0
NEW_COLS = ["mem_overflow_gb", "mem_decode_tax_us", "mem_ttft_tax_us", "sparse_read_frac", "expert_read_frac"]

# Sensitivity knob for the cross-query "hot working set" assumption (R-Pool-6).
# sparse_read_fraction models the per-decode-token READ (top-k + indexer) with NO
# cross-query overlap -- i.e. each query's top-k is fetched fresh from the overflow.
# HOT_CACHE_FRAC is the fraction of that per-token read served by a hot working set
# reused across queries and therefore HBM-cached after warmup (does NOT cross to
# overflow). 0.0 = the committed result (low-overlap, the assumption that produces
# the pool win); 1.0 = fully hot/cached -> per-token tax -> 0 -> win dissolves for
# BOTH arms equally. No real attention traces -> this is a bounded sensitivity scan,
# NOT a measured value.
HOT_CACHE_FRAC = 0.0

# Hot-expert sensitivity for the expert-WEIGHT overflow read (R-Pool-8, "sparse
# MoE pool" question). Expert weights are 97-98% of model params and overflow HBM
# at small tp_d (<=4 for glm-5.2). Per decode token a GPU routes to top-k of
# n_experts; the uncached per-token expert-weight READ fraction = topk/n_experts
# (e.g. glm 8/256=3.1%, qwen3 8/128=6.25%). MoE routing is known-skewed (few hot
# experts handle most tokens), so the hot working set caches in HBM after warmup;
# HOT_EXPERT_FRAC is that cached fraction (0.0 = low-overlap committed bound,
# 1.0 = fully cached). No real routing traces -> bounded sensitivity scan.
HOT_EXPERT_FRAC = 0.0

# Weight-offload policy (R-Pool-8). By default the residency model REJECTS any
# config whose weight share exceeds HBM (weights_fit=False -> mem_infeasible,
# admission control: you would not deploy a config whose model weights don't
# fit). This means experts-pool can NEVER rescue small-tp_d MoE configs (experts
# = 97% of params, overflow at tp_d<=4) -- they are rejected before the pool
# tax is computed. ALLOW_WEIGHT_OFFLOAD=1 changes that policy: weights that
# don't fit are OFFLOADED (no-pool -> host-DRAM PCIe cascade; experts/both-pool
# -> pool media) instead of rejected, so the experts-pool rescue path is live.
# Applied to BOTH arms (flag is global) for a fair pool-vs-no-pool comparison.
ALLOW_WEIGHT_OFFLOAD = 0

TOPO_IDS = ["topo024", "topo027"]          # pool-capable (switched, nvl72)
TIERS = ["lpddr5x", "nvme_ssd", "hbf"]     # tier!=none for synthesis
# R-Pool-10: extend to the capacity regime (nodes 8-46). Past the BW saturation
# knee (n=22 for D=24) these add CAPACITY only; the capacity gate marks configs
# whose aggregate overflow exceeds nodes*capacity as infeasible.
POOL_NODES = [1, 2, 4, 8, 16, 22, 32, 46]
FANOUTS = ["sidecar", "leaf"]
# Synthesizer batch grid must match run_pdsplit_longctx_sweep.py BATCHES so the
# synthesized non-pdsplit kv-pool points cover the full b1..b512 range.
SYNTH_BATCHES = [1, 8, 32, 64, 128, 256, 512]

# Sparse-attention read model (Scenario B: cache hot KV in HBM). For
# indexing-attention models (glm-5.2: index_topk=2048, 3 dense + 75 sparse
# layers), the 3 dense layers' KV (~14.5 GB) is cached in HBM (fits the 46.8 GB
# headroom after FP8 weights) and read fast; only the sparse layers' selected
# top-k + the indexer's compressed-block scoring cross to the overflow. The
# STORAGE overflow is unchanged (the full sparse-layer KV must still be
# resident for per-query selection), but the per-token READ is reduced.
# Dense-attention models (dsv3 dense MLA, qwen3 dense GQA) keep fraction=1.0.
INDEXER_BLOCK_SIZE = 64       # NSA-style block size for compressed scoring
INDEXER_COMPRESSED_DIM = 128  # compressed scoring projection dim (documented assumption)


def sparse_read_fraction(model, ctx):
    """Fraction of the overflow KV actually READ per decode token (Scenario B).

    1.0 for dense models. For sparse-indexing models: the dense layers' KV is
    HBM-cached, so only the sparse layers' (topk/ctx + indexer block-compressed)
    read crosses to overflow.
    """
    import json
    try:
        cfg = json.load(open(f"{REPO}/configs/model_configs/{model}/config.json"))
    except FileNotFoundError:
        return 1.0
    topk = cfg.get("index_topk")
    if not topk:                       # dense attention (dsv3, qwen3)
        return 1.0
    L = cfg["num_hidden_layers"]
    L_dense = cfg.get("first_k_dense_replace", 0)
    L_sparse = L - L_dense
    full_dim = (cfg.get("kv_lora_rank", 0) or 0) + cfg.get("qk_rope_head_dim", 0)
    selected_frac = topk / ctx                              # top-k tokens of full ctx
    indexer_frac = (INDEXER_COMPRESSED_DIM
                    / (INDEXER_BLOCK_SIZE * (full_dim or 1)))  # block-compressed scoring
    # sparse layers constitute ~(L_sparse/L) of the overflow KV (dense KV cached)
    return (L_sparse / L) * (selected_frac + indexer_frac)


def expert_read_fraction(model):
    """Per-token uncached fraction of expert-WEIGHT overflow READ (MoE).

    Each token routes to top-k of n_experts; fraction of expert weights accessed
    per token = topk/n_experts (glm/dsv3 8/256=0.031, qwen3 8/128=0.0625). 0 for
    non-MoE. This is the expert-weight ANALOG of sparse_read_fraction: experts
    overflow HBM at small tp_d and are read per-token (cacheable, see HOT_EXPERT_FRAC).
    """
    import json
    try:
        cfg = json.load(open(f"{REPO}/configs/model_configs/{model}/config.json"))
    except FileNotFoundError:
        return 0.0
    n_exp = cfg.get("n_routed_experts") or cfg.get("num_experts") or 1
    if n_exp <= 1:
        return 0.0
    topk = cfg.get("num_experts_per_tok") or 8
    return topk / n_exp


def pool_bw_gbps(tier, nodes, fanout, D):
    """Aggregate pool read BW (GB/s), capped at the D GPUs' NVLink ingress.

    Media-bound (or leaf-fanout-bound) up to the fabric-bisection cap
    (D * 900 GB/s = the D H200 GPUs' aggregate NVLink recv ingress); beyond
    that the per-GPU recv rate saturates the drain. Matches the sim's
    per-GPU cap (gpu-cluster-sim.cc perGpuLinkGBps=900), so the analytical
    decode tax is consistent with the one-time kvload sim. R-Pool-10: was
    UNCAPPED (media*nodes) -> over-claimed BW past the knee."""
    media = PP.STORAGE_TIERS[tier]["read_bw_gbps"]
    bw = (media * nodes) if fanout == "sidecar" else (50.0 * nodes)
    return min(bw, D * H200_NVLINK_PER_GPU_GBPS)


def overflow_tax(model, ctx, batch, D, tp_d, tier, nodes, fanout, content):
    """Return (overflow_gb, decode_tax_total_us, ttft_tax_us, feasible, kv_read_frac, exp_read_frac).

    Splits the HBM overflow into (a) expert-WEIGHT overflow (weights incl experts
    don't fit HBM at small tp_d; read at expert rate topk/n_experts) and (b) KV
    overflow (read at the sparse-attention rate). Weights fill HBM first, KV
    overflows next. Pool service is gated by content: kv->KV pooled,
    experts/both->expert-weight pooled; the unpooled part pays the per-GPU PCIe
    cascade. At tp_d>=8 (glm) weights fit -> w_ov=0 -> expert term vanishes, so
    the committed KV-win configs are byte-identical to the pre-split model.
    """
    w, kv, needs, overflow, wfit = per_gpu_residency(model, ctx, batch, tp_d)
    # weights don't fit HBM: reject (admission) unless weight-offload enabled.
    # Under offload BOTH arms proceed (no-pool -> PCIe cascade, pool -> pool media)
    # so the pool-vs-no-pool comparison stays fair.
    if not wfit and not ALLOW_WEIGHT_OFFLOAD:
        return overflow, float("inf"), float("inf"), False, 1.0, 0.0
    if overflow <= 0:
        return 0.0, 0.0, 0.0, True, 1.0, 0.0
    # split: weights (incl experts) fill HBM first; KV overflows next
    w_hbm = min(w, HBM_GB)
    kv_hbm = min(kv, HBM_GB - w_hbm)
    w_ov = w - w_hbm            # expert-weight overflow (small tp_d only)
    kv_ov = kv - kv_hbm         # KV overflow
    kv_frac = sparse_read_fraction(model, ctx) * (1.0 - HOT_CACHE_FRAC)
    exp_frac = expert_read_fraction(model) * (1.0 - HOT_EXPERT_FRAC)
    kv_pooled = (content in ("kv", "both")) and tier != "none"
    exp_pooled = (content in ("experts", "both")) and tier != "none"
    pool_bw = pool_bw_gbps(tier, nodes, fanout, D) if tier != "none" else 0.0
    # Capacity gate (R-Pool-10): the pool must HOLD the D GPUs' aggregate pooled
    # overflow in its storage. kv_ov/w_ov are per-GPU; total = D * per_gpu.
    # If that exceeds nodes*capacity_gb the overflow can't be resident ->
    # infeasible (not merely slow). Previously un-gated -> capacity-infeasible
    # b128+ configs at low node counts were counted as feasible wins.
    if tier != "none":
        cap_gb = PP.STORAGE_TIERS[tier]["capacity_gb"] * nodes
        pooled_gb = 0.0
        if kv_pooled and kv_ov > 0:
            pooled_gb += D * kv_ov
        if exp_pooled and w_ov > 0:
            pooled_gb += D * w_ov
        if pooled_gb > cap_gb:
            return overflow, float("inf"), float("inf"), False, kv_frac, exp_frac
    per_token_us = 0.0
    ttft_us = 0.0
    # KV part
    if kv_ov > 0 and kv_frac > 0:
        kv_read = kv_ov * kv_frac                 # per-GPU read GB
        if kv_pooled:
            per_token_us += kv_read * D / pool_bw * 1e6      # pool serves D GPUs' aggregate
        else:
            u, _ = _cascade_read_us(kv_read)                 # per-GPU PCIe cascade
            if u is None:                                    # exceeds cascade capacity
                return overflow, float("inf"), float("inf"), False, kv_frac, exp_frac
            per_token_us += u
            ttft_us += u                                     # one-time host-DRAM spill (conservative: scaled)
    # expert-weight part
    if w_ov > 0 and exp_frac > 0:
        exp_read = w_ov * exp_frac                          # per-GPU expert-weight read GB
        if exp_pooled:
            per_token_us += exp_read * D / pool_bw * 1e6
        else:
            u, _ = _cascade_read_us(exp_read)
            if u is None:
                return overflow, float("inf"), float("inf"), False, kv_frac, exp_frac
            per_token_us += u
            ttft_us += u
    return overflow, per_token_us * DECODE_TOKENS, ttft_us, True, kv_frac, exp_frac


def load_g4():
    base = {}
    for r in csv.DictReader(open(G4_CSV)):
        if r.get("status") != "ok":
            continue
        k = (r["model"], r["context"], r["batch"], r["strategy"], r["spec_id"])
        base[k] = {"p_prefill_us": float(r["p_prefill_us"]),
                   "d_decode_us": float(r["d_decode_us"]),
                   "kv_us_g4": float(r["kv_us"]),
                   "replicas": int(r["replicas"])}
    return base


def main():
    from topo_grammar import enumerate_128gpu_specs
    g4 = load_g4()
    specs = {x.spec_id: x for x in enumerate_128gpu_specs(128) if x.feasible}
    rows_in = list(csv.DictReader(open(IN_CSV)))
    fields = rows_in[0].keys() if rows_in else []
    fields = list(fields) + [c for c in NEW_COLS if c not in fields]
    out = []

    # ---- 1. tax every existing point ----
    n_infeas = 0
    for r in rows_in:
        if r.get("status") != "ok":
            continue
        model, ctx, batch = r["model"], r["context"], int(r["batch"])
        strat, sid = r["strategy"], r["spec_id"]
        s = STRATEGIES.get(strat)
        if not s:
            continue
        D, tp_d = s["D"], s.get("tp_d", s["D"])
        tier = r["pool_tier"]
        nodes = int(r["pool_nodes"]) if tier != "none" else 0
        content = r["pool_content"]
        ov, dtax, ttax, feas, rfrac, efrac = overflow_tax(model, CONTEXTS[ctx], batch, D, tp_d,
                                                     tier, nodes, r["pool_fanout"], content)
        r["mem_overflow_gb"] = f"{ov:.3f}"
        r["mem_decode_tax_us"] = f"{dtax:.1f}"
        r["mem_ttft_tax_us"] = f"{ttax:.1f}"
        r["sparse_read_frac"] = f"{rfrac:.4f}"
        r["expert_read_frac"] = f"{efrac:.4f}"
        if not feas:
            n_infeas += 1
            r["status"] = "mem_infeasible"
            r["tgs_tok_s"] = "0.0"
            r["d_decode_us"] = str(float("inf"))
            r["interactivity_us"] = str(float("inf"))
            out.append(r)
            continue
        d_dec = float(r["d_decode_us"]) + dtax
        r["d_decode_us"] = f"{d_dec:.1f}"
        repl = int(r["replicas"])
        r["tgs_tok_s"] = f"{repl * batch * DECODE_TOKENS / (d_dec / 1e6):.1f}"
        inter = float(r["interactivity_us"]) + ttax
        r["interactivity_us"] = f"{inter:.1f}"
        out.append(r)

    # ---- 2. synthesize kv-pool points for non-pdsplit (gated-out) strats ----
    n_syn = 0
    seen = {(r["model"], r["context"], str(r["batch"]), r["strategy"], r["spec_id"],
             r["pool_tier"], str(r["pool_nodes"]), r["pool_fanout"], r["pool_content"])
            for r in out}
    for model in ["deepseek-v3", "glm-5.2", "qwen3-235b"]:
        for ctx in ["128k", "1m"]:
            for batch in SYNTH_BATCHES:
                for strat, s in STRATEGIES.items():
                    if s["P"] != s["D"]:
                        continue                      # pdsplit already kv-pooled
                    D, tp_d = s["D"], s.get("tp_d", s["D"])
                    # only synthesize if this strat actually overflows here
                    _, _, _, ov0, _ = per_gpu_residency(model, CONTEXTS[ctx], batch, tp_d)
                    if ov0 <= 0:
                        continue
                    for sid in TOPO_IDS:
                        bk = (model, ctx, str(batch), strat, sid)
                        if bk not in g4:
                            continue
                        base = g4[bk]
                        for tier in TIERS:
                            for nodes in POOL_NODES:
                                for fanout in FANOUTS:
                                    content = "kv"
                                    key = (model, ctx, str(batch), strat, sid,
                                           tier, str(nodes), fanout, content)
                                    if key in seen:
                                        continue
                                    ov, dtax, ttax, feas, rfrac, efrac = overflow_tax(
                                        model, CONTEXTS[ctx], batch, D, tp_d,
                                        tier, nodes, fanout, content)
                                    if not feas:
                                        continue
                                    d_dec = base["d_decode_us"] + dtax
                                    inter = base["p_prefill_us"] + base["kv_us_g4"] + ttax
                                    tgs = base["replicas"] * batch * DECODE_TOKENS / (d_dec / 1e6)
                                    # TCO: recompute (pool nodes add capex)
                                    sp = specs[sid]
                                    tco = PP.tco_cluster_usd(sp.N, sp.switch_count, nodes,
                                                             tier, sp.to_cost()["link_cost"], years=4)
                                    row = {f: "" for f in fields}
                                    row.update({
                                        "model": model, "spec_id": sid, "family": sp.family,
                                        "link_tech": sp.link_tech, "context": ctx, "batch": batch,
                                        "strategy": strat, "P": s["P"], "D": D,
                                        "replicas": s["replicas"],
                                        "pool_tier": tier, "pool_nodes": nodes,
                                        "pool_content": content, "pool_fanout": fanout,
                                        "p_prefill_us": f"{base['p_prefill_us']:.1f}",
                                        "expert_pool_us": "0.0",
                                        "kv_us": f"{base['kv_us_g4']:.1f}",
                                        "kv_status": "syn-analytical",
                                        "d_decode_us": f"{d_dec:.1f}",
                                        "interactivity_us": f"{inter:.1f}",
                                        "tgs_tok_s": f"{tgs:.1f}",
                                        "tco_usd": f"{tco['tco_usd']:.1f}",
                                        "cost_capex": f"{tco['capex_total']:.1f}",
                                        "status": "ok",
                                        "mem_overflow_gb": f"{ov:.3f}",
                                        "mem_decode_tax_us": f"{dtax:.1f}",
                                        "mem_ttft_tax_us": f"{ttax:.1f}",
                                        "sparse_read_frac": f"{rfrac:.4f}",
                                        "expert_read_frac": f"{efrac:.4f}",
                                    })
                                    out.append(row)
                                    n_syn += 1

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in out:
            w.writerow(r)
    print(f"in={len(rows_in)} taxed_out={len(out)} mem_infeasible={n_infeas} synthesized_kvpool={n_syn}")
    print(f"wrote {OUT_CSV}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--hot-cache-frac", type=float, default=0.0,
                    help="fraction of per-token sparse read served by hot HBM-cached working set")
    ap.add_argument("--hot-expert-frac", type=float, default=0.0,
                    help="fraction of per-token expert-weight read served by hot HBM-cached experts")
    ap.add_argument("--allow-weight-offload", type=int, default=0,
                    help="1=offload weights that don't fit HBM (no-pool PCIe / pool) instead of reject")
    ap.add_argument("--out", default=None, help="output CSV path (default: standard OUT_CSV)")
    a = ap.parse_args()
    if a.hot_cache_frac < 0 or a.hot_cache_frac > 1:
        sys.exit("--hot-cache-frac must be in [0,1]")
    if a.hot_expert_frac < 0 or a.hot_expert_frac > 1:
        sys.exit("--hot-expert-frac must be in [0,1]")
    HOT_CACHE_FRAC = a.hot_cache_frac      # module global used by overflow_tax
    HOT_EXPERT_FRAC = a.hot_expert_frac
    ALLOW_WEIGHT_OFFLOAD = a.allow_weight_offload
    if a.out:
        OUT_CSV = a.out
    main()
