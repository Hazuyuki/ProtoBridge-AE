#!/usr/bin/env python3
"""DSE surrogate enumeration: predict (latency, goodput, cost) for all 137,760 configs.

White-box surrogate model:
  latency = base_latency(topo, size, N=128, bw_eff)
            * credit_pressure(vc_buf)
            * reliability_factor(ber_vec, rel_policy, llr_buf)
            + pd_split_overhead(pd_pct, bw_eff)

  goodput = batch * tokens_per_iter / (latency + compute_time)

  cost = from dse_cost_model.config_cost()

Physical parameters calibrated from:
  - H200 NVLink microbench (24% MAPE, exp1_2)
  - B4 conformal set (16% MAPE at 8-GPU)
  - White-box model in doc/paper/experiments/whitebox_surrogate.py

Output: doc/paper/experiments/exp4_dse/surrogate_enumeration.csv
  One row per config: config_id, topology, link_tech, vc_buf_kb, llr_buf_mb,
  rel_policy, pd_pct, ber_intra_node, ber_intra_rack, ber_inter_rack,
  latency_us, goodput_tok_s, cost_usd
"""
from pathlib import Path
import csv, math, os, sys, time
from itertools import product
sys.path.insert(0, os.path.dirname(__file__))
from dse_cost_model import config_cost, TOPO_PARAMS, NUM_GPUS

OUT_CSV = str(Path(__file__).resolve().parents[1] / 'doc/paper/experiments/exp4_dse/surrogate_enumeration.csv')

# -----------------------------------------------------------------------------
# Config space (mirrors calc_cardinality.py)
# -----------------------------------------------------------------------------
DIRECT_CONNECT = ["3d_torus", "hypercube"]
INTER_RACK_TOPOS = [
    "hier_2level", "hier_3level", "fat_tree_k8", "dragonfly_plus",
    "leaf_spine", "multi_plane", "fullmesh_clos",
]
ALL_TOPOS = DIRECT_CONNECT + INTER_RACK_TOPOS

LINK_TECH = {
    "roce_optical":   {"medium": "optical",   "protocol": "RoCEv2", "bw_gbps": 400},
    "ici_electrical": {"medium": "electrical", "protocol": "ICI",    "bw_gbps": 100},
    "xccl_optical":   {"medium": "optical",   "protocol": "XCCL",   "bw_gbps": 600},
}
DIRECT_LINK_TECH = {
    "direct_electrical": {"medium": "electrical", "protocol": "NVLink",  "bw_gbps": 100},
    "direct_optical":    {"medium": "optical",   "protocol": "NVLink-O", "bw_gbps": 200},
}

BER_INTRA_NODE = [1e-15]
BER_INTRA_RACK_ELEC = [1e-13, 1e-12, 1e-11]
BER_INTER_RACK_ELEC = [1e-11, 1e-10]
BER_INTER_RACK_OPT = [1e-9, 1e-8, 1e-7, 1e-6]

VC_BUF = [4, 16, 64, 256, 1024, 4096, 16384]  # KB
LLR_BUF = [4, 16, 64, 256]  # MB
REL_POLICY = ["no_fec_no_retry", "fec_only", "fec_llr_retry", "retry_only"]
PD_SPLIT = [0, 25, 50, 75, 100]

# Representative workload for DSE: 256MB allreduce, batch=16, Llama-70B decode
DATA_SIZE_BYTES = 256 * 1024 * 1024  # 256MB allreduce
BATCH = 16
TOKENS_PER_ITER = 128  # tokens per forward pass
COMPUTE_TIME_US = 50000  # 50ms compute per iter (Llama-70B decode, batch=16)
KV_SIZE_BYTES = 8 * 1024 * 1024 * 1024  # 8GB KV cache for Llama-70B at 4k context

# Physical constants
SPRAY_CHUNK = 131072  # 128KB
SW_OVERHEAD_US = 15.0  # NCCL LL startup
LINK_LATENCY_NS = 400  # per-hop latency
BANDWIDTH_GBPS_REF = 850  # H200 NVLink reference (for topology scaling)

# Bufferless scale-up memory tiers for PD-split KV migration. NO in-network
# switch LLR — KV moves to GPU HBM (NVLink), host DRAM (PCIe/CXL), or SSD.
MEM_TIER_BW_GBPS = {"gpu_hbm": 900, "host_dram": 64, "ssd": 3}

# Per-topology alpha/beta for log2(latency) = alpha + beta * log2(size)
# Derived from B4 conformal calibration set (8-GPU, 850 GB/s H20 NVLink).
# B4 topologies: 3d_torus, fat_tree, hier_2level (1 leaf+1 spine), leaf_spine (2+2).
# For DSE topologies not in B4, map to the closest B4 topology.
TOPO_BASE_PARAMS = {
    # B4-calibrated (8-GPU, 850 GB/s, linksPerGpu=4)
    "3d_torus":       {"alpha": -10.43, "beta": 0.99, "collective": "ring", "steps_8": 14,  "steps_128": 254, "links_8": 6,  "links_128": 6},
    "hypercube":      {"alpha": -10.43, "beta": 0.99, "collective": "ring", "steps_8": 14,  "steps_128": 254, "links_8": 7,  "links_128": 7},
    "multi_plane":    {"alpha": -10.43, "beta": 0.99, "collective": "ring", "steps_8": 14,  "steps_128": 254, "links_8": 31, "links_128": 33},
    "hier_2level":    {"alpha":  -9.52, "beta": 0.85, "collective": "tree", "steps_8": 3,   "steps_128": 7,   "links_8": 4,  "links_128": 26},
    "hier_3level":    {"alpha":  -9.52, "beta": 0.85, "collective": "tree", "steps_8": 4,   "steps_128": 10,  "links_8": 4,  "links_128": 30},
    "fat_tree_k8":    {"alpha":  -9.97, "beta": 0.99, "collective": "tree", "steps_8": 3,   "steps_128": 7,   "links_8": 4,  "links_128": 8},
    "dragonfly_plus": {"alpha":  -9.19, "beta": 0.88, "collective": "tree", "steps_8": 4,   "steps_128": 10,  "links_8": 4,  "links_128": 12},
    "leaf_spine":     {"alpha":  -9.19, "beta": 0.88, "collective": "tree", "steps_8": 3,   "steps_128": 7,   "links_8": 4,  "links_128": 16},
    "fullmesh_clos":  {"alpha":  -9.97, "beta": 0.99, "collective": "tree", "steps_8": 3,   "steps_128": 7,   "links_8": 4,  "links_128": 8},
}

B4_BW_GBPS = 850.0  # H200 NVLink reference (B4 calibration)
B4_LINKS_PER_GPU = 4.0  # B4 used linksPerGpu=4 for switched topologies


def bw_eff_gbps(topo, link_tech):
    """Effective per-GPU bandwidth in GB/s, accounting for topology and link tech."""
    params = TOPO_PARAMS[topo]
    if topo in DIRECT_CONNECT:
        lt = DIRECT_LINK_TECH[link_tech]
    else:
        lt = LINK_TECH[link_tech]
    bw_per_link = lt["bw_gbps"] / 8.0  # GB/s
    links = params["links_per_gpu"]
    if params["inter_links"] > 0 and "optical" in link_tech:
        effective = bw_per_link * params["intra_elec_links"] + bw_per_link * params["inter_links"] / 2
    else:
        effective = bw_per_link * links
    return effective  # GB/s


def base_latency_us(topo, size_bytes, bw_gbps):
    """Predict base latency (us) for a collective on a topology at 128-GPU.

    Model: log2(latency) = alpha_128 + beta * log2(size) + bw_scale + link_scale

    alpha_128 = alpha_8 + log2(step_ratio)  (step_ratio = steps_128 / steps_8)
    bw_scale = log2(B4_BW / bw_eff)  (slower BW = higher latency)
    link_scale = log2(B4_links / links_128)  (more links = lower latency, capped)
    """
    p = TOPO_BASE_PARAMS[topo]
    step_ratio = p["steps_128"] / max(p["steps_8"], 1)
    alpha_128 = p["alpha"] + math.log2(step_ratio)

    # Bandwidth scaling: effective BW vs B4 reference
    # B4 used 850 GB/s per link * 4 links = 3400 GB/s aggregate
    # DSE: bw_gbps is already effective (aggregate per-GPU)
    b4_aggregate = B4_BW_GBPS  # B4 effective per-GPU BW (already accounts for 4 links)
    bw_scale = math.log2(b4_aggregate / max(bw_gbps, 1.0))

    # Link count scaling: more links = more parallelism = lower latency
    # B4 used 4 links; DSE topology uses links_128
    link_ratio = p["links_128"] / B4_LINKS_PER_GPU
    link_scale = math.log2(max(1.0 / link_ratio, 0.25))  # cap benefit at 4x

    log_lat = alpha_128 + p["beta"] * math.log2(size_bytes) + bw_scale + link_scale
    return 2 ** log_lat


def credit_pressure(vc_buf_kb):
    """Sliding-window flow control pressure factor.

    Phi = max(1, K_eff / cr) where cr = vc_buf / chunk_size.
    K_eff = min(K, BDP) where K = data*steps/(N*chunk), BDP = 65 (calibrated).
    For 256MB allreduce at 128 GPU: K ≈ 256MB*254/(128*128KB) ≈ 3969.
    """
    cr = max(vc_buf_kb * 1024 / SPRAY_CHUNK, 1.0)
    K = (DATA_SIZE_BYTES * 254) / (NUM_GPUS * SPRAY_CHUNK)  # ring step count
    BDP = 65.0
    K_eff = min(K, BDP)
    phi = max(1.0, K_eff / cr)
    return min(phi, 8.0)  # cap at 8x to prevent runaway


def post_fec_ber(ber, fec_enabled):
    """Post-FEC BER using RS(544,514,15) correction capability.

    RS(544,514,15) corrects up to t=15 symbols in a 544-symbol codeword.
    For BER below 1e-5, post-FEC BER is negligible (~1e-15).
    For BER above 1e-4, FEC is overwhelmed.
    """
    if not fec_enabled:
        return ber
    # Approximate: post-FEC BER ~ ber^2 * 1e3 (steep reduction below 1e-5)
    if ber < 1e-5:
        return max(ber * 1e-6, 1e-18)
    elif ber < 1e-4:
        return ber * 0.01
    else:  # FEC overwhelmed
        return ber * 0.5


def reliability_factor(ber_vec, rel_policy, llr_buf_mb, bufferless=False):
    """Latency multiplier from reliability overhead.

    ber_vec = (intra_node, intra_rack, inter_rack)
    rel_policy: no_fec_no_retry | fec_only | fec_llr_retry | retry_only

    Returns: (multiplier, effective_ber) where effective_ber is the post-mitigation BER

    bufferless: when True, there is no in-network switch LLR buffer, so
    fec_llr_retry collapses to fec_only (FEC at switch port, no switch-side
    retransmission). retry_only still works (GBN at GPU endpoint using
    GPU-HBM VC credits — no switch buffer needed).
    """
    # Bufferless: no switch LLR, so the LLR-retransmission policy degenerates
    # to FEC-only at the switch port.
    if bufferless and rel_policy == "fec_llr_retry":
        rel_policy = "fec_only"

    # Effective BER = max across tiers (worst tier dominates)
    ber_max = max(ber_vec)

    if rel_policy == "no_fec_no_retry":
        # No FEC, no retry: lost packets become permanent gaps but collective
        # still terminates (just with incomplete data). ns-3 data shows latency
        # stays ~1x base for BER up to 1e-7, rising to ~30x at BER 1e-9.
        if ber_max <= 1e-7:
            return 1.0, ber_max
        elif ber_max <= 1e-8:
            return 1.5, ber_max
        else:  # BER 1e-9+: significant slowdown but not full stall
            return 30.0, ber_max

    elif rel_policy == "fec_only":
        # FEC corrects most errors; stalls on uncorrectable
        eff_ber = post_fec_ber(ber_max, fec_enabled=True)
        if eff_ber > 1e-9:  # FEC overwhelmed
            return 10.0, eff_ber
        return 1.0, eff_ber

    elif rel_policy == "fec_llr_retry":
        # FEC + LLR retransmission: near-zero effective BER
        eff_ber = post_fec_ber(ber_max, fec_enabled=True)
        # LLR buffer size affects retransmission capacity
        llr_factor = max(1.0, 256.0 / max(llr_buf_mb, 1))  # smaller LLR = more pressure
        if eff_ber < 1e-9:
            return 1.0 + eff_ber * 1e6 * llr_factor, eff_ber
        return 2.0 * llr_factor, eff_ber

    elif rel_policy == "retry_only":
        # GBN retransmission: latency * (1 + K*p) where K = window size
        # K = 256 (typical GBN window for 256MB transfer)
        K = 256
        p = ber_max
        # For very high BER, GBN cascade amplifies
        cascade = 1.0 + K * p
        if p > 1e-5:
            cascade *= (1 + math.log10(p / 1e-5))  # cascade amplification
        return max(1.0, min(cascade, 50.0)), ber_max

    return 1.0, ber_max


def pd_split_overhead_us(pd_pct, bw_gbps, pd_mem_tier=None):
    """KV cache transfer time for PD-split.

    At pd_pct% remote: kv_size * pd_pct / bw. In the bufferless scale-up model
    the destination tier determines the BW: GPU HBM over NVLink (900 GB/s),
    host DRAM over PCIe/CXL (64 GB/s), or SSD (3 GB/s). When pd_mem_tier is
    None, fall back to the link-tech BW (legacy Phase-D behavior).
    """
    if pd_pct == 0:
        return 0.0
    kv_bytes = KV_SIZE_BYTES * (pd_pct / 100.0)
    if pd_mem_tier is None:
        bw = bw_gbps
    else:
        bw = MEM_TIER_BW_GBPS.get(pd_mem_tier, bw_gbps)
    # P2P transfer: bytes / (BW in bytes/us)
    bw_bytes_per_us = bw * 1e9 / 1e6  # GB/s -> bytes/us
    return kv_bytes / bw_bytes_per_us


def predict_config(topo, link_tech, vc_buf_kb, llr_buf_mb, rel_policy, pd_pct, ber_vec,
                   pd_mem_tier=None, bufferless=False):
    """Predict (latency_us, goodput_tok_s, cost_usd) for one config.

    bufferless: drop in-network switch LLR. reliability_factor then maps
    fec_llr_retry -> fec_only (no switch-side retransmission buffer; FEC at
    switch port + GBN retry at GPU endpoint using GPU-HBM VC credits).
    pd_mem_tier: PD-split KV destination tier (gpu_hbm/host_dram/ssd).
    """
    bw = bw_eff_gbps(topo, link_tech)
    base = base_latency_us(topo, DATA_SIZE_BYTES, bw)
    phi = credit_pressure(vc_buf_kb)
    rel_mult, eff_ber = reliability_factor(ber_vec, rel_policy, llr_buf_mb,
                                           bufferless=bufferless)
    pd_oh = pd_split_overhead_us(pd_pct, bw, pd_mem_tier=pd_mem_tier)

    latency = base * phi * rel_mult + pd_oh
    # Cap latency at sim time limit (1 hour) to prevent runaway
    latency = min(latency, 3.6e9)

    total_time = latency + COMPUTE_TIME_US
    goodput = BATCH * TOKENS_PER_ITER / (total_time / 1e6)  # tokens/sec
    if goodput < 0.01:
        goodput = 0.01

    cost = config_cost(topo, link_tech, vc_buf_kb, llr_buf_mb, rel_policy, pd_pct,
                       ber_vec, pd_mem_tier=pd_mem_tier, bufferless=bufferless)
    return latency, goodput, cost["total"]


def enumerate_all_configs():
    """Generate all 137,760 configs."""
    configs = []
    for topo in ALL_TOPOS:
        if topo in DIRECT_CONNECT:
            link_techs = list(DIRECT_LINK_TECH.keys())
        else:
            link_techs = list(LINK_TECH.keys())
        for lt in link_techs:
            # BER vector
            if topo in DIRECT_CONNECT:
                medium = DIRECT_LINK_TECH[lt]["medium"]
            else:
                medium = LINK_TECH[lt]["medium"]
            inter_rack_bers = BER_INTER_RACK_OPT if medium == "optical" else BER_INTER_RACK_ELEC
            ber_vecs = []
            for bn in BER_INTRA_NODE:
                for br in BER_INTRA_RACK_ELEC:
                    for bir in inter_rack_bers:
                        ber_vecs.append((bn, br, bir))
            for vc in VC_BUF:
                for llr in LLR_BUF:
                    for rel in REL_POLICY:
                        for pd in PD_SPLIT:
                            for ber in ber_vecs:
                                configs.append((topo, lt, vc, llr, rel, pd, ber))
    return configs


def main():
    configs = enumerate_all_configs()
    print(f"Enumerated {len(configs):,} configs")

    t0 = time.time()
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    fields = [
        "config_id", "topology", "link_tech", "vc_buf_kb", "llr_buf_mb",
        "rel_policy", "pd_pct", "ber_intra_node", "ber_intra_rack", "ber_inter_rack",
        "latency_us", "goodput_tok_s", "cost_usd",
    ]
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, (topo, lt, vc, llr, rel, pd, ber) in enumerate(configs):
            lat, gp, cost = predict_config(topo, lt, vc, llr, rel, pd, ber)
            cid = f"{topo}_{lt}_vc{vc}_llr{llr}_{rel}_pd{pd}_ber{ber[0]:.0e}_{ber[1]:.0e}_{ber[2]:.0e}"
            w.writerow({
                "config_id": cid,
                "topology": topo, "link_tech": lt,
                "vc_buf_kb": vc, "llr_buf_mb": llr,
                "rel_policy": rel, "pd_pct": pd,
                "ber_intra_node": ber[0], "ber_intra_rack": ber[1], "ber_inter_rack": ber[2],
                "latency_us": round(lat, 1), "goodput_tok_s": round(gp, 2),
                "cost_usd": round(cost, 0),
            })
            if (i + 1) % 20000 == 0:
                elapsed = time.time() - t0
                print(f"  [{i+1:,}/{len(configs):,}] {elapsed:.1f}s, "
                      f"ETA {elapsed/(i+1)*(len(configs)-i-1):.0f}s")

    elapsed = time.time() - t0
    print(f"\nDone: {len(configs):,} configs in {elapsed:.1f}s")
    print(f"Saved to {OUT_CSV}")

    # Quick stats
    import statistics
    rows = list(csv.DictReader(open(OUT_CSV)))
    lats = [float(r["latency_us"]) for r in rows]
    gps = [float(r["goodput_tok_s"]) for r in rows]
    costs = [float(r["cost_usd"]) for r in rows]
    print(f"\nLatency (us):  min={min(lats):.1f}  median={statistics.median(lats):.1f}  max={max(lats):.1f}")
    print(f"Goodput (t/s): min={min(gps):.2f}  median={statistics.median(gps):.2f}  max={max(gps):.2f}")
    print(f"Cost (USD):    min={min(costs):.0f}  median={statistics.median(costs):.0f}  max={max(costs):.0f}")


if __name__ == "__main__":
    main()
