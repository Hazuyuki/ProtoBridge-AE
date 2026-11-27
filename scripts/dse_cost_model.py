#!/usr/bin/env python3
"""DSE cost model: hardware cost per config.

Cost components:
  - Switches: per-switch ASIC cost (NVSwitch $8K, spine/Ethernet $4K)
  - Links: per-link transceiver + cable cost (electrical $200, optical $1.5K)
  - Buffers: VC buffer (per-GPU SRAM) + LLR buffer (per-switch DRAM)
  - GPUs: 128 × $30K (constant across configs, omitted from marginal cost)

All costs in USD. Marginal cost (excludes GPU cost which is constant).

Reference costs (2025-2026 datacenter pricing):
  - NVSwitch ASIC: $8,000 (B100/B200 NVSwitch tray)
  - Ethernet/spine switch: $4,000 (100G/400G switch)
  - NVLink electrical cable (<=2m): $200
  - Optical transceiver + cable (10-100m): $1,500
  - SRAM (VC buffer): $1/MB (on-die, premium)
  - DRAM (LLR buffer): $0.02/MB (HBM3 pricing)
"""
from collections import OrderedDict

# Switch and per-GPU link counts follow the 128-GPU "Topology axis" table
# introduced in commit dd5ae2fe494a.
TOPO_PARAMS = {
    "hier_2level":     {"switches": 18 + 8,  "links_per_gpu": 18 + 8,  "intra_elec_links": 18, "inter_links": 8,  "switch_type": "mixed"},
    "hier_3level":     {"switches": 18 + 16 + 8, "links_per_gpu": 18 + 4 + 8, "intra_elec_links": 18, "inter_links": 4 + 8, "switch_type": "mixed"},
    "fat_tree_k8":     {"switches": 80,       "links_per_gpu": 8,  "intra_elec_links": 8,  "inter_links": 0,  "switch_type": "eth"},
    "dragonfly_plus":  {"switches": 8 + 32,   "links_per_gpu": 12, "intra_elec_links": 8,  "inter_links": 4,  "switch_type": "eth"},
    "leaf_spine":      {"switches": 12,       "links_per_gpu": 16, "intra_elec_links": 8,  "inter_links": 8,  "switch_type": "eth"},
    "multi_plane":     {"switches": 0,        "links_per_gpu": 31 + 2, "intra_elec_links": 31, "inter_links": 2,  "switch_type": "none"},
    "fullmesh_clos":   {"switches": 16,       "links_per_gpu": 8,  "intra_elec_links": 7,  "inter_links": 1,  "switch_type": "eth"},
    "3d_torus":        {"switches": 0,        "links_per_gpu": 6,  "intra_elec_links": 6,  "inter_links": 0,  "switch_type": "none"},
    "hypercube":       {"switches": 0,        "links_per_gpu": 7,  "intra_elec_links": 7,  "inter_links": 0,  "switch_type": "none"},
}

NUM_GPUS = 128

# Unit costs (USD)
SWITCH_COST = {"nvsw": 8000, "eth": 4000, "mixed": 6000, "none": 0}
LINK_COST = {"electrical": 200, "optical": 1500}
VC_BUF_COST_PER_MB = 1.0      # SRAM
LLR_BUF_COST_PER_MB = 0.02    # DRAM

# Bufferless scale-up: memory lives in GPU HBM / host DRAM / SSD (via CPU) only —
# NO in-network switch LLR buffer. PD-split KV migrates to one of these tiers.
# Per-MB remote-pool cost (GPU HBM is already priced in the GPU, so marginal 0).
# scaleup_lpddr is the disaggregated scale-up pool reachable over the fabric
# (LPDDR); it is GATED OFF in the current DSE (callers do not select it), priced
# here for completeness so the tier is available when enabled.
MEM_TIER_COST_PER_MB = {"gpu_hbm": 0.0, "host_dram": 0.02, "ssd": 0.0001,
                         "scaleup_lpddr": 0.005}
# Representative remote KV pool size (GB) at 100% PD-split (Llama-70B-scale).
KV_POOL_GB = 50.0


def config_cost(topo, link_tech, vc_buf_kb, llr_buf_mb, rel_policy, pd_pct, ber_vec,
                pd_mem_tier=None, bufferless=False):
    """Compute marginal hardware cost for a config.

    Args:
        topo: topology name (key in TOPO_PARAMS)
        link_tech: "roce_optical" | "ici_electrical" | "xccl_optical" |
                   "direct_electrical" | "direct_optical"
        vc_buf_kb: VC buffer size in KB per GPU
        llr_buf_mb: LLR buffer size in MB per switch (ignored when bufferless)
        rel_policy: reliability policy (affects LLR buffer allocation)
        pd_pct: PD-split % (affects memory endpoint cost, small)
        ber_vec: (intra_node, intra_rack, inter_rack) BER — not cost-relevant
        pd_mem_tier: None (legacy flat $2.5K) | "gpu_hbm" | "host_dram" | "ssd"
        bufferless: if True, drop all per-switch LLR DRAM (switches = ASIC +
                    minimal FIFO only); VC buffer (GPU HBM) is retained.

    Returns: dict with cost breakdown + total
    """
    params = TOPO_PARAMS[topo]
    num_switches = params["switches"]
    switch_type = params["switch_type"]

    # Switch cost
    sw_cost = num_switches * SWITCH_COST[switch_type]

    # Link cost: intra-node electrical + inter-rack (medium depends on link_tech)
    is_direct = topo in ("3d_torus", "hypercube")
    if is_direct:
        medium = "optical" if link_tech == "direct_optical" else "electrical"
        # Direct-connect: all links are inter-node, medium = link_tech medium
        # links_per_gpu includes all links (intra_node + intra_rack + inter_rack)
        total_links = NUM_GPUS * params["links_per_gpu"] // 2  # undirected
        link_cost = total_links * LINK_COST[medium]
    else:
        # Inter-rack topology: intra-node electrical + inter-rack per link_tech
        medium = "optical" if "optical" in link_tech else "electrical"
        intra_links = NUM_GPUS * params["intra_elec_links"] // 2
        inter_links = NUM_GPUS * params["inter_links"] // 2
        link_cost = intra_links * LINK_COST["electrical"] + inter_links * LINK_COST[medium]

    # Buffer cost: VC buffer (per-GPU SRAM, lives in GPU HBM) + LLR buffer
    # (per-switch DRAM, only if a retry policy allocates it AND not bufferless).
    vc_buf_mb = vc_buf_kb / 1024.0
    vc_cost = NUM_GPUS * vc_buf_mb * VC_BUF_COST_PER_MB

    if bufferless:
        # Bufferless scale-up: no in-network switch LLR DRAM. Reliability is
        # handled at GPU endpoints (GBN retry using GPU-HBM VC credits) and/or
        # switch-port FEC — neither needs switch-side buffer memory.
        llr_cost = 0.0
    elif "retry" in rel_policy:
        llr_cost = num_switches * llr_buf_mb * LLR_BUF_COST_PER_MB
    else:
        llr_cost = 0.0  # No LLR buffer if no retry

    # PD-split: remote memory endpoint cost.
    # Legacy (pd_mem_tier=None): flat $2.5K at 100% PD. Tier-aware: size the
    # remote pool to KV_POOL_GB and price at the tier's per-MB cost.
    if pd_mem_tier is None:
        pd_cost = pd_pct / 100.0 * 2500.0
    else:
        pool_mb = KV_POOL_GB * 1024.0 * (pd_pct / 100.0)
        pd_cost = pool_mb * MEM_TIER_COST_PER_MB.get(pd_mem_tier, 0.0)

    total = sw_cost + link_cost + vc_cost + llr_cost + pd_cost
    return {
        "switch_cost": sw_cost,
        "link_cost": link_cost,
        "vc_buf_cost": vc_cost,
        "llr_buf_cost": llr_cost,
        "pd_mem_cost": pd_cost,
        "total": total,
    }


if __name__ == "__main__":
    # Smoke test: print cost for a sample of configs
    print("=== Cost model smoke test ===")
    test_configs = [
        ("hier_2level", "roce_optical", 1024, 64, "fec_llr_retry", 50, (1e-15, 1e-12, 1e-8)),
        ("fat_tree_k8", "ici_electrical", 256, 16, "no_fec_no_retry", 0, (1e-15, 1e-13, 1e-11)),
        ("3d_torus", "direct_electrical", 4096, 256, "retry_only", 100, (1e-15, 1e-12, 1e-10)),
        ("multi_plane", "xccl_optical", 64, 4, "fec_only", 25, (1e-15, 1e-13, 1e-7)),
    ]
    print(f"{'topology':16s} {'link_tech':18s} {'vc_kb':>6s} {'llr_mb':>7s} {'rel':16s} {'pd%':>4s} {'total$':>10s}")
    for tc in test_configs:
        c = config_cost(*tc)
        print(f"{tc[0]:16s} {tc[1]:18s} {tc[2]:6d} {tc[3]:7d} {tc[4]:16s} {tc[5]:4d} {c['total']:10.0f}")
        print(f"                 switches=${c['switch_cost']:.0f} links=${c['link_cost']:.0f} "
              f"vc=${c['vc_buf_cost']:.0f} llr=${c['llr_buf_cost']:.0f} pd=${c['pd_mem_cost']:.0f}")
