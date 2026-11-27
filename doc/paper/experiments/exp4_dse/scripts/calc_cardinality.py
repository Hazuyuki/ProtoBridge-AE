#!/usr/bin/env python3
"""Exact factorial cardinality calculator for Exp 4 v2 DSE.

A "config" is a (topology, link_tech, vc_buf, llr_buf, reliability_policy,
pd_split, ber_vector) tuple. Model and batch are workload variants evaluated
per config, NOT part of the config.

BER is a per-tier vector: (ber_intra_node, ber_intra_rack, ber_inter_rack).
The allowed values for each tier depend on the link medium at that tier.
"""

from itertools import product
from collections import Counter

# Topologies — split by whether they have inter-rack links
DIRECT_CONNECT = ["3d_torus", "hypercube"]  # no switches, but links span intra-node/intra-rack/inter-rack tiers
INTER_RACK_TOPOS = [
    "hier_2level",     # NVSwitch + RoCE
    "hier_3level",     # NVSw + NVLink-XCCL + RoCE
    "fat_tree_k8",
    "dragonfly_plus",
    "leaf_spine",
    "multi_plane",
    "fullmesh_clos",
]
ALL_TOPOS = DIRECT_CONNECT + INTER_RACK_TOPOS  # 9

# Link tech for inter-rack — determines medium and allowed BER
# medium: "electrical" or "optical"
# protocol: "RoCEv2", "ICI", "XCCL"
LINK_TECH = {
    "roce_optical":   {"medium": "optical",   "protocol": "RoCEv2", "bw_gbps": 400},
    "ici_electrical": {"medium": "electrical", "protocol": "ICI",    "bw_gbps": 100},
    "xccl_optical":   {"medium": "optical",   "protocol": "XCCL",   "bw_gbps": 600},
}

# BER per tier — conditional on medium
BER_INTRA_NODE = [1e-15]  # electrical, <0.5m, effectively 0
BER_INTRA_RACK_ELEC = [1e-13, 1e-12, 1e-11]  # electrical, 0.5-2m
BER_INTER_RACK_ELEC = [1e-11, 1e-10]  # electrical, 2-10m
BER_INTER_RACK_OPT = [1e-9, 1e-8, 1e-7, 1e-6]  # optical, 10-100m

VC_BUF = [4, 16, 64, 256, 1024, 4096, 16384]  # KB (7 levels)
LLR_BUF = [4, 16, 64, 256]  # MB (4 levels)
REL_POLICY = ["no_fec_no_retry", "fec_only", "fec_llr_retry", "retry_only"]  # 4
PD_SPLIT = [0, 25, 50, 75, 100]  # % (5 levels)


# Direct-connect link-tech variants (v5: direct-connect can be electrical OR optical
# for inter-rack links, matching inter-rack topology semantics).
DIRECT_LINK_TECH = {
    "direct_electrical": {"medium": "electrical", "protocol": "NVLink",   "bw_gbps": 100},
    "direct_optical":   {"medium": "optical",   "protocol": "NVLink-O",  "bw_gbps": 200},
}

def ber_vector_for(topo, link_tech_name):
    """Return list of valid (ber_intra_node, ber_intra_rack, ber_inter_rack) tuples.

    v5: Direct-connect topologies (3D torus, hypercube) at 128 GPUs span multiple
    racks, so they use the full (intra_node, intra_rack, inter_rack) vector —
    same three tiers as inter-rack topologies. inter_rack is conditional on the
    direct-connect medium (electrical or optical).
    """
    if topo in DIRECT_CONNECT:
        lt = DIRECT_LINK_TECH[link_tech_name]
        inter_rack_bers = BER_INTER_RACK_OPT if lt["medium"] == "optical" else BER_INTER_RACK_ELEC
        vecs = []
        for bintra in BER_INTRA_NODE:
            for bintrarack in BER_INTRA_RACK_ELEC:
                for binterrack in inter_rack_bers:
                    vecs.append((bintra, bintrarack, binterrack))
        return vecs
    # Inter-rack topology
    lt = LINK_TECH[link_tech_name]
    inter_rack_bers = BER_INTER_RACK_OPT if lt["medium"] == "optical" else BER_INTER_RACK_ELEC
    vecs = []
    for bintra in BER_INTRA_NODE:
        for bintrarack in BER_INTRA_RACK_ELEC:
            for binterrack in inter_rack_bers:
                vecs.append((bintra, bintrarack, binterrack))
    return vecs


def count_configs():
    total = 0
    breakdown = Counter()
    for topo in ALL_TOPOS:
        if topo in DIRECT_CONNECT:
            for lt_name in DIRECT_LINK_TECH:
                ber_vecs = ber_vector_for(topo, lt_name)
                n = len(ber_vecs) * len(VC_BUF) * len(LLR_BUF) * len(REL_POLICY) * len(PD_SPLIT)
                breakdown[f"{topo}/{lt_name}"] = n
                total += n
        else:
            for lt_name in LINK_TECH:
                ber_vecs = ber_vector_for(topo, lt_name)
                n = len(ber_vecs) * len(VC_BUF) * len(LLR_BUF) * len(REL_POLICY) * len(PD_SPLIT)
                breakdown[f"{topo}/{lt_name}"] = n
                total += n
    return total, breakdown


if __name__ == "__main__":
    total, breakdown = count_configs()
    print(f"Total configs (excluding model/batch workload variants): {total:,}\n")
    print("Per-(topology, link_tech) breakdown:")
    for k, v in sorted(breakdown.items()):
        print(f"  {k:40s}: {v:>6,}")
    print(f"\nDirect-connect topologies: {sum(v for k,v in breakdown.items() if k.split('/')[0] in DIRECT_CONNECT):,}")
    print(f"Inter-rack topologies: {sum(v for k,v in breakdown.items() if k.split('/')[0] in INTER_RACK_TOPOS):,}")

    # Workload variants (not part of config, evaluated per config)
    models = 5  # 3 MoE + 2 dense
    batches = 4
    contexts = 2  # short + long
    seeds = 3
    print(f"\nWorkload variants per config: {models} models x {batches} batches x {contexts} contexts x {seeds} seeds = {models*batches*contexts*seeds}")
    print(f"Full ns-3 runs if all configs evaluated: {total * models * batches * contexts * seeds:,}")
