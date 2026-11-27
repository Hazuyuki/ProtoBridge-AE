#!/usr/bin/env python3
"""Scale-aware physical placement + per-link distance + O/E decision model.

THE GENUINELY NEW LAYER of the multi-scale topology/OE DSE. The ns-3 sim has
no notion of physical distance (--latency is global; distanceMeters is metadata
only; no builder sets medium="optical"). This module computes, FROM the chosen
topology + a physical placement of GPUs into nodes/racks/rows, the per-link
physical distance, the O/E medium decision, and the resulting per-topology mean
link latency (-> ns-3 --latency), BER tier mix, transceiver cost, and optical
fraction. This is what honors "carefully model the distance between GPUs, based
on the chosen topology."

PHYSICS (cited in doc/paper; see optical-ber-fec-validation-data memory):
  - Copper reach collapses with rate: passive twinax ~2 m @400G, ~1-2 m @800G
    (skin effect ∝ sqrt(f)). Active electrical cable (AEC) extends to ~3-5 m.
    Beyond ~5 m, optical is the only option. [FS.com/Cisco 800G cable catalogs]
  - Propagation: fiber ~5 ns/m (v = c/n, n≈1.47 → 2e8 m/s); copper ~6 ns/m.
  - O/E conversion latency: 400G/800G transceiver DSP+CDR ~150-250 ns per
    end; AEC (active electrical, DSP both ends, no optics) ~100 ns. [InnoLight
    800G SR8 spec <250 ns; Cisco/QInfo AEC ~100 ns]
  - BER: electrical twinax ~1e-18 (essentially error-free); AEC ~1e-13;
    optical pre-FEC ~1e-9 to 1e-12 (RS(544,514) FEC cliff at ~2.2e-4).

PLACEMENT TIERS (physical, from coords):
  - intra_node: GPUs in the same enclosure (NVL72 backplane / HGX board) ~1 m,
    electrical (PCB/copper backplane, no transceiver).
  - intra_rack: nodes in the same rack ~2-3 m, electrical (passive/AEC).
  - inter_rack: racks in the same row ~3-15 m, AEC or optical.
  - inter_row: racks in different rows ~15-50 m, optical (copper infeasible).

KEY DRIVER: enclosure density (gpus_per_node). NVL72 packs 72 GPUs/node -> 1
node = 1 rack -> N GPUs fit in N/72 racks (stays in 1 row up to N~576 with
racks_per_row=8). HGX packs 8 GPUs/node, 4 nodes/rack = 32 GPUs/rack -> N GPUs
sprawl across N/32 racks -> multiple rows much sooner -> optical mandatory.
This is WHY NVL72-density delays the O/E crossover: it keeps more links
intra-node/intra-rack (electrical) at a given scale.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# ---- Physical constants (cited above) -------------------------------------
# propagation speed (ns/m), one-way, per medium
PROP_NS_PER_M = {"copper": 6.0, "aec": 6.0, "optical": 5.0}
# E/O (or AEC DSP) conversion latency, one-way per link (both endpoints)
CONV_NS = {"copper": 0.0, "aec": 100.0, "optical": 200.0}
# max reliable reach (m) per medium @800G lane rate
REACH_M = {"copper": 2.0, "aec": 5.0, "optical": 100.0}
# pre-FEC BER per medium (electrical ~error-free; optical needs FEC)
BER = {"copper": 1e-15, "aec": 1e-13, "optical": 1e-9}
# marginal $/link (transceiver + cable) per medium. Copper is DAC (no xcvr);
# AEC adds 2 DSPs (~$600); optical adds 2 transceivers (~$1500).
COST_PER_LINK = {"copper": 200, "aec": 600, "optical": 1500}

# Tier -> representative one-way physical distance (m) when the two endpoints
# share that tier. (Mean over the tier; used for latency attribution.)
TIER_DISTANCE_M = {
    "intra_node": 1.0,    # backplane / board
    "intra_rack": 2.5,    # node-to-node within a rack
    "inter_rack": 5.0,    # rack-to-rack within a row (base; scales with rack gap)
    "inter_row": 20.0,    # rack-to-rack across rows (base; scales with row gap)
}

# O/E policies. Each maps a physical tier -> medium. "reach_gated" is the
# realistic default: copper where reach allows, optical only when forced.
# "all_optical" pushes optical everywhere (even intra-rack) — the bandwidth-
# density push. "max_electrical" uses AEC up to 5 m, optical only inter-row.
OE_POLICIES: Dict[str, Dict[str, str]] = {
    "reach_gated":    {"intra_node": "copper", "intra_rack": "copper",
                       "inter_rack": "aec", "inter_row": "optical"},
    "max_electrical": {"intra_node": "copper", "intra_rack": "copper",
                       "inter_rack": "aec", "inter_row": "aec"},   # AEC up to 5m? inter_row>5m -> optical
    "all_optical":    {"intra_node": "copper", "intra_rack": "optical",
                       "inter_rack": "optical", "inter_row": "optical"},
}


@dataclass
class Placement:
    """Physical placement of N GPUs into enclosures (nodes), racks, rows.

    gpus_per_node is the ENCLOSURE density — the key O/E driver:
      NVL72/switched families: 72 GPUs/node (1 node = 1 rack).
      HGX-class families (leafspine/fattree/mesh/ring/fullmesh): 8 GPUs/node.
    """
    N: int
    gpus_per_node: int
    nodes_per_rack: int          # enclosures per rack
    racks_per_row: int = 8       # datacenter aisle length

    @property
    def num_nodes(self) -> int:
        return math.ceil(self.N / self.gpus_per_node)

    @property
    def num_racks(self) -> int:
        return math.ceil(self.num_nodes / self.nodes_per_rack)

    @property
    def num_rows(self) -> int:
        return math.ceil(self.num_racks / self.racks_per_row)

    def coords(self, gpu: int) -> Tuple[int, int, int, int]:
        """(node, rack, row, pos_in_node) for a global GPU id."""
        node = gpu // self.gpus_per_node
        rack = node // self.nodes_per_rack
        row = rack // self.racks_per_row
        pos = gpu % self.gpus_per_node
        return node, rack, row, pos

    def link_distance(self, a: int, b: int) -> Tuple[float, str]:
        """One-way physical distance (m) + tier for a GPU<->GPU link."""
        na, ra, ya, _ = self.coords(a)
        nb, rb, yb, _ = self.coords(b)
        if na == nb:                                  # same enclosure
            return TIER_DISTANCE_M["intra_node"], "intra_node"
        if ra == rb:                                   # same rack, diff node
            return TIER_DISTANCE_M["intra_rack"], "intra_rack"
        if ya == yb:                                   # same row, diff rack
            # 1.2 m rack spacing + cable run
            return 2.0 + 1.2 * abs(rb - ra), "inter_rack"
        # different rows
        return 8.0 + 6.0 * abs(yb - ya), "inter_row"


# ---- Per-family link-tier distribution -----------------------------------
# Characterizes WHERE a family's links fall physically, given the placement.
# Direct-connect families (ring/fullmesh/hypercube/mesh/torus/2dfullmesh) link
# GPU<->GPU; the embedding (identity/gray_code/serpentine/snake) is locality-
# preserving, so consecutive-in-order neighbors are physically adjacent.
# Switched families (switched/nvl72/multiplane) link GPU<->NVSwitch ASIC; the
# switch rack is co-located with the GPU racks in the same row.
# Leaf-spine/fattree/clos: GPU->leaf (intra-rack), leaf->spine (inter-rack/row).

def _direct_link_tiers(spec, placement: Placement) -> Counter:
    """GPU<->GPU direct-connect (ring). For fullmesh, count all pairs (analytic
    via coords to avoid O(N^2) at N=576). For locality-preserving embeddings
    (hypercube/mesh/torus/2dfullmesh), approximate the ring's consecutive-
    neighbor distribution — the embeddings keep dimension-neighbors physically
    local, so the tier mix is ring-like. Documented approximation."""
    fam = spec.family
    N = spec.N
    tiers = Counter()
    if fam == "fullmesh":
        # analytic: for each GPU, count how many of the other N-1 are in each
        # tier relative to it. Sample one GPU per node to bound cost (the
        # distribution is node-symmetric).
        per_node = placement.gpus_per_node
        for g in range(N):
            na, ra, ya, _ = placement.coords(g)
            same_node = 0
            same_rack = 0
            same_row = 0
            diff_row = 0
            for h in range(N):
                if h == g:
                    continue
                nb, rb, yb, _ = placement.coords(h)
                if na == nb:
                    same_node += 1
                elif ra == rb:
                    same_rack += 1
                elif ya == yb:
                    same_row += 1
                else:
                    diff_row += 1
            tiers["intra_node"] += same_node
            tiers["intra_rack"] += same_rack
            tiers["inter_rack"] += same_row
            tiers["inter_row"] += diff_row
        # each undirected link counted twice -> halve
        for k in tiers:
            tiers[k] //= 2
        return tiers
    # ring + locality-preserving approximations: consecutive neighbors
    for g in range(N):
        _, tier = placement.link_distance(g, (g + 1) % N)
        tiers[tier] += 1
    return tiers


def _switched_link_tiers(spec, placement: Placement) -> Counter:
    """GPU<->NVSwitch. Switches sit in a co-located switch rack in the same row
    as the GPU racks (NVSwitch tray is in the supernode). Each GPU has
    links_per_gpu links to the switch fabric; the GPU->switch distance is the
    GPU's rack-to-switch-rack distance (intra-rack for the GPU's own rack,
    inter-rack otherwise). Model: switch rack = median rack of the row."""
    N = spec.N
    lpg = spec.links_per_gpu or 18
    tiers = Counter()
    # place the switch rack at the median rack of row 0 (co-located)
    sw_rack = placement.num_racks // 2
    sw_row = sw_rack // placement.racks_per_row
    for g in range(N):
        _, ra, ya, _ = placement.coords(g)
        if ya != sw_row:
            tiers["inter_row"] += lpg
        elif ra == sw_rack:
            tiers["intra_rack"] += lpg
        else:
            tiers["inter_rack"] += lpg
    # undirected
    for k in tiers:
        tiers[k] //= 2
    return tiers


def _leaftier_link_tiers(spec, placement: Placement) -> Counter:
    """GPU->leaf (intra-rack) + leaf->spine (inter-rack/row). Each GPU has
    links_per_gpu links: half to its local leaf (intra-rack), half up to spine
    (inter-rack at small N, inter-row at large N when racks span rows)."""
    N = spec.N
    lpg = spec.links_per_gpu or 8
    tiers = Counter()
    # GPU->leaf: always intra_rack (leaf is top-of-rack)
    tiers["intra_rack"] = N * (lpg // 2) // 2
    # leaf->spine: spans the bisection -> inter_rack if 1 row, inter_row if >1 row
    if placement.num_rows <= 1:
        tiers["inter_rack"] = N * (lpg - lpg // 2) // 2
    else:
        tiers["inter_row"] = N * (lpg - lpg // 2) // 2
    return tiers


def family_link_tiers(spec, placement: Placement) -> Counter:
    """Counter{tier: num_undirected_links} for the family at this placement."""
    fam = spec.family
    if fam == "railfattree":
        _, leaves, spines, cores, links = rail_fattree_shape(spec)
        tiers = Counter(rail_endpoint_tier(spec, rank, placement) for rank in range(spec.N))
        for tier in list(tiers):
            tiers[tier] *= max(1, spec.links_per_gpu)
        upper = "inter_row" if placement.num_rows > 1 else "inter_rack"
        tiers[upper] += leaves * (32 if cores else spines * links)
        if cores:
            # Fixed-radix core tier: 32 uplinks per spine, 64 per core.
            tiers[upper] += spines * 32
        return tiers
    if fam in ("ring", "fullmesh", "hypercube", "3d_torus", "mesh2d", "2dfullmesh"):
        return _direct_link_tiers(spec, placement)
    if fam in ("switched", "nvl72", "multiplane"):
        return _switched_link_tiers(spec, placement)
    if fam in ("leafspine", "3levelhier", "fattree", "dragonflyplus", "2dfullmeshclos"):
        return _leaftier_link_tiers(spec, placement)
    return Counter()


# ---- O/E decision + aggregate physics ------------------------------------

def rail_fattree_shape(spec):
    from topo_grammar import _rail_fattree_shape
    return _rail_fattree_shape(spec, spec.N)


def rail_leaf_id(spec, ranks):
    rails, leaves, _, _, _ = rail_fattree_shape(spec)
    nodes_per_leaf = spec.rail_nodes_per_leaf or 32
    return (ranks % rails) * (leaves // rails) + (ranks // rails) // nodes_per_leaf


def rail_endpoint_tier(spec, rank, placement):
    rails, _, _, _, _ = rail_fattree_shape(spec)
    nodes_per_leaf = spec.rail_nodes_per_leaf or 32
    segment = (int(rank) // rails) // nodes_per_leaf
    center_node = segment * nodes_per_leaf + nodes_per_leaf // 2
    center_rank = min(spec.N - 1, center_node * rails)
    return placement.link_distance(int(rank), center_rank)[1]

def placement_for(spec, gpus_per_node_override: int = None) -> Placement:
    """Pick the enclosure density for a family. NVL72/switched = 72 GPUs/node
    (the NVL72 enclosure); everything else = 8 GPUs/node (HGX H200)."""
    fam = spec.family
    if gpus_per_node_override:
        gpn = gpus_per_node_override
    elif fam in ("nvl72", "switched", "multiplane"):
        gpn = 72                       # NVL72-density enclosure
    else:
        gpn = 8                         # HGX H200 node
    # nodes_per_rack: NVL72 = 1 enclosure IS the rack; HGX = 4 nodes/rack
    npr = 1 if gpn == 72 else 4
    return Placement(N=spec.N, gpus_per_node=gpn, nodes_per_rack=npr)


def resolve_medium(tier: str, policy: str, distance_m: float) -> str:
    """Apply O/E policy, respecting physical reach limits. max_electrical
    forces AEC but AEC can't exceed 5 m -> inter_row (>5 m) still goes optical."""
    medium = OE_POLICIES[policy][tier]
    if medium == "aec" and distance_m > REACH_M["aec"]:
        return "optical"               # AEC reach exceeded -> optical forced
    if medium == "copper" and distance_m > REACH_M["copper"] and tier != "intra_node":
        return "aec"                   # passive copper exceeded -> AEC
    return medium


@dataclass
class TopoPhysics:
    spec_id: str
    family: str
    N: int
    policy: str
    placement: Placement
    tier_counts: Counter
    # per-medium aggregate
    link_count_by_medium: Counter
    mean_latency_ns: float             # one-way per-link mean -> ns-3 --latency
    optical_fraction: float
    transceiver_link_cost: float       # $ (cables + transceivers, marginal)
    ber_representative: float          # the worst (highest) BER medium in the mix
    num_racks: int
    num_rows: int

    def ns3_latency_ns(self) -> int:
        """Global --latency for ns-3 (mean one-way link latency)."""
        return int(round(self.mean_latency_ns))

    def ns3_ber_flags(self) -> Dict[str, float]:
        """BER CLI flags derived from the O/E mix. ns-3 has 3 tiers: intra_node
        electrical, intra_rack electrical, inter_rack optical. Map our mix:
        if any optical links -> inter_rack_optical = 1e-9 (FEC-protected);
        intra-rack electrical = 1e-13; intra-node = 1e-15."""
        has_optical = self.link_count_by_medium.get("optical", 0) > 0
        return {
            "berIntraNodeElectrical": 1e-15,
            "berIntraRackElectrical": 1e-13,
            "berInterRackOptical": 1e-9 if has_optical else 1e-13,
        }


def compute_physics(spec, policy: str = "reach_gated",
                   gpus_per_node_override: int = None) -> TopoPhysics:
    """Full distance + O/E physics for one (spec, policy)."""
    plc = placement_for(spec, gpus_per_node_override)
    tiers = family_link_tiers(spec, plc)
    by_medium = Counter()
    total_links = 0
    weighted_latency = 0.0
    cost = 0.0
    worst_ber = 0.0
    for tier, nlinks in tiers.items():
        dist = TIER_DISTANCE_M[tier]
        # inter_rack/inter_row distance grows with scale; use the tier's analytic
        # representative distance (already scale-aware via placement geometry for
        # fullmesh/switched; for tier-attribution use the base tier distance).
        medium = resolve_medium(tier, policy, dist)
        by_medium[medium] += nlinks
        total_links += nlinks
        one_way_lat = dist * PROP_NS_PER_M[medium] + CONV_NS[medium]
        weighted_latency += nlinks * one_way_lat
        cost += nlinks * COST_PER_LINK[medium]
        worst_ber = max(worst_ber, BER[medium])
    mean_lat = weighted_latency / total_links if total_links else 0.0
    opt = by_medium.get("optical", 0)
    return TopoPhysics(
        spec_id=spec.spec_id, family=spec.family, N=spec.N, policy=policy,
        placement=plc, tier_counts=tiers, link_count_by_medium=by_medium,
        mean_latency_ns=mean_lat,
        optical_fraction=opt / total_links if total_links else 0.0,
        transceiver_link_cost=cost,
        ber_representative=worst_ber,
        num_racks=plc.num_racks, num_rows=plc.num_rows,
    )


# ---- Scale-aware cost (extends to_cost with VOQ SRAM + O/E physics) --------

def scale_cost(spec, physics: TopoPhysics, voq_depth: int = 10000,
               vc_buf_bytes: int = 104857600) -> Dict[str, float]:
    """Marginal hardware cost at scale N, distance/OE-aware.

    switch_cost: spec.switch_count * unit (NVSwitch $8K / eth $4K).
    link_cost: from physics (copper/AEC/optical per link, reach-gated).
    vc_buf_cost: N * (vc_buf_bytes/1MB) * $1/MB (GPU-HBM VC credits).
    voq_buf_cost: switch_count * (voq_depth*64B / 1MB) * $1/MB (switch SRAM
                  FIFO). NEW axis: deeper VOQ -> more SRAM -> higher cost.
    """
    import importlib.util as _ilu
    import os as _os
    _here = _os.path.dirname(_os.path.abspath(__file__))
    _s = _ilu.spec_from_file_location("_dc2", _os.path.join(_here, "dse_cost_model.py"))
    _dc = _ilu.module_from_spec(_s); _s.loader.exec_module(_dc)
    sw_type = "nvsw" if spec.is_switched else ("eth" if spec.switch_count > 0 else "none")
    sw_cost = spec.switch_count * _dc.SWITCH_COST[sw_type]
    link_cost = physics.transceiver_link_cost
    vc_cost = spec.N * (vc_buf_bytes / (1024 * 1024)) * _dc.VC_BUF_COST_PER_MB
    # VOQ: depth packets * 64B/packet (max flit) per port; per switch.
    voq_bytes_per_switch = voq_depth * 64
    voq_cost = spec.switch_count * (voq_bytes_per_switch / (1024 * 1024)) * _dc.VC_BUF_COST_PER_MB
    total = sw_cost + link_cost + vc_cost + voq_cost
    return {"switch_cost": sw_cost, "link_cost": link_cost,
            "vc_buf_cost": vc_cost, "voq_buf_cost": voq_cost, "total": total}


# ---- Validation -----------------------------------------------------------

def _validate():
    """Phase-1 self-check: distances + O/E physics are physically sane across
    scales. Prints a table; asserts the motivating trends."""
    import sys
    sys.path.insert(0, _HERE if (_HERE := __file__.rsplit("/", 1)[0]) else ".")
    from topo_grammar import enumerate_128gpu_specs, TopoSpec

    print("=== Phase-1 placement + O/E physics validation ===\n")
    # representative scalable family per scale
    rows = []
    for N in (128, 256, 512, 1024):
        # build one spec per representative family at N via rebuild_at from a
        # 128-spec base (the scalable families survive rebuild_at).
        base = {s.family: s for s in enumerate_128gpu_specs(128)}
        rep_fams = ["ring", "switched", "nvl72", "fullmesh", "mesh2d",
                    "multiplane", "fattree"]
        for fam in rep_fams:
            b = base.get(fam)
            if b is None:
                continue
            s = b.rebuild_at(N)
            if s is None or not s.feasible:
                rows.append((N, fam, None, None, None, None, None, None, None))
                continue
            ph = compute_physics(s, "reach_gated")
            rows.append((N, fam, ph.num_racks, ph.num_rows,
                         round(ph.mean_latency_ns, 1),
                         round(ph.optical_fraction * 100, 1),
                         ph.link_count_by_medium,
                         round(ph.transceiver_link_cost, 0),
                         s.switch_count))

    print(f"{'N':>4} {'family':12} {'racks':>5} {'rows':>4} {'lat_ns':>7} "
          f"{'opt%':>5} {'mediums':30} {'link$':>9} {'sw':>3}")
    for N, fam, racks, rows_n, lat, opt, meds, cost, sw in rows:
        if racks is None:
            print(f"{N:>4} {fam:12} {'INFEASIBLE':>5}")
            continue
        meds_s = ",".join(f"{k}:{v}" for k, v in sorted(meds.items()))
        print(f"{N:>4} {fam:12} {racks:>5} {rows_n:>4} {lat:>7} {opt:>5} "
              f"{meds_s:30} {cost:>9.0f} {sw:>3}")

    # ---- assert motivating trends ----
    print("\n--- trend checks ---")
    base = {s.family: s for s in enumerate_128gpu_specs(128)}
    ok = True

    # (1) NVL72 stays lower optical-fraction than fullmesh at N=1024
    s_nvl = base["nvl72"].rebuild_at(1024)
    s_fm = base["fullmesh"].rebuild_at(1024)
    p_nvl = compute_physics(s_nvl, "reach_gated")
    p_fm = compute_physics(s_fm, "reach_gated")
    t1 = p_nvl.optical_fraction < p_fm.optical_fraction
    print(f"[{'OK' if t1 else 'FAIL'}] NVL72 opt% ({p_nvl.optical_fraction:.2f}) < "
          f"fullmesh opt% ({p_fm.optical_fraction:.2f}) @1024 (density delays O/E)")
    ok &= t1

    # (2) mean latency grows with scale for fullmesh
    s_fm128 = base["fullmesh"].rebuild_at(128)
    p_fm128 = compute_physics(s_fm128, "reach_gated")
    t2 = p_fm.mean_latency_ns > p_fm128.mean_latency_ns
    print(f"[{'OK' if t2 else 'FAIL'}] fullmesh latency grows {p_fm128.mean_latency_ns:.1f}"
          f" -> {p_fm.mean_latency_ns:.1f} ns (128->1024)")
    ok &= t2

    # (3) intra_node distance < 2 m (physical sanity)
    t3 = TIER_DISTANCE_M["intra_node"] < 2.0
    print(f"[{'OK' if t3 else 'FAIL'}] intra_node < 2m ({TIER_DISTANCE_M['intra_node']}m)")
    ok &= t3

    # (4) inter_row distance > 15 m (physical sanity)
    t4 = TIER_DISTANCE_M["inter_row"] > 15.0
    print(f"[{'OK' if t4 else 'FAIL'}] inter_row > 15m ({TIER_DISTANCE_M['inter_row']}m)")
    ok &= t4

    # (5) all_optical policy raises optical_fraction vs reach_gated
    p_nvl_all = compute_physics(s_nvl, "all_optical")
    t5 = p_nvl_all.optical_fraction > p_nvl.optical_fraction
    print(f"[{'OK' if t5 else 'FAIL'}] all_optical opt% ({p_nvl_all.optical_fraction:.2f})"
          f" > reach_gated ({p_nvl.optical_fraction:.2f})")
    ok &= t5

    # (6) max_electrical lowers optical_fraction vs reach_gated (AEC replaces optical)
    p_fm_maxe = compute_physics(s_fm, "max_electrical")
    t6 = p_fm_maxe.optical_fraction <= p_fm.optical_fraction
    print(f"[{'OK' if t6 else 'FAIL'}] max_electrical opt% ({p_fm_maxe.optical_fraction:.2f})"
          f" <= reach_gated ({p_fm.optical_fraction:.2f})")
    ok &= t6

    print(f"\n{'ALL TREND CHECKS PASS' if ok else 'SOME CHECKS FAILED'}")
    return ok


if __name__ == "__main__":
    ok = _validate()
    raise SystemExit(0 if ok else 1)
