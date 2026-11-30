"""Topology families, endpoint limits and link parameters for collective latency estimates."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


LINK_TECH_MAP = {
    "direct_electrical": {"fabric": "NVLink", "bw_gbps": 100, "link_data_rate": 100},
    "direct_optical":    {"fabric": "NVLink", "bw_gbps": 200, "link_data_rate": 200},
    "roce_optical":      {"fabric": "RoCE",   "bw_gbps": 400, "link_data_rate": 400},
    "ici_electrical":    {"fabric": "ICI",    "bw_gbps": 100, "link_data_rate": 100},
    "xccl_optical":      {"fabric": "NVLink", "bw_gbps": 600, "link_data_rate": 600},
}

# ---------------------------------------------------------------------------
# Physical switch / fabric constraints (shipping ~2024-2026).
# Sources:
#   NVL72 = 72-GPU single non-blocking NVLink fabric (shipping max); NVL576 is
#     roadmap/not shipping -> beyond 72 GPUs no NVLink fabric, must use IB/Eth.
#     https://www.nvidia.com/en-us/data-center/gb200-nvl72/
#     https://www.nvidia.com/en-us/data-center/nvlink/
#   NVLS (NVSwitch in-network reduction) is valid ONLY within a single NVSwitch
#     domain (<=8 GPUs, single node). NCCL disables plain NVLS once the comm
#     spans >1 node; NVLSTree (<=72, NVL72) is a DIFFERENT algorithm.
#     https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html
#     NCCL src/graph/tuning.cc: (a==NCCL_ALGO_NVLS && comm->nNodes>1) disable=1
#   H200 per-GPU NVLink4 budget = 18 links (900 GB/s). A topology whose
#     per-GPU link demand exceeds 18 is unrealizable on H200.
#     https://www.nvidia.com/en-us/data-center/h200/
#   Single switch-ASIC radix = 64x800G (51.2T); largest shipping chassis ~576
#     ports (Arista 7800R3). A leaf/spine needing >576 ports/switch is not a
#     realizable single device.
#     https://www.broadcom.com/products/ethernet-connectivity/switching/strataxgs/bcm78900-series
#     https://www.arista.com/assets/data/pdf/Datasheets/7800R3-Data-Sheet.pdf
# ---------------------------------------------------------------------------
NVLINK_FABRIC_MAX_GPUS = 72          # NVL72 (shipping); >72 = no NVLink fabric
NVLS_DOMAIN_MAX_GPUS = 8             # single NVSwitch ASIC domain (intra-node)
NVLINKS_PER_GPU = 18                 # H200 NVLink4
SWITCH_CHASSIS_MAX_PORTS = 576       # largest shipping single-chassis radix

# Families that model a single-tier non-blocking NVLink/NVSwitch fabric (the
# only fabrics where NVLS / pool-invariant bisection apply). Beyond NVL72 these
# do not physically exist.
_NVLINK_FABRIC_FAMILIES = {"switched", "nvl72"}

# Direct-connect families where links_per_gpu is a connectivity DEMAND (not a
# free parameter) and must respect the 18-NVLink/GPU budget.
_DIRECT_NVLINK_FAMILIES = {"fullmesh", "2dfullmesh", "hypercube", "3d_torus",
                           "mesh2d", "ring", "multiplane", "switched", "nvl72"}

# Clos families subject to per-switch port-radix limits.
_CLOS_FAMILIES = {"leafspine", "3levelhier", "fattree", "dragonflyplus",
                  "2dfullmeshclos"}


def _clos_max_ports_per_switch(spec, N: int) -> int:
    """Worst-case per-switch port count for a Clos-family spec at N GPUs.
    A leaf carries N/num_leaf GPU downlinks + its uplinks to the upper tier."""
    fam = spec.family
    if fam == "railfattree":
        _, leaves, spines, cores, links = _rail_fattree_shape(spec, N)
        if cores:
            return max((spec.rail_nodes_per_leaf or 32) + 32, 64, spines)
        return max((spec.rail_nodes_per_leaf or 32) + spines * links,
                   leaves * links)
    if fam == "leafspine":
        return (N // max(1, spec.num_leaf)) + spec.num_spine
    if fam == "3levelhier":
        return (N // max(1, spec.num_leaf)) + spec.num_mid + spec.num_spine
    if fam == "fattree":
        return spec.radix or 8                 # k-ary fat-tree: each switch radix k
    if fam == "dragonflyplus":
        total_leaf = (spec.num_leaf or 8) * (spec.dfly_routers_per_group or 1)
        return (N // max(1, total_leaf)) + (spec.num_leaf or 8)
    if fam == "2dfullmeshclos":
        return (N // max(1, spec.num_racks)) + (spec.rack_rows or 4)
    return 0


def topo_feasible(spec, P: int, D: int, N: int) -> Tuple[bool, str]:
    """Physical feasibility of a PD-split config on topology `spec`.

    A config is INFEASIBLE when it demands a physically-nonexistent fabric or
    exceeds a hardware port budget. The PD-split pools (P prefill, D decode)
    are the binding constraint: each pool runs its own collective on the spec's
    fabric, so a pool larger than the fabric domain is impossible regardless of
    the cluster size N. Returns (ok, reason).

    NOTE: does NOT model the algorithm-validity of NVLS at pool > 8 (that is
    enforced in algo_selector.select_algorithm); this gate is only the hard
    fabric/port-budget kill.
    """
    fam = spec.family
    # 1. NVLink fabric domain: switched/nvl72 pools must fit in one NVLink
    #    fabric (<=NVL72=72). A 1024-GPU "switched" pool has no physical fabric.
    if fam in _NVLINK_FABRIC_FAMILIES:
        for pool, tag in ((P, "P"), (D, "D")):
            if pool > NVLINK_FABRIC_MAX_GPUS:
                return False, f"{fam} {tag}-pool {pool}>{NVLINK_FABRIC_MAX_GPUS} (no NVLink fabric)"
    # 2. Per-GPU NVLink budget (18 on H200). Connectivity-demand families whose
    #    links_per_gpu exceeds 18 are unrealizable (fullmesh@N>=19, multiplane-mp8).
    if fam in _DIRECT_NVLINK_FAMILIES and spec.links_per_gpu > NVLINKS_PER_GPU:
        return False, f"{fam} links_per_gpu {spec.links_per_gpu}>{NVLINKS_PER_GPU}"
    # 3. Clos per-switch port radix (chassis ceiling 576).
    if fam in _CLOS_FAMILIES:
        ports = _clos_max_ports_per_switch(spec, N)
        if ports > SWITCH_CHASSIS_MAX_PORTS:
            return False, f"{fam} per-switch ports {ports}>{SWITCH_CHASSIS_MAX_PORTS}"
    return True, ""


# ---------------------------------------------------------------------------
# Family table: 12 families, each reusing an existing ns-3 Build* function.
# Columns: (ns3_topology, embedding_schedule, is_switched, supports_nvls,
#           feasible_at_128, default_link_techs, hop_count_fn)
# hop_count = representative per-step hop count for the EMBEDDED collective
# (ring follows Gray-code/serpentine/NodeId-sorted order so consecutive ranks
# are physically local; tree follows a locality-bisected BST).
# ---------------------------------------------------------------------------
def _direct_hop(spec): return 1            # direct-connect: 1 hop to neighbor
def _switched_hop(spec): return 1          # NVSwitch: 1 hop end-to-end
def _leaftier_hop(spec):
    # leafspine/hier3/fattree/dragonfly: ring is NodeId-sorted so same-leaf
    # ranks are contiguous (1 hop); one 2-hop jump per leaf transition.
    leaf = spec.num_leaf or 1
    N = spec.N
    steps = N - 1
    if steps <= 0: return 1
    inter = leaf                       # one inter-leaf jump per leaf
    avg = ((steps - inter) * 1 + inter * 2) / steps
    return max(1.0, avg)

FAMILIES: Dict[str, Tuple] = {
    # name: (ns3_topology, embedding, is_switched, supports_nvls, feasible, link_techs, hop_fn)
    "ring":            ("ring",              "identity",      False, False, True,  ["direct_electrical"],            _direct_hop),
    "fullmesh":        ("fullmesh",          "identity",      False, False, True,  ["direct_electrical"],            _direct_hop),
    "hypercube":       ("hypercube",         "gray_code",     False, False, True,  ["direct_electrical", "direct_optical"], _direct_hop),
    "3d_torus":        ("torus",             "serpentine",    False, False, False, ["direct_electrical", "direct_optical"], _direct_hop),
    "mesh2d":          ("mesh",              "serpentine",    False, False, True,  ["direct_electrical", "direct_optical"], _direct_hop),
    "2dfullmesh":      ("2dfullmesh",        "snake",         False, False, True,  ["direct_electrical", "direct_optical"], _direct_hop),
    "switched":        ("switched",          "nodeid_sorted", True,  True,  True,  ["xccl_optical"],                  _switched_hop),
    "nvl72":           ("nvl72",             "nodeid_sorted", True,  False, True,  ["xccl_optical"],                  _switched_hop),
    "multiplane":      ("multiplane",        "nodeid_sorted", True,  False, True,  ["xccl_optical"],                  _switched_hop),
    "leafspine":       ("leafspine",         "nodeid_sorted", False, False, True,  ["xccl_optical", "roce_optical"],  _leaftier_hop),
    "3levelhier":      ("3levelhierarchical","nodeid_sorted", False, False, True,  ["xccl_optical", "roce_optical"],  _leaftier_hop),
    "fattree":         ("fattree",           "nodeid_sorted", False, False, True,  ["xccl_optical", "roce_optical"],  _leaftier_hop),
    "dragonflyplus":   ("dragonflyplus",     "nodeid_sorted", False, False, True,  ["xccl_optical", "roce_optical"],  _leaftier_hop),
    "2dfullmeshclos":  ("2dfullmeshclos",    "nodeid_sorted", False, False, True,  ["xccl_optical", "roce_optical"],  _leaftier_hop),
    "railfattree":     ("railfattree",      "nodeid_sorted", False, False, True,  ["xccl_optical"], _leaftier_hop),
}
# Note: 14 rows above; the "12 families" in the plan collapses ring+fullmesh as
# trivial direct baselines. We keep all 14 for completeness.


def _rail_fattree_shape(spec, N=None):
    """Rail geometry shared by the serving and packet-validation adapters."""
    n = int(N or spec.N)
    rails = int(spec.rail_count or min(8, n))
    nodes_per_leaf = int(spec.rail_nodes_per_leaf or 32)
    leaves = rails * math.ceil(math.ceil(n / rails) / nodes_per_leaf)
    cores = int(spec.rail_num_core or (leaves // 2 if n > 2048 else 0))
    spines = int(spec.num_spine or next(
        (value for value in (4, 8, 16, 32) if value >= math.ceil(leaves / 2)), 32))
    if cores:
        spines = int(spec.num_spine or leaves)
    links = int(spec.rail_links_per_spine or max(1, 32 // spines))
    return rails, leaves, spines, cores, links


@dataclass
class TopoSpec:
    """One concrete interconnect configuration at N GPUs."""
    spec_id: str
    family: str            # grammar family key (FAMILIES)
    ns3_topology: str = ""      # --topology= value (set by finalize)
    link_tech: str = ""
    N: int = 128
    # Builder params (only the ones relevant to this family are set):
    dims: Tuple[int, ...] = ()            # torus/mesh/2dfullmesh (rows,cols,...)
    hypercube_dims: int = 0
    radix: int = 0                        # fattree
    num_leaf: int = 0                     # leafspine / hier3 / dragonfly groups
    num_spine: int = 0
    num_mid: int = 0                      # hier3 mid-tier
    num_planes: int = 0                   # multiplane / nvl72 switch planes
    num_racks: int = 0                    # 2dfullmeshclos
    rack_rows: int = 0
    rack_cols: int = 0
    links_per_gpu: int = 0
    dfly_routers_per_group: int = 0
    nvl72_gpus_per_group: int = 0
    rail_count: int = 0
    rail_nodes_per_leaf: int = 0
    rail_links_per_spine: int = 0
    rail_num_core: int = 0
    # Derived (filled by finalize):
    is_switched: bool = False
    supports_nvls: bool = False
    feasible: bool = True
    embedding: str = ""
    switch_count: int = 0
    bisection_bw_gbps: float = 0.0
    hop_count: float = 1.0
    bw_eff_gbps: float = 0.0

    def finalize(self):
        """Compute derived fields after all builder params are set."""
        f = FAMILIES[self.family]
        self.ns3_topology = f[0]
        self.embedding = f[1]
        self.is_switched = f[2]
        self.supports_nvls = f[3]
        self.feasible = f[4]
        if self.family == "railfattree":
            rails, leaves, spines, cores, links = _rail_fattree_shape(self, self.N)
            self.rail_count, self.num_leaf, self.num_spine = rails, leaves, spines
            self.rail_num_core, self.rail_links_per_spine = cores, links
        self.switch_count = self._switch_count()
        self.links_per_gpu = self.links_per_gpu or self._default_links_per_gpu()
        self.bisection_bw_gbps = self._bisection_bw()
        self.hop_count = float(f[6](self))
        # Effective per-GPU usable bandwidth (GB/s) = min(links_per_gpu * per-link,
        # bisection cap). per-link BW from link_tech.
        per_link_gbps = LINK_TECH_MAP[self.link_tech]["bw_gbps"]
        self.bw_eff_gbps = min(self.links_per_gpu * per_link_gbps,
                               max(self.bisection_bw_gbps, per_link_gbps))
        return self

    # ---- builder-param derivation ------------------------------------------
    def _switch_count(self) -> int:
        fam = self.family
        if fam in ("ring", "fullmesh", "hypercube", "3d_torus", "mesh2d", "2dfullmesh"):
            return 0  # direct-connect, no switch ASIC
        if fam == "switched":
            return 18  # NVL72-style: 18 NVSwitch ASICs for full non-blocking 128-GPU
        if fam == "nvl72":
            return self.num_planes or 18
        if fam == "multiplane":
            return self.num_planes or 4
        if fam == "leafspine":
            return (self.num_leaf or 8) + (self.num_spine or 8)
        if fam == "3levelhier":
            return (self.num_leaf or 8) + (self.num_mid or 4) + (self.num_spine or 8)
        if fam == "fattree":
            # k-ary fat tree: 5k^2/4 switches for k-ary... approximate by radix.
            k = self.radix or 8
            return max(1, (5 * k * k) // 4)
        if fam == "dragonflyplus":
            return (self.num_leaf or 8) + (self.num_leaf or 8) * 4  # leaf + global
        if fam == "2dfullmeshclos":
            return (self.num_racks or 8) + (self.rack_rows or 4)
        if fam == "railfattree":
            _, leaves, spines, cores, _ = _rail_fattree_shape(self, self.N)
            return leaves + spines + cores
        return 0

    def _default_links_per_gpu(self) -> int:
        fam = self.family
        if fam == "hypercube": return self.hypercube_dims or 7
        if fam == "3d_torus": return 6           # 3 dims * 2 directions
        if fam == "mesh2d": return 4             # 2 dims * 2 directions (no wrap)
        if fam == "2dfullmesh": return 4
        if fam == "ring": return 2
        if fam == "fullmesh": return self.N - 1  # full mesh: N-1 links/GPU
        if fam == "switched": return 18
        if fam == "nvl72": return self.num_planes or 18
        if fam == "multiplane": return (self.num_planes or 4) * 4
        if fam == "leafspine": return 8
        if fam == "3levelhier": return 8
        if fam == "fattree": return self.radix or 8
        if fam == "dragonflyplus": return 8
        if fam == "2dfullmeshclos": return 8
        if fam == "railfattree": return 1
        return 1

    def _bisection_bw(self) -> float:
        """Bisection bandwidth (GB/s) — used for cost-goodput sanity, not the
        per-step surrogate (which uses bw_eff_gbps + hop_count)."""
        per_link = LINK_TECH_MAP[self.link_tech]["bw_gbps"]
        lpg = self.links_per_gpu
        fam = self.family
        if fam in ("fullmesh", "switched", "nvl72"):
            return self.N * lpg * per_link / 2  # full bisection
        if fam == "hypercube":
            return self.N * per_link / 2         # 1 dim cut
        if fam in ("3d_torus", "mesh2d", "2dfullmesh"):
            # cut across the smallest dimension
            dims = [d for d in self.dims if d > 0] or [1]
            smallest = min(dims)
            cut_gpus = self.N // smallest
            return cut_gpus * per_link / 2
        if fam == "ring":
            return 2 * per_link                  # cut = 2 links
        if fam == "railfattree":
            return self.N * lpg * per_link / 2
        # leafspine/hier/fattree/dragonfly/clos: bisection ~ inter-tier links
        return self.N * lpg * per_link / 8

    # ---- export ------------------------------------------------------------
    def to_ns3_cli(self, num_gpus: Optional[int] = None) -> List[str]:
        """Emit the ns-3 CLI args for this spec (topology + params + link tech).

        Returns just the topology-specific args; callers add collective/size/
        protocol/reliability flags.
        """
        N = num_gpus or self.N
        lt = LINK_TECH_MAP[self.link_tech]
        args = [f"--numGpus={N}", f"--topology={self.ns3_topology}",
                f"--fabricType={lt['fabric']}", f"--bandwidth={lt['bw_gbps']}",
                f"--linkDataRate={lt['link_data_rate']}"]
        if self.links_per_gpu and self.ns3_topology in (
                "switched", "leafspine", "nvl72", "multiplane",
                "3levelhierarchical", "dragonflyplus"):
            args.append(f"--linksPerGpu={self.links_per_gpu}")
        if self.family == "hypercube":
            args.append(f"--hypercubeDims={self.hypercube_dims or 7}")
        elif self.family == "3d_torus":
            d = self.dims
            args += [f"--torusDimX={d[0]}", f"--torusDimY={d[1]}", f"--torusDimZ={d[2]}"]
        elif self.family == "mesh2d":
            args += [f"--meshRows={self.dims[0]}", f"--meshCols={self.dims[1]}"]
        elif self.family == "2dfullmesh":
            args += [f"--rackRows={self.dims[0]}", f"--rackCols={self.dims[1]}"]
        elif self.family == "fattree":
            args.append(f"--fattreeRadix={self.radix}")
        elif self.family == "leafspine":
            args += [f"--leafSwitches={self.num_leaf}", f"--spineSwitches={self.num_spine}"]
        elif self.family == "3levelhier":
            args += [f"--leafSwitches={self.num_leaf}",
                     f"--hier3MidSwitches={self.num_mid}",
                     f"--spineSwitches={self.num_spine}"]
        elif self.family == "nvl72":
            args += [f"--nvl72SwitchPlanes={self.num_planes}",
                     f"--nvl72GpusPerGroup={self.nvl72_gpus_per_group}"]
        elif self.family == "multiplane":
            args.append(f"--multiPlaneCount={self.num_planes}")
        elif self.family == "dragonflyplus":
            args += [f"--dflyGroups={self.num_leaf}",
                     f"--dflyRoutersPerGroup={self.dfly_routers_per_group}"]
        elif self.family == "2dfullmeshclos":
            args += [f"--numRacks={self.num_racks}",
                     f"--rackRows={self.rack_rows}", f"--rackCols={self.rack_cols}"]
        elif self.family == "railfattree":
            rails, _, spines, cores, links = _rail_fattree_shape(self, N)
            args += [f"--linksPerGpu={self.links_per_gpu}", f"--railCount={rails}",
                     f"--railNodesPerLeaf={self.rail_nodes_per_leaf or 32}",
                     f"--railSpineSwitches={spines}", f"--railLinksPerSpine={links}",
                     f"--railCoreSwitches={cores}"]
        # ring/fullmesh need no extra params.
        return args

    def rebuild_at(self, N):
        """Rebuild this topology for the active prefill or decode group.

        Return None when the family cannot realize the requested GPU count.
        """
        import math as _m
        fam = self.family
        kw = {}
        # Trivial families (no params): always feasible.
        if fam in ("ring", "fullmesh"):
            pass
        elif fam == "hypercube":
            if N & (N - 1) != 0:  # not a power of 2
                return None
            kw["hypercube_dims"] = max(1, int(_m.log2(N)))
        elif fam in ("3d_torus", "mesh2d", "2dfullmesh"):
            pairs = _factor_pairs(N)
            if not pairs:
                return None
            r, c = pairs[len(pairs) // 2]  # most square-ish
            if fam == "3d_torus":
                # need a triple; reuse dse_config_to_ns3 sizing
                if N == 128: kw["dims"] = (4, 4, 8)
                elif N == 64: kw["dims"] = (4, 4, 4)
                elif N == 32: kw["dims"] = (4, 4, 2)
                elif N == 16: kw["dims"] = (4, 2, 2)
                elif N == 8: kw["dims"] = (2, 2, 2)
                else:
                    return None  # no clean triple mapping for arbitrary N
            else:
                kw["dims"] = (r, c)
        elif fam == "switched":
            kw["links_per_gpu"] = self.links_per_gpu or 18
        elif fam == "nvl72":
            # group structure must divide N; keep planes, shrink group
            planes = self.num_planes or 18
            if N < 2:
                return None
            kw["num_planes"] = planes
            # Switch planes each connect all ranks; group size only has to
            # divide N. Small TP/EP groups keep the same planes and port rate.
            kw["nvl72_gpus_per_group"] = (max(1, N // planes) if N % planes == 0
                                            else _m.gcd(N, self.nvl72_gpus_per_group or 8))
            kw["links_per_gpu"] = planes
        elif fam == "multiplane":
            mp = self.num_planes or 4
            kw["num_planes"] = mp
            # links_per_gpu = mp planes x 4 links/plane; per-GPU port count is
            # constant across N (NOT topology-size-dependent). The old formula
            # (mp*4*N)//(self.N*mp) scaled it down to 4 at the base scale, violating
            # links_per_gpu >= num_planes -> NS_ABORT in BuildMultiPlane.
            kw["links_per_gpu"] = mp * 4
        elif fam == "leafspine":
            # Parametric at any N: num_leaf must divide N; lpg >= num_leaf and
            # lpg % num_leaf == 0. Use num_leaf=8 (divides 128/256/512/1024),
            # lpg=8. GPUs/leaf grows with N (16/32/64/128) -- a valid leaf-spine
            # whose bisection/cost scale with N.
            if N % 8: return None
            kw.update(num_leaf=8, num_spine=8, links_per_gpu=8)
        elif fam == "3levelhier":
            # num_leaf=8 divides all target scales; lpg=8 >= num_leaf.
            if N % 8: return None
            kw.update(num_leaf=8, num_mid=4, num_spine=8, links_per_gpu=8)
        elif fam == "fattree":
            kw["radix"] = self.radix or 8
        elif fam == "dragonflyplus":
            # totalLeaf = groups*rpg must divide N; lpg >= totalLeaf.
            # groups=8, rpg=1 -> totalLeaf=8 divides 128/256/512/1024.
            if N % 8: return None
            kw.update(num_leaf=8, dfly_routers_per_group=1, links_per_gpu=8)
        elif fam == "2dfullmeshclos":
            # effectiveNumGpus = rackRows*rackCols*numRacks. Use 8x8 racks
            # (64 GPUs/rack) -> num_racks = N//64 (2/4/8/16 at 128/256/512/1024).
            if N % 64: return None
            kw.update(num_racks=N // 64, rack_rows=8, rack_cols=8,
                      links_per_gpu=8)
        elif fam == "railfattree":
            rails = min(self.rail_count or 8, N)
            if N % rails:
                return None
            kw.update(rail_count=rails, rail_nodes_per_leaf=self.rail_nodes_per_leaf or 32,
                      links_per_gpu=self.links_per_gpu or 1)
        else:
            return None
        s = TopoSpec(spec_id=f"{self.spec_id}_n{N}", family=fam,
                     link_tech=self.link_tech, N=N, **kw)
        s.finalize()
        return s


# ---------------------------------------------------------------------------
# Enumeration of the 128-GPU spec space.
# ---------------------------------------------------------------------------
def _factor_pairs(n):
    """Distinct (a,b) factor pairs of n with a<=b, a>=2."""
    return [(a, n // a) for a in range(2, n + 1) if n % a == 0 and a <= n // a]


def _factor_triples(n):
    """Distinct sorted triples (a<=b<=c, each>=2) with a*b*c==n."""
    out = []
    for a in range(2, int(n ** (1 / 3)) + 2):
        if n % a: continue
        rem = n // a
        for b in range(a, int(math.isqrt(rem)) + 2):
            if rem % b: continue
            c = rem // b
            if b <= c:
                out.append((a, b, c))
    return out


def enumerate_128gpu_specs(N: int = 128) -> List[TopoSpec]:
    """Enumerate all TopoSpecs at N GPUs across the 14 families."""
    specs: List[TopoSpec] = []
    sid = 0

    def add(family, link_tech, **kw):
        nonlocal sid
        s = TopoSpec(spec_id=f"topo{sid:03d}", family=family,
                     link_tech=link_tech, N=N, **kw)
        s.finalize()
        specs.append(s)
        sid += 1

    # 1. ring
    add("ring", "direct_electrical")
    # 2. fullmesh
    add("fullmesh", "direct_electrical")
    # 3. hypercube (2^7=128)
    for lt in ("direct_electrical", "direct_optical"):
        add("hypercube", lt, hypercube_dims=7)
    # 4. 3d_torus (factor triples of 128, each dim>=2)
    for d in _factor_triples(N):
        for lt in ("direct_electrical", "direct_optical"):
            add("3d_torus", lt, dims=d)
    # 5. mesh2d (factor pairs)
    for r, c in _factor_pairs(N):
        for lt in ("direct_electrical", "direct_optical"):
            add("mesh2d", lt, dims=(r, c))
    # 6. 2dfullmesh (factor pairs)
    for r, c in _factor_pairs(N):
        for lt in ("direct_electrical", "direct_optical"):
            add("2dfullmesh", lt, dims=(r, c))
    # 7. switched (NVSwitch, link counts)
    for lpg in (8, 16, 18):
        add("switched", "xccl_optical", links_per_gpu=lpg)
    # 8. nvl72
    for planes, gpg in [(18, 8), (18, 16), (6, 16)]:
        add("nvl72", "xccl_optical", num_planes=planes, nvl72_gpus_per_group=gpg,
            links_per_gpu=planes)
    # 9. multiplane
    for mp in (2, 4, 8):
        add("multiplane", "xccl_optical", num_planes=mp, links_per_gpu=mp * 4)
    # 10. leafspine
    for leaf, spine in [(8, 8), (4, 16), (16, 4)]:
        for lt in ("xccl_optical", "roce_optical"):
            add("leafspine", lt, num_leaf=leaf, num_spine=spine, links_per_gpu=8)
    # 11. 3levelhierarchical
    for leaf, mid, spine in [(8, 4, 8), (4, 4, 16), (8, 8, 4)]:
        for lt in ("xccl_optical", "roce_optical"):
            add("3levelhier", lt, num_leaf=leaf, num_mid=mid, num_spine=spine,
                links_per_gpu=8)
    # 12. fattree (radix 8 -> 128 endpoints; also 16)
    for rad in (8, 16):
        for lt in ("xccl_optical", "roce_optical"):
            add("fattree", lt, radix=rad, links_per_gpu=rad)
    # 13. dragonflyplus
    for grp, rpg in [(8, 1), (4, 2), (16, 1)]:
        for lt in ("xccl_optical", "roce_optical"):
            add("dragonflyplus", lt, num_leaf=grp, dfly_routers_per_group=rpg,
                links_per_gpu=8)
    # 14. 2dfullmeshclos
    for racks, (rr, rc) in [(8, (4, 4)), (4, (2, 2)), (16, (4, 4))]:
        for lt in ("xccl_optical", "roce_optical"):
            add("2dfullmeshclos", lt, num_racks=racks, rack_rows=rr, rack_cols=rc,
                links_per_gpu=8)
    add("railfattree", "xccl_optical", rail_count=min(8, N),
        rail_nodes_per_leaf=32, links_per_gpu=1)
    return specs


def parametric_specs(N: int) -> List[TopoSpec]:
    """Scale-aware MULTI-VARIANT enumeration: several buildable parametric
    variants per family at N GPUs (vs enumerate_128gpu_specs which is N=128-
    hardcoded, vs rebuild_at which collapses each family to ONE variant).

    Each variant differs in a physical lever (mesh aspect ratio, switch radix,
    leaf/spine counts, plane count, links-per-gpu) -> distinct bisection/hop/
    cost -> DENSER Pareto fronts. Non-buildable variants are filtered by the
    runner's smoke-build step (returned rc!=ok), so a wrong guess here is a
    wasted cheap smoke run, not bogus data.
    """
    specs: List[TopoSpec] = []
    sid = 0

    def add(family, link_tech, **kw):
        nonlocal sid
        s = TopoSpec(spec_id=f"par{sid:03d}", family=family,
                     link_tech=link_tech, N=N, **kw)
        s.finalize()
        specs.append(s)
        sid += 1

    # 1. ring (trivial, 1 variant)
    add("ring", "direct_electrical")
    # 2. fullmesh (trivial, 1 variant; runner skips at N>=512)
    add("fullmesh", "direct_electrical")
    # 3. hypercube (power-of-2 only; dims=log2 N fixed by connectivity)
    if N & (N - 1) == 0:
        add("hypercube", "direct_electrical", hypercube_dims=int(math.log2(N)))
    # 4. mesh2d: ALL factor pairs (aspect ratio -> bisection spread)
    for r, c in _factor_pairs(N):
        add("mesh2d", "direct_electrical", dims=(r, c))
    # 5. 2dfullmesh: ALL factor pairs (many time out -> stuck filter, but the
    #    square-ish ones complete and give real points)
    for r, c in _factor_pairs(N):
        add("2dfullmesh", "direct_electrical", dims=(r, c))
    # 6. switched: NVSwitch port-radix sweep (lpg -> bisection/cost spread)
    for lpg in (8, 16, 18):
        add("switched", "xccl_optical", links_per_gpu=lpg)
    # 7. nvl72: switch-plane count sweep (gpg derived per rebuild_at rule)
    for planes in (6, 18):
        if N % planes and N % 8:
            continue   # rebuild_at infeasibility rule
        gpg = N // planes if N % planes == 0 else 8
        add("nvl72", "xccl_optical", num_planes=planes,
            nvl72_gpus_per_group=gpg, links_per_gpu=planes)
    # 8. multiplane: plane-count sweep (lpg = mp*4 constant)
    for mp in (2, 4, 8):
        add("multiplane", "xccl_optical", num_planes=mp, links_per_gpu=mp * 4)
    # 9. fattree: radix sweep (overprovisioned radix builds fine; capacity
    #    mis-sized ones filtered by smoke)
    for rad in (8, 16, 32):
        add("fattree", "xccl_optical", radix=rad, links_per_gpu=rad)
    # 10. leafspine: num_leaf divisor of N (lpg=num_leaf keeps lpg>=num_leaf and
    #     lpg%num_leaf==0 per the leafspine builder constraint); num_spine sweep
    #     gives cost-axis spread (switch_count = num_leaf+num_spine).
    for leaf in [d for d in (8, 16, 32) if N % d == 0]:
        for spine in (4, 8, 16, 32):
            add("leafspine", "xccl_optical", num_leaf=leaf, num_spine=spine,
                links_per_gpu=leaf)
    # 11. 3levelhier: num_leaf divisor; mid/spine sweep (builds reliably at
    #     1024 -> densifies the scale-sparsest figure)
    for leaf in [d for d in (8, 16, 32) if N % d == 0]:
        for mid in (4, 8):
            for spine in (8, 16, 32):
                add("3levelhier", "xccl_optical", num_leaf=leaf, num_mid=mid,
                    num_spine=spine, links_per_gpu=leaf)
    # 12. dragonflyplus: groups divisor of N, rpg sweep (lpg>=totalLeaf=groups*rpg)
    for grp in [d for d in (8, 16, 32) if N % d == 0]:
        for rpg in (1, 2):
            tot = grp * rpg
            add("dragonflyplus", "xccl_optical", num_leaf=grp,
                dfly_routers_per_group=rpg, links_per_gpu=max(8, tot))
    # 13. 2dfullmeshclos: rack-grid sweep (N must divide rack grid product)
    for (rr, rc) in [(4, 4), (8, 8), (2, 8), (4, 8)]:
        g = rr * rc
        if N % g:
            continue
        add("2dfullmeshclos", "xccl_optical", num_racks=N // g,
            rack_rows=rr, rack_cols=rc, links_per_gpu=8)
    if N % min(8, N) == 0:
        add("railfattree", "xccl_optical", rail_count=min(8, N),
            rail_nodes_per_leaf=32, links_per_gpu=1)
    return specs
