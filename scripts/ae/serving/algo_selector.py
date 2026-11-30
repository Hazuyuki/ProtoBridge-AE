"""Resolve a collective algorithm using the same thresholds as the packet simulator."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Thresholds (must match scratch/gpu-cluster-sim.cc ResolveAutoAlgorithm).
# ---------------------------------------------------------------------------
MEDIUM = 1 << 26        # 64 MiB: below this -> tree (latency-bound)
NVLS_THRESH = 1 << 23   # 8 MiB: NVSwitch-assisted only worth it at/above this

# Plain NVLS (NVSwitch in-network reduction) is valid ONLY within a single
# NVSwitch domain = one NVSwitch ASIC = <=8 GPUs (single node). NCCL disables
# plain NVLS the moment the communicator spans >1 node
# (NCCL src/graph/tuning.cc: `a==NCCL_ALGO_NVLS && comm->nNodes>1 -> disable`).
# NVLSTree (a DIFFERENT algorithm, NCCL 2.18+, MNNVL/NVL72 <=72) extends the
# idea across nodes but is NOT modeled here; switched pools of 8<N<=72 fall
# through to tree (NVLSTree-conservative, pool-variant). Pools >72 have no
# NVLink fabric at all (topo_grammar.topo_feasible kills them).
#   https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html
NVLS_DOMAIN_MAX_GPUS = 8

# The SHARP/NVLS injector only runs on the single-NVSwitch `switched` fabric
# (BuildFullyConnected). nvl72/multiplane carry NVSwitch ASICs but their
# multi-plane routing breaks the injector's single-switch assumption, so the
# selector must NOT advertise nvls for them (auto would otherwise abort).
NVSWITCH_TOPOLOGIES = {"switched"}


def supports_nvls(topo) -> bool:
    """True if the NVLS/SHARP injector runs on this topology.

    Only the single-NVSwitch `switched` fabric is supported today; nvl72/
    multiplane carry NVSwitch ASICs but the injector's single-switch routing
    assumption breaks on multi-plane fabrics.
    """
    if topo is None:
        return False
    # Duck-type: a TopoSpec-like object exposes `supports_nvls`.
    if hasattr(topo, "supports_nvls"):
        return bool(getattr(topo, "supports_nvls"))
    # Bare string: family name.
    return topo in NVSWITCH_TOPOLOGIES


def select_algorithm(topo_spec, msg_bytes: int, N: int,
                     collective: str, trace_mode: bool = False) -> str:
    """Resolve the algorithm for one collective.

    Args:
        topo_spec: a TopoSpec, a family string, or None.
        msg_bytes: per-collective message size in bytes.
        N: number of GPUs.
        collective: allreduce / allgather / reducescatter / alltoall / etc.
        trace_mode: if True, the C++ trace factory will resolve `auto` itself
            per-phase; the Python side then only needs a label, and we return
            "auto" so the simulator does the per-phase split. Set False for
            single-shot / surrogate use where one concrete algo is needed.

    Returns:
        One of {auto, ring, tree, nvls, sharp, fullmesh}.
    """
    if trace_mode:
        return "auto"

    coll = (collective or "").lower()
    has_nvls = supports_nvls(topo_spec)
    size = int(msg_bytes)
    # Plain NVLS is valid only within a single NVSwitch domain (<=8 GPUs). For
    # switched pools of 8<N<=72 the realistic algorithm is NVLSTree (a tree of
    # NVLS multicast steps, pool-variant); we approximate it with `tree` here
    # so the latency grows with pool size instead of staying pool-invariant
    # (the prior unbounded-NVLS routing gave an unphysical NVLS floor for
    # 16/48/...-GPU switched pools, collapsing the inter-vs-tgs Pareto front).
    nvls_ok = has_nvls and N <= NVLS_DOMAIN_MAX_GPUS

    if coll in ("allgather", "reducescatter"):
        if nvls_ok and size >= NVLS_THRESH:
            return "nvls"
        return "ring"

    if coll == "allreduce":
        if nvls_ok and size >= NVLS_THRESH:
            return "nvls"
        # Tree wins for latency-bound small messages (far fewer steps).
        if size < MEDIUM:
            return "tree"
        return "ring"

    # alltoall / broadcast / reduce: ring is the only general injector.
    return "ring"
