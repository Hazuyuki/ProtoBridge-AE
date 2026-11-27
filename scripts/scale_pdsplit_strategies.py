#!/usr/bin/env python3
"""Scale-aware PD-split + hybrid-parallelism strategy set for the scale-OE DSE.

Generalizes pdsplit_strategies.py (hardcoded N=128) to arbitrary N in
{128,256,512,1024}. A strategy fixes the prefill-pool size (P), decode-pool
size (D), attention tensor-parallel degree within each pool (tp_p, tp_d),
expert-parallel degree (ep), pipeline-parallel degree (pp), and the
data-parallel replication factor (replicas). Each (P,D,tp_p,tp_d,ep,pp,rep)
tuple is validity-checked.

WHY this un-collapses the inter-vs-tgs front (the scale-OE finding): at N>=512
interactivity is 99.9% the prefill AllReduce over the FULL N (x78 layers) ->
bisection-bound -> switched wins both axes -> front collapses to ~4 switched
points. PD-split makes the prefill AR run at the P-pool (or sharded by tp_p),
NOT full N -> interactivity decouples from the full-N bisection -> the front
spreads across strategies/topologies.

CORE_STRATS = strategies whose collectives are a single full-pool allreduce on
BOTH pools (tp_p==P, tp_d==D, ep==1, pp==1). These run in REAL ns-3 at the
D-pool size (decode AR is small, feasible). All others (EP/PP/internal-TP,
which add alltoall/p2p phases or shard the pool) use the topology-aware
surrogate for decode (per G4 convention).

tp_full (P=D=N) is the monolithic anchor: it REPRODUCES the collapsed baseline
(prefill spans all N) so the un-collapse is visible as the OTHER strategies
spreading away from it.
"""
import math


def _valid(P, D, tp_p, tp_d, ep, pp, rep, N):
    if P < 8 or D < 8:
        return False
    if tp_p > P or tp_d > D:
        return False
    if P % tp_p != 0 or D % tp_d != 0:
        return False
    if ep > 1 and pp > 1:                # don't combine EP and PP
        return False
    if ep > 1 and ep * tp_d > D:         # EP shards within non-TP decode ranks
        return False
    if pp > 1 and pp * tp_d > D:         # PP stages each tp_d-wide
        return False
    if P == D:                           # monolithic: pool reused, not disjoint
        if rep * P > N:
            return False
    else:                                # disaggregated: P,D disjoint pools
        if rep * (P + D) > N:
            return False
    return True


def _add(S, name, N, P, D, tp_p, tp_d, ep, pp, rep):
    if _valid(P, D, tp_p, tp_d, ep, pp, rep, N):
        S[name] = {"N": N, "P": P, "D": D, "tp_p": tp_p, "tp_d": tp_d,
                   "ep": ep, "pp": pp, "replicas": rep}


def scale_strategies(N):
    """~18 scale-aware strategies for cluster size N.

    At N=128 this reduces to (a superset of) the G4 pdsplit_strategies set:
    P in {8..120 step 8}, D=128-P, etc. At larger N the PD ratios scale with N
    (P=N/4, N/2, 3N/4) so the prefill pool STAYS a fixed fraction of the cluster.
    """
    S = {}
    half = N // 2
    # 1. monolithic anchor (prefill spans full N -> the collapsed baseline)
    _add(S, "tp_full", N, N, N, N, N, 1, 1, 1)
    # 2. PD ratios, full-pool TP, rep=1. P fixed-small (8/32/128) keeps prefill
    #    pool bounded as N grows -> interactivity decouples. Plus N-fraction
    #    ratios (N/4, N/2, 3N/4) for moderate-P 2D spread.
    for P in [8, 32, 128, N // 4, half, 3 * N // 4]:
        if P == N or P < 8:
            continue
        D = N - P
        _add(S, f"pd_{P}_{D}", N, P, D, P, D, 1, 1, 1)
    # 3. PD + DP replication (small disjoint pool, rep fills N) -> many replicas
    #    -> high TGS. pool sums in {16, 64} scaled to be meaningful at large N.
    for psize in [16, 64]:
        if psize > N:
            continue
        for P in [psize // 2, psize // 4]:
            if P < 8:
                continue
            D = psize - P
            rep = N // psize
            _add(S, f"pddp_{P}_{D}_x{rep}", N, P, D, P, D, 1, 1, rep)
    # 4. EP at P=D=N/2 (decode MoE expert dispatch): ep in {8, 32}
    if N % 2 == 0:
        for ep, tp in [(8, max(1, half // 8)), (32, max(1, half // 32))]:
            _add(S, f"ep{ep}_tp{tp}", N, half, half, 8, tp, ep, 1, 1)
    # 5. PP at P=D=N/2 (pipeline stage boundary): pp in {4, 16}
    if N % 2 == 0:
        for pp, tp in [(4, max(1, half // 4)), (16, max(1, half // 16))]:
            _add(S, f"pp{pp}_tp{tp}", N, half, half, 16, tp, 1, pp, 1)
    # 6. internal-TP monolithic (P=D=N, prefill AR sharded to small tp -> intra-
    #    node/intra-rack, decouples interactivity). tp in {8, 32}.
    for tp in [8, 32]:
        if N % tp == 0:
            _add(S, f"tp{tp}_full", N, N, N, tp, tp, 1, 1, 1)
    # 7. PD ratio + internal TP (sharded pool, single allreduce per pool)
    if half >= 16 and half % 32 == 0:
        _add(S, "pd_half_half_tp32", N, half, half, 32, 32, 1, 1, 1)
    return S


def core_strats(N):
    S = scale_strategies(N)
    return {k for k, v in S.items()
            if v["tp_p"] == v["P"] and v["tp_d"] == v["D"]
            and v["ep"] == 1 and v["pp"] == 1}


if __name__ == "__main__":
    import sys
    for N in (128, 256, 512, 1024):
        S = scale_strategies(N)
        core = core_strats(N)
        print(f"\n=== N={N}: {len(S)} strategies ({len(core)} core) ===")
        for k, v in S.items():
            tag = "CORE" if k in core else "surr"
            print(f"  [{tag}] {k:22} P={v['P']:>4} D={v['D']:>4} "
                  f"tp_p={v['tp_p']:>3} tp_d={v['tp_d']:>3} ep={v['ep']:>2} "
                  f"pp={v['pp']:>2} rep={v['replicas']}")
