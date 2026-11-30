"""Parallelism strategies for prefill and decode on a 128-GPU cluster."""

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
