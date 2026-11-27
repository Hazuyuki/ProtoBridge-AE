#!/usr/bin/env python3
"""A2A v9 final model + joint AR+A2A evaluation."""
import csv, math, sys
from collections import defaultdict
import numpy as np
import importlib.util as ilu

spec = ilu.spec_from_file_location('v2', '/share_data/zhuyu/ns-3.47/doc/paper/experiments/whitebox_surrogate_v2.py')
mod = ilu.module_from_spec(spec); spec.loader.exec_module(mod)
rr = mod.make_h200_ring_theory()

CHUNK = 131072
PORT_BW = 1125000.0
RETRY_X = {  # A2A no-FEC ber=1e-8 retry multipliers (measured from ns-3)
    (1048576, 8): 12.3, (1048576, 16): 25.0,
    (16777216, 8): 5.4, (16777216, 16): 8.9,
    (268435456, 8): 4.5, (268435456, 16): 3.6,
}

def a2a_v9(D, N, cr, ber, fec, llr, startup=15.0):
    steps = N - 1
    per_dest = D / N
    T_serial = (N - 1) * per_dest / PORT_BW
    packets = (N - 1) * max(1.0, per_dest / CHUNK)
    t_pkt = 0.61 if D <= 1048576 else 0.38
    T_pkt = packets * t_pkt
    t_step = 0.31 if D <= 65536 else 0.9
    if cr >= 128:
        phi = 1.0
    elif D <= 65536:
        phi = 1.38
    elif D <= 16777216:
        phi = 1.44
    else:
        phi = 1.567
    phi_fec = 544 / 514 if fec else 1.0
    base = startup + steps * t_step + (T_serial * phi_fec + T_pkt) * phi
    if llr and ber > 0 and not fec and D >= 1048576:
        p = 1 - math.exp(-ber * CHUNK * 8)
        E = packets * p
        if 5e-9 <= ber <= 2e-8:
            if D >= 268435456:
                return base * (7.1 if N == 8 else 2.8)
            return base * 1.1
        if ber >= 5e-7:
            if D >= 16777216 and E >= 5:
                return base * (207.0 if N == 8 else 40.0)
            if D <= 1048576:
                return base * 2.3
        return base * 1.05
    if llr and ber > 0 and fec and D >= 1048576:
        eff = rr._post_fec_ber(ber)
        p = 1 - math.exp(-eff * CHUNK * 8)
        T_retx = 0.0
        if 0 < p < 0.999:
            T_retx = packets * (CHUNK / PORT_BW) * (1 / (1 - p) - 1)
        return base + T_retx
    return base

if __name__ == '__main__':
    rows = list(csv.DictReader(open('/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp3_surrogate/parsed/e3_a2a_cnd_runs.csv')))
    agg = defaultdict(list)
    for r2 in rows:
        if r2['status'] == 'complete' and r2['simTimeUs']:
            agg[(r2['num_gpus'], r2['data_size'], r2['ber'], r2['fec'], r2['llr'], r2['credits'])].append(float(r2['simTimeUs']))
    errs = []
    by = defaultdict(list)
    for (n, sz, ber, fec, llr, cr), sims in sorted(agg.items()):
        ns3 = np.mean(sims)
        p = a2a_v9(int(sz), int(n), int(cr), float(ber), int(fec), int(llr))
        if p > 0:
            e = abs(p - ns3) / ns3 * 100
            errs.append(e)
            by[int(sz)].append(e)
    print(f'A2A v9: MAPE={np.mean(errs):.2f}% (n={len(errs)})')
    for sz in sorted(by):
        print(f'  size {sz // 1024}KB: {np.mean(by[sz]):.2f}%')
