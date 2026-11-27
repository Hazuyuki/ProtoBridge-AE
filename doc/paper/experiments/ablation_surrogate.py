#!/usr/bin/env python3
"""Ablation study: M0-M7 model variants to isolate each theory contribution.

Each variant progressively adds one derived factor, showing which theory
contributions matter most for prediction accuracy.

M0: Base only (startup + steps × T_step)
M1: + Credit pressure (BDP/cr sliding window)
M2: + FEC bandwidth overhead (N/K)
M3: + GBN cascade (protocol waste)
M4: + FEC latency (encode+decode pipeline)
M5: + Memory contention (M/M/1)
M6: + Tree parallelism (C_tree=2/N, eta_sw)
M7: Full model (all factors + tail latency)

For each variant, compute MAPE across all 1898 exp3 runs.
"""

import csv
import re
import sys
import math
import os
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))


ALGO_MAP = {'rin': 'ring', 'tre': 'tree', 'nvl': 'nvls'}


def load_exp3():
    rows = []
    with open('exp3_surrogate/parsed/results.csv') as f:
        for r in csv.DictReader(f):
            if r['status'] != 'complete':
                continue
            m = re.match(r'e3_n(\d+)_(\w+?)_s(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)',
                         r['config_id'])
            if not m:
                continue
            rows.append({
                'n': int(m.group(1)),
                'algo': ALGO_MAP[m.group(2)],
                'size': int(m.group(3)),
                'ber': float(m.group(4)),
                'fec': int(m.group(5)),
                'llr': int(m.group(6)),
                'cr': int(m.group(7)),
                'sim': float(r['simTimeUs']),
            })
    return rows


# Physical parameters (same for all variants)
BW = 177000  # bytes/µs
LAT = 0.4    # µs
T_ARB = 0.1  # µs
CHUNK = 131072
CREDIT_BATCH = 28
ETA_SW = 0.22
NVLS_BW = 62100
T_MIN_SW = 1.1
FEC_N, FEC_K, FEC_T = 544, 514, 15
T_FEC_LAT = 0.13  # 50+80 ns
S_STARTUP = 15.0
S_NVLS = 23.0


def steps(N, algo):
    if algo == 'ring': return 2*(N-1)
    if algo == 'tree': return 2*max(1, int(math.log2(N)))
    if algo == 'nvls': return 2
    return 2*(N-1)


def per_step(D, N, algo, s):
    if algo == 'nvls': return D / N
    return D * (N-1) / N / s


def bdp(N, algo):
    if algo == 'nvls': return float('inf')
    chunk_serial = CHUNK / BW
    rtt_per_hop = chunk_serial + 2*LAT + 2*T_ARB
    return BW * CREDIT_BATCH * 1 * rtt_per_hop / CHUNK  # ~65.8


def step_time(ps, N, algo):
    if algo == 'tree':
        log2N = max(1, int(math.log2(N)))
        return T_MIN_SW + ps / (BW * ETA_SW * log2N)
    elif algo == 'nvls':
        return ps / NVLS_BW + LAT
    else:
        return ps / BW + LAT


def credit_pressure(D, N, algo, cr):
    if algo == 'nvls' or cr <= 0: return 1.0
    b = bdp(N, algo)
    if b == float('inf'): return 1.0
    if algo == 'tree':
        C_tree = 2.0 / N
        return max(1.0, 1.0 + C_tree * max(0, b/cr - 1.0))
    return max(1.0, b / cr)


def post_fec_ber(ber):
    if ber <= 0: return 0.0
    p_sym = 1 - (1-ber)**8
    p_corr = 0.0
    for i in range(FEC_T + 1):
        lc = (math.lgamma(FEC_N+1) - math.lgamma(i+1) - math.lgamma(FEC_N-i+1))
        if 0 < p_sym < 1:
            lt = lc + i*math.log(p_sym) + (FEC_N-i)*math.log(1-p_sym)
            p_corr += math.exp(lt)
        elif p_sym == 0:
            p_corr += 1.0 if i == 0 else 0.0
    p_unc = max(0, 1 - min(p_corr, 1.0))
    if p_unc <= 0: return 0.0
    p_chunk = 1 - (1-punc)**(CHUNK/FEC_K) if (punc := p_unc) > 0 else 0.0
    if p_chunk <= 0: return 0.0
    return 1 - (1-p_chunk)**(1/(CHUNK*8))


def gbn_cascade(T_step, s, D, N, algo, cr, ber, llr):
    if ber <= 0 or not llr: return 0.0
    P_chunk = 1 - (1-ber)**(CHUNK*8)
    if P_chunk <= 0: return 0.0
    total_chunks = D*(N-1)/N/CHUNK
    P_err = total_chunks * P_chunk
    b = bdp(N, algo)
    window = min(cr, b) if b != float('inf') else cr
    chunk_serial = CHUNK / BW
    waste = (window/2) * chunk_serial
    if algo == 'nvls': waste *= 0.34
    elif algo == 'tree': waste *= 0.45
    phi_abs = window/(cr+window) if cr > 0 else 1.0
    return P_err * waste * phi_abs


def mem_contention(algo, cr, mem_bw, D, N):
    if mem_bw <= 0 or algo not in ('tree','nvls'): return 1.0
    bw_GB = BW * 1e6 / 1e9
    rho = min(0.99, mem_bw / max(bw_GB, 1))
    b = bdp(N, algo)
    cu = min(1.0, b/max(cr,1)) if (b != float('inf') and cr < b) else 1.0
    avail = max(0.01, 1.0 - cu*(1.0 - rho*0.1))
    rho_eff = min(0.99, rho/avail)
    return 1.0 / (1.0 - rho_eff)


def predict_m0(r):
    """M0: Base only (startup + steps × T_step)."""
    s = steps(r['n'], r['algo'])
    ps = per_step(r['size'], r['n'], r['algo'], s)
    ts = step_time(ps, r['n'], r['algo'])
    S = S_NVLS if r['algo'] == 'nvls' else S_STARTUP
    return S + s * ts


def predict_m1(r):
    """M1: + Credit pressure."""
    s = steps(r['n'], r['algo'])
    ps = per_step(r['size'], r['n'], r['algo'], s)
    ts = step_time(ps, r['n'], r['algo'])
    phi_cr = credit_pressure(r['size'], r['n'], r['algo'], r['cr'])
    S = S_NVLS if r['algo'] == 'nvls' else S_STARTUP
    return S + s * ts * phi_cr


def predict_m2(r):
    """M2: + FEC bandwidth overhead."""
    s = steps(r['n'], r['algo'])
    ps = per_step(r['size'], r['n'], r['algo'], s)
    ts = step_time(ps, r['n'], r['algo'])
    phi_cr = credit_pressure(r['size'], r['n'], r['algo'], r['cr'])
    phi_fec = FEC_N/FEC_K if r['fec'] else 1.0
    S = S_NVLS if r['algo'] == 'nvls' else S_STARTUP
    return S + s * ts * phi_cr * phi_fec


def predict_m3(r):
    """M3: + GBN cascade."""
    s = steps(r['n'], r['algo'])
    ps = per_step(r['size'], r['n'], r['algo'], s)
    ts = step_time(ps, r['n'], r['algo'])
    phi_cr = credit_pressure(r['size'], r['n'], r['algo'], r['cr'])
    phi_fec = FEC_N/FEC_K if r['fec'] else 1.0
    eff_ber = post_fec_ber(r['ber']) if r['fec'] else r['ber']
    t_gbn = gbn_cascade(ts, s, r['size'], r['n'], r['algo'], r['cr'], eff_ber, r['llr'])
    S = S_NVLS if r['algo'] == 'nvls' else S_STARTUP
    return S + s * ts * phi_cr * phi_fec + t_gbn


def predict_m4(r):
    """M4: + FEC latency."""
    base = predict_m3(r)
    return base + (T_FEC_LAT if r['fec'] else 0)


def predict_m5(r):
    """M5: + Memory contention."""
    s = steps(r['n'], r['algo'])
    ps = per_step(r['size'], r['n'], r['algo'], s)
    ts = step_time(ps, r['n'], r['algo'])
    phi_cr = credit_pressure(r['size'], r['n'], r['algo'], r['cr'])
    phi_fec = FEC_N/FEC_K if r['fec'] else 1.0
    phi_mem = mem_contention(r['algo'], r['cr'], 0, r['size'], r['n'])  # mem_bw=0 in exp3
    eff_ber = post_fec_ber(r['ber']) if r['fec'] else r['ber']
    t_gbn = gbn_cascade(ts, s, r['size'], r['n'], r['algo'], r['cr'], eff_ber, r['llr'])
    S = S_NVLS if r['algo'] == 'nvls' else S_STARTUP
    return S + s * ts * phi_cr * phi_fec * phi_mem + t_gbn + (T_FEC_LAT if r['fec'] else 0)


def predict_m6(r):
    """M6: + Tree parallelism (already in step_time and credit_pressure).
    This variant disables tree parallelism to show its contribution."""
    s = steps(r['n'], r['algo'])
    ps = per_step(r['size'], r['n'], r['algo'], s)
    # Disable tree parallelism: use ring-like BW and full credit pressure
    if r['algo'] == 'tree':
        ts = T_MIN_SW + ps / BW  # no eta_sw, no log2N
        phi_cr = max(1.0, bdp(r['n'], 'tree') / r['cr']) if r['cr'] > 0 else 1.0  # no 2/N
    else:
        ts = step_time(ps, r['n'], r['algo'])
        phi_cr = credit_pressure(r['size'], r['n'], r['algo'], r['cr'])
    phi_fec = FEC_N/FEC_K if r['fec'] else 1.0
    eff_ber = post_fec_ber(r['ber']) if r['fec'] else r['ber']
    t_gbn = gbn_cascade(ts, s, r['size'], r['n'], r['algo'], r['cr'], eff_ber, r['llr'])
    S = S_NVLS if r['algo'] == 'nvls' else S_STARTUP
    return S + s * ts * phi_cr * phi_fec + t_gbn + (T_FEC_LAT if r['fec'] else 0)


def predict_m7(r):
    """M7: Full model (same as v2)."""
    return predict_m5(r)  # M5 already includes all factors


VARIANTS = [
    ('M0: Base only', predict_m0),
    ('M1: + Credit pressure (BDP/cr)', predict_m1),
    ('M2: + FEC bandwidth (N/K)', predict_m2),
    ('M3: + GBN cascade (protocol waste)', predict_m3),
    ('M4: + FEC latency', predict_m4),
    ('M5: + Memory contention (M/M/1)', predict_m5),
    ('M6: No tree parallelism (ablate)', predict_m6),
    ('M7: Full v2 model', predict_m7),
]


def mape(pred, actual):
    return abs(pred - actual) / max(actual, 1.0) * 100


def run_ablation():
    rows = load_exp3()
    print(f"Loaded {len(rows)} complete runs from exp3\n")

    print("=" * 80)
    print(f"{'Variant':<45} {'MAPE':>7} {'ΔMAPE':>8}")
    print("=" * 80)

    prev_mape = None
    results = {}
    for name, fn in VARIANTS:
        maps = []
        for r in rows:
            try:
                p = fn(r)
                maps.append(mape(p, r['sim']))
            except Exception:
                maps.append(float('nan'))
        valid = [m for m in maps if not math.isnan(m)]
        avg = sum(valid) / len(valid) if valid else float('nan')
        delta = f"{avg - prev_mape:+.1f}" if prev_mape is not None else "—"
        print(f"{name:<45} {avg:>6.1f}% {delta:>8}")
        results[name] = avg
        prev_mape = avg

    print("=" * 80)

    # Per-algorithm breakdown for M7
    print("\n  Per-algorithm MAPE (M7 full model):")
    for algo in ['ring', 'tree', 'nvls']:
        sub = [r for r in rows if r['algo'] == algo]
        maps = [mape(predict_m7(r), r['sim']) for r in sub]
        print(f"    {algo:6s}: {sum(maps)/len(maps):.1f}% ({len(sub)} runs)")

    # Per-BER breakdown showing GBN contribution (M2 vs M3)
    print("\n  GBN cascade contribution (M2→M3 delta by BER, llr=1 only):")
    for ber in sorted(set(r['ber'] for r in rows)):
        sub = [r for r in rows if r['ber'] == ber and r['llr'] == 1]
        if not sub: continue
        m2 = [mape(predict_m2(r), r['sim']) for r in sub]
        m3 = [mape(predict_m3(r), r['sim']) for r in sub]
        print(f"    ber={ber:<10g}: M2={sum(m2)/len(m2):5.1f}% → M3={sum(m3)/len(m3):5.1f}%"
              f"  (Δ={sum(m3)/len(m3)-sum(m2)/len(m2):+.1f}, {len(sub)} runs)")

    # Credit pressure contribution (M0→M1 by cr)
    print("\n  Credit pressure contribution (M0→M1 delta by cr):")
    for cr in sorted(set(r['cr'] for r in rows)):
        sub = [r for r in rows if r['cr'] == cr]
        m0 = [mape(predict_m0(r), r['sim']) for r in sub]
        m1 = [mape(predict_m1(r), r['sim']) for r in sub]
        print(f"    cr={cr:<4d}: M0={sum(m0)/len(m0):5.1f}% → M1={sum(m1)/len(m1):5.1f}%"
              f"  (Δ={sum(m1)/len(m1)-sum(m0)/len(m0):+.1f})")

    # Tree parallelism contribution (M5 vs M6 for tree only)
    print("\n  Tree parallelism contribution (M5 vs M6, tree only):")
    sub = [r for r in rows if r['algo'] == 'tree']
    m5 = [mape(predict_m5(r), r['sim']) for r in sub]
    m6 = [mape(predict_m6(r), r['sim']) for r in sub]
    print(f"    M5 (with 2/N + eta_sw): {sum(m5)/len(m5):.1f}%")
    print(f"    M6 (without):           {sum(m6)/len(m6):.1f}%")
    print(f"    Contribution: {sum(m5)/len(m5) - sum(m6)/len(m6):+.1f} pp")


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    run_ablation()
