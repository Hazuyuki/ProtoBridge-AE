#!/usr/bin/env python3
"""Factor isolation validation: verify each theory-derived factor independently.

Uses the 1898-run exp3 dataset to isolate and validate each factor:
1. BDP validation: Phi_credit = BDP/cr matches ns-3 credit pressure
2. FEC validation: post_fec_ber matches RS(544,514,15) code theory
3. GBN validation: T_gbn ∝ P_error × window matches protocol waste
4. FEC bandwidth: latency scales with N/K when FEC enabled
5. Topology: tree vs ring vs NVLS step count and BW
"""

import csv
import re
import sys
import math
import os
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from whitebox_surrogate_v2 import make_surrogate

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


def mape(pred, actual):
    return abs(pred - actual) / max(actual, 1.0) * 100


def factor_isolation():
    rows = load_exp3()
    print(f"Loaded {len(rows)} complete runs from exp3\n")

    # ===================================================================
    # Factor 1: BDP / Credit Pressure Validation
    # ===================================================================
    print("=" * 80)
    print("Factor 1: BDP / Credit Pressure (Phi_credit = max(1, BDP/cr))")
    print("=" * 80)

    # Use ber=1e-10 + fec=1 (post_fec_ber≈0, no GBN) to compare cr=32 vs cr=128
    print("\n  Credit pressure ratio (cr=32 vs cr=128), ber=1e-10, fec=1, llr=0:")
    print(f"  {'Algo':6s} {'N':>3s} {'Size':>12s} {'sim(cr32)':>10s} {'sim(cr128)':>10s}"
          f" {'ratio':>7s} {'theory':>7s}")

    for algo in ['ring', 'tree']:
        for N in [8, 16]:
            for size in [1048576, 16777216, 268435456]:
                r32 = [r for r in rows if r['algo']==algo and r['n']==N and
                       r['size']==size and r['cr']==32 and r['ber']==1e-10 and
                       r['fec']==1 and r['llr']==0]
                r128 = [r for r in rows if r['algo']==algo and r['n']==N and
                        r['size']==size and r['cr']==128 and r['ber']==1e-10 and
                        r['fec']==1 and r['llr']==0]
                if not r32 or not r128:
                    continue
                sim32 = r32[0]['sim']
                sim128 = r128[0]['sim']
                ratio = sim32 / sim128

                model = make_surrogate(algo)
                bdp = model._bdp(N, algo)
                if algo == 'tree':
                    C_tree = 2.0 / N
                    phi32 = max(1.0, 1.0 + C_tree * max(0, bdp/32 - 1.0))
                    phi128 = max(1.0, 1.0 + C_tree * max(0, bdp/128 - 1.0))
                else:
                    phi32 = max(1.0, bdp / 32)
                    phi128 = max(1.0, bdp / 128)
                theory_ratio = phi32 / phi128

                print(f"  {algo:6s} {N:>3d} {size:>12d} {sim32:>10.1f} {sim128:>10.1f}"
                      f" {ratio:>7.2f} {theory_ratio:>7.2f}")

    # ===================================================================
    # Factor 2: FEC Bandwidth Overhead Validation
    # ===================================================================
    print("\n" + "=" * 80)
    print("Factor 2: FEC Bandwidth Overhead (Phi_fec = N/K = 544/514 = 1.058)")
    print("=" * 80)

    # Use ber=0 + cr=32 to compare fec=0 vs fec=1
    print(f"\n  FEC overhead ratio (fec=1 vs fec=0), ber=0, llr=0, cr=32:")
    print(f"  {'Algo':6s} {'N':>3s} {'Size':>12s} {'sim(fec0)':>10s} {'sim(fec1)':>10s}"
          f" {'ratio':>7s} {'theory':>7s}")

    for algo in ['ring', 'tree', 'nvls']:
        for N in [8, 16]:
            for size in [1048576, 16777216, 268435456]:
                f0 = [r for r in rows if r['algo']==algo and r['n']==N and
                      r['size']==size and r['ber']==0 and r['fec']==0 and
                      r['llr']==0 and r['cr']==32]
                f1 = [r for r in rows if r['algo']==algo and r['n']==N and
                      r['size']==size and r['ber']==0 and r['fec']==1 and
                      r['llr']==0 and r['cr']==32]
                if not f0 or not f1:
                    continue
                sim0 = f0[0]['sim']
                sim1 = f1[0]['sim']
                ratio = sim1 / sim0
                theory = 544.0 / 514.0  # N/K
                print(f"  {algo:6s} {N:>3d} {size:>12d} {sim0:>10.1f} {sim1:>10.1f}"
                      f" {ratio:>7.3f} {theory:>7.3f}")

    # ===================================================================
    # Factor 3: GBN Cascade Validation
    # ===================================================================
    print("\n" + "=" * 80)
    print("Factor 3: GBN Cascade (T_gbn ∝ P_error × window/2 × chunk/BW)")
    print("=" * 80)

    # Compare latency at different BERs (llr=1, fec=0)
    # T_gbn should scale with P_error_total = total_chunks × P_chunk
    print(f"\n  GBN cascade scaling with BER (ring N=8, 16MB, cr=32, fec=0, llr=1):")
    print(f"  {'BER':>12s} {'P_chunk':>10s} {'P_error':>10s} {'sim(µs)':>10s}"
          f" {'base(µs)':>10s} {'excess':>10s} {'theory':>10s}")

    algo, N, size, cr = 'ring', 8, 16777216, 32
    # Get baseline (ber=0)
    base_rows = [r for r in rows if r['algo']==algo and r['n']==N and
                 r['size']==size and r['cr']==cr and r['ber']==0 and
                 r['fec']==0 and r['llr']==0]
    base_sim = base_rows[0]['sim'] if base_rows else 0

    for ber in [1e-10, 1e-8, 1e-6, 1e-4]:
        ber_rows = [r for r in rows if r['algo']==algo and r['n']==N and
                    r['size']==size and r['cr']==cr and r['ber']==ber and
                    r['fec']==0 and r['llr']==1]
        if not ber_rows:
            continue
        sim = ber_rows[0]['sim']
        P_chunk = 1 - (1-ber)**(131072*8)
        total_chunks = size * (N-1) / N / 131072
        P_error = total_chunks * P_chunk
        excess = sim - base_sim

        # Theory: T_gbn = P_error × (window/2) × (chunk/BW) × phi_abs
        window = min(cr, 65.8)
        chunk_serial = 131072 / 177000
        phi_abs = window / (cr + window)
        theory = P_error * (window/2) * chunk_serial * phi_abs

        print(f"  {ber:>12g} {P_chunk:>10.4f} {P_error:>10.2f} {sim:>10.1f}"
              f" {base_sim:>10.1f} {excess:>10.1f} {theory:>10.1f}")

    # ===================================================================
    # Factor 4: FEC Error Correction Validation
    # ===================================================================
    print("\n" + "=" * 80)
    print("Factor 4: FEC Error Correction (post_fec_ber ≈ 0 for ber ≤ 1e-4)")
    print("=" * 80)

    # With FEC, ber=1e-8 should give same latency as ber=0
    # (post_fec_ber ≈ 0, so no GBN cascade)
    print(f"\n  FEC effectiveness (ring N=8, 16MB, cr=32, llr=1):")
    print(f"  {'BER':>12s} {'fec':>4s} {'sim(µs)':>10s} {'vs ber=0':>10s}")

    base = [r for r in rows if r['algo']=='ring' and r['n']==8 and
            r['size']==16777216 and r['cr']==32 and r['ber']==0 and
            r['fec']==0 and r['llr']==0]
    base_sim = base[0]['sim'] if base else 0

    for ber in [0, 1e-10, 1e-8, 1e-6, 1e-4]:
        for fec in [0, 1]:
            r = [r for r in rows if r['algo']=='ring' and r['n']==8 and
                 r['size']==16777216 and r['cr']==32 and r['ber']==ber and
                 r['fec']==fec and r['llr']==1]
            if not r:
                continue
            sim = r[0]['sim']
            diff = sim - base_sim
            print(f"  {ber:>12g} {fec:>4d} {sim:>10.1f} {diff:>+10.1f}")

    # ===================================================================
    # Factor 5: Topology Step Count Validation
    # ===================================================================
    print("\n" + "=" * 80)
    print("Factor 5: Topology (steps = 2(N-1) ring, 2log₂N tree, 2 NVLS)")
    print("=" * 80)

    # Compare latencies at ber=0 (pure topology effect)
    print(f"\n  Topology comparison (ber=0, fec=0, llr=0, cr=32):")
    print(f"  {'Algo':6s} {'N':>3s} {'Size':>12s} {'sim(µs)':>10s}"
          f" {'steps':>7s} {'T_step':>8s} {'BW_eff':>10s}")

    for algo in ['ring', 'tree', 'nvls']:
        for N in [8, 16]:
            for size in [1048576, 16777216]:
                r = [r for r in rows if r['algo']==algo and r['n']==N and
                     r['size']==size and r['ber']==0 and r['fec']==0 and
                     r['llr']==0 and r['cr']==32]
                if not r:
                    continue
                sim = r[0]['sim']
                model = make_surrogate(algo)
                s = model._steps(N, algo)
                ps = model._per_step(size, N, algo, s)
                ts = model._step_time(ps, N, algo)
                # Back-calculate effective BW
                S = 23.0 if algo == 'nvls' else 15.0
                bw_eff = ps / max(ts - model.T_min_switch if algo == 'tree' else ts - model.lat, 0.001)
                print(f"  {algo:6s} {N:>3d} {size:>12d} {sim:>10.1f}"
                      f" {s:>7d} {ts:>8.2f} {bw_eff:>10.0f}")


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    factor_isolation()
