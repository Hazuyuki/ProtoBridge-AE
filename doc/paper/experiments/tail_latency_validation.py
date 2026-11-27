#!/usr/bin/env python3
"""Tail latency validation: run 20 seeds per config, compare empirical p99 to v2 model.

Selects representative configs with BER>0 and llr=1 (where variance exists),
runs 20 RNG seeds each, collects sim times, computes empirical percentiles,
and compares to the v2 theory-derived tail latency prediction.
"""

import subprocess
import re
import sys
import math
import os
import json
import statistics

sys.path.insert(0, os.path.dirname(__file__))
from whitebox_surrogate_v2 import make_surrogate

NS3_BIN = '/share_data/zhuyu/ns-3.47/build/scratch/ns3.47-gpu-cluster-sim'
NUM_SEEDS = 20

# Representative configs: (algo, N, size, ber, fec, llr, cr)
# Focus on BER>0 + llr=1 where GBN cascade creates tail latency
CONFIGS = [
    # Ring - different sizes and BERs
    ('ring', 8, 1048576, 1e-8, 0, 1, 32),
    ('ring', 8, 1048576, 1e-8, 0, 1, 128),
    ('ring', 8, 16777216, 1e-8, 0, 1, 32),
    ('ring', 8, 16777216, 1e-8, 0, 1, 128),
    ('ring', 8, 268435456, 1e-10, 0, 1, 32),
    # Tree
    ('tree', 8, 16777216, 1e-8, 0, 1, 32),
    ('tree', 8, 268435456, 1e-10, 0, 1, 128),
    # NVLS
    ('nvls', 8, 1048576, 1e-8, 0, 1, 128),
    ('nvls', 8, 16777216, 1e-8, 0, 1, 128),
    ('nvls', 16, 16777216, 1e-8, 0, 1, 128),
    # With FEC (lower effective BER, less variance)
    ('ring', 8, 16777216, 1e-6, 1, 1, 32),
    ('tree', 8, 16777216, 1e-6, 1, 1, 128),
]

ALGO_FLAG = {'ring': 'ring', 'tree': 'tree', 'nvls': 'nvls'}


def run_ns3(algo, N, size, ber, fec, llr, cr, seed):
    """Run a single ns-3 simulation and return simTimeUs."""
    cmd = [
        NS3_BIN,
        '--topology=ring' if algo == 'ring' else '--topology=switched',
        '--collective=allreduce',
        f'--algorithm={ALGO_FLAG[algo]}',
        f'--numGpus={N}',
        f'--dataSize={size}',
        '--bandwidth=170',
        '--latency=400',
        '--startupLL=15000',
        '--startupLL128=15000',
        '--startupSIMPLE=15000',
        '--startupNVLS=23000',
        '--llThreshold=8192',
        '--ll128Threshold=2097152',
        '--numLanes=18',
        f'--vcCredits={cr}',
        '--sprayChunkSize=131072',
        '--forceProtocol=1',
        '--fabricType=1',
        '--protocolModel=ns3::NcclProtocolModel',
        f'--RngRun={seed}',
        f'--ber={ber}',
        f'--llrEnabled={llr}',
    ]
    if fec:
        cmd.append('--fecEnabled=1')
        cmd.append('--fecN=544')
        cmd.append('--fecK=514')
        cmd.append('--fecT=15')

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        m = re.search(r'simTimeUs=([\d.]+)', result.stdout)
        if m:
            return float(m.group(1))
    except Exception:
        pass
    return None


def percentile(data, p):
    """Compute p-th percentile from a list of values."""
    if not data:
        return float('nan')
    s = sorted(data)
    k = (len(s) - 1) * p / 100
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    print(f"Running {NUM_SEEDS} seeds × {len(CONFIGS)} configs = {NUM_SEEDS * len(CONFIGS)} runs")
    print("=" * 100)

    results = []

    for algo, N, size, ber, fec, llr, cr in CONFIGS:
        times = []
        for seed in range(1, NUM_SEEDS + 1):
            t = run_ns3(algo, N, size, ber, fec, llr, cr, seed)
            if t is not None:
                times.append(t)

        if len(times) < 5:
            print(f"  {algo} N={N} size={size} ber={ber} fec={fec} llr={llr} cr={cr}:"
                  f" only {len(times)} runs completed, skipping")
            continue

        # Empirical percentiles
        p50 = percentile(times, 50)
        p90 = percentile(times, 90)
        p99 = percentile(times, 99)
        mean = statistics.mean(times)
        std = statistics.stdev(times) if len(times) > 1 else 0
        min_t = min(times)
        max_t = max(times)

        # v2 model predictions
        model = make_surrogate(algo)
        pred_mean = model.predict(size, N, algo, cr, ber=ber,
                                  fec_enabled=bool(fec), llr_enabled=bool(llr))
        pred_p99 = model.predict_tail(size, N, algo, cr, ber=ber,
                                      fec_enabled=bool(fec), llr_enabled=bool(llr),
                                      percentile=99)

        mean_err = abs(pred_mean - mean) / max(mean, 1) * 100
        p99_err = abs(pred_p99 - p99) / max(p99, 1) * 100

        print(f"\n  {algo} N={N} size={size:>10d} ber={ber:<8g} fec={fec} llr={llr} cr={cr}")
        print(f"    Empirical ({len(times)} runs): mean={mean:.1f}  std={std:.1f}"
              f"  p50={p50:.1f}  p90={p90:.1f}  p99={p99:.1f}  range=[{min_t:.1f},{max_t:.1f}]")
        print(f"    v2 model:              mean={pred_mean:.1f}({mean_err:.0f}%)"
              f"  p99={pred_p99:.1f}({p99_err:.0f}%)")
        print(f"    Spread (p99/p50):      empirical={p99/p50:.2f}x  model={pred_p99/pred_mean:.2f}x")

        results.append({
            'algo': algo, 'N': N, 'size': size, 'ber': ber,
            'fec': fec, 'llr': llr, 'cr': cr,
            'n_runs': len(times),
            'emp_mean': mean, 'emp_std': std,
            'emp_p50': p50, 'emp_p90': p90, 'emp_p99': p99,
            'emp_min': min_t, 'emp_max': max_t,
            'pred_mean': pred_mean, 'pred_p99': pred_p99,
            'mean_err': mean_err, 'p99_err': p99_err,
            'times': times,
        })

    # Summary
    print("\n" + "=" * 100)
    print("SUMMARY")
    print("=" * 100)
    valid = [r for r in results if r['n_runs'] >= 10]
    if valid:
        avg_mean_err = sum(r['mean_err'] for r in valid) / len(valid)
        avg_p99_err = sum(r['p99_err'] for r in valid) / len(valid)
        print(f"  Average mean latency error: {avg_mean_err:.1f}%")
        print(f"  Average p99 latency error:  {avg_p99_err:.1f}%")
        print(f"  Configs with >5x spread: {sum(1 for r in valid if r['emp_p99']/r['emp_p50'] > 5)}")

    # Save results
    out_path = 'exp3_surrogate/parsed/tail_latency_validation.json'
    with open(out_path, 'w') as f:
        json.dump([{k: v for k, v in r.items() if k != 'times'} for r in results],
                  f, indent=2)
    print(f"\n  Results saved to {out_path}")


if __name__ == '__main__':
    main()
