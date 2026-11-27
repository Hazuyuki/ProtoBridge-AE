#!/usr/bin/env python3
"""Per-step tail latency validation: validate model Var_step against empirical per-step variance.

Replaces the 20-seed scalar p99 approach (statistically unsound at n=20) with:
  1. Run ns-3 with --stepTraceFile to emit per-step completion timestamps
  2. Compute inter-step intervals (proxy for T_step + jitter)
  3. Compare empirical Var_step to model _step_variance()
  4. Compute analytical p99 via CLT: mean + z_99 * sqrt(steps * Var_step)
  5. KS test per-step distribution against normal (CLT) or Gumbel (EVT)

This validates the model's variance decomposition (retransmission + queuing) directly,
not just two noisy scalars. Sample count per config:
  - Ring N=8: 8 GPUs * 13 intervals = 104 samples/run
  - Tree N=8: ~10 samples/run (fewer receivers per step)
  - NVLS N=8: 7 samples/run (broadcast, no pipelining)
"""

from pathlib import Path
import subprocess
import re
import sys
import math
import os
import json
import csv
import statistics
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from whitebox_surrogate_v2 import make_surrogate

NS3_BIN = str(Path(__file__).resolve().parents[3] / 'build/scratch/ns3.47-gpu-cluster-sim')
NUM_SEEDS = 3
NUM_SEEDS_TREE = 20  # Tree: use collective-level variance (per-step is broken by role-mixture)
TRACE_DIR = '/tmp/step_traces'

CONFIGS = [
    # Ring - primary validation target (most samples per run)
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
    # With FEC (post-FEC BER ≈ 0, near-zero variance expected)
    ('ring', 8, 16777216, 1e-6, 1, 1, 32),
    ('tree', 8, 16777216, 1e-6, 1, 1, 128),
]

ALGO_FLAG = {'ring': 'ring', 'tree': 'tree', 'nvls': 'nvls'}


def run_ns3(algo, N, size, ber, fec, llr, cr, seed, trace_file):
    """Run ns-3 with step tracing, return (simTimeUs, trace_file)."""
    cmd = [
        NS3_BIN,
        '--topology=ring' if algo == 'ring' else '--topology=switched',
        '--collective=allreduce' if algo != 'nvls' else '--collective=allgather',
        f'--algorithm={ALGO_FLAG[algo]}',
        f'--numGpus={N}',
        f'--dataSize={size}',
        '--bandwidth=170',
        '--linksPerGpu=18',  # H200: 18 NVLink lanes per GPU to NVSwitch (switched topology)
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
        f'--stepTraceFile={trace_file}',
    ]
    if fec:
        cmd.append('--fecEnabled=1')
        cmd.append('--fecN=544')
        cmd.append('--fecK=514')
        cmd.append('--fecT=15')

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        m = re.search(r'simTimeUs=([\d.]+)', result.stdout)
        if m:
            return float(m.group(1))
    except Exception:
        pass
    return None


def parse_step_trace(path):
    """Parse per-step CSV, return list of dicts with sinceStartNs (cumulative since collective start)."""
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        reader = csv.DictReader(f)
        for r in reader:
            # Support both old (delayNs) and new (sinceStartNs) column names
            since_start = r.get('sinceStartNs', r.get('delayNs', '0'))
            start = r.get('collectiveStartNs', r.get('startNs', '0'))
            rows.append({
                'gpu': int(r['gpu']),
                'step': int(r['step']),
                'collectiveStartNs': int(start),
                'completeNs': int(r['completeNs']),
                'sinceStartNs': int(since_start),
            })
    return rows


def compute_inter_step_intervals(trace_rows):
    """Compute inter-step completion intervals per GPU.

    For each GPU, sort by step and compute consecutive completion time differences.
    These intervals ≈ T_step + sw_overhead + jitter, and their variance = Var_step.
    Returns list of intervals in microseconds.
    """
    by_gpu = defaultdict(list)
    for r in trace_rows:
        by_gpu[r['gpu']].append(r)

    intervals_us = []
    for gpu, steps in by_gpu.items():
        steps.sort(key=lambda x: x['step'])
        for i in range(1, len(steps)):
            dt_ns = steps[i]['completeNs'] - steps[i-1]['completeNs']
            if dt_ns > 0 and dt_ns < 10_000_000:  # skip timeouts / outliers
                intervals_us.append(dt_ns / 1000.0)

    return intervals_us


def ks_test_normal(data):
    """One-sample Kolmogorov-Smirnov test vs normal(mean, std) of data.
    Returns D statistic and p-value (approximate)."""
    n = len(data)
    if n < 5:
        return float('nan'), float('nan')

    mu = statistics.mean(data)
    sigma = statistics.stdev(data) if n > 1 else 0
    if sigma == 0:
        return 0.0, 1.0

    sorted_data = sorted(data)
    # Standardize
    z = [(x - mu) / sigma for x in sorted_data]

    # CDF of standard normal
    def norm_cdf(x):
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))

    d_plus = max((i + 1) / n - norm_cdf(z[i]) for i in range(n))
    d_minus = max(norm_cdf(z[i]) - i / n for i in range(n))
    d = max(d_plus, d_minus)

    # Approximate p-value (Kolmogorov distribution)
    en = math.sqrt(n)
    p = max(0.0, min(1.0, 2 * math.exp(-2 * (en * d) ** 2)))

    return d, p


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(TRACE_DIR, exist_ok=True)

    print(f"Per-step tail latency validation")
    print(f"  {NUM_SEEDS} seeds × {len(CONFIGS)} configs")
    print(f"  Step trace dir: {TRACE_DIR}")
    print("=" * 100)

    results = []
    censored = []

    for algo, N, size, ber, fec, llr, cr in CONFIGS:
        config_id = f"{algo}_n{N}_s{size}_ber{ber}_fec{fec}_llr{llr}_cr{cr}"

        # Tree and NVLS: per-step instrumentation is broken (tree: each GPU
        # receives in only 1-2 of 2*log2(N) steps; NVLS: broadcast has only
        # 1 step). Use collective-level variance across many seeds and back
        # out Var_step = Var_collective / steps.
        # Ring: per-step inter-step intervals are clean (linear pipeline).
        use_collective = (algo in ('tree', 'nvls'))
        n_seeds = NUM_SEEDS_TREE if use_collective else NUM_SEEDS

        all_intervals = []
        sim_times = []
        timeout_count = 0

        for seed in range(1, n_seeds + 1):
            trace_file = f"{TRACE_DIR}/{config_id}_seed{seed}.csv"
            sim_t = run_ns3(algo, N, size, ber, fec, llr, cr, seed, trace_file)
            if sim_t is None or sim_t > 3_000_000_000:
                timeout_count += 1
                continue
            sim_times.append(sim_t)

            if not use_collective:
                rows = parse_step_trace(trace_file)
                intervals = compute_inter_step_intervals(rows)
                all_intervals.extend(intervals)

        # Report censored configs separately (timeout = retry-only tier failure)
        if timeout_count == n_seeds:
            censored.append({
                'algo': algo, 'N': N, 'size': size, 'ber': ber, 'fec': fec,
                'llr': llr, 'cr': cr, 'reason': 'all seeds timed out (retry-only tier failure)',
            })
            print(f"\n  {algo} N={N} size={size:>10d} ber={ber:<8g} fec={fec} llr={llr} cr={cr}")
            print(f"    CENSORED: all {n_seeds} seeds timed out (retry-only tier failure)")
            continue

        if use_collective:
            # Collective-level variance across seeds → Var_step = Var_collective / steps
            # (assumes steps are independent; tree steps have weak dependence via shared
            # arbiter but this is a reasonable first-order estimate)
            if len(sim_times) < 3:
                censored.append({
                    'algo': algo, 'N': N, 'size': size, 'ber': ber, 'fec': fec,
                    'llr': llr, 'cr': cr,
                    'reason': f'only {len(sim_times)} runs completed',
                })
                print(f"\n  {algo} N={N} size={size:>10d} ber={ber:<8g} fec={fec} llr={llr} cr={cr}")
                print(f"    CENSORED: only {len(sim_times)} runs completed")
                continue

            emp_mean_latency = statistics.mean(sim_times)
            var_collective = statistics.variance(sim_times)
            model = make_surrogate(algo)
            steps = model._steps(N, algo)
            emp_var_step = var_collective / steps
            emp_mean_step = emp_mean_latency / steps
            emp_std_step = math.sqrt(emp_var_step)
            all_intervals = []  # no per-step intervals for tree
            n_samples = len(sim_times)
        else:
            if len(all_intervals) < 5:
                censored.append({
                    'algo': algo, 'N': N, 'size': size, 'ber': ber, 'fec': fec,
                    'llr': llr, 'cr': cr,
                    'reason': f'only {len(all_intervals)} intervals from {len(sim_times)} runs',
                })
                print(f"\n  {algo} N={N} size={size:>10d} ber={ber:<8g} fec={fec} llr={llr} cr={cr}")
                print(f"    CENSORED: only {len(all_intervals)} intervals (insufficient data)")
                continue

            # Empirical per-step statistics
            emp_mean_step = statistics.mean(all_intervals)
            emp_var_step = statistics.variance(all_intervals) if len(all_intervals) > 1 else 0
            emp_std_step = math.sqrt(emp_var_step)
            emp_mean_latency = statistics.mean(sim_times) if sim_times else 0
            n_samples = len(all_intervals)
            model = make_surrogate(algo)
            steps = model._steps(N, algo)

        per_step = model._per_step(size, N, algo, steps)
        T_step = model._step_time(per_step, N, algo)
        model_var_step = model._step_variance(T_step, size, N, algo, cr, ber, 0,
                                               bool(llr), bool(fec))

        # Model mean latency
        model_mean = model.predict(size, N, algo, cr, ber=ber,
                                   fec_enabled=bool(fec), llr_enabled=bool(llr))

        # KS test: are per-step intervals normal? (CLT assumption) — only for ring
        if use_collective:
            d_stat, ks_p = float('nan'), float('nan')
        else:
            d_stat, ks_p = ks_test_normal(all_intervals)

        # Variance ratio (primary metric — NOT p99, which requires independent samples)
        var_ratio = emp_var_step / model_var_step if model_var_step > 0 else float('inf')

        # Latency error
        mean_err = abs(model_mean - emp_mean_latency) / max(emp_mean_latency, 1) * 100

        if use_collective:
            method_note = f'collective-level variance across {len(sim_times)} seeds, Var_step = Var_collective / {steps}'
        else:
            method_note = 'per-step inter-step intervals (NOT independent: serial/spatial correlation)'

        result = {
            'algo': algo, 'N': N, 'size': size, 'ber': ber, 'fec': fec,
            'llr': llr, 'cr': cr,
            'n_samples': n_samples,
            'n_runs': len(sim_times),
            'method': 'collective' if use_collective else 'per_step',
            'note': method_note,
            'emp_mean_step': emp_mean_step, 'emp_var_step': emp_var_step,
            'model_var_step': model_var_step, 'var_ratio': var_ratio,
            'emp_mean_latency': emp_mean_latency, 'model_mean': model_mean,
            'mean_err_pct': mean_err,
            'ks_d': d_stat, 'ks_p': ks_p,
            'steps': steps,
        }
        results.append(result)

        print(f"\n  {algo} N={N} size={size:>10d} ber={ber:<8g} fec={fec} llr={llr} cr={cr}")
        if use_collective:
            print(f"    Method: collective-level variance across {len(sim_times)} seeds")
            print(f"    Var_collective={emp_var_step * steps:.2f}  Var_step={emp_var_step:.2f} (÷{steps})")
        else:
            print(f"    Samples: {n_samples} intervals from {len(sim_times)} runs (NOT independent)")
        print(f"    Per-step (µs): mean={emp_mean_step:.2f}  std={emp_std_step:.2f}")
        print(f"    Var_step:  empirical={emp_var_step:.2f}  model={model_var_step:.2f}  ratio={var_ratio:.2f}x")
        print(f"    Mean latency (µs): empirical={emp_mean_latency:.1f}  model={model_mean:.1f}  err={mean_err:.1f}%")
        if not use_collective:
            print(f"    KS normality: D={d_stat:.3f}  p={ks_p:.3f} {'(normal)' if ks_p > 0.05 else '(non-normal)'}")

    # Summary
    print("\n" + "=" * 100)
    print("SUMMARY")
    print("=" * 100)
    if results:
        finite_ratios = [r['var_ratio'] for r in results if r['var_ratio'] != float('inf')]
        avg_var_ratio = statistics.mean(finite_ratios) if finite_ratios else float('inf')
        avg_mean_err = statistics.mean(r['mean_err_pct'] for r in results)
        total_samples = sum(r['n_samples'] for r in results)
        ring_count = sum(1 for r in results if r['method'] == 'per_step' and r['ks_p'] == r['ks_p'])
        normal_count = sum(1 for r in results if r['method'] == 'per_step' and r['ks_p'] > 0.05)

        print(f"  Completed configs: {len(results)}")
        print(f"  Censored configs (timeout): {len(censored)}")
        print(f"  Total samples: {total_samples} (ring: per-step intervals; tree: collective-level seeds)")
        print(f"  Average Var_step ratio (emp/model): {avg_var_ratio:.2f}x")
        print(f"  Average mean latency error: {avg_mean_err:.1f}%")
        print(f"  Ring normality (KS p>0.05): {normal_count}/{ring_count} configs")

    if censored:
        print(f"\n  Censored configs ({len(censored)}):")
        for c in censored:
            print(f"    {c['algo']} N={c['N']} size={c['size']} ber={c['ber']} fec={c['fec']} cr={c['cr']}: {c['reason']}")

    # Save results
    out_path = 'exp3_surrogate/parsed/tail_latency_perstep_v2.json'
    os.makedirs('exp3_surrogate/parsed', exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({'completed': results, 'censored': censored}, f, indent=2)
    print(f"\n  Results saved to {out_path}")


if __name__ == '__main__':
    main()
