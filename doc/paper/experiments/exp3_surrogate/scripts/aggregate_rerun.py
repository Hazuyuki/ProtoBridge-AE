#!/usr/bin/env python3
"""Aggregate rerun raw CSVs into config-level results + evaluate the unified
analytic surrogate on the NEW (current-binary) data.

Outputs (all under parsed_rerun/):
  results.csv            — config-level, same schema as legacy parsed/results.csv
  e3_a2a_cnd_runs.csv    — config-level A2A (mean over seeds), same schema as legacy
  e3_unified_analytic_surrogate.csv — per-config surrogate vs ns3
  e3_unified_analytic_summary.csv   — MAPE summary
"""
from __future__ import annotations

import csv
import importlib.util as ilu
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
RAW = EXP / 'raw_rerun'
OUT = EXP / 'parsed_rerun'

sys.path.insert(0, str(EXP / 'scripts'))
spec = ilu.spec_from_file_location('uas', EXP / 'scripts/unified_analytic_surrogate.py')
uas = ilu.module_from_spec(spec)
spec.loader.exec_module(uas)

AR_PAT = re.compile(r'e3_n(\d+)_(\w+)_s(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)_r(\d+)')
ALGO = {'rin': 'ring', 'tre': 'tree', 'nvl': 'nvls'}


def aggregate_ar(source=RAW / 'ar_runs.csv', destination=OUT / 'results.csv'):
    groups = defaultdict(list)
    for r in csv.DictReader(open(source)):
        m = AR_PAT.fullmatch(r['config_id'])
        if m and r['status'] == 'complete' and r.get('simTimeUs'):
            groups[m.groups()[:7]].append(r)
    rows = []
    for key, runs in sorted(groups.items()):
        n, short, sz, ber, fec, llr, cr = key
        rep = runs[0]
        rows.append({
            'config_id': f"e3_n{n}_{short}_s{sz}_ber{ber}_fec{fec}_llr{llr}_cr{cr}_r1",
            'algorithm': ALGO[short], 'bandwidthGbps': rep.get('bandwidthGbps', ''),
            'collective': 'allreduce', 'dataSize': sz, 'latencyNs': rep.get('latencyNs', '400'),
            'numGpus': n, 'protocolModel': rep.get('protocolModel', ''),
            'simTimeUs': f"{np.mean([float(x['simTimeUs']) for x in runs]):.1f}",
            'startupLL128Ns': rep.get('startupLL128Ns', ''),
            'startupLLNs': rep.get('startupLLNs', ''),
            'startupNVLSNs': rep.get('startupNVLSNs', ''),
            'startupSIMPLENs': rep.get('startupSIMPLENs', ''),
            'status': 'complete', 'topology': rep.get('topology', ''),
            'repeats': len(runs),
        })
    cols = list(rows[0].keys())
    with open(destination, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return rows


def aggregate_a2a(source=RAW / 'a2a_runs.csv', destination=OUT / 'e3_a2a_cnd_runs.csv'):
    groups = defaultdict(list)
    pat = re.compile(r'e3a_n(\d+)_cnd_s(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)_r(\d+)')
    for r in csv.DictReader(open(source)):
        m = pat.fullmatch(r['config_id'])
        if m and r['status'] == 'complete' and r.get('simTimeUs'):
            groups[m.groups()[:6]].append(r)
    rows = []
    for key, runs in sorted(groups.items()):
        rows.append({
            'num_gpus': int(key[0]), 'data_size': int(key[1]), 'ber': float(key[2]),
            'fec': int(key[3]), 'llr': int(key[4]), 'credits': int(key[5]),
            'ns3_us': float(np.mean([float(x['simTimeUs']) for x in runs])),
            'repeats': len(runs),
        })
    with open(destination, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def evaluate(ar_rows, a2a_rows):
    out = []
    for r in ar_rows:
        algo = {'ring': 'ring', 'tree': 'tree', 'nvls': 'nvls'}[r['algorithm']]
        pred = uas.predict_ar(int(r['dataSize']), int(r['numGpus']), algo,
                              int(AR_PAT.fullmatch(r['config_id']).group(7)),
                              float(AR_PAT.fullmatch(r['config_id']).group(4)),
                              int(AR_PAT.fullmatch(r['config_id']).group(5)) > 0,
                              int(AR_PAT.fullmatch(r['config_id']).group(6)) > 0,
                              float(r.get('startupLLNs') or 15000) / 1000.0,
                              eta=1.0)
        actual = float(r['simTimeUs'])
        out.append({'collective': 'allreduce', 'algorithm': algo,
                    'num_gpus': int(r['numGpus']), 'data_size_bytes': int(r['dataSize']),
                    'ber': float(AR_PAT.fullmatch(r['config_id']).group(4)),
                    'fec': int(AR_PAT.fullmatch(r['config_id']).group(5)),
                    'llr': int(AR_PAT.fullmatch(r['config_id']).group(6)),
                    'credits': int(AR_PAT.fullmatch(r['config_id']).group(7)),
                    'ns3_us': actual, 'surrogate_us': pred,
                    'abs_err_pct': abs(pred - actual) / actual * 100,
                    'repetitions': r['repeats'], 'eta_global': 1.0,
                    'parameter_policy': 'calculated_only'})
    for r in a2a_rows:
        pred = uas.predict_a2a(r['data_size'], r['num_gpus'], r['credits'], r['ber'],
                               bool(r['fec']), bool(r['llr']), 15.0, eta=1.0)
        out.append({'collective': 'alltoall', 'algorithm': 'cnd',
                    'num_gpus': r['num_gpus'], 'data_size_bytes': r['data_size'],
                    'ber': r['ber'], 'fec': r['fec'], 'llr': r['llr'],
                    'credits': r['credits'], 'ns3_us': r['ns3_us'],
                    'surrogate_us': pred, 'abs_err_pct': abs(pred - r['ns3_us']) / r['ns3_us'] * 100,
                    'repetitions': r['repeats'], 'eta_global': 1.0,
                    'parameter_policy': 'calculated_only'})
    with open(OUT / 'e3_unified_analytic_surrogate.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    summary = []
    for scope in ['all', 'allreduce', 'alltoall']:
        sub = out if scope == 'all' else [x for x in out if x['collective'] == scope]
        errs = [x['abs_err_pct'] for x in sub]
        summary.append({'scope': scope, 'configurations': len(sub),
                        'mape_pct': float(np.mean(errs)),
                        'median_ape_pct': float(np.median(errs)),
                        'p95_ape_pct': float(np.percentile(errs, 95))})
    with open(OUT / 'e3_unified_analytic_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    return out, summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ar_rows = aggregate_ar()
    a2a_rows = aggregate_a2a()
    print(f'AR configs: {len(ar_rows)}; A2A configs: {len(a2a_rows)}')
    out, summary = evaluate(ar_rows, a2a_rows)
    for s in summary:
        print(f"{s['scope']}: n={s['configurations']} MAPE={s['mape_pct']:.2f}% "
              f"median={s['median_ape_pct']:.2f}% p95={s['p95_ape_pct']:.2f}%")
    # per-algorithm and per-size breakdown
    for algo in ['ring', 'tree', 'nvls', 'cnd']:
        sub = [x['abs_err_pct'] for x in out if x['algorithm'] == algo]
        if sub:
            print(f'  {algo:5s}: MAPE={np.mean(sub):.2f}% (n={len(sub)})')
    for sz in sorted(set(x['data_size_bytes'] for x in out)):
        sub = [x['abs_err_pct'] for x in out if x['data_size_bytes'] == sz]
        lab = f'{sz // 1048576}MB' if sz >= 1048576 else f'{sz // 1024}KB'
        print(f'  {lab:>5}: MAPE={np.mean(sub):.2f}% (n={len(sub)})')


if __name__ == '__main__':
    main()
