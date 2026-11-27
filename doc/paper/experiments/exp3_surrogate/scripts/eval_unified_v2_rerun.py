#!/usr/bin/env python3
"""Evaluate unified analytic surrogate v2 on the RERUN (current-binary) data.

Reads parsed_rerun/{results.csv, e3_a2a_cnd_runs.csv} (produced by
aggregate_rerun.py from raw_rerun/) and writes:
  parsed_rerun/e3_unified_v2_surrogate.csv   per-config
  parsed_rerun/e3_unified_v2_summary.csv     MAPE summary
"""
from __future__ import annotations

import csv
import importlib.util as ilu
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EXP = Path('/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp3_surrogate')
sys.path.insert(0, str(EXP / 'scripts'))
spec = ilu.spec_from_file_location('uas2', EXP / 'scripts/unified_analytic_surrogate_v2.py')
uas = ilu.module_from_spec(spec)
spec.loader.exec_module(uas)

AR_PAT = re.compile(r'e3_n(\d+)_(\w+)_s(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)_r(\d+)')
ALGO = {'rin': 'ring', 'tre': 'tree', 'nvl': 'nvls'}
STARTUPS = {'nvl': None}  # nvls uses its own 23us


def main(eta=1.0):
    out = []
    for r in csv.DictReader(open(EXP / 'parsed_rerun/results.csv')):
        m = AR_PAT.fullmatch(r['config_id'])
        if not m or r['status'] != 'complete':
            continue
        n, short, sz, ber, fec, llr, cr, _seed = m.groups()
        algo = ALGO[short]
        startup = float(r.get('startupLLNs') or 15000) / 1000.0
        if algo == 'nvls':
            startup = float(r.get('startupNVLSNs') or 23000) / 1000.0
        pred = uas.predict(int(sz), int(n), algo, int(cr), ber=float(ber),
                           fec=int(fec) > 0, llr=int(llr) > 0,
                           startup_us=startup, eta=eta)
        actual = float(r['simTimeUs'])
        if actual <= 0 or pred <= 0 or not np.isfinite(pred):
            continue
        out.append(dict(collective='allreduce', algorithm=algo, num_gpus=int(n),
                        data_size_bytes=int(sz), ber=float(ber), fec=int(fec),
                        llr=int(llr), credits=int(cr), ns3_us=actual,
                        surrogate_us=pred, abs_err_pct=abs(pred - actual) / actual * 100,
                        eta_global=eta, parameter_policy='calculated_only'))
    for r in csv.DictReader(open(EXP / 'parsed_rerun/e3_a2a_cnd_runs.csv')):
        pred = uas.predict(int(r['data_size']), int(r['num_gpus']), 'cnd',
                           int(r['credits']), ber=float(r['ber']),
                           fec=int(r['fec']) > 0, llr=int(r['llr']) > 0,
                           startup_us=15.0, eta=eta)
        actual = float(r['ns3_us'])
        if actual <= 0 or pred <= 0 or not np.isfinite(pred):
            continue
        out.append(dict(collective='alltoall', algorithm='cnd',
                        num_gpus=int(r['num_gpus']), data_size_bytes=int(r['data_size']),
                        ber=float(r['ber']), fec=int(r['fec']), llr=int(r['llr']),
                        credits=int(r['credits']), ns3_us=actual, surrogate_us=pred,
                        abs_err_pct=abs(pred - actual) / actual * 100,
                        eta_global=eta, parameter_policy='calculated_only'))

    with open(EXP / 'parsed_rerun/e3_unified_v2_surrogate.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    summary = []
    for scope in ['all', 'allreduce', 'alltoall']:
        sub = out if scope == 'all' else [x for x in out if x['collective'] == scope]
        errs = [x['abs_err_pct'] for x in sub]
        summary.append(dict(scope=scope, configurations=len(sub),
                            mape_pct=float(np.mean(errs)),
                            median_ape_pct=float(np.median(errs)),
                            p95_ape_pct=float(np.percentile(errs, 95))))
    with open(EXP / 'parsed_rerun/e3_unified_v2_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(f"{s['scope']}: n={s['configurations']} MAPE={s['mape_pct']:.2f}% "
              f"median={s['median_ape_pct']:.2f}% p95={s['p95_ape_pct']:.2f}%")
    for algo in ['ring', 'tree', 'nvls', 'cnd']:
        sub = [x['abs_err_pct'] for x in out if x['algorithm'] == algo]
        if sub:
            print(f'  {algo:5s}: MAPE={np.mean(sub):.2f}% (n={len(sub)})')
    for sz in sorted(set(x['data_size_bytes'] for x in out)):
        sub = [x['abs_err_pct'] for x in out if x['data_size_bytes'] == sz]
        lab = f'{sz // 1048576}MB' if sz >= 1048576 else f'{sz // 1024}KB'
        print(f'  {lab:>5}: MAPE={np.mean(sub):.2f}% (n={len(sub)})')


if __name__ == '__main__':
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
