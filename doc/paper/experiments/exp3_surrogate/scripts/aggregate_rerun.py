#!/usr/bin/env python3
"""Average completed AllReduce and AllToAll packet runs for Figures 11 and 12."""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parents[5] / "runs/paper/surrogate-figures"
AR_PAT = re.compile(r'e3_n(\d+)_(\w+)_s(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)_r(\d+)')
ALGO = {'rin': 'ring', 'tre': 'tree', 'nvl': 'nvls'}


def aggregate_ar(source=OUTPUT / "packets/runs.csv", destination=OUTPUT / "allreduce.csv"):
    groups = defaultdict(list)
    with open(source, newline="") as stream:
        for r in csv.DictReader(stream):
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
    if not rows:
        raise ValueError(f'No completed AllReduce measurements in {source}')
    cols = list(rows[0].keys())
    with open(destination, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return rows


def aggregate_a2a(source=OUTPUT / "packets/runs.csv", destination=OUTPUT / "alltoall.csv"):
    groups = defaultdict(list)
    pat = re.compile(r'e3a_n(\d+)_cnd_s(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)_r(\d+)')
    with open(source, newline="") as stream:
        for r in csv.DictReader(stream):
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
    if not rows:
        raise ValueError(f'No completed AllToAll measurements in {source}')
    with open(destination, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT.parent,
                        help="experiment output root containing surrogate-figures/packets/runs.csv")
    dest = parser.parse_args().output / "surrogate-figures"
    source = dest / "packets/runs.csv"
    aggregate_ar(source, dest / "allreduce.csv")
    aggregate_a2a(source, dest / "alltoall.csv")
