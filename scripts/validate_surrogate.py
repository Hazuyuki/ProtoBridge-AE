#!/usr/bin/env python3
from pathlib import Path
import sys, json
REPO_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(REPO_ROOT / 'src/gpu-cluster/tools/dse'))
from analytical_surrogate import AnalyticalSurrogate

s = AnalyticalSurrogate()

# Calibrate
with open(str(REPO_ROOT / 'configs/results/calibration/a800_ring_ar_baseline_v2.json')) as f:
    cal_data = json.load(f)
for r in cal_data:
    r['ber'] = 0
s.calibrate(cal_data)

# Validate
ns3 = {65536: 74.2, 262144: 122.5, 1048576: 189.9, 4194304: 465.4, 16777216: 1567.6}
print("Size(ns3)  ns3    pred  err%")
for sz, ns3v in sorted(ns3.items()):
    s.configure({
        'optical': {'ber': 0},
        'hardware': {'numGpus': 4},
        'topology': {'algorithm': 'ring'},
        'fec': {},
        'retry': {'enabled': False},
        'memory': {'remoteFraction': 0}
    })
    result = s.predict_latency_us(sz)
    pred = result['p50']
    err = abs(pred - ns3v) / ns3v * 100
    print(f"{sz:>8d}  {ns3v:>6.1f}  {pred:.1f}  {err:.1f}%")