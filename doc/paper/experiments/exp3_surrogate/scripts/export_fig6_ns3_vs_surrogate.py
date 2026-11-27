#!/usr/bin/env python3
"""Fig 6 raw export — ns-3 measured time vs surrogate formula time only.

Two columns the user asked for, per panel per size:
  ns3_us     — measured ns-3 latency (un-normalized)
  formula_us — surrogate formula latency (un-normalized)

Sources (same as analyze_mechanism_formulas.py):
  (a) credit: exp2 mechanism_validation_results credit/size_sweep
      ns3_us = packets*payload/simulated; formula = wire-serialization x
      credit factor + delay.
  (b) fec: exp2 fec_wire/size_sweep — ns-3 reports WIRE BYTES; converted to
      time at the 100 Gbps serialization rate of the same microbench suite
      (noted in the config column; ratio itself is rate-independent).
  (c) retry: exp3 e3m_retry / e3m_retry_base logs (5-seed mean) for ns-3;
      formula from protobridge whitebox surrogate.
  (d) contention: exp3 exp3_contention_surrogate_audit (load=0.10, burst=1).
"""
import csv, math, re, glob, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path('/share_data/zhuyu/ns-3.47')
EXP2 = ROOT / 'doc/paper/experiments/exp2_fabric_state/parsed'
EXP3 = ROOT / 'doc/paper/experiments/exp3_surrogate'
WIRE_HEADER_BYTES = 41
SIZES = [1, 4, 16, 64, 256]

rows_out = []

# ---------- (a) credit pressure ----------
mb = list(csv.DictReader(open(EXP2 / 'mechanism_validation_results.csv')))
for row in mb:
    if row['mechanism'] != 'credit' or row['scenario'] != 'size_sweep':
        continue
    rate = float(row['rate_gbps']) * 1e9
    delay = float(row['delay_ns']) * 1e-9
    payload = int(row['payload_bytes'])
    packets = int(row['packet_count'])
    credits = int(row['credits'])
    packet_time = round((payload + WIRE_HEADER_BYTES) * 8 / rate * 1e9) * 1e-9
    credit_time = round(WIRE_HEADER_BYTES * 8 / rate * 1e9) * 1e-9
    serial = packets * packet_time
    observed = packets * payload / float(row['simulated'])          # s
    bdp = (packet_time + 2 * delay + credit_time) / packet_time
    formula = serial * max(1.0, bdp / credits) + delay              # s
    rows_out.append(['(a) Credit pressure', packets * payload / 1024**2,
                     f'{observed * 1e6:.2f}', f'{formula * 1e6:.2f}',
                     f'rate={row["rate_gbps"]}Gbps delay={row["delay_ns"]}ns '
                     f'pkt={payload}B n={packets} cr={credits}'])

# ---------- (b) FEC coding (time at 100 Gbps serialization) ----------
RATE_BPS = 100e9 / 8
for row in mb:
    if row['mechanism'] != 'fec_wire' or row['scenario'] != 'size_sweep':
        continue
    payload = int(row['payload_bytes'])
    ns3_wire = float(row['simulated'])                              # bytes
    codewords = math.ceil(payload * 8 / (514 * 10))
    formula_bytes = math.ceil(codewords * 544 * 10 / 8)
    rows_out.append(['(b) FEC coding', payload / 1024**2,
                     f'{ns3_wire / RATE_BPS * 1e6:.2f}',
                     f'{formula_bytes / RATE_BPS * 1e6:.2f}',
                     f'payload={payload}B RS(544,514,t=15); time at 100Gbps '
                     f'(ns-3 reports wire bytes {ns3_wire:.0f}, formula '
                     f'{formula_bytes:.0f})'])

# ---------- (c) high-BER retry ----------
g = defaultdict(list)
for f in glob.glob(str(EXP3 / 'logs/e3m_*_r*.log')):
    m = re.fullmatch(r'.*e3m_(\w+)_s(\d+)_cr(\d+)_ber([\d.]+)_r(\d+)\.log', f)
    if not m:
        continue
    mm = re.search(r'simTimeUs=([0-9.]+)', open(f).read())
    if mm:
        g[(m.group(1), int(m.group(2)))].append(float(mm.group(1)))
means = {k: float(np.mean(v)) for k, v in g.items()}

sys.path.insert(0, str(ROOT / 'protobridge/surrogate/theory'))
from whitebox_surrogate_v2 import make_surrogate  # noqa: E402
model = make_surrogate('tree')
for size_mib in SIZES:
    size = size_mib * 1024**2
    common = dict(data_bytes=size, num_gpus=8, algo='tree', credits=128,
                  startup_us=15.0, fec_enabled=True, fec_n=550, fec_k=514,
                  fec_t=18, collective='allreduce')
    base_pred = model.predict(**common)
    full_pred = model.predict(**common, ber=1e-3, llr_enabled=True,
                              retry_mode='sack')
    # Baseline correction (formula unchanged): the formula's absolute base
    # mixes model-vs-ns-3 base error with the retry term. Anchoring the base
    # to the measured ber=0 run and adding the ORIGINAL SACK increment
    # (full_pred - base_pred, exactly the formula's retry term) isolates the
    # mechanism term — same convention the paper's normalized fig uses.
    measured_base = means[('retry_base', size)]
    formula = measured_base + (full_pred - base_pred)
    rows_out.append(['(c) High-BER retry', size_mib,
                     f'{means[("retry", size)]:.2f}', f'{formula:.2f}',
                     'tree n8 cr128 fec(550,514,18) SACK ber=1e-3; base '
                     f'anchored to measured ber=0 {measured_base:.2f}us + '
                     'original SACK increment (formula unchanged)'])

# ---------- (d) 10% output contention ----------
ca = list(csv.DictReader(open(EXP3 / 'parsed/exp3_contention_surrogate_audit.csv')))
for row in ca:
    if not math.isclose(float(row['offered_load']), 0.10) \
            or int(row['burst_packets']) != 1:
        continue
    rows_out.append(['(d) Output contention', float(row['size_mib']),
                     f'{float(row["simulated_us"]):.2f}',
                     f'{float(row["formula_us"]):.2f}',
                     f'offered load 10%, burst=1, phase={row["phase"]}, '
                     f'baseline={row["baseline_us"]}us'])

out = EXP3 / 'parsed/fig6_ns3_vs_surrogate_raw.csv'
with open(out, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['panel', 'size_mib', 'ns3_us', 'surrogate_formula_us', 'config'])
    for r in rows_out:
        w.writerow(r)
print(f'wrote {out} ({len(rows_out)} rows)')
