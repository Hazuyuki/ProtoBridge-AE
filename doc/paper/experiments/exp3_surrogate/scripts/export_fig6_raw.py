#!/usr/bin/env python3
"""Export the RAW (un-normalized) data behind paper Fig 6 (a)-(d).

Fig 6 plots NORMALIZED latency (ratio to the mechanism-free baseline).
This script exports the pre-normalization values, reconstructed from the
same primary sources used by analyze_mechanism_formulas.py:

  (a) Credit pressure — exp2 mechanism_validation_results.csv
      (mechanism=credit, scenario=size_sweep): raw ns-3 transfer time
      observed_us = packets*payload/simulated, plus the baseline
      (serialization+delay) and the surrogate formula value.
  (b) FEC coding — mechanism=wire_fec, scenario=size_sweep:
      raw ns-3 wire time (simulated, ns) for the payload, plus the
      formula wire bytes.
  (c) High-BER retry — exp3 e3m_retry / e3m_retry_base logs (5 seeds each):
      raw mean ns-3 latency in us for BER=1e-3 vs BER=0, plus the
      white-box formula prediction.
  (d) 10% output contention — exp3_contention_surrogate_audit.csv
      (offered_load=0.10, burst=1): raw simulated_us, baseline_us,
      formula_us.

Output: parsed/exp3_mechanism_formula_validation_raw.csv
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


def wire_time(payload_bytes, rate_bps):
    return round((payload_bytes + WIRE_HEADER_BYTES) * 8 / rate_bps * 1e9) * 1e-9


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
    packet_time = wire_time(payload, rate)
    credit_time = wire_time(0, rate)
    serial = packets * packet_time
    base = serial + delay
    observed = packets * payload / float(row['simulated'])
    bdp = (packet_time + 2 * delay + credit_time) / packet_time
    formula = serial * max(1.0, bdp / credits) + delay
    rows_out.append({
        'mechanism': 'Credit pressure', 'size_mib': packets * payload / 1024**2,
        'raw_observed_us': observed * 1e6, 'raw_baseline_us': base * 1e6,
        'raw_formula_us': formula * 1e6,
        'raw_ratio_observed': observed / base, 'raw_ratio_formula': formula / base,
        'source': 'exp2 mechanism_validation_results credit/size_sweep',
        'config': (f"rate={row['rate_gbps']}Gbps delay={row['delay_ns']}ns "
                   f"pkt={payload}B n={packets} cr={credits}")})

# ---------- (b) FEC coding ----------
for row in mb:
    if row['mechanism'] != 'fec_wire' or row['scenario'] != 'size_sweep':
        continue
    payload = int(row['payload_bytes'])
    codewords = math.ceil(payload * 8 / (514 * 10))
    formula_bytes = math.ceil(codewords * 544 * 10 / 8)
    # ns-3 wire time for the payload in ns -> us
    observed_wire_us = float(row['simulated']) / 1e3 if float(row['simulated']) > 1e3 \
        else float(row['simulated'])
    rows_out.append({
        'mechanism': 'FEC coding', 'size_mib': payload / 1024**2,
        'raw_observed_us': observed_wire_us, 'raw_baseline_us': payload / 1024**2,
        'raw_formula_us': formula_bytes / 1024**2,
        'raw_ratio_observed': float(row['simulated']) / payload,
        'raw_ratio_formula': formula_bytes / payload,
        'source': 'exp2 mechanism_validation_results fec_wire/size_sweep',
        'config': f"payload={payload}B RS(544,514,t=15)"})


# ---------- (c) high-BER retry ----------
g = defaultdict(list)
for f in glob.glob(str(EXP3 / 'logs/e3m_*_r*.log')):
    m = re.fullmatch(r'.*e3m_(\w+)_s(\d+)_cr(\d+)_ber([\d.]+)_r(\d+)\.log', f)
    if not m:
        continue
    txt = open(f).read()
    mm = re.search(r'simTimeUs=([0-9.]+)', txt)
    if mm:
        g[(m.group(1), int(m.group(2)))].append(float(mm.group(1)))
means = {k: float(np.mean(v)) for k, v in g.items()}

sys.path.insert(0, str(ROOT / 'protobridge/surrogate/theory'))
from whitebox_surrogate_v2 import make_surrogate  # noqa: E402
model = make_surrogate('tree')
for size_mib in SIZES:
    size = size_mib * 1024**2
    obs = means[('retry', size)]
    base_obs = means[('retry_base', size)]
    common = dict(data_bytes=size, num_gpus=8, algo='tree', credits=128,
                  startup_us=15.0, fec_enabled=True, fec_n=550, fec_k=514,
                  fec_t=18, collective='allreduce')
    base_pred = model.predict(**common)
    formula = model.predict(**common, ber=1e-3, llr_enabled=True,
                            retry_mode='sack')
    rows_out.append({
        'mechanism': 'High-BER retry', 'size_mib': size_mib,
        'raw_observed_us': obs, 'raw_baseline_us': base_obs,
        'raw_formula_us': formula, 'raw_ratio_observed': obs / base_obs,
        'raw_ratio_formula': formula / base_pred,
        'source': 'exp3 e3m_retry(e1-3)/e3m_retry_base(0) logs, 5-seed mean',
        'config': 'tree n8 cr128 fec(550,514,18) llr=SACK ber=1e-3'})

# ---------- (d) 10% output contention ----------
ca = list(csv.DictReader(open(EXP3 / 'parsed/exp3_contention_surrogate_audit.csv')))
for row in ca:
    if not math.isclose(float(row['offered_load']), 0.10) \
            or int(row['burst_packets']) != 1:
        continue
    rows_out.append({
        'mechanism': 'Output contention', 'size_mib': float(row['size_mib']),
        'raw_observed_us': float(row['simulated_us']),
        'raw_baseline_us': float(row['baseline_us']),
        'raw_formula_us': float(row['formula_us']),
        'raw_ratio_observed': float(row['simulated_us']) / float(row['baseline_us']),
        'raw_ratio_formula': float(row['formula_us']) / float(row['baseline_us']),
        'source': 'exp3 exp3_contention_surrogate_audit (load=0.10, burst=1)',
        'config': f"phase={row['phase']}"})

out = EXP3 / 'parsed/exp3_mechanism_formula_validation_raw.csv'
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
    w.writeheader()
    for r in rows_out:
        w.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v)
                    for k, v in r.items()})
print(f'wrote {out} ({len(rows_out)} rows)')
for m in ['Credit pressure', 'FEC coding', 'High-BER retry', 'Output contention']:
    sub = [r for r in rows_out if r['mechanism'] == m]
    print(f'  {m}: {len(sub)} rows, sizes {[r["size_mib"] for r in sub]}')
