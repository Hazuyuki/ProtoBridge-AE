#!/usr/bin/env python3
"""Joint AR + A2A(CND) surrogate MAPE evaluation.

A2A/CND surrogate (same mechanism-factor structure as the paper):
  T = startup
      + (N-1) * T_step_fixed            # per-step VOQ/arbiter pipeline (0.9us, from switch params)
      + T_serial_port * Phi_fec         # per-output-port byte serialization, 18 links x 500 Gb/s
      + T_pkt_pipeline                  # per-packet VOQ+cut-through pipeline at the hot port
      + T_retx                          # SACK retransmission, per-packet time x extra rounds
where:
  T_serial_port = (N-1)*D/N / (18*500/8 GBytes/us)
  T_pkt_pipeline = packets_per_port * (spray_serial + cutThrough + voq_wait)
    packets_per_port = (N-1)*(D/N/chunk)
    spray_serial = chunk/18/(500/8*1e9/1e6)/1e6 us = 0.114us
    cutThrough = 0.2us, voq_wait = 0.3us (avg arbitration with 18 competing inputs @100ns)
  Phi_fec = 544/514 if FEC else 1
  T_retx = steps * T_chunk * (E[Amax]-1)   [corrected Eq. 8: per-packet time]
"""
import csv, re, math, importlib.util
from collections import defaultdict
import numpy as np

spec = importlib.util.spec_from_file_location('v2head', '/share_data/zhuyu/ns-3.47/doc/paper/experiments/whitebox_surrogate_v2.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

CHUNK = 131072
PORT_BW = 18 * 500 / 8 * 1e9 / 1e6      # bytes/us = 1,125,000
SPRAY_SERIAL = CHUNK / 18 / (500/8*1e9/1e6)  # 0.1144 us
CUT_THROUGH = 0.2
VOQ_WAIT = 0.3
T_STEP_FIXED = 0.9                       # per-step VOQ fill + arbiter (switch params)

def surrogate_a2a(D, N, cr, ber, fec, llr, startup_us=15.0):
    steps = N - 1
    per_dest = D / N
    # bytes
    T_serial_port = (N-1) * per_dest / PORT_BW
    # packet pipeline at hot port
    packets = (N-1) * max(1.0, per_dest / CHUNK)
    T_pkt = packets * (SPRAY_SERIAL + CUT_THROUGH + VOQ_WAIT)
    # credit: window = cr packets per VC; A2A concurrent flows share VC -> dilution
    # (keep the paper's Phi_credit with the same BDP model, dilution by N-1 flows)
    bdp = 177000 * (CHUNK/177000 + 0.8 + 0.2) / CHUNK  # ~1.9us RTT / chunk -> ~2.57
    phi_credit = max(1.0, bdp / (cr / (N-1))) if cr > 0 else 1.0
    # FEC
    phi_fec = 544/514 if fec else 1.0
    # retransmission (SACK, corrected per-packet Eq. 8)
    T_retx = 0.0
    if llr and ber > 0:
        eff_ber = ber * (544/514) if fec else ber
        p_pkt = 1 - math.exp(-eff_ber * CHUNK * 8)
        if p_pkt > 0 and p_pkt < 0.999:
            e_amax = 1.0 / (1.0 - p_pkt)
            T_chunk = CHUNK / PORT_BW / (N-1)  # per-packet time on shared port
            T_retx = steps * T_chunk * max(0.0, e_amax - 1.0)
    return startup_us + steps*T_STEP_FIXED + (T_serial_port * phi_fec + T_pkt) * phi_credit + T_retx

def load_ar(path):
    rows = list(csv.DictReader(open(path)))
    agg = defaultdict(list)
    for r in rows:
        m = re.match(r'e3_n(\d+)_(\w+)_s(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)_r(\d+)', r['config_id'])
        if m and r['status'] == 'complete' and float(r.get('simTimeUs') or 0) > 0:
            agg[m.groups()[:7]].append((float(r['simTimeUs']), r))
    out = []
    algos = {'rin': 'ring', 'tre': 'tree', 'nvl': 'nvls'}
    sur = {'ring': mod.make_h200_ring_theory(), 'tree': mod.make_h200_tree_theory(), 'nvls': mod.make_h200_nvls_theory()}
    for (n, algo, sz, ber, fec, llr, cr), runs in agg.items():
        ns3 = np.mean([x[0] for x in runs])
        row = runs[0][1]
        pred = sur[algos[algo]].predict(int(sz), int(n), algos[algo], int(cr),
            ber=float(ber), fec_enabled=int(fec) > 0, llr_enabled=int(llr) > 0,
            startup_us=float(row.get('startupLLNs') or 15000) / 1000)
        out.append(('allreduce', algos[algo], int(n), int(sz), float(ber), int(fec), int(llr), int(cr), ns3, pred))
    return out

def load_a2a(path):
    rows = list(csv.DictReader(open(path)))
    agg = defaultdict(list)
    for r in rows:
        if r['status'] == 'complete' and r['simTimeUs']:
            key = (r['num_gpus'], r['data_size'], r['ber'], r['fec'], r['llr'], r['credits'])
            agg[key].append(float(r['simTimeUs']))
    out = []
    for (n, sz, ber, fec, llr, cr), sims in agg.items():
        ns3 = np.mean(sims)
        pred = surrogate_a2a(int(sz), int(n), int(cr), float(ber), int(fec), int(llr))
        out.append(('alltoall', 'cnd', int(n), int(sz), float(ber), int(fec), int(llr), int(cr), ns3, pred))
    return out

def mape(rows):
    errs = [abs(p - a) / a * 100 for _, _, _, _, _, _, _, _, a, p in rows if a > 0 and p > 0]
    return np.mean(errs), len(errs)

if __name__ == '__main__':
    ar = load_ar('/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp3_surrogate/parsed/results.csv')
    a2a = load_a2a('/tmp/rev_experiments/e3_a2a_cnd_runs.csv')
    m_ar, n_ar = mape(ar)
    m_a2a, n_a2a = mape(a2a)
    m_all, n_all = mape(ar + a2a)
    print(f'AllReduce (577 configs): MAPE={m_ar:.2f}%')
    print(f'AllToAll CND ({n_a2a} configs): MAPE={m_a2a:.2f}%')
    print(f'Combined ({n_all}): MAPE={m_all:.2f}%')
    for name, rows in [('AR', ar), ('A2A', a2a), ('ALL', ar + a2a)]:
        by_size = defaultdict(list)
        for r in rows:
            by_size[r[3]].append(abs(r[9] - r[8]) / r[8] * 100)
        print(f'{name} by size: ' + ', '.join(f'{s//1024}K={np.mean(e):.1f}%' for s, e in sorted(by_size.items())))
    with open('/tmp/rev_experiments/e3_ar_plus_a2a.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['collective','algorithm','num_gpus','data_size','ber','fec','llr','credits','ns3_us','surrogate_us','abs_err_pct'])
        for r in ar + a2a:
            w.writerow(list(r[:9]) + [f'{r[9]:.2f}', f'{abs(r[9]-r[8])/r[8]*100:.2f}'])
    print('saved /tmp/rev_experiments/e3_ar_plus_a2a.csv')
