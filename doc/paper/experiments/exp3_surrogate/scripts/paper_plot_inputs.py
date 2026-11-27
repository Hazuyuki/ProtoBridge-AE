"""Read the packet observations and evaluate the two analytical models used in the paper plots."""
import csv
import re

from unified_analytic_surrogate_v2 import predict as uas_predict

AR_PAT = re.compile(r'e3_n(\d+)_(\w+)_s(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)_r(\d+)')


def load_configs(allreduce, alltoall):
    configs = []
    for r in csv.DictReader(open(allreduce)):
        m = AR_PAT.fullmatch(r['config_id'])
        if m and r['status'] == 'complete':
            n, sh, sz, ber, fec, llr, cr, _ = m.groups()
            algo = {'rin': 'ring', 'tre': 'tree', 'nvl': 'nvls'}[sh]
            startup = float(r.get('startupNVLSNs' if algo == 'nvls' else 'startupLLNs')
                            or (23000 if algo == 'nvls' else 15000)) / 1000.0
            pred = uas_predict(int(sz), int(n), algo, int(cr), ber=float(ber),
                               fec=int(fec) > 0, llr=int(llr) > 0,
                               startup_us=startup)
            configs.append({'config_id': re.sub(r'_r\d+$', '', r['config_id']),
                            'collective': 'allreduce', 'algo': algo,
                            'num_gpus': int(n), 'data_size': int(sz),
                            'ber': float(ber), 'fec': int(fec), 'llr': int(llr),
                            'credits': int(cr), 'actual_us': float(r['simTimeUs']),
                            'surrogate_us': pred, 'repeats': int(r.get('repeats', 3)),
                            'startup_us': startup})
    for r in csv.DictReader(open(alltoall)):
        pred = uas_predict(int(r['data_size']), int(r['num_gpus']), 'cnd',
                           int(r['credits']), ber=float(r['ber']),
                           fec=int(r['fec']) > 0, llr=int(r['llr']) > 0,
                           startup_us=15.0)
        configs.append({'config_id': (f"e3a_n{r['num_gpus']}_cnd_s{r['data_size']}"
                                      f"_ber{r['ber']}_fec{r['fec']}_llr{r['llr']}"
                                      f"_cr{r['credits']}"),
                        'collective': 'alltoall', 'algo': 'cnd',
                        'num_gpus': int(r['num_gpus']), 'data_size': int(r['data_size']),
                        'ber': float(r['ber']), 'fec': int(r['fec']), 'llr': int(r['llr']),
                        'credits': int(r['credits']), 'actual_us': float(r['ns3_us']),
                        'surrogate_us': pred, 'repeats': int(r.get('repeats', 3)),
                        'startup_us': 15.0})
    for c in configs:
        if c['algo'] == 'ring':
            bw, wire = 170.0, c['data_size'] * (c['num_gpus'] - 1) / c['num_gpus']
        elif c['algo'] == 'cnd':
            bw, wire = 850.0, c['data_size'] * (c['num_gpus'] - 1) / c['num_gpus']
        else:
            bw, wire = 850.0, c['data_size']
        c['lbw_us'] = 15.0 + wire / (bw / 8.0 * 1000.0)
    return configs
