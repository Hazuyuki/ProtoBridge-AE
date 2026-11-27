#!/usr/bin/env python3
"""Re-run the FULL exp3 grid (AR + A2A) with the current binary.

- AR: 1980 commands from commands/exp3_1_commands.csv (660 configs x 3 seeds)
- A2A: regenerated CND grid (same skip rules as run_e3_a2a_cnd.py, 660 runs)
- Results written to a NEW directory (raw_rerun/) — original data untouched.
- 32 parallel workers (128 cores available).
- Timeout 300s per run; 256MB/1e-6 no-FEC storm cases allowed to time out.
"""
import csv
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path('/share_data/zhuyu/ns-3.47')
AR_CMDS = ROOT / 'doc/paper/experiments/exp3_surrogate/commands/exp3_1_commands.csv'
OUT_DIR = ROOT / 'doc/paper/experiments/exp3_surrogate/raw_rerun'
OUT_DIR.mkdir(parents=True, exist_ok=True)
AR_CSV = OUT_DIR / 'ar_runs.csv'
A2A_CSV = OUT_DIR / 'a2a_runs.csv'
NS3_BIN = str(ROOT / 'build/scratch/ns3.47-gpu-cluster-sim')
WORKERS = 32
TIMEOUT = 300

ENV = dict(os.environ)
asan = subprocess.run(['bash', '-c',
    "find /usr/lib /usr/local -name 'libasan.so*' 2>/dev/null | head -1"],
    capture_output=True, text=True).stdout.strip()
if asan:
    ENV['LD_PRELOAD'] = asan

AR_COLNAMES = ('config_id,algorithm,bandwidthGbps,collective,dataSize,latencyNs,numGpus,'
               'protocolModel,simTimeUs,startupLL128Ns,startupLLNs,startupNVLSNs,'
               'startupSIMPLENs,status,topology,reorderEvents,reorderMaxOccupancy,elapsed_s\n')

def parse_fields(tag, text):
    out = {}
    pats = {
        'status': r'status=(\w+)', 'simTimeUs': r'simTimeUs=([\d.]+)',
        'topology': r'topology=(\w+)', 'collective': r'collective=(\w+)',
        'algorithm': r'algorithm=(\w+)', 'bandwidthGbps': r'bandwidthGbps=([\d.]+)',
        'latencyNs': r'latencyNs=(\d+)', 'numGpus': r'numGpus=(\d+)',
        'dataSize': r'dataSize=(\d+)', 'protocolModel': r'protocolModel=(\w+::\w+)',
        'startupLL128Ns': r'startupLL128Ns=(\d+)', 'startupLLNs': r'startupLLNs=(\d+)',
        'startupNVLSNs': r'startupNVLSNs=(\d+)', 'startupSIMPLENs': r'startupSIMPLENs=(\d+)',
        'reorderEvents': r'reorderEvents=(\d+)', 'reorderMaxOccupancy': r'reorderMaxOccupancy=(\d+)',
    }
    for k, p in pats.items():
        m = re.search(p, text)
        if m:
            out[k] = m.group(1)
    return out

def run_one(item):
    cid, cmd = item
    t0 = time.time()
    try:
        r = subprocess.run(cmd.split(), capture_output=True, text=True,
                           timeout=TIMEOUT, env=ENV, cwd=str(ROOT))
        text = r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return cid, {'status': 'timeout'}, time.time() - t0
    except Exception:
        return cid, {'status': 'error'}, time.time() - t0
    f = parse_fields(cid, text)
    if 'status' not in f:
        f['status'] = 'no_result'
    return cid, f, time.time() - t0

def drain_csv(path, colnames, jobs, label):
    n_total = len(jobs)
    n_done = 0
    t0 = time.time()
    with open(path, 'w') as f:
        f.write(colnames)
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(run_one, j): j[0] for j in jobs}
        for fut in as_completed(futs):
            cid, fields, elapsed = fut.result()
            base = futs[fut]
            row = dict.fromkeys(colnames.strip().split(','), '')
            row['config_id'] = cid
            row.update({k: v for k, v in fields.items() if k in row})
            row['elapsed_s'] = f'{elapsed:.1f}'
            with open(path, 'a') as f:
                f.write(','.join(row[c] for c in colnames.strip().split(',')) + '\n')
            n_done += 1
            if n_done % 120 == 0:
                print(f'[{label}] {n_done}/{n_total} ({time.time()-t0:.0f}s)', flush=True)
    print(f'[{label}] DONE {n_done}/{n_total} in {time.time()-t0:.0f}s -> {path}', flush=True)

def main():
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if which in ('ar', 'all'):
        jobs = [(r['config_id'], r['command'])
                for r in csv.DictReader(open(AR_CMDS))]
        drain_csv(AR_CSV, AR_COLNAMES, jobs, 'AR')
    if which in ('a2a', 'all'):
        # regenerate the CND grid exactly as run_e3_a2a_cnd.py did
        scales = [8, 16]
        sizes = [4096, 65536, 1048576, 16777216, 268435456]
        bers = [0, 1e-10, 1e-8, 1e-6, 1e-4]
        fec_modes = [0, 1]
        llr_modes = [0, 1]
        credits = [32, 128]
        seeds = [1, 2, 3]
        jobs = []
        for n in scales:
            for sz in sizes:
                for ber in bers:
                    for fec in fec_modes:
                        for llr in llr_modes:
                            for cr in credits:
                                if ber == 0 and (fec > 0 or llr):
                                    continue
                                if ber == 0 and cr != 32:
                                    continue
                                if not fec and llr and ber >= 1e-6 and cr < 128:
                                    continue
                                if not fec and llr and ber >= 1e-4:
                                    continue
                                if not fec and not llr and ber > 0:
                                    continue
                                for seed in seeds:
                                    cid = f'e3a_n{n}_cnd_s{sz}_ber{ber}_fec{fec}_llr{llr}_cr{cr}_r{seed}'
                                    args = (
                                        f'--topology=switched --collective=alltoall '
                                        f'--algorithm=collnetdirect '
                                        f'--numGpus={n} --dataSize={sz} '
                                        f'--bandwidth=850 --latency=400 '
                                        f'--startupLL=15000 --startupLL128=15000 '
                                        f'--startupSIMPLE=15000 '
                                        f'--llThreshold=8192 --ll128Threshold=2097152 '
                                        f'--numLanes=18 --vcCredits={cr} '
                                        f'--sprayChunkSize=131072 '
                                        f'--forceProtocol=1 --fabricType=1 '
                                        f'--protocolModel=ns3::NcclProtocolModel '
                                        f'--linksPerGpu=18 --switchVoqDepth=10000 '
                                        f'--switchArbInterval=100 '
                                        f'--linkDataRate=500 '
                                        f'--RngRun={seed}'
                                    )
                                    if ber > 0:
                                        args += f' --ber={ber}'
                                    if fec > 0:
                                        args += ' --fecN=544 --fecK=514 --fecT=15'
                                    if llr:
                                        args += ' --llrEnabled=1'
                                    jobs.append((cid, f'{NS3_BIN} {args}'))
        colnames = ('config_id,collective,algorithm,num_gpus,data_size,ber,fec,llr,'
                    'credits,seed,simTimeUs,status,elapsed_s\n')
        drain_csv(A2A_CSV, colnames, jobs, 'A2A')

if __name__ == '__main__':
    main()
