#!/usr/bin/env python3
import csv, re, subprocess
from pathlib import Path

ROOT = Path('/share_data/zhuyu/ns-3.47')
BIN = ROOT / 'build/scratch/ns3.47-gpu-cluster-sim-default'
REF = Path('/share_data/zhuyu/nccl_scan_data/nccl_scan/summary/op-alltoall_algo-CollNetDirect_proto-Simple.csv')
OUTDIR = ROOT / 'doc/paper/experiments/exp1_protocolmodel/reproduced_cnd_a2a_simple'
SIZES = [1024,4096,16384,65536,262144,1048576,4194304,16777216,67108864,268435456,1073741824]
SEEDS = [1,2,3]

OUTDIR.mkdir(parents=True, exist_ok=True)
ref_rows = list(csv.DictReader(REF.open()))
measured = {}
for row in ref_rows:
    n = int(row['size_B'])
    if n > 0:
        measured.setdefault(n, []).append(float(row['out_time_us']))
measured = {n: sum(v)/len(v) for n,v in measured.items()}

raw=[]
for size in SIZES:
    for seed in SEEDS:
        args=[
            '--topology=switched','--collective=alltoall','--algorithm=collnetdirect',
            '--numGpus=8',f'--dataSize={size}','--bandwidth=850','--latency=400',
            '--startupLL=6750','--startupLL128=6750','--startupSIMPLE=6750',
            '--llThreshold=8192','--ll128Threshold=2097152','--numLanes=18',
            '--vcCredits=104857600','--sprayChunkSize=131072','--forceProtocol=3',
            '--fabricType=NVLink','--protocolModel=ns3::NcclProtocolModel',f'--RngRun={seed}',
            '--linksPerGpu=18','--switchVoqDepth=10000','--switchArbInterval=100','--linkDataRate=256'
        ]
        p=subprocess.run([str(BIN),*args],cwd=ROOT,text=True,capture_output=True,timeout=300)
        m=re.search(r'^simTimeUs=(\d+(?:\.\d+)?)$',p.stdout,re.M)
        if p.returncode or not m:
            raise RuntimeError(f'size={size} seed={seed} rc={p.returncode}\n{p.stdout}\n{p.stderr}')
        raw.append({'config_id':f'cnd-a2a-simple_s{size}_r{seed}','size_bytes':size,'seed':seed,'status':'complete','sim_time_us':float(m.group(1))})

raw_path=OUTDIR/'raw_runs.csv'
with raw_path.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)

legacy={1024:9.0,4096:9.0,16384:9.0,65536:9.2,262144:9.8,1048576:12.2,4194304:21.7,16777216:59.9,67108864:212.9,268435456:824.5,1073741824:3271.2}
summary=[]
for size in SIZES:
    vals=[r['sim_time_us'] for r in raw if r['size_bytes']==size]
    avg=sum(vals)/len(vals)
    hw=measured[size]
    summary.append({'size_bytes':size,'sim_time_us':avg,'legacy_sim_time_us':legacy[size],
                    'delta_vs_legacy_us':avg-legacy[size],
                    'exact_legacy_match':str(abs(avg-legacy[size])<1e-12).lower(),
                    'measured_us':hw,'abs_error_pct':abs(avg/hw-1)*100,'num_seeds':len(vals)})
summary_path=OUTDIR/'sim_vs_measured.csv'
with summary_path.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)

mape=sum(x['abs_error_pct'] for x in summary)/len(summary)
exact=sum(x['exact_legacy_match']=='true' for x in summary)
report=OUTDIR/'verification.txt'
report.write_text(f'rows={len(summary)}\nraw_runs={len(raw)}\nexact_legacy_matches={exact}/{len(summary)}\nMAPE={mape:.12f}%\n')
print(report.read_text(),end='')
print(summary_path)
