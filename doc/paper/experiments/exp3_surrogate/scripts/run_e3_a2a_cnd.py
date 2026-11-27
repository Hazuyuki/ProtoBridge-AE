#!/usr/bin/env python3
"""Run the exp3-style grid with collective=alltoall + algorithm=collnetdirect (CND).

Same configuration template as exp3_1 (Fig 11's dataset):
  - SCALES [8, 16], SIZES [4096, 65536, 1048576, 16777216, 268435456]
  - BERS [0, 1e-10, 1e-8, 1e-6, 1e-4], FEC [0,1], LLR [0,1], CREDITS [32, 128], SEEDS [1,2,3]
  - Same skip rules as gen_exp3_1_commands.py
  - CND uses: switched topology, linksPerGpu=18, linkDataRate=500, bw=850, startup=15000
    (mirroring exp1's cnd-a2a template and exp3's tree/nvls switched settings)

Output: runs/e3_a2a_cnd_runs.csv  (raw per-seed rows)
"""
import subprocess, re, os, sys, time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]

NS3_BIN = str(REPO_ROOT / 'build/scratch/ns3.47-gpu-cluster-sim')
OUT = REPO_ROOT / "runs/e3_a2a_cnd_runs.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)

SCALES = [8, 16]
SIZES = [4096, 65536, 1048576, 16777216, 268435456]
BERS = [0, 1e-10, 1e-8, 1e-6, 1e-4]
FEC_MODES = [0, 1]
LLR_MODES = [0, 1]
CREDITS = [32, 128]
SEEDS = [1, 2, 3]

env = dict(os.environ)
env["LD_PRELOAD"] = subprocess.run(
    ["bash", "-c", "find /usr/lib /usr/local -name 'libasan.so*' 2>/dev/null | head -1"],
    capture_output=True, text=True).stdout.strip()

commands = []
for n in SCALES:
    for sz in SIZES:
        for ber in BERS:
            for fec in FEC_MODES:
                for llr in LLR_MODES:
                    for cr in CREDITS:
                        # exp3_1 skip rules (identical)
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
                        for seed in SEEDS:
                            cid = f"e3a_n{n}_cnd_s{sz}_ber{ber}_fec{fec}_llr{llr}_cr{cr}_r{seed}"
                            args = (
                                f"--topology=switched --collective=alltoall --algorithm=collnetdirect "
                                f"--numGpus={n} --dataSize={sz} "
                                f"--bandwidth=850 --latency=400 "
                                f"--startupLL=15000 --startupLL128=15000 --startupSIMPLE=15000 "
                                f"--llThreshold=8192 --ll128Threshold=2097152 "
                                f"--numLanes=18 --vcCredits={cr} "
                                f"--sprayChunkSize=131072 "
                                f"--forceProtocol=1 --fabricType=1 "
                                f"--protocolModel=ns3::NcclProtocolModel "
                                f"--linksPerGpu=18 --switchVoqDepth=10000 --switchArbInterval=100 "
                                f"--linkDataRate=500 "
                                f"--RngRun={seed}"
                            )
                            if ber > 0:
                                args += f" --ber={ber}"
                            if fec > 0:
                                args += " --fecN=544 --fecK=514 --fecT=15"
                            if llr:
                                args += " --llrEnabled=1"
                            commands.append((cid, f"{NS3_BIN} {args}"))

print(f"total commands: {len(commands)} ({len(commands)//3} configs x 3 seeds)")

with open(OUT, "w") as f:
    f.write("config_id,collective,algorithm,num_gpus,data_size,ber,fec,llr,credits,seed,simTimeUs,status\n")

done = 0
t0 = time.time()
for cid, cmd in commands:
    row = cid.split("_")
    n = row[1][1:]; sz = row[3][1:]; ber = row[4][3:]; fec = row[5][3:]; llr = row[6][3:]; cr = row[7][2:]; seed = row[8][1:]
    try:
        r = subprocess.run(cmd.split(), capture_output=True, text=True, timeout=180, env=env,
                           cwd=str(REPO_ROOT))
        out = r.stdout + r.stderr
        m = re.search(r"simTimeUs=([\d.]+)", out)
        s = re.search(r"status=(\w+)", out)
        sim = m.group(1) if m else ""
        status = s.group(1) if s else "no_result"
    except subprocess.TimeoutExpired:
        sim, status = "", "timeout"
    except Exception as e:
        sim, status = "", f"error"
    with open(OUT, "a") as f:
        f.write(f"{cid},alltoall,collnetdirect,{n},{sz},{ber},{fec},{llr},{cr},{seed},{sim},{status}\n")
    done += 1
    if done % 60 == 0:
        print(f"  {done}/{len(commands)} done ({time.time()-t0:.0f}s)")

print(f"ALL DONE: {done} runs in {time.time()-t0:.0f}s -> {OUT}")
