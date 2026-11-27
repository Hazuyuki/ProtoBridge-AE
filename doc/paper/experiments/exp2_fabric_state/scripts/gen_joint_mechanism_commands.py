#!/usr/bin/env python3
"""Generate JOINT mechanism ns-3 commands for the E-Q1 response experiment.

Fig. 6 data-size points (1/4/16/64/256 MiB), tree AllReduce, 8 GPUs, same base
params as exp2_3/exp3 mechanism runs. Two joint cases:
  - cr+cont: vcCredits=8 + memTraffic=50 GB/s (contention + credit)
  - rel+cr : vcCredits=8 + BER=1e-3 SACK retry + FEC (retry + credit)
Plus matching joint-base and single-mechanism references for normalization.
"""
import csv
from pathlib import Path

REPO = Path("/share_data/zhuyu/ns-3.47")
BINARY = REPO / "build/scratch/ns3.47-gpu-cluster-sim"
OUT = REPO / "doc/paper/experiments/exp2_fabric_state/commands/joint_mechanism_commands.csv"
SIZES = [1 << 20, 2 << 20, 4 << 20, 16 << 20, 64 << 20, 256 << 20]
SEEDS = range(1, 11)  # 10 seeds like exp2_3

# exact common template copied from gen_mechanism_formula_commands.py
COMMON = (
    "--topology=switched --collective=allreduce --algorithm=tree "
    "--numGpus=8 --bandwidth=850 --latency=400 "
    "--startupLL=15000 --startupLL128=15000 --startupSIMPLE=15000 "
    "--startupNVLS=23000 --llThreshold=8192 --ll128Threshold=2097152 "
    "--numLanes=18 --sprayChunkSize=131072 --forceProtocol=1 "
    "--fabricType=1 --protocolModel=ns3::NcclProtocolModel "
    "--linkDataRate=80 --linksPerGpu=18 --switchVoqDepth=10000 "
    "--switchArbInterval=100"
)
# memory-traffic template copied from exp2_3 command (contention runs)
MEM = ("--injectMemTraffic=1 --numMemoryNodes=0 --memAccessSize=4096 "
       "--memTrafficBandwidth=50 --memServiceBandwidth=100 "
       "--memServiceLatency=500 --contentionCollectiveWeight=0.7 "
       "--contentionMemoryWeight=0.2 --contentionP2pWeight=0.1")
NOMEM = ("--injectMemTraffic=0 --numMemoryNodes=0 --memAccessSize=4096 "
         "--memTrafficBandwidth=0 --memServiceBandwidth=100 "
         "--memServiceLatency=500 --contentionCollectiveWeight=0.7 "
         "--contentionMemoryWeight=0.2 --contentionP2pWeight=0.1")

# cases: name, credits, ber, fec(n,k,t), retry, mem
CASES = [
    ("jbase",      128, 0.0,  None,           False, False),
    ("jcredit",      8, 0.0,  None,           False, False),
    ("jcont",      128, 0.0,  None,           False, True),
    ("jretry",     128, 1e-3, (550, 514, 18), True,  False),
    # --- the two JOINT cases the reviewer asked for ---
    ("jcr_cont",     8, 0.0,  None,           False, True),   # credit + contention
    ("jrel_cr",      8, 1e-3, (550, 514, 18), True,  False),  # retry + credit
]


def main() -> None:
    rows = []
    for size in SIZES:
        for name, credits, ber, fec, retry, mem in CASES:
            for seed in SEEDS:
                cid = f"e2j_{name}_sz{size}_cr{credits}_ber{ber}_r{seed}"
                args = (
                    f"{COMMON} {MEM if mem else NOMEM} --dataSize={size} "
                    f"--vcCredits={credits} --RngRun={seed}"
                )
                if fec:
                    n, k, t = fec
                    args += f" --fecEnabled=1 --fecN={n} --fecK={k} --fecT={t}"
                if ber > 0:
                    args += f" --ber={ber}"
                if retry:
                    args += " --llrEnabled=1 --llrMode=sack"
                rows.append({"config_id": cid, "command": f"{BINARY} {args}"})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="ascii") as f:
        w = csv.DictWriter(f, fieldnames=["config_id", "command"])
        w.writeheader()
        w.writerows(rows)
    print(f"Generated {len(rows)} commands -> {OUT}")


if __name__ == "__main__":
    main()
