#!/usr/bin/env python3
"""Generate Exp 2.3 Non-Additivity Test command list.

Tests whether the combined effect of reliability, flow control, and
contention is different from the sum of independent penalties.

Design:
  - 8 GPUs, switched topology, tree AllReduce
  - Run isolated and combined stress factors:
    1. Base: BER=0, no memory traffic, cr=128
    2. Reliability only: BER=1e-8 + FEC+GBN, cr=128
    3. Credit pressure only: BER=0, cr=8
    4. Memory contention only: BER=0, cr=128, memBW=50
    5. Reliability + credit: BER=1e-8 + FEC+GBN, cr=8
    6. Credit + contention: BER=0, cr=8, memBW=50
    7. Reliability + contention: BER=1e-8 + FEC+GBN, cr=128, memBW=50
    8. All combined: BER=1e-8 + FEC+GBN, cr=8, memBW=50
"""

import csv
from pathlib import Path

NS3_BIN = "/share_data/zhuyu/ns-3.47/build/scratch/ns3.47-gpu-cluster-sim"
OUT_DIR = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp2_fabric_state/commands"

SIZES = [4194304, 268435456]  # 4MB, 256MB
SEEDS = list(range(1, 11))  # 10 seeds for statistical significance
ALGORITHMS = ["tree", "nvls"]  # H200: tree + NVLS

# 8 test configurations
CONFIGS = [
    {"name": "base",       "ber": 0,     "fec": 0, "llr": 0, "cr": 128, "mem_bw": 0,   "wfq": (0.7, 0.2, 0.1)},
    {"name": "reliability","ber": 1e-8,  "fec": 1, "llr": 1, "cr": 128, "mem_bw": 0,   "wfq": (0.7, 0.2, 0.1)},
    {"name": "credit",     "ber": 0,     "fec": 0, "llr": 0, "cr": 8,   "mem_bw": 0,   "wfq": (0.7, 0.2, 0.1)},
    {"name": "contention", "ber": 0,     "fec": 0, "llr": 0, "cr": 128, "mem_bw": 50,  "wfq": (0.5, 0.5, 0.0)},
    {"name": "rel+credit", "ber": 1e-8,  "fec": 1, "llr": 1, "cr": 8,   "mem_bw": 0,   "wfq": (0.7, 0.2, 0.1)},
    {"name": "cr+cont",    "ber": 0,     "fec": 0, "llr": 0, "cr": 8,   "mem_bw": 50,  "wfq": (0.5, 0.5, 0.0)},
    {"name": "rel+cont",   "ber": 1e-8,  "fec": 1, "llr": 1, "cr": 128, "mem_bw": 50,  "wfq": (0.5, 0.5, 0.0)},
    {"name": "all",        "ber": 1e-8,  "fec": 1, "llr": 1, "cr": 8,   "mem_bw": 50,  "wfq": (0.5, 0.5, 0.0)},
]


def main():
    commands = []

    for algo in ALGORITHMS:
        ldr = 135 if algo == "nvls" else 80
        startup = 23000 if algo == "nvls" else 15000
        for sz in SIZES:
            for cfg in CONFIGS:
                for seed in SEEDS:
                    name = cfg["name"]
                    ber = cfg["ber"]
                    fec = cfg["fec"]
                    llr = cfg["llr"]
                    cr = cfg["cr"]
                    mem_bw = cfg["mem_bw"]
                    cw, mw, pw = cfg["wfq"]

                    inject = 1 if mem_bw > 0 else 0
                    num_mem = 2 if inject else 0

                    cid = f"e23_{algo[:3]}_{name}_sz{sz}_cr{cr}_mem{mem_bw}_ber{ber}_r{seed}"

                    args = (
                        f"--topology=switched --collective=allreduce --algorithm={algo} "
                        f"--numGpus=8 --dataSize={sz} "
                        f"--bandwidth=850 --latency=400 "
                        f"--startupLL={startup} --startupLL128={startup} --startupSIMPLE={startup} "
                        f"--startupNVLS={startup} "
                        f"--llThreshold=8192 --ll128Threshold=2097152 "
                        f"--numLanes=18 --vcCredits={cr} "
                        f"--sprayChunkSize=131072 "
                        f"--forceProtocol=1 --fabricType=1 "
                        f"--protocolModel=ns3::NcclProtocolModel "
                        f"--linkDataRate={ldr} "
                        f"--linksPerGpu=18 --switchVoqDepth=10000 --switchArbInterval=100 "
                        f"--injectMemTraffic={inject} --numMemoryNodes={num_mem} "
                        f"--memAccessSize=4096 --memTrafficBandwidth={mem_bw} "
                        f"--memServiceBandwidth=100 --memServiceLatency=500 "
                        f"--contentionCollectiveWeight={cw} "
                        f"--contentionMemoryWeight={mw} "
                        f"--contentionP2pWeight={pw} "
                        f"--RngRun={seed}"
                    )

                    if ber > 0:
                        args += f" --ber={ber}"
                    if fec > 0:
                        args += " --fecN=544 --fecK=514 --fecT=15"
                    if llr:
                        args += " --llrEnabled=1"

                    cmd = f"{NS3_BIN} {args}"
                    commands.append((cid, cmd))

    out_path = Path(OUT_DIR) / "exp2_3_commands.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["config_id", "command"])
        writer.writeheader()
        for cid, cmd in commands:
            writer.writerow({"config_id": cid, "command": cmd})

    print(f"Generated {len(commands)} commands -> {out_path}")


if __name__ == "__main__":
    main()
