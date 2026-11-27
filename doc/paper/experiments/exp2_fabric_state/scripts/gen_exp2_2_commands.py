#!/usr/bin/env python3
"""Generate Exp 2.2 Mixed-Traffic Coupling command list.

Sweeps memory traffic bandwidth, WFQ weights, credit depths, and BER
to show how memory/P2P traffic affects collective latency through
shared queues, credits, and output ports.

Config:
  - Scale: 8 GPUs
  - Topology: switched
  - Collective: AllReduce (tree)
  - Data sizes: 4MB, 64MB, 256MB
  - Memory traffic BW: 0, 5, 10, 25, 50, 100 GB/s per GPU
  - WFQ weights: (0.7, 0.2, 0.1), (0.5, 0.5, 0.0), (0.3, 0.7, 0.0)
  - Credits: 8, 32, 128
  - BER: 0, 1e-8 (with FEC+GBN)
  - Seeds: 5
"""

import csv
from pathlib import Path

NS3_BIN = "/share_data/zhuyu/ns-3.47/build/scratch/ns3.47-gpu-cluster-sim"
OUT_DIR = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp2_fabric_state/commands"

SIZES = [4194304, 67108864, 268435456]  # 4MB, 64MB, 256MB
MEM_BWS = [0, 5, 10, 25, 50, 100]  # GB/s per GPU
WFQ_CONFIGS = [
    (0.7, 0.2, 0.1),   # Default: collective dominant
    (0.5, 0.5, 0.0),   # Equal share: collective vs memory
    (0.3, 0.7, 0.0),   # Memory dominant
]
CREDITS = [8, 32, 128]
BERS = [0, 1e-8]
SEEDS = list(range(1, 6))
ALGORITHMS = ["tree", "nvls"]  # H200: tree + NVLS


def main():
    commands = []
    count = 0

    for algo in ALGORITHMS:
        ldr = 135 if algo == "nvls" else 80
        startup = 23000 if algo == "nvls" else 15000
        for sz in SIZES:
            for mem_bw in MEM_BWS:
                for cw, mw, pw in WFQ_CONFIGS:
                    for vc_credits in CREDITS:
                        for ber in BERS:
                            for seed in SEEDS:
                                if mem_bw == 0 and ber > 0:
                                    continue

                                cid = (f"{algo[:3]}_sz{sz}_mem{mem_bw}_wfq{cw}_{mw}_{pw}"
                                       f"_cr{vc_credits}_ber{ber}_r{seed}")

                                inject = 1 if mem_bw > 0 else 0
                                num_mem = 2 if inject else 0

                                args = (
                                    f"--topology=switched --collective=allreduce --algorithm={algo} "
                                    f"--numGpus=8 --dataSize={sz} "
                                    f"--bandwidth=850 --latency=400 "
                                    f"--startupLL={startup} --startupLL128={startup} --startupSIMPLE={startup} "
                                    f"--startupNVLS={startup} "
                                    f"--llThreshold=8192 --ll128Threshold=2097152 "
                                    f"--numLanes=18 --vcCredits={vc_credits} "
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
                                    args += " --fecN=544 --fecK=514 --fecT=15"
                                    args += " --llrEnabled=1"

                                cmd = f"{NS3_BIN} {args}"
                                commands.append((cid, cmd))
                                count += 1

    out_path = Path(OUT_DIR) / "exp2_2_commands.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["config_id", "command"])
        writer.writeheader()
        for cid, cmd in commands:
            writer.writerow({"config_id": cid, "command": cmd})

    print(f"Generated {len(commands)} commands -> {out_path}")


if __name__ == "__main__":
    main()
