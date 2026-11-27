#!/usr/bin/env python3
"""Generate Exp 2.1 Reliability-Credit Coupling command list.

Sweeps BER, FEC modes, retry modes, and credit depths
to show how packet errors affect latency through credit feedback.

Config:
  - Scale: 8 GPUs
  - Topology: switched
  - Collective: AllReduce
  - Algorithm: tree
  - Data sizes: 4MB, 64MB, 256MB
  - BER: 0, 1e-12, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 5e-4, 1e-3
  - FEC modes: none (0), KP4-like (1)
  - Retry modes: none (llr=off), GBN (llr=on)
  - Credits: 8, 16, 32, 64, 128
  - Seeds: 10
"""

import csv
from pathlib import Path

NS3_BIN = "/share_data/zhuyu/ns-3.47/build/scratch/ns3.47-gpu-cluster-sim"
OUT_DIR = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp2_fabric_state/commands"

SIZES = [4194304, 67108864, 268435456]  # 4MB, 64MB, 256MB
BERS = [0, 1e-12, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 5e-4, 1e-3]
FEC_MODES = [0, 1]  # 0=none, 1=KP4
LLR_MODES = [False, True]  # False=no retry, True=GBN retry
CREDITS = [8, 16, 32, 64, 128]
SEEDS = list(range(1, 11))  # 10 seeds
ALGORITHMS = ["tree", "nvls"]  # H200: tree + NVLS topologies

# For BER=0, only 3 seeds needed (deterministic)
CREDITS_REDUCE = [8, 32, 128]  # Subset for full BER sweep


def main():
    commands = []
    count = 0

    for algo in ALGORITHMS:
        ldr = 135 if algo == "nvls" else 80
        startup = 23000 if algo == "nvls" else 15000
        for sz in SIZES:
            for ber in BERS:
                for fec in FEC_MODES:
                    for llr in LLR_MODES:
                        if ber == 0 and (fec > 0 or llr):
                            continue
                        if ber > 0 and fec == 0 and not llr:
                            continue
                        if not fec and llr and ber >= 1e-6:
                            continue

                        if ber == 0:
                            seeds = SEEDS[:3]
                            credit_list = CREDITS_REDUCE
                        elif fec > 0:
                            seeds = SEEDS
                            credit_list = CREDITS_REDUCE
                        else:
                            seeds = SEEDS[:5]
                            credit_list = CREDITS_REDUCE

                        for vc_credits in credit_list:
                            for seed in seeds:
                                count += 1
                                cid = f"{algo[:3]}_sz{sz}_ber{ber}_fec{fec}_llr{int(llr)}_cr{vc_credits}_r{seed}"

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

    out_path = Path(OUT_DIR) / "exp2_1_commands.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["config_id", "command"])
        writer.writeheader()
        for cid, cmd in commands:
            writer.writerow({"config_id": cid, "command": cmd})

    print(f"Generated {len(commands)} commands -> {out_path}")


if __name__ == "__main__":
    main()
