#!/usr/bin/env python3
"""Generate Exp 1.1 Cross-Protocol Behavior command list.

Tests whether the same L2/MAC substrate produces different latency when
only the protocol model changes (NCCL vs UB vs UALink/IF).

Fixed substrate: 8-GPU switched topology, 400ns link latency.
Protocol-specific parameters set via CLI.

Configs:
  - NCCL LL:     startup=15µs, wire_eff=0.94,  chunk=8KB,    per_step=100ns
  - NCCL LL128:  startup=25µs, wire_eff=0.94,  chunk=256KB,  per_step=100ns
  - NCCL Simple: startup=46µs, wire_eff=0.94,  chunk=1MB,    per_step=100ns
  - UB:          startup=50µs, wire_eff=0.98,  chunk=4KB,    per_step=100ns
  - IF/UALink:   startup=70µs, wire_eff=1.00,  chunk=512KB,  per_step=150ns

Common: topology=switched, collective=allreduce, algorithm=tree,
        numGpus=8, bandwidth=850, latency=400, linksPerGpu=18,
        numLanes=18, vcCredits=104857600, sprayChunkSize=131072,
        BER=0, FEC=off, LLR=off
"""

import csv
from pathlib import Path

NS3_BIN = "/share_data/zhuyu/ns-3.47/build/scratch/ns3.47-gpu-cluster-sim"
OUT_DIR = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp1_protocolmodel/commands"

SIZES = [1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216,
         67108864, 268435456, 1073741824]
SEEDS = [1, 2, 3]

# Protocol configs: (name, protocolModel, fabricType, forceProtocol, startupSIMPLE, LDR, algorithm)
CONFIGS = [
    ("nccl-ll",     "ns3::NcclProtocolModel", "NVLink", 1, 15000, 80,  "tree"),
    ("nccl-ll128",  "ns3::NcclProtocolModel", "NVLink", 2, 25000, 100, "tree"),
    ("nccl-simple", "ns3::NcclProtocolModel", "NVLink", 3, 46000, 50,  "tree"),
    ("ub",          "ns3::UbProtocolModel",    "UB",     0, 50000, 0,   "tree"),
    ("if-ualink",   "ns3::IfProtocolModel",    "NVLink", 0, 70000, 0,   "tree"),
]


def main():
    commands = []

    for (name, proto_model, fabric, fproto, startup, ldr, algo) in CONFIGS:
        for sz in SIZES:
            for seed in SEEDS:
                cid = f"exp1_1_{name}_s{sz}_r{seed}"

                args = (
                    f"--topology=switched --collective=allreduce --algorithm={algo} "
                    f"--numGpus=8 --dataSize={sz} "
                    f"--bandwidth=850 --latency=400 "
                    f"--startupLL={startup} --startupLL128={startup} --startupSIMPLE={startup} "
                    f"--startupNVLS={startup} "
                    f"--llThreshold=8192 --ll128Threshold=2097152 "
                    f"--numLanes=18 --vcCredits=104857600 "
                    f"--sprayChunkSize=131072 "
                    f"--fabricType={fabric} "
                    f"--protocolModel={proto_model} "
                    f"--linksPerGpu=18 --switchVoqDepth=10000 --switchArbInterval=100 "
                    f"--RngRun={seed}"
                )

                if fproto > 0:
                    args += f" --forceProtocol={fproto}"
                if ldr > 0:
                    args += f" --linkDataRate={ldr}"

                cmd = f"{NS3_BIN} {args}"
                commands.append((cid, cmd))

    out_path = Path(OUT_DIR) / "exp1_1_commands.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["config_id", "command"])
        writer.writeheader()
        for cid, cmd in commands:
            writer.writerow({"config_id": cid, "command": cmd})

    print(f"Generated {len(commands)} commands -> {out_path}")


if __name__ == "__main__":
    main()
