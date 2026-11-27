#!/usr/bin/env python3
"""Generate Exp 4.x DSE Experiment command list.

Design space: 8-GPU supernode configurations
Variables: topology, algorithm, credit depth, BER resilience policy, memory contention

Demonstrates that protocol-aware surrogate finds same Pareto-optimal designs
as packet simulation, but 1000x faster.

Config space (small enough for full ns-3 sweep):
  - numGpus: 8
  - topology/algorithm: switched+tree, ring
  - credits: 8, 16, 32, 64, 128
  - BER: 0, 1e-8 (with FEC+GBN)
  - memory contention: 0, 25 GB/s (WFQ 0.5/0.5)
  - seeds: 5

Total: 2 * 5 * 2 * 2 * 5 = 100 configs
"""

import csv
from pathlib import Path
from itertools import product

NS3_BIN = "/share_data/zhuyu/ns-3.47/build/scratch/ns3.47-gpu-cluster-sim"
OUT_DIR = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp4_dse/commands"

TOPO_ALGO = [("switched", "tree"), ("ring", "ring"), ("switched", "nvls")]
CREDITS = [8, 16, 32, 64, 128]
BERS = [0, 1e-8]
MEM_BWS = [0, 25]
SEEDS = list(range(1, 6))
DATA_SIZE = 4194304  # 4MB AllReduce


def main():
    commands = []

    for (topo, algo), cr, ber, mem_bw, seed in product(TOPO_ALGO, CREDITS, BERS, MEM_BWS, SEEDS):
        # Skip invalid combos
        if ber > 0 and mem_bw == 0:
            # BER>0 without contention is already covered by Exp 2.1
            # Include only for completeness of DSE sweep
            pass

        # Config ID
        cid = f"e4_{algo[:3]}_cr{cr}_ber{ber}_mem{mem_bw}_r{seed}"

        # Determine topology-specific params
        if algo == "tree":
            num_lanes = 18
            links_per_gpu = 18
            ldr = 80
            bw = 850
            startup = 15000
        elif algo == "nvls":
            num_lanes = 18
            links_per_gpu = 18
            ldr = 135
            bw = 850
            startup = 23000
        else:  # ring
            num_lanes = 18
            links_per_gpu = 4
            ldr = None
            bw = 170
            startup = 15000

        inject = 1 if mem_bw > 0 else 0
        num_mem = 2 if inject else 0
        cw, mw, pw = (0.5, 0.5, 0.0) if mem_bw > 0 else (0.7, 0.2, 0.1)

        args = (
            f"--topology={topo} --collective=allreduce --algorithm={algo} "
            f"--numGpus=8 --dataSize={DATA_SIZE} "
            f"--bandwidth={bw} --latency=400 "
            f"--startupLL={startup} --startupLL128={startup} --startupSIMPLE={startup} "
            f"--startupNVLS={startup} "
            f"--llThreshold=8192 --ll128Threshold=2097152 "
            f"--numLanes={num_lanes} --vcCredits={cr} "
            f"--sprayChunkSize=131072 "
            f"--forceProtocol=1 --fabricType=1 "
            f"--protocolModel=ns3::NcclProtocolModel "
            f"--RngRun={seed}"
        )

        if ldr is not None:
            args += f" --linkDataRate={ldr}"
        if topo == "switched":
            args += f" --linksPerGpu={links_per_gpu} --switchVoqDepth=10000 --switchArbInterval=100"
        if ber > 0:
            args += f" --ber={ber}"
            args += " --fecN=544 --fecK=514 --fecT=15"
            args += " --llrEnabled=1"
        if inject:
            args += f" --injectMemTraffic=1 --numMemoryNodes={num_mem}"
            args += f" --memAccessSize=4096 --memTrafficBandwidth={mem_bw}"
            args += f" --memServiceBandwidth=100 --memServiceLatency=500"
            args += f" --contentionCollectiveWeight={cw}"
            args += f" --contentionMemoryWeight={mw}"
            args += f" --contentionP2pWeight={pw}"

        cmd = f"{NS3_BIN} {args}"
        commands.append((cid, cmd))

    out_path = Path(OUT_DIR) / "exp4_dse_commands.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["config_id", "command"])
        writer.writeheader()
        for cid, cmd in commands:
            writer.writerow({"config_id": cid, "command": cmd})

    print(f"Generated {len(commands)} commands -> {out_path}")
    print(f"  Tree: {sum(1 for c,_ in commands if '_tre_' in c)}")
    print(f"  Ring: {sum(1 for c,_ in commands if '_rin_' in c)}")


if __name__ == "__main__":
    main()
