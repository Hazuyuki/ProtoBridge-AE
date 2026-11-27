#!/usr/bin/env python3
"""Generate Exp 3.1 Surrogate Dataset command list.

Generates a diverse set of ns-3 configurations for training and testing
the mechanism-structured surrogate model.

Design:
  - Training set: varied parameters, 3 seeds each
  - Test set: held-out combinations (different seeds, held-out sizes)
  - Parameters varied: numGpus, topology, algorithm, dataSize, BER, FEC, LLR, credits

Target: ~1000-2000 configs (feasible within a few hours).
"""

import csv
import itertools
from pathlib import Path

NS3_BIN = "/share_data/zhuyu/ns-3.47/build/scratch/ns3.47-gpu-cluster-sim"
OUT_DIR = "/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp3_surrogate/commands"

# Parameter space (reduced for feasibility)
SCALES = [8, 16]
ALGORITHMS = ["ring", "tree", "nvls"]
COLLECTIVES = ["allreduce"]
SIZES = [4096, 65536, 1048576, 16777216, 268435456]  # 5 sizes
BERS = [0, 1e-10, 1e-8, 1e-6, 1e-4]
FEC_MODES = [0, 1]  # 0=none, 1=KP4
LLR_MODES = [False, True]
CREDITS = [32, 128]  # 2 credit depths
SEEDS = [1, 2, 3]

# Algorithm-topology mapping
ALGO_TOPO = {
    "ring": "ring",
    "tree": "switched",
    "nvls": "switched",
}


def main():
    commands = []
    count = 0

    for num_gpus, coll, algo, sz, ber, fec, llr, vc_credits, seed in itertools.product(
        SCALES, COLLECTIVES, ALGORITHMS, SIZES, BERS, FEC_MODES, LLR_MODES, CREDITS, SEEDS
    ):
        # Skip invalid combos
        if ber == 0 and (fec > 0 or llr):
            continue  # No FEC/retry needed at BER=0
        if ber == 0 and vc_credits != 32:
            continue  # Only one credit level at BER=0

        # Skip very slow configs: retry-only (no FEC) at high BER with low credits
        # These cause GBN cascade that runs for hours
        if not fec and llr and ber >= 1e-6 and vc_credits < 128:
            continue
        # Skip retry-only at BER=1e-4 entirely (always stalls)
        if not fec and llr and ber >= 1e-4:
            continue
        # Skip no-FEC+no-LLR at BER>0 (stalls without recovery)
        if not fec and not llr and ber > 0:
            continue

        # Topology based on algorithm
        topo = ALGO_TOPO[algo]

        # Configure parameters
        if algo == "ring":
            num_lanes = 18
            links_per_gpu = 4
            ldr = None
            bw = 170
            startup = 15000 if sz < 8192 else (25000 if sz < 2097152 else 46000)
        elif algo == "nvls":
            num_lanes = 18
            links_per_gpu = 18
            ldr = 135
            bw = 850
            startup = 23000
        else:  # tree
            num_lanes = 18
            links_per_gpu = 18
            ldr = 80
            bw = 850
            startup = 15000

        # Config ID
        cid = (f"e3_n{num_gpus}_{algo[:3]}_s{sz}_ber{ber}_fec{fec}"
               f"_llr{int(llr)}_cr{vc_credits}_r{seed}")

        args = (
            f"--topology={topo} --collective={coll} --algorithm={algo} "
            f"--numGpus={num_gpus} --dataSize={sz} "
            f"--bandwidth={bw} --latency=400 "
            f"--startupLL={startup} --startupLL128={startup} --startupSIMPLE={startup} "
            f"--llThreshold=8192 --ll128Threshold=2097152 "
            f"--numLanes={num_lanes} --vcCredits={vc_credits} "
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
        if fec > 0:
            args += " --fecN=544 --fecK=514 --fecT=15"
        if llr:
            args += " --llrEnabled=1"

        cmd = f"{NS3_BIN} {args}"
        commands.append((cid, cmd))
        count += 1

    out_path = Path(OUT_DIR) / "exp3_1_commands.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["config_id", "command"])
        writer.writeheader()
        for cid, cmd in commands:
            writer.writerow({"config_id": cid, "command": cmd})

    print(f"Generated {len(commands)} commands -> {out_path}")

    # Print breakdown
    ber0 = sum(1 for c, _ in commands if "_ber0_" in c)
    ber_pos = len(commands) - ber0
    print(f"  BER=0: {ber0}, BER>0: {ber_pos}")
    ring_count = sum(1 for c, _ in commands if "_rin_" in c)
    tree_count = sum(1 for c, _ in commands if "_tre_" in c)
    print(f"  Ring: {ring_count}, Tree: {tree_count}")


if __name__ == "__main__":
    main()
