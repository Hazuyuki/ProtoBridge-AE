#!/usr/bin/env python3
"""Generate isolated mechanism sweeps for the surrogate equations."""

import csv
from pathlib import Path


REPO = Path("/share_data/zhuyu/ns-3.47")
BINARY = REPO / "build/scratch/ns3.47-gpu-cluster-sim"
COMMANDS = (
    REPO
    / "doc/paper/experiments/exp3_surrogate/commands"
    / "mechanism_formula_commands.csv"
)
SIZES = [
    1 * 1024**2,
    4 * 1024**2,
    16 * 1024**2,
    64 * 1024**2,
    256 * 1024**2,
]
SEEDS = range(1, 6)
CASES = [
    ("base", 128, 0.0, None, False),
    ("credit", 8, 0.0, None, False),
    ("fec", 128, 0.0, (544, 514, 15), False),
    ("retry_base", 128, 0.0, (550, 514, 18), False),
    ("retry", 128, 1e-3, (550, 514, 18), True),
]


def main() -> None:
    rows = []
    common = (
        "--topology=switched --collective=allreduce --algorithm=tree "
        "--numGpus=8 --bandwidth=850 --latency=400 "
        "--startupLL=15000 --startupLL128=15000 --startupSIMPLE=15000 "
        "--startupNVLS=23000 --llThreshold=8192 --ll128Threshold=2097152 "
        "--numLanes=18 --sprayChunkSize=131072 --forceProtocol=1 "
        "--fabricType=1 --protocolModel=ns3::NcclProtocolModel "
        "--linkDataRate=80 --linksPerGpu=18 --switchVoqDepth=10000 "
        "--switchArbInterval=100"
    )
    for size in SIZES:
        for name, credits, ber, fec, retry in CASES:
            for seed in SEEDS:
                config_id = (
                    f"e3m_{name}_s{size}_cr{credits}_ber{ber}_r{seed}"
                )
                arguments = (
                    f"{common} --dataSize={size} --vcCredits={credits} "
                    f"--RngRun={seed}"
                )
                if fec:
                    fec_n, fec_k, fec_t = fec
                    arguments += (
                        f" --fecEnabled=1 --fecN={fec_n} "
                        f"--fecK={fec_k} --fecT={fec_t}"
                    )
                if ber > 0:
                    arguments += f" --ber={ber}"
                if retry:
                    arguments += " --llrEnabled=1 --llrMode=sack"
                rows.append(
                    {
                        "config_id": config_id,
                        "command": f"{BINARY} {arguments}",
                    }
                )

    COMMANDS.parent.mkdir(parents=True, exist_ok=True)
    with COMMANDS.open("w", newline="", encoding="ascii") as destination:
        writer = csv.DictWriter(destination, fieldnames=["config_id", "command"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Generated {len(rows)} commands -> {COMMANDS}")


if __name__ == "__main__":
    main()
