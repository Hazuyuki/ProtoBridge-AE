#!/usr/bin/env python3
"""Generate Exp 1.2 NCCL validation command list.

Uses calibrated parameters from h200-recalibration-summary.json.
Runs all supported collective/algorithm/protocol combinations against
real H200 hardware data.
"""

import csv
import json
import os
from pathlib import Path

NS3_BIN = "build/scratch/ns3.47-gpu-cluster-sim"
REPO_ROOT = Path(__file__).resolve().parents[5]

REF_DIR = str(Path(os.environ.get("NCCL_SCAN_DIR", REPO_ROOT / "external/nccl_scan/summary")))
FIG_DIR = str(REPO_ROOT / 'doc/paper/experiments/exp1_protocolmodel')
OUT_DIR = str(REPO_ROOT / 'doc/paper/experiments/exp1_protocolmodel/commands')

SIZES = [1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864, 268435456, 1073741824]
SEEDS = [1, 2, 3]

# Calibrated configs: (name, collective, algorithm, force_proto, startup_ns, num_lanes, ldr, topology, links_per_gpu, bw, ref_op, ref_algo, ref_protos)
# Ring BW=170 calibrated to H200 (850 was 5x too fast at large sizes).
# Tree/NVLS/CND use linkDataRate; bandwidth is their channel ceiling (unused for throttling).
CONFIGS = [
    # Ring AllReduce — startup calibrated per-protocol, numLanes=18, BW=170
    ("ring-ar-ll",    "allreduce", "ring", 1, 15000, 18, None, "ring", 4, 170, "all_reduce", "Ring", ["LL"]),
    ("ring-ar-ll128", "allreduce", "ring", 2, 25000, 18, None, "ring", 4, 170, "all_reduce", "Ring", ["LL128"]),
    ("ring-ar-simple","allreduce", "ring", 3, 46000, 18, None, "ring", 4, 170, "all_reduce", "Ring", ["Simple"]),
    # Ring AllGather — AG has fewer steps (N-1 vs 2(N-1)); LL128/Simple startup calibrated from AG 1KB HW.
    # AG LL HW is non-monotonic at small sizes; keep 15000 (same as AR LL).
    ("ring-ag-ll",    "allgather", "ring", 1, 15000, 18, None, "ring", 4, 170, "all_gather", "Ring", ["LL"]),
    ("ring-ag-ll128", "allgather", "ring", 2, 14000, 18, None, "ring", 4, 170, "all_gather", "Ring", ["LL128"]),
    ("ring-ag-simple","allgather", "ring", 3, 27000, 18, None, "ring", 4, 170, "all_gather", "Ring", ["Simple"]),
    # Tree AllReduce — LDR calibrated per-protocol
    ("tree-ar-ll",    "allreduce", "tree", 1, 15000, 18, 80,  "switched", 18, 850, "all_reduce", "Tree", ["LL"]),
    ("tree-ar-ll128", "allreduce", "tree", 2, 25000, 18, 100, "switched", 18, 850, "all_reduce", "Tree", ["LL128"]),
    ("tree-ar-simple","allreduce", "tree", 3, 46000, 18, 50,  "switched", 18, 850, "all_reduce", "Tree", ["Simple"]),
    # NVLS AllReduce/AllGather
    ("nvls-ar-simple","allreduce", "nvls", 3, 46000, 18, 135, "switched", 18, 850, "all_reduce", "NVLS", ["Simple"]),
    ("nvls-ag-simple","allgather", "nvls", 3, 46000, 18, 170, "switched", 18, 850, "all_gather", "NVLS", ["Simple"]),
    # CollNetDirect AlltoAll — only LL has reasonable calibration
    ("cnd-a2a-ll",    "alltoall",  "collnetdirect", 1, 15000, 18, 500, "switched", 18, 850, "alltoall", "CollNetDirect", ["LL"]),
]

def load_ref(op, algo, proto):
    fn = f"{REF_DIR}/op-{op}_algo-{algo}_proto-{proto}.csv"
    if not os.path.exists(fn):
        return {}
    data = {}
    with open(fn) as f:
        for row in csv.DictReader(f):
            sz = int(row['size_B'])
            t = float(row['out_time_us'])
            data.setdefault(sz, []).append(t)
    return {sz: sum(v)/len(v) for sz, v in data.items()}


def main():
    commands = []
    for (name, coll, algo, fproto, startup, nlanes, ldr, topo, lpg, bw,
         ref_op, ref_algo, ref_protos) in CONFIGS:
        # Load reference data for this config
        ref = {}
        for rp in ref_protos:
            ref.update(load_ref(ref_op, ref_algo, rp))

        for sz in SIZES:
            if sz not in ref:
                continue
            for seed in SEEDS:
                cid = f"{name}_s{sz}_r{seed}"
                args = (
                    f"--topology={topo} --collective={coll} --algorithm={algo} "
                    f"--numGpus=8 --dataSize={sz} "
                    f"--bandwidth={bw} --latency=400 "
                    f"--startupLL={startup} --startupLL128={startup} --startupSIMPLE={startup} "
                    f"--llThreshold=8192 --ll128Threshold=2097152 "
                    f"--numLanes={nlanes} --vcCredits=104857600 "
                    f"--sprayChunkSize=131072 "
                    f"--forceProtocol={fproto} --fabricType=1 "
                    f"--protocolModel=ns3::NcclProtocolModel "
                    f"--RngRun={seed}"
                )
                if topo == "switched":
                    args += f" --linksPerGpu={lpg} --switchVoqDepth=10000 --switchArbInterval=100"
                if ldr is not None:
                    args += f" --linkDataRate={ldr}"
                cmd = f"{NS3_BIN} {args}"
                commands.append((cid, cmd))

    out_path = Path(OUT_DIR) / "exp1_2_commands.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["config_id", "command"])
        writer.writeheader()
        for cid, cmd in commands:
            writer.writerow({"config_id": cid, "command": cmd})

    print(f"Generated {len(commands)} commands -> {out_path}")


if __name__ == "__main__":
    main()
