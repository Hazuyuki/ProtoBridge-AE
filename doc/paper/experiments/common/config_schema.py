#!/usr/bin/env python3
"""Configuration schema and command generator for ns-3 experiments.

Generates command lists from parameter sweeps, ensuring consistent
config IDs and parameter encoding.

Usage:
    from config_schema import generate_commands

    commands = generate_commands(
        scales=[8, 16, 64],
        topologies=["switched", "ring"],
        protocols=["NCCL"],
        collectives=["allreduce"],
        algorithms=["tree", "ring"],
        data_sizes=[1024, 1048576, 1073741824],
        base_args={"bandwidth": 850, "latency": 400},
    )
"""

import csv
from pathlib import Path
from itertools import product


NS3_BIN = "/share_data/zhuyu/ns-3.47/build/scratch/ns3.47-gpu-cluster-sim"

# Protocol model mapping
PROTOCOL_MODELS = {
    "NCCL": "ns3::NcclProtocolModel",
    "UB": "ns3::UbProtocolModel",
    "UALink": "ns3::IfProtocolModel",
}

# Fabric type mapping
FABRIC_TYPES = {
    "NVLink": 1,
    "ETH": 2,
    "ICI": 3,
    "RoCE": 4,
    "UB": 5,
}


def make_config_id(**kwargs):
    """Generate a short config ID from parameters."""
    parts = []
    for k, v in kwargs.items():
        if v is not None:
            parts.append(f"{k[0]}{v}")
    return "_".join(parts) if parts else "default"


def generate_command(num_gpus, topology, collective, algorithm, data_size,
                     protocol="NCCL", fabric_type="NVLink",
                     ber=0, fec_mode=0, llr=False,
                     bandwidth=850, latency=400, links_per_gpu=4,
                     link_data_rate=None, startup_ns=None,
                     force_protocol=None, num_lanes=18,
                     vc_credits=104857600, spray_chunk_size=131072,
                     rng_run=1, extra_args=""):
    """Generate a single ns-3 command string."""
    proto_model = PROTOCOL_MODELS.get(protocol, "ns3::NcclProtocolModel")
    fabric = FABRIC_TYPES.get(fabric_type, 1)

    args = (
        f"--topology={topology} --collective={collective} --algorithm={algorithm} "
        f"--numGpus={num_gpus} --dataSize={data_size} "
        f"--bandwidth={bandwidth} --latency={latency} "
        f"--numLanes={num_lanes} --vcCredits={vc_credits} "
        f"--sprayChunkSize={spray_chunk_size} "
        f"--fabricType={fabric} "
        f"--protocolModel={proto_model} "
        f"--RngRun={rng_run}"
    )

    if link_data_rate is not None:
        args += f" --linkDataRate={link_data_rate}"

    if startup_ns is not None:
        args += f" --startupDelay={startup_ns}"

    if force_protocol is not None:
        args += f" --forceProtocol={force_protocol}"

    if ber > 0:
        args += f" --ber={ber}"

    if fec_mode > 0:
        args += " --fecN=544 --fecK=514 --fecT=15"

    if llr:
        args += " --llrEnabled=1"

    if topology == "switched":
        args += f" --linksPerGpu={links_per_gpu} --switchVoqDepth=10000 --switchArbInterval=100"

    if extra_args:
        args += f" {extra_args}"

    return f"{NS3_BIN} {args}"


def generate_commands(scales, topologies, protocols, collectives, algorithms,
                      data_sizes, seeds=None, base_args=None, out_path=None):
    """Generate a full command list from parameter sweeps.

    Returns list of (config_id, command) tuples.
    """
    if seeds is None:
        seeds = [1]
    if base_args is None:
        base_args = {}

    commands = []
    seen_ids = set()

    for (num_gpus, topo, proto, coll, algo, sz, seed) in product(
        scales, topologies, protocols, collectives, algorithms, data_sizes, seeds
    ):
        cid = make_config_id(
            n=num_gpus, t=topo[:3], p=proto[:3],
            c=coll[:3], a=algo[:3], s=sz, r=seed
        )
        # Deduplicate
        if cid in seen_ids:
            continue
        seen_ids.add(cid)

        cmd = generate_command(
            num_gpus=num_gpus,
            topology=topo,
            collective=coll,
            algorithm=algo,
            data_size=sz,
            protocol=proto,
            rng_run=seed,
            **base_args
        )
        commands.append((cid, cmd))

    # Write to file if requested
    if out_path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["config_id", "command"])
            writer.writeheader()
            for cid, cmd in commands:
                writer.writerow({"config_id": cid, "command": cmd})
        print(f"Wrote {len(commands)} commands to {out}")

    return commands
