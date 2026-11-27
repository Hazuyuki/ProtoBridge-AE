#!/usr/bin/env python3
"""Run KV cache disaggregation experiments (task39, AC-9).

Sweeps remoteMemFraction and BER to measure disaggregated KV cache
latency impact on collective operations.
"""

import json
import sys
import os
import time
import subprocess
from pathlib import Path

NS3_DIR = Path("/share_data/zhuyu/ns-3.47")
SIM_BIN = NS3_DIR / "build/scratch/ns3.47-gpu-cluster-sim-default"


def run_ns3_sim(num_gpus=8, topology="switched", algorithm="ring",
                collective="allreduce", data_size=16777216,
                remote_fraction=0.0, ber=0, num_lanes=1,
                llr_enabled=False, llr_mode="sack",
                fec_n=0, fec_k=0, fec_t=0, timeout=120):
    """Run a single ns-3 simulation and return latency in microseconds."""
    cmd = [
        str(SIM_BIN),
        f"--numGpus={num_gpus}",
        f"--topology={topology}",
        f"--algorithm={algorithm}",
        f"--collective={collective}",
        f"--dataSize={data_size}",
        f"--numLanes={num_lanes}",
        f"--remoteMemFraction={remote_fraction}",
    ]
    if ber > 0:
        cmd.append(f"--ber={ber}")
    if llr_enabled:
        cmd.append("--llrEnabled=1")
        cmd.append(f"--llrMode={llr_mode}")
    if fec_n > 0:
        cmd.extend([f"--fecN={fec_n}", f"--fecK={fec_k}", f"--fecT={fec_t}"])

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        for line in result.stdout.splitlines():
            if line.startswith("simTimeUs="):
                try:
                    val = float(line.split("=", 1)[1])
                    return val
                except (ValueError, IndexError):
                    pass
        return None
    except subprocess.TimeoutExpired:
        return None
    except Exception as e:
        print(f"  Error: {e}")
        return None


def run_kv_disagg_sweep():
    """Run KV cache disaggregation experiments."""
    output_dir = NS3_DIR / "configs/results/kv_disagg"
    os.makedirs(output_dir, exist_ok=True)

    results = []
    start_time = time.time()

    # Experiment 1: Remote fraction sweep at different data sizes
    print("=== Experiment 1: Remote Fraction × Data Size ===")
    remote_fracs = [0.0, 0.25, 0.5, 0.75, 1.0]
    data_sizes_mb = [1, 16, 256]

    for ds_mb in data_sizes_mb:
        for rf in remote_fracs:
            ds = ds_mb << 20
            print(f"  {ds_mb}MB rf={rf:.0%}...", end=" ", flush=True)
            lat = run_ns3_sim(data_size=ds, remote_fraction=rf, num_gpus=8,
                             topology="switched", algorithm="ring",
                             collective="allreduce")
            result = {
                "experiment": "remote_fraction_sweep",
                "remote_fraction": rf,
                "ber": 0,
                "dataSizeMB": ds_mb,
                "numGpus": 8,
                "topology": "switched",
                "algorithm": "ring",
                "collective": "allreduce",
                "simTimeUs": lat,
                "status": "success" if lat else "failed",
            }
            results.append(result)
            print(f"{lat:.1f} µs" if lat else "FAILED")

    # Experiment 2: Remote fraction × BER interaction at 16MB
    print("\n=== Experiment 2: Remote Fraction × BER (16MB) ===")
    ber_levels = [0, 1e-9, 1e-8, 1e-7]
    for rf in [0.0, 0.5, 1.0]:
        for ber in ber_levels:
            print(f"  rf={rf:.0%} BER={ber:.0e}...", end=" ", flush=True)
            lat = run_ns3_sim(data_size=16 << 20, remote_fraction=rf, ber=ber,
                             num_gpus=8, topology="switched", algorithm="ring",
                             collective="allreduce", llr_enabled=(ber > 0),
                             llr_mode="sack")
            result = {
                "experiment": "remote_fraction_ber",
                "remote_fraction": rf,
                "ber": ber,
                "dataSizeMB": 16,
                "numGpus": 8,
                "topology": "switched",
                "algorithm": "ring",
                "collective": "allreduce",
                "llrEnabled": ber > 0,
                "llrMode": "sack" if ber > 0 else "none",
                "simTimeUs": lat,
                "status": "success" if lat else "failed",
            }
            results.append(result)
            print(f"{lat:.1f} µs" if lat else "FAILED")

    # Experiment 3: Remote fraction with FEC protection at 256MB
    print("\n=== Experiment 3: Remote Fraction + FEC (256MB, BER=1e-8) ===")
    for rf in [0.0, 0.5, 1.0]:
        print(f"  rf={rf:.0%} FEC=RS(544,514,15)...", end=" ", flush=True)
        lat = run_ns3_sim(data_size=256 << 20, remote_fraction=rf, ber=1e-8,
                         num_gpus=8, topology="switched", algorithm="ring",
                         collective="allreduce", llr_enabled=True, llr_mode="sack",
                         fec_n=544, fec_k=514, fec_t=15, timeout=300)
        result = {
            "experiment": "remote_fraction_fec",
            "remote_fraction": rf,
            "ber": 1e-8,
            "dataSizeMB": 256,
            "numGpus": 8,
            "topology": "switched",
            "algorithm": "ring",
            "collective": "allreduce",
            "llrEnabled": True,
            "llrMode": "sack",
            "fecN": 544, "fecK": 514, "fecT": 15,
            "simTimeUs": lat,
            "status": "success" if lat else "failed",
        }
        results.append(result)
        print(f"{lat:.1f} µs" if lat else "FAILED")

    # Save results
    elapsed = time.time() - start_time
    output = {
        "description": "KV cache disaggregation experiments",
        "totalExperiments": len(results),
        "wallClockSec": round(elapsed, 1),
        "results": results,
    }
    result_path = output_dir / "kv_disagg_results.json"
    with open(result_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {result_path}")
    print(f"Total: {len(results)} experiments in {elapsed:.1f}s")

    successful = [r for r in results if r["status"] == "success"]
    print(f"Successful: {len(successful)}/{len(results)}")

    return 0


if __name__ == "__main__":
    sys.exit(run_kv_disagg_sweep())
