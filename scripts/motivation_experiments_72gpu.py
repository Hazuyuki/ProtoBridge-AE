#!/usr/bin/env python3
"""
72-GPU Supernode Motivation Experiments.

Three experiments at NVL72 leaf-spine scale demonstrating the gap
between naive models and protocol-aware L2/MAC simulation:

  Exp-1: Bandwidth-only model error at supernode scale
  Exp-2: BER-induced stall under credit-based flow control
  Exp-3: Memory-collective bandwidth contention

Usage:
  python3 scripts/motivation_experiments_72gpu.py                  # all 3 experiments
  python3 scripts/motivation_experiments_72gpu.py --exp 1          # only Exp-1
  python3 scripts/motivation_experiments_72gpu.py --quick          # 1 seed instead of 3
  python3 scripts/motivation_experiments_72gpu.py --timeout 900    # longer timeout
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

NS3_DIR = "/share_data/zhuyu/ns-3.47"

# ── NVL72 hardware profile parameters ──────────────────────────────────────
GPUS = 72
LEAF_SWITCHES = 6
SPINE_SWITCHES = 3
LINKS_PER_GPU = 18          # 18 NVLink5 links per GPU (nvl72.json)
BANDWIDTH_GBPS = 400.0       # per-link data rate in Gbps (50 GB/s * 8, nvl72.json)
LINK_DATA_RATE_GBPS = 400   # per-link PointToPoint data rate in Gbps (50 GB/s = 400 Gbps)
LINK_LATENCY_NS = 100       # per-link latency (nvl72.json)
AGG_BW_GBPS = 900.0         # aggregate NVLink5 bandwidth (nvl72.json)
STARTUP_SIMPLE_NS = 95000    # NCCL SIMPLE startup (nvl72.json)
STARTUP_LL_NS = 65000
STARTUP_LL128_NS = 67000
LL_THRESHOLD = 8192
LL128_THRESHOLD = 262144

# FEC RS(544,514,15)
FEC_N = 544
FEC_K = 514
FEC_T = 15
FEC_ENCODE_NS = 50
FEC_DECODE_NS = 80

# LLR
LLR_RETRY_LIMIT = 3
LLR_BUFFER_SIZE = 1000

# Memory
MEM_SERVICE_BW_GBPS = 200.0   # HBM3 bandwidth per memory node
MEM_SERVICE_LATENCY_NS = 500
MEM_QUEUE_DEPTH = 64


def run_ns3(exp_id, params, timeout=600):
    """Run a single ns-3 simulation with given parameters.

    For no-FEC configs with BER>0, reduce timeout to 120s since stall
    happens almost immediately (credit deadlock within seconds).
    """
    # Stall configs: no FEC + no LLR + BER > 0 → credit stall within seconds
    if not params.get('fecEnabled', False) and not params.get('llrEnabled', False) and params.get('ber', 0) > 0:
        timeout = min(timeout, 120)

    # Small data sizes complete faster
    if params['dataSizeBytes'] <= 4 * 1024 * 1024:
        timeout = min(timeout, 180)
    args = (
        f"--numGpus={params['numGpus']} "
        f"--topology={params['topology']} "
        f"--collective={params['collective']} "
        f"--algorithm={params['algorithm']} "
        f"--dataSize={params['dataSizeBytes']} "
        f"--bandwidth={params['bandwidthGbps']} "
        f"--linkDataRate={params.get('linkDataRateGbps', LINK_DATA_RATE_GBPS)} "
        f"--latency={params['latencyNs']} "
        f"--leafSwitches={params['leafSwitches']} "
        f"--spineSwitches={params['spineSwitches']} "
        f"--linksPerGpu={params['linksPerGpu']} "
        f"--startupLL={params['startupLL']} "
        f"--startupLL128={params['startupLL128']} "
        f"--startupSIMPLE={params['startupSIMPLE']} "
        f"--llThreshold={params['llThreshold']} "
        f"--ll128Threshold={params['ll128Threshold']} "
        f"--vcCredits={256*1024*1024} "
        f"--intraNodeAlgorithm=fullmesh "
        f"--RngRun={params['seed']}"
    )

    # Optical reliability
    if params.get('ber', 0) > 0:
        args += f" --ber={params['ber']}"
    if params.get('fecEnabled', False):
        args += f" --fecEnabled=1 --fecN={params.get('fecN', FEC_N)} --fecK={params.get('fecK', FEC_K)} --fecT={params.get('fecT', FEC_T)}"
        args += f" --fecEncodeLatency={params.get('fecEncodeNs', FEC_ENCODE_NS)} --fecDecodeLatency={params.get('fecDecodeNs', FEC_DECODE_NS)}"
    else:
        args += " --fecEnabled=0"

    if params.get('llrEnabled', False):
        args += f" --llrEnabled=1 --llrMode={params.get('llrMode', 'gobackn')} --llrRetryLimit={params.get('llrRetryLimit', LLR_RETRY_LIMIT)}"
        args += f" --llrBufferSize={params.get('llrBufferSize', LLR_BUFFER_SIZE)}"
    else:
        args += " --llrEnabled=0"

    # Memory
    if params.get('numMemoryNodes', 0) > 0:
        args += f" --numMemoryNodes={params['numMemoryNodes']}"
        args += f" --memServiceBandwidth={params.get('memServiceBwGbps', MEM_SERVICE_BW_GBPS)}"
        args += f" --memServiceLatency={params.get('memServiceLatencyNs', MEM_SERVICE_LATENCY_NS)}"
        args += f" --memQueueDepth={params.get('memQueueDepth', MEM_QUEUE_DEPTH)}"
        args += f" --remoteMemFraction={params.get('remoteMemFraction', 0.0)}"
    else:
        args += " --numMemoryNodes=0"

    # Contention (WFQ)
    cw = params.get('contentionCollectiveWeight', 0.7)
    mw = params.get('contentionMemoryWeight', 0.2)
    pw = params.get('contentionP2pWeight', 0.1)
    args += f" --contentionCollectiveWeight={cw} --contentionMemoryWeight={mw} --contentionP2pWeight={pw}"

    cmd = f"{NS3_DIR}/ns3 run 'gpu-cluster-sim {args}'"
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                                timeout=timeout, cwd=NS3_DIR)
    except subprocess.TimeoutExpired:
        return {"expId": exp_id, **params, "simTimeUs": None, "status": "timeout"}

    output = result.stdout
    sim_time = None
    status = "success" if result.returncode == 0 else "failed"

    for line in output.split("\n"):
        if line.startswith("simTimeUs="):
            try:
                val = float(line.split("=")[1].strip())
                if 0.0 < val < 1e9:
                    sim_time = val
            except ValueError:
                pass

    if sim_time is None:
        status = "incomplete"

    return {"expId": exp_id, **params, "simTimeUs": sim_time, "status": status}


def bw_model_predict(data_size_bytes, num_gpus, collective, agg_bw_gbps=AGG_BW_GBPS):
    """Bandwidth-only model: L = alpha + size/BW.

    For hierarchical AllReduce on leaf-spine:
      - alpha = NCCL SIMPLE startup
      - BW = aggregate bandwidth
    This model ignores: N-step serialization, per-step startup, VOQ contention,
    spine hop latency, protocol overhead.
    """
    alpha_us = STARTUP_SIMPLE_NS / 1000.0  # 95 us
    transfer_us = (data_size_bytes / (agg_bw_gbps * 1e9 / 8)) * 1e6
    if collective == "alltoall":
        # AlltoAll: each GPU sends (N-1)/N of its data, so total data = (N-1)*size
        # But the BW model just uses size/BW naively
        transfer_us = (data_size_bytes / (agg_bw_gbps * 1e9 / 8)) * 1e6
    return alpha_us + transfer_us


def pk_surrogate_predict(data_size_bytes, num_gpus, collective):
    """Simplified queuing-theoretic prediction.

    L = startup + (N-1)*per_step + transfer_time
    For hierarchical: 4 phases with intra/inter startup.
    This is a rough approximation — the full AnalyticalSurrogate uses
    piecewise regression calibrated on 4-GPU data.
    """
    # Hierarchical AllReduce: 4 phases
    # Phase 1: local reduce-scatter (fullmesh, ~1 step)
    # Phase 2: inter-node reduce-scatter (ring, numLeaves-1 steps)
    # Phase 3: inter-node all-gather (ring, numLeaves-1 steps)
    # Phase 4: local all-gather (fullmesh, ~1 step)
    gpus_per_leaf = num_gpus // LEAF_SWITCHES
    num_leaves = LEAF_SWITCHES

    startup_us = STARTUP_SIMPLE_NS / 1000.0
    # Each phase has its own startup
    total_startup = 4 * startup_us

    # Transfer: dominated by inter-node phases
    # Each inter-node step transfers size/num_leaves bytes
    inter_step_bytes = data_size_bytes / num_leaves
    inter_steps = num_leaves - 1
    inter_transfer_us = (inter_step_bytes * inter_steps / (AGG_BW_GBPS * 1e9 / 8)) * 1e6

    # Local phases: roughly size/gpus_per_leaf per step
    local_transfer_us = (data_size_bytes / gpus_per_leaf / (AGG_BW_GBPS * 1e9 / 8)) * 1e6

    # Queuing overhead: PK mean adds ~rho/(1-rho) * service_time
    # For lightly loaded: small; for heavily loaded: significant
    # At 72 GPUs, spine links carry traffic from all leaf groups
    # Approximate utilization at 256MB: rho ~ 0.5-0.8
    transfer_total = inter_transfer_us + local_transfer_us
    rho = min(0.8, transfer_total / (transfer_total + total_startup))
    pk_factor = 1.0 + rho / (2.0 * (1.0 - rho)) if rho < 0.95 else 3.0

    return total_startup + transfer_total * pk_factor


# ══════════════════════════════════════════════════════════════════════════════
# Experiment 1: Bandwidth-Only Model Error
# ══════════════════════════════════════════════════════════════════════════════

def run_exp1(seeds, timeout):
    """Exp-1: Compare ns-3 vs bandwidth-only model at 72 GPUs."""
    data_sizes_mb = [1, 4, 16, 64, 256]
    collectives = ["allreduce", "alltoall"]
    results = []
    total = len(data_sizes_mb) * len(collectives) * len(seeds)
    completed = 0

    print("=" * 70)
    print("Exp-1: Bandwidth-Only Model Error at 72 GPUs")
    print(f"  Configs: {total} runs ({len(data_sizes_mb)} sizes x {len(collectives)} collectives x {len(seeds)} seeds)")
    print("=" * 70)

    for size_mb in data_sizes_mb:
        for coll in collectives:
            for seed in seeds:
                params = {
                    "numGpus": GPUS, "topology": "leafspine",
                    "collective": coll, "algorithm": "hierarchical",
                    "dataSizeBytes": size_mb * 1024 * 1024,
                    "bandwidthGbps": BANDWIDTH_GBPS,
                    "linkDataRateGbps": LINK_DATA_RATE_GBPS,
                    "latencyNs": LINK_LATENCY_NS,
                    "leafSwitches": LEAF_SWITCHES,
                    "spineSwitches": SPINE_SWITCHES,
                    "linksPerGpu": LINKS_PER_GPU,
                    "startupLL": STARTUP_LL_NS,
                    "startupLL128": STARTUP_LL128_NS,
                    "startupSIMPLE": STARTUP_SIMPLE_NS,
                    "llThreshold": LL_THRESHOLD,
                    "ll128Threshold": LL128_THRESHOLD,
                    "seed": seed,
                    "ber": 0, "fecEnabled": False, "llrEnabled": False,
                    "numMemoryNodes": 0,
                    "contentionCollectiveWeight": 0.7,
                    "contentionMemoryWeight": 0.2,
                    "contentionP2pWeight": 0.1,
                }
                r = run_ns3("exp1", params, timeout=timeout)
                # Add model predictions
                r["bwModelUs"] = bw_model_predict(params["dataSizeBytes"], GPUS, coll)
                r["pkSurrogateUs"] = pk_surrogate_predict(params["dataSizeBytes"], GPUS, coll)
                if r["simTimeUs"] is not None and r["bwModelUs"] > 0:
                    r["bwModelError"] = abs(r["simTimeUs"] - r["bwModelUs"]) / r["simTimeUs"]
                    r["bwErrorMultiplier"] = r["simTimeUs"] / r["bwModelUs"]
                else:
                    r["bwModelError"] = None
                    r["bwErrorMultiplier"] = None
                results.append(r)
                completed += 1
                tag = f"{size_mb}MB {coll} s={seed}"
                if r["simTimeUs"] is not None:
                    print(f"  [{completed}/{total}] {tag}: ns3={r['simTimeUs']:.1f}us  "
                          f"bw_model={r['bwModelUs']:.1f}us  "
                          f"error={r['bwErrorMultiplier']:.1f}x")
                else:
                    print(f"  [{completed}/{total}] {tag}: {r['status']}")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Experiment 2: BER-Induced Stall
# ══════════════════════════════════════════════════════════════════════════════

def run_exp2(seeds, timeout):
    """Exp-2: BER sweep at 72 GPUs showing 3 resilience tiers."""
    # Configurations: no-FEC, FEC+GBN, retry-only, FEC+SACK
    configs = [
        {"name": "no-fec",     "fecEnabled": False, "llrEnabled": False},
        {"name": "fec-gbn",    "fecEnabled": True,  "llrEnabled": True,  "llrMode": "gobackn"},
        {"name": "retry-only", "fecEnabled": False, "llrEnabled": True,  "llrMode": "gobackn"},
        {"name": "fec-sack",   "fecEnabled": True,  "llrEnabled": True,  "llrMode": "sack"},
    ]
    ber_levels = [0, 1e-9, 1e-8, 1e-7]
    data_sizes_mb = [1, 256]
    collectives = ["allreduce", "alltoall"]
    results = []
    total = len(configs) * len(ber_levels) * len(data_sizes_mb) * len(collectives) * len(seeds)
    completed = 0

    print("=" * 70)
    print("Exp-2: BER-Induced Stall at 72 GPUs")
    print(f"  Configs: {total} runs ({len(configs)} config x {len(ber_levels)} BER x "
          f"{len(data_sizes_mb)} sizes x {len(collectives)} coll x {len(seeds)} seeds)")
    print("=" * 70)

    for cfg in configs:
        for ber in ber_levels:
            for size_mb in data_sizes_mb:
                for coll in collectives:
                    for seed in seeds:
                        params = {
                            "numGpus": GPUS, "topology": "leafspine",
                            "collective": coll, "algorithm": "hierarchical",
                            "dataSizeBytes": size_mb * 1024 * 1024,
                            "bandwidthGbps": BANDWIDTH_GBPS,
                            "linkDataRateGbps": LINK_DATA_RATE_GBPS,
                            "latencyNs": LINK_LATENCY_NS,
                            "leafSwitches": LEAF_SWITCHES,
                            "spineSwitches": SPINE_SWITCHES,
                            "linksPerGpu": LINKS_PER_GPU,
                            "startupLL": STARTUP_LL_NS,
                            "startupLL128": STARTUP_LL128_NS,
                            "startupSIMPLE": STARTUP_SIMPLE_NS,
                            "llThreshold": LL_THRESHOLD,
                            "ll128Threshold": LL128_THRESHOLD,
                            "seed": seed,
                            "ber": ber,
                            "fecEnabled": cfg["fecEnabled"],
                            "fecN": FEC_N, "fecK": FEC_K, "fecT": FEC_T,
                            "fecEncodeNs": FEC_ENCODE_NS, "fecDecodeNs": FEC_DECODE_NS,
                            "llrEnabled": cfg["llrEnabled"],
                            "llrMode": cfg.get("llrMode", "gobackn"),
                            "llrRetryLimit": LLR_RETRY_LIMIT,
                            "llrBufferSize": LLR_BUFFER_SIZE,
                            "numMemoryNodes": 0,
                            "contentionCollectiveWeight": 0.7,
                            "contentionMemoryWeight": 0.2,
                            "contentionP2pWeight": 0.1,
                            "configName": cfg["name"],
                        }
                        r = run_ns3("exp2", params, timeout=timeout)
                        results.append(r)
                        completed += 1
                        tag = f"{cfg['name']} BER={ber:.0e} {size_mb}MB {coll} s={seed}"
                        if r["simTimeUs"] is not None:
                            print(f"  [{completed}/{total}] {tag}: {r['simTimeUs']:.1f}us")
                        else:
                            print(f"  [{completed}/{total}] {tag}: {r['status']}")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Experiment 3: Memory-Collective Contention
# ══════════════════════════════════════════════════════════════════════════════

def run_exp3(seeds, timeout):
    """Exp-3: Memory disaggregation contention at 72 GPUs."""
    data_sizes_mb = [1, 16, 256]
    collectives = ["allreduce", "alltoall"]
    # Memory configurations
    mem_configs = [
        # (name, numMemoryNodes, remoteMemFraction, collWeight, memWeight, p2pWeight)
        ("baseline",         0, 0.0,  0.7, 0.2, 0.1),
        ("2mem-25pct",       2, 0.25, 0.7, 0.2, 0.1),
        ("4mem-50pct",       4, 0.50, 0.7, 0.2, 0.1),
        ("8mem-75pct",       8, 0.75, 0.7, 0.2, 0.1),
        # WFQ weight sweep with 4 memory nodes at 50% remote
        ("4mem-50pct-equal", 4, 0.50, 0.5, 0.5, 0.0),
        ("4mem-50pct-mem-heavy", 4, 0.50, 0.3, 0.7, 0.0),
    ]
    results = []
    total = len(mem_configs) * len(data_sizes_mb) * len(collectives) * len(seeds)
    completed = 0

    print("=" * 70)
    print("Exp-3: Memory-Collective Contention at 72 GPUs")
    print(f"  Configs: {total} runs ({len(mem_configs)} mem-configs x "
          f"{len(data_sizes_mb)} sizes x {len(collectives)} coll x {len(seeds)} seeds)")
    print("=" * 70)

    for mc_name, num_mem, remote_frac, cw, mw, pw in mem_configs:
        for size_mb in data_sizes_mb:
            for coll in collectives:
                for seed in seeds:
                    params = {
                        "numGpus": GPUS, "topology": "leafspine",
                        "collective": coll, "algorithm": "hierarchical",
                        "dataSizeBytes": size_mb * 1024 * 1024,
                        "bandwidthGbps": BANDWIDTH_GBPS,
                        "linkDataRateGbps": LINK_DATA_RATE_GBPS,
                        "latencyNs": LINK_LATENCY_NS,
                        "leafSwitches": LEAF_SWITCHES,
                        "spineSwitches": SPINE_SWITCHES,
                        "linksPerGpu": LINKS_PER_GPU,
                        "startupLL": STARTUP_LL_NS,
                        "startupLL128": STARTUP_LL128_NS,
                        "startupSIMPLE": STARTUP_SIMPLE_NS,
                        "llThreshold": LL_THRESHOLD,
                        "ll128Threshold": LL128_THRESHOLD,
                        "seed": seed,
                        "ber": 0, "fecEnabled": False, "llrEnabled": False,
                        "numMemoryNodes": num_mem,
                        "memServiceBwGbps": MEM_SERVICE_BW_GBPS,
                        "memServiceLatencyNs": MEM_SERVICE_LATENCY_NS,
                        "memQueueDepth": MEM_QUEUE_DEPTH,
                        "remoteMemFraction": remote_frac,
                        "contentionCollectiveWeight": cw,
                        "contentionMemoryWeight": mw,
                        "contentionP2pWeight": pw,
                        "memConfigName": mc_name,
                    }
                    r = run_ns3("exp3", params, timeout=timeout)
                    results.append(r)
                    completed += 1
                    tag = f"{mc_name} {size_mb}MB {coll} s={seed}"
                    if r["simTimeUs"] is not None:
                        print(f"  [{completed}/{total}] {tag}: {r['simTimeUs']:.1f}us")
                    else:
                        print(f"  [{completed}/{total}] {tag}: {r['status']}")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Summary and output
# ══════════════════════════════════════════════════════════════════════════════

def print_exp1_summary(results):
    """Summarize Exp-1: bandwidth-model error."""
    print("\n" + "=" * 70)
    print("Exp-1 Summary: Bandwidth-Only Model Error at 72 GPUs")
    print("=" * 70)
    print(f"{'Size':<8} {'Collective':<12} {'ns-3 (us)':<14} {'BW model (us)':<14} {'Error':<8} {'Multiplier':<10}")
    print("-" * 70)
    by_config = {}
    for r in results:
        if r["simTimeUs"] is None:
            continue
        key = (r["dataSizeBytes"], r["collective"])
        by_config.setdefault(key, []).append(r)
    for (size_bytes, coll), runs in sorted(by_config.items()):
        avg_ns3 = sum(r["simTimeUs"] for r in runs) / len(runs)
        avg_bw = runs[0]["bwModelUs"]
        err = abs(avg_ns3 - avg_bw) / avg_ns3
        mult = avg_ns3 / avg_bw if avg_bw > 0 else float('inf')
        size_mb = size_bytes / (1024 * 1024)
        print(f"{size_mb:<8.0f} {coll:<12} {avg_ns3:<14.1f} {avg_bw:<14.1f} {err:<8.1%} {mult:<10.1f}x")


def print_exp2_summary(results):
    """Summarize Exp-2: BER resilience tiers."""
    print("\n" + "=" * 70)
    print("Exp-2 Summary: BER Resilience Tiers at 72 GPUs")
    print("=" * 70)
    # Group by (config, collective, size, ber)
    by_config = {}
    for r in results:
        key = (r.get("configName", ""), r["collective"],
               r["dataSizeBytes"], r["ber"])
        by_config.setdefault(key, []).append(r)
    # Print table for each collective+size
    for coll in ["allreduce", "alltoall"]:
        for size_mb in [1, 256]:
            size_bytes = size_mb * 1024 * 1024
            print(f"\n{coll.upper()} {size_mb}MB (us):")
            print(f"{'Config':<14} {'BER=0':<12} {'1e-9':<12} {'1e-8':<12} {'1e-7':<12}")
            print("-" * 62)
            for cfg_name in ["no-fec", "fec-gbn", "retry-only", "fec-sack"]:
                row = []
                for ber in [0, 1e-9, 1e-8, 1e-7]:
                    key = (cfg_name, coll, size_bytes, ber)
                    runs = by_config.get(key, [])
                    times = [r["simTimeUs"] for r in runs if r["simTimeUs"] is not None]
                    if times:
                        avg = sum(times) / len(times)
                        if size_mb == 256 and avg > 1000:
                            row.append(f"{avg/1000:.1f}ms")
                        else:
                            row.append(f"{avg:.1f}")
                    else:
                        row.append("stall" if any(r["status"] in ("timeout", "incomplete", "failed") for r in runs) else "N/A")
                print(f"{cfg_name:<14} {'  '.join(f'{v:<10}' for v in row)}")


def print_exp3_summary(results):
    """Summarize Exp-3: memory contention impact."""
    print("\n" + "=" * 70)
    print("Exp-3 Summary: Memory-Collective Contention at 72 GPUs")
    print("=" * 70)
    by_config = {}
    for r in results:
        key = (r.get("memConfigName", ""), r["collective"], r["dataSizeBytes"])
        by_config.setdefault(key, []).append(r)
    # Find baseline for each (collective, size)
    baselines = {}
    for (mc, coll, size_bytes), runs in by_config.items():
        if mc == "baseline":
            times = [r["simTimeUs"] for r in runs if r["simTimeUs"] is not None]
            if times:
                baselines[(coll, size_bytes)] = sum(times) / len(times)
    # Print table
    for coll in ["allreduce", "alltoall"]:
        for size_mb in [1, 16, 256]:
            size_bytes = size_mb * 1024 * 1024
            bl = baselines.get((coll, size_bytes))
            if bl is None:
                continue
            print(f"\n{coll.upper()} {size_mb}MB (baseline={bl:.1f}us):")
            print(f"{'Config':<25} {'Latency (us)':<14} {'Delta%':<10}")
            print("-" * 49)
            for mc_name in ["baseline", "2mem-25pct", "4mem-50pct", "8mem-75pct",
                            "4mem-50pct-equal", "4mem-50pct-mem-heavy"]:
                key = (mc_name, coll, size_bytes)
                runs = by_config.get(key, [])
                times = [r["simTimeUs"] for r in runs if r["simTimeUs"] is not None]
                if times:
                    avg = sum(times) / len(times)
                    delta = (avg - bl) / bl * 100
                    print(f"{mc_name:<25} {avg:<14.1f} {delta:<10.1f}%")
                else:
                    print(f"{mc_name:<25} {'N/A':<14} {'N/A':<10}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", type=int, choices=[1, 2, 3],
                        help="Run only one experiment (1, 2, or 3)")
    parser.add_argument("--quick", action="store_true",
                        help="Use 1 seed instead of 3")
    parser.add_argument("--timeout", type=int, default=600,
                        help="Timeout per ns-3 run in seconds (default: 600)")
    parser.add_argument("--output-dir", default="configs/results/motivation_72gpu",
                        help="Output directory for results")
    args = parser.parse_args()

    seeds = [1] if args.quick else [1, 2, 3]
    output_dir = os.path.join(NS3_DIR, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    all_results = {}

    if args.exp is None or args.exp == 1:
        r1 = run_exp1(seeds, args.timeout)
        all_results["exp1"] = r1
        print_exp1_summary(r1)
        with open(os.path.join(output_dir, "exp1_results.json"), "w") as f:
            json.dump(r1, f, indent=2)
        print(f"\nExp-1 results saved to {output_dir}/exp1_results.json")

    if args.exp is None or args.exp == 2:
        r2 = run_exp2(seeds, args.timeout)
        all_results["exp2"] = r2
        print_exp2_summary(r2)
        with open(os.path.join(output_dir, "exp2_results.json"), "w") as f:
            json.dump(r2, f, indent=2)
        print(f"\nExp-2 results saved to {output_dir}/exp2_results.json")

    if args.exp is None or args.exp == 3:
        r3 = run_exp3(seeds, args.timeout)
        all_results["exp3"] = r3
        print_exp3_summary(r3)
        with open(os.path.join(output_dir, "exp3_results.json"), "w") as f:
            json.dump(r3, f, indent=2)
        print(f"\nExp-3 results saved to {output_dir}/exp3_results.json")

    # Combined results
    with open(os.path.join(output_dir, "all_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll results saved to {output_dir}/all_results.json")

    return 0


if __name__ == "__main__":
    sys.exit(main())
