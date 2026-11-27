#!/usr/bin/env python3
"""
72-GPU NVL72 Motivation Experiments — Full Sweep (Real ns-3 Only).

Exp-1: Bandwidth-only model error, wide data-size sweep
Exp-2: BER resilience, fine BER sweep

NVL72 topology: 18 NVSwitch ASIC switch-planes, 72 GPUs, single NVLink domain.
All results come from real ns-3 simulation. No estimation or shortcuts.

Usage:
  python3 scripts/motivation_72gpu_full.py                  # all experiments
  python3 scripts/motivation_72gpu_full.py --exp 1           # only Exp-1
  python3 scripts/motivation_72gpu_full.py --exp 2           # only Exp-2
  python3 scripts/motivation_72gpu_full.py --quick           # 1 seed instead of 3
  python3 scripts/motivation_72gpu_full.py --timeout 900     # longer timeout per run
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

NS3_DIR = "/share_data/zhuyu/ns-3.47"
RESULTS_DIR = os.path.join(NS3_DIR, "configs/results/motivation_72gpu")

# ── NVL72 hardware profile ────────────────────────────────────────────────────
GPUS = 72
NVL72_SWITCH_PLANES = 18       # 18 NVSwitch ASICs in NVL72
NVL72_GPUS_PER_GROUP = 12      # 12 GPUs per hierarchical group
LINKS_PER_GPU = 18             # 18 NVLink5 links per GPU (nvl72.json)
BANDWIDTH_GBPS = 400.0         # per-link data rate in Gbps (50 GB/s * 8)
LINK_DATA_RATE_GBPS = 400      # per-link PointToPoint data rate (50 GB/s = 400 Gbps)
LINK_LATENCY_NS = 100          # per-link latency (nvl72.json)
AGG_BW_BYTES = 900e9           # aggregate bandwidth in bytes/s (900 GB/s)
STARTUP_LL_NS = 65000
STARTUP_LL128_NS = 67000
STARTUP_SIMPLE_NS = 95000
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


def run_ns3(exp_id, params, timeout=600):
    """Run a single ns-3 simulation. Returns result dict with simTimeUs."""
    # Stall configs: no FEC + no LLR + BER > 0 → credit stall quickly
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
        f"--linksPerGpu={params['linksPerGpu']} "
        f"--nvl72SwitchPlanes={params.get('nvl72SwitchPlanes', NVL72_SWITCH_PLANES)} "
        f"--nvl72GpusPerGroup={params.get('nvl72GpusPerGroup', NVL72_GPUS_PER_GROUP)} "
        f"--startupLL={params['startupLL']} "
        f"--startupLL128={params['startupLL128']} "
        f"--startupSIMPLE={params['startupSIMPLE']} "
        f"--llThreshold={params['llThreshold']} "
        f"--ll128Threshold={params['ll128Threshold']} "
        f"--vcCredits={104857600} "
        f"--intraNodeAlgorithm=fullmesh "
        f"--RngRun={params['seed']}"
    )

    # Optical reliability
    if params.get('ber', 0) > 0:
        args += f" --ber={params['ber']}"
    if params.get('fecEnabled', False):
        args += (f" --fecEnabled=1 --fecN={params.get('fecN', FEC_N)}"
                 f" --fecK={params.get('fecK', FEC_K)} --fecT={params.get('fecT', FEC_T)}"
                 f" --fecEncodeLatency={params.get('fecEncodeNs', FEC_ENCODE_NS)}"
                 f" --fecDecodeLatency={params.get('fecDecodeNs', FEC_DECODE_NS)}")
    else:
        args += " --fecEnabled=0"

    if params.get('llrEnabled', False):
        args += (f" --llrEnabled=1 --llrMode={params.get('llrMode', 'gobackn')}"
                 f" --llrRetryLimit={params.get('llrRetryLimit', LLR_RETRY_LIMIT)}"
                 f" --llrBufferSize={params.get('llrBufferSize', LLR_BUFFER_SIZE)}")
    else:
        args += " --llrEnabled=0"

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
                # Sanity: sim time should be positive and under 600s (6e8 us)
                # A stopped simulation may report 120s = 1.2e8 us
                if 0.0 < val < 6e8:
                    sim_time = val
            except ValueError:
                pass

    if sim_time is None:
        status = "incomplete"

    return {"expId": exp_id, **params, "simTimeUs": sim_time, "status": status}


def bw_model_predict(data_size_bytes, num_gpus, collective, agg_bw_bytes=AGG_BW_BYTES):
    """Naive bandwidth-only model: L = alpha + size/BW.

    Uses protocol-aware startup (LL/LL128/SIMPLE by threshold) but
    treats aggregate BW as a flat pipe, ignoring phase count, hierarchy,
    and collective-specific byte volume.
    """
    if data_size_bytes < LL_THRESHOLD:
        alpha_us = STARTUP_LL_NS / 1000.0
    elif data_size_bytes < LL128_THRESHOLD:
        alpha_us = STARTUP_LL128_NS / 1000.0
    else:
        alpha_us = STARTUP_SIMPLE_NS / 1000.0

    transfer_us = (data_size_bytes / agg_bw_bytes) * 1e6
    return alpha_us + transfer_us


def phase_aware_predict(data_size_bytes, num_gpus, collective, agg_bw_bytes=AGG_BW_BYTES):
    """Phase-aware analytical model for hierarchical collectives on NVL72.

    NVL72 is a single 72-GPU NVLink domain with 18 NVSwitch ASICs.
    Hierarchical collectives decompose into 6 groups of 12 GPUs each,
    running intra-group and inter-group phases at the same 900 GB/s fabric
    bandwidth. There are no slower inter-group hops.

    Accounts for:
    - 4 phases (intra-group RS, inter-group RS, inter-group AG, intra-group AG)
    - Per-phase startup delay
    - Per-step data volume based on hierarchical algorithm within each phase
    - Per-GPU injection bandwidth as the bottleneck

    Still ignores: VOQ contention, credit flow control, spray reordering,
    NVSwitch serialization, protocol overhead beyond startup.
    """
    num_groups = GPUS // NVL72_GPUS_PER_GROUP  # 6 groups of 12 GPUs
    gpus_per_group = NVL72_GPUS_PER_GROUP

    # Per-phase startup
    if data_size_bytes < LL_THRESHOLD:
        startup_us = STARTUP_LL_NS / 1000.0
    elif data_size_bytes < LL128_THRESHOLD:
        startup_us = STARTUP_LL128_NS / 1000.0
    else:
        startup_us = STARTUP_SIMPLE_NS / 1000.0

    # Per-GPU injection bandwidth: 900 GB/s (18 links * 50 GB/s)
    per_gpu_bw_bytes = AGG_BW_BYTES

    if collective == "allreduce":
        total_startup = 4 * startup_us

        # Phase 1: intra-group RS (fullmesh, 1 step)
        intra_rs_us = (data_size_bytes / gpus_per_group / per_gpu_bw_bytes) * 1e6

        # Phase 2: inter-group RS (ring over 6 groups, 5 steps)
        inter_step_us = (data_size_bytes / num_groups / per_gpu_bw_bytes) * 1e6
        inter_rs_us = (num_groups - 1) * inter_step_us

        # Phase 3: inter-group AG (same as Phase 2)
        inter_ag_us = inter_rs_us

        # Phase 4: intra-group AG (same as Phase 1)
        intra_ag_us = intra_rs_us

        return total_startup + intra_rs_us + inter_rs_us + inter_ag_us + intra_ag_us

    elif collective == "alltoall":
        total_startup = 2 * startup_us
        # Inter-group: each GPU sends (num_groups-1)/num_groups of its data
        remote_bytes = data_size_bytes * (num_groups - 1) / num_groups
        remote_us = (remote_bytes / per_gpu_bw_bytes) * 1e6
        # Intra-group: each GPU sends (gpus_per_group-1)/gpus_per_group within its group
        local_bytes = data_size_bytes * (gpus_per_group - 1) / gpus_per_group
        local_us = (local_bytes / per_gpu_bw_bytes) * 1e6
        return total_startup + max(local_us, remote_us)

    return bw_model_predict(data_size_bytes, num_gpus, collective)


def make_base_params():
    """Return base params dict for 72-GPU NVL72 switch-plane topology."""
    return {
        "numGpus": GPUS, "topology": "nvl72",
        "algorithm": "hierarchical",
        "bandwidthGbps": BANDWIDTH_GBPS,
        "linkDataRateGbps": LINK_DATA_RATE_GBPS,
        "latencyNs": LINK_LATENCY_NS,
        "nvl72SwitchPlanes": NVL72_SWITCH_PLANES,
        "nvl72GpusPerGroup": NVL72_GPUS_PER_GROUP,
        "linksPerGpu": LINKS_PER_GPU,
        "startupLL": STARTUP_LL_NS,
        "startupLL128": STARTUP_LL128_NS,
        "startupSIMPLE": STARTUP_SIMPLE_NS,
        "llThreshold": LL_THRESHOLD,
        "ll128Threshold": LL128_THRESHOLD,
        "ber": 0, "fecEnabled": False, "llrEnabled": False,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Exp-1: Bandwidth-Only Model Error — Wide Data-Size Sweep
# ══════════════════════════════════════════════════════════════════════════════

def run_exp1(seeds, timeout):
    """Exp-1: Compare ns-3 vs bandwidth-only model at 72 GPUs, wide size sweep."""
    # Sweep from 1KB to 1GB — covers LL, LL128, and SIMPLE protocol regimes
    data_sizes = [
        (1, "KB"), (4, "KB"), (16, "KB"), (64, "KB"), (256, "KB"),
        (1, "MB"), (4, "MB"), (16, "MB"), (64, "MB"), (256, "MB"), (1024, "MB"),
    ]
    collectives = ["allreduce", "alltoall"]
    results = []
    total = len(data_sizes) * len(collectives) * len(seeds)
    completed = 0

    print("=" * 70)
    print("Exp-1: Bandwidth-Only Model Error at 72 GPUs (Wide Size Sweep)")
    print(f"  Sizes: {[f'{v}{u}' for v,u in data_sizes]}")
    print(f"  Collectives: {collectives}")
    print(f"  Seeds: {seeds}")
    print(f"  Total: {total} ns-3 simulations")
    print("=" * 70)

    for size_val, size_unit in data_sizes:
        if size_unit == "KB":
            size_bytes = size_val * 1024
        else:
            size_bytes = size_val * 1024 * 1024

        for coll in collectives:
            for seed in seeds:
                params = make_base_params()
                params.update({
                    "collective": coll,
                    "dataSizeBytes": size_bytes,
                    "seed": seed,
                })
                r = run_ns3("exp1", params, timeout=timeout)
                # Add analytical baselines (not simulated)
                r["bwModelUs"] = bw_model_predict(size_bytes, GPUS, coll)
                r["phaseModelUs"] = phase_aware_predict(size_bytes, GPUS, coll)
                if r["simTimeUs"] is not None and r["bwModelUs"] > 0:
                    r["bwErrorMultiplier"] = r["simTimeUs"] / r["bwModelUs"]
                else:
                    r["bwErrorMultiplier"] = None
                if r["simTimeUs"] is not None and r["phaseModelUs"] > 0:
                    r["phaseErrorMultiplier"] = r["simTimeUs"] / r["phaseModelUs"]
                else:
                    r["phaseErrorMultiplier"] = None
                results.append(r)
                completed += 1
                tag = f"{size_val}{size_unit} {coll} s={seed}"
                if r["simTimeUs"] is not None:
                    bw_str = f"{r['bwErrorMultiplier']:.1f}x" if r['bwErrorMultiplier'] else "N/A"
                    ph_str = f"{r['phaseErrorMultiplier']:.1f}x" if r['phaseErrorMultiplier'] else "N/A"
                    print(f"  [{completed}/{total}] {tag}: ns3={r['simTimeUs']:.1f}us  "
                          f"bw={bw_str}  phase={ph_str}")
                else:
                    print(f"  [{completed}/{total}] {tag}: {r['status']}")
                # Checkpoint after each run
                with open(os.path.join(RESULTS_DIR, "exp1_full_results.json"), "w") as f:
                    json.dump(results, f, indent=2)

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Exp-2: BER-Induced Stall — Fine BER Sweep
# ══════════════════════════════════════════════════════════════════════════════

def run_exp2(seeds, timeout):
    """Exp-2: BER resilience sweep at 72 GPUs, fine BER granularity."""
    configs = [
        {"name": "no-fec",     "fecEnabled": False, "llrEnabled": False},
        {"name": "fec-gbn",    "fecEnabled": True,  "llrEnabled": True,  "llrMode": "gobackn"},
        {"name": "retry-only", "fecEnabled": False, "llrEnabled": True,  "llrMode": "gobackn"},
        {"name": "fec-sack",   "fecEnabled": True,  "llrEnabled": True,  "llrMode": "sack"},
    ]
    # Pre-FEC BER sweep: from clean electrical (1e-15) through degraded optical
    # (1e-6) to FEC-limit stress (1e-4, 2e-3) where RS(544,514) starts failing
    # Note: ns-3 uses bit-level BER internally, converting to 10-bit symbol SER
    # for FEC codeword error probability calculation.
    # RS(544,514,T=15) is KP4 Ethernet standard FEC, not NVLink proprietary FEC.
    ber_levels = [0, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10,
                  1e-9, 1e-8, 1e-7, 1e-6, 1e-4, 2e-3]
    data_sizes_mb = [1, 256]
    collectives = ["allreduce"]
    results = []
    total = len(configs) * len(ber_levels) * len(data_sizes_mb) * len(collectives) * len(seeds)
    completed = 0

    print("=" * 70)
    print("Exp-2: Pre-FEC BER Resilience Sweep at 72 GPUs")
    print(f"  Pre-FEC BER levels: {[f'{b:.0e}' if b>0 else '0' for b in ber_levels]}")
    print(f"  Configs: {[c['name'] for c in configs]}")
    print(f"  Sizes: {data_sizes_mb} MB, Collectives: {collectives}")
    print(f"  Seeds: {seeds}")
    print(f"  Total: {total} ns-3 simulations")
    print("=" * 70)

    for cfg in configs:
        for ber in ber_levels:
            for size_mb in data_sizes_mb:
                for coll in collectives:
                    for seed in seeds:
                        params = make_base_params()
                        params.update({
                            "collective": coll,
                            "dataSizeBytes": size_mb * 1024 * 1024,
                            "seed": seed,
                            "ber": ber,
                            "fecEnabled": cfg["fecEnabled"],
                            "fecN": FEC_N, "fecK": FEC_K, "fecT": FEC_T,
                            "fecEncodeNs": FEC_ENCODE_NS,
                            "fecDecodeNs": FEC_DECODE_NS,
                            "llrEnabled": cfg["llrEnabled"],
                            "llrMode": cfg.get("llrMode", "gobackn"),
                            "llrRetryLimit": LLR_RETRY_LIMIT,
                            "llrBufferSize": LLR_BUFFER_SIZE,
                            "configName": cfg["name"],
                        })
                        r = run_ns3("exp2", params, timeout=timeout)
                        results.append(r)
                        completed += 1
                        ber_str = f"{ber:.0e}" if ber > 0 else "0"
                        tag = f"{cfg['name']} BER={ber_str} {size_mb}MB {coll} s={seed}"
                        if r["simTimeUs"] is not None:
                            if r["simTimeUs"] > 1e6:
                                print(f"  [{completed}/{total}] {tag}: {r['simTimeUs']/1e6:.1f}ms")
                            else:
                                print(f"  [{completed}/{total}] {tag}: {r['simTimeUs']:.1f}us")
                        else:
                            print(f"  [{completed}/{total}] {tag}: {r['status']}")
                        # Checkpoint after each run
                        with open(os.path.join(RESULTS_DIR, "exp2_full_results.json"), "w") as f:
                            json.dump(results, f, indent=2)

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Summaries
# ══════════════════════════════════════════════════════════════════════════════

def print_exp1_summary(results):
    print("\n" + "=" * 90)
    print("Exp-1 Summary: Bandwidth-Only Model Error at 72 GPUs")
    print("=" * 90)
    print(f"{'Size':<10} {'Collective':<12} {'ns-3 (us)':<12} {'BW naive':<12} {'BW err':<8} {'Phase-aware':<12} {'Phase err':<8}")
    print("-" * 90)
    by_config = {}
    for r in results:
        if r["simTimeUs"] is None:
            continue
        key = (r["dataSizeBytes"], r["collective"])
        by_config.setdefault(key, []).append(r)
    for (size_bytes, coll), runs in sorted(by_config.items()):
        avg_ns3 = sum(r["simTimeUs"] for r in runs) / len(runs)
        avg_bw = runs[0]["bwModelUs"]
        avg_phase = runs[0]["phaseModelUs"]
        bw_mult = avg_ns3 / avg_bw if avg_bw > 0 else float('inf')
        ph_mult = avg_ns3 / avg_phase if avg_phase > 0 else float('inf')
        if size_bytes < 1024 * 1024:
            size_str = f"{size_bytes/1024:.0f}KB"
        else:
            size_str = f"{size_bytes/(1024*1024):.0f}MB"
        print(f"{size_str:<10} {coll:<12} {avg_ns3:<12.1f} {avg_bw:<12.1f} {bw_mult:<8.1f}x {avg_phase:<12.1f} {ph_mult:<8.1f}x")


def print_exp2_summary(results):
    print("\n" + "=" * 80)
    print("Exp-2 Summary: Pre-FEC BER Resilience Tiers at 72 GPUs")
    print("=" * 80)
    by_config = {}
    for r in results:
        key = (r.get("configName", ""), r["collective"],
               r["dataSizeBytes"], r["ber"])
        by_config.setdefault(key, []).append(r)

    for coll in ["allreduce"]:
        for size_mb in [1, 256]:
            size_bytes = size_mb * 1024 * 1024
            ber_levels = sorted(set(r["ber"] for r in results if r["dataSizeBytes"] == size_bytes))
            config_names = ["no-fec", "fec-gbn", "retry-only", "fec-sack"]
            print(f"\n{coll.upper()} {size_mb}MB (us):")
            header = f"{'Config':<14}" + "".join(f"pre-FEC={b:.0e}"[:14].ljust(14) if b > 0 else "BER=0".ljust(14) for b in ber_levels)
            print(header)
            print("-" * len(header))
            for cfg_name in config_names:
                row = f"{cfg_name:<14}"
                for ber in ber_levels:
                    key = (cfg_name, coll, size_bytes, ber)
                    runs = by_config.get(key, [])
                    valid = [r for r in runs if r.get("simTimeUs") is not None]
                    if valid:
                        avg = sum(r["simTimeUs"] for r in valid) / len(valid)
                        if size_mb == 256 and avg > 1e6:
                            row += f"{avg/1e6:.1f}ms".ljust(14)
                        elif avg > 1e6:
                            row += f"{avg/1e3:.0f}ms".ljust(14)
                        else:
                            row += f"{avg:.1f}".ljust(14)
                    else:
                        stalled = [r for r in runs if r["status"] in ("timeout", "incomplete")]
                        if stalled:
                            row += "STALL".ljust(14)
                        else:
                            row += "—".ljust(14)
                print(row)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", type=int, choices=[1, 2],
                        help="Run only one experiment")
    parser.add_argument("--quick", action="store_true",
                        help="1 seed instead of 3")
    parser.add_argument("--timeout", type=int, default=600,
                        help="Timeout per ns-3 run (seconds)")
    args = parser.parse_args()

    seeds = [1] if args.quick else [1, 2, 3]
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_results = []

    if args.exp is None or args.exp == 1:
        r1 = run_exp1(seeds, args.timeout)
        print_exp1_summary(r1)
        with open(os.path.join(RESULTS_DIR, "exp1_full_results.json"), "w") as f:
            json.dump(r1, f, indent=2)
        all_results.extend(r1)

    if args.exp is None or args.exp == 2:
        r2 = run_exp2(seeds, args.timeout)
        print_exp2_summary(r2)
        with open(os.path.join(RESULTS_DIR, "exp2_full_results.json"), "w") as f:
            json.dump(r2, f, indent=2)
        all_results.extend(r2)

    if all_results:
        with open(os.path.join(RESULTS_DIR, "all_full_results.json"), "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nAll results saved to {RESULTS_DIR}/")

    return 0


if __name__ == "__main__":
    sys.exit(main())
