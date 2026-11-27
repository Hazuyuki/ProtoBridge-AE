#!/usr/bin/env python3
"""
Exp-3: ns-3 Validation of WFQ Contention Model at 8-GPU Scale

Runs real ns-3 simulations with memory traffic injection at 8 GPUs,
sweeping WFQ weights and memory traffic intensity. Validates the
analytical formula: L_WFQ = alpha + size/(w_c * BW_agg).

Then computes 72-GPU analytical extrapolation using the validated formula.
"""
import json
import os
import subprocess
import sys
import time

RESULTS_DIR = "configs/results/motivation_72gpu"
os.makedirs(RESULTS_DIR, exist_ok=True)

NS3_CMD = "./ns3 run"

def run_ns3(params, timeout=120):
    """Run ns-3 simulation with given parameters, return simTimeUs or None."""
    args = " ".join(f"--{k}={v}" for k, v in params.items())
    cmd = f'{NS3_CMD} "gpu-cluster-sim {args}"'
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        output = result.stdout + result.stderr
        for line in output.split('\n'):
            if line.startswith('simTimeUs='):
                return float(line.split('=')[1])
    except subprocess.TimeoutExpired:
        return None
    except Exception as e:
        print(f"  ERROR: {e}")
        return None
    return None

# ============================================================
# Part 1: 8-GPU ns-3 validation experiments
# ============================================================

def run_8gpu_experiments():
    """Run 8-GPU switched AllReduce with memory injection + WFQ weight sweep."""
    
    results = []
    
    # Base config: 8-GPU switched AllReduce, 256MB
    base = {
        "numGpus": 8,
        "topology": "switched",
        "collective": "allreduce",
        "algorithm": "ring",
        "dataSize": 268435456,  # 256MB
        "bandwidth": 200,       # 200 Gbps per link
        "latency": 500,         # 500ns
        "startupSIMPLE": 65000,
        "linksPerGpu": 4,
        "linkDataRate": 50,     # 50 Gbps per link
        "numMemoryNodes": 2,
        "injectMemTraffic": 1,
        "fecEnabled": 0,
    }
    
    # WFQ weight configs to test
    wfq_configs = [
        {"name": "wc10", "wc": 1.0, "wm": 0.0, "wp": 0.0, "desc": "No memory (baseline)"},
        {"name": "wc07", "wc": 0.7, "wm": 0.2, "wp": 0.1, "desc": "Default WFQ"},
        {"name": "wc05", "wc": 0.5, "wm": 0.3, "wp": 0.2, "desc": "Heavy memory"},
        {"name": "wc03", "wc": 0.3, "wm": 0.5, "wp": 0.2, "desc": "Memory-dominated"},
    ]
    
    # Memory traffic intensity levels (injecting 64KB reads at intervals)
    # Higher injection count = more memory traffic = more contention
    mem_configs = [
        {"name": "none", "injectMemTraffic": 0, "memAccessSize": 0, "memAccessIntervalNs": 0, "memAccessMaxCount": 0, "desc": "No memory traffic"},
        {"name": "light", "injectMemTraffic": 1, "memAccessSize": 65536, "memAccessIntervalNs": 5000, "memAccessMaxCount": 50, "desc": "Light: 50x64KB @5us"},
        {"name": "medium", "injectMemTraffic": 1, "memAccessSize": 65536, "memAccessIntervalNs": 2000, "memAccessMaxCount": 200, "desc": "Medium: 200x64KB @2us"},
        {"name": "heavy", "injectMemTraffic": 1, "memAccessSize": 65536, "memAccessIntervalNs": 1000, "memAccessMaxCount": 500, "desc": "Heavy: 500x64KB @1us"},
        {"name": "extreme", "injectMemTraffic": 1, "memAccessSize": 262144, "memAccessIntervalNs": 500, "memAccessMaxCount": 1000, "desc": "Extreme: 1000x256KB @0.5us"},
    ]
    
    # Data sizes to test
    data_sizes = [
        {"name": "16MB", "bytes": 16777216},
        {"name": "256MB", "bytes": 268435456},
    ]
    
    total = len(data_sizes) * len(wfq_configs) * len(mem_configs)
    done = 0
    
    for ds in data_sizes:
        for wfq in wfq_configs:
            for mem in mem_configs:
                done += 1
                params = dict(base)
                params["dataSize"] = ds["bytes"]
                params["contentionCollectiveWeight"] = wfq["wc"]
                params["contentionMemoryWeight"] = wfq["wm"]
                params["contentionP2pWeight"] = wfq["wp"]
                params["injectMemTraffic"] = mem["injectMemTraffic"]
                
                if mem["injectMemTraffic"] == 1:
                    params["memAccessSize"] = mem["memAccessSize"]
                    params["memAccessIntervalNs"] = mem["memAccessIntervalNs"]
                    params["memAccessMaxCount"] = mem["memAccessMaxCount"]
                else:
                    params["numMemoryNodes"] = 0
                
                label = f"[{done}/{total}] {ds['name']} {wfq['name']} {mem['name']}"
                print(f"{label} ... ", end="", flush=True)
                
                sim_us = run_ns3(params, timeout=180)
                
                if sim_us is not None:
                    print(f"{sim_us:.1f} us")
                else:
                    print("TIMEOUT")
                
                result = {
                    "experiment": "exp3_8gpu_validation",
                    "type": "ns3_simulation",
                    "numGpus": 8,
                    "topology": "switched",
                    "collective": "allreduce",
                    "algorithm": "ring",
                    "dataSize": ds["bytes"],
                    "dataSizeName": ds["name"],
                    "wfqConfig": wfq["name"],
                    "wfqWeights": [wfq["wc"], wfq["wm"], wfq["wp"]],
                    "wfqDesc": wfq["desc"],
                    "memTrafficConfig": mem["name"],
                    "memTrafficDesc": mem["desc"],
                    "simTimeUs": round(sim_us, 1) if sim_us is not None else None,
                    "status": "success" if sim_us is not None else "timeout",
                }
                results.append(result)
    
    return results


# ============================================================
# Part 2: Analytical WFQ model for 72 GPUs
# ============================================================

def compute_72gpu_analytical(baseline_8gpu_results):
    """Compute 72-GPU analytical WFQ contention from validated formula."""
    
    results = []
    
    # 72-GPU parameters from real ns-3 Exp-1 data
    num_gpus = 72
    bw_agg_gbps = 900  # GB/s aggregate
    
    # Baseline latencies from real ns-3 Exp-1 results
    baseline_72 = {
        "allreduce": {
            16777216:  97717,
            268435456: 109726,
        },
        "alltoall": {
            16777216:  18261,
            268435456: 23336,
        },
    }
    
    wfq_configs = [
        {"name": "wc10", "wc": 1.0, "wm": 0.0, "wp": 0.0},
        {"name": "wc07", "wc": 0.7, "wm": 0.2, "wp": 0.1},
        {"name": "wc05", "wc": 0.5, "wm": 0.3, "wp": 0.2},
        {"name": "wc03", "wc": 0.3, "wm": 0.5, "wp": 0.2},
    ]
    
    data_sizes = [
        {"name": "16MB", "bytes": 16777216},
        {"name": "256MB", "bytes": 268435456},
    ]
    
    collectives = ["allreduce", "alltoall"]
    overlap_fracs = [0.0, 0.25, 0.5, 0.75, 1.0]
    batch_sizes = [1, 2, 4, 8, 16]
    
    # (A) WFQ weight sweep with 100% overlap
    for coll in collectives:
        for ds in data_sizes:
            size_bytes = ds["bytes"]
            baseline_us = baseline_72[coll][size_bytes]
            transfer_us = (size_bytes * 8) / (bw_agg_gbps * 1e9) * 1e6
            alpha_actual = baseline_us - transfer_us
            
            for wfq in wfq_configs:
                w_c = wfq["wc"]
                if w_c == 1.0:
                    contented_us = baseline_us
                else:
                    # With 100% overlap: L = alpha + transfer/w_c
                    contented_us = alpha_actual + transfer_us / w_c
                
                contention_pct = (contented_us / baseline_us - 1) * 100
                
                result = {
                    "experiment": "exp3_72gpu_analytical",
                    "type": "analytical_72gpu",
                    "collective": coll,
                    "dataSize": size_bytes,
                    "dataSizeName": ds["name"],
                    "numGpus": 72,
                    "topology": "leafspine",
                    "algorithm": "hierarchical",
                    "wfqConfig": wfq["name"],
                    "wfqWeights": [wfq["wc"], wfq["wm"], wfq["wp"]],
                    "baselineLatencyUs": round(baseline_us, 1),
                    "contentedLatencyUs": round(contented_us, 1),
                    "contentionPct": round(contention_pct, 1),
                    "overlapFraction": 1.0,
                    "status": "analytical_72gpu",
                }
                results.append(result)
    
    # (B) Overlap fraction sweep (256MB AllReduce)
    baseline_us = baseline_72["allreduce"][268435456]
    size_bytes = 268435456
    transfer_us = (size_bytes * 8) / (bw_agg_gbps * 1e9) * 1e6
    alpha_actual = baseline_us - transfer_us
    
    for w_c in [0.7, 0.5, 0.3]:
        for f in overlap_fracs:
            contented_us = alpha_actual + (1 - f) * transfer_us + f * transfer_us / w_c
            contention_pct = (contented_us / baseline_us - 1) * 100
            results.append({
                "experiment": "exp3_72gpu_overlap",
                "type": "analytical_72gpu",
                "collective": "allreduce",
                "dataSize": size_bytes,
                "numGpus": 72,
                "topology": "leafspine",
                "algorithm": "hierarchical",
                "wCollective": w_c,
                "overlapFraction": f,
                "baselineLatencyUs": round(baseline_us, 1),
                "contentedLatencyUs": round(contented_us, 1),
                "contentionPct": round(contention_pct, 1),
                "status": "analytical_72gpu",
            })
    
    # (C) Multi-request concurrency
    w_c = 0.7
    for B in batch_sizes:
        effective_bw_coll = w_c * bw_agg_gbps / B
        effective_bw_no_wfq = bw_agg_gbps / B
        contented_us = alpha_actual + (size_bytes * 8) / (effective_bw_coll * 1e9) * 1e6
        no_wfq_us = alpha_actual + (size_bytes * 8) / (effective_bw_no_wfq * 1e9) * 1e6
        contention_pct = (contented_us / baseline_us - 1) * 100
        wfq_overhead = (contented_us / no_wfq_us - 1) * 100
        results.append({
            "experiment": "exp3_72gpu_multi_request",
            "type": "analytical_72gpu",
            "collective": "allreduce",
            "dataSize": size_bytes,
            "numGpus": 72,
            "topology": "leafspine",
            "algorithm": "hierarchical",
            "batchSize": B,
            "wCollective": w_c,
            "baselineLatencyUs": round(baseline_us, 1),
            "contentedLatencyUs": round(contented_us, 1),
            "noWfqLatencyUs": round(no_wfq_us, 1),
            "contentionPct": round(contention_pct, 1),
            "wfqOverheadPct": round(wfq_overhead, 1),
            "status": "analytical_72gpu",
        })
    
    return results


# ============================================================
# Part 3: Validate analytical formula against 8-GPU ns-3
# ============================================================

def validate_analytical(ns3_results):
    """Compare 8-GPU ns-3 results against analytical WFQ formula prediction."""
    
    # Find baselines (no memory, w_c=1.0) for each data size
    baselines = {}
    for r in ns3_results:
        if r["type"] != "ns3_simulation":
            continue
        if r["memTrafficConfig"] == "none" and r["wfqConfig"] == "wc10" and r["status"] == "success":
            baselines[r["dataSizeName"]] = r["simTimeUs"]
    
    print("\n=== 8-GPU Baseline Latencies (no memory, w_c=1.0) ===")
    for k, v in baselines.items():
        print(f"  {k}: {v:.1f} us")
    
    # For each WFQ config with memory traffic, compare ns-3 vs analytical
    print("\n=== Validation: ns-3 vs Analytical Formula ===")
    
    # 8-GPU switched parameters
    # 4 links per GPU at 50 Gbps = 200 Gbps per link set
    # Ring AllReduce: (2*(N-1)/N) * size / BW  transfer component
    # Actually: aggregate BW = 4 links * 50 Gbps = 200 Gbps
    bw_agg_gbps = 200  # GB/s equivalent for the per-link-set
    
    validation_results = []
    for r in ns3_results:
        if r["type"] != "ns3_simulation" or r["status"] != "success":
            continue
        if r["memTrafficConfig"] == "none":
            continue
        if r["dataSizeName"] not in baselines:
            continue
        
        baseline_us = baselines[r["dataSizeName"]]
        size_bytes = r["dataSize"]
        
        # Analytical prediction for this WFQ weight
        w_c = r["wfqWeights"][0]
        if w_c == 1.0:
            # No WFQ effect predicted even with memory traffic in analytical model
            # because the formula says L = alpha + size/BW (no WFQ reduction)
            # But ns-3 with memory injection should show contention from actual packets
            analytical_us = baseline_us
        else:
            # The analytical formula: L = alpha + transfer/w_c
            # where alpha = baseline - transfer
            transfer_us = (size_bytes * 8) / (bw_agg_gbps * 1e9) * 1e6
            alpha_us = baseline_us - transfer_us
            analytical_us = alpha_us + transfer_us / w_c
        
        actual_us = r["simTimeUs"]
        error_pct = abs(analytical_us - actual_us) / actual_us * 100
        
        val = {
            "experiment": "exp3_validation",
            "type": "validation",
            "dataSizeName": r["dataSizeName"],
            "wfqConfig": r["wfqConfig"],
            "wfqWeights": r["wfqWeights"],
            "memTrafficConfig": r["memTrafficConfig"],
            "ns3LatencyUs": round(actual_us, 1),
            "analyticalLatencyUs": round(analytical_us, 1),
            "errorPct": round(error_pct, 1),
            "baselineUs": round(baseline_us, 1),
        }
        validation_results.append(val)
        
        print(f"  {r['dataSizeName']:5s} {r['wfqConfig']:5s} {r['memTrafficConfig']:6s}: "
              f"ns3={actual_us:.0f} analytical={analytical_us:.0f} err={error_pct:.1f}%")
    
    return validation_results


def main():
    print("=" * 70)
    print("EXP-3 FIX: ns-3 Validation of WFQ Contention Model")
    print("=" * 70)
    
    # Part 1: Run 8-GPU ns-3 experiments
    print("\n--- Part 1: 8-GPU ns-3 WFQ Experiments ---")
    ns3_results = run_8gpu_experiments()
    
    # Part 2: Validate analytical formula
    print("\n--- Part 2: Analytical Formula Validation ---")
    validation_results = validate_analytical(ns3_results)
    
    # Part 3: Compute 72-GPU analytical extrapolation
    print("\n--- Part 3: 72-GPU Analytical Extrapolation ---")
    analytical_72 = compute_72gpu_analytical(ns3_results)
    
    # Combine all results
    all_results = ns3_results + validation_results + analytical_72
    
    # Save
    results_file = os.path.join(RESULTS_DIR, "exp3_results.json")
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {len(all_results)} results to {results_file}")
    
    # Summary
    ns3_count = sum(1 for r in all_results if r["type"] == "ns3_simulation")
    val_count = sum(1 for r in all_results if r["type"] == "validation")
    ana_count = sum(1 for r in all_results if r["type"] == "analytical_72gpu")
    print(f"  ns3_simulation: {ns3_count}")
    print(f"  validation:     {val_count}")
    print(f"  analytical_72gpu: {ana_count}")


if __name__ == "__main__":
    main()
