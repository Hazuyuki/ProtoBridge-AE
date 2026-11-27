#!/usr/bin/env python3
"""Generate C550 16-GPU per-collective calibration comparison figures."""

import subprocess, json, re, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NS3 = "./ns3"
SIZES = [1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216,
         67108864, 268435456, 1073741824]

REF_FILES = {
    "allreduce": "src/gpu-cluster/configs/results/c550-hierarchical-allreduce-16gpu-results.json",
    "allgather": "src/gpu-cluster/configs/results/c550-hierarchical-allgather-16gpu-results.json",
    "reducescatter": "src/gpu-cluster/configs/results/c550-hierarchical-reducescatter-16gpu-results.json",
}

BASE_ARGS = (
    "--numGpus=16 --numNodes=2 --gpusPerNode=8 "
    "--intraNodeTopology=fullmesh --intraNodeAlgorithm=fullmesh "
    "--bandwidth=302 --latency=500 --fabricType=NVLink "
    "--startupLL=5000 --startupLL128=5000 --startupSIMPLE=10000 "
    "--startupPerGpuNs=750 --llThreshold=8192 --ll128Threshold=131072 "
    "--interNodeFabricType=RoCE --interNodeStartup=0 "
    "--vcCredits=104857600"
)

# Best per-collective params from sweep
BEST_PARAMS = {
    "allreduce": {"interBW": 80, "interLat": 30000, "localCD": 10000, "interCD": 20000,
                   "label": "interBW=80Gbps, interLat=30µs, localCD=10µs, interCD=20µs"},
    "allgather": {"interBW": 400, "interLat": 60000, "localCD": 0, "interCD": 0,
                   "label": "interBW=400Gbps, interLat=60µs"},
    "reducescatter": {"interBW": 60, "interLat": 40000, "localCD": 10000, "interCD": 25000,
                       "label": "interBW=60Gbps, interLat=40µs, localCD=10µs, interCD=25µs"},
}

def run_sim(collective, dataSize, interBW, interLat, localCD, interCD):
    cmd = (
        f"{NS3} run 'gpu-cluster-sim {BASE_ARGS} "
        f"--interNodeBandwidth={interBW} --interNodeLatency={interLat} "
        f"--localComputeDelay={localCD} --interNodeComputeDelay={interCD} "
        f"--collective={collective} --algorithm=hierarchical "
        f"--dataSize={dataSize}'"
    )
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    m = re.search(r"simTimeUs=([\d.]+)", r.stdout)
    return float(m.group(1)) if m else None

def load_refs(collective):
    with open(REF_FILES[collective]) as f:
        d = json.load(f)
    return {r["dataSize"]: r["realTimeUs"] for r in d["results"]}

def format_size(sz):
    if sz >= 1073741824: return "1GB"
    if sz >= 1048576: return f"{sz/1048576:.0f}MB"
    if sz >= 1024: return f"{sz/1024:.0f}KB"
    return f"{sz}B"

def generate_figure(collective, refs, params):
    """Generate a calibration figure for one collective."""
    interBW = params["interBW"]
    interLat = params["interLat"]
    localCD = params["localCD"]
    interCD = params["interCD"]

    sim_times = {}
    for sz in SIZES:
        t = run_sim(collective, sz, interBW, interLat, localCD, interCD)
        sim_times[sz] = t
        err = abs(t - refs[sz]) / refs[sz] * 100 if t else None
        print(f"{format_size(sz)}: sim={t:.1f}µs ref={refs[sz]:.1f}µs err={err:.1f}%" if t else f"{format_size(sz)}: FAILED")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={'height_ratios': [2, 1]})

    sizes_str = [format_size(sz) for sz in SIZES]
    ref_vals = [refs[sz] for sz in SIZES]
    sim_vals = [sim_times[sz] for sz in SIZES]
    errs = [abs(sim_times[sz] - refs[sz]) / refs[sz] * 100 for sz in SIZES]

    ax1.loglog(SIZES, ref_vals, 'o-', label='Reference (xccl)', color='blue', linewidth=2)
    ax1.loglog(SIZES, sim_vals, 's--', label='Simulation (ns-3)', color='red', linewidth=2)
    ax1.set_xlabel('Data Size (bytes)')
    ax1.set_ylabel('Time (µs)')
    ax1.set_title(f'C550 16-GPU Hierarchical {collective.title()}: Reference vs Simulation')
    ax1.legend()
    ax1.grid(True, which='both', alpha=0.3)

    for i, sz in enumerate(SIZES):
        ax1.annotate(format_size(sz), (SIZES[i], sim_vals[i]),
                     textcoords="offset points", xytext=(10, 5), fontsize=7)

    ax2.semilogx(SIZES, errs, 's-', color='green', linewidth=2)
    ax2.axhline(y=10, color='orange', linestyle='--', alpha=0.5, label='10% threshold')
    ax2.axhline(y=20, color='red', linestyle='--', alpha=0.5, label='20% threshold')
    ax2.set_xlabel('Data Size (bytes)')
    ax2.set_ylabel('Error (%)')
    ax2.set_title('Error Percentage')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    avg_err = np.mean(errs[3:])  # Skip 1KB-16KB (startup dominated)
    fig.suptitle(f'Avg error (64KB-1GB): {avg_err:.1f}%\n{params["label"]}', fontsize=9)

    plt.tight_layout()
    fname = f'doc/c550-16gpu-{collective}-calibration.png'
    plt.savefig(fname, dpi=150)
    print(f"\nSaved: {fname}")
    plt.close()

def generate_combined_figure(all_refs, all_params):
    """Generate a combined 4-panel figure showing all 3 collectives."""
    fig, axes = plt.subplots(3, 2, figsize=(14, 14))

    for row, collective in enumerate(["allreduce", "allgather", "reducescatter"]):
        refs = all_refs[collective]
        params = all_params[collective]
        interBW = params["interBW"]
        interLat = params["interLat"]
        localCD = params["localCD"]
        interCD = params["interCD"]

        sim_times = {}
        for sz in SIZES:
            t = run_sim(collective, sz, interBW, interLat, localCD, interCD)
            sim_times[sz] = t

        ref_vals = [refs[sz] for sz in SIZES]
        sim_vals = [sim_times[sz] for sz in SIZES]
        errs = [abs(sim_times[sz] - refs[sz]) / refs[sz] * 100 for sz in SIZES]

        # Log-log comparison
        ax1 = axes[row, 0]
        ax1.loglog(SIZES, ref_vals, 'o-', label='Reference', color='blue', linewidth=2)
        ax1.loglog(SIZES, sim_vals, 's--', label='Simulation', color='red', linewidth=2)
        ax1.set_ylabel('Time (µs)')
        ax1.set_title(f'{collective.title()} — {params["label"]}')
        ax1.legend()
        ax1.grid(True, which='both', alpha=0.3)

        # Error
        ax2 = axes[row, 1]
        ax2.semilogx(SIZES, errs, 's-', color='green', linewidth=2)
        ax2.axhline(y=10, color='orange', linestyle='--', alpha=0.5)
        ax2.axhline(y=20, color='red', linestyle='--', alpha=0.5)
        ax2.set_ylabel('Error (%)')
        avg_mid = np.mean(errs[3:])
        ax2.set_title(f'{collective.title()} — Avg error (64KB-1GB): {avg_mid:.1f}%')
        ax2.grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel('Data Size (bytes)')
    axes[-1, 1].set_xlabel('Data Size (bytes)')

    fig.suptitle('C550 16-GPU (2×8) Hierarchical Collective Calibration', fontsize=12)
    plt.tight_layout()
    plt.savefig('doc/c550-16gpu-combined-calibration.png', dpi=150)
    print(f"\nSaved: doc/c550-16gpu-combined-calibration.png")
    plt.close()

def main():
    all_refs = {}
    all_params = BEST_PARAMS

    for collective in ["allreduce", "allgather", "reducescatter"]:
        refs = load_refs(collective)
        all_refs[collective] = refs
        print(f"\n=== {collective} ===")
        generate_figure(collective, refs, all_params[collective])

    print("\n=== Combined figure ===")
    generate_combined_figure(all_refs, all_params)

if __name__ == "__main__":
    main()