#!/usr/bin/env python3
"""Generate updated 16-GPU calibration figures with protocol-aware per-step delay."""

import subprocess, json, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NS3 = "./ns3"
SIZES = [1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216,
         67108864, 268435456, 1073741824]

BASE_ARGS = (
    "--numGpus=16 --numNodes=2 --gpusPerNode=8 "
    "--intraNodeTopology=fullmesh --intraNodeAlgorithm=fullmesh "
    "--bandwidth=302 --latency=500 --fabricType=NVLink "
    "--startupLL=5000 --startupLL128=5000 --startupSIMPLE=10000 "
    "--startupPerGpuNs=750 --llThreshold=8192 --ll128Threshold=131072 "
    "--interNodeFabricType=RoCE --interNodeStartup=0 "
    "--vcCredits=104857600"
)

def format_size(sz):
    if sz >= 1073741824: return "1GB"
    if sz >= 1048576: return f"{sz/1048576:.0f}MB"
    if sz >= 1024: return f"{sz/1024:.0f}KB"
    return f"{sz}B"

def run_sim(dataSize, extra_args):
    cmd = f"{NS3} run 'gpu-cluster-sim {BASE_ARGS} {extra_args} --dataSize={dataSize}'"
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    m = re.search(r"simTimeUs=([\d.]+)", r.stdout)
    return float(m.group(1)) if m else None

def run_sims(extra_args):
    results = {}
    for sz in SIZES:
        t = run_sim(sz, extra_args)
        if t is not None:
            results[sz] = t
    return results

def load_ref(filename):
    with open(filename) as f:
        d = json.load(f)
    return {r["dataSize"]: r["realTimeUs"] for r in d["results"]}

def plot_comparison(refs, sims_dict, title, filename, skip_small=False):
    sizes = sorted(refs.keys())
    if skip_small:
        sizes = [sz for sz in sizes if sz >= 65536]

    ref_vals = [refs[sz] for sz in sizes]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

    # Top: log-log time comparison
    labels = list(sims_dict.keys())
    colors = plt.cm.tab10(np.linspace(0, 0.6, len(labels)))

    ax1.loglog(sizes, ref_vals, 'k-o', linewidth=2, markersize=6, label='Reference', zorder=5)
    for i, (label, sims) in enumerate(sims_dict.items()):
        sim_vals = [sims.get(sz, None) for sz in sizes]
        valid_sizes = [sz for sz, v in zip(sizes, sim_vals) if v is not None]
        valid_vals = [v for v in sim_vals if v is not None]
        ax1.loglog(valid_sizes, valid_vals, '-o', color=colors[i], linewidth=1.5,
                   markersize=5, label=label, zorder=4-i)

    ax1.set_xlabel("Data Size (bytes)")
    ax1.set_ylabel("Time (µs)")
    ax1.set_title(title)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Bottom: error percentage
    for i, (label, sims) in enumerate(sims_dict.items()):
        errs = []
        err_sizes = []
        for sz in sizes:
            if sz in sims and sz in refs:
                err = (sims[sz] - refs[sz]) / refs[sz] * 100
                errs.append(err)
                err_sizes.append(sz)
        ax2.semilogx(err_sizes, errs, '-o', color=colors[i], linewidth=1.5,
                     markersize=5, label=label)

    ax2.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax2.axhline(y=10, color='gray', linestyle=':', alpha=0.3)
    ax2.axhline(y=-10, color='gray', linestyle=':', alpha=0.3)
    ax2.set_xlabel("Data Size (bytes)")
    ax2.set_ylabel("Error (%)")
    ax2.set_title("Error vs Reference")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved {filename}")

def main():
    # Load reference data
    ar_refs = load_ref("src/gpu-cluster/configs/results/c550-hierarchical-allreduce-16gpu-results.json")
    ag_refs = load_ref("src/gpu-cluster/configs/results/c550-hierarchical-allgather-16gpu-results.json")
    rs_refs = load_ref("src/gpu-cluster/configs/results/c550-hierarchical-reducescatter-16gpu-results.json")

    # AllReduce configs
    ar_baseline = run_sims("--interNodeBandwidth=80 --interNodeLatency=30000 "
                           "--localComputeDelay=10000 --interNodeComputeDelay=20000 "
                           "--collective=allreduce --algorithm=hierarchical")

    ar_perstep = run_sims("--interNodeBandwidth=120 --interNodeLatency=30000 "
                          "--localComputeDelay=10000 --interNodeComputeDelay=20000 "
                          "--fullmeshPerStepLL=0 --fullmeshPerStepLL128=0 --fullmeshPerStepSIMPLE=5000 "
                          "--collective=allreduce --algorithm=hierarchical")

    ar_perstep_10k = run_sims("--interNodeBandwidth=120 --interNodeLatency=30000 "
                               "--localComputeDelay=10000 --interNodeComputeDelay=20000 "
                               "--fullmeshPerStepLL=0 --fullmeshPerStepLL128=0 --fullmeshPerStepSIMPLE=10000 "
                               "--collective=allreduce --algorithm=hierarchical")

    # AllReduce figure
    sims_dict = {
        "Baseline (interBW=80)": ar_baseline,
        "Per-step SIMPLE=5µs (interBW=120)": ar_perstep,
        "Per-step SIMPLE=10µs (interBW=120)": ar_perstep_10k,
    }
    plot_comparison(ar_refs, sims_dict, "C550 16-GPU Hierarchical AllReduce Calibration",
                    "doc/c550-16gpu-allreduce-calibration.png", skip_small=True)

    # AllGather (no per-step delay)
    ag_sims = run_sims("--interNodeBandwidth=400 --interNodeLatency=60000 "
                       "--collective=allgather --algorithm=hierarchical")
    plot_comparison(ag_refs, {"interBW=400 lat=60µs": ag_sims},
                    "C550 16-GPU Hierarchical AllGather Calibration",
                    "doc/c550-16gpu-allgather-calibration.png", skip_small=True)

    # ReduceScatter (no per-step delay)
    rs_sims = run_sims("--interNodeBandwidth=60 --interNodeLatency=40000 "
                       "--localComputeDelay=10000 --interNodeComputeDelay=25000 "
                       "--collective=reducescatter --algorithm=hierarchical")
    plot_comparison(rs_refs, {"interBW=60 lat=40µs": rs_sims},
                    "C550 16-GPU Hierarchical ReduceScatter Calibration",
                    "doc/c550-16gpu-reducescatter-calibration.png", skip_small=True)

    # Combined figure
    combined_sims = {}
    combined_sims["AllReduce (per-step 5µs)"] = ar_perstep
    combined_sims["AllGather"] = ag_sims
    combined_sims["ReduceScatter"] = rs_sims

    # Normalize all to same sizes for combined plot
    common_sizes = sorted(set(ar_refs.keys()) & set(ag_refs.keys()) & set(rs_refs.keys()))
    common_sizes = [sz for sz in common_sizes if sz >= 65536]

    combined_refs = {}
    for sz in common_sizes:
        combined_refs[sz] = {}
        combined_refs[sz]["AllReduce"] = ar_refs[sz]
        combined_refs[sz]["AllGather"] = ag_refs[sz]
        combined_refs[sz]["ReduceScatter"] = rs_refs[sz]

    fig, axes = plt.subplots(3, 1, figsize=(12, 14))
    colors_collective = {'AllReduce': 'blue', 'AllGather': 'green', 'ReduceScatter': 'red'}

    for ax, (coll_name, sims) in zip(axes, combined_sims.items()):
        coll_refs = ar_refs if coll_name.startswith("AllReduce") else ag_refs if coll_name.startswith("AllGather") else rs_refs
        sizes = sorted(coll_refs.keys())
        sizes = [sz for sz in sizes if sz >= 65536]

        ref_vals = [coll_refs[sz] for sz in sizes]
        sim_vals = [sims.get(sz, coll_refs[sz]*1.5) for sz in sizes]
        errs = [(sims.get(sz, 0) - coll_refs[sz]) / coll_refs[sz] * 100
                if sz in sims else 0 for sz in sizes]

        ax.semilogx(sizes, errs, '-o', color=colors_collective.get(coll_name.split()[0], 'blue'),
                    linewidth=1.5, markersize=5, label=coll_name)
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        ax.axhline(y=10, color='gray', linestyle=':', alpha=0.3)
        ax.axhline(y=-10, color='gray', linestyle=':', alpha=0.3)
        ax.set_ylabel("Error (%)")
        ax.set_title(f"{coll_name} Error vs Reference")
        ax.legend()
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Data Size (bytes)")
    plt.suptitle("C550 16-GPU Hierarchical Calibration (Protocol-Aware Per-Step Delay)")
    plt.tight_layout()
    plt.savefig("doc/c550-16gpu-combined-calibration.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved doc/c550-16gpu-combined-calibration.png")

if __name__ == "__main__":
    main()