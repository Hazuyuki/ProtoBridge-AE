#!/usr/bin/env python3
"""Calibrate ring numLanes=18 bandwidth to match H200 hardware.

H200 ring AllReduce 8-GPU observed:
  4MB: 46.87us (Simple), 64MB: 366.31us, 256MB: 1347.65us, 1GB: 5221.96us

With numLanes=18: effective_edge_BW = 18 * bandwidth/2 = 9*bandwidth Gbps
Target: ~172 GB/s effective edge BW => bandwidth ~153 Gbps
"""
import subprocess, json, re, sys, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

NS3_BIN = "/share_data/zhuyu/ns-3.47/build/scratch/ns3.47-gpu-cluster-sim"
OUT_DIR = Path("/share_data/zhuyu/ns-3.47/doc/h200-figures/ring_numlanes18_calib")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# H200 reference (ring allreduce 8gpu, auto protocol)
REF = {
    4096: 15.91,
    65536: 33.57,
    1048576: 37.24,
    4194304: 46.87,
    16777216: 128.61,
    67108864: 366.31,
    268435456: 1347.65,
    1073741824: 5221.96,
}

BANDWIDTHS = [130, 140, 150, 153, 160, 170]
SIZES = [4096, 65536, 1048576, 4194304, 16777216, 67108864, 268435456, 1073741824]
SEEDS = [1, 2, 3]


def startup_for_size(sz):
    if sz < 8192:
        return 15000
    elif sz < 2097152:
        return 25000
    else:
        return 46000


def run_one(bw, sz, seed):
    startup = startup_for_size(sz)
    cid = f"bw{bw}_s{sz}_r{seed}"
    args = (
        f"--topology=ring --collective=allreduce --algorithm=ring "
        f"--numGpus=8 --dataSize={sz} "
        f"--bandwidth={bw} --latency=400 "
        f"--startupLL={startup} --startupLL128={startup} --startupSIMPLE={startup} "
        f"--llThreshold=8192 --ll128Threshold=2097152 "
        f"--numLanes=18 --vcCredits=128 "
        f"--sprayChunkSize=131072 "
        f"--forceProtocol=1 --fabricType=1 "
        f"--protocolModel=ns3::NcclProtocolModel "
        f"--RngRun={seed}"
    )
    log_path = OUT_DIR / f"{cid}.log"
    try:
        with open(log_path, "w") as logf:
            result = subprocess.run(
                f"{NS3_BIN} {args}",
                shell=True, timeout=300, stdout=logf, stderr=subprocess.STDOUT
            )
        # Parse sim time
        with open(log_path) as f:
            content = f.read()
        m = re.search(r"simTimeUs=([\d.]+)", content)
        if m:
            return (bw, sz, seed, float(m.group(1)), None)
        return (bw, sz, seed, None, "no simTimeUs in log")
    except subprocess.TimeoutExpired:
        return (bw, sz, seed, None, "timeout")
    except Exception as e:
        return (bw, sz, seed, None, str(e))


def main():
    tasks = []
    for bw in BANDWIDTHS:
        for sz in SIZES:
            for seed in SEEDS:
                tasks.append((bw, sz, seed))

    results = {}
    errors = []
    with ThreadPoolExecutor(max_workers=48) as pool:
        futures = {pool.submit(run_one, *t): t for t in tasks}
        for i, fut in enumerate(as_completed(futures)):
            bw, sz, seed, val, err = fut.result()
            if err:
                errors.append((bw, sz, seed, err))
            else:
                results.setdefault((bw, sz), []).append(val)
            if (i+1) % 50 == 0:
                print(f"  {i+1}/{len(tasks)} done")

    print(f"\nCompleted: {sum(len(v) for v in results.values())}, errors: {len(errors)}")
    if errors:
        for e in errors[:5]:
            print(f"  ERR: {e}")

    # Compute MAPE per bandwidth
    print("\n=== Calibration Results (numLanes=18) ===")
    print(f"{'BW':>5} | {'MAPE%':>7} | per-size errors")
    best_bw, best_mape = None, float('inf')
    for bw in BANDWIDTHS:
        errs = []
        per_size = {}
        for sz in SIZES:
            if (bw, sz) not in results or not results[(bw, sz)]:
                continue
            pred = sum(results[(bw, sz)]) / len(results[(bw, sz)])
            obs = REF[sz]
            err = abs(pred - obs) / obs * 100
            errs.append(err)
            per_size[sz] = (pred, obs, err)
        if not errs:
            continue
        mape = sum(errs) / len(errs)
        if mape < best_mape:
            best_bw, best_mape = bw, mape
        size_str = " ".join(f"{sz//1048576 if sz>=1048576 else sz//1024}{'MB' if sz>=1048576 else 'KB'}:{per_size[sz][2]:.1f}%" for sz in sorted(SIZES) if sz in per_size)
        print(f"{bw:>5} | {mape:>7.1f} | {size_str}")

    print(f"\nBest: bandwidth={best_bw} Gbps, MAPE={best_mape:.1f}%")

    # Save summary
    summary = {"best_bw": best_bw, "best_mape": best_mape, "numLanes": 18, "results": {}}
    for bw in BANDWIDTHS:
        summary["results"][str(bw)] = {}
        for sz in SIZES:
            if (bw, sz) in results and results[(bw, sz)]:
                pred = sum(results[(bw, sz)]) / len(results[(bw, sz)])
                summary["results"][str(bw)][str(sz)] = {
                    "pred_us": pred, "obs_us": REF[sz],
                    "err_pct": abs(pred - REF[sz]) / REF[sz] * 100
                }
    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {OUT_DIR}/summary.json")


if __name__ == "__main__":
    main()
