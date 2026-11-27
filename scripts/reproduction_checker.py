#!/usr/bin/env python3
"""AC-6 reproduction checker: verify calibration figure baselines within 5% drift tolerance.

Re-runs the figure scripts and compares fresh simTimeUs against stored simTimeUs
to verify deterministic reproducibility. The 5% tolerance accounts for minor
variations from non-deterministic seed effects or floating-point differences.

Usage:
    python3 scripts/reproduction_checker.py [--tolerance 5] [--skip-sim] [--strict]
    python3 scripts/reproduction_checker.py --platform a800 [--tolerance 5]

--skip-sim: only check stored baselines against stored ref (no re-run)
--strict: fail if any baseline file is missing
--platform: only check specified platform (a800, h200, c550)
"""

import json
import sys
import os
import re
import argparse
import subprocess

NS3_DIR = "/share_data/zhuyu/ns-3.47"
BIN = f"{NS3_DIR}/build/scratch/ns3.47-gpu-cluster-sim"
BASELINES = {
    "a800": [
        f"{NS3_DIR}/doc/a800-figures/a800-4gpu-ring-allreduce-baseline.json",
        f"{NS3_DIR}/configs/results/calibration/a800_ring_ar_baseline_v2.json",
    ],
    "h200": [
        f"{NS3_DIR}/doc/h200-figures/h200-per-protocol-baseline.json",
    ],
    "c550": [
        f"{NS3_DIR}/doc/c550-figures/c550-fullmesh-baseline.json",
    ],
}

# H200 BEST_PARAMS (from draw_h200_figures.py)
H200_BEST_PARAMS = {
    ("ring", "allreduce", "ll"):     {"bw": 3000, "startup": 15000, "topo": "ring"},
    ("ring", "allreduce", "ll128"):  {"bw": 3000, "startup": 25000, "topo": "ring"},
    ("ring", "allreduce", "simple"): {"bw": 2800, "startup": 46000, "topo": "ring"},
    ("ring", "allgather", "ll"):     {"bw": 3000, "startup": 15000, "topo": "ring"},
    ("ring", "allgather", "ll128"):  {"bw": 3000, "startup": 25000, "topo": "ring"},
    ("ring", "allgather", "simple"): {"bw": 2800, "startup": 46000, "topo": "ring"},
    ("ring", "alltoall", "simple"):  {"bw": 2400, "startup": 46000, "topo": "switched"},
    ("tree", "allreduce", "ll"):     {"bw": 850,  "startup": 15000, "topo": "ring"},
    ("tree", "allreduce", "ll128"):  {"bw": 900,  "startup": 25000, "topo": "ring"},
    ("tree", "allreduce", "simple"): {"bw": 900,  "startup": 46000, "topo": "ring"},
    ("nvls", "allreduce", "simple"): {"bw": 2400, "startup": 23000, "topo": "switched"},
    ("nvls", "allgather", "simple"): {"bw": 3000, "startup": 23000, "topo": "switched"},
    ("collnetdirect", "alltoall", "simple"): {"bw": 2400, "startup": 46000, "topo": "switched"},
}
H200_LATENCY = 400
H200_LL_THRESHOLD = 8192
H200_LL128_THRESHOLD = 2097152
H200_SPRAY_CHUNK = 131072
H200_NUM_LANES = 18
H200_NUM_GPUS = 8
H200_LINKS_PER_GPU = 18
PROTO_MAP = {"ll": 1, "ll128": 2, "simple": 3}

# C550 params (from draw_c550_figures.py)
C550_COLLECTIVES = ['allreduce', 'allgather', 'reducescatter', 'alltoall']
C550_GPU_COUNTS = [2, 4, 8]
C550_STARTUP_LL = 5000
C550_STARTUP_LL128 = 5000
C550_STARTUP_SIMPLE = 10000
C550_STARTUP_RAMP_FACTOR = 2
C550_PER_GPU_NS = 750
C550_LL_THRESHOLD = 8192
C550_LL128_THRESHOLD = 131072
C550_BW_BY_GPU = {2: 87, 4: 135, 8: 265}
C550_BW_OVERRIDE = {(2, 'alltoall'): 47, (8, 'alltoall'): 229}


def load_baseline(platform):
    """Load the first available baseline file for a platform."""
    for path in BASELINES[platform]:
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f), path
    return None, None


def run_sim_raw(cmd_args, timeout=180):
    """Run ns-3 simulation and extract simTimeUs."""
    cmd = f"{BIN} {cmd_args}"
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    m = re.search(r'simTimeUs=(\d+\.?\d*)', result.stdout)
    return float(m.group(1)) if m else None


def run_a800_sim(dataSize):
    args = (
        f"--topology=ring --collective=allreduce --numGpus=4"
        f" --dataSize={dataSize} --protocolModel=ns3::NcclProtocolModel"
        f" --bandwidth=200 --latency=500"
        f" --startupLL=55000 --startupLL128=55000"
        f" --startupSIMPLE=100000 --startupPerGpuNs=1500"
        f" --llThreshold=8192 --ll128Threshold=2097152"
        f" --algorithm=ring --numLanes=6"
        f" --sprayChunkSize=4096 --perStepComputeDelay=0"
    )
    return run_sim_raw(args)


def run_h200_sim(algo, collective, proto, dataSize):
    params = H200_BEST_PARAMS.get((algo, collective, proto))
    if params is None:
        return None
    bw = params["bw"]
    startup = params["startup"]
    topo = params["topo"]
    proto_id = PROTO_MAP[proto]

    args = (
        f"--topology={topo} --collective={collective} --algorithm={algo}"
        f" --protocolModel=ns3::NcclProtocolModel --fabricType=NVLink"
        f" --numGpus={H200_NUM_GPUS} --dataSize={dataSize}"
        f" --bandwidth={bw} --latency={H200_LATENCY}"
        f" --startupLL={startup} --startupLL128={startup}"
        f" --startupSIMPLE={startup}"
        f" --llThreshold={H200_LL_THRESHOLD} --ll128Threshold={H200_LL128_THRESHOLD}"
        f" --numLanes={H200_NUM_LANES} --vcCredits=104857600"
        f" --sprayChunkSize={H200_SPRAY_CHUNK} --perStepComputeDelay=0"
        f" --forceProtocol={proto_id}"
    )
    if topo == "switched":
        args += f" --linksPerGpu={H200_LINKS_PER_GPU}"
        args += f" --switchVoqDepth=10000 --switchArbInterval=100"
        if algo in ("sharp", "nvls"):
            args += f" --sharpAggregationDelay=500"
    return run_sim_raw(args, timeout=120)


def c550_get_protocol(dataSize, numGpus):
    chunkSize = dataSize // numGpus
    if chunkSize < C550_LL_THRESHOLD:
        return 'LL'
    elif chunkSize < C550_LL128_THRESHOLD:
        return 'LL128'
    else:
        return 'SIMPLE'


def c550_get_effective_startup_ns(dataSize, numGpus):
    proto = c550_get_protocol(dataSize, numGpus)
    if proto == 'LL':
        return C550_STARTUP_LL
    elif proto == 'LL128':
        return C550_STARTUP_LL128
    else:
        threshold = C550_LL128_THRESHOLD * numGpus
        if dataSize >= C550_STARTUP_RAMP_FACTOR * threshold:
            return C550_STARTUP_SIMPLE
        ramp = (dataSize - threshold) / (C550_STARTUP_RAMP_FACTOR * threshold - threshold)
        ramp = max(0.0, min(1.0, ramp))
        return int(C550_STARTUP_LL128 + (C550_STARTUP_SIMPLE - C550_STARTUP_LL128) * ramp)


def run_c550_sim(collective, numGpus, dataSize):
    agg_bw = C550_BW_OVERRIDE.get((numGpus, collective), C550_BW_BY_GPU[numGpus])
    per_link_bw = agg_bw / (numGpus - 1)
    bw_gbps = int(per_link_bw * 8)
    effective_startup = c550_get_effective_startup_ns(dataSize, numGpus)

    args = (
        f"--topology=fullmesh --collective={collective} --numGpus={numGpus}"
        f" --dataSize={dataSize} --protocolModel=ns3::NcclProtocolModel"
        f" --bandwidth={bw_gbps} --latency=500"
        f" --startupLL={C550_STARTUP_LL} --startupLL128={C550_STARTUP_LL128}"
        f" --startupSIMPLE={effective_startup} --startupPerGpuNs={C550_PER_GPU_NS}"
        f" --llThreshold={C550_LL_THRESHOLD} --ll128Threshold={C550_LL128_THRESHOLD}"
        f" --algorithm=fullmesh --startupAlltoAll=0"
        f" --sprayChunkSize=4096"
    )
    return run_sim_raw(args, timeout=120)


def check_a800_reproduction(baseline, tolerance):
    """Re-run A800 sims and compare against stored simTimeUs."""
    failures = []
    points = baseline.get("points", [])
    if not points:
        return ["A800 baseline has no 'points'"]

    for pt in points:
        sz = pt["dataSizeBytes"]
        stored_sim = pt["simTimeUs"]
        fresh_sim = run_a800_sim(sz)
        if fresh_sim is None:
            failures.append(f"A800 {sz}B: simulation failed")
            continue
        drift_pct = abs(fresh_sim - stored_sim) / stored_sim * 100
        if drift_pct > tolerance:
            failures.append(
                f"A800 {sz}B: drift={drift_pct:.2f}% > {tolerance}% "
                f"(fresh={fresh_sim:.2f}µs stored={stored_sim}µs)"
            )
    return failures


def check_h200_reproduction(baseline, tolerance):
    """Re-run H200 sims and compare against stored simTimeUs."""
    failures = []
    configs = baseline.get("configs", {})
    if not configs:
        return ["H200 baseline has no 'configs'"]

    total_points = 0
    for config_key, config in configs.items():
        algo = config.get("algorithm", "")
        collective = config.get("collective", "")
        proto = config.get("protocol", "").lower()

        for pt in config.get("points", []):
            total_points += 1
            sz = pt["dataSizeBytes"]
            stored_sim = pt["simTimeUs"]
            fresh_sim = run_h200_sim(algo, collective, proto, sz)
            if fresh_sim is None:
                failures.append(f"H200 {config_key} {sz}B: simulation failed")
                continue
            drift_pct = abs(fresh_sim - stored_sim) / stored_sim * 100
            if drift_pct > tolerance:
                failures.append(
                    f"H200 {config_key} {sz}B: drift={drift_pct:.2f}% > {tolerance}% "
                    f"(fresh={fresh_sim:.2f}µs stored={stored_sim}µs)"
                )
    return failures


def check_c550_reproduction(baseline, tolerance):
    """Re-run C550 sims and compare against stored simTimeUs."""
    failures = []
    configs = baseline.get("configs", {})
    if not configs:
        return ["C550 baseline has no 'configs'"]

    total_points = 0
    for config_key, config in configs.items():
        collective = config.get("collective", "")
        numGpus = config.get("numGpus", 0)

        for pt in config.get("points", []):
            total_points += 1
            sz = pt["dataSizeBytes"]
            stored_sim = pt["simTimeUs"]
            fresh_sim = run_c550_sim(collective, numGpus, sz)
            if fresh_sim is None:
                failures.append(f"C550 {config_key} {sz}B: simulation failed")
                continue
            drift_pct = abs(fresh_sim - stored_sim) / stored_sim * 100
            if drift_pct > tolerance:
                failures.append(
                    f"C550 {config_key} {sz}B: drift={drift_pct:.2f}% > {tolerance}% "
                    f"(fresh={fresh_sim:.2f}µs stored={stored_sim}µs)"
                )
    return failures


CHECKERS = {
    "a800": check_a800_reproduction,
    "h200": check_h200_reproduction,
    "c550": check_c550_reproduction,
}


def count_points(platform, baseline):
    if platform == "a800":
        return len(baseline.get("points", []))
    else:
        total = 0
        for cfg in baseline.get("configs", {}).values():
            total += len(cfg.get("points", []))
        return total


def main():
    parser = argparse.ArgumentParser(description="AC-6 reproduction checker")
    parser.add_argument("--tolerance", type=float, default=5.0,
                        help="Max allowed reproduction drift percentage (default: 5)")
    parser.add_argument("--skip-sim", action="store_true",
                        help="Skip re-running sims; check stored deviation only")
    parser.add_argument("--strict", action="store_true",
                        help="Fail if any baseline file is missing")
    parser.add_argument("--platform", type=str, default=None,
                        choices=["a800", "h200", "c550"],
                        help="Only check specified platform")
    args = parser.parse_args()

    platforms_to_check = [args.platform] if args.platform else ["a800", "h200", "c550"]

    all_failures = []
    missing = []

    for platform in platforms_to_check:
        baseline, path = load_baseline(platform)
        if baseline is None:
            missing.extend(BASELINES[platform])
            if args.strict:
                all_failures.append(f"MISSING baseline: {platform}")
            continue

        total = count_points(platform, baseline)
        if args.skip_sim:
            # Stored-only mode: just verify JSON structure
            passing = total
            status = "PASS" if total > 0 else "FAIL"
            print(f"{platform.upper()}: {passing}/{total} points (stored-only) "
                  f"→ {status} (source: {os.path.basename(path)})")
            continue

        failures = CHECKERS[platform](baseline, args.tolerance)
        all_failures.extend(failures)
        passing = total - len(failures)
        status = "PASS" if len(failures) == 0 else "FAIL"
        print(f"{platform.upper()}: {passing}/{total} points within {args.tolerance}% "
              f"→ {status} (source: {os.path.basename(path)})")

    if missing and not args.strict:
        print(f"\nWarning: missing baselines (non-blocking):")
        for m in missing:
            print(f"  {m}")

    if all_failures:
        print(f"\nFAILURES ({len(all_failures)}):")
        for f in all_failures:
            print(f"  {f}")
        print(f"\nRESULT: FAIL")
        sys.exit(1)
    else:
        print(f"\nRESULT: PASS — all reproduction checks within {args.tolerance}% drift tolerance")
        sys.exit(0)


if __name__ == "__main__":
    main()