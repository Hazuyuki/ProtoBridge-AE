#!/usr/bin/env python3
"""Re-calibrate H200 ns-3 vs real hardware.

Key fix: ring topology with numLanes=3 instead of 18 to limit
pipeline throughput, matching real NCCL ring AR behavior.

Configs:
  Ring AR/AG LL:    ring topo, bw=850, startup=15us, numLanes=3
  Ring AR/AG LL128: ring topo, bw=850, startup=25us, numLanes=3
  Tree AR LL:       switched, bw=850, startup=15us, LDR=80 (existing)
  Tree AR LL128:    switched, bw=850, startup=25us, LDR=100 (existing)
"""

import csv, json, subprocess, re, os, sys

NS3 = "/share_data/zhuyu/ns-3.47"
BIN = f"{NS3}/build/scratch/ns3.47-gpu-cluster-sim"
REF = "/share_data/zhuyu/nccl_scan_data/nccl_scan/summary"
OUT = f"{NS3}/doc/h200-figures/h200-recalibration-results.json"

CALIB_SIZES = [
    1024, 2048, 4096, 8192, 16384, 32768, 65536,
    131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608, 16777216,
    67108864, 268435456, 1073741824
]

def load_real(op, algo, proto):
    fn = f"{REF}/op-{op}_algo-{algo}_proto-{proto}.csv"
    data = {}
    with open(fn) as f:
        reader = csv.DictReader(f)
        for row in reader:
            sz = int(row['size_B'])
            t = float(row['out_time_us'])
            if sz not in data:
                data[sz] = []
            data[sz].append(t)
    return {sz: sum(v)/len(v) for sz, v in data.items()}

def run_sim(topo, collective, algorithm, data_size, bw, startup_ns,
            force_proto, num_lanes=3, link_data_rate=None):
    args = (
        f"--topology={topo} --collective={collective} --algorithm={algorithm} "
        f"--numGpus=8 --dataSize={data_size} "
        f"--bandwidth={bw} --latency=400 "
        f"--startupLL={startup_ns} --startupLL128={startup_ns} --startupSIMPLE={startup_ns} "
        f"--llThreshold=8192 --ll128Threshold=2097152 "
        f"--numLanes={num_lanes} --vcCredits=104857600 "
        f"--sprayChunkSize=131072 "
        f"--forceProtocol={force_proto} --fabricType=1 "
        f"--protocolModel=ns3::NcclProtocolModel"
    )
    if topo == "switched":
        args += f" --linksPerGpu=18 --switchVoqDepth=10000 --switchArbInterval=100"
        if link_data_rate is not None:
            args += f" --linkDataRate={link_data_rate}"

    cmd = f"{BIN} {args}"
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=600)
        m = re.search(r'simTimeUs=(\d+\.?\d*)', r.stdout)
        return float(m.group(1)) if m else None
    except:
        return None

def fmt_size(sz):
    if sz >= 1024**3: return f"{sz/1024**3:.0f}GB"
    elif sz >= 1024**2: return f"{sz/1024**2:.0f}MB"
    elif sz >= 1024: return f"{sz/1024:.0f}KB"
    return f"{sz}B"

# Configs to calibrate
CONFIGS = [
    # (name, topo, collective, algorithm, bw, startup_ns, force_proto, num_lanes, link_data_rate, real_op, real_algo, real_proto)
    ("ring-allreduce-ll",    "ring",     "allreduce", "ring", 850, 15000, 1, 3, None, "all_reduce", "Ring", "LL"),
    ("ring-allreduce-ll128", "ring",     "allreduce", "ring", 850, 25000, 2, 3, None, "all_reduce", "Ring", "LL128"),
    ("ring-allgather-ll",    "ring",     "allgather", "ring", 850, 15000, 1, 3, None, "all_gather", "Ring", "LL"),
    ("ring-allgather-ll128", "ring",     "allgather", "ring", 850, 25000, 2, 3, None, "all_gather", "Ring", "LL128"),
    ("tree-allreduce-ll",    "switched", "allreduce", "tree", 850, 15000, 1, 18, 80,  "all_reduce", "Tree", "LL"),
    ("tree-allreduce-ll128", "switched", "allreduce", "tree", 850, 25000, 2, 18, 100, "all_reduce", "Tree", "LL128"),
]

results = {}

for name, topo, coll, algo, bw, startup, proto, lanes, ldr, real_op, real_algo, real_proto in CONFIGS:
    print(f"\n=== {name} ===")
    real_data = load_real(real_op, real_algo, real_proto)

    points = []
    errors = []
    for sz in CALIB_SIZES:
        sim_t = run_sim(topo, coll, algo, sz, bw, startup, proto, lanes, ldr)
        ref_t = real_data.get(sz, None)

        if sim_t is not None and ref_t is not None:
            err = (sim_t - ref_t) / ref_t * 100
            errors.append(abs(err))
            points.append({
                "dataSizeBytes": sz,
                "simTimeUs": sim_t,
                "refTimeUs": ref_t,
                "deviationPercent": round(err, 2),
            })
            print(f"  {fmt_size(sz):<8} sim={sim_t:>10.1f}us ref={ref_t:>10.1f}us err={err:>7.1f}%")
        else:
            print(f"  {fmt_size(sz):<8} FAILED (sim={sim_t}, ref={ref_t})")

    avg_err = sum(errors) / len(errors) if errors else 999
    max_err = max(errors) if errors else 999

    results[name] = {
        "algorithm": algo,
        "collective": coll,
        "protocol": {1: "LL", 2: "LL128", 3: "SIMPLE"}.get(proto, "?"),
        "topology": topo,
        "bandwidth_gbps": bw,
        "startup_ns": startup,
        "numLanes": lanes,
        "linkDataRate": ldr,
        "avgDeviationPercent": round(avg_err, 2),
        "maxDeviationPercent": round(max_err, 2),
        "num_sizes": len(points),
        "points": points,
    }
    print(f"  AVG |error|: {avg_err:.1f}%  MAX: {max_err:.1f}%")

with open(OUT, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {OUT}")

# Summary comparison
print("\n" + "=" * 70)
print("RECALIBRATION SUMMARY")
print("=" * 70)
print("{:<30} {:>10} {:>10} {:>10}".format("Config", "AvgErr%", "MaxErr%", "Lanes"))
print("-" * 65)
for name, r in results.items():
    print("{:<30} {:>9.1f}% {:>9.1f}% {:>10}".format(
        name, r["avgDeviationPercent"], r["maxDeviationPercent"], r["numLanes"]))
