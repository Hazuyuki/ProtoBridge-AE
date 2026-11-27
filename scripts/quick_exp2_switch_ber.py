#!/usr/bin/env python3
"""Quick Exp-2 re-run: 72-GPU NVL72 AllReduce with switch BER+FEC.
Only key configurations, single seed."""
import subprocess, sys, json, os

NS3 = "/share_data/zhuyu/ns-3.47"
RESULTS = os.path.join(NS3, "configs/results/motivation_72gpu/exp2_switch_ber.json")

BASE_ARGS = (
    "--numGpus=72 --topology=nvl72 --collective=allreduce "
    "--algorithm=hierarchical --dataSize=1048576 --bandwidth=400 "
    "--linkDataRate=400 --latency=100 --linksPerGpu=18 "
    "--nvl72SwitchPlanes=18 --nvl72GpusPerGroup=12 "
    "--startupLL=65000 --startupLL128=67000 --startupSIMPLE=95000 "
    "--llThreshold=8192 --ll128Threshold=262144 "
    "--vcCredits=104857600 --intraNodeAlgorithm=fullmesh --RngRun=1"
)

configs = [
    ("no-fec", "--fecEnabled=0 --llrEnabled=0 --ber=0"),
    ("fec-gbn-ber0", "--fecEnabled=1 --fecN=544 --fecK=514 --fecT=15 --fecEncodeLatency=50 --fecDecodeLatency=80 --llrEnabled=1 --llrMode=gobackn --llrRetryLimit=3 --llrBufferSize=1000 --ber=0"),
]

for ber_exp in ["1e-9", "1e-8", "1e-7", "1e-6", "1e-4", "2e-3"]:
    configs.append(("fec-gbn-ber" + ber_exp,
        f"--fecEnabled=1 --fecN=544 --fecK=514 --fecT=15 --fecEncodeLatency=50 --fecDecodeLatency=80 --llrEnabled=1 --llrMode=gobackn --llrRetryLimit=3 --llrBufferSize=1000 --ber={ber_exp}"))
    configs.append(("fec-sack-ber" + ber_exp,
        f"--fecEnabled=1 --fecN=544 --fecK=514 --fecT=15 --fecEncodeLatency=50 --fecDecodeLatency=80 --llrEnabled=1 --llrMode=sack --llrRetryLimit=3 --llrBufferSize=1000 --ber={ber_exp}"))
    configs.append(("retry-only-ber" + ber_exp,
        f"--fecEnabled=0 --llrEnabled=1 --llrMode=gobackn --llrRetryLimit=3 --llrBufferSize=1000 --ber={ber_exp}"))

results = []
for name, extra_args in configs:
    cmd = f"{NS3}/ns3 run 'gpu-cluster-sim {BASE_ARGS} {extra_args}'"
    print(f"Running {name}...", end=" ", flush=True)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
        output = r.stdout
        # Parse result
        status = "unknown"
        sim_time = None
        for line in output.split('\n'):
            if line.startswith('status='):
                status = line.split('=')[1].strip()
            elif line.startswith('simTimeUs='):
                sim_time = float(line.split('=')[1].strip())

        if status == "incomplete":
            sim_time = None  # stall

        # Extract ber from args
        ber_val = 0.0
        for arg in extra_args.split():
            if arg.startswith('--ber='):
                ber_val = float(arg.split('=')[1])

        result = {
            "name": name,
            "ber": ber_val,
            "status": status,
            "simTimeUs": sim_time,
        }
        results.append(result)
        if sim_time:
            print(f"{sim_time:.1f}us ({status})")
        else:
            print(f"STALL ({status})")
    except subprocess.TimeoutExpired:
        results.append({"name": name, "ber": ber_val, "status": "timeout", "simTimeUs": None})
        print("TIMEOUT")

# Save results
os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
with open(RESULTS, 'w') as f:
    json.dump(results, f, indent=2)

# Print summary table
print("\n=== Exp-2 Summary: 72-GPU NVL72 1MB AllReduce (switch BER+FEC) ===")
print(f"{'Config':<20} {'BER=0':<10} {'1e-9':<10} {'1e-8':<10} {'1e-7':<10} {'1e-6':<10} {'1e-4':<10} {'2e-3':<10}")

def fmt(r):
    if r and r.get('simTimeUs'):
        return f"{r['simTimeUs']:.0f}"
    return "stall"

for config_type in ["no-fec", "fec-gbn", "fec-sack", "retry-only"]:
    row = []
    if config_type == "no-fec":
        r = [x for x in results if x['name'] == 'no-fec']
        row.append(fmt(r[0]) if r else "?")
        row.extend(["stall"] * 6)
    else:
        ber0_name = config_type + "-ber0"
        r0 = [x for x in results if x['name'] == ber0_name]
        row.append(fmt(r0[0]) if r0 else "?")
        for ber_exp in ["1e-9", "1e-8", "1e-7", "1e-6", "1e-4", "2e-3"]:
            r = [x for x in results if x['name'] == f"{config_type}-ber{ber_exp}"]
            row.append(fmt(r[0]) if r else "?")
    print(f"{config_type:<20} " + " ".join(f"{v:<10}" for v in row))