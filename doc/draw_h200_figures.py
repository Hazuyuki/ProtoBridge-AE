#!/usr/bin/env python3
"""Generate H200 per-protocol calibration figures using best-known params.
Plot an AE details table or run the live per-protocol calibration.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
import csv
import json
import subprocess
import re
from pathlib import Path

NS3_DIR = Path(__file__).resolve().parents[1]
REF_DIR = NS3_DIR / "src/gpu-cluster/configs/reference"

CALIB_SIZES = [
    1024, 2048, 4096, 8192, 16384, 32768, 65536,
    131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608, 16777216,
    67108864, 268435456, 1073741824
]

PROTO_MAP = {"ll": 1, "ll128": 2, "simple": 3}
NUM_GPUS = 8

# Best calibrated params per (algo, collective, proto)
# topology: ring→ring; tree→switched (with linkDataRate=80 for NVSwitch egress
# serialization to model per-step output contention); nvls/collnet→switched
BEST_PARAMS = {
    ("ring", "allreduce", "ll"):     {"bw": 3000, "startup": 15000, "topo": "ring"},
    ("ring", "allreduce", "ll128"):  {"bw": 3000, "startup": 25000, "topo": "ring"},
    ("ring", "allreduce", "simple"): {"bw": 2800, "startup": 46000, "topo": "ring"},
    ("ring", "allgather", "ll"):     {"bw": 3000, "startup": 15000, "topo": "ring"},
    ("ring", "allgather", "ll128"):  {"bw": 3000, "startup": 25000, "topo": "ring"},
    ("ring", "allgather", "simple"): {"bw": 2800, "startup": 46000, "topo": "ring"},
    ("ring", "alltoall", "simple"):  {"bw": 2400, "startup": 46000, "topo": "switched"},
    ("tree", "allreduce", "ll"):     {"bw": 850,  "startup": 15000, "topo": "switched", "linkDataRate": 80},
    ("tree", "allreduce", "ll128"):  {"bw": 850,  "startup": 25000, "topo": "switched", "linkDataRate": 100},
    ("tree", "allreduce", "simple"): {"bw": 850,  "startup": 46000, "topo": "switched", "linkDataRate": 50},
    ("nvls", "allreduce", "simple"): {"bw": 2400, "startup": 23000, "topo": "switched"},
    ("nvls", "allgather", "simple"): {"bw": 3000, "startup": 23000, "topo": "switched"},
    ("collnetdirect", "alltoall", "simple"): {"bw": 2400, "startup": 46000, "topo": "switched"},
}

# Shared hardware params
LATENCY_NS = 400
LL_THRESHOLD = 8192
LL128_THRESHOLD = 2097152
SPRAY_CHUNK = 131072
NUM_LANES = 18
LINKS_PER_GPU = 18
SWITCH_VOQ_DEPTH = 10000
SWITCH_ARB_INTERVAL = 100
SHARP_AGG_DELAY = 500

PROTO_COLORS = {'LL': '#E53935', 'LL128': '#7B1FA2', 'SIMPLE': '#1E88E5'}


def format_size(sz):
    if sz >= 1024**3: return f"{sz/1024**3:.0f}GB"
    elif sz >= 1024**2: return f"{sz/1024**2:.0f}MB"
    elif sz >= 1024: return f"{sz/1024:.0f}KB"
    return f"{sz}B"


def load_ref_proto(algo, collective, proto):
    fn = REF_DIR / f"h200-{algo}-{collective}-8gpu-{proto}.json"
    if not fn.exists():
        return None
    with open(fn) as f:
        d = json.load(f)
    return {int(k): v for k, v in d['measurements'].items()}



def run_sim(binary, topology, collective, algorithm, data_size, bandwidth, startup_ns,
            force_protocol, link_data_rate=None, sw_overhead_per_byte=0, per_step_sw_overhead=0):
    args = (
        f"--topology={topology} --collective={collective} --algorithm={algorithm} "
        f"--protocolModel=ns3::NcclProtocolModel --fabricType=NVLink "
        f"--numGpus={NUM_GPUS} --dataSize={data_size} "
        f"--bandwidth={bandwidth} --latency={LATENCY_NS} "
        f"--startupLL={startup_ns} --startupLL128={startup_ns} "
        f"--startupSIMPLE={startup_ns} "
        f"--llThreshold={LL_THRESHOLD} --ll128Threshold={LL128_THRESHOLD} "
        f"--numLanes={NUM_LANES} --vcCredits=104857600 "
        f"--sprayChunkSize={SPRAY_CHUNK} "
        f"--perStepSwOverhead={per_step_sw_overhead} "
        f"--swOverheadPerByte={sw_overhead_per_byte} "
        f"--forceProtocol={force_protocol}"
    )

    if topology == "switched":
        args += f" --linksPerGpu={LINKS_PER_GPU}"
        args += f" --switchVoqDepth={SWITCH_VOQ_DEPTH}"
        args += f" --switchArbInterval={SWITCH_ARB_INTERVAL}"
        if link_data_rate is not None:
            args += f" --linkDataRate={link_data_rate}"
        if algorithm in ("sharp", "nvls"):
            args += f" --sharpAggregationDelay={SHARP_AGG_DELAY}"

    r = subprocess.run([binary, *args.split()], capture_output=True, text=True, timeout=600, check=True)
    m = re.search(r'simTimeUs=(\d+\.?\d*)', r.stdout)
    return float(m.group(1)) if m else None


def draw_figure(output, sizes, sim_times, ref_times, errors, algo, collective, proto, bw, topo, avg_err):
    fig, ax = plt.subplots(figsize=(10, 7))

    ax.loglog(sizes, ref_times, 'o-', label='NCCL Reference', color='blue', linewidth=2)
    ax.loglog(sizes, sim_times, 's--', label='ns-3 Simulation', color='red', linewidth=2)

    for i in range(len(sizes)):
        if errors[i] is not None and len(sizes) <= 20:
            ax.annotate(f'{errors[i]:.0f}%', (sizes[i], sim_times[i]),
                        textcoords="offset points", xytext=(10, -5), fontsize=7)

    proto_name = proto.upper()
    ax.set_xlabel("Data Size (bytes)", fontsize=12)
    ax.set_ylabel("Latency (µs)", fontsize=12)
    bandwidth = f"BW={bw/8:.0f}GB/s/dir | " if bw is not None else ""
    ax.set_title(
        f"H200 {algo.upper()} {collective.title()} 8-GPU [{proto_name}]\n"
        f"{bandwidth}avg error={avg_err:.1f}%",
        fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    from matplotlib.ticker import FuncFormatter
    def size_formatter(x, pos):
        if x >= 1024**3: return f"{x/1024**3:.0f}GB"
        elif x >= 1024**2: return f"{x/1024**2:.0f}MB"
        elif x >= 1024: return f"{x/1024:.0f}KB"
        return f"{int(x)}B"

    secax = ax.secondary_xaxis('top', functions=(lambda x: x, lambda x: x))
    secax.xaxis.set_major_formatter(FuncFormatter(size_formatter))

    topology = f"-{topo}" if topo else ""
    fig_name = f"h200-{algo}-{collective}-8gpu{topology}-{proto_name}-comparison-loglog.png"
    fig.savefig(output / fig_name, dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"  Saved: {fig_name}")


def plot_details(details, output):
    """Plot the simulated mean and available hardware reference for each size."""
    with details.open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No H200 measurements in {details}")
    for canonical in sorted({row["canonical"] for row in rows}):
        subset = sorted((row for row in rows if row["canonical"] == canonical
                         and row["reference_latency_us"] and row["sim_time_us"]),
                        key=lambda row: int(row["data_size_bytes"]))
        if not subset:
            raise ValueError(f"No paired measurements for {canonical} in {details}")
        algo, collective, proto = canonical.split("-")
        sizes = [int(row["data_size_bytes"]) for row in subset]
        sim = [float(row["sim_time_us"]) for row in subset]
        ref = [float(row["reference_latency_us"]) for row in subset]
        errors = [abs(s / r - 1) * 100 for s, r in zip(sim, ref)]
        draw_figure(output, sizes, sim, ref, errors, algo, collective, proto,
                    None, None, sum(errors) / len(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--details", type=Path, help="Plot an AE h200-full/details.csv")
    source.add_argument("--binary", type=Path, help="Native gpu-cluster-sim for the live calibration")
    parser.add_argument("--output", type=Path, default=NS3_DIR / "runs/h200-figures")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.details:
        plot_details(args.details, output)
        return
    binary = args.binary
    if binary is None:
        manifest = NS3_DIR / "runs/paper/binaries.json"
        binary = (Path(json.loads(manifest.read_text())["gpu-cluster-sim"]["path"])
                  if manifest.is_file() else NS3_DIR / "build/scratch/ns3.47-gpu-cluster-sim")
    if not binary.is_file():
        parser.error(f"Missing simulator at {binary}. Run the AE build or pass --binary.")

    summary = {}
    baseline = {
        "platform": "h200",
        "topology": "ring/nvls",
        "numGpus": NUM_GPUS,
        "configs": {}
    }

    for (algo, collective, proto), params in BEST_PARAMS.items():
        ref = load_ref_proto(algo, collective, proto)
        if ref is None:
            print(f"No ref data: {algo}-{collective}-{proto}, skipping")
            continue

        proto_id = PROTO_MAP[proto]
        proto_name = proto.upper()
        bw = params["bw"]
        startup_ns = params["startup"]
        topo = params["topo"]
        link_data_rate = params.get("linkDataRate", None)
        sw_overhead_per_byte = params.get("swOverheadPerByte", 0)
        per_step_sw_overhead = params.get("perStepSwOverhead", 0)

        print(f"\n=== {algo.upper()} {collective.upper()} {proto_name} (bw={bw}, startup={startup_ns/1000:.0f}µs, topo={topo}) ===")

        sizes = [s for s in CALIB_SIZES if s in ref]
        sim_times = []
        ref_times = []
        errors = []
        total_err = 0
        count = 0
        config_points = []

        for sz in sizes:
            sim = run_sim(binary.resolve(), topo, collective, algo, sz, bw, startup_ns, proto_id,
                          link_data_rate=link_data_rate, sw_overhead_per_byte=sw_overhead_per_byte,
                          per_step_sw_overhead=per_step_sw_overhead)
            r = ref[sz]
            if sim is None:
                sim_times.append(None)
                ref_times.append(r)
                errors.append(None)
                continue
            err = abs(sim - r) / r * 100
            sim_times.append(sim)
            ref_times.append(r)
            errors.append(err)
            total_err += err
            count += 1
            config_points.append({
                "dataSizeBytes": sz,
                "simTimeUs": round(sim, 2),
                "refTimeUs": round(r, 2),
                "deviationPercent": round(err, 2),
                "protocol": proto_name
            })
            print(f"  {format_size(sz):>8}: sim={sim:.1f}µs ref={r:.1f}µs err={err:.1f}%")

        valid_s = [s for s, si in zip(sizes, sim_times) if si is not None]
        valid_sim = [si for si in sim_times if si is not None]
        valid_ref = [r for r, si in zip(ref_times, sim_times) if si is not None]
        valid_err = [e for e in errors if e is not None]

        if not count:
            raise ValueError(f"No simulated measurements for {algo}-{collective}-{proto}")
        avg_err = total_err / count
        print(f"  AVG ERROR: {avg_err:.1f}%")

        if valid_s:
            draw_figure(output, valid_s, valid_sim, valid_ref, valid_err,
                        algo, collective, proto, bw, topo, avg_err)

        summary[f"{algo}-{collective}-{proto}"] = {
            "best_bw_gbps": bw,
            "avg_error_pct": round(avg_err, 1),
            "num_sizes": count
        }

        if config_points:
            max_dev = max(config_points, key=lambda p: p["deviationPercent"])["deviationPercent"]
            baseline["configs"][f"{algo}-{collective}-{proto}"] = {
                "algorithm": algo,
                "collective": collective,
                "protocol": proto_name,
                "topology": topo,
                "bandwidth_gbps": bw,
                "startup_ns": startup_ns,
                "avgDeviationPercent": round(avg_err, 2),
                "maxDeviationPercent": round(max_dev, 2),
                "points": config_points
            }

    with open(output / "h200-per-protocol-summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {output}/h200-per-protocol-summary.json")

    # Per-data-point baseline (AC-6.2)
    with open(output / "h200-per-protocol-baseline.json", "w") as f:
        json.dump(baseline, f, indent=2)
    print(f"Baseline saved to {output}/h200-per-protocol-baseline.json")


if __name__ == "__main__":
    main()
