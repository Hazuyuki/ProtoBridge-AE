#!/usr/bin/env python3
"""Convert H200 NCCL scan CSV data to ns-3 simulator JSON reference format.

Reads raw scan CSVs from NCCL_SCAN_DIR (default: external/nccl_scan/summary).
Writes to ns-3 configs/reference/

For each (algo, collective), creates one JSON file containing the Simple protocol
latency measurements (since our simulator auto-selects protocol based on thresholds).
"""

from pathlib import Path
import csv
import json
import os
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]

SRC_DIR = str(Path(os.environ.get("NCCL_SCAN_DIR", REPO_ROOT / "external/nccl_scan/summary")))
OUT_DIR = str(REPO_ROOT / 'src/gpu-cluster/configs/reference')

# Standard sizes used in simulation calibration (powers of 2 from 1KB to 1GB)
CALIB_SIZES = [
    1024, 2048, 4096, 8192, 16384, 32768, 65536,
    131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608, 16777216,
    67108864, 268435456, 1073741824
]

# All (algo, collective, protocol) combinations from the data
COMBOS = [
    # all_reduce
    ("Ring", "all_reduce", "Simple"),
    ("Ring", "all_reduce", "LL"),
    ("Ring", "all_reduce", "LL128"),
    ("Tree", "all_reduce", "Simple"),
    ("Tree", "all_reduce", "LL"),
    ("Tree", "all_reduce", "LL128"),
    ("NVLS", "all_reduce", "Simple"),
    # all_gather
    ("Ring", "all_gather", "Simple"),
    ("Ring", "all_gather", "LL"),
    ("Ring", "all_gather", "LL128"),
    ("NVLS", "all_gather", "Simple"),
    # alltoall
    ("Ring", "alltoall", "Simple"),
    ("Ring", "alltoall", "LL"),
    ("Ring", "alltoall", "LL128"),
    ("Tree", "alltoall", "Simple"),
    ("Tree", "alltoall", "LL"),
    ("Tree", "alltoall", "LL128"),
    ("CollNetDirect", "alltoall", "Simple"),
    ("CollNetDirect", "alltoall", "LL"),
    ("CollNetDirect", "alltoall", "LL128"),
    ("CollNetChain", "alltoall", "Simple"),
    ("CollNetChain", "alltoall", "LL"),
    ("CollNetChain", "alltoall", "LL128"),
    # broadcast
    ("Ring", "broadcast", "Simple"),
    ("Ring", "broadcast", "LL"),
    ("Ring", "broadcast", "LL128"),
]


def convert_file(algo, collective, proto):
    """Read a CSV file and return {size_B: time_us} dict."""
    # NCCL uses underscore in op name, our simulator uses hyphen
    fname = f"op-{collective}_algo-{algo}_proto-{proto}.csv"
    path = os.path.join(SRC_DIR, fname)

    if not os.path.exists(path):
        return None

    with open(path) as f:
        rows = list(csv.DictReader(f))

    measurements = {}
    for r in rows:
        size = int(r['size_B'])
        time = float(r['out_time_us'])
        # Skip zero-size warmup entries
        if size == 0:
            continue
        measurements[size] = time

    return measurements


def create_reference_json(algo, collective, proto, measurements):
    """Create a JSON reference file in ns-3 format."""
    # Filter to calibration sizes that exist in data
    filtered = {}
    for sz in CALIB_SIZES:
        if sz in measurements:
            filtered[str(sz)] = measurements[sz]

    # Also add sizes near protocol thresholds
    extra_sizes = [8192, 131072, 2097152]  # LL, LL128 boundaries
    for sz in extra_sizes:
        if sz in measurements and str(sz) not in filtered:
            filtered[str(sz)] = measurements[sz]

    data = {
        "hardware": "h200",
        "gpuType": "H200-SXM5",
        "collective": collective.replace('_', ''),
        "numGpus": 8,
        "topology": "switched" if algo in ("NVLS", "CollNetDirect", "CollNetChain") else "ring",
        "algorithm": algo.lower() if algo != "NVLS" else "nvls",
        "protocol": proto,
        "source": f"nccl_scan: op-{collective}_algo-{algo}_proto-{proto}",
        "measurements": filtered
    }

    # Naming convention: h200-{algo}-{collective}-8gpu-{proto}.json
    coll = collective.replace('_', '')
    out_name = f"h200-{algo.lower()}-{coll}-8gpu-{proto.lower()}.json"
    out_path = os.path.join(OUT_DIR, out_name)

    with open(out_path, 'w') as f:
        json.dump(data, f, indent=2)

    return out_name, len(filtered)


# Also create merged files (all protocols combined per algo/collective)
def create_merged_json(algo, collective):
    """Create a merged JSON with the best (NCCL-selected) protocol per size."""
    # NCCL selects protocol based on chunkSize = dataSize/numGpus:
    # chunk < llThreshold → LL, < ll128Threshold → LL128, else Simple
    ll_threshold = 8192
    ll128_threshold = 2097152
    num_gpus = 8

    simple_data = convert_file(algo, collective, "Simple")
    ll_data = convert_file(algo, collective, "LL")
    ll128_data = convert_file(algo, collective, "LL128")

    merged = {}
    all_sizes = set()
    if simple_data: all_sizes.update(simple_data.keys())
    if ll_data: all_sizes.update(ll_data.keys())
    if ll128_data: all_sizes.update(ll128_data.keys())

    for sz in sorted(all_sizes):
        if sz == 0:
            continue
        chunk_size = sz // num_gpus
        # Select appropriate protocol
        if chunk_size < ll_threshold:
            time = ll_data.get(sz) if ll_data else simple_data.get(sz)
        elif chunk_size < ll128_threshold:
            time = ll128_data.get(sz) if ll128_data else simple_data.get(sz)
        else:
            time = simple_data.get(sz)
        if time is not None:
            merged[str(sz)] = time

    # Filter to calibration sizes
    filtered = {}
    for sz in CALIB_SIZES:
        if str(sz) in merged:
            filtered[str(sz)] = merged[str(sz)]
    # Also add key sizes
    for sz in [8192, 131072, 2097152, 262144]:
        if str(sz) in merged and str(sz) not in filtered:
            filtered[str(sz)] = merged[str(sz)]

    data = {
        "hardware": "h200",
        "gpuType": "H200-SXM5",
        "collective": collective.replace('_', ''),
        "numGpus": 8,
        "topology": "switched" if algo in ("NVLS", "CollNetDirect", "CollNetChain") else "ring",
        "algorithm": algo.lower() if algo != "NVLS" else "nvls",
        "protocol": "auto",
        "source": f"nccl_scan: merged LL/LL128/Simple with NCCL protocol selection",
        "measurements": filtered
    }

    coll = collective.replace('_', '')
    out_name = f"h200-{algo.lower()}-{coll}-8gpu.json"
    out_path = os.path.join(OUT_DIR, out_name)

    with open(out_path, 'w') as f:
        json.dump(data, f, indent=2)

    return out_name, len(filtered)


os.makedirs(OUT_DIR, exist_ok=True)

print("Converting H200 NCCL scan reference data...")
print("\nPer-protocol files:")
for algo, collective, proto in COMBOS:
    measurements = convert_file(algo, collective, proto)
    if measurements is None:
        print(f"  SKIP: {algo}/{collective}/{proto} — file not found")
        continue
    out_name, count = create_reference_json(algo, collective, proto, measurements)
    print(f"  {out_name}: {count} sizes")

print("\nMerged (auto-protocol) files:")
for algo, collective in [("Ring", "all_reduce"), ("Tree", "all_reduce"), ("NVLS", "all_reduce"),
                          ("Ring", "all_gather"), ("NVLS", "all_gather"),
                          ("Ring", "alltoall"), ("CollNetDirect", "alltoall"),
                          ("Ring", "broadcast")]:
    out_name, count = create_merged_json(algo, collective)
    print(f"  {out_name}: {count} sizes")

print("Done.")