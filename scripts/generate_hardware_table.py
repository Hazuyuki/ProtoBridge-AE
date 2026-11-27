#!/usr/bin/env python3
"""
Generate hardware calibration datasets table (Table 1) from hardware profile JSONs.
Reads src/gpu-cluster/configs/hardware/{a800,h200,c550}.json and outputs a markdown
table of platform specifications.

Usage: python3 scripts/generate_hardware_table.py
"""

import json, os, sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HARDWARE_DIR = os.path.join(REPO_ROOT, "src", "gpu-cluster", "configs", "hardware")
PROFILES = ["a800.json", "h200.json", "c550.json"]

def load_profile(name):
    path = os.path.join(HARDWARE_DIR, name)
    with open(path) as f:
        return json.load(f)

def main():
    print("| Platform | GPU Count | Topology | Aggregate BW (GB/s) | Link Latency (ns) | Fabric Type |")
    print("|----------|-----------|----------|---------------------|-------------------|-------------|")
    for pname in PROFILES:
        p = load_profile(pname)
        name = p["name"].upper()
        gpus = p.get("maxGpusPerNode", "N/A")
        topo = p.get("topology", "ring")
        if pname == "a800.json":
            bw = p["nvlink"]["aggregateBandwidthGBps"]
            lat = p["nvlink"]["latencyNs"]
            fabric = "NVLink3"
        elif pname == "h200.json":
            bw = p["nvlink"]["aggregateBandwidthGBps"]
            lat = p["nvlink"]["latencyNs"]
            fabric = "NVLink4"
        else:
            bw = p.get("metaxlink", p.get("nvlink", {}))["perLinkBandwidthGBps"]
            lat = p.get("metaxlink", p.get("nvlink", {}))["latencyNs"]
            fabric = "MetaXLink"
        print(f"| {name} | {gpus} | {topo} | {bw} | {lat} | {fabric} |")

if __name__ == "__main__":
    main()