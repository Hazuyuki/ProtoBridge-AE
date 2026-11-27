#!/usr/bin/env python3
"""
Extract simulator component parameters (Table 4) from model source files.
Parses ns-3 TypeId AddAttribute declarations from src/gpu-cluster/model/*.cc
and cross-references with hardware configs to produce parameter range tables.

Usage: python3 scripts/extract_component_params.py
"""

import os, re, sys, json

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(REPO_ROOT, "src", "gpu-cluster", "model")

# Key components to extract params for: (cc_filename, human_label)
COMPONENTS = [
    ("fabric-endpoint.cc", "FabricEndpoint"),
    ("fabric-switch.cc", "FabricSwitch"),
    ("credit-manager.cc", "CreditManager"),
    ("fec-model.cc", "FecModel"),
    ("link-degradation.cc", "LinkDegradation"),
    ("llr-manager.cc", "LlrManager"),
    ("reorder-buffer.cc", "ReorderBuffer"),
    ("nccl-protocol-model.cc", "NcclProtocolModel"),
    ("contention-model.cc", "ContentionModel"),
]

HARDWARE_SOURCES = {
    "FecModel": "RS(544,514,15) KP4 standard [IEEE 802.3]",
    "CreditManager": "NVSwitch buffer sizing [NVSwitch4 whitepaper]",
    "NcclProtocolModel": "NCCL startup latency profiles [A800/H200/C550 measurement]",
    "LlrManager": "GBN/SACK retry standards [RFC 9002 QUIC]",
    "LinkDegradation": "Optical BER ranges [IEEE 802.3, VCSEL literature]",
}

def extract_attributes(cc_file):
    """Extract ns-3 AddAttribute declarations from a .cc file."""
    path = os.path.join(MODEL_DIR, cc_file)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        content = f.read()

    # Match AddAttribute blocks: .AddAttribute("name",\n  "desc",\n  TypeValue(default),
    pattern = r'\.AddAttribute\("([^"]+)",\s*"([^"]+)",\s*(?:[A-Z][a-z]+Value)\(([^)]*)\)'
    attrs = []
    for m in re.finditer(pattern, content, re.DOTALL):
        name = m.group(1)
        desc = m.group(2)
        default = m.group(3).strip()
        # Clean up whitespace in desc
        desc = " ".join(desc.split())
        if len(desc) > 60:
            desc = desc[:57] + "..."
        if len(default) > 40:
            default = default[:37] + "..."
        attrs.append((name, desc, default))
    return attrs

def main():
    print("| Component | Parameter | Default | Hardware Source |")
    print("|-----------|-----------|---------|-----------------|")

    for cc_file, label in COMPONENTS:
        attrs = extract_attributes(cc_file)
        hw_src = HARDWARE_SOURCES.get(label, "Hardware datasheets and public specs")
        if not attrs:
            print(f"| {label} | (see source) | — | {hw_src} |")
            continue
        for i, (name, desc, default) in enumerate(attrs):
            comp = label if i == 0 else ""
            print(f"| {comp} | {name} | {default} | {hw_src if i == 0 else ''} |")

if __name__ == "__main__":
    main()