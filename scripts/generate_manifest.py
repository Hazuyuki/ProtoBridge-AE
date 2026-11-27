#!/usr/bin/env python3
"""
Generate artifact file manifest (Table A1) for reproducibility.
Lists all calibration data files, hardware profiles, and validation scripts
with their descriptions, sizes, and dependencies.

Usage: python3 scripts/generate_manifest.py
"""

import json, os, sys, hashlib

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCAN_DIRS = [
    ("configs/results/calibration/", "Calibration data"),
    ("configs/results/e2e_memory_optical/", "Memory-optical end-to-end results"),
    ("src/gpu-cluster/configs/hardware/", "Hardware profiles"),
]

SCRIPT_FILES = [
    "scripts/validate_optical_surrogate.py",
    "scripts/validate_surrogate.py",
    "scripts/stall_mechanism_audit.py",
    "scripts/validate_hierarchical_evaluator.py",
    "scripts/validate_fec_consistency.py",
    "scripts/cross_validate_profiles.py",
    "scripts/generate_hardware_table.py",
    "scripts/extract_component_params.py",
    "scripts/plot_optical_validation.py",
    "scripts/analyze_memory_optical.py",
    "scripts/project_nvl72.py",
    "scripts/generate_manifest.py",
]

def get_file_info(path, category):
    full_path = os.path.join(REPO_ROOT, path)
    if not os.path.isfile(full_path):
        return None
    size = os.path.getsize(full_path)
    size_str = f"{size / 1024:.1f} KB" if size >= 1024 else f"{size} B"
    ext = os.path.splitext(path)[1]
    return {
        "path": path,
        "category": category,
        "size": size_str,
        "type": ext.lstrip("."),
    }

def scan_directory(dir_path, category):
    full_dir = os.path.join(REPO_ROOT, dir_path)
    items = []
    if not os.path.isdir(full_dir):
        return items
    for entry in sorted(os.listdir(full_dir)):
        entry_path = os.path.join(dir_path, entry)
        full_entry = os.path.join(REPO_ROOT, entry_path)
        if os.path.isfile(full_entry) and not entry.startswith("."):
            info = get_file_info(entry_path, category)
            if info:
                items.append(info)
    return items

def main():
    print("# Artifact File Manifest (Table A1)")
    print()
    print("| File Path | Category | Type | Size | Description |")
    print("|-----------|----------|------|------|-------------|")

    described_files = {
        "configs/results/calibration/optical_validation_data.json": "120 optical validation runs",
        "configs/results/calibration/optical_surrogate_validation.json": "Surrogate validation scatter data",
        "configs/results/calibration/surrogate_calibration.json": "A800 surrogate calibration results",
        "configs/results/calibration/h200_ring4_surrogate_calibration.json": "H200 ring-4 surrogate calibration",
        "configs/results/calibration/stall_mechanism_audit.json": "Stall mechanism trace audit",
        "configs/results/calibration/hierarchical_evaluator_validation.json": "DSE hierarchical evaluator results",
        "configs/results/e2e_memory_optical/e2e_results.json": "Memory+optical E2E results (50 configs)",
        "src/gpu-cluster/configs/hardware/a800.json": "A800 4-GPU ring hardware profile",
        "src/gpu-cluster/configs/hardware/h200.json": "H200 8-GPU NVLS hardware profile",
        "src/gpu-cluster/configs/hardware/c550.json": "C550 2-16 GPU fullmesh profile",
        "src/gpu-cluster/configs/hardware/nvl72.json": "NVL72 72-GPU leaf-spine profile",
    }

    all_files = []
    for dir_path, category in SCAN_DIRS:
        all_files.extend(scan_directory(dir_path, category))
    for script_path in SCRIPT_FILES:
        info = get_file_info(script_path, "Validation/generation scripts")
        if info:
            all_files.append(info)

    for f in all_files:
        desc = described_files.get(f["path"], "")
        print(f"| {f['path']} | {f['category']} | {f['type']} | {f['size']} | {desc} |")

    print(f"\n## Summary: {len(all_files)} files cataloged for reproducibility")

if __name__ == "__main__":
    main()