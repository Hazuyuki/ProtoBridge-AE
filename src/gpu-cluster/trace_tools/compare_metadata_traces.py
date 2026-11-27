"""
Compare two metadata traces (emulator vs nsys) after stripping all time fields.
Traces must be EXACTLY identical except for time information.

Usage:
  python compare_metadata_traces.py emulator_trace.json nsys_trace.json
"""

import json
import sys
import argparse


def normalize_op(op):
    """
    Normalize an operation dict for comparison.
    Remove time-related fields, sort remaining fields by key.
    """
    # Fields to exclude from comparison (all time-related)
    time_fields = {"start", "end", "duration", "timestamp", "elapsed_ms",
                   "start_ns", "end_ns", "duration_ns"}

    normalized = {}
    for k, v in sorted(op.items()):
        if k in time_fields:
            continue
        normalized[k] = v
    return normalized


def compare_traces(emulator_trace, nsys_trace):
    """
    Compare two canonical traces. Return (pass, mismatches).
    Operations are sorted by (op_type, kernel_name, data_size_bytes, device_id).
    """
    emu_ops = sorted([normalize_op(op) for op in emulator_trace["operations"]],
                      key=lambda op: (op.get("op_type", ""), op.get("kernel_name", ""),
                                     op.get("data_size_bytes", 0), op.get("device_id", 0)))
    nsys_ops = sorted([normalize_op(op) for op in nsys_trace["operations"]],
                      key=lambda op: (op.get("op_type", ""), op.get("kernel_name", ""),
                                     op.get("data_size_bytes", 0), op.get("device_id", 0)))

    mismatches = []

    # Check metadata
    emu_meta = emulator_trace.get("metadata", {})
    nsys_meta = nsys_trace.get("metadata", {})
    for key in ["model", "tp_size", "batch_size", "phase"]:
        if emu_meta.get(key) != nsys_meta.get(key):
            mismatches.append(f"metadata.{key}: emulator={emu_meta.get(key)} vs nsys={nsys_meta.get(key)}")

    # Check operation count
    if len(emu_ops) != len(nsys_ops):
        mismatches.append(f"operation count: emulator={len(emu_ops)} vs nsys={len(nsys_ops)}")
        return False, mismatches

    # Compare operations one by one
    for i, (emu_op, nsys_op) in enumerate(zip(emu_ops, nsys_ops)):
        if emu_op != nsys_op:
            # Find which fields differ
            diff_fields = []
            for k in sorted(set(list(emu_op.keys()) + list(nsys_op.keys()))):
                if emu_op.get(k) != nsys_op.get(k):
                    diff_fields.append(f"{k}: emu={emu_op.get(k)} nsys={nsys_op.get(k)}")
            mismatches.append(f"op[{i}] {diff_fields}")

    passed = len(mismatches) == 0
    return passed, mismatches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("emulator_trace", help="Emulator trace JSON file")
    parser.add_argument("nsys_trace", help="nsys trace JSON file")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    with open(args.emulator_trace) as f:
        emulator_trace = json.load(f)
    with open(args.nsys_trace) as f:
        nsys_trace = json.load(f)

    passed, mismatches = compare_traces(emulator_trace, nsys_trace)

    emu_count = len(emulator_trace["operations"])
    nsys_count = len(nsys_trace["operations"])

    print(f"Emulator operations: {emu_count}")
    print(f"nsys operations: {nsys_count}")
    print(f"Mismatches: {len(mismatches)}")

    if mismatches and args.verbose:
        for m in mismatches[:20]:
            print(f"  {m}")

    if passed:
        print("PASS: Traces are identical (excluding time fields)")
    else:
        print("FAIL: Traces differ")

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()