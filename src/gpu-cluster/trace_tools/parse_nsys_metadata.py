"""
Parse nsys sqlite export into canonical metadata trace JSON.

Usage:
  python parse_nsys_metadata.py <nsys_sqlite_file> --model qwen3-0.6b --tp 1

Output: canonical trace JSON with all metadata (no time fields)
"""

import os
import sys
import json
import argparse
import sqlite3
import re


def classify_kernel(kernel_name):
    """
    Classify a kernel as compute or collective.
    NCCL kernels follow pattern: ncclDevKernel_<OpType>...
    Everything else is compute.
    """
    if kernel_name.startswith("ncclDevKernel_"):
        return "collective"
    return "compute"


def extract_nccl_metadata(kernel_name):
    """
    Extract op_type and data_size_bytes from NCCL kernel name.
    Pattern: ncclDevKernel_<OpType>[_<RedOp>]_<DataType>_<Algo>(ncclDevKernelArgsStorage<(unsigned long)N>)
    """
    # Extract op_type
    match = re.match(r'ncclDevKernel_(\w+)', kernel_name)
    if not match:
        return None, 0

    op_part = match.group(1)

    # Map to canonical op_type
    op_type_map = {
        "AllReduce": "ALL_REDUCE",
        "AllGather": "ALL_GATHER",
        "ReduceScatter": "REDUCE_SCATTER",
        "Broadcast": "BROADCAST",
        "Reduce": "REDUCE",
    }

    # The kernel name might have a RedOp after the op_type
    # e.g., ncclDevKernel_AllReduce_Sum_bf16_RING_LL(...)
    # We need to extract just the op_type (first word before underscores
    # that aren't RedOp names)
    parts = kernel_name.split("_")
    # After "ncclDevKernel", the next part is the op_type
    op_type_str = parts[2] if len(parts) > 2 else op_part

    op_type = op_type_map.get(op_type_str, op_type_str.upper())

    # Extract data_size_bytes from the ArgsStorage template
    data_match = re.search(r'<\(unsigned long\)\s*(\d+)>', kernel_name)
    data_size = int(data_match.group(1)) if data_match else 0

    return op_type, data_size


def parse_nsys_sqlite(sqlite_path):
    """
    Parse nsys sqlite and extract all kernel metadata.
    Returns list of canonical operation dicts (no time fields).
    """
    conn = sqlite3.connect(sqlite_path)
    conn.row_factory = sqlite3.Row

    operations = []

    # Query CUPTI_ACTIVITY_KIND_KERNEL
    try:
        rows = conn.execute("""
            SELECT k.correlationId, k.deviceId, k.streamId,
                   k.gridX, k.gridY, k.gridZ,
                   k.blockX, k.blockY, k.blockZ,
                   k.demangledName, k.shortName,
                   k.registersPerThread,
                   k.staticSharedMemory, k.dynamicSharedMemory
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            ORDER BY k.start
        """).fetchall()

        # Join demangledName with StringIds table if needed
        # (nsys sqlite stores names in separate string table)

        for row in rows:
            kernel_name = row["demangledName"] or row["shortName"] or ""

            # If demangledName is a string ID, look it up
            if isinstance(kernel_name, int) or (isinstance(kernel_name, str) and kernel_name.isdigit()):
                try:
                    name_row = conn.execute(
                        "SELECT value FROM StringIds WHERE id = ?", (int(kernel_name),)
                    ).fetchone()
                    if name_row:
                        kernel_name = name_row["value"]
                except Exception:
                    pass

            category = classify_kernel(kernel_name)

            if category == "collective":
                op_type, data_size_bytes = extract_nccl_metadata(kernel_name)
            else:
                op_type = "GPU_KERNEL"
                data_size_bytes = 0  # compute kernels don't have data_size

            op = {
                "op_type": op_type,
                "category": category,
                "kernel_name": kernel_name,
                "data_size_bytes": data_size_bytes,
                "layer_name": "",
                "device_id": row["deviceId"],
                "stream_id": row["streamId"],
                "grid": f"{row['gridX']}x{row['gridY']}x{row['gridZ']}",
                "block": f"{row['blockX']}x{row['blockY']}x{row['blockZ']}",
            }
            operations.append(op)

    except sqlite3.OperationalError as e:
        print(f"[NSYS] Error querying kernels: {e}")
        # Try alternate table name
        try:
            rows = conn.execute("""
                SELECT k.deviceId, k.streamId,
                       k.gridX, k.gridY, k.gridZ,
                       k.blockX, k.blockY, k.blockZ,
                       k.name
                FROM CUPTI_ACTIVITY_KIND_KERNEL k
                ORDER BY k.start
            """).fetchall()

            for row in rows:
                kernel_name = row["name"] or ""
                category = classify_kernel(kernel_name)

                if category == "collective":
                    op_type, data_size_bytes = extract_nccl_metadata(kernel_name)
                else:
                    op_type = "GPU_KERNEL"
                    data_size_bytes = 0

                op = {
                    "op_type": op_type,
                    "category": category,
                    "kernel_name": kernel_name,
                    "data_size_bytes": data_size_bytes,
                    "layer_name": "",
                    "device_id": row["deviceId"],
                    "stream_id": row["streamId"],
                    "grid": f"{row['gridX']}x{row['gridY']}x{row['gridZ']}",
                    "block": f"{row['blockX']}x{row['blockY']}x{row['blockZ']}",
                }
                operations.append(op)
        except Exception as e2:
            print(f"[NSYS] Alternate query also failed: {e2}")

    conn.close()
    return operations


def build_canonical_trace(operations, model_name, tp_size, batch_size=1,
                          seq_len=1, phase="decode"):
    """Build canonical trace JSON."""
    return {
        "metadata": {
            "model": model_name,
            "tp_size": tp_size,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "phase": phase,
            "source": "nsys",
        },
        "operations": operations,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite_path", help="Path to nsys sqlite export")
    parser.add_argument("--model", default="qwen3-0.6b")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.output is None:
        args.output = f"configs/traces/{args.model}_tp{args.tp}_bs1_decode_nsys_trace.json"

    operations = parse_nsys_sqlite(args.sqlite_path)
    print(f"[NSYS] Extracted {len(operations)} operations")

    trace = build_canonical_trace(operations, args.model, args.tp)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(trace, f, indent=2)
    print(f"[NSYS] Saved trace to {args.output}")


if __name__ == "__main__":
    main()