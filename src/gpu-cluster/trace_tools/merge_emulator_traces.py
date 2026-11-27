#!/usr/bin/env python3
"""Merge per-rank LD_PRELOAD emulator traces into one untimed multi-GPU trace.

Each SGLang/torchrun worker writes /tmp/emulator_trace_{pid}.jsonl (one JSON
object per line: a header `{"source":"emulator_ldpreload","pid":N}` then one
op per line, NO time fields). This tool collects all per-rank files, tags
each op with `rank`, preserves per-rank call order, and wraps them into the
single `{metadata, operations[]}` JSON that trace_to_ns3.py consumes.

Rank assignment (in priority order):
  1. --pool-map FILE : JSON {pid_str: {"pool":"P"|"D", "rank":int}} for
                       PD-split traces. Each op gets a `pool` field.
  2. --rank-map FILE : JSON {pid_str: rank_int} captured by the launch wrapper.
  3. --infer-rank    : use the most common collective device_id in each file
                       (ncclCommInitRank sets cudaDev = rank % 8, so the
                       collective device_id IS the rank for single-node TP).
  4. fallback        : order files by pid, assign 0..N-1.

The merged trace is untimed: it carries only op_type, kernel_name,
data_size_bytes, layer_name, device_id, stream_id, grid, block, rank, pool.
"""

import argparse
import glob
import json
import os
import sys
from collections import Counter


def parse_file(path):
    """Return (pid, ops) from one emulator JSONL file."""
    pid = None
    ops = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "source" in obj and "pid" in obj and "op_type" not in obj:
                pid = obj["pid"]
                continue
            if "op_type" in obj:
                ops.append(obj)
    return pid, ops


def infer_rank_from_device_id(ops):
    """Infer rank from the per-rank device_id across ALL ops.

    GPU_KERNEL device_id tracks cudaSetDevice (set per-rank by SGLang:
    local_rank = self.gpu_id). Collective device_id comes from the nccl comm's
    cudaDev, which torch.distributed may leave at 0 for all ranks — so we must
    use ALL ops, not just collectives, to get a reliable per-rank signal.

    Some models (e.g. GLM-5.2) emit a large shared init phase on device 0
    (kernels run before cudaSetDevice(local_rank) is called) that outnumbers
    the per-rank ops, so most_common() collapses every rank to 0. The rank
    signal is the non-zero device_id: rank-0's file is all zeros, rank-k's
    file carries device k alongside the device-0 init noise. We therefore take
    the most common NON-ZERO device_id, falling back to 0 (rank 0) when none.
    """
    dev_ids = [o.get("device_id") for o in ops
               if isinstance(o.get("device_id"), int)]
    if not dev_ids:
        return None
    nonzero = [d for d in dev_ids if d != 0]
    if nonzero:
        return Counter(nonzero).most_common(1)[0][0]
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_dir", nargs="?", default="/tmp",
                    help="dir with emulator_trace_*.jsonl (default /tmp)")
    ap.add_argument("--pattern", default="emulator_trace_*.jsonl")
    ap.add_argument("--rank-map", default=None,
                    help="JSON file {pid_str: rank_int}")
    ap.add_argument("--pool-map", default=None,
                    help="JSON file {pid_str: {\"pool\":\"P\"|\"D\", \"rank\":int}} "
                         "for PD-split traces")
    ap.add_argument("--infer-rank", action="store_true",
                    help="infer rank from collective device_id")
    ap.add_argument("--model", default="unknown")
    ap.add_argument("--tp-size", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--seq-len", type=int, default=1)
    ap.add_argument("--phase", default="decode")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    rank_map = {}
    if args.rank_map and os.path.exists(args.rank_map):
        with open(args.rank_map) as f:
            rank_map = {str(k): int(v) for k, v in json.load(f).items()}

    pool_map = {}
    if args.pool_map and os.path.exists(args.pool_map):
        with open(args.pool_map) as f:
            pool_map = json.load(f)

    files = sorted(glob.glob(os.path.join(args.trace_dir, args.pattern)))
    if not files:
        sys.stderr.write(f"[merge] no trace files in {args.trace_dir}/{args.pattern}\n")
        sys.exit(1)

    per_rank = {}  # rank -> list of ops
    per_pool = {}  # rank -> pool string
    for fp in files:
        pid, ops = parse_file(fp)
        if not ops:
            continue
        pool = None
        if str(pid) in pool_map:
            entry = pool_map[str(pid)]
            pool = entry.get("pool", "default")
            rank = int(entry.get("rank", 0))
        elif str(pid) in rank_map:
            rank = rank_map[str(pid)]
        elif args.infer_rank:
            rank = infer_rank_from_device_id(ops)
            if rank is None:
                rank = 0
        else:
            rank = None  # assign later by file order
        per_rank.setdefault(rank, []).extend(ops)
        if pool is not None:
            per_pool[rank] = pool
        sys.stderr.write(
            f"[merge] {os.path.basename(fp)} pid={pid} ops={len(ops)} "
            f"rank={rank} pool={pool}\n")

    # Fill any None ranks by sorted-file order
    next_rank = 0
    assigned = sorted(r for r in per_rank if r is not None)
    if assigned:
        next_rank = max(assigned) + 1
    for r in list(per_rank.keys()):
        if r is None:
            per_rank[next_rank] = per_rank.pop(r)
            next_rank += 1

    num_ranks = len(per_rank)
    tp_size = args.tp_size or num_ranks

    # Concatenate by rank order; tag each op with rank and pool
    operations = []
    for rank in sorted(per_rank.keys()):
        pool = per_pool.get(rank, "default")
        for op in per_rank[rank]:
            op = dict(op)  # shallow copy
            op["rank"] = rank
            op["pool"] = pool
            operations.append(op)

    # Drop any accidental time fields (defense in depth — emulator emits none)
    TIME_FIELDS = {"timestamp", "timestamp_ns", "start", "end", "duration",
                   "elapsed_ms", "start_ns", "end_ns", "duration_ns", "time"}
    for op in operations:
        for k in list(op.keys()):
            if k in TIME_FIELDS:
                del op[k]

    out = {
        "metadata": {
            "source": "emulator_ldpreload",
            "model": args.model,
            "tp_size": tp_size,
            "num_ranks": num_ranks,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "phase": args.phase,
        },
        "operations": operations,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".",
                exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)

    # Summary
    op_counts = Counter(o["op_type"] for o in operations)
    ranks = sorted(set(o.get("rank") for o in operations))
    pools = sorted(set(o.get("pool", "default") for o in operations))
    print(f"[merge] wrote {args.output}")
    print(f"[merge] num_ranks={num_ranks} tp_size={tp_size} total_ops={len(operations)}")
    print(f"[merge] ranks present: {ranks}")
    print(f"[merge] pools present: {pools}")
    print(f"[merge] op_type counts: {dict(op_counts)}")
    # Untimed check
    time_hits = sum(1 for o in operations for k in o if k in TIME_FIELDS)
    print(f"[merge] time-field occurrences (must be 0): {time_hits}")


if __name__ == "__main__":
    main()
