#!/usr/bin/env python3
"""Rescale an emulator trace from N0 ranks to N ranks (config-only, no recapture).

Why this exists: PyTorch caps CUDA device count at 127 (c10::DeviceIndex is
int8_t, R-F2), so true 128-rank SGLang capture is impossible. We capture at the
max feasible TP (64) and rescale to 128.

Two things change N0 -> N:
  1. DEDUP: the merged trace logs every collective once PER RANK (8 ranks x 2
     ARs = 16 AR ops). The ns-3 converter emits one COMM phase per op and the
     collective injector fans out to all num_gpus, so per-rank logging
     over-counts collective INVOCATIONS N-fold (comm scales N^2 instead of N).
     All TP ranks run the SAME layer sequence, so we keep ONE canonical rank's
     op sequence; the sim fans out via num_gpus. This makes the invocation
     count correct.
  2. RESIZE: per-rank collective payload scales with N:
     - ALL_REDUCE / ALL_GATHER / REDUCE_SCATTER: per-rank shard = param/N,
       so payload ~ 1/N  ->  new = old * N0 / N.
     - ALL_TO_ALL (EP): per-rank send ~ (N-1)/N * total_expert_bytes,
       so  new = old * (N-1)*N0 / (N*(N0-1)).
     - BROADCAST / REDUCE / SEND / RECV: full-tensor or per-pair message,
       N-independent  ->  new = old.

The op SEQUENCE is rank-count-stable (same per-layer compute+comm ordering at
64 vs 128 ranks), so the canonical rank's timeline is faithful at N. This is
legitimate "config-only by design" trace generation (per the Phase-F plan).

Usage:
  rescale_trace_to_n.py <in_trace.json> --target-n 128 -o <out_trace.json>
"""
import argparse, json, os, sys
from collections import defaultdict


COLLECTIVE_SHRINK = {"ALL_REDUCE", "ALL_GATHER", "REDUCE_SCATTER"}      # ~1/N
COLLECTIVE_A2A = {"ALL_TO_ALL", "ALLTOALL"}                              # ~(N-1)/N
COLLECTIVE_FIXED = {"BROADCAST", "REDUCE", "SEND", "RECV"}              # ~1


def rescale_size(op_type, old, n0, n):
    if op_type in COLLECTIVE_SHRINK:
        return int(round(old * n0 / n)) if n > 0 else old
    if op_type in COLLECTIVE_A2A:
        if n0 <= 1:
            return int(round(old * (n - 1) / n)) if n > 0 else old
        return int(round(old * (n - 1) * n0 / (n * (n0 - 1))))
    return old  # COLLECTIVE_FIXED or non-collective


def pick_canonical_rank(ops):
    """Rank with the most ops (most complete layer sequence). Falls back to 0."""
    by_rank = defaultdict(list)
    for o in ops:
        by_rank[o.get("rank", 0)].append(o)
    if not by_rank:
        return [], 0
    # prefer the rank whose ops include the most collectives + gemms
    def score(rk):
        ls = by_rank[rk]
        return (sum(1 for o in ls if o.get("op_type", "").startswith("ALL_")
                    or o.get("op_type") in ("REDUCE_SCATTER", "BROADCAST",
                                           "REDUCE", "SEND", "RECV")),
                len(ls))
    best = max(by_rank.keys(), key=score)
    return by_rank[best], best


def rescale(in_trace, target_n):
    meta = dict(in_trace.get("metadata", {}))
    n0 = int(meta.get("tp_size") or meta.get("num_ranks") or 1)
    ops = in_trace.get("operations", [])
    canon, src_rank = pick_canonical_rank(ops)
    # Preserve original intra-rank order (ops already in execution order).
    out_ops = []
    for o in canon:
        ot = o.get("op_type", "")
        no = dict(o)
        no["data_size_bytes"] = rescale_size(ot, o.get("data_size_bytes", 0),
                                             n0, target_n)
        no["rank"] = 0
        no["device_id"] = 0
        out_ops.append(no)
    meta["tp_size"] = target_n
    meta["num_ranks"] = target_n
    meta["rescaled_from_n0"] = n0
    meta["rescaled_canonical_rank"] = src_rank
    meta["rescaled"] = True
    return {"metadata": meta, "operations": out_ops}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--target-n", type=int, required=True)
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args()
    tr = json.load(open(a.input))
    out = rescale(tr, a.target_n)
    n_coll = sum(1 for o in out["operations"]
                 if o.get("op_type", "") in
                 {"ALL_REDUCE", "ALL_GATHER", "REDUCE_SCATTER",
                  "ALL_TO_ALL", "ALLTOALL", "BROADCAST", "REDUCE",
                  "SEND", "RECV"})
    print(f"[rescale] {a.input}: {len(tr['operations'])} ops "
          f"(all ranks) -> {len(out['operations'])} ops (canonical rank), "
          f"{n_coll} collective invocations, target N={a.target_n}")
    json.dump(out, open(a.output, "w"), indent=2)
    print(f"[rescale] wrote {a.output}")


if __name__ == "__main__":
    main()
