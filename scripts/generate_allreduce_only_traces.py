#!/usr/bin/env python3
"""Generate allreduce-only D-traces for the 21 non-core PD-split strategies.

The decode AllReduce is intra-TP-group (N=tp_d) and well-defined -> real ns-3.
The alltoall (EP) / p2p (PP) phases span the EP/PP dimension (>= tp_d) and stay
analytical (bisection/per-link BW) in the runner; a flat ns-3 trace at N=tp_d
cannot faithfully model a cross-group alltoall and would undermodel EP/PP comm.
So we strip the alltoall/p2p phases from the existing full D-trace, leaving only
the allreduce phase, and point ns-3 at the allreduce-only variant for non-core
strats. Core strats' existing D-traces are already allreduce-only (untouched).

Output: configs/ns3_configs/pdsplit_longctx/{model}_128k_b{batch}_{strat}_Dar.json
(128k canonical; decode is ctx-independent, deduped across {128k,1m}.)
"""
import json, os, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{REPO}/scripts")
from generate_pdsplit_longctx_traces import generate_traces as generate_base_traces, write_trace
from pdsplit_strategies import STRATEGIES, CORE_STRATS

CFG_DIR = f"{REPO}/configs/ns3_configs/pdsplit_longctx"
MODELS = ["deepseek-v3", "glm-5.2", "qwen3-235b"]
BATCHES = [1, 8, 32, 64, 128, 256, 512]


def generate_traces():
    generate_base_traces()
    n_gen = n_skip = n_missing = 0
    for strat in STRATEGIES:
        if strat in CORE_STRATS:
            continue  # already allreduce-only
        for model in MODELS:
            for batch in BATCHES:
                full = f"{CFG_DIR}/{model}_128k_b{batch}_{strat}_D.json"
                out = f"{CFG_DIR}/{model}_128k_b{batch}_{strat}_Dar.json"
                if not os.path.exists(full):
                    n_missing += 1
                    continue
                with open(full) as stream:
                    d = json.load(stream)
                ph = d.get("workload_phases", [])
                ar = [p for p in ph if p.get("collective") == "allreduce"]
                if not ar:
                    n_skip += 1
                    continue
                d["workload_phases"] = ar
                write_trace(out, d, indent=None)
                n_gen += 1
    print(f"allreduce-only traces: {n_gen} generated, {n_skip} skipped (no ar phase), "
          f"{n_missing} missing (no full trace)")


if __name__ == "__main__":
    generate_traces()
