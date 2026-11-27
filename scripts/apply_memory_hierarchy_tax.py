#!/usr/bin/env python3
"""Post-process the PD-split long-ctx sweep CSV with the memory-hierarchy tax.

Reuses the existing comm-only decode/prefill timings (no ns-3 re-run). For each
row, looks up the strategy's tp_d and applies the memory_hierarchy tax:

  - decode (TGS lever): d_decode_us += decode_tax_total_us
        (per-token full-KV read over PCIe x DECODE_TOKENS)
  - interactivity (TTFT): interactivity_us += ttft_tax_us
        (one-time overflow write during P->D KV migration)
  - TGS recompute: replicas*batch*DECODE_TOKENS / (d_decode_mem_us/1e6)
  - infeasible (weights > HBM, or SSD pool exhausted): status=mem_infeasible,
    metrics zeroed.

This corrects G4 insight C4's "smaller-D-faster" perverse incentive: smaller
D is faster ONLY while KV fits HBM; once it overflows, TGS collapses.
"""

import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdsplit_strategies import STRATEGIES
from memory_hierarchy import memory_tax, HBM_GB

SWEEP_CSV = "configs/results/pdsplit_longctx/pdsplit_longctx_sweep.csv"
OUT_CSV   = "configs/results/pdsplit_longctx/pdsplit_longctx_sweep_mem.csv"

CONTEXTS = {"128k": 131072, "1m": 1048576}
DECODE_TOKENS = 128

NEW_COLS = ["mem_overflow_gb", "mem_tier", "mem_tax_us", "mem_ttft_tax_us"]


def main():
    rows_in, rows_out, n_infeas = 0, 0, 0
    with open(SWEEP_CSV) as fin:
        rd = csv.DictReader(fin)
        fields = rd.fieldnames + [c for c in NEW_COLS if c not in rd.fieldnames]
        with open(OUT_CSV, "w", newline="") as fout:
            wr = csv.DictWriter(fout, fieldnames=fields)
            wr.writeheader()
            for r in rd:
                rows_in += 1
                strat = STRATEGIES.get(r["strategy"])
                tp_d = strat["tp_d"] if strat else int(r["D"])
                ctx = CONTEXTS[r["context"]]
                batch = int(r["batch"])
                D = int(r["D"])
                model = r["model"]
                tax = memory_tax(model, ctx, batch, D, tp_d)
                r["mem_overflow_gb"] = f"{tax['overflow_gb']:.3f}"
                r["mem_tier"] = tax["tier"]
                r["mem_tax_us"] = f"{tax['decode_tax_total_us']:.1f}"
                r["mem_ttft_tax_us"] = f"{tax['ttft_tax_us']:.1f}"

                if not tax["feasible"]:
                    n_infeas += 1
                    r["status"] = "mem_infeasible"
                    r["tgs_tok_s"] = "0.0"
                    r["d_decode_us"] = str(float("inf"))
                    r["interactivity_us"] = str(float("inf"))
                    wr.writerow(r)
                    rows_out += 1
                    continue

                # decode: add full-KV read tax per step (x DECODE_TOKENS)
                d_decode_mem = float(r["d_decode_us"]) + tax["decode_tax_total_us"]
                r["d_decode_us"] = f"{d_decode_mem:.1f}"
                # TGS recompute
                replicas = int(r["replicas"])
                tgs = replicas * batch * DECODE_TOKENS / (d_decode_mem / 1e6)
                r["tgs_tok_s"] = f"{tgs:.1f}"
                # interactivity: add one-time overflow write tax
                inter_mem = float(r["interactivity_us"]) + tax["ttft_tax_us"]
                r["interactivity_us"] = f"{inter_mem:.1f}"
                wr.writerow(r)
                rows_out += 1

    print(f"in={rows_in} out={rows_out} mem_infeasible={n_infeas}")
    print(f"wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
