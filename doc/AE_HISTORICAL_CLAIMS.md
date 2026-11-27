# Surrogate MAPE and Figure 14 G1

Install the pinned Python requirements, Git LFS, CMake and a C++ compiler. The main paper workflow runs these measurements. The following command runs just this stage from the repository root.

```bash
python3 scripts/ae/reproduce.py paper-claims --workers 32
```

The driver extracts and independently compiles the frozen ns-3.47 source. It executes the 2,640 recorded commands with the original 300-second per-job timeout. To continue an interrupted run, add `--resume`. [Paper evidence](../artifacts/paper/headlines/TWO_CLAIMS_REPORT.md)

| Measurement | Printed | Replay |
|---|---:|---:|
| Surrogate MAPE | 13.4% | 13.38671229% |
| Within-task ranking accuracy, three successful seeds | 87.8% | 87.75462264% |
| Fig. 14 G1 interactivity gain | 1.31× | 1.3057396606× |
| Fig. 14 G1 TGS gain | 1.31× | 1.3057396606× |

The surrogate estimator uses the mean of the successful seeds within each configuration, then weights included configurations equally. The reference run contains 2,462 successful jobs, 75 timeouts, 67 incomplete jobs and 36 process errors. It covers 828 of 880 planned configurations. The paper describes 860 configurations. The per-seed ledger gives the denominator for this replay. [Command manifest](../configs/ae/historical-surrogate-commands.json) · [Seed coverage](../artifacts/paper/headlines/analysis/seed-coverage.csv) · [Excluded attempts](../artifacts/paper/headlines/analysis/excluded-runs.csv)

For the ranking metric, retain configurations with all three seeds complete. Compare pairs within a GPU count and transfer size, excluding pairs tied in either actual or predicted latency. The original replay contains 814 configurations and orders 26,150 of 29,799 comparable pairs correctly. The per-workload counts are written to `analysis/ranking-by-workload.csv`.

For G1 the numerator is the selected GLM-5.2 LPDDR5X point with 46 pool nodes and disaggregated prefill/decode on `topo027`. The no-pool endpoint is the selected `topo028` design. The frozen serving model recomputes both endpoints from the recipes. Verification checks their identities, measurements and gain ratios against the Fig. 14 frontier selection. The manuscript prose describes an HBF colocated design. [Recipes](../configs/ae/historical-claims.json) · [Frontier endpoints](../artifacts/paper/fig14/g1-selected.csv)

The outputs are `runs/paper/headlines/TWO_CLAIMS_REPORT.md`, `verification.json`, `analysis/`, `g1/` and the native logs in `surrogate/`. Low-level stages are available via `python3 scripts/ae/reproduce_historical_claims.py --help`.
