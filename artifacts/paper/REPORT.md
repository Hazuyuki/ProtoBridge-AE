# Paper results

The [figure reference CSV](figure-results.csv) contains the point-by-point measurements for all ten figure experiments. The table below compares selected measurements with the values printed in the paper.

The archive includes individual logs for all 178 unsuccessful runs in the [surrogate exclusion table](headlines/analysis/excluded-runs.csv). In the archived run tables, an empty log field means the bundle contains the measurement only. A fresh run writes its own logs in the chosen output directory.

| Measurement | Paper | Measured | Evidence |
|---|---:|---:|---|
| Fig. 6 credit with contention MAPE (%) | 0.01 | 0.013414853 | [joint_validation.csv](mechanisms/joint_validation.csv) |
| Fig. 6 credit with retry MAPE (%) | 7.2 | 7.2248438 | [joint_validation.csv](mechanisms/joint_validation.csv) |
| Fig. 9 H200 MAPE (%) | 17.76 | 17.757112 | [fidelity-summary.json](figures/fidelity-summary.json) |
| Fig. 9 H200 best ASTRA backend MAPE (%) | 52.01 | 52.005021 | [fidelity-summary.json](figures/fidelity-summary.json) |
| Fig. 9 C500 MAPE (%) | 10.33 | 10.330719 | [fidelity-summary.json](figures/fidelity-summary.json) |
| Fig. 9 C500 best ASTRA backend MAPE (%) | 28.85 | 28.851935 | [fidelity-summary.json](figures/fidelity-summary.json) |
| Fig. 9 NVL72 MAPE (%) | 1.76 | 1.7600701 | [fidelity-summary.json](figures/fidelity-summary.json) |
| Fig. 9 NVL72 best ASTRA backend MAPE (%) | 15.62 | 15.617778 | [fidelity-summary.json](figures/fidelity-summary.json) |
| Fig. 9 UB MAPE (%) | 2.77 | 2.7702255 | [fidelity-summary.json](figures/fidelity-summary.json) |
| Fig. 9 UB best ASTRA backend MAPE (%) | 18.49 | 18.486917 | [fidelity-summary.json](figures/fidelity-summary.json) |
| Surrogate MAPE, successful-seed configuration means (%) | 13.4 | 13.386712 | [surrogate-summary.json](headlines/analysis/surrogate-summary.json) |
| Surrogate within-task ranking, three complete seeds (%) | 87.8 | 87.754623 | [predictions.csv](headlines/analysis/predictions.csv) |
| Fig. 12(a) Surrogate MAPE (%, paper text) | 13.4 | 13.43 | [plotdata_panel_a.csv](fig12/plotdata_panel_a.csv) |
| Fig. 12(a) Latency-bandwidth MAPE (%, paper text) | 60.6 | 60.59 | [plotdata_panel_a.csv](fig12/plotdata_panel_a.csv) |
| Fig. 12(a) Random forest MAPE (%, paper text) | 30.7 | 30.73 | [plotdata_panel_a.csv](fig12/plotdata_panel_a.csv) |
| Fig. 12(a) XGBoost MAPE (%, paper text) | 38.4 | 38.44 | [plotdata_panel_a.csv](fig12/plotdata_panel_a.csv) |
| Fig. 12(a) MLP MAPE (%, paper text) | 28.3 | 18.29 | [plotdata_panel_a.csv](fig12/plotdata_panel_a.csv) |
| Fig. 12(c) Surrogate simulation budget (%) | 31.6 | 31.6 | [plotdata_panel_c_summary.csv](fig12/plotdata_panel_c_summary.csv) |
| Fig. 12(c) Latency-bandwidth simulation budget (%) | 99.2 | 99.2 | [plotdata_panel_c_summary.csv](fig12/plotdata_panel_c_summary.csv) |
| Fig. 13 ttft_s MAPE (%) | 4.54 | 4.5397195 | [e2e.csv](simai/e2e.csv) |
| Fig. 13 tpot_ms MAPE (%) | 7.89 | 7.8888968 | [e2e.csv](simai/e2e.csv) |
| Fig. 13 tgs MAPE (%) | 6.84 | 6.8404549 | [e2e.csv](simai/e2e.csv) |
| Fig. 14 G1 interactivity_per_s gain (×) | 1.31 | 1.3057397 | [g1-summary.json](headlines/g1/g1-summary.json) |
| Fig. 14 G1 tgs_tok_s gain (×) | 1.31 | 1.3057397 | [g1-summary.json](headlines/g1/g1-summary.json) |

The original Fig. 12(a) grouped holdout fits 682 configurations and tests 167. Its surrogate, latency-bandwidth, RF, XGBoost and MLP MAPEs are 13.43%, 60.59%, 30.73%, 38.44% and 18.29%. The MLP bar in Fig. 12(a) is approximately 18.4% and the manuscript text gives 28.3%. The original candidate-budget summary rounds to 31.6% and 99.2%. These two reference CSVs are outputs retained from the earlier evaluation. [Original model comparison](fig12/plotdata_panel_a.csv) · [Original simulation budgets](fig12/plotdata_panel_c_summary.csv)

The surrogate estimator included 828 of 880 planned configurations. On the 814 configurations with all three seeds, the within-task ranking calculation orders 26,150 of 29,799 comparable pairs correctly (87.7546%). [Seed coverage](headlines/analysis/seed-coverage.csv) · [Excluded attempts](headlines/analysis/excluded-runs.csv)

The G1 ratios use the two endpoints of the Figure 14 frontier arrow. [Selected configurations](fig14/g1-selected.csv) · [Frontier data](fig14/frontier.csv)

Figure 17 contains 27 operations, 10 profiles and 810 completed runs. Every measured latency and packet counter agreed with the original operator table. [Measurements](cpo/paper-operations/runs.csv) · [Per-operation measurements](cpo/operations/operation_summary.csv)

Published reference values for Table V and Figures 16 and 18 are supplied in `artifacts/paper/published/`. Run `python scripts/ae/figures/fig16.py` from the repository root to evaluate the pool sensitivity sweep. The Figure 15 event trace and final Figure 18 per-cell design selections are unavailable. [Experiment commands](../../doc/AE_REPRODUCE.md#run-an-individual-experiment)
