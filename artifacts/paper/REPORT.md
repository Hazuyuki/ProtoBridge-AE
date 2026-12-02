# Paper results

The paper column uses values printed in the manuscript. The measured column uses the experiment outputs linked in each row.

| Measurement | Paper | Measured | Evidence |
|---|---:|---:|---|
| Fig. 6 credit with contention MAPE (%) | 0.01 | 0.013414853 | [joint_validation.csv](mechanisms/joint_validation.csv) |
| Fig. 6 credit with retry MAPE (%) | 7.2 | 7.2248438 | [joint_validation.csv](mechanisms/joint_validation.csv) |
| Fig. 7 RING latency-bandwidth MAPE (%) | 72.9 | 72.865866 | [algo.csv](fig07/algo.csv) |
| Fig. 7 RING surrogate MAPE (%) | 10.6 | 10.560898 | [algo.csv](fig07/algo.csv) |
| Fig. 7 TREE latency-bandwidth MAPE (%) | 36.9 | 36.870277 | [algo.csv](fig07/algo.csv) |
| Fig. 7 TREE surrogate MAPE (%) | 15.1 | 15.147594 | [algo.csv](fig07/algo.csv) |
| Fig. 7 NVLS latency-bandwidth MAPE (%) | 58.5 | 58.519861 | [algo.csv](fig07/algo.csv) |
| Fig. 7 NVLS surrogate MAPE (%) | 9.7 | 9.7188137 | [algo.csv](fig07/algo.csv) |
| Fig. 7 4096 bytes latency-bandwidth MAPE (%) | 41.1 | 41.115608 | [data_size.csv](fig07/data_size.csv) |
| Fig. 7 4096 bytes surrogate MAPE (%) | 9.1 | 9.1458773 | [data_size.csv](fig07/data_size.csv) |
| Fig. 7 65536 bytes latency-bandwidth MAPE (%) | 43.3 | 43.272594 | [data_size.csv](fig07/data_size.csv) |
| Fig. 7 65536 bytes surrogate MAPE (%) | 7.1 | 7.0537584 | [data_size.csv](fig07/data_size.csv) |
| Fig. 7 1048576 bytes latency-bandwidth MAPE (%) | 27.2 | 27.187044 | [data_size.csv](fig07/data_size.csv) |
| Fig. 7 1048576 bytes surrogate MAPE (%) | 14.0 | 14.018283 | [data_size.csv](fig07/data_size.csv) |
| Fig. 7 16777216 bytes latency-bandwidth MAPE (%) | 74.2 | 74.155635 | [data_size.csv](fig07/data_size.csv) |
| Fig. 7 16777216 bytes surrogate MAPE (%) | 17.9 | 17.9278 | [data_size.csv](fig07/data_size.csv) |
| Fig. 7 268435456 bytes latency-bandwidth MAPE (%) | 98.2 | 98.204613 | [data_size.csv](fig07/data_size.csv) |
| Fig. 7 268435456 bytes surrogate MAPE (%) | 11.3 | 11.251118 | [data_size.csv](fig07/data_size.csv) |
| Fig. 9 H200 MAPE (%) | 17.76 | 17.757112 | [fidelity-summary.json](figures/fidelity-summary.json) |
| Fig. 9 H200 best ASTRA backend MAPE (%) | 52.01 | 52.005021 | [fidelity-summary.json](figures/fidelity-summary.json) |
| Fig. 9 C500 MAPE (%) | 10.33 | 10.330719 | [fidelity-summary.json](figures/fidelity-summary.json) |
| Fig. 9 C500 best ASTRA backend MAPE (%) | 28.85 | 28.851935 | [fidelity-summary.json](figures/fidelity-summary.json) |
| Fig. 9 NVL72 MAPE (%) | 1.76 | 1.7600701 | [fidelity-summary.json](figures/fidelity-summary.json) |
| Fig. 9 NVL72 best ASTRA backend MAPE (%) | 15.62 | 15.617778 | [fidelity-summary.json](figures/fidelity-summary.json) |
| Fig. 9 UB MAPE (%) | 2.77 | 2.7702255 | [fidelity-summary.json](figures/fidelity-summary.json) |
| Fig. 9 UB best ASTRA backend MAPE (%) | 18.49 | 18.486917 | [fidelity-summary.json](figures/fidelity-summary.json) |
| Fig. 11(a) MAPE (%) | 12.2 | 12.154656 | [summary.json](fig11/summary.json) |
| Fig. 11(a) 95th percentile absolute percentage error (%) | 23.7 | 23.651022 | [summary.json](fig11/summary.json) |
| Section V-C surrogate MAPE, successful-seed configuration means (%) | 13.4 | 13.386712 | [surrogate-summary.json](headlines/analysis/surrogate-summary.json) |
| Surrogate within-task ranking, three complete seeds (%) | 87.8 | 87.754623 | [predictions.csv](headlines/analysis/predictions.csv) |
| Fig. 12(a) Surrogate MAPE (%) | 13.4 | 13.434623 | [accuracy.csv](fig12/accuracy.csv) |
| Fig. 12(a) Latency-bandwidth MAPE (%) | 60.6 | 60.592101 | [accuracy.csv](fig12/accuracy.csv) |
| Fig. 12(a) Random forest MAPE (%) | 30.7 | 30.729418 | [accuracy.csv](fig12/accuracy.csv) |
| Fig. 12(a) XGBoost MAPE (%) | 38.4 | 38.436677 | [accuracy.csv](fig12/accuracy.csv) |
| Fig. 12(c) Latency-bandwidth simulation budget (%) | 99.2 | 99.206521 | [budget-summary.csv](fig12/budget-summary.csv) |
| Fig. 12(c) Surrogate simulation budget (%) | 31.6 | 31.591196 | [budget-summary.csv](fig12/budget-summary.csv) |
| Fig. 13 minimum MAPE across serving metrics (%) | 4.5 | 4.5397195 | [e2e.csv](simai/e2e.csv) |
| Fig. 13 maximum MAPE across serving metrics (%) | 7.9 | 7.8888968 | [e2e.csv](simai/e2e.csv) |
| Fig. 14 G1 interactivity_per_s gain (×) | 1.31 | 1.3057397 | [g1-summary.json](headlines/g1/g1-summary.json) |
| Fig. 14 G1 tgs_tok_s gain (×) | 1.31 | 1.3057397 | [g1-summary.json](headlines/g1/g1-summary.json) |

All Figure 17 latencies and packet counters match the reference. [Operation summary](cpo/operations/summary.json)

The overall surrogate error uses completed seeds. [Seed coverage](headlines/analysis/seed-coverage.csv) · [Excluded attempts](headlines/analysis/excluded-runs.csv)

## Further per-figure measurements

- [Fig. 7 simulated and predicted latencies](fig07/predictions.csv)
- [Fig. 7 MAPE by algorithm](fig07/algo.csv)
- [Fig. 7 MAPE by payload size](fig07/data_size.csv)
- [Fig. 11 simulated and predicted latencies](fig11/predictions.csv)
- [Fig. 11 prediction error and ranking](fig11/summary.json)
- [Fig. 12 grouped holdout errors](fig12/accuracy.csv)
- [Fig. 12 candidate budgets](fig12/budget-summary.csv)
- [Fig. 14 recomputed frontier](fig14/frontier.csv)

[Figure 6](figures/fig06.csv) · [Figure 7](figures/fig07.csv) · [Figure 9](figures/fig09.csv) · [Figure 11](figures/fig11.csv) · [Figure 12](figures/fig12.csv) · [Figure 13](figures/fig13.csv) · [Figure 14](figures/fig14.csv) · [Figure 16](figures/fig16.csv) · [Figure 17](figures/fig17.csv)
