# Platform latency measurements

Figure 9 compares collective latency across H200, C500, GB200 NVL72 and UB. The archive contains the H200 hardware scans under `h200-*-8gpu-*.json`, the C500 MCCL measurements and the CoreWeave NVL72 AllReduce measurements. The UB reference comes from the independent ns-3-UB simulator. [H200 scans](../../../../src/gpu-cluster/configs/reference/) · [C500 measurements](reference/c500_mccl_bus_bandwidth.csv) · [NVL72 measurements](reference/coreweave_gb200_nvl72_allreduce.csv)

After building the [external baselines](../../../AE_REPRODUCE.md#external-baselines), run the experiment from the repository root.

```bash
python scripts/ae/figures/fig09.py
```

Compare the measurements in `runs/paper/h200/details.csv` and `runs/paper/ub/paired-latencies.csv`. The four-platform summary is in `runs/paper/figures/fidelity-summary.json`.
