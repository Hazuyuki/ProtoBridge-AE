# ProtoBridge

ProtoBridge is an ns-3-based simulator for studying how scale-up protocols affect collective latency and LLM serving performance. This artifact accompanies *Making Protocol Effects Explicit: LLM-to-Packet Simulation for Superpod Interconnect Exploration*. The simulations run on CPUs. The archive includes the hardware measurements used for comparison.

## Run the experiments

Follow the [installation instructions](doc/AE_REPRODUCE.md#environment) and build the [external baselines](doc/AE_REPRODUCE.md#external-baselines). From the repository root, run:

```bash
scripts/ae/run_full.sh
```

Allow about 4–5 hours with the default 16 CPU workers. The script writes one CSV per figure in `runs/paper/figures/`. Compare each file with its counterpart in `artifacts/paper/figures/`. For example, `fig12.csv` contains the model errors, ranking accuracies and simulation budgets for Figure 12. [Figure index](doc/AE_REPRODUCE.md#figure-outputs) · [Reference CSVs](artifacts/paper/figures) · [Comparison with the paper](artifacts/paper/REPORT.md)

[Artifact appendix](doc/ae.tex) · [中文指南](AE.md) · [Source licenses](LICENSE)
