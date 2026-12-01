# ProtoBridge

ProtoBridge is an ns-3-based simulator for studying how scale-up protocols affect collective latency and LLM serving performance. This artifact accompanies *Making Protocol Effects Explicit: LLM-to-Packet Simulation for Superpod Interconnect Exploration*. The simulations run on CPUs. The archive includes the hardware measurements used for comparison.

## Run the experiments

1. Follow the [installation guide](doc/AE_REPRODUCE.md#environment) to unpack the review archive or initialize a Git checkout and install the Python packages. For the full suite, also build the [external baselines](doc/AE_REPRODUCE.md#external-baselines).
2. To run one experiment, choose a command from the [figure index](doc/AE_REPRODUCE.md#run-an-individual-experiment). For example, from the repository root, run the Figure 16 memory-pool sensitivity experiment:

   ```bash
   python scripts/ae/figures/fig16.py
   ```

   Read the bandwidth and latency measurements in `runs/paper/fig16/sensitivity.csv`. For Figure 7, run `python scripts/ae/figures/fig07.py` from the repository root. For Figures 11 and 12, first run `python scripts/ae/figures/surrogate_packets.py`.
3. To run the full suite from the repository root:

   ```bash
   scripts/ae/run_full.sh
   ```

   Allow roughly 4–5 hours after setup with the default 16 CPU workers. The full suite writes `runs/paper/figure-results.csv`. For a single experiment, filter the archived CSV by figure number. [Reference CSV](artifacts/paper/figure-results.csv) · [Comparison with the paper](artifacts/paper/REPORT.md)

[Artifact appendix](doc/ae.tex) · [中文指南](AE.md) · [Source licenses](LICENSE)
