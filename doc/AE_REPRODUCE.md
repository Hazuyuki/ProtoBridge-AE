# Reproducing the ProtoBridge experiments

This artifact accompanies *Making Protocol Effects Explicit: LLM-to-Packet Simulation for Superpod Interconnect Exploration*. Run the suite once to produce one CSV per figure. [Artifact appendix](ae.tex) · [Chinese instructions](../AE.md)

## Environment

Use x86-64 Linux, Git LFS, Python 3.11, CMake and a C++23 compiler. The reference host used two Xeon Platinum 8358 processors, GCC 11.4 and CMake 3.22.1. Allow about one hour for setup and 4–5 hours for the experiments with the default 16 CPU workers.

**Review archive.** From the directory containing both downloaded files, run:

```bash
sha256sum -c SHA256SUMS
tar -xzf protobridge-ae.tar.gz
cd protobridge-ae
git lfs fsck --objects HEAD
```

**Git clone.** From the root of the cloned repository, run:

```bash
git lfs install --local
git lfs pull
```

From the repository root, install the Python packages:

```bash
python3.11 -m venv .venv-ae
. .venv-ae/bin/activate
python -m pip install -r scripts/ae/requirements.txt
```

## External baselines

The external comparison stages use the checkouts below. The CoreWeave hardware measurements are included as a CSV. For ASTRA-sim, apply the included backend changes before building. The manifest lists the files and their hashes. [Dependency manifest](../artifacts/paper/source/dependencies.json)

| Checkout | Commit | Usage |
|---|---|---|
| `external/astra-sim` (astra-sim/astra-sim on GitHub) | `518bd513ae110428cd62eb60efc0f3993fd53c70` | Fig. 9 analytical, ns-3 and HTSim comparisons. The csg-htsim submodule is pinned to `67cbbbb1cccdbddc400803414127d044ecd55290`. |
| `external/ns-3-ub-work` (open-usim/ns-3-ub on GitCode) | `7faa8f2fa91edc26661b5e10df87c7ade05d5929` | 8×8 UB simulator reference |
| `external/SimAI` (aliyun/SimAI on GitHub) | `f5efb5a93ea9be7db25a8843f9f7ff54044f6062` | Fig. 13 analytical CLI |

Run these commands from the artifact root:

```bash
git clone https://github.com/astra-sim/astra-sim.git external/astra-sim
git -C external/astra-sim checkout 518bd513ae110428cd62eb60efc0f3993fd53c70
git -C external/astra-sim submodule update --init --recursive
tar -xzf artifacts/paper/source/dependency-astra-overlay.tar.gz -C external/astra-sim

git clone https://gitcode.com/open-usim/ns-3-ub.git external/ns-3-ub-work
git -C external/ns-3-ub-work checkout 7faa8f2fa91edc26661b5e10df87c7ade05d5929
git -C external/ns-3-ub-work submodule update --init --recursive

git clone https://github.com/aliyun/SimAI.git external/SimAI
git -C external/SimAI checkout f5efb5a93ea9be7db25a8843f9f7ff54044f6062
git -C external/SimAI submodule update --init --recursive
```

The ASTRA-sim build uses Boost, protobuf 3.21.12 (compiler and C++ library) and MPI. Its workload generator uses the Python protobuf package in the artifact requirements. Build the external simulators from the artifact root:

```bash
(cd external/astra-sim && bash build/astra_analytical/build.sh -t congestion_aware)
(cd external/astra-sim && bash build/astra_htsim/build.sh)
(cd external/astra-sim && bash build/astra_ns3/build.sh -c)
(cd external/SimAI && ./scripts/build.sh -c analytical)
(cd external/ns-3-ub-work && ./ns3 configure --enable-examples && ./ns3 build src/unified-bus/examples/ub-quick-example)
```

The ns-3-UB executable is `build/src/unified-bus/examples/ns3.44-ub-quick-example-default` inside that checkout. Use `AE_UB_ROOT` or `AE_SIMAI_ROOT` for alternative checkout locations.

## Run the experiments

After building the external baselines, run this command from the repository root:

```bash
scripts/ae/run_full.sh
```

The default output directory is `runs/paper/`. Pass a directory as the first argument to change it. Set `AE_WORKERS` to change the default of 16 CPU workers. To resume an interrupted run, use the same directory and set `AE_RESUME=1`. The script records stage status in `status/` and the packet simulator's path and SHA-256 in `binaries.json`. Each packet batch records its commands, logs and measured latencies.

## Figure outputs

Open the figure CSV under `runs/paper/figures/`. The links below open the matching reference CSVs. To select a source within a figure CSV, filter the `output_file` column by one of the exact paths in the last column. Each path is relative to the output directory passed to `run_full.sh` (default `runs/paper/`).

| Figure | Experiment | Figure CSV (reference link) | `output_file` values |
|---|---|---|---|
| 6 | Fabric mechanisms, contention and retry | [fig06.csv](../artifacts/paper/figures/fig06.csv) | `mechanisms/formula-validation.csv`<br>`mechanisms/formula-ablation.csv`<br>`mechanisms/contention.csv`<br>`mechanisms/joint_validation.csv`<br>`mechanisms/joint-mape.json` |
| 7 | AllReduce latency prediction error by algorithm and payload size | [fig07.csv](../artifacts/paper/figures/fig07.csv) | `fig07/algo.csv`<br>`fig07/data_size.csv`<br>`fig07/predictions.csv` |
| 9 | Collective latency on H200, C500, NVL72 and UB, including ASTRA-sim comparisons | [fig09.csv](../artifacts/paper/figures/fig09.csv) | `figures/fidelity-summary.json`<br>`h200/details.csv`<br>`platforms/c500/details.csv`<br>`platforms/nvl72/details.csv`<br>`ub/paired-latencies.csv`<br>`baselines/astra/calibrated.csv` |
| 11 | Surrogate latency error and ranking for FEC-enabled designs | [fig11.csv](../artifacts/paper/figures/fig11.csv) | `fig11/predictions.csv`<br>`fig11/ranks.csv`<br>`fig11/summary.json` |
| 12 | Model comparisons, held-out workloads and packet simulation budgets | [fig12.csv](../artifacts/paper/figures/fig12.csv) | `fig12/accuracy.csv`<br>`fig12/test-predictions.csv`<br>`fig12/holdouts.csv`<br>`fig12/budgets.csv`<br>`fig12/budget-summary.csv` |
| 13 | End-to-end serving estimates using SimAI and ProtoBridge | [fig13.csv](../artifacts/paper/figures/fig13.csv) | `simai/e2e.csv`<br>`simai/summary.json` |
| 14 | Memory-pool design search, frontier and G1 throughput gain | [fig14.csv](../artifacts/paper/figures/fig14.csv) | `fig14/designs.csv`<br>`fig14/frontier.csv`<br>`fig14/g1-selected.csv`<br>`headlines/g1/g1-summary.json` |
| 16 | Sensitivity to high-bandwidth flash read bandwidth and access latency | [fig16.csv](../artifacts/paper/figures/fig16.csv) | `fig16/sensitivity.csv` |
| 17 | Serving operation latency and retransmissions under optical-link profiles | [fig17.csv](../artifacts/paper/figures/fig17.csv) | `cpo/operations/operation_summary.csv`<br>`cpo/operations/summary.json` |

For example, open `runs/paper/figures/fig13.csv` and select rows where `output_file` equals `simai/e2e.csv` to read the per-configuration serving measurements. To open the source table directly, use `runs/paper/simai/e2e.csv`.

Figure 7 runs its AllReduce packet simulations. Figures 11 and 12 share a separate batch of AllReduce and AllToAll simulations. Figure 9 reruns ProtoBridge, ns-3-UB and the ASTRA-sim backends and reads the hardware measurements from the archive.

## Comparing the measurements

Open the generated and reference CSVs for the same figure. Each row identifies the underlying output file, configuration and metric. Compare the `value` column for matching rows. For selected values printed in the paper, `runs/paper/results.csv` lists the paper value and the measured value side by side. [Archived paper comparison](../artifacts/paper/results.csv)

The archive also includes the reference tables for [Figure 18](../artifacts/paper/published/fig18.csv) and [Table V](../artifacts/paper/published/table-v.csv).
