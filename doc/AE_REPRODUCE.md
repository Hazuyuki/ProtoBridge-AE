# Reproducing the ProtoBridge experiments

The target manuscript is *Making Protocol Effects Explicit: LLM-to-Packet Simulation for Superpod Interconnect Exploration*. The reference measurements are in `artifacts/paper/`. Run the figure scripts below to generate measurements in `runs/paper/`. Each packet run records the local executable and its arguments in the output directory. Figure 7 runs AllReduce. Figures 11 and 12 share a separate acquisition of AllReduce and AllToAll latencies. [Paper results](../artifacts/paper/REPORT.md) · [Packet arguments](../configs/ae/surrogate-commands.json) · [Chinese instructions](../AE.md)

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

## Run an individual experiment

All ProtoBridge packet simulations use the same `gpu-cluster-sim` executable in the selected output directory. With the default output, `runs/paper/binaries.json` lists its path and SHA-256. Each seeded packet experiment writes the complete arguments to `commands.json` and fingerprints its executable and shared libraries in `executable-provenance.json`. Figure 6 invokes the same executable with the `validate-mechanisms`, `validate-joint-mechanisms` and `validate-contention` subcommands.

The H200 recipes specify how the sender stripes payloads and when the receiver returns credits. The optical experiments and the packet acquisition for Figures 11 and 12 specify ACK handling, ring step dependencies and switch queue behavior. The exact settings are in the [H200 recipes](../artifacts/paper/h200/recipes.json) and [packet experiment parameters](../scripts/ae/packet_parameters.py).

After installation, run these commands from `scripts/ae/figures/`. All paths in the output column are relative to `runs/paper/` at the repository root. Supply `--output /absolute/path` to use another directory. Start in an empty results directory for a fresh measurement. The archive includes the hardware measurements and experiment recipes. [Artifact appendix](ae.tex)

| Paper result | Command and computation | Output to inspect |
|---|---|---|
| Fig. 6, fabric mechanisms | `python fig06.py` runs mechanism microbenchmarks and tree AllReduce simulations across payload sizes, credit limits and FEC settings. It compares measured values with the single- and joint-mechanism formulas. | `mechanisms/formula-validation.csv`, `mechanisms/joint_validation.csv`, `mechanisms/joint-mape.json` |
| Fig. 7, AllReduce MAPE | `python fig07.py` runs the AllReduce packet simulations and evaluates both latency models against the mean latency of each configuration. | `fig07/algo.csv`, `fig07/data_size.csv` |
| Fig. 9, four platforms | `python fig09.py` runs the H200 simulations, C500/NVL72 calibration, both UB simulators and three ASTRA-sim backends. External dependencies are listed above. | `h200/details.csv`, `ub/paired-latencies.csv`, `baselines/astra/calibrated.csv`, `figures/fidelity-summary.json` |
| Figs. 11 and 12, packet acquisition | `python surrogate_packets.py --workers 24` builds the repository simulator and runs the seeded AllReduce and AllToAll commands. Complete seed latencies are averaged per configuration. | `surrogate-figures/packets/{commands.json,runs.csv,execution.json}`, `surrogate-figures/{allreduce,alltoall}.csv` |
| Fig. 11, surrogate error and ranking | After acquisition, `python fig11.py` predicts the FEC-enabled configurations, ranks designs within GPU-count/size groups and measures global ordering over comparable pairs. | `fig11/predictions.csv`, `fig11/ranks.csv`, `fig11/summary.json` |
| Fig. 12, model comparison | After acquisition, `python fig12.py` trains random forest, XGBoost and MLP models on a grouped 80/20 split, evaluates held-out workload groups and measures the fraction of candidates needed to find the fastest design. | `fig12/split.csv`, `fig12/test-predictions.csv`, `fig12/accuracy.csv`, `fig12/holdouts.csv`, `fig12/budgets.csv`, `fig12/budget-summary.csv` |
| Fig. 13, end-to-end serving | `python fig13.py` runs SimAI and the ProtoBridge surrogate on prefill and decode AllReduce operations. The serving model uses each set of latencies to compute TTFT, TPOT and throughput. | `simai/e2e.csv`, `simai/summary.json` |
| Fig. 14, pool frontier | `python fig14.py` evaluates memory-pool designs with the serving model, optimizes parallelism and selects the GLM-5.2 G1 design and its no-pool baseline. Per-partition commands and results are in `fig14/search/`. | `fig14/designs.csv`, `fig14/frontier.csv`, `fig14/sweep-summary.json`, `fig14/g1-selected.csv` |
| Fig. 16, HBF sensitivity | `python fig16.py` varies read bandwidth and access latency for the GLM-5.2 high-bandwidth flash pool. | `fig16/sensitivity.csv` |
| Fig. 17, CPO operations | `python fig17.py` runs the serving operations on each link profile with three seeds. It checks the measured latency and retransmission count for every run. | `cpo/paper-operations/runs.csv`, `cpo/operations/operation_summary.csv`, `cpo/operations/summary.json` |

Figure 7 reruns the seeds used in the published AllReduce means. Its transport buffers outgoing NVLS inputs for retry and uses a finite retry buffer without a backing source. Individual simulator outcomes are in `fig07/packets/runs.csv`. Each row in `fig07/predictions.csv` gives a configuration’s simulated mean, both model predictions and their absolute percentage errors (`*_ape_pct`). The two panel tables average those errors by algorithm or payload size (`*_mape_pct`). To recalculate both panels from the authors’ per-seed measurements, run the following from the repository root.

```bash
python scripts/ae/figures/fig07.py --packet-runs artifacts/paper/fig07/packet-runs.csv --output runs/fig07-recorded
```

For Figures 11 and 12, use the same output directory for all three commands. Start in the repository root.

```bash
cd scripts/ae/figures
python surrogate_packets.py --workers 24
python fig11.py
python fig12.py
```

## Comparing the measurements

The reference CSV contains the authors’ AE measurements. Filter by `figure`, open the listed `output_file` in your run directory and compare the `value` for the same `configuration` and `metric`. For JSON output, `configuration` identifies the group and `metric` identifies the field. [Reference CSV](../artifacts/paper/figure-results.csv)

The full suite writes `runs/paper/figure-results.csv` in the same format. For a single completed experiment, run the following from the repository root, substituting the figure number and the output directory you used:

```bash
python scripts/ae/reproduce.py figure-results --figure 12 --output runs/paper
```

For Fig. 12, this writes `runs/paper/fig12/figure-results.csv`. To compare selected metrics with the values printed in the paper, use the `paper` and `measured` columns in `runs/paper/results.csv`. [Archived comparison](../artifacts/paper/results.csv)

Fig. 18 and Table V are available as reference tables. [Figure 18](../artifacts/paper/published/fig18.csv) · [Table V](../artifacts/paper/published/table-v.csv)

## Run the full simulator workflow

From the repository root:

```bash
AE_WORKERS=16 scripts/ae/run_full.sh
```

The full suite writes its report to `runs/paper/REPORT.md` and the per-figure measurements to `runs/paper/figure-results.csv`. A failed stage records its status in `runs/paper/status/`. To resume, set `AE_RESUME=1` and pass the same output directory. Individual figure scripts also reuse completed native jobs with matching commands and executable fingerprints when rerun in the same directory.

## Overall surrogate accuracy and Figure 14 gain

To run just these two measurements, use the following command from the repository root. It builds the repository simulator, executes the recorded packet simulations with a 300-second timeout per job and evaluates both serving configurations. Add `--resume` to continue an interrupted run.

```bash
python3 scripts/ae/reproduce.py paper-claims --workers 32
```

Surrogate MAPE weights each configuration equally after averaging its completed seeds. Ranking uses configurations with three completed seeds, compares pairs with the same GPU count and transfer size, and omits ties. The analysis writes `surrogate-summary.json`, `ranking-by-workload.csv` and the seed records under `runs/paper/headlines/analysis/`. [Seed coverage](../artifacts/paper/headlines/analysis/seed-coverage.csv) · [Excluded runs](../artifacts/paper/headlines/analysis/excluded-runs.csv)

For Fig. 14, the script divides the GLM-5.2 pooled design’s throughput and interactivity by the corresponding no-pool values. It writes both designs and their ratios to `runs/paper/headlines/g1/g1-summary.json`. [Serving configurations](../configs/ae/surrogate-and-g1.json) · [Selected designs](../artifacts/paper/fig14/g1-selected.csv)
