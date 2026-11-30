# Reproducing the ProtoBridge experiments

The target manuscript is *Making Protocol Effects Explicit: LLM-to-Packet Simulation for Superpod Interconnect Exploration*. The reference measurements are in `artifacts/paper/`. Run the figure scripts below to generate measurements in `runs/paper/`. Each packet run records the local executable and its arguments in the output directory. Figures 7, 11 and 12 share a portable argument list. [Paper results](../artifacts/paper/REPORT.md) · [Packet arguments](../configs/ae/historical-surrogate-commands.json) · [Chinese instructions](../AE.md)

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

The external comparison stages use the checkouts below. In each clean checkout, select the recorded commit and initialize its submodules recursively. For ASTRA and SimAI, extract the supplied overlay at the checkout root before building. The manifest lists the overlay hashes and the individual source files. [Dependency manifest](../artifacts/paper/source/dependencies.json)

| Checkout | Commit | Usage |
|---|---|---|
| `external/astra-sim` (astra-sim/astra-sim on GitHub) | `518bd513ae110428cd62eb60efc0f3993fd53c70` | Fig. 9 analytical, ns-3 and HTSim comparisons. The csg-htsim submodule is pinned to `67cbbbb1cccdbddc400803414127d044ecd55290`. |
| `external/coreweave-nccl-tests` (coreweave/nccl-tests on GitHub) | `5df7d3a3b35458c4663fb457edd79ab5c3962644` | NVL72 hardware reference |
| `external/ns-3-ub-work` (open-usim/ns-3-ub on GitCode) | `7faa8f2fa91edc26661b5e10df87c7ade05d5929` | 8×8 UB simulator reference |
| `external/SimAI` (aliyun/SimAI on GitHub) | `f5efb5a93ea9be7db25a8843f9f7ff54044f6062` | Fig. 13 analytical CLI |

For a fresh checkout, clone the required repositories below into `external/`. Each `REV` is the full commit in the table.

```bash
git clone https://github.com/astra-sim/astra-sim.git external/astra-sim
git clone https://github.com/coreweave/nccl-tests.git external/coreweave-nccl-tests
git clone https://gitcode.com/open-usim/ns-3-ub.git external/ns-3-ub-work
git clone https://github.com/aliyun/SimAI.git external/SimAI
```

Run `git -C external/NAME checkout REV` and `git -C external/NAME submodule update --init --recursive` for each required checkout, substituting the directory name and commit. After the submodules are ready, apply the source overlays from the artifact root:

```bash
tar -xzf artifacts/paper/source/dependency-astra-overlay.tar.gz -C external/astra-sim
tar -xzf artifacts/paper/source/dependency-simai-overlay.tar.gz -C external/SimAI
```

The recorded ASTRA environment used protobuf 3.21.12 and Boost. From the ASTRA checkout, run `bash build/astra_analytical/build.sh -t congestion_aware`, `bash build/astra_htsim/build.sh`, and `bash build/astra_ns3/build.sh -c` (MPI required). Build SimAI with `./scripts/build.sh -c analytical` in its checkout. In ns-3-UB build the `ub-quick-example` target using its ns-3 wrapper. The expected executable is `build/src/unified-bus/examples/ns3.44-ub-quick-example-default`. Set `AE_UB_ROOT` or `AE_SIMAI_ROOT` to use other checkout locations.

## Run an individual experiment

After installation, run these commands from `scripts/ae/figures/`. All paths in the output column are relative to `runs/paper/` at the repository root. Supply `--output /absolute/path` to use another directory. Start in an empty results directory for a fresh measurement. Hardware scans and experiment recipes are bundled. The manuscript PDF is unnecessary. [Artifact appendix](ae.tex)

| Paper result | Command and computation | Output to inspect |
|---|---|---|
| Fig. 6, fabric mechanisms | `python fig06.py` runs the native microbenchmarks, operation sweep and contention benchmark, then evaluates the single and joint formulas. | `mechanisms/formula-validation.csv`, `mechanisms/joint_validation.csv`, `mechanisms/joint-mape.json` |
| Figs. 7, 11 and 12, packet acquisition | `python surrogate_packets.py --workers 24` compiles the recorded native source and runs all 2,640 seeded commands. Complete seed latencies are averaged per configuration. | `surrogate-figures/packets/{commands.json,runs.csv,execution.json}`, `surrogate-figures/{allreduce,alltoall}.csv` |
| Fig. 7, AllReduce MAPE | After acquisition, `python fig07.py` evaluates the latency-bandwidth and surrogate formulas and groups the absolute percentage errors by algorithm and transfer size. | `fig07/algo.csv`, `fig07/data_size.csv` |
| Fig. 9, four platforms | `python fig09.py` runs 693 H200 simulations, C500/NVL72 calibration, both UB simulators and three ASTRA-sim backends. External dependencies are listed above. | `h200/details.csv`, `ub/paired-latencies.csv`, `baselines/astra/calibrated.csv`, `figures/fidelity-summary.json` |
| Fig. 10, H200 and PEX | `python fig10.py` pairs two simulated H200 curves with hardware and runs the 4 MiB tree AllReduce ablation, ten seeds per control. | `fig10/h200-curves.csv`, `fig10/ablation-seeds.csv`, `fig10/ablation-medians.csv` |
| Fig. 11, surrogate error and ranking | After acquisition, `python fig11.py` predicts the FEC-enabled configurations, ranks designs within GPU-count/size groups and measures global ordering over comparable pairs. | `fig11/predictions.csv`, `fig11/ranks.csv`, `fig11/summary.json` |
| Fig. 12, model comparison | After acquisition, `python fig12.py` fits RF, XGBoost and MLP on the original grouped 80/20 split, refits five leave-group-out experiments and searches the simulation budget needed to select the fastest design. | `fig12/split.csv`, `fig12/test-predictions.csv`, `fig12/accuracy.csv`, `fig12/holdouts.csv`, `fig12/budgets.csv`, `fig12/budget-summary.csv` |
| Fig. 13, end-to-end serving | `python fig13.py` runs the SimAI analytical CLI and the serving surrogate, then compares nine TP/batch pairs. | `simai/e2e.csv`, `simai/summary.json` |
| Fig. 14, pool frontier | `python fig14.py` searches the frozen model’s original candidate table for all three workloads, optimizes parallelism and selects the G1 endpoints from the measured designs and frontier. Per-partition commands and raw outcomes are in `fig14/search/`. Stored points are used for verification after selection. | `fig14/designs.csv`, `fig14/frontier.csv`, `fig14/sweep-summary.json`, `fig14/g1-selected.csv` |
| Fig. 16, HBF sensitivity | `python fig16.py` evaluates eight read-bandwidth values and nine fixed latencies for the released GLM-5.2 design. | `fig16/sensitivity.csv` |
| Fig. 17, CPO operations | `python fig17.py` runs 27 operations on ten link profiles with three seeds. It checks the measured latency and retransmission count for every run. | `cpo/paper-operations/runs.csv`, `cpo/operations/operation_summary.csv`, `cpo/operations/summary.json` |

Use the same output root for acquisition and its consumers. For example, starting at the repository root:

```bash
cd scripts/ae/figures
python surrogate_packets.py --workers 24
python fig07.py
python fig11.py
python fig12.py
```

## Comparing the measurements

The archive includes one reference CSV for all ten figure experiments. Filter its `figure` column, open the file named in `output_file` under your run directory, and compare the value for the same `configuration` and `metric`. For JSON summaries, `configuration` gives the path to the group and `metric` gives the field name. For example, after running Fig. 16, compare `normalized_interactivity` at `sweep=bandwidth, value=200.0` with the corresponding row of `fig16/sensitivity.csv`. The reference values come from the authors’ AE runs. The figure notes below document differences from the manuscript. [Reference measurements](../artifacts/paper/figure-results.csv)

The full suite writes `runs/paper/figure-results.csv` with the same columns. Rows marked `suite` include the published value, the measured value and their agreement at the paper’s printed precision for the selected metrics in `results.csv`. To export just one completed figure in the same format, run `python scripts/ae/reproduce.py figure-results --figure 12` from the repository root. This writes `runs/paper/fig12/figure-results.csv`. Pass the same `--output` directory used for the experiment.

- **Figs. 6 and 9.** The joint credit/contention and credit/retry MAPE values round to 0.01% and 7.2%. The Fig. 9 ProtoBridge MAPE values for H200, C500, NVL72 and UB round to 17.76%, 10.33%, 1.76% and 2.77%. UB uses an independent simulator reference. Raw external coverage is in `baselines/astra/matrix.csv` and `ub/reference/details.csv`.
- **Figs. 7, 11 and 12.** The acquisition uses source `333fcc8f` and a 300-second per-command timeout. The 24-worker replay completed 2,531 jobs, recorded 91 timeouts and 18 process errors, and yielded 631 AllReduce and 218 AllToAll configurations. Ring surrogate MAPE was 11.20% versus 10.6% printed. Fig. 11 uses the FEC-enabled subset of the author's analysis. All 640 simulated and predicted latency pairs match the original Fig. 11(a) scatter data at the export precision of 0.01 µs. These configurations give 12.15% MAPE, 23.65% P95 error and 192,516 correctly ordered pairs out of 199,988 comparable pairs. The manuscript reports 34.9% P95 across its full evaluation.
- **Fig. 12(a).** The released analysis sorts configuration families and shuffles them with seed 42. Its first 80% of families form the training set. Credit variants stay together, and the original training-row order is retained. This gives 682 training and 167 test configurations. Held-out MAPEs for the surrogate, latency-bandwidth, RF, XGBoost and MLP are 13.43%, 60.59%, 30.73%, 38.44% and 18.29%. The MLP bar in Fig. 12(a) is approximately 18.4%. The manuscript prose describes five-fold evaluation and gives 28.3% for MLP. The script saves every split assignment and each held-out prediction. In `fig12/accuracy.csv`, `original_mape_pct` and `matches_original_2dp` compare each new fit with the retained output of the authors’ script. [Original output](../artifacts/paper/fig12/plotdata_panel_a.csv)
- **Fig. 12(b,c).** The holdout experiments train separately on the remaining configurations for each excluded group. The minimum mean simulation budgets guaranteeing the optimum for every recovered workload are 31.59% (surrogate) and 99.21% (latency-bandwidth).
- **Figs. 10, 13 and 14.** The full 4 MiB tree configuration gives 537.9 µs. Disabling retry also gives 537.9 µs, compared with 488.6 µs printed for that ablation. The nine SimAI comparisons yield 4.54% TTFT, 7.89% TPOT and 6.84% throughput MAPE. The Fig. 14 endpoint gains both round to 1.31×. The replay recovers all 30 frontier points across the three models. The original search yields 1,300,231 feasible configurations and retains 5,945 optimized points.
- **Figs. 16 and 17.** Normalize Fig. 16 to 3,200 GB/s/node and 20 µs on the released 46-node HBF configuration. At 200 GB/s/node the recomputed normalized interactivity is 0.899, versus approximately 0.742 in the published curve. Fig. 17 checks 810 latencies and retransmission counts. The original operator table is used for configurations and verification. [Operator records](../configs/results/case2_cpo_operation_validation/raw_runs.csv)

Figures 2–5 and 8 are diagrams. Figure 15 illustrates a serving timeline whose source event trace is unavailable. The final per-cell selections for Figure 18 and Table V are also unavailable. The artifact includes their published numbers as references. [Figure 18](../artifacts/paper/published/fig18.csv) · [Table V](../artifacts/paper/published/table-v.csv)

## Run the full simulator workflow

From the repository root:

```bash
AE_WORKERS=16 scripts/ae/run_full.sh
```

The driver runs the measurements above, the headline estimator, native regression checks and runtime measurements. Inspect `runs/paper/REPORT.md`, `runs/paper/results.csv` and each experiment's raw tables. A failed stage records its status in `runs/paper/status/`. To resume, set `AE_RESUME=1` and pass the same output directory. Individual figure scripts also reuse completed native jobs with matching commands and executable fingerprints when rerun in the same directory.

## Overall surrogate accuracy and Figure 14 gain

To run just these two measurements, use the following command from the repository root. It builds the frozen simulator, executes the recorded packet simulations with a 300-second timeout per job and evaluates both serving configurations. Add `--resume` to continue an interrupted run.

```bash
python3 scripts/ae/reproduce.py paper-claims --workers 32
```

For surrogate MAPE, average the completed seeds for each configuration, then weight each configuration equally. The reference replay gives 13.3867% over 828 configurations. The paper reports 860. For ranking, use only configurations with three completed seeds. Compare pairs with the same GPU count and transfer size and exclude ties in either measured or predicted latency. The reference replay orders 26,150 of 29,799 pairs correctly (87.75%). New runs write per-workload counts to `runs/paper/headlines/analysis/ranking-by-workload.csv`. [Seed coverage](../artifacts/paper/headlines/analysis/seed-coverage.csv) · [Excluded runs](../artifacts/paper/headlines/analysis/excluded-runs.csv) · [Metric definitions and counts](../artifacts/paper/headlines/analysis/surrogate-summary.json)

For Figure 14, divide the interactivity and throughput of the selected GLM-5.2 design with an LPDDR5X pool and disaggregated serving (`topo027`) by those of the no-pool frontier design (`topo028`). The figure's arrow uses these endpoints. The manuscript text describes a colocated HBF design. The replay writes both endpoints and their ratios to `runs/paper/headlines/g1/g1-summary.json`. [Serving configurations](../configs/ae/historical-claims.json) · [Figure 14 endpoints](../artifacts/paper/fig14/g1-selected.csv) · [Reference gains](../artifacts/paper/headlines/g1/g1-summary.json)
