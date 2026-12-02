# ProtoBridge 论文实验复现

ProtoBridge 在 Linux CPU 上运行。归档内提供 H200、C500、NVL72 的硬件测量，以及 UB 的模拟器参考数据。[论文附录](doc/ae.tex) · [参考结果](artifacts/paper/REPORT.md)

## 安装

使用评审归档时，把 `protobridge-ae.tar.gz` 和 `SHA256SUMS` 放在同一目录，执行：

```bash
sha256sum -c SHA256SUMS
tar -xzf protobridge-ae.tar.gz
cd protobridge-ae
git lfs fsck --objects HEAD
```

如果通过 Git 克隆仓库，则在仓库根目录执行 `git lfs install --local` 和 `git lfs pull`。然后使用 Python 3.11 安装依赖：

```bash
python3.11 -m venv .venv-ae
. .venv-ae/bin/activate
python -m pip install -r scripts/ae/requirements.txt
```

## 运行与核对

按[外部依赖说明](doc/AE_REPRODUCE.md#external-baselines)构建 ASTRA-sim、ns-3-UB 和 SimAI，然后在仓库根目录运行：

```bash
scripts/ae/run_full.sh
```

默认使用 16 个 CPU worker，安装完成后约需 4–5 小时。可用 `AE_WORKERS` 调整并行度。中断后，用相同的输出目录并设置 `AE_RESUME=1` 即可续跑。

每张图的结果写入 `runs/paper/figures/`，同名参考 CSV 位于 `artifacts/paper/figures/`。按 `output_file`、`configuration` 和 `metric` 对齐两份 CSV，再比较 `value` 列。`runs/paper/results.csv` 另列部分论文指标的报告值和实测值。

下表列出每张图的 `output_file` 列可用于筛选的完整取值。这些路径相对于运行输出目录，默认为 `runs/paper/`。例如，打开 `runs/paper/figures/fig13.csv`，筛选 `output_file` 等于 `simai/e2e.csv` 的行即可查看各配置的端到端 serving 指标。要直接打开对应的源表，路径是 `runs/paper/simai/e2e.csv`。向 `run_full.sh` 传入自定义输出目录时，将上述路径中的 `runs/paper/` 替换为该目录即可。

| 图 | 逐图 CSV（链接为归档参考值） | `output_file` 取值 |
|---|---|---|
| 6 | [fig06.csv](artifacts/paper/figures/fig06.csv) | `mechanisms/formula-validation.csv`<br>`mechanisms/formula-ablation.csv`<br>`mechanisms/contention.csv`<br>`mechanisms/joint_validation.csv`<br>`mechanisms/joint-mape.json` |
| 7 | [fig07.csv](artifacts/paper/figures/fig07.csv) | `fig07/algo.csv`<br>`fig07/data_size.csv`<br>`fig07/predictions.csv` |
| 9 | [fig09.csv](artifacts/paper/figures/fig09.csv) | `figures/fidelity-summary.json`<br>`h200/details.csv`<br>`platforms/c500/details.csv`<br>`platforms/nvl72/details.csv`<br>`ub/paired-latencies.csv`<br>`baselines/astra/calibrated.csv` |
| 11 | [fig11.csv](artifacts/paper/figures/fig11.csv) | `fig11/predictions.csv`<br>`fig11/ranks.csv`<br>`fig11/summary.json` |
| 12 | [fig12.csv](artifacts/paper/figures/fig12.csv) | `fig12/accuracy.csv`<br>`fig12/test-predictions.csv`<br>`fig12/holdouts.csv`<br>`fig12/budgets.csv`<br>`fig12/budget-summary.csv` |
| 13 | [fig13.csv](artifacts/paper/figures/fig13.csv) | `simai/e2e.csv`<br>`simai/summary.json` |
| 14 | [fig14.csv](artifacts/paper/figures/fig14.csv) | `fig14/designs.csv`<br>`fig14/frontier.csv`<br>`fig14/g1-selected.csv`<br>`headlines/g1/g1-summary.json` |
| 16 | [fig16.csv](artifacts/paper/figures/fig16.csv) | `fig16/sensitivity.csv` |
| 17 | [fig17.csv](artifacts/paper/figures/fig17.csv) | `cpo/operations/operation_summary.csv`<br>`cpo/operations/summary.json` |
