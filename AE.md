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

每张图的结果单独写入 `runs/paper/figures/`。例如，图 12 的结果是 `fig12.csv`，在 `artifacts/paper/figures/` 下有同名参考文件。按 `output_file`、`configuration` 和 `metric` 对齐两份 CSV，比较 `value` 列。`runs/paper/results.csv` 另列部分论文指标的报告值和实测值。[逐图索引](doc/AE_REPRODUCE.md#figure-outputs) · [参考 CSV](artifacts/paper/figures)
