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

## 运行

ProtoBridge 的分组仿真共用仓库中的 `gpu-cluster-sim`。默认构建把可执行文件路径和 SHA-256 写入 `runs/paper/binaries.json`。采用多种随机种子的分组实验会在 `commands.json` 中记录实际运行的命令，包括分片、流控和重传参数。图 6 通过这个可执行文件的三个子命令运行微基准。

在仓库根目录运行 `python scripts/ae/figures/fig16.py` 即可计算图 16 的内存池敏感性，结果写入 `runs/paper/fig16/sensitivity.csv`。其他图的命令、输入与输出见[逐图实验索引](doc/AE_REPRODUCE.md#run-an-individual-experiment)。从仓库根目录运行 `python scripts/ae/figures/fig07.py` 可重新测量图 7 的 AllReduce 延迟。图 11、12 共用一次分组仿真，先运行 `python scripts/ae/figures/surrogate_packets.py`。

运行全套实验前，先按[外部依赖说明](doc/AE_REPRODUCE.md#external-baselines)准备比较用的模拟器，然后执行：

```bash
scripts/ae/run_full.sh
```

默认使用 16 个 CPU worker，环境准备完成后预计需 4–5 小时。单独跑一张图时，按图号筛选归档参考 CSV，通过 `output_file`、`configuration` 和 `metric` 找到同一项测量。全套实验会生成同格式的 `runs/paper/figure-results.csv`。`runs/paper/results.csv` 对照论文中印出的主要指标。可通过 `AE_WORKERS` 调整并行度，续跑时使用相同输出目录并设置 `AE_RESUME=1`。[逐图参考 CSV](artifacts/paper/figure-results.csv) · [如何核对测量结果](doc/AE_REPRODUCE.md#comparing-the-measurements)
