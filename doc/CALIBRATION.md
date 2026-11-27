# Calibration Experiments — Reproducibility Guide

This document describes how to reproduce all calibration results for the GPU cluster simulator.
Each experiment compares ns-3 simulation against real NCCL/MCCL measurements on GPU hardware.

## Prerequisites

### Build the Simulator

```bash
./ns3 build
```

The binary is at `build/scratch/ns3.47-gpu-cluster-sim-default`.

### Verify Build

```bash
./build/scratch/ns3.47-gpu-cluster-sim-default --help 2>&1 | head -5
```

### Reference Data

All reference measurements are in `src/gpu-cluster/configs/reference/`:

| Hardware | Files | Source |
|----------|-------|--------|
| C550 (MetaXLink) | `c550-{collective}-{2,4,8}gpu.json` (12 files) | MCCL benchmark on C550 node |
| A800 (NVLink) | `a800-4gpu-allreduce.json` | NCCL benchmark on A800 80GB node |
| H200 (NVLink4) | `h200-{algo}-{collective}-8gpu-{proto}.json` (32 files) | NCCL benchmark on H200 node |

---

## Experiment 1: C550 Single-Node (2/4/8 GPU Fullmesh)

**Topology:** Fullmesh (each GPU has P2P link to every other GPU via MetaXLink)
**Algorithm:** fullmesh
**Fabric:** NVLink

### Calibration Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| `--bandwidth` | Per-GPU-count (see below) | Per-direction aggregate in Gbps |
| `--latency` | 500 | Link latency (ns) |
| `--startupLL` | 5000 | LL protocol startup (ns) |
| `--startupLL128` | 5000 | LL128 protocol startup (ns) |
| `--startupSIMPLE` | 10000 | SIMPLE protocol startup (ns) |
| `--startupPerGpuNs` | 750 | Per-GPU barrier overhead (ns) |
| `--llThreshold` | 8192 | LL/LL128 boundary (bytes) |
| `--ll128Threshold` | 131072 | LL128/SIMPLE boundary (bytes) |
| `--sprayChunkSize` | 4096 | Spraying chunk size (bytes) |

**Bandwidth per GPU count** (aggregate GB/s per direction):

| numGpus | Aggregate BW | Per-link BW | Bandwidth Gbps (CLI) |
|---------|-------------|-------------|---------------------|
| 2 | 87 GB/s | 87 | 696 |
| 4 | 135 GB/s | 45 | 360 |
| 8 | 265 GB/s | ~37.9 | 303 |

**AlltoAll overrides** (concurrent mode has lower effective BW):

| numGpus | Aggregate BW | Bandwidth Gbps |
|---------|-------------|----------------|
| 2 | 47 GB/s | 376 |
| 8 | 229 GB/s | 1832 |

### Run a Single Simulation

```bash
BIN=./build/scratch/ns3.47-gpu-cluster-sim-default

# Example: C550 4-GPU AllReduce, 1MB
$BIN --topology=fullmesh --collective=allreduce --algorithm=fullmesh \
  --numGpus=4 --dataSize=1048576 \
  --bandwidth=360 --latency=500 \
  --startupLL=5000 --startupLL128=5000 --startupSIMPLE=10000 \
  --startupPerGpuNs=750 --llThreshold=8192 --ll128Threshold=131072 \
  --sprayChunkSize=4096 \
  --protocolModel=ns3::NcclProtocolModel --fabricType=NVLink
```

### Generate Figures

```bash
python3 doc/draw_c550_figures.py
```

Outputs: `doc/c550-figures/c550-{collective}-{numGpus}gpu-fullmesh.png` (12 figures)

### Expected Results

| Collective | 2-GPU | 4-GPU | 8-GPU |
|-----------|-------|-------|-------|
| AllReduce | 11.9% | 15.3% | 18.3% |
| AllGather | 11.0% | 13.3% | 18.2% |
| ReduceScatter | 12.5% | 12.9% | 15.6% |
| AlltoAll | 9.4% | 12.4% | 10.3% |

---

## Experiment 2: C550 16-GPU Multi-Node (2 × 8-GPU, Hierarchical)

**Topology:** Fullmesh intra-node + RDMA inter-node (2 nodes × 8 GPUs)
**Algorithm:** hierarchical (local fullmesh + inter-node ring)
**Fabric:** NVLink intra, RoCE inter

### Calibration Parameters

**Shared base parameters:**

| Parameter | Value |
|-----------|-------|
| `--numGpus` | 16 |
| `--numNodes` | 2 |
| `--gpusPerNode` | 8 |
| `--intraNodeTopology` | fullmesh |
| `--intraNodeAlgorithm` | fullmesh |
| `--bandwidth` | 302 (intra-node, Gbps) |
| `--latency` | 500 (intra-node, ns) |
| `--fabricType` | NVLink |
| `--startupLL` | 5000 |
| `--startupLL128` | 5000 |
| `--startupSIMPLE` | 10000 |
| `--startupPerGpuNs` | 750 |
| `--llThreshold` | 8192 |
| `--ll128Threshold` | 131072 |
| `--interNodeFabricType` | RoCE |
| `--interNodeStartup` | 0 |
| `--vcCredits` | 104857600 |
| `--sprayChunkSize` | 4096 |

**Per-collective parameters:**

| Parameter | AllReduce | AllGather | ReduceScatter | AlltoAll |
|-----------|-----------|-----------|---------------|----------|
| `--interNodeBandwidth` | 40 | 300 | 40 | 50 |
| `--interNodeLatency` | 20000 | 20000 | 20000 | 20000 |
| `--localComputeBaseLL` | 0 | 0 | 0 | 0 |
| `--localComputeBaseLL128` | 2000 | 0 | 0 | 0 |
| `--localComputeBaseSIMPLE` | 10000 | 0 | 10000 | 0 |
| `--interNodeComputeBaseLL` | 0 | 0 | 0 | 0 |
| `--interNodeComputeBaseLL128` | 20000 | 0 | 20000 | 0 |
| `--interNodeComputeBaseSIMPLE` | 20000 | 0 | 20000 | 0 |
| `--interNodeStartupLL` | 0 | 5000 | 15000 | 0 |
| `--interNodeStartupLL128` | 5000 | 5000 | 5000 | 35000 |
| `--interNodeStartupSIMPLE` | 10000 | 10000 | 10000 | 30000 |
| `--localStartupLL` | 0 | 15000 | 15000 | 70000 |
| `--localStartupLL128` | 8000 | 8000 | 8000 | 35000 |
| `--localStartupSIMPLE` | 17000 | 17000 | 17000 | 40000 |

All compute/delay values are in nanoseconds. AlltoAll has no compute delays (2-phase P2P model).

### Run a Single Simulation

```bash
BIN=./build/scratch/ns3.47-gpu-cluster-sim-default

# Example: C550 16-GPU AllReduce, 1MB
$BIN --numGpus=16 --numNodes=2 --gpusPerNode=8 \
  --intraNodeTopology=fullmesh --intraNodeAlgorithm=fullmesh \
  --bandwidth=302 --latency=500 --fabricType=NVLink \
  --startupLL=5000 --startupLL128=5000 --startupSIMPLE=10000 \
  --startupPerGpuNs=750 --llThreshold=8192 --ll128Threshold=131072 \
  --interNodeFabricType=RoCE --interNodeStartup=0 \
  --vcCredits=104857600 --sprayChunkSize=4096 \
  --collective=allreduce --algorithm=hierarchical \
  --interNodeBandwidth=40 --interNodeLatency=20000 \
  --localComputeBaseLL=0 --localComputeBaseLL128=2000 --localComputeBaseSIMPLE=10000 \
  --interNodeComputeBaseLL=0 --interNodeComputeBaseLL128=20000 --interNodeComputeBaseSIMPLE=20000 \
  --interNodeStartupLL=0 --interNodeStartupLL128=5000 --interNodeStartupSIMPLE=10000 \
  --localStartupLL=0 --localStartupLL128=8000 --localStartupSIMPLE=17000 \
  --dataSize=1048576
```

### Generate Figures

```bash
python3 doc/draw_c550_16gpu_figures.py
```

Outputs: `doc/c550-figures/c550-{collective}-16gpu-hierarchical.png` (4 figures)

### Expected Results

| Collective | Avg Error | Best Size | Worst Size |
|-----------|-----------|-----------|------------|
| AllReduce | 21.0% | 1KB (1.5%) | 1GB (37.4%) |
| AllGather | 31.5% | 16MB (5.3%) | 256KB (79.7%) |
| ReduceScatter | 21.5% | 1KB (1.0%) | 256KB (69.0%) |
| AlltoAll | 5.7% | 256MB (0.2%) | 256KB (18.1%) |

**Known structural limitations:**
- AllGather/ReduceScatter 64KB–1MB: interNodeChunk falls in LL protocol range where the model has near-zero inter-node phase delay, causing underestimation
- AllReduce/ReduceScatter 1GB: interBW=40 Gbps is too slow for pure-transfer-dominated large data

---

## Experiment 3: A800 4-GPU Ring AllReduce

**Topology:** Ring (6 NVLink lanes per link)
**Algorithm:** ring
**Fabric:** NVLink

### Calibration Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| `--bandwidth` | 1100 | Per-direction Gbps |
| `--latency` | 500 | ns |
| `--startupLL` | 55000 | ns |
| `--startupLL128` | 55000 | ns |
| `--startupSIMPLE` | 75000 | ns |
| `--startupPerGpuNs` | 0 | No per-GPU barrier |
| `--llThreshold` | 8192 | bytes |
| `--ll128Threshold` | 2097152 | bytes |
| `--numLanes` | 6 | Sub-lane spraying |
| `--sprayChunkSize` | 4096 | bytes |
| `--perStepSwOverhead` | 1500 | Software overhead per ring step (ns) |

### Run a Single Simulation

```bash
BIN=./build/scratch/ns3.47-gpu-cluster-sim-default

# Example: A800 4-GPU AllReduce, 1MB
$BIN --topology=ring --collective=allreduce --algorithm=ring \
  --numGpus=4 --dataSize=1048576 \
  --bandwidth=1100 --latency=500 \
  --startupLL=55000 --startupLL128=55000 --startupSIMPLE=75000 \
  --startupPerGpuNs=0 --llThreshold=8192 --ll128Threshold=2097152 \
  --numLanes=6 --sprayChunkSize=4096 --perStepSwOverhead=1500 \
  --protocolModel=ns3::NcclProtocolModel --fabricType=NVLink
```

### Generate Figure

```bash
python3 doc/draw_a800_figures.py
```

Output: `doc/a800-figures/a800-4gpu-ring-allreduce-numLanes6.png`

### Expected Results

| Metric | Value |
|--------|-------|
| Avg error (12 sizes, 64KB–256MB) | ~4.8% |
| Best | 8MB (0.3%), 16MB (0.2%) |
| Worst | 2MB (18.4%) |

---

## Experiment 4: H200 8-GPU Per-Protocol Calibration

**Topology:** Ring (for ring/tree algorithms) or Switched (for NVLS/CollNet)
**Fabric:** NVLink4

### Shared Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| `--latency` | 400 | ns |
| `--llThreshold` | 8192 | bytes |
| `--ll128Threshold` | 262144 | bytes |
| `--sprayChunkSize` | 131072 | bytes |
| `--numLanes` | 18 | |
| `--vcCredits` | 104857600 | |
| `--perStepSwOverhead` | 0 | Per-step software overhead disabled |

**Switched topology additional params:**

| Parameter | Value |
|-----------|-------|
| `--linksPerGpu` | 18 |
| `--switchVoqDepth` | 10000 |
| `--switchArbInterval` | 100 |

For NVLS algorithms, also add `--sharpAggregationDelay=500`.

### Per-Configuration Parameters

Protocol forced via `--forceProtocol`: LL=1, LL128=2, SIMPLE=3.

| Config | Topology | BW (Gbps) | Startup (ns) | forceProtocol |
|--------|----------|-----------|--------------|---------------|
| Ring AllReduce LL | ring | 3000 | 15000 | 1 |
| Ring AllReduce LL128 | ring | 3000 | 25000 | 2 |
| Ring AllReduce SIMPLE | ring | 2800 | 46000 | 3 |
| Ring AllGather LL | ring | 3000 | 15000 | 1 |
| Ring AllGather LL128 | ring | 3000 | 25000 | 2 |
| Ring AllGather SIMPLE | ring | 2800 | 46000 | 3 |
| NVLS AllReduce SIMPLE | switched | 2400 | 23000 | 3 |
| NVLS AllGather SIMPLE | switched | 3000 | 23000 | 3 |

Ring AlltoAll and Tree AllReduce have high error (>200%) due to algorithm/topology mismatch with real NCCL behavior.

### Run a Single Simulation

```bash
BIN=./build/scratch/ns3.47-gpu-cluster-sim-default

# Example: H200 8-GPU Ring AllReduce LL, 1MB
$BIN --topology=ring --collective=allreduce --algorithm=ring \
  --numGpus=8 --dataSize=1048576 \
  --bandwidth=3000 --latency=400 \
  --startupLL=15000 --startupLL128=15000 --startupSIMPLE=15000 \
  --llThreshold=8192 --ll128Threshold=262144 \
  --numLanes=18 --vcCredits=104857600 \
  --sprayChunkSize=131072 --perStepSwOverhead=0 \
  --forceProtocol=1 \
  --protocolModel=ns3::NcclProtocolModel --fabricType=NVLink

# Example: H200 8-GPU NVLS AllReduce SIMPLE, 1MB
$BIN --topology=switched --collective=allreduce --algorithm=nvls \
  --numGpus=8 --dataSize=1048576 \
  --bandwidth=2400 --latency=400 \
  --startupLL=23000 --startupLL128=23000 --startupSIMPLE=23000 \
  --llThreshold=8192 --ll128Threshold=262144 \
  --numLanes=18 --linksPerGpu=18 \
  --switchVoqDepth=10000 --switchArbInterval=100 \
  --sharpAggregationDelay=500 \
  --sprayChunkSize=131072 --perStepSwOverhead=0 \
  --forceProtocol=3 \
  --protocolModel=ns3::NcclProtocolModel --fabricType=NVLink
```

### Generate Figures

```bash
python3 doc/draw_h200_figures.py --details artifacts/paper/h200/details.csv
```

This plots all 21 AE configurations using the paired simulation and hardware measurements available at each size. Use `runs/paper/h200/details.csv` for a new run. Figures are written to `runs/h200-figures/` by default. For the live per-protocol calibration below, run `python3 doc/draw_h200_figures.py` after the AE build, or supply `--binary /path/to/gpu-cluster-sim`. Both modes accept `--output`.

### Expected Results

| Config | Avg Error |
|--------|-----------|
| Ring AllReduce LL | 17.9% |
| Ring AllReduce LL128 | 10.6% |
| Ring AllReduce SIMPLE | 9.3% |
| Ring AllGather LL | 29.0% |
| Ring AllGather LL128 | 29.5% |
| Ring AllGather SIMPLE | 28.9% |
| NVLS AllReduce SIMPLE | 8.6% |
| NVLS AllGather SIMPLE | 15.8% |

**Known limitation:** Ring AllGather small sizes (1KB–64KB) show ~30-65% error due to model overestimation of startup delay at small data sizes.

---

## Ring and optical calibration workflows

Run these commands from the repository root after building the simulator. The fitting and validation scripts read and write the JSON tables in `configs/results/calibration/`.

```bash
python3 scripts/collect_h200_ring4_baseline.py
python3 scripts/calibrate_h200_ring4_surrogate.py
python3 scripts/cross_validate_profiles.py
```

The H200 ring baseline covers nine message sizes with three seeds each. The fit uses separate coefficients below and above 4 MiB. Cross-validation applies the H200 and A800 calibrations to each other's profiles. [Calibration tables](../configs/results/calibration)

```bash
python3 scripts/collect_optical_validation_data.py
python3 scripts/stall_mechanism_audit.py
python3 scripts/validate_optical_surrogate.py
```

The optical sweep covers four recovery settings, five BER values, two message sizes and three seeds. The stall audit collects ns-3 logs for the selected runs. The validator reports error and completion coverage and exits with status 1 when its acceptance criteria fail. On the checked-in A800 v2 baseline and archived optical samples, none of the 36 completed FEC-protected cases at BER ≤ 10⁻⁸ met the 20% error bound. For hierarchical pruning, the per-configuration outcomes are in the [evaluator results](../configs/results/calibration/hierarchical_evaluator_validation.json).

## Data Size Conventions

The simulator accepts `--dataSize` in bytes. Common sizes used across experiments:

| Label | Bytes |
|-------|-------|
| 1KB | 1024 |
| 4KB | 4096 |
| 16KB | 16384 |
| 64KB | 65536 |
| 256KB | 262144 |
| 1MB | 1048576 |
| 4MB | 4194304 |
| 16MB | 16777216 |
| 64MB | 67108864 |
| 256MB | 268435456 |
| 1GB | 1073741824 |

## Protocol Selection

NCCL selects protocol based on per-GPU chunk size:
- **LL** (Low Latency): chunkSize < llThreshold (8KB by default)
- **LL128**: llThreshold ≤ chunkSize < ll128Threshold
- **SIMPLE**: chunkSize ≥ ll128Threshold

Where `chunkSize = dataSize / numGpus`. Use `--forceProtocol` to override.

## Calibration Methodology

1. Collect real measurements on target hardware using NCCL/MCCL benchmarks
2. Convert to reference JSON format (`{measurements: {dataSize: latency_us}}`)
3. Set hardware-accurate params (bandwidth, latency, topology)
4. Sweep startup delays and bandwidth to minimize average error
5. For multi-node: additionally calibrate inter-node bandwidth, protocol-aware startup delays, and proportional compute delays
6. Generate comparison figures with error annotations
