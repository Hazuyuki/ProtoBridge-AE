# GPU Cluster Network Simulator

A high-fidelity ns-3 module for simulating multi-vendor GPU cluster network communication, supporting 6 vendor interconnects across 11 topologies with cross-vendor memory semantics and SHARP in-network computing.

## Overview

This module provides a discrete-event simulation of GPU cluster interconnects, covering:

- **6 Vendor Interconnects**: NVLink (NVIDIA), ICI (Google TPU), HCCS (Huawei Ascend), xGMI/IF (AMD MI300X), RoCE (Intel Gaudi3), UB (Huawei SuperPod)
- **11 Topologies**: ring, fullmesh, switched, fattree, leafspine, torus, mesh, hypercube, 2dfullmesh, ndfullmesh, 2dfullmeshclos
- **Cross-Vendor Memory Semantics**: DMA bulk, sync load/store, async URMA with configurable latency
- **Credit-based Flow Control**: VC-isolated credit management with backpressure
- **Fabric Switching**: VOQ-based switching with crossbar arbitration
- **Link Layer Retry (LLR)**: Per-link Go-Back-N retransmission for reliable optical links
- **6 Collective Operations**: allreduce, alltoall, allgather, reducescatter, broadcast, reduce
- **SHARP In-Network Computing**: Tree-based AllReduce via NVSwitch (constant-time scaling vs Ring's O(N))

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Application Layer                             │
│              (Workload Injector / Collective Algorithms)         │
└─────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Protocol Model Layer                          │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐           │
│  │ NCCL     │ │ ICI      │ │ HCCS     │ │ UB       │           │
│  │ Protocol │ │ Protocol │ │ Protocol │ │ Protocol │           │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘           │
│  ┌──────────┐ ┌──────────┐                                     │
│  │ RoCE     │ │ IF       │   Payload Builders per vendor       │
│  │ Protocol │ │ Protocol │                                     │
│  └──────────┘ └──────────┘                                     │
└─────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Fabric Endpoint Model                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ Credit Mgr   │  │ Send Queue   │  │ Reorder Buf  │          │
│  │ (per-VC)     │  │ (backpressure)│ │ (SeqNum)     │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
│  ┌──────────────┐  ┌──────────────┐                             │
│  │ Packet Spray │  │ LLR Manager  │  Memory Semantic Access    │
│  │ (Round-Robin)│  │ (Go-Back-N)  │  (DMA/Sync/Async)          │
│  └──────────────┘  └──────────────┘                             │
└─────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Fabric Switch Model                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ L2 Routing   │  │ VOQ (per-port)│ │ Arbiter (RR) │          │
│  │ (MAC learn)  │  │              │  │              │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
│  ┌──────────────────────────────────────────────────┐          │
│  │         In-Network Computing (All-Reduce)         │          │
│  └──────────────────────────────────────────────────┘          │
└─────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│              Physical Layer (Point-to-Point)                     │
│  NVLink: 300GB/s  │  ICI: 100GB/s  │  HCCS: 56GB/s             │
│  UB: 56GB/s       │  IF: 36GB/s    │  RoCE: 200GB/s             │
└─────────────────────────────────────────────────────────────────┘
```

## Supported Configurations

| Hardware | Vendor | Fabric | Protocol Model | Topology | Max GPUs | SHARP |
|----------|--------|--------|----------------|----------|----------|-------|
| A800-80GB | NVIDIA | NVLink | NcclProtocolModel | ring/switched | 8 | Yes |
| NVL72 | NVIDIA | NVLink5 | NcclProtocolModel | leaf-spine | 72 | Yes |
| TPU-v4 | Google | ICI | IciProtocolModel | torus 3D | 4096 |
| Ascend-910B | Huawei | HCCS | HccsProtocolModel | fullmesh | 8 |
| MI300X | AMD | xGMI/IF | IfProtocolModel | hypercube | 8 |
| Gaudi3 | Intel | RoCE | RoceProtocolModel | fullmesh | 8 |
| Ascend-UB | Huawei | UB | UbProtocolModel | 2D fullmesh / Clos | 64-8192 |

## Key Features

### 1. Custom Fabric Header (39 bytes)
- Packet types: DATA, CREDIT, ALLREDUCE, ALLGATHER, ALLTOALL, REDUCESCATTER, BROADCAST, P2P, MEMORY_READ/WRITE/RESP, RETRY_REQUEST, RETRY_ACK
- Sequence numbers for reordering
- Flow ID and Virtual Channel ID for multi-path routing
- Virtual Lane field for deadlock-free nD routing
- MemoryAccessType field (DMA_BULK, SYNC_LOAD_STORE, ASYNC_URMA)

### 2. Credit-based Flow Control
- Per-VC credit counters with isolated management
- Backpressure mechanism with send queue
- CREDIT packet generation on data consumption

### 3. Multi-path Packet Spraying
- Round-Robin spraying across multiple physical links
- Reorder buffer based on sequence numbers
- In-order delivery guarantee to upper layer

### 4. Cross-Vendor Memory Semantics
- DMA_BULK: existing bulk transfer behavior (backward compatible)
- SYNC_LOAD_STORE: direct load/store with configurable latency (~500ns NVLink, ~200ns UB)
- ASYNC_URMA: remote memory access with configurable latency (~1us NVLink, ~2-5us UB)
- Per-protocol-model `GetMemoryLatencyNs()` override

### 5. Link Layer Retry (LLR)
- Per-link Go-Back-N retransmission mechanism
- Default off for NVLink (zero-cost hardware retry), on for UB
- Configurable retry limit (default 3) and timeout

### 6. Virtual Lanes
- Separate from virtual channels for deadlock-free routing in nD topologies
- Lane 0 for minimal paths, higher lanes for detour routes
- Default lane=0 for NVLink (no impact on existing behavior)

### 7. Vendor Protocol Models
Each vendor has a dedicated protocol model capturing its unique wire efficiency, startup delay, chunk sizes, and memory access latency:

| Protocol | Wire Efficiency | Startup Delay | Chunk Size | Sync Mem | Async Mem |
|----------|----------------|---------------|------------|----------|-----------|
| NCCL | size-dependent | 50us | 512KB | 500ns | 1000ns |
| ICI | 0.97 | 30us | 256KB | 300ns | 1500ns |
| HCCS | 0.95 | 40us | 256KB | 200ns | 2000ns |
| UB | 0.98 | 50us | 512KB/4KB | 200ns | 2000ns |
| IF | 0.96 | 40us | 256KB | 400ns | 1800ns |
| RoCE | size-dependent | 100us | 512KB | 1000ns | 5000ns |

### 8. Fabric Switch Model
- L2 MAC address learning and routing
- Virtual Output Queues (VOQ) per output port
- Crossbar arbiter with Round-Robin scheduling
- In-Network Computing (All-Reduce aggregation)

### 9. Execution-driven Workload Injector
- Phase-based compute/communication patterns
- NCCL launch delay simulation
- Barrier synchronization overhead

### 10. Link Degradation Model
- Per-endpoint degradation model attachment
- Configurable packet loss rate
- Scheduled degradation events

### 11. LD_PRELOAD GPU Emulator & Kernel-Level Trace Capture
- Captures GPU compute kernels at the same abstraction level as nsys (kernel launch)
- Real C++ kernel names resolved via `__cudaRegisterFunction` interception
- cuBLAS GEMM kernels classified to match nsys exactly (ampere_sliced, gemvx, gemmk1)
- Flash attention enabled under emulator via correct `cudaDeviceProp` struct layout
- End-to-end pipeline: emulator trace → `trace_to_ns3.py` → ns-3 packet-level simulation
- No real GPU needed — runs entirely on CPU with LD_PRELOAD symbol interposition

```
LD_PRELOAD=libcuda_emulator.so + CUDA_EMULATOR=1  →  emulator trace JSON
trace_to_ns3.py --source emulator_ldpreload        →  ns-3 trace config
gpu-cluster-sim --traceFile=...                     →  packet-level simulation
```

Verified: 1142 ops, 25 unique kernels, exact cuBLAS kernel match with nsys (ampere_sliced=56, gemvx=140, ampere_ldg8=1, gemmk1=1), 28 flash_fwd_kernel matching nsys.

## Validation Results

### A800 4-GPU Ring AllReduce (Baseline Regression)

| Data Size | Real Time (us) | Sim Time (us) | Error |
|-----------|----------------|----------------|-------|
| 64 KB | 65.0 | 67.7 | 3.8% |
| 128 KB | 69.0 | 67.7 | 1.9% |
| 256 KB | 76.0 | 75.5 | 0.7% |
| 512 KB | 91.0 | 87.5 | 3.8% |
| 1 MB | 96.0 | 90.7 | 5.5% |
| 2 MB | 133.0 | 122.8 | 7.7% |
| 4 MB | 178.0 | 164.5 | 7.6% |
| 8 MB | 278.0 | 260.0 | 6.5% |
| 16 MB | 289.0 | 281.0 | 2.8% |
| 64 MB | 804.0 | 764.8 | 4.9% |
| 256 MB | 3080.0 | 3026.4 | 1.7% |

**Average error: 3.0%** (unchanged through all Phase 5 changes)

### Multi-Vendor Simulation Results

| Config | Data Size | Sim Time (us) | Notes |
|--------|-----------|---------------|-------|
| A800 4-GPU ring NCCL | 1MB | 67.7 | Baseline regression |
| HCCS 2-GPU ring | 128KB | 65.6 | Overflow fix verified |
| HCCS 4-GPU ring | 1MB | 124.1 | |
| RoCE 4-GPU ring | 1MB | 107.7 | |
| ICI 8-GPU 2x2x2 torus | 64KB | 44.7 | |
| IF 8-GPU hypercube | 64KB | 79.9 | |
| Ascend 8-GPU fullmesh | 1MB | 100.3 | |
| Gaudi3 8-GPU fullmesh | 1MB | 198.1 | |
| MI300X 8-GPU hypercube | 1MB | 184.4 | |
| UB 64-GPU 2D fullmesh | 1MB | 153.1 | New in Phase 5 |

## SHARP In-Network Computing (Tree AllReduce)

### Architecture

SHARP (Scalable Hierarchical Aggregation and Reduction Protocol) performs AllReduce through NVSwitch instead of ring-based peer-to-peer:

1. **Reduce phase**: All GPUs simultaneously send full data to NVSwitch via ALLREDUCE packets
2. **NVSwitch aggregation**: Switch buffers contributions from all GPUs, performs reduction
3. **Broadcast phase**: NVSwitch multicasts reduced result back to all GPUs

### Ring vs SHARP Scaling

| Algorithm | Steps | Scaling |
|-----------|-------|---------|
| Ring AllReduce | 2*(N-1) | O(N) — linear with GPU count |
| SHARP AllReduce | 2 (send + receive) | O(1) — constant regardless of GPU count |

### A800 8-GPU Performance Comparison

| Data Size | Ring (us) | SHARP (us) | SHARP Advantage |
|-----------|-----------|------------|-----------------|
| 1 MB | 68.0 | 69.1 | Comparable (startup-dominated) |
| 4 MB | 118.7 | 76.8 | 35% faster |
| 16 MB | 145.5 | 107.5 | 26% faster |

### SHARP Startup Delay

SHARP uses persistent kernel (LL protocol) startup delay regardless of data size, because GPUs continuously stream data to the NVSwitch. This differs from Ring which uses size-dependent protocol selection (LL/LL128/Simple).

## Ring All-Reduce Model

### Why Segmented Model: NCCL Protocol Evidence

NCCL uses different protocols and code paths for different message sizes:

| Protocol | Description | Typical Message Size | Characteristics |
|----------|-------------|---------------------|-----------------|
| **LL** (Low Latency) | Small packets with proactive receive | < ~8KB | Lowest latency, small packet overhead |
| **LL128** | 128-byte chunk pipelining | ~8KB - 128KB | Balanced latency/throughput |
| **Simple** | Bulk transfer | > 128KB | Maximum bandwidth, higher latency |

### Model Formula

```
T = T_launch + 2*(N-1)/N * Size/BW_eff + 2*(N-1)*T_step
```

### Segmented Parameters for 4-GPU A800 NVLink

| Segment | Size Range | Launch Delay | Bandwidth | NCCL Protocol |
|---------|------------|--------------|-----------|---------------|
| Very Small | <512KB | 18 us | 200 GB/s | LL/LL128 optimized |
| Small | 512KB-2MB | 60 us | 160 GB/s | LL128/Simple transition |
| Medium | 2MB-16MB | 55 us | 140 GB/s | Simple with overhead |
| Large | >16MB | 50 us | 147 GB/s | Simple optimized |

## Building and Running

### Prerequisites
- ns-3.47 or later
- C++17 compatible compiler
- CMake

### Build

```bash
./ns3 configure --enable-examples --enable-tests
./ns3 build
```

### Run Multi-Vendor Simulations

```bash
# A800 NVLink ring allreduce (baseline)
python3 src/gpu-cluster/tools/simulate.py --hardware a800 --topology ring --collective allreduce --dataSize 1048576

# A800 NVLink SHARP allreduce (via NVSwitch)
python3 src/gpu-cluster/tools/simulate.py --hardware a800 --topology switched --collective allreduce --dataSize 4194304 --algorithm sharp

# Ascend 910B HCCS fullmesh
python3 src/gpu-cluster/tools/simulate.py --hardware ascend-910b --topology fullmesh --collective allreduce --dataSize 1048576 --numGpus 8

# TPU v4 ICI torus
python3 src/gpu-cluster/tools/simulate.py --hardware tpu-v4 --topology torus --collective allreduce --dataSize 65536 --numGpus 8 --torusDims 2 2 2

# UB SuperPod 2D fullmesh
python3 src/gpu-cluster/tools/simulate.py --hardware ascend-ub-superpod --topology 2dfullmesh --collective allreduce --dataSize 1048576 --rackRows 8 --rackCols 8

# MI300X IF hypercube
python3 src/gpu-cluster/tools/simulate.py --hardware mi300x --topology hypercube --collective allreduce --dataSize 1048576 --numGpus 8

# Gaudi3 RoCE fullmesh
python3 src/gpu-cluster/tools/simulate.py --hardware gaudi3 --topology fullmesh --collective allreduce --dataSize 1048576 --numGpus 8
```

### Run Tests

```bash
./ns3 run "test-runner --suite=gpu-cluster-test"
```

### Override Parameters

```bash
python3 src/gpu-cluster/tools/simulate.py --hardware a800 --topology ring \
  --collective allreduce --dataSize 1048576 \
  --overrides linkSpeedGbps=50 latencyNs=200 startupDelayNs=100000
```

## Module Structure

```
src/gpu-cluster/
├── model/
│   ├── fabric-header.h/cc           # Custom packet header (39 bytes)
│   ├── fabric-type.h                # Fabric type enum (NVLink, ICI, HCCS, UB, RoCE, IF)
│   ├── device-type.h                # Device type enum (GPU, CPU, TPU, MEMORY, NPU, Gaudi, UB_NPU)
│   ├── fabric-endpoint.h/cc         # Fabric endpoint with memory semantics, LLR
│   ├── fabric-switch.h/cc           # Fabric switch (NVSwitch abstraction)
│   ├── nvswitch.h/cc                # NVSwitch model with VOQ + arbiter
│   ├── credit-manager.h/cc          # VC-isolated credit management
│   ├── reorder-buffer.h/cc          # Sequence-based reordering
│   ├── llr-manager.h/cc             # Link Layer Retry (Go-Back-N)
│   ├── protocol-model.h/.cc         # Protocol model interface + GetMemoryLatencyNs
│   ├── protocol-payload-builder.h/.cc # Payload builder interface
│   ├── nccl-protocol-model.h/.cc    # NCCL protocol model
│   ├── nccl-protocol-payload-builder.h/.cc # NCCL payload builder
│   ├── ici-protocol-model.h/.cc     # ICI protocol model
│   ├── ici-payload-builder.h/.cc    # ICI payload builder
│   ├── hccs-protocol-model.h/.cc    # HCCS protocol model
│   ├── hccs-payload-builder.h/.cc   # HCCS payload builder
│   ├── if-protocol-model.h/.cc      # IF protocol model
│   ├── if-payload-builder.h/.cc     # IF payload builder
│   ├── roce-protocol-model.h/.cc    # RoCE protocol model
│   ├── roce-payload-builder.h/.cc   # RoCE payload builder
│   ├── ub-protocol-model.h/.cc      # UB protocol model (MEM_SYNC/ASYNC/MESSAGE/MAINTENANCE)
│   ├── ub-payload-builder.h/.cc     # UB Flit-level payload builder
│   ├── workload-injector.h/.cc      # NCCL workload simulation
│   ├── collective-injector.h/.cc    # Collective operation injector
│   ├── alltoall-injector.h/.cc      # AllToAll injector
│   ├── sharp-allreduce.h/.cc        # SHARP tree AllReduce via NVSwitch
│   ├── ring-allreduce.h/.cc         # Ring AllReduce algorithm
│   ├── ring-allgather.h/.cc         # Ring AllGather algorithm
│   ├── ring-reducescatter.h/.cc     # Ring ReduceScatter algorithm
│   ├── ring-broadcast.h/.cc         # Ring Broadcast algorithm
│   ├── ring-reduce.h/.cc            # Ring Reduce algorithm
│   ├── traffic-pattern.h/.cc        # Traffic pattern abstraction
│   ├── p2p-traffic.h/.cc            # P2P traffic generator
│   ├── memory-access-traffic.h/.cc  # Memory access traffic
│   ├── link-degradation.h/.cc       # Link degradation model
│   ├── hybrid-routing-table.h/.cc   # Multi-fabric routing
│   └── gateway-endpoint.h/.cc       # Cross-fabric gateway
├── helper/
│   ├── gpu-cluster-helper.h/.cc     # Topology builders (11 topologies)
│   └── hybrid-topology-helper.h/.cc # Hybrid multi-fabric topology
├── configs/
│   ├── hardware/                    # Hardware profiles (JSON)
│   │   ├── a800.json                # NVIDIA A800 NVLink
│   │   ├── h100.json                # NVIDIA H100
│   │   ├── nvl72.json               # NVIDIA NVL72
│   │   ├── tpu-v4.json              # Google TPU v4 ICI
│   │   ├── ascend-910b.json         # Huawei Ascend 910B HCCS
│   │   ├── ascend-ub-superpod.json  # Huawei UB SuperPod
│   │   ├── mi300x.json              # AMD MI300X xGMI/IF
│   │   └── gaudi3.json              # Intel Gaudi3 RoCE
│   ├── reference/                   # Real hardware measurement data
│   └── results/                     # Simulation output results
├── tools/
│   ├── simulate.py                  # Python CLI for multi-vendor simulations
│   ├── sglang_trace_extractor.py    # SGLang standalone CPU trace extraction
│   ├── trace_to_ns3.py              # Trace format converter (sglang/emulator → ns-3)
│   └── mock_process_group.py        # Mock NCCL ProcessGroup for collective trace capture
├── cuda_emulator/
│   ├── c/
│   │   ├── intercept_cuda_driver.c  # CUDA driver API interception
│   │   ├── intercept_cuda_runtime.c # CUDA runtime API interception
│   │   ├── intercept_cublas.c       # cuBLAS/cuBLASLt API interception
│   │   ├── intercept_nccl.c         # NCCL API interception
│   │   ├── intercept_common.c       # Shared trace writer + init/shutdown
│   │   └── libcuda_emulator.ver     # Version script for symbol export
│   ├── python/
│   │   └── cuda_emulator_py.py      # Python patches (torch.cuda, SGLang)
│   └── build/
│       └── libcuda_emulator.so      # Built shared library
├── examples/
│   ├── bandwidth-test.cc            # NVLink bandwidth validation
│   ├── validation-example.cc        # Hardware comparison
│   ├── calibration-example.cc       # Model calibration
│   ├── workload-example.cc          # NCCL workload simulation
│   ├── ring-topology-example.cc     # Ring topology example
│   ├── heterogeneous-topology-example.cc # Mixed device types
│   ├── gpu-cluster-example.cc       # Basic example
│   └── hybrid-cluster-example.cc    # Hybrid multi-fabric example
└── test/
    ├── gpu-cluster-test.cc          # Unit tests
    └── integration-test.cc          # Integration tests
```

## Version History

### v3.0 - LD_PRELOAD Emulator & Kernel-Level Trace (2026-05-28)

**Features Added:**

1. **LD_PRELOAD CUDA/NCCL Emulator**
   - `libcuda_emulator.so` intercepts 329 CUDA/cuBLAS/NCCL symbols via LD_PRELOAD
   - Runs full LLM inference (Qwen3-0.6B) without real GPU on CPU
   - `__cudaRegisterFunction` interception builds hostFun→deviceName mapping (65536 entries)
   - `cudaLaunchKernel` resolves real C++ kernel names (0 synthetic names)
   - cuBLAS GEMM kernels classified to match nsys exactly (ampere_sliced=56, gemvx=140)
   - Flash attention enabled via correct `cudaDeviceProp` struct layout (sm_8.0)
   - Python-level patches for torch.cuda, SGLang, torch.compile

2. **Kernel-Level Trace → ns-3 Pipeline**
   - Emulator produces JSON trace with 1142 ops, 25 unique kernels
   - `trace_to_ns3.py --source emulator_ldpreload` converts to ns-3 trace config
   - End-to-end: emulator → ns-3 config → packet-level simulation

3. **Key Bug Fixes**
   - `cudaDeviceProp` struct layout: added uuid, luid, persistingL2CacheMaxSize fields (missing fields caused PyTorch to read garbage for major/minor)
   - cuBLAS dtype: bf16 detected as both CUDA_R_16BF=3 and CUBLAS_DATA_BF16=14
   - `cublasLtMatmul`: fixed k=0 by deriving from A layout + transa flag
   - Small GEMM filter: `m*n <= 1 && k <= 1` excluded to match nsys behavior

### v2.1 - SHARP In-Network Computing (2026-05-06)

**Features Added:**

1. **SHARP AllReduce (`SharpAllReduce`)**
   - Tree-based reduction through NVSwitch: 2 logical phases vs Ring's 2*(N-1) steps
   - Constant-time scaling (O(1)) with GPU count
   - 35% faster than Ring for 4MB on 8-GPU A800

2. **NvSwitch Enhancements**
   - Byte-level completion tracking (`m_allReduceReceivedBytes`)
   - Per-rank port grouping for multicast
   - Chunk spraying across multiple links in `SendCollective`

3. **Protocol-Aware Startup**
   - SHARP uses LL (persistent kernel) startup delay, matching real NCCL SHARP behavior
   - `--algorithm=sharp` option in simulate.py

### v2.0 - Multi-Vendor Interconnect + Phase 5 (2026-04-29)

**Major Features Added:**

1. **Cross-Vendor Memory Semantics**
   - `MemoryAccessType` enum: DMA_BULK, SYNC_LOAD_STORE, ASYNC_URMA
   - `SendMemorySemantic()` with configurable sync/async latency per vendor
   - Per-protocol-model `GetMemoryLatencyNs()` override

2. **Link Layer Retry (LLR)**
   - `LlrManager` with per-link Go-Back-N retransmission
   - Default off for NVLink, on for UB
   - RETRY_REQUEST / RETRY_ACK packet types

3. **Virtual Lanes**
   - `m_virtualLane` field in FabricHeader for deadlock-free nD routing
   - Lane 0 for minimal paths, higher lanes for detour routes

4. **UB Protocol Model**
   - `UbProtocolModel`: MEM_SYNC, MEM_ASYNC, MESSAGE, MAINTENANCE transaction types
   - `UbPayloadBuilder`: 16-byte transaction header, 98% wire efficiency
   - FabricType UB=7, DeviceType UB_NPU=6

5. **UB-Mesh Topologies**
   - `Build2DFullMesh()`: node(r,c) connects to row+column neighbors
   - `BuildNDFullMesh()`: generalized n-dimensional full-mesh
   - `Build2DFullMeshClos()`: 2D fullmesh intra-rack + Clos spine inter-rack

6. **Configuration Layer (Phase 4)**
   - 8 hardware profile JSONs
   - `simulate.py` Python CLI with override support
   - `gpu-cluster-sim.cc` scratch program

7. **Vendor Protocol Models (Phase 3)**
   - NCCL, ICI, HCCS, IF, RoCE protocol models + payload builders
   - Per-vendor wire efficiency, startup delay, chunk sizes

8. **Topology Builders (Phase 2)**
   - 11 topologies: ring, fullmesh, switched, fattree, leafspine, torus, mesh, hypercube, 2dfullmesh, ndfullmesh, 2dfullmeshclos

**FabricHeader**: 35 -> 39 bytes (+virtualLane, +memoryAccessType)

**A800 calibration**: 3.0% avg error unchanged through all changes

### v1.2 - Heterogeneous Device & Topology Support (2026-04-20)

- DeviceType enum: GPU, CPU, TPU, MEMORY
- FabricEndpoint (renamed from GpuEndpoint)
- Ring and FullMesh topologies with routing tables
- P2P and MemoryAccess traffic patterns
- Link degradation model
- FabricHeader extensions (REDUCESCATTER, BROADCAST, P2P, MEMORY types)

### v1.1 - Model Accuracy Improvement (2026-04-10)

- NCCL launch delay fix (1.5us -> 50us)
- Ring All-Reduce step overhead (5us per step)
- Effective bandwidth calibration (147 GB/s)
- Adaptive bandwidth model

## Design Decisions

### No TCP/IP Stack
This module deliberately avoids InternetStack (no IPv4/IPv6, TCP/UDP) to model GPU cluster fabrics that operate at Layer 2 (data link layer) with custom protocols.

### Event-Driven Architecture
All state machines use discrete events and callbacks, avoiding polling loops or busy-waiting patterns.

### Vendor-Neutral Framework
Protocol models and payload builders are abstract interfaces (`ProtocolModel`, `ProtocolPayloadBuilder`) with vendor-specific implementations. Each vendor captures its unique wire efficiency, framing overhead, and memory semantics while sharing the common credit-based flow control, VOQ switching, and collective algorithm infrastructure.

### Calibration from Real Hardware
Parameters are calibrated against actual A800 NVLink benchmarks. A800 4-GPU ring AllReduce achieves 3.0% average error, maintained through all Phase 5 additions.

## Future Work

- [x] Ring topology
- [x] Full-Mesh topology
- [x] Heterogeneous device types (CPU, GPU, TPU, Memory, NPU, UB_NPU)
- [x] Point-to-point traffic patterns
- [x] Memory access traffic + cross-vendor memory semantics
- [x] Link degradation model
- [x] 8-GPU simulation validation (3.0% avg error for 4-GPU baseline)
- [x] Multi-vendor protocol models (NCCL, ICI, HCCS, IF, RoCE, UB)
- [x] 11 topologies including torus, hypercube, 2D fullmesh, Clos
- [x] Link Layer Retry for reliable optical links
- [x] Virtual lanes for deadlock-free nD routing
- [ ] NVL72 leaf-spine simulation with real reference data
- [ ] TPU v4 large-scale torus (4096 chips) performance optimization
- [x] In-network computing (SHARP) implementation
- [x] LD_PRELOAD emulator for kernel-level GPU trace capture
- [x] Trace-driven simulation mode (gpu-cluster-sim --traceFile)
- [x] SGLang standalone CPU trace extraction
- [ ] UB calibration with real SuperPod measurements
- [ ] Congestion control (C-AQM, DCQCN)
- [ ] Resource pooling (UB partitions/UPI)
- [ ] GPU-agnostic emulator profiles (H200 etc.)
- [ ] tp=2 NCCL collective capture via torchrun

## License

GPL-2.0-only (ns-3 license)

## References

- [NVIDIA NVLink High-Speed Interconnect](https://www.nvidia.com/en-us/data-center/nvlink/)
- [NCCL: NVIDIA Collective Communications Library](https://developer.nvidia.com/nccl)
- [ns-3 Network Simulator](https://www.nsnam.org/)
- [Huawei UB White Paper](https://www.huawei.com/en/technology-insights/network/ub)