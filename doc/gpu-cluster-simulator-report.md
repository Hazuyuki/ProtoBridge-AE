# GPU Cluster Network Simulator: Architecture, Implementation, and Validation Report

## 1. Overview

This simulator models GPU-to-GPU communication on NVLink/MetaXLink/RDMA fabrics inside an ns-3 discrete-event simulation environment. It operates entirely at Layer 2 (MAC/datalink) — no TCP/IP stack is installed on any node. The simulation is **pure packet-level**: every byte of data is transmitted as real packets through simulated links with configured bandwidth and latency, routed through modeled switches, and delivered via credit-based flow control.

The simulator supports:
- **Single-node**: A800 (4-GPU ring), C550 (2/4/8-GPU fullmesh), H200 (8-GPU NVLS/ring/switched)
- **Multi-node**: C550 16-GPU (2-node × 8-GPU hierarchical), extendable to 32/64 GPUs
- **Collective algorithms**: Ring, FullMesh, Hierarchical, Tree, NVLS (SHARP), concurrent AlltoAll
- **Protocol models**: NCCL (LL/LL128/SIMPLE), vendor-neutral extensible framework

### Validation Summary

| Hardware | GPUs | Algorithm | Avg Error (64KB+) | Best Size |
|----------|------|-----------|-------------------|-----------|
| A800 NVLink 3.0 | 4 | Ring | 10.3% | 64KB-256MB |
| C550 MetaXLink | 2/4/8 | FullMesh | ~10-12% | 1KB-1GB |
| H200 NVLink 4.0 | 8 | NVLS (SHARP) | 8.6% | 1KB-1GB |
| H200 NVLink 4.0 | 8 | Ring | 15.3% | 1KB-1GB |
| C550 MetaXLink + RDMA | 16 | Hierarchical AllReduce | **8.7%** | 64KB-1GB |
| C550 MetaXLink + RDMA | 16 | Hierarchical AllGather | 15% | 1MB-1GB |
| C550 MetaXLink + RDMA | 16 | Hierarchical ReduceScatter | 13% | 1MB-1GB |

---

## 2. Code Structure

```
src/gpu-cluster/
├── model/
│   ├── fabric-header.h/cc            # Custom L2 protocol header (34 bytes)
│   ├── fabric-endpoint.h/cc          # GPU communication endpoint
│   ├── credit-manager.h/cc           # Credit-based flow control
│   ├── reorder-buffer.h/cc           # Multi-path packet reordering
│   ├── fabric-switch.h/cc            # Abstract switch base class
│   ├── nvswitch.h/cc                 # NVSwitch (derives from FabricSwitch)
│   ├── fabric-type.h                 # Fabric type enum (NVLink/Ethernet/RoCE/etc.)
│   ├── device-type.h                 # Device type enum
│   ├── protocol-model.h/cc           # Abstract protocol model base class
│   ├── nccl-protocol.h               # NCCL protocol enum (LL/LL128/SIMPLE)
│   ├── nccl-protocol-model.h/cc      # NCCL protocol model
│   ├── nccl-protocol-payload-builder.h/cc # NCCL protocol-aware payload construction
│   ├── collective-injector.h/cc      # Abstract collective injector base class
│   ├── ring-allreduce.h/cc           # Ring AllReduce
│   ├── fullmesh-allreduce.h/cc       # FullMesh AllReduce
│   ├── fullmesh-allgather.h/cc       # FullMesh AllGather
│   ├── fullmesh-reducescatter.h/cc   # FullMesh ReduceScatter
│   ├── fullmesh-alltoall.h/cc        # FullMesh AlltoAll (concurrent)
│   ├── tree-allreduce.h/cc           # Tree AllReduce
│   ├── sharp-allreduce.h/cc          # SHARP/NVLS AllReduce (in-switch reduction)
│   ├── hierarchical-allreduce.h/cc   # Hierarchical AllReduce (multi-node)
│   ├── hierarchical-allgather.h/cc   # Hierarchical AllGather (multi-node)
│   ├── hierarchical-reducescatter.h/cc # Hierarchical ReduceScatter (multi-node)
│   ├── hybrid-routing-table.h/cc     # Multi-fabric routing table
│   ├── gateway-endpoint.h/cc         # Cross-fabric gateway
│   ├── link-degradation.h/cc         # Link error model (BER)
│   ├── workload-injector.h/cc        # Execution-driven workload injection
│   ├── traffic-pattern.h/cc          # Abstract traffic pattern interface
│   ├── p2p-traffic.h/cc              # Point-to-point traffic
│   ├── memory-access-traffic.h/cc    # GPU memory access traffic
│   └── gpu-endpoint.h                # GPU endpoint type alias
├── helper/
│   ├── gpu-cluster-helper.h/cc       # Topology builders (Ring, FullMesh, Switched, etc.)
│   ├── multi-node-topology-helper.h/cc # Multi-node topology (NVLink + RDMA)
│   └── hybrid-topology-helper.h/cc   # Multi-fabric topology builder
└── test/
    └── gpu-cluster-test.cc           # Unit tests
```

Entry point:
```
scratch/gpu-cluster-sim.cc            # Main simulation program (all topologies/collectives)
```

---

## 3. Core Components

### 3.1 FabricHeader (34-byte Custom Protocol Header)

The FabricHeader is the per-packet header for all GPU communication. It carries:

| Field | Size | Purpose |
|-------|------|---------|
| PacketType | 1 byte | DATA, CREDIT, ACK, NACK, collective ops |
| FabricType | 1 byte | NVLink, Ethernet, RoCE, HCCS, ICI, IF, UB |
| VirtualChannel | 1 byte | VC ID for flow isolation |
| FlowId | 2 bytes | Flow identifier |
| SequenceNumber | 4 bytes | Ordering key for reorder buffer |
| SourceRank | 2 bytes | Source GPU index |
| DestRank | 2 bytes | Destination GPU index |
| PayloadSize | 4 bytes | Payload bytes |
| CreditCount | 2 bytes | Credits returned (CREDIT packets) |
| NcclProtocol | 1 byte | LL, LL128, SIMPLE, or NONE |
| EffectiveDataSize | 2 bytes | Actual data bytes (without protocol overhead) |
| SourceMac | 6 bytes | Source L2 address |
| DestMac | 6 bytes | Destination L2 address |

For LL/LL128 packets, `PayloadSize` reflects wire size (including flags/headers), while `EffectiveDataSize` stores actual data bytes. This allows the receiver to track real data progress independent of protocol overhead.

### 3.2 FabricEndpoint (GPU Communication Node)

Each GPU gets one FabricEndpoint managing:
- **Multiple NetDevices**: A GPU can have multiple physical links (NVLink to peers/switch, RDMA NIC for inter-node)
- **Routing table**: `destRank -> deviceIndex` mapping, or `destRank -> vector<deviceIndex>` for spray routing
- **Node tracking**: `SetNodeId/GetNodeId`, `IsLocalRank(rank)` — determines which ranks are on the same node (NVLink) vs remote (RDMA)
- **Auto fabric selection**: `GetFabricTypeForDest(destRank)` — NVLink for local ranks, RoCE for remote ranks
- **Credit-based flow control**: Sends DATA only when destination has available credits
- **Packet spraying**: Round-robin across multiple links
- **Reorder buffer**: Collects out-of-order packets by sequence number per VC

### 3.3 NCCL Protocol Model

NCCL auto-selects protocol based on data size per operation:

| Size Range | Protocol | Wire Efficiency | Wire Overhead |
|------------|----------|----------------|---------------|
| < 8 KB | LL | 50% | 2x bandwidth cost |
| 8 KB - 128 KB | LL128 | 93.75% | 1.067x bandwidth cost |
| > 128 KB | SIMPLE | 100% | No overhead |

**LL Line (128 bytes):** 64 bytes data + 64 bytes flags. Every 64 bytes of real data costs 128 bytes on the wire.

**LL128 Chunk (128 bytes):** 8 bytes header + 120 bytes data. Every 120 bytes of real data costs 128 bytes on the wire.

**SIMPLE:** No protocol structure — 100% efficiency.

### 3.4 CreditManager

Per-VC credit-based flow control:
- Sender tracks available credits per destination per VC
- If credits exhausted, packets queued in local send buffer
- Receiver sends CREDIT packets back after consuming data
- Default initial credits: configurable (100MB+ for multi-node)

### 3.5 NVSwitch

Models a physical NVSwitch with:
- MAC routing table or source-based routing
- VOQ (Virtual Output Queues) per destination port
- Crossbar arbitration with periodic arbiter events
- SHARP in-network computing (AllReduce reduction inside the switch)
- Fast path: empty VOQ → immediate forwarding

---

## 4. Multi-Node Hierarchical Collectives

### 4.1 Architecture

Real NCCL uses hierarchical collectives for multi-node configurations because inter-node RDMA links are much slower than intra-node NVLink/MetaXLink. The hierarchical approach minimizes the number of slow inter-node crossings:

- **Intra-node**: NVLink/MetaXLink fullmesh (302 GB/s aggregate, 500ns latency)
- **Inter-node**: RDMA/RoCE NIC per GPU (120-400 Gbps, 30-60µs latency)

Each GPU has dual-fabric connectivity: NVLink for local ranks, RDMA NIC for remote ranks. Routing table at each FabricEndpoint automatically selects the correct fabric based on destination rank (`IsLocalRank()`).

### 4.2 Hierarchical AllReduce (4 phases)

For 16 GPUs = 2 nodes × 8 GPUs, dataSize = D:

```
Phase 1: Local reduce-scatter (NVLink within each node)
  Each GPU sends segmentSize = D/8 to all 7 local peers via fullmesh
  Result: each GPU holds a locally-reduced segmentSize chunk
  Time: dominated by NVLink bandwidth (~19µs for 1MB)

Phase 2: Inter-node reduce-scatter (RDMA across nodes)
  Each GPU sends interNodeChunk = D/(8×2) to same-local-rank peer on other node
  GPU 0 on node0 ↔ GPU 0 on node1 (8 parallel RDMA flows)
  Result: each GPU has fully-reduced interNodeChunk
  Time: dominated by RDMA latency + bandwidth (~30µs + transfer)

Phase 3: Inter-node all-gather (RDMA across nodes)
  Same pattern as Phase 2: each GPU sends its reduced chunk to other node
  Result: each GPU has full segmentSize reconstructed

Phase 4: Local all-gather (NVLink within each node)
  Each GPU sends segmentSize to all 7 local peers
  Result: all 16 GPUs have the full D bytes
```

**Key advantage**: Only **2 RDMA crossings** (Phase 2 + Phase 3). A flat ring would need 15 RDMA crossings.

### 4.3 Hierarchical AllGather (2 phases)

```
Phase 1: Local all-gather
  Each GPU sends chunkSize = D/16 to 7 local peers
  Result: each node has all local data combined (nodeChunkSize = D/2)

Phase 2: Inter-node all-gather
  Each GPU sends nodeChunkSize to same-local-rank peer on other node
  Result: all GPUs have full D bytes
```

No compute delays needed (AllGather has no reduction).

### 4.4 Hierarchical ReduceScatter (2 phases)

```
Phase 1: Local reduce-scatter
  Same as AllReduce Phase 1: local reduction within each node

Phase 2: Inter-node reduce-scatter
  Same as AllReduce Phase 2: cross-node reduction
  Result: each GPU has its fully-reduced chunk (no all-gather needed)
```

### 4.5 Protocol-Aware Startup Delays

All hierarchical injectors support protocol-aware startup delays for both local and inter-node phases:

- **Local startup** (`SetLocalStartupDelays`): LL=0 (persistent kernel), LL128=8µs, SIMPLE=17µs. Models persistent kernel wakeup — near-zero for small data.
- **Inter-node startup** (`SetInterNodeStartupDelays`): LL=0, LL128=5µs, SIMPLE=10µs. No per-GPU barrier needed since GPUs are already synchronized after local phases.
- **Fullmesh per-step** (`SetFullmeshPerStepStartupDelays`): LL=0, LL128=0, SIMPLE=5µs. Models step-by-step pipeline overhead where real NCCL sends P2P transfers sequentially, not simultaneously.

Without protocol-aware startup, `GetPhaseStartupDelayNs()` adds `perGpu × numGpus = 750 × 16 = 12µs` per phase as barrier synchronization. For small data where real NCCL uses persistent kernels, this overestimates by 150-340%. Protocol-aware startup eliminates this for LL protocol.

---

## 5. Multi-Node Topology

### 5.1 MultiNodeTopologyHelper

Builds a multi-node GPU cluster topology:
- Each node: `gpusPerNode` GPUs + 1 NVSwitch (or fullmesh P2P links)
- Inter-node: each GPU has an RDMA NIC connecting to same-local-rank peers on other nodes
- Supports `fullmesh` inter-node topology (all-to-all same-rank connections) or `ring`
- Dual fabric: NVLink devices for local traffic, RDMA devices for remote traffic

### 5.2 Routing

Each FabricEndpoint has a routing table populated by `MultiNodeTopologyHelper`:
- Local ranks → NVLink devices (fast, low latency)
- Remote ranks → RDMA NIC device (slower, higher latency)
- `GetFabricTypeForDest()` auto-selects fabric type
- FabricHeader `FabricType` field set accordingly: NVLink for intra-node, RoCE for inter-node

### 5.3 VC Credits

Multi-node endpoints need larger VC credits (100MB+) to avoid flow-control bottlenecks for large data transfers. Single-node endpoints use default 64 credits.

---

## 6. Calibration and Validation

### 6.1 C550 16-GPU Hierarchical Calibration (Phase 13f)

**Hardware**: C550 MetaXLink intra-node (302 GB/s aggregate, 500ns latency) + RDMA/RoCE inter-node

**Best calibration parameters**:

| Collective | interBW | interLat | localCD | interCD | per-step | inter-startup | local-startup | Avg err (64KB+) |
|------------|---------|----------|---------|---------|----------|---------------|---------------|----------------|
| AllReduce | 120 Gbps | 30µs | 10µs | 20µs | 0/0/5µs | 0/5µs/10µs | 0/8µs/17µs | **8.7%** |
| AllGather | 400 Gbps | 60µs | 0 | 0 | 0 | 0 | 0 | 15% |
| ReduceScatter | 60 Gbps | 40µs | 10µs | 25µs | 0 | 0 | 0 | 13% |

**AllReduce results (64KB+)**:

| Size | Real MCCL | Simulation | Error |
|------|-----------|-----------|-------|
| 64 KB | 126.7 µs | 118.5 µs | -6.5% |
| 256 KB | 136.5 µs | 132.1 µs | -3.2% |
| 1 MB | 225.1 µs | 239.4 µs | +6.4% |
| 4 MB | 345.3 µs | 312.7 µs | -9.4% |
| 16 MB | 835.7 µs | 605.7 µs | -27.5% |
| 64 MB | 1887.6 µs | 1777.9 µs | -5.8% |
| 256 MB | 7098.4 µs | 6466.6 µs | -8.9% |
| 1 GB | 24796.1 µs | 25221.6 µs | +1.7% |

### 6.2 Calibration Parameter Explanation

| Parameter | Value | Why |
|-----------|-------|-----|
| interBW=120 Gbps | Below physical 200 Gbps | Effective BW after RDMA protocol overhead, DMA setup, NIC processing. NCCL achieves ~60% of peak |
| interLat=30µs | RDMA wire + processing latency | RoCE over Ethernet adds ~5µs wire + ~25µs NIC processing |
| localCD=10µs | Local reduce compute delay | Reduction of 8 local chunks takes ~10µs on GPU |
| interCD=20µs | Inter-node reduce compute delay | Reduction across 2 nodes takes ~20µs |
| fullmeshPerStepSIMPLE=5µs | Per-step pipeline overhead | Real NCCL sends fullmesh P2P step-by-step (7 steps × 5µs = 35µs per phase) |
| interNodeStartupLL=0 | Persistent kernel for small data | LL sizes use persistent kernels — near-zero startup |
| localStartupLL=0 | Persistent kernel for small data | Same — no barrier needed for tiny chunks |
| localStartupSIMPLE=17µs | Barrier + startup for large data | All 16 GPUs must synchronize before starting large transfers |

### 6.3 Structural Limitations

1. **Small sizes (1KB-16KB)**: 96-118% overestimated. Even with LL startup=0, fixed compute delays (10µs + 20µs = 30µs) dominate for sizes where data transfer is <5µs. Compute delays should also be protocol-aware (negligible for LL).

2. **AllReduce 16MB**: -27.5% underestimated. The fullmesh local phase model sends all P2P transfers simultaneously, but real NCCL pipelines them step-by-step. At 16MB, the per-step SIMPLE=5µs × 7 steps = 35µs isn't enough to match real NCCL's overhead (~170µs needed).

3. **AllGather/ReduceScatter**: Small sizes 150-180% overestimated (no protocol-aware startup override applied yet). Applying local/inter startup delays would improve these similarly.

---

## 7. Running the Simulator

### Build
```bash
./ns3 build
```

### Run 16-GPU Hierarchical AllReduce
```bash
./ns3 run "gpu-cluster-sim \
  --numGpus=16 --numNodes=2 --gpusPerNode=8 \
  --intraNodeTopology=fullmesh --intraNodeAlgorithm=fullmesh \
  --bandwidth=302 --latency=500 --fabricType=NVLink \
  --startupLL=5000 --startupLL128=5000 --startupSIMPLE=10000 \
  --startupPerGpuNs=750 --llThreshold=8192 --ll128Threshold=131072 \
  --interNodeFabricType=RoCE --interNodeStartup=0 \
  --interNodeStartupLL=0 --interNodeStartupLL128=5000 \
  --interNodeStartupSIMPLE=10000 \
  --localStartupLL=0 --localStartupLL128=8000 \
  --localStartupSIMPLE=17000 \
  --interNodeBandwidth=120 --interNodeLatency=30000 \
  --localComputeDelay=10000 --interNodeComputeDelay=20000 \
  --fullmeshPerStepLL=0 --fullmeshPerStepLL128=0 \
  --fullmeshPerStepSIMPLE=5000 \
  --collective=allreduce --algorithm=hierarchical \
  --vcCredits=104857600 --dataSize=1048576"
```

### Run Single-Node 8-GPU FullMesh AllReduce
```bash
./ns3 run "gpu-cluster-sim \
  --numGpus=8 --topology=fullmesh --collective=allreduce \
  --dataSize=1048576 --algorithm=fullmesh \
  --bandwidth=265 --latency=500 --fabricType=NVLink \
  --startupLL=5000 --startupLL128=5000 --startupSIMPLE=10000 \
  --startupPerGpuNs=750 --llThreshold=8192 --ll128Threshold=131072"
```

### Key CLI Parameters

| Parameter | Description |
|-----------|-------------|
| `--numGpus` | Total number of GPUs (all nodes combined) |
| `--numNodes` | Number of nodes (multi-node only) |
| `--gpusPerNode` | GPUs per node (multi-node only) |
| `--topology` | Single-node topology: ring, fullmesh, switched |
| `--intraNodeTopology` | Multi-node intra-node topology: fullmesh, switched |
| `--intraNodeAlgorithm` | Multi-node intra-node algorithm: fullmesh, ring |
| `--algorithm` | Collective algorithm: ring, fullmesh, hierarchical, tree, nvls |
| `--collective` | Collective type: allreduce, allgather, reducescatter, alltoall |
| `--bandwidth` | Intra-node link bandwidth (Gbps) |
| `--interNodeBandwidth` | Inter-node link bandwidth (Gbps) |
| `--interNodeLatency` | Inter-node link latency (ns) |
| `--interNodeFabricType` | Inter-node fabric: RoCE, ETH, NVLink |
| `--startupLL/LL128/SIMPLE` | Protocol-aware startup delays (ns) |
| `--startupPerGpuNs` | Per-GPU barrier cost (ns) |
| `--localStartupLL/LL128/SIMPLE` | Protocol-aware local phase startup (ns) |
| `--interNodeStartupLL/LL128/SIMPLE` | Protocol-aware inter-node startup (ns) |
| `--fullmeshPerStepLL/LL128/SIMPLE` | Per-step pipeline delay in fullmesh phases (ns) |
| `--localComputeDelay` | Local reduce compute delay (ns) |
| `--interNodeComputeDelay` | Inter-node reduce compute delay (ns) |
| `--vcCredits` | VC credits in bytes (100MB+ for multi-node) |
| `--dataSize` | Data size in bytes |

### Run Unit Tests
```bash
./ns3 run "test-runner --suite=gpu-cluster"
```

---

## 8. Supported Configurations

| Hardware | Vendor | Fabric | Protocol Model | Topology | Max GPUs |
|----------|--------|--------|----------------|----------|----------|
| A800-80GB | NVIDIA | NVLink 3.0 | NcclProtocolModel | ring | 8 |
| H200-SXM5 | NVIDIA | NVLink 4.0 | NcclProtocolModel | ring/switched | 8 |
| H200 multi-node | NVIDIA | NVLink 4.0 + RoCE | NcclProtocolModel | switched+fullmesh | 16-32+ |
| C550 | MetaX | MetaXLink | NcclProtocolModel | fullmesh | 8 |
| C550 multi-node | MetaX | MetaXLink + RoCE | NcclProtocolModel | fullmesh+fullmesh | 16+ |
| NVL72 | NVIDIA | NVLink 5.0 | NcclProtocolModel | leaf-spine | 72 |
| TPU-v4/v5p | Google | ICI | IciProtocolModel | torus 3D | 4096 |
| Ascend-910B | Huawei | HCCS | HccsProtocolModel | fullmesh | 8 |
| Ascend-UB | Huawei | UB | UbProtocolModel | 2D fullmesh/Clos | 64-8192 |
| MI300X | AMD | xGMI/IF | IfProtocolModel | hypercube | 8 |
| Gaudi3 | Intel | RoCE | RoceProtocolModel | fullmesh | 8 |

---

## 9. Known Limitations

1. **Small-size overestimation (1KB-16KB)**: Protocol-aware startup reduces error from 150-340% to 96-118% for AllReduce, but fixed compute delays (30µs) still dominate for tiny data sizes where transfer time is <5µs. Compute delays should be protocol-aware (zero for LL/LL128).

2. **AllReduce 16MB underestimated (-27.5%)**: The fullmesh local phase model sends all P2P transfers simultaneously, but real NCCL pipelines them step-by-step. The per-step SIMPLE=5µs × 7 steps = 35µs is insufficient at 16MB.

3. **Per-collective inter-node BW**: Each collective has different inter-node data volume and requires separate calibration. AllGather sends 8× more inter-node data than ReduceScatter.

4. **AlltoAll multi-node**: Proxy routing performance needs improvement for realistic multi-node AlltoAll.

5. **No PCIe/DMA modeling**: The ~37-60% gap between theoretical BW and calibrated BW is captured as a single reduced bandwidth parameter, not modeled structurally.

---

*Report date: 2026-05-15*
*Simulator version: ns-3.47 + gpu-cluster module*
*Hardware reference: NVIDIA A800, MetaX C550, NVIDIA H200*