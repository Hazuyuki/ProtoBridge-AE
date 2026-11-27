# GPU/Accelerator Supernode Interconnect Architecture Reference

Comprehensive technical specifications for major GPU/accelerator supernode interconnect
architectures, compiled for the ns-3 GPU cluster simulator project.

---

## 1. NVIDIA NVL72 (72 Blackwell GPUs, Rack-Scale Supernode)

### Overview
The NVL72 is NVIDIA's rack-scale supernode connecting **72 Blackwell GPUs** in a single
NVLink domain, forming one unified memory address space with 13.5 TB of HBM3e.

### Physical Topology: Two-Tier Leaf-Spine (Full Bisection Bandwidth)

- **72 Blackwell GPUs** (B200/B200S class), each with 18 NVLink5 ports
- **9 NVSwitch5 ASICs** total in the rack
  - 6 leaf switches (directly connecting to GPUs)
  - 3 spine switches (interconnecting the leaf switches)
- Each GPU's 18 NVLink5 ports distribute evenly to all 9 NVSwitch5 chips
  (**2 ports per GPU per switch** = 2 x 100 GB/s = 200 GB/s GPU-to-switch)
- Each NVSwitch5 connects to all 72 GPUs (72 GPUs x 2 ports = 144 downlink ports)
  plus spine interconnection ports

### NVLink5 Specifications

| Parameter | Value |
|---|---|
| NVLink generation | 5th (NVLink5) |
| Raw signaling rate per link | 200 Gbps |
| Bandwidth per direction (unidirectional) | 50 GB/s |
| Bidirectional bandwidth per link | 100 GB/s |
| Links per GPU | 18 |
| Total bidirectional per GPU | 1.8 TB/s |
| Total unidirectional per GPU | 900 GB/s |

### NVSwitch5 Specifications

| Parameter | Value |
|---|---|
| Process | TSMC N4 (4nm) |
| Transistor count | ~50 billion |
| Ports per chip | 72 NVLink5 ports |
| Per-port bandwidth | 100 Gbps/direction (50 GB/s/direction) |
| Total bidirectional switching capacity | 14.4 TB/s (72 x 200 Gbps) |
| Cut-through latency | <100 ns port-to-port |
| Power | ~300W per chip |

### Rack Architecture

| Parameter | Value |
|---|---|
| GPUs per rack | 72 |
| NVSwitch5 per rack | 9 (6 leaf + 3 spine) |
| Grace CPUs per rack | 36 (2 GPUs per CPU, GB200 Superchip) |
| Total HBM3e capacity | 13.5 TB (192 GB per GPU x 72) |
| Total NVLink aggregate bandwidth | ~130 TB/s |
| Cable count | >5,000 NVLink5 copper cables |
| Rack power | ~120 kW (liquid cooled) |
| Max hops (GPU-to-GPU) | 2 (leaf->spine->leaf) for cross-leaf; 1 for same-leaf |
| Per-hop latency (NVLink5 wire) | ~100 ns |
| NVSwitch5 traversal latency | ~50-80 ns (cut-through) |
| Total 2-hop latency | ~170-220 ns (same-leaf) or ~250-300 ns (cross-leaf via spine) |

### Memory Domain
- **Single unified memory domain**: All 72 GPUs share one address space
- Max domain size: 72 accelerators

---

## 2. NVIDIA DGX H100 / DGX B200 (8-GPU Node)

### DGX H100 (NVLink4 / NVSwitch3)

| Parameter | Value |
|---|---|
| GPU | H100 (Hopper) |
| NVLink generation | 4th (NVLink4) |
| NVLink ports per GPU | 18 |
| Per-link bandwidth | 50 GB/s bidirectional (25 GB/s per direction) |
| Signaling rate per link | 100 Gbps (PAM4, 50 Gbaud x 2 lanes x 2) |
| Total bidirectional per GPU | 900 GB/s |
| NVSwitch generation | 3rd (NVSwitch3) |
| NVSwitch3 per system | 4 |
| NVSwitch3 ports | 64 NVLink ports |
| NVSwitch3 per-port bandwidth | 50 GB/s bidirectional |
| NVSwitch3 total bidirectional BW | 3.2 TB/s |
| Topology | Full all-to-all via 4 NVSwitch3 |
| GPU groups | 2 groups of 4 GPUs each |
| Intra-group | Direct NVLink full mesh (6 links per pair) |
| Inter-group | Through NVSwitch3 (12 links per GPU) |
| PCIe | Gen5 x16 (64 GB/s bidirectional) |
| NVLink-Network | Up to 256 GPUs at 900 GB/s per GPU |
| Per-hop latency (NVLink4) | ~160 ns |
| NVSwitch3 latency | ~100-150 ns |

### DGX B200 (NVLink5 / NVSwitch4)

| Parameter | Value |
|---|---|
| GPU | B200 (Blackwell) |
| NVLink generation | 5th (NVLink5) |
| NVLink ports per GPU | 18 |
| Per-link bandwidth | 100 GB/s bidirectional (50 GB/s per direction) |
| Signaling rate per link | 200 Gbps |
| Total bidirectional per GPU | 1.8 TB/s |
| NVSwitch generation | 4th (NVSwitch4) |
| NVSwitch4 per system | 4 (confirmed; some configs use 2) |
| NVSwitch4 ports | 72 NVLink ports |
| NVSwitch4 per-port BW | 100 Gbps/direction |
| NVSwitch4 total bidirectional BW | 14.4 TB/s |
| Topology | Full all-to-all via NVSwitch4 |
| Per GPU port distribution | 18 ports / 4 switches = ~4-5 ports per switch |
| NVLink-Network | Scale-out beyond single node |
| Per-hop latency (NVLink5) | ~100 ns |
| NVSwitch4 latency | <100 ns |

### DGX A100 (NVLink3 / NVSwitch2) -- Reference

| Parameter | Value |
|---|---|
| Total bidirectional per GPU | 600 GB/s (12 links x 50 GB/s) |
| NVSwitch2 per system | 6 |
| NVLink3 per-hop latency | ~250 ns |

---

## 3. Google TPU v4 and TPU v5p (ICI Interconnect)

### TPU v4 -- ICI Specifications

| Parameter | Value |
|---|---|
| Pod size | 4,096 chips |
| Topology | 3D torus |
| ICI links per chip | 4 (in 2 of 3 spatial dimensions, +/- direction) |
| Per-link bandwidth | 100 GB/s per direction (200 GB/s bidirectional) |
| Aggregate ICI per chip | 400 GB/s unidirectional / 800 GB/s bidirectional |
| Slice structure | 4x4x16 = 256 chips per slice (3D torus within slice) |
| Inter-slice | Optical Circuit Switches (OCS) connect 16 slices |
| Per-hop latency (ICI) | ~100 ns one-way |
| Routing | Dimension-order routing on torus |
| Collective optimization | log(N) hop efficiency via pipelined dimension-order |
| Max hops in 4x4x4 torus | ~6 hops (worst case within a 64-chip sub-slice) |
| Peak compute (pod) | ~1.1 exaflops BF16 |

**Note**: TPU v4 uses OCS (optical circuit switches) to dynamically reconfigure
inter-slice connectivity, allowing the topology to adapt for different workloads.

### TPU v5p -- ICI Specifications

| Parameter | Value |
|---|---|
| Pod size | 8,932 chips (official Google figure) |
| Topology | 3D torus |
| ICI links per chip | 6 (3 dimensions x +/- direction each) |
| Per-link bandwidth | 200 GB/s per direction (400 GB/s bidirectional) |
| Aggregate ICI per chip | 1,200 GB/s unidirectional / 2,400 GB/s bidirectional |
| Per-chip peak compute | 95.9 TFLOPS BF16 |
| HBM per chip | 95 GB, 2,800 GB/s bandwidth |
| Per-hop latency (ICI) | Similar to v4 (~100 ns, possibly lower) |
| Routing | Dimension-order with adaptive enhancements |

### TPU Comparison Table

| Feature | TPU v4 | TPU v5p |
|---|---|---|
| Pod size | 4,096 | 8,932 |
| ICI links/chip | 4 | 6 |
| Per-link bidir BW | 200 GB/s | 400 GB/s |
| Aggregate bidir/chip | 800 GB/s | 2,400 GB/s |
| Topology | 3D torus + OCS | Full 3D torus |
| HBM/chip | 32 GB | 95 GB |
| Max domain | 4,096 (single pod) | 8,932 (single pod) |

---

## 4. Huawei Ascend 910B / UBMesh / HCCS

### Ascend 910B -- HCCS Interconnect

| Parameter | Value |
|---|---|
| Da Vinci Cores | 96 |
| FP16 compute | 320 TFLOPS |
| INT8 compute | 640 TOPS |
| HBM2e | 64 GB, 1.2 TB/s bandwidth |
| TDP | 350W |

### HCCS (Huawei Cache Coherent System / Chip Communication System)

| Parameter | Value |
|---|---|
| Total HCCS bandwidth | 392 GB/s (aggregate) |
| HCCS links per chip | 8 (external links for inter-chip) |
| Per-link bandwidth | ~49 GB/s |
| HCCS lanes per link | 8 (serial differential pairs) |
| Per-lane bandwidth | ~6.125 GB/s (unidirectional) / ~12.25 GB/s bidirectional |
| Topology (intra-chip) | 4x4 mesh of Da Vinci core clusters with HCCS routers |
| Topology (inter-chip, 8-NPU node) | Full mesh (up to 8 NPUs, no external switch needed) |
| Mesh router ports | 8 per router node |
| Max hops within 8-NPU node | 2 (mesh/hypercube topology) |
| Cross-node | RoCE (RDMA over Converged Ethernet), ~12.5 GB/s per NIC port |

### UBMesh (Unified Bus Mesh) -- ISCA 2025

| Parameter | Value |
|---|---|
| Topology type | 2D mesh (unified bus) |
| Innovation | Merges 3 previously separate networks (data, control, event) |
| VC partitioning | Virtual channels for traffic class differentiation |
| Routing | Dimension-order with adaptive routing enhancements |
| Scaling | From die-level to rack-level under one protocol |
| Target chip | Next-gen Ascend (likely 910C or beyond) |
| Advantage | Dynamic bandwidth sharing across traffic classes |

### HCCS vs NVLink Comparison

| Interconnect | BW per chip | Links | Topology |
|---|---|---|---|
| HCCS (910B) | 392 GB/s | 8 | Mesh |
| NVLink3 (A100) | 600 GB/s | 12 | Full mesh w/ switch |
| NVLink4 (H100) | 900 GB/s | 18 | Full mesh w/ switch |

---

## 5. AMD MI300X Infinity Fabric

### Package-Level Architecture (Chiplet Design)

| Parameter | Value |
|---|---|
| XCDs (Compute Dies) | 6 (each with GPU compute cores, 228 CUs total) |
| GCDs (Memory/IO Dies) | 4 (each with HBM3 stacks) |
| I/O Die (base) | 1 (handles PCIe/xGMI external links) |
| HBM3 total | 192 GB (8 stacks), 5.3 TB/s bandwidth |

### Internal XCD Mesh (IF3 -- Infinity Fabric Gen 3)

| Parameter | Value |
|---|---|
| Link type | Infinity Fabric 3 (IF3), die-to-die within package |
| Topology | Mesh/ring connecting all 6 XCDs to each other and 4 GCDs |
| IF3 link width | 16 bytes per link (128-bit data path) |
| Per-link bandwidth | ~32 GB/s bidirectional |
| Total XCD-XCD IF3 BW | ~384 GB/s aggregate |
| XCD-to-GCD IF3 BW | Each XCD connects to 2 GCDs |
| Intra-package latency | ~5-10 ns (XCD-to-XCD within package) |

### External Infinity Fabric (xGMI3 -- Node-Level)

| Parameter | Value |
|---|---|
| External links per GPU | 8 xGMI3 links |
| Per-link bandwidth | 36 GB/s bidirectional (18 GB/s per direction) |
| Link signaling | 32 GT/s, 16 lanes per link |
| Total aggregate external BW | 576 GB/s bidirectional (8 x 36 GB/s x 2) |
| Per GPU unidirectional | 288 GB/s |
| Node topology (8-GPU) | Hypercube (4D hypercube: 2^4 = 8 nodes) |
| Direct links per GPU | 4 (to 4 neighbors in hypercube) |
| Max hop distance | 4 hops (worst case in 4D hypercube) |
| 1-hop latency | ~100-200 ns (external xGMI link) |
| 2-hop latency | ~200-400 ns |
| Coherent fabric | Yes -- unified memory across 8 GPUs (~1.5 TB total) |

### Important Topology Note

In an 8-GPU MI300X node (e.g., Dell XE9680):
- Each GPU has 8 xGMI links, but the hypercube topology means only 4 are
  direct 1-hop connections. The remaining 4 links provide alternative paths
  or connect to intermediate GPUs for routing.
- **Not full all-to-all**: unlike DGX H100 (which achieves full 900 GB/s
  between every pair via NVSwitch), MI300X has lower bandwidth for pairs
  that require multi-hop routing through the hypercube.

### Comparison with NVIDIA

| Feature | MI300X | H100 (NVLink4) |
|---|---|---|
| Per-GPU bidir BW | 576 GB/s | 900 GB/s |
| External links | 8 (xGMI) | 18 (NVLink) |
| Node topology | 4D hypercube | Full mesh via NVSwitch3 |
| Max hops | 4 | 1 (through NVSwitch) |
| Per-hop latency | ~100-200 ns | ~160 ns (NVSwitch) |

---

## 6. Intel Gaudi2 / Gaudi3 (Integrated RoCE NICs)

### Gaudi2 Interconnect

| Parameter | Value |
|---|---|
| RoCE NICs per chip | 10 (integrated, RoCEv2) |
| Scale-up NICs (intra-node) | ~7 |
| Scale-out NICs (inter-node) | ~3 |
| Per-NIC bandwidth | ~100 Gbps bidirectional (~12.5 GB/s) |
| Total aggregate BW | ~1 TB/s (100 Gbps x 10) |
| Node topology | Full mesh (8 chips, all-to-all via RoCE) |
| No external switch needed | For intra-node communication |
| Scale-out | Standard Ethernet TOR switches |

### Gaudi3 Interconnect (HotChips 2024)

| Parameter | Value |
|---|---|
| RoCE NICs per chip | 24 (integrated, RoCEv2 Gen 2) |
| Scale-up NICs | 21 (intra-node, direct chip-to-chip) |
| Scale-out NICs | 3 (inter-node, to Ethernet switches) |
| Per-NIC bandwidth | 25 Gb/s |
| Total aggregate BW | 600 Gb/s (24 x 25 Gb/s) |
| Node topology | Full mesh (8 chips, all-to-all) |
| No external switch needed | For intra-node (scale-up links) |
| Scale-out | Standard Ethernet switches |
| HBM | 128 GB HBM3e, ~3.2 TB/s bandwidth |
| Process | TSMC 5nm |
| Compute units | 8 MME + 24 TPC |
| SRAM | 96 MB local |

### Key Architecture Philosophy

Intel's approach differs fundamentally from NVIDIA's:
- **No proprietary interconnect**: Uses standard Ethernet/RoCEv2
- **Integrated NICs on die**: Eliminates PCIe bottleneck for multi-node
- **No NVSwitch-like component**: Scale-up within node uses direct chip-to-chip
  RoCE links (full mesh of 8 GPUs); scale-out uses standard Ethernet switches
- **Composable infrastructure**: Can scale with commodity Ethernet networking

### Gaudi Node Topology (8 chips)

```
Each Gaudi3 chip has 21 scale-up NICs connecting to 7 other chips
in the node = 3 NICs per peer (21 / 7 = 3 links per pair)
This creates a full mesh with 3 parallel RoCE links per pair
```

---

## Summary Comparison Table

| System | Topology | Per-GPU Bidir BW | Links/Chip | Max Domain | Max Hops | Per-Hop Latency |
|---|---|---|---|---|---|---|
| NVL72 (72 B200) | Leaf-Spine (9 NVSw5) | 1.8 TB/s | 18 NVLink5 | 72 | 2 | ~100-220 ns |
| DGX B200 (8 B200) | Full mesh (4 NVSw4) | 1.8 TB/s | 18 NVLink5 | 8 | 1 | ~100 ns |
| DGX H100 (8 H100) | Full mesh (4 NVSw3) | 900 GB/s | 18 NVLink4 | 8 | 1 | ~160 ns |
| DGX A100 (8 A100) | Full mesh (6 NVSw2) | 600 GB/s | 12 NVLink3 | 8 | 1 | ~250 ns |
| TPU v4 | 3D torus + OCS | 800 GB/s | 4 ICI | 4,096 | ~6 | ~100 ns |
| TPU v5p | 3D torus | 2,400 GB/s | 6 ICI | 8,932 | varies | ~100 ns |
| Ascend 910B | Mesh (HCCS) | 392 GB/s | 8 HCCS | 8 (node) | 2 | ~100-200 ns |
| MI300X | Hypercube (IF) | 576 GB/s | 8 xGMI | 8 (node) | 4 | ~100-200 ns |
| Gaudi3 | Full mesh (RoCE) | 600 Gb/s | 24 NICs | 8 (node) | 1 | ~us range |
| Gaudi2 | Full mesh (RoCE) | 1 TB/s | 10 NICs | 8 (node) | 1 | ~us range |

---

## Routing & Multi-Hop Details

### NVIDIA NVL72
- Leaf-Spine: same-leaf (1 hop through leaf NVSwitch5), cross-leaf (2 hops:
  leaf -> spine -> leaf)
- Full bisection bandwidth: no oversubscription
- NVSwitch5 uses source MAC learning for L2 routing

### NVIDIA DGX (8-GPU)
- All traffic goes through NVSwitch (1 hop)
- NVSwitch provides full crossbar switching
- Source MAC learning for address resolution

### Google TPU (ICI Torus)
- Dimension-order routing: route along X, then Y, then Z dimensions
- Collective operations pipelined across dimensions
- OCS (v4) allows dynamic reconfiguration of inter-slice topology
- log(N) hop collective efficiency

### AMD MI300X (Hypercube)
- Bit-dimension routing: correct one dimension per hop
- Deterministic, deadlock-free for dimension-ordered routing
- 4D hypercube: 16 possible 4-bit addresses, each link flips one bit
- Not all-to-all: some pairs require up to 4 hops

### Huawei Ascend 910B (HCCS Mesh)
- Mesh/hypercube: max 2 hops within 8-NPU node
- Dimension-order routing within mesh
- Cross-node via RoCE (standard Ethernet)

### Intel Gaudi (RoCE Mesh)
- Full mesh within node: direct 1-hop between any pair
- Standard IP routing for scale-out
- RoCEv2 protocol for RDMA transfers

---

## Sources

- NVIDIA Blackwell Architecture Whitepaper (GTC 2024)
- HotChips 2024: NVIDIA NVSwitch5/NVLink5 presentation by Bob Patti
- NVIDIA DGX H100/B200 Architecture Whitepapers
- AnandTech: NVIDIA Blackwell Architecture In-Depth
- SemiAnalysis: NVL72 Architecture, DGX B200 Deep Dive
- The Next Platform: NVSwitch5 HotChips 2024 coverage
- Norrie et al., "TPU v4: An Optically Reconfigurable Supercomputer"
  (arxiv:2304.02567, ISCA 2023)
- Google Cloud TPU v5p Architecture Documentation
- HotChips 35: Google TPU v5p Presentation
- Chips and Cheese: Huawei Ascend 910B AI Processor Deep Dive
- Huawei Ascend 910B Product Brief
- UBMesh: ISCA 2025 paper (Huawei)
- AMD Instinct MI300X Architecture Whitepaper
- AMD CDNA 3 Architecture (HotChips 2023)
- Dell PowerEdge XE9680 Technical Specification
- Intel Gaudi3 HotChips 2024 Presentation
- ServeTheHome: Intel Gaudi3 AI Accelerator Architecture
- The Next Platform: Intel Gaudi3 Networking Architecture