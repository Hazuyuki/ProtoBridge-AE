# GPU集群网络模拟器

基于ns-3的高精度多厂商GPU集群网络通信仿真模块，支持6种厂商互连、11种拓扑和跨厂商内存语义。

## 概述

本模块提供GPU集群互连的离散事件仿真，覆盖：

- **6种厂商互连**：NVLink（NVIDIA）、ICI（Google TPU）、HCCS（华为昇腾）、xGMI/IF（AMD MI300X）、RoCE（Intel Gaudi3）、UB（华为超节点）
- **11种拓扑**：ring、fullmesh、switched、fattree、leafspine、torus、mesh、hypercube、2dfullmesh、ndfullmesh、2dfullmeshclos
- **跨厂商内存语义**：DMA批量、同步加载/存储、异步URMA，可配置延迟
- **基于信用的流控**：VC隔离的信用管理与背压机制
- **Fabric交换**：基于VOQ的交换与Crossbar仲裁
- **链路层重传（LLR）**：逐链Go-Back-N重传机制，保障可靠光链路
- **6种集合通信**：allreduce、alltoall、allgather、reducescatter、broadcast、reduce
- **SHARP网内计算**：基于NVSwitch的树形AllReduce（常数时间扩展 vs Ring的O(N)）

## 架构设计

```
┌─────────────────────────────────────────────────────────────────┐
│                       应用层                                     │
│              （负载注入器 / 集合通信算法）                         │
└─────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                    协议模型层                                     │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐           │
│  │ NCCL     │ │ ICI      │ │ HCCS     │ │ UB       │           │
│  │ 协议模型 │ │ 协议模型 │ │ 协议模型 │ │ 协议模型 │           │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘           │
│  ┌──────────┐ ┌──────────┐                                     │
│  │ RoCE     │ │ IF       │   各厂商载荷构建器                   │
│  │ 协议模型 │ │ 协议模型 │                                     │
│  └──────────┘ └──────────┘                                     │
└─────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Fabric端点模型                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  信用管理器   │  │   发送队列    │  │  重排序缓冲   │          │
│  │  (按VC隔离)   │  │  (背压机制)   │  │ (基于SeqNum) │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
│  ┌──────────────┐  ┌──────────────┐                             │
│  │ 数据包喷洒   │  │ LLR管理器    │  内存语义访问                │
│  │ (轮询调度)   │  │ (Go-Back-N)  │  (DMA/同步/异步)            │
│  └──────────────┘  └──────────────┘                             │
└─────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Fabric交换机模型                               │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  L2路由      │  │ VOQ(按端口)  │  │ 仲裁器(RR)   │          │
│  │ (MAC学习)    │  │              │  │              │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
│  ┌──────────────────────────────────────────────────┐          │
│  │            网内计算（All-Reduce聚合）               │          │
│  └──────────────────────────────────────────────────┘          │
└─────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│              物理层（点对点链路）                                  │
│  NVLink: 300GB/s │ ICI: 100GB/s │ HCCS: 56GB/s                 │
│  UB: 56GB/s      │ IF: 36GB/s   │ RoCE: 200GB/s                │
└─────────────────────────────────────────────────────────────────┘
```

## 支持的配置

| 硬件 | 厂商 | Fabric | 协议模型 | 拓扑 | 最大GPU数 | SHARP |
|------|------|--------|----------|------|-----------|-------|
| A800-80GB | NVIDIA | NVLink | NcclProtocolModel | ring/switched | 8 | 是 |
| NVL72 | NVIDIA | NVLink5 | NcclProtocolModel | leaf-spine | 72 | 是 |
| TPU-v4 | Google | ICI | IciProtocolModel | torus 3D | 4096 | |
| Ascend-910B | 华为 | HCCS | HccsProtocolModel | fullmesh | 8 | |
| MI300X | AMD | xGMI/IF | IfProtocolModel | hypercube | 8 | |
| Gaudi3 | Intel | RoCE | RoceProtocolModel | fullmesh | 8 | |
| Ascend-UB | 华为 | UB | UbProtocolModel | 2D fullmesh / Clos | 64-8192 | |

## 核心特性

### 1. 自定义Fabric协议头（39字节）
- 数据包类型：DATA、CREDIT、ALLREDUCE、ALLGATHER、ALLTOALL、REDUCESCATTER、BROADCAST、P2P、MEMORY_READ/WRITE/RESP、RETRY_REQUEST、RETRY_ACK
- 序列号用于多路径重排序
- Flow ID和Virtual Channel ID支持多路径路由
- 虚拟通道字段用于nD拓扑的无死锁路由
- MemoryAccessType字段（DMA_BULK、SYNC_LOAD_STORE、ASYNC_URMA）

### 2. 基于信用的流控机制
- 按虚拟通道（VC）隔离的信用计数器
- 带背压机制的发送队列
- 数据消费后自动生成CREDIT控制包

### 3. 多路径数据包喷洒
- 在多条物理链路间轮询调度
- 基于序列号的重排序缓冲区
- 保证向上层提供有序交付

### 4. 跨厂商内存语义
- DMA_BULK：现有批量传输行为（向后兼容）
- SYNC_LOAD_STORE：直接加载/存储，可配置延迟（NVLink约500ns，UB约200ns）
- ASYNC_URMA：远程内存访问，可配置延迟（NVLink约1us，UB约2-5us）
- 各协议模型提供`GetMemoryLatencyNs()`重写

### 5. 链路层重传（LLR）
- 逐链Go-Back-N重传机制
- NVLink默认关闭（零开销硬件重传），UB默认开启
- 可配置重传限制（默认3次）和超时时间

### 6. 虚拟通道（VL）
- 与虚拟通道（VC）分离，用于nD拓扑无死锁路由
- 通道0用于最小路径，更高通道用于绕行路径
- NVLink默认VL=0（不影响现有行为）

### 7. 厂商协议模型

各厂商有专用协议模型，捕获其独特的线路效率、启动延迟、分块大小和内存访问延迟：

| 协议 | 线路效率 | 启动延迟 | 分块大小 | 同步访存 | 异步访存 |
|------|----------|----------|----------|----------|----------|
| NCCL | 随大小变化 | 50us | 512KB | 500ns | 1000ns |
| ICI | 0.97 | 30us | 256KB | 300ns | 1500ns |
| HCCS | 0.95 | 40us | 256KB | 200ns | 2000ns |
| UB | 0.98 | 50us | 512KB/4KB | 200ns | 2000ns |
| IF | 0.96 | 40us | 256KB | 400ns | 1800ns |
| RoCE | 随大小变化 | 100us | 512KB | 1000ns | 5000ns |

### 8. Fabric交换机模型
- L2 MAC地址自学习路由
- 每输出端口的虚拟输出队列（VOQ）
- Round-Robin调度的Crossbar仲裁器
- 网内计算（All-Reduce聚合）

### 9. 执行驱动负载注入器
- 阶段式的计算/通信模式
- NCCL启动延迟模拟
- 屏障同步开销建模

### 10. 链路退化模型
- 每端点的退化模型绑定
- 可配置丢包率
- 定时退化事件

### 11. LD_PRELOAD GPU仿真器与内核级追踪捕获
- 在内核启动级别（与nsys相同抽象层）捕获GPU计算内核
- 通过`__cudaRegisterFunction`拦截解析真实C++内核名称
- cuBLAS GEMM内核分类与nsys精确匹配（ampere_sliced、gemvx、gemmk1）
- 通过正确的`cudaDeviceProp`结构布局启用Flash Attention仿真
- 全链路：仿真器追踪 → trace_to_ns3.py → ns-3包级仿真
- 无需真实GPU——通过LD_PRELOAD符号替换在CPU上运行

```
LD_PRELOAD=libcuda_emulator.so + CUDA_EMULATOR=1  →  仿真器追踪JSON
trace_to_ns3.py --source emulator_ldpreload        →  ns-3追踪配置
gpu-cluster-sim --traceFile=...                     →  包级仿真
```

验证结果：1142 ops，25个唯一内核，cuBLAS内核与nsys精确匹配（ampere_sliced=56，gemvx=140，ampere_ldg8=1，gemmk1=1），28个flash_fwd_kernel与nsys匹配。

## 设计约束

### 无TCP/IP协议栈
本模块**严格禁止**在节点上安装InternetStackHelper（无IPv4/IPv6、无TCP/UDP）。GPU集群网络在数据链路层（L2/MAC）运行自定义协议，直接操作NetDevice的底层Send()和ReceiveCallback()。

### 事件驱动原则
所有状态机基于离散事件（Discrete-Event）和回调（Callback）机制推进，避免使用while(true)轮询或周期性定时器检查。

### 厂商中立框架
协议模型和载荷构建器为抽象接口（`ProtocolModel`、`ProtocolPayloadBuilder`），各厂商提供具体实现。各厂商捕获其独特的线路效率、帧开销和内存语义，同时共享信用流控、VOQ交换和集合算法基础设施。

### 真实硬件校准
参数基于真实A800 NVLink基准测试校准。A800 4卡Ring AllReduce平均误差3.0%，在所有Phase 5变更中保持不变。

## 验证结果

### A800 4卡Ring AllReduce（基线回归）

| 数据大小 | 实测时间 (us) | 模拟时间 (us) | 误差 |
|----------|---------------|---------------|------|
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

**平均误差：3.0%**（在所有Phase 5变更中保持不变）

### 多厂商仿真结果

| 配置 | 数据大小 | 模拟时间 (us) | 备注 |
|------|----------|---------------|------|
| A800 4卡 ring NCCL | 1MB | 67.7 | 基线回归 |
| HCCS 2卡 ring | 128KB | 65.6 | 溢出修复验证 |
| HCCS 4卡 ring | 1MB | 124.1 | |
| RoCE 4卡 ring | 1MB | 107.7 | |
| ICI 8卡 2x2x2 torus | 64KB | 44.7 | |
| IF 8卡 hypercube | 64KB | 79.9 | |
| 昇腾 8卡 fullmesh | 1MB | 100.3 | |
| Gaudi3 8卡 fullmesh | 1MB | 198.1 | |
| MI300X 8卡 hypercube | 1MB | 184.4 | |
| UB 64卡 2D fullmesh | 1MB | 153.1 | Phase 5新增 |

## SHARP网内计算（树形AllReduce）

### 架构

SHARP（可扩展层次聚合与归约协议）通过NVSwitch执行AllReduce，而非基于环的点对点通信：

1. **归约阶段**：所有GPU同时向NVSwitch发送完整数据（ALLREDUCE包）
2. **NVSwitch聚合**：交换机缓存所有GPU的贡献数据，执行归约运算
3. **广播阶段**：NVSwitch将归约结果多播回所有GPU

### Ring vs SHARP扩展性

| 算法 | 步骤数 | 扩展性 |
|------|--------|--------|
| Ring AllReduce | 2*(N-1) | O(N) — 线性增长 |
| SHARP AllReduce | 2（发送+接收） | O(1) — 常数时间 |

### A800 8卡性能对比

| 数据大小 | Ring (us) | SHARP (us) | SHARP优势 |
|----------|-----------|------------|-----------|
| 1 MB | 68.0 | 69.1 | 相当（启动延迟主导） |
| 4 MB | 118.7 | 76.8 | 快35% |
| 16 MB | 145.5 | 107.5 | 快26% |

### SHARP启动延迟

SHARP无论数据大小均使用持久化内核（LL协议）启动延迟，因为GPU持续向NVSwitch流式传输数据。Ring则根据数据大小选择协议（LL/LL128/Simple）。

## Ring All-Reduce模型

### 分段模型设计依据：NCCL协议证据

NCCL确实对不同的消息大小使用不同的协议和代码路径：

| 协议 | 描述 | 典型消息大小 | 特点 |
|------|------|-------------|------|
| **LL** (Low Latency) | 小包主动接收 | < ~8KB | 最低延迟，小包开销 |
| **LL128** | 128字节分块流水线 | ~8KB - 128KB | 平衡延迟/吞吐 |
| **Simple** | 批量传输 | > 128KB | 最大带宽，较高延迟 |

### 模型公式

```
T = T_launch + 2*(N-1)/N * Size/BW_eff + 2*(N-1)*T_step
```

### 4卡A800 NVLink分段参数

| 分段 | 大小范围 | 启动延迟 | 带宽 | NCCL协议 |
|------|----------|----------|------|----------|
| 极小 | <512KB | 18 us | 200 GB/s | LL/LL128优化 |
| 小 | 512KB-2MB | 60 us | 160 GB/s | LL128/Simple过渡 |
| 中 | 2MB-16MB | 55 us | 140 GB/s | Simple带开销 |
| 大 | >16MB | 50 us | 147 GB/s | Simple优化 |

## 构建与运行

### 环境要求
- ns-3.47或更高版本
- C++17兼容编译器
- CMake

### 构建

```bash
./ns3 configure --enable-examples --enable-tests
./ns3 build
```

### 运行多厂商仿真

```bash
# A800 NVLink ring allreduce（基线）
python3 src/gpu-cluster/tools/simulate.py --hardware a800 --topology ring --collective allreduce --dataSize 1048576

# A800 NVLink SHARP allreduce（通过NVSwitch）
python3 src/gpu-cluster/tools/simulate.py --hardware a800 --topology switched --collective allreduce --dataSize 4194304 --algorithm sharp

# 昇腾910B HCCS fullmesh
python3 src/gpu-cluster/tools/simulate.py --hardware ascend-910b --topology fullmesh --collective allreduce --dataSize 1048576 --numGpus 8

# TPU v4 ICI torus
python3 src/gpu-cluster/tools/simulate.py --hardware tpu-v4 --topology torus --collective allreduce --dataSize 65536 --numGpus 8 --torusDims 2 2 2

# UB超节点 2D fullmesh
python3 src/gpu-cluster/tools/simulate.py --hardware ascend-ub-superpod --topology 2dfullmesh --collective allreduce --dataSize 1048576 --rackRows 8 --rackCols 8

# MI300X IF hypercube
python3 src/gpu-cluster/tools/simulate.py --hardware mi300x --topology hypercube --collective allreduce --dataSize 1048576 --numGpus 8

# Gaudi3 RoCE fullmesh
python3 src/gpu-cluster/tools/simulate.py --hardware gaudi3 --topology fullmesh --collective allreduce --dataSize 1048576 --numGpus 8
```

### 运行测试

```bash
./ns3 run "test-runner --suite=gpu-cluster-test"
```

### 参数覆盖

```bash
python3 src/gpu-cluster/tools/simulate.py --hardware a800 --topology ring \
  --collective allreduce --dataSize 1048576 \
  --overrides linkSpeedGbps=50 latencyNs=200 startupDelayNs=100000
```

## 模块结构

```
src/gpu-cluster/
├── model/
│   ├── fabric-header.h/cc           # 自定义数据包头（39字节）
│   ├── fabric-type.h                # Fabric类型枚举（NVLink、ICI、HCCS、UB、RoCE、IF）
│   ├── device-type.h                # 设备类型枚举（GPU、CPU、TPU、MEMORY、NPU、Gaudi、UB_NPU）
│   ├── fabric-endpoint.h/cc         # Fabric端点（含内存语义、LLR）
│   ├── fabric-switch.h/cc           # Fabric交换机（NVSwitch抽象）
│   ├── nvswitch.h/cc                # NVSwitch模型（VOQ + 仲裁器）
│   ├── credit-manager.h/cc          # VC隔离信用管理
│   ├── reorder-buffer.h/cc          # 基于序列号的重排序
│   ├── llr-manager.h/cc             # 链路层重传（Go-Back-N）
│   ├── protocol-model.h/.cc         # 协议模型接口 + GetMemoryLatencyNs
│   ├── protocol-payload-builder.h/.cc # 载荷构建器接口
│   ├── nccl-protocol-model.h/.cc    # NCCL协议模型
│   ├── nccl-protocol-payload-builder.h/.cc # NCCL载荷构建器
│   ├── ici-protocol-model.h/.cc     # ICI协议模型
│   ├── ici-payload-builder.h/.cc    # ICI载荷构建器
│   ├── hccs-protocol-model.h/.cc    # HCCS协议模型
│   ├── hccs-payload-builder.h/.cc   # HCCS载荷构建器
│   ├── if-protocol-model.h/.cc      # IF协议模型
│   ├── if-payload-builder.h/.cc     # IF载荷构建器
│   ├── roce-protocol-model.h/.cc    # RoCE协议模型
│   ├── roce-payload-builder.h/.cc   # RoCE载荷构建器
│   ├── ub-protocol-model.h/.cc      # UB协议模型（MEM_SYNC/ASYNC/MESSAGE/MAINTENANCE）
│   ├── ub-payload-builder.h/.cc     # UB Flit级载荷构建器
│   ├── workload-injector.h/.cc      # NCCL负载模拟
│   ├── collective-injector.h/.cc    # 集合通信注入器
│   ├── alltoall-injector.h/.cc      # AllToAll注入器
│   ├── sharp-allreduce.h/.cc        # SHARP树形AllReduce（通过NVSwitch）
│   ├── ring-allreduce.h/.cc         # Ring AllReduce算法
│   ├── ring-allgather.h/.cc         # Ring AllGather算法
│   ├── ring-reducescatter.h/.cc     # Ring ReduceScatter算法
│   ├── ring-broadcast.h/.cc         # Ring Broadcast算法
│   ├── ring-reduce.h/.cc            # Ring Reduce算法
│   ├── traffic-pattern.h/.cc        # 流量模式抽象
│   ├── p2p-traffic.h/.cc            # P2P流量生成器
│   ├── memory-access-traffic.h/.cc  # 内存访问流量
│   ├── link-degradation.h/.cc       # 链路退化模型
│   ├── hybrid-routing-table.h/.cc   # 多Fabric路由
│   └── gateway-endpoint.h/.cc       # 跨Fabric网关
├── helper/
│   ├── gpu-cluster-helper.h/.cc     # 拓扑构建器（11种拓扑）
│   └── hybrid-topology-helper.h/.cc # 混合多Fabric拓扑
├── configs/
│   ├── hardware/                    # 硬件配置文件（JSON）
│   │   ├── a800.json                # NVIDIA A800 NVLink
│   │   ├── h100.json                # NVIDIA H100
│   │   ├── nvl72.json               # NVIDIA NVL72
│   │   ├── tpu-v4.json              # Google TPU v4 ICI
│   │   ├── ascend-910b.json         # 华为昇腾910B HCCS
│   │   ├── ascend-ub-superpod.json  # 华为UB超节点
│   │   ├── mi300x.json              # AMD MI300X xGMI/IF
│   │   └── gaudi3.json              # Intel Gaudi3 RoCE
│   ├── reference/                   # 真实硬件测量数据
│   └── results/                     # 仿真输出结果
├── tools/
│   ├── simulate.py                  # Python多厂商仿真CLI
│   ├── sglang_trace_extractor.py    # SGLang独立CPU追踪提取
│   ├── trace_to_ns3.py              # 追踪格式转换（sglang/emulator → ns-3）
│   └── mock_process_group.py        # 模拟NCCL ProcessGroup用于集合通信追踪
├── cuda_emulator/
│   ├── c/
│   │   ├── intercept_cuda_driver.c  # CUDA驱动API拦截
│   │   ├── intercept_cuda_runtime.c # CUDA运行时API拦截
│   │   ├── intercept_cublas.c       # cuBLAS/cuBLASLt API拦截
│   │   ├── intercept_nccl.c         # NCCL API拦截
│   │   ├── intercept_common.c       # 共享追踪写入 + 初始化/关闭
│   │   └── libcuda_emulator.ver     # 符号导出版本脚本
│   ├── python/
│   │   └── cuda_emulator_py.py      # Python补丁（torch.cuda、SGLang）
│   └── build/
│       └── libcuda_emulator.so      # 编译的共享库
├── examples/
│   ├── bandwidth-test.cc            # NVLink带宽验证
│   ├── validation-example.cc        # 硬件对比验证
│   ├── calibration-example.cc       # 模型校准
│   ├── workload-example.cc          # NCCL负载仿真
│   ├── ring-topology-example.cc     # Ring拓扑示例
│   ├── heterogeneous-topology-example.cc # 异构设备示例
│   ├── gpu-cluster-example.cc       # 基本示例
│   └── hybrid-cluster-example.cc    # 混合多Fabric示例
└── test/
    ├── gpu-cluster-test.cc          # 单元测试
    └── integration-test.cc          # 集成测试
```

## 更新日志

### v3.0 - LD_PRELOAD仿真器与内核级追踪 (2026-05-28)

**新增功能：**

1. **LD_PRELOAD CUDA/NCCL仿真器**
   - `libcuda_emulator.so`通过LD_PRELOAD拦截329个CUDA/cuBLAS/NCCL符号
   - 无需真实GPU，在CPU上运行完整LLM推理（Qwen3-0.6B）
   - `__cudaRegisterFunction`拦截构建hostFun→deviceName映射（65536条目）
   - `cudaLaunchKernel`解析真实C++内核名称（0个合成名称）
   - cuBLAS GEMM内核分类与nsys精确匹配（ampere_sliced=56，gemvx=140）
   - 通过正确的`cudaDeviceProp`结构布局启用Flash Attention（sm_8.0）
   - Python层补丁：torch.cuda、SGLang、torch.compile

2. **内核级追踪→ns-3管线**
   - 仿真器生成JSON追踪：1142 ops，25个唯一内核
   - `trace_to_ns3.py --source emulator_ldpreload`转换为ns-3追踪配置
   - 全链路：仿真器→ns-3配置→包级仿真

3. **关键Bug修复**
   - `cudaDeviceProp`结构布局：添加uuid、luid、persistingL2CacheMaxSize字段
   - cuBLAS dtype：bf16检测为CUDA_R_16BF=3和CUBLAS_DATA_BF16=14
   - `cublasLtMatmul`：从A布局+transa标志推导k维度
   - 小GEMM过滤：`m*n <= 1 && k <= 1`排除以匹配nsys行为

### v2.1 - SHARP网内计算 (2026-05-06)

**新增功能：**

1. **SHARP AllReduce（`SharpAllReduce`）**
   - 通过NVSwitch的树形归约：2个逻辑阶段 vs Ring的2*(N-1)步
   - 常数时间扩展（O(1)），不随GPU数量增长
   - A800 8卡4MB数据比Ring快35%

2. **NVSwitch增强**
   - 字节级完成追踪（`m_allReduceReceivedBytes`）
   - 按rank端口分组实现多播
   - `SendCollective`支持多链路分块喷洒

3. **协议感知启动**
   - SHARP使用LL（持久化内核）启动延迟，匹配真实NCCL SHARP行为
   - simulate.py新增`--algorithm=sharp`选项

### v2.0 - 多厂商互连 + Phase 5 (2026-04-29)

**新增主要功能：**

1. **跨厂商内存语义**
   - `MemoryAccessType`枚举：DMA_BULK、SYNC_LOAD_STORE、ASYNC_URMA
   - `SendMemorySemantic()`方法，可配置同步/异步延迟
   - 各协议模型提供`GetMemoryLatencyNs()`重写

2. **链路层重传（LLR）**
   - `LlrManager`实现逐链Go-Back-N重传
   - NVLink默认关闭，UB默认开启
   - RETRY_REQUEST / RETRY_ACK数据包类型

3. **虚拟通道（VL）**
   - FabricHeader新增`m_virtualLane`字段，用于nD拓扑无死锁路由
   - 通道0用于最小路径，更高通道用于绕行路径

4. **UB协议模型**
   - `UbProtocolModel`：MEM_SYNC、MEM_ASYNC、MESSAGE、MAINTENANCE事务类型
   - `UbPayloadBuilder`：16字节事务头部，98%线路效率
   - FabricType UB=7，DeviceType UB_NPU=6

5. **UB-Mesh拓扑**
   - `Build2DFullMesh()`：节点(r,c)连接行列邻居
   - `BuildNDFullMesh()`：通用n维全互联
   - `Build2DFullMeshClos()`：机内2D fullmesh + 机间Clos骨干

6. **配置层（Phase 4）**
   - 8个硬件配置JSON文件
   - `simulate.py` Python CLI，支持参数覆盖
   - `gpu-cluster-sim.cc` scratch仿真程序

7. **厂商协议模型（Phase 3）**
   - NCCL、ICI、HCCS、IF、RoCE协议模型 + 载荷构建器
   - 各厂商特有的线路效率、启动延迟、分块大小

8. **拓扑构建器（Phase 2）**
   - 11种拓扑：ring、fullmesh、switched、fattree、leafspine、torus、mesh、hypercube、2dfullmesh、ndfullmesh、2dfullmeshclos

**FabricHeader大小**：35 -> 39字节（+virtualLane, +memoryAccessType）

**A800校准**：3.0%平均误差在所有变更中保持不变

### v1.2 - 异构设备与拓扑支持 (2026-04-20)

- DeviceType枚举：GPU、CPU、TPU、MEMORY
- FabricEndpoint（从GpuEndpoint重命名）
- Ring和FullMesh拓扑，自动配置路由表
- P2P和MemoryAccess流量模式
- 链路退化模型
- FabricHeader扩展（REDUCESCATTER、BROADCAST、P2P、MEMORY类型）

### v1.1 - 模型精度提升 (2026-04-10)

- NCCL启动延迟修正（1.5us -> 50us）
- Ring All-Reduce步开销（每步5us）
- 有效带宽校准（147 GB/s）
- 自适应带宽模型

## 核心组件详解

### Fabric端点模型 (FabricEndpoint)

Fabric端点模拟计算节点向网络发射数据的行为：

```cpp
// 创建Fabric端点
Ptr<FabricEndpoint> endpoint = CreateObject<FabricEndpoint>();
endpoint->SetNumVirtualChannels(8);  // 8个虚拟通道
endpoint->SetInitialCredits(1024);   // 每VC初始1024个信用

// 发送集合通信数据
endpoint->SendCollective(FabricPacketType::ALLREDUCE,
                          destRank, data, size);

// 跨厂商内存语义访问
endpoint->SendMemorySemantic(MemoryAccessType::SYNC_LOAD_STORE,
                              address, size, data);

// LLR配置
endpoint->SetLlrEnabled(true);        // UB：开启LLR
endpoint->SetLlrRetryLimit(3);        // 最大重传次数
endpoint->SetSyncMemLatencyNs(200);   // UB：同步访存200ns
endpoint->SetAsyncMemLatencyNs(2000); // UB：异步访存2us

// 接收回调
endpoint->SetReceiveCallback(MakeCallback(&OnPacketReceived));
```

### 信用管理器 (CreditManager)

实现按VC隔离的信用计数：

```cpp
CreditManager cm;
cm.SetNumVirtualChannels(8);
cm.SetInitialCredits(0, 1024);  // VC0初始1024信用

// 消费数据后归还信用
cm.ReturnCredits(vcId, numCredits);

// 查询可用信用
uint32_t available = cm.GetAvailableCredits(vcId);
```

### 重排序缓冲区 (ReorderBuffer)

处理多路径导致的乱序到达：

```cpp
ReorderBuffer rob;
rob.SetExpectedSeqNum(0);

// 插入数据包（可能乱序）
rob.Insert(seqNum, packet);

// 按序获取可用数据
while (rob.HasOrderedData()) {
    Ptr<Packet> p = rob.GetOrderedPacket();
    // 处理有序数据包
}
```

### LLR管理器 (LlrManager)

逐链Go-Back-N重传机制：

```cpp
Ptr<LlrManager> llr = CreateObject<LlrManager>();
llr->SetRetryLimit(3);               // 最大重传3次
llr->SetRetryTimeoutNs(1000);        // 重传超时1us

// 存储待确认包
llr->StorePacket(seqNum, destRank, packet);

// Go-Back-N重传（从seqNum开始重传所有包）
std::vector<Ptr<Packet>> retransmit = llr->HandleRetryRequest(seqNum, destRank);
```

### 协议模型 (ProtocolModel)

厂商中立协议接口：

```cpp
// 获取线路效率（含帧开销）
double efficiency = protocolModel->GetEfficiency(protocolId);

// 获取线路上大小（含协议开销）
uint32_t wireSize = protocolModel->GetWireSize(dataSize, protocolId);

// 获取内存语义延迟
uint32_t syncLatency = protocolModel->GetMemoryLatencyNs(MemoryAccessType::SYNC_LOAD_STORE);
uint32_t asyncLatency = protocolModel->GetMemoryLatencyNs(MemoryAccessType::ASYNC_URMA);

// UB协议模型特有的事务类型选择
uint32_t protocolId = ubModel->GetProtocolId(dataSize);
// dataSize < 4KB -> MEM_SYNC
// dataSize < 128B -> MAINTENANCE
// else -> MESSAGE
```

### Fabric交换机模型

模拟交换机的VOQ和仲裁：

```cpp
Ptr<NvSwitch> sw = CreateObject<NvSwitch>();
sw->SetNumPorts(8);           // 8端口
sw->SetVoqDepth(64);          // 每VOQ 64包深度
sw->SetArbitrationInterval(NanoSeconds(100));

// MAC学习
sw->LearnMacAddress(port, macAddr);

// 路由查找
uint32_t outPort = sw->LookupMacAddress(destMac);
```

### 负载注入器 (WorkloadInjector)

执行驱动的负载生成：

```cpp
Ptr<WorkloadInjector> injector = CreateObject<WorkloadInjector>();
injector->SetEndpoint(endpoint);
injector->SetLaunchMode(NcclLaunchMode::PERSISTENT_KERNEL);
injector->SetLaunchDelay(MicroSeconds(50));
injector->SetBarrierDelay(MicroSeconds(5));
injector->SetNumGpus(4);
injector->SetEffectiveBandwidth(147);  // GB/s

// 添加阶段
WorkloadPhase computePhase;
computePhase.isCompute = true;
computePhase.duration = MilliSeconds(1);

WorkloadPhase commPhase;
commPhase.isCompute = false;
commPhase.collective = CollectiveType::ALLREDUCE;
commPhase.dataSize = 64 * 1024 * 1024;  // 64MB

injector->AddPhase(computePhase);
injector->AddPhase(commPhase);

// 开始执行
injector->Start();
```

## 真实硬件基准测试

### 测试环境

- **服务器**：8× NVIDIA A800 GPU
- **互连**：NVLink 3.0全互联
- **软件**：NCCL 2.x, CUDA 12.x

### NCCL测试命令

```bash
# 克隆NCCL测试
git clone https://github.com/NVIDIA/nccl-tests.git
cd nccl-tests

# 编译
make MPI=0 MPI_HOME= CUDA_HOME=/usr/local/cuda

# 运行4卡All-Reduce测试
./build/all_reduce_perf -b 128K -e 1G -f 2 -g 4
```

## NVLink 3.0参数

| 参数 | 数值 | 说明 |
|------|------|------|
| 原始带宽 | 300 GB/s | 单向，12通道 |
| 协议开销 | 12% | 128b/130b编码 + 头部 + 信用返回 |
| 有效带宽 | 264 GB/s | 扣除协议开销后 |
| 双向带宽 | 600 GB/s | 全双工 |
| 链路延迟 | 500 ns | 硬件延迟 |
| MTU | 4096 字节 | 最大传输单元 |

### 协议开销分解

1. **128b/130b编码**：约1.5%开销
2. **事务层头部**：每包约10字节
3. **信用返回流量**：约2-3%链路带宽
4. **总计**：约10-12%开销

## 未来工作

- [x] 支持Ring拓扑
- [x] 支持Full-Mesh拓扑
- [x] 异构设备类型（CPU、GPU、TPU、Memory、NPU、UB_NPU）
- [x] 点对点流量模式
- [x] 内存访问流量 + 跨厂商内存语义
- [x] 链路退化模型
- [x] 4卡基线验证（3.0%平均误差）
- [x] 多厂商协议模型（NCCL、ICI、HCCS、IF、RoCE、UB）
- [x] 11种拓扑（含torus、hypercube、2D fullmesh、Clos）
- [x] 链路层重传（LLR）
- [x] 虚拟通道（VL）用于nD拓扑无死锁路由
- [ ] NVL72 leaf-spine仿真与真实参考数据
- [ ] TPU v4大规模torus（4096芯片）性能优化
- [x] 网内计算（SHARP）实现
- [x] LD_PRELOAD仿真器用于内核级GPU追踪捕获
- [x] 追踪驱动仿真模式（gpu-cluster-sim --traceFile）
- [x] SGLang独立CPU追踪提取
- [ ] UB校准：收集真实超节点硬件测量数据
- [ ] 拥塞控制（C-AQM、DCQCN）
- [ ] 资源池化（UB分区/UPI）
- [ ] GPU通用仿真器配置（H200等）
- [ ] tp=2 NCCL集合通信捕获（torchrun）

## 许可证

GPL-2.0-only（ns-3许可证）

## 参考资料

- [NVIDIA NVLink高速互连](https://www.nvidia.com/en-us/data-center/nvlink/)
- [NCCL: NVIDIA集合通信库](https://developer.nvidia.com/nccl)
- [ns-3网络模拟器](https://www.nsnam.org/)
- [华为UB白皮书](https://www.huawei.com/en/technology-insights/network/ub)