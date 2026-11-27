# SGLang Integration: Tracing Real LLM Serving into ns-3

This document describes how real LLM serving workloads (SGLang, PyTorch,
NCCL) are traced and replayed in the ns-3 GPU-interconnect simulator. The
simulator predicts latency from a packet-level fabric model; the trace
therefore carries **only operation metadata (type, data size, rank,
sequence) and never wall-clock time**. Every trace format in this doc is
untimed by construction.

## 1. The End-to-End Pipeline

```
                 ┌─────────────────────────────────────────────┐
                 │            Trace generation                 │
                 │  (one of five methods, §3)                   │
                 └────────────────────┬────────────────────────┘
                                      │  untimed op stream
                                      ▼
                 ┌─────────────────────────────────────────────┐
                 │  trace_to_ns3.py  (§4)                       │
                 │  converts op stream → workload_phases JSON   │
                 └────────────────────┬────────────────────────┘
                                      │  ns-3 trace config
                                      ▼
                 ┌─────────────────────────────────────────────┐
                 │  gpu-cluster-sim --traceFile=...  (§5)       │
                 │  replays phases on packet-level fabric       │
                 └────────────────────┬────────────────────────┘
                                      │
                                      ▼
                            predicted latency (µs)
```

The canonical ns-3 input is a JSON object with a `workload_phases` array
(§2). Some trace generators emit this directly; others emit an
intermediate op stream that `trace_to_ns3.py` converts.

## 2. The Canonical Trace Format (`workload_phases`)

`scratch/gpu-cluster-sim.cc:ParseTracePhases` reads a JSON file and looks
for the top-level key `"workload_phases"`. Each entry is one phase the
simulator executes in order:

```json
{
  "model": "llama31-8b",
  "description": "decode tp8",
  "workload_phases": [
    {"is_compute": false, "is_memory": false, "collective": "allreduce",
     "data_size": 57344, "algorithm": "ring", "num_gpus": 8,
     "description": "allreduce_layer0"},
    {"is_compute": true, "is_memory": false, "duration_us": 12.4,
     "description": "gemm_qkv_layer0"},
    {"is_compute": false, "is_memory": true, "memory_type": "kv_read",
     "data_size": 1048576, "description": "kv_cache_read"}
  ]
}
```

Phase types (exactly one flag set):

| `is_compute` | `is_memory` | `collective` | Meaning |
|--------------|-------------|--------------|---------|
| true | false | — | Compute delay, `duration_us` µs, no network traffic |
| false | true | — | Memory access; `memory_type` ∈ {`kv_read`, `kv_write`}; local HBM delay + optional remote `MEMORY_READ` packets |
| false | false | non-empty | Collective; `collective` ∈ {`allreduce`, `allgather`, `reducescatter`, `alltoall`, `p2p`}; `data_size` in bytes; `algorithm` ∈ {`ring`, `tree`, `nvls`, `hierarchical`, `fullmesh`} |
| false | false | `"p2p"` | P2P transfer (PD-split KV); `root_rank` = peer rank; modeled as `data_size / BW + startup` (no packet-level injector) |

`num_gpus` and `algorithm` select which packet-level injector
(`RingAllReduce`, `SharpAllReduce`, `NvlsAllGather`, `AlltoAllInjector`,
...) the simulator constructs. See §5.

Several generators emit this format directly (§3.1, §3.5); the
LD_PRELOAD emulator emits an intermediate op stream that
`trace_to_ns3.py` converts (§3.3, §4).

## 3. Trace Generation Methods

Five methods exist, trading off fidelity against setup cost:

| Method | Runs SGLang? | Needs GPU? | Fidelity | § |
|--------|--------------|------------|----------|---|
| A. Analytical generator | No | No | Op counts + sizes only | 3.1 |
| B. SGLang forward-hook extractor | Yes (CPU or GPU) | Optional | Real op sequence from hooks | 3.2 |
| C. LD_PRELOAD CUDA emulator | Yes (CPU only) | No | Real op sequence at C level | 3.3 |
| D. nsys metadata capture | Yes (real GPU) | Yes | Real kernel + collective names | 3.4 |
| E. Synthetic from HF config | No | No | GEMM dims from config.json | 3.5 |

### 3.1 Method A — Analytical Generators

Python scripts that compute op counts and data sizes from model
architecture (layers, hidden size, TP degree) using Megatron-LM TP
formulas. No SGLang, no GPU. Output is `workload_phases` directly
consumable by `gpu-cluster-sim`.

Files:
- `src/gpu-cluster/trace_tools/trace_capture.py` — general analytical
  generator with Llama-2/3, Qwen2 presets. Computes oproj/downproj
  ALLREDUCE, lm_head ALLGATHER, GQA KV ALLGATHER per layer.
- `scripts/create_moe_traces.py` — MoE AlltoAll dispatch+combine traces
  for DeepSeek-V3-style EP. Emits `workload_phases` directly.
- `scripts/generate_pd_split_trace.py` — PD-split analytical trace.
  **Format mismatch:** emits `{phases: [{name, type, data_size,
  start_time_us}]}` with `type: allreduce`/`memory_read`, which is NOT
  the `workload_phases` format. Needs conversion before ns-3 can consume
  it. See §8 (known issues).

Consumable analytical traces already in the repo:
`configs/traces/exp3_ar_8mb.json`, `configs/traces/exp3_ar_256mb.json`,
`configs/traces/llama70b_1mctx_ar.json` — single-phase allreduce at a
given data size, used for calibration sweeps.

### 3.2 Method B — SGLang Forward-Hook Extractor

`src/gpu-cluster/trace_tools/sglang_trace_extractor.py`

Creates the model on CPU (random weights or loaded), installs
`register_forward_hook` on:
- `o_proj`, `down_proj` → records an ALLREDUCE op
- `lm_head` → records an ALLGATHER op
- attention/MLP modules → records compute ops

then runs prefill + decode passes. KV-cache memory ops are added
analytically. Also supports a monkey-patch mode (`--install-patches-only`)
that patches SGLang's `GroupCoordinator` to intercept real collectives on
GPU.

Output: `{source: "sglang_trace_extractor", operations: [...]}` with
`timestamp_ns` fields (from hooks — these are stripped before ns-3
replay). `trace_to_ns3.py:convert_sglang_trace` converts this to
`workload_phases`.

Unit-tested by `test_sglang_extractor.py` (mock SGLang modules, no real
SGLang install required).

### 3.3 Method C — LD_PRELOAD CUDA Emulator

The highest-fidelity untimed path. Runs real SGLang with `--tp N` on a
**CPU-only box**; every CUDA driver/runtime call, cuBLAS GEMM, and NCCL
collective is intercepted at the C level and logged as an untimed op.

Source: `src/gpu-cluster/cuda_emulator/`

#### C.1 Build

`CMakeLists.txt` builds a single `build/libcuda_emulator.so` from six C
sources. Post-build symlinks alias it to the five library names the CUDA
stack `dlopen`s:

```
libcuda.so.1      → libcuda_emulator.so   (driver API: cu*)
libcudart.so.12   → libcuda_emulator.so   (runtime API: cuda*)
libcublas.so.12   → libcuda_emulator.so   (cuBLAS)
libcublasLt.so.12 → libcuda_emulator.so   (cuBLASLt)
libnccl.so.2      → libcuda_emulator.so   (NCCL)
```

`LD_LIBRARY_PATH=<repo>/src/gpu-cluster/cuda_emulator/build` makes the
dynamic linker resolve all five to our one `.so`.

`libcuda_emulator.ver` (version script) assigns the real symbol-version
namespaces: `libcublas.so.12`, `libcublasLt.so.12`, `libcudart.so.12`
each get their own versioned namespace; `cu[A-Z]*` and `nccl*` are
exported unversioned (matching the real `libcuda.so.1` and
`libnccl.so.2`). Without this, versioned lookups silently fall through to
pip-installed CUDA libs and the interceptors never fire.

#### C.2 C interceptors

| File | Intercepts | Key behavior |
|------|-----------|--------------|
| `intercept_cuda_driver.c` | `cu*` driver API (~60 symbols) | `cuLaunchKernel` resolves kernel name via `cuModuleGetFunction` hash table; `cuGetProcAddress` returns a generic stub for missing symbols (prevents libcudart error caching); non-`_v2` aliases map to `_v2` |
| `intercept_cuda_runtime.c` | `cuda*` runtime API (~100 symbols) | `cudaLaunchKernel` resolves name via `__cudaRegisterFunction` hash table; `cudaGetDeviceProperties` returns A800-SXM4-80GB specs; `cudaSetDevice`/`cudaGetDeviceCount` via `CUDA_EMULATOR_DEVICE_COUNT` (default 8) |
| `intercept_cublas.c` | cuBLAS + cuBLASLt | GEMMs fill output with random data (xorshift32) and trace kernel-level metadata; tiny GEMMs (m·n≤1 and k≤1) skipped |
| `intercept_nccl.c` | NCCL API | `ncclCommInitRank` allocates fake comm; each collective calls `trace_write_collective` with NCCL kernel names like `ncclDevKernel_AllReduce_Sum_float_RING_LL(...)`; also intercepts `ncclMemAlloc/Free`, `ncclCommSplit`, `ncclGroupStart/End` |
| `memory_manager.c` | GPU allocation tracking | Two modes: `ALLOC_VIRTUAL` (mmap `PROT_NONE`, inaccessible — kernels don't run so this is the desired fail-mode) and `ALLOC_REAL` (`PROT_READ\|PROT_WRITE`, real memcpy works). Controlled by `CUDA_EMULATOR_ACCESSIBLE_ALLOC` env var. Tracks up to 8192 allocations. |
| `trace_writer.c` | Trace emission | Writes `/tmp/emulator_trace_{pid}.jsonl` (one file per worker process). See §C.3 for format. |

#### C.3 Trace format (JSONL, untimed)

First line is a header; each subsequent line is one op. **No time fields.**

```jsonl
{"source":"emulator_ldpreload","pid":12345}
{"op_type":"GPU_KERNEL","category":"compute","kernel_name":"...","data_size_bytes":0,"layer_name":"","device_id":0,"stream_id":0,"grid":"1x1x1","block":"128x1x1"}
{"op_type":"ALL_REDUCE","category":"collective","kernel_name":"ncclDevKernel_AllReduce_Sum_float_RING_LL(...)","data_size_bytes":4,"layer_name":"","device_id":0,"stream_id":30,"grid":"1x1x1","block":"512x1x1"}
{"op_type":"SEND","category":"collective","kernel_name":"ncclDevKernel_Send_bf16_RING_LL(...)","data_size_bytes":524288,"layer_name":"","device_id":0,"stream_id":31,"grid":"1x1x1","block":"512x1x1"}
```

Fields: `op_type` (∈ `GPU_KERNEL`, `ALL_REDUCE`, `ALL_GATHER`,
`REDUCE_SCATTER`, `BROADCAST`, `SEND`, `RECV`), `category` (∈ `compute`,
`collective`), `kernel_name`, `data_size_bytes`, `layer_name`,
`device_id` (== local rank for single-node), `stream_id`, `grid`, `block`.

`device_id` comes from the last `cudaSetDevice(gpu_id)` call, which
SGLang sets to `local_rank`, so `device_id == rank` for single-node runs.

#### C.4 Python patchers

`python/sitecustomize.py` auto-activates when `CUDA_EMULATOR=1` or
`SGLANG_EMULATOR_GPU_TRACE=1`. It installs a `sys.meta_path` import hook
that patches `torch` and `sglang` the moment each is imported — before
any `torch.cuda` call. The patcher (`python/cuda_emulator_py.py`) applies
~20 patches:

- **torch.cuda**: fake 8 A800s, fake device properties, memory stats
- **torch CPU fallback**: small **integer** CUDA tensors (numel ≤ 100k)
  are moved to CPU for ops like `cumsum`/`arange` that hit CUDA kernels
  (which don't run under the emulator). Float tensors stay on CUDA to
  avoid RoPE device-mismatch errors.
- **torch.compile**: forced to eager (emulator can't capture graphs)
- **torch.distributed**: NCCL backend routed to C-level
  `intercept_nccl.c` (default) or Python `mock_nccl` (opt-in via
  `CUDA_EMULATOR_NCCL_PYMOCK=1`, legacy)
- **SGLang**: `is_cuda_alike`, `GroupCoordinator`, `MultiPlatformOp`,
  PD-split `FakeKVManager`, `Scheduler.handle_generate_request`,
  flashinfer/sgl_kernel ops replaced with pure PyTorch

#### C.5 Per-rank merge

Each SGLang worker writes its own `/tmp/emulator_trace_{pid}.jsonl`.
`src/gpu-cluster/trace_tools/merge_emulator_traces.py` merges them into
one `{metadata, operations[]}` JSON. Rank assignment priority:
`--pool-map` (JSON `{pid: {pool, rank}}`) > `--rank-map` (JSON
`{pid: rank}`) > `--infer-rank` (most common `device_id`) > file order.
The merge strips any time fields as defense-in-depth.

#### C.6 Launch

```bash
bash src/gpu-cluster/trace_tools/run_sglang_emulator_trace.sh \
    --tp 8 --model-name llama31-8b \
    --prompt "Hello" --max-new-tokens 8 --phase prefill \
    -o configs/traces/llama31-8b_tp8_prefill_emulator_untimed.json
```

Sets env, clears old traces, launches SGLang server, polls `/health`,
drives one request, shuts down, merges per-rank traces, asserts zero
time fields.

Verified result (Llama-3.1-8B-Instruct, tp=8, prefill "Hello"): 1900 ops
(1884 `GPU_KERNEL` + 16 `ALL_REDUCE`), 0 time fields, 8 ranks.

### 3.4 Method D — nsys Metadata Capture

`src/gpu-cluster/trace_tools/collect_nsys_metadata.py` +
`parse_nsys_metadata.py`

Runs SGLang on a **real GPU** under `nsys profile`, exports to SQLite,
parses kernel + NCCL ops. Classifies kernels as compute or collective via
the `ncclDevKernel_` prefix; extracts NCCL op type and data size from
the kernel name. Output: `{source: "nsys", operations: [...]}` with no
time fields.

`compare_metadata_traces.py` diffs two metadata traces (emulator vs
nsys) after stripping time fields, sorted by
`(op_type, kernel_name, data_size_bytes, device_id)` — used to validate
that the LD_PRELOAD emulator captures the same op stream as real GPU
execution.

**Partial:** `--do-run` mode only profiles a simple matmul for
qwen3-0.6b (hardcoded), not a full SGLang forward pass. See §8.

### 3.5 Method E — Synthetic from HF config

`src/gpu-cluster/trace_tools/sglang_emulator_worker.py`

Reads a HuggingFace `config.json`, generates GEMM ops (with M/N/K/dtype
for qkv, attn_out, mlp_up/gate/down, optional MoE) and `nccl_all_reduce`
ops per layer. No SGLang execution.

**Format inconsistency (see §8):** emits `op_type: "gemm"` and
`op_type: "nccl_all_reduce"`, but `trace_to_ns3.py` detects emulator
format by `op_type == "GPU_KERNEL"`. Synthetic traces are not auto-
detected as emulator format and need explicit handling or a different
pipeline. Launched by `run_emulator_metadata_trace.sh`.

## 4. Trace Conversion (`trace_to_ns3.py`)

`src/gpu-cluster/trace_tools/trace_to_ns3.py` is the central converter.
It detects the trace source and dispatches:

| Trace `source` field | Converter | Input |
|----------------------|-----------|-------|
| `emulator_ldpreload` | `convert_emulator_trace` | per-rank JSONL merged into one JSON |
| `sglang_trace_extractor` | `convert_sglang_trace` | forward-hook op stream |
| `trace_capture` | `convert_analytical_trace` | analytical op stream |
| (direct `workload_phases`) | — | no conversion needed |

`convert_emulator_trace` (the main path for Method C):
- Parses `cublasGemmEx_m1024_n1_k1024_dtype14` kernel names to extract
  M/N/K/dtype → emits a compute phase with `gemm_dims` and estimated
  `duration_us` from FLOPs / A800_BF16_EFFECTIVE_TFLOPS (156).
- Maps `ALL_REDUCE`/`ALL_GATHER`/`REDUCE_SCATTER` → collective phases via
  `COLLECTIVE_TYPE_MAP`.
- Maps `SEND`/`RECV` → `collective: "p2p"` phases with `root_rank` for
  peer resolution (symmetric PD-split: P ranks `0..tp/2-1`, D ranks
  `tp/2..tp-1`).

Output: ns-3 config JSON with `workload_phases[]`.

**Known bug (§8):** `convert_analytical_trace` is defined after a
`return` statement and is unreachable dead code; calling it raises
`NameError`.

## 5. ns-3 Trace-Driven Simulation

`scratch/gpu-cluster-sim.cc` with `--traceFile=<config.json>` enters
trace-driven mode.

`ParseTracePhases` (line 620) reads the `workload_phases` array into
`TracePhaseInfo` structs. `ExecuteTracePhase` (line 357) dispatches by
phase type:

| Phase | Execution |
|-------|-----------|
| Compute (`is_compute`) | `Simulator::Schedule(NanoSeconds(computeNs), ...)` — pure delay, no traffic |
| Memory (`is_memory`) | Local HBM delay (`data_size / hbmBandwidth`) + optional remote `MEMORY_READ` packets for WFQ backlog. `--concurrentMemColl=1` overlaps with the preceding collective. |
| Collective (non-P2P) | Constructs a packet-level injector: `RingAllReduce`, `SharpAllReduce`, `NvlsAllGather`, `FullMeshAllReduce`, `RingAllGather`, `RingReduceScatter`, `HierarchicalAllReduce/Gather/Scatter/AlltoAll`, `AlltoAllInjector`. `--algorithm` and topology select which. |
| P2P (`collective: "p2p"`) | Analytical single-hop: `T = data_size / BW + startup`. `root_rank` = peer rank. No packet-level injector. |

Key CLI flags: `--traceFile`, `--traceIterations` (replay count),
`--hbmBandwidth` (GB/s), `--concurrentMemColl`, `--remoteMemFraction`.

Output: `RESULT_START`/`RESULT_END` block with `simTimeUs` and
machine-parseable metrics.

## 6. PD-Split KV-Transfer Tracing

PD-split (prefill/decode disaggregation) runs prefill on one GPU pool and
decode on another, transferring the KV cache between them. Three
pipelines exist:

### 6.1 Pipeline A — NCCL P2P (fake backend, working)

`run_sglang_pdsplit_emulator_trace.sh` +
`nccl_p2p_kvpatch.py`

Patches SGLang's `FakeKVSender`/`FakeKVReceiver` to issue real
`ncclSend`/`ncclRecv` calls via `ctypes` to `libcuda_emulator.so`. KV
bytes computed from `EMU_BYTES_PER_TOKEN_PER_GPU` (set by the launch
wrapper from model `config.json`). Trace output: `SEND`/`RECV` ops from
`intercept_nccl.c`. Launch sets `EMU_NCCL_P2P_PATCH=1`,
`--disaggregation-transfer-backend fake`. P pool: `EMU_POOL_OFFSET=0`;
D pool: `EMU_POOL_OFFSET=$TP_P`. Merge uses `--pool-map` (JSON
`{pid: {pool, rank}}` built by scanning `/proc/{pid}/environ` for
`RANK=`).

Tested by `test_nccl_p2p_patch.py`.

### 6.2 Pipeline B — Mooncake (fake backend, partial)

`run_sglang_pdsplit_mooncake_trace.sh` +
`python/mooncake/engine.py`

A fake `TransferEngine` class matches mooncake-transfer-engine ≥ 0.3.4
API. Each `batch_transfer_sync_write` calls `ncclSend` via `ctypes` to
trace the KV transfer as a `SEND` op. Uses `EMU_POOL_OFFSET`,
`EMU_POOL_SIZE`, `EMU_TP_RANK` env vars for rank computation. Launch
uses `--disaggregation-transfer-backend mooncake` (no
`EMU_NCCL_P2P_PATCH`).

Tested by `test_mooncake_interceptor.py`.

**Known issue (task #416):** bootstrap handshake fails — P processes
prefill and register, but D can't find P's registration. Pipeline A is
the working path; Pipeline B is kept for API compatibility with SGLang
versions that hard-require `TransferEngine`.

### 6.3 Pipeline C — Analytical

`scripts/generate_pd_split_trace.py` generates PD-split decode traces
analytically (Llama-3.1-70B hardcoded: 80 layers, 8 KV heads, 128
head_dim, TP=8). Models decode steps as AllReduce (weight sync) + KV
update, plus new-request KV transfers at a configurable interval.

**Format mismatch (§8):** emits `{phases: [{name, type, data_size,
start_time_us}]}` with `type: allreduce`/`memory_read`, NOT
`workload_phases`. Not directly consumable by `gpu-cluster-sim.cc`.

### 6.4 Existing PD-split traces

`configs/traces/llama31-8b_pdsplit_tp1p1d_emulator_untimed.json` —
2-rank (1 P + 1 D), 1846 ops (1845 `GPU_KERNEL` + 1 `RECV` of 524288
bytes on rank 1 / pool D). **Anomaly:** 0 `SEND` ops — the P-side send
was not captured in the merged trace (possible merge issue or the P-side
`SEND` landed in a pid file that wasn't merged). See §8.

## 7. File Reference

### LD_PRELOAD emulator (`src/gpu-cluster/cuda_emulator/`)
| File | Purpose |
|------|---------|
| `CMakeLists.txt` | Builds `libcuda_emulator.so` + 5 symlinks |
| `c/intercept_cuda_driver.c` | `cu*` driver API (~60 symbols) |
| `c/intercept_cuda_runtime.c` | `cuda*` runtime API (~100 symbols) |
| `c/intercept_cublas.c` | cuBLAS + cuBLASLt GEMMs |
| `c/intercept_nccl.c` | NCCL collectives + P2P |
| `c/memory_manager.c` / `.h` | Fake GPU allocations (VIRTUAL/REAL modes) |
| `c/trace_writer.c` / `.h` | JSONL trace emission (untimed) |
| `c/libcuda_emulator.ver` | Symbol version script |
| `c/cuda_emulator_internal.h` | Shared internals |
| `python/sitecustomize.py` | Auto-activation import hook |
| `python/cuda_emulator_py.py` | ~20 torch/SGLang patches |
| `python/mooncake/engine.py` | Fake `TransferEngine` |
| `python/mooncake/ep.py` | Stub `MooncakeBackendOptions` |
| `python/mooncake/__init__.py` | Package docstring |

### Trace tools (`src/gpu-cluster/trace_tools/`)
| File | Purpose |
|------|---------|
| `trace_to_ns3.py` | Central converter: trace → `workload_phases` |
| `merge_emulator_traces.py` | Per-rank JSONL → single merged JSON |
| `sglang_trace_extractor.py` | Method B: forward-hook extractor |
| `trace_capture.py` | Method A: analytical generator |
| `sglang_emulator_worker.py` | Method E: synthetic from HF config |
| `nccl_p2p_kvpatch.py` | PD-split P2P patcher (Pipeline A) |
| `mock_process_group.py` | Legacy Python mock NCCL backend (opt-in) |
| `collect_nsys_metadata.py` | Method D: nsys profile runner |
| `parse_nsys_metadata.py` | Method D: nsys SQLite → trace JSON |
| `compare_metadata_traces.py` | Diff two metadata traces |
| `c550_calibrate.py` | C550 hardware calibration |
| `run_sglang_emulator_trace.sh` | Method C launch wrapper |
| `run_sglang_pdsplit_emulator_trace.sh` | PD-split Pipeline A launch |
| `run_sglang_pdsplit_mooncake_trace.sh` | PD-split Pipeline B launch |
| `run_emulator_metadata_trace.sh` | Method E launch wrapper |
| `run_nsys_metadata_trace.sh` | Method D launch wrapper |
| `test_sglang_extractor.py` | Unit tests for Method B |
| `test_nccl_p2p_patch.py` | Unit tests for PD-split Pipeline A |
| `test_mooncake_interceptor.py` | Unit tests for PD-split Pipeline B |

### Analytical generators (`scripts/`)
| File | Purpose |
|------|---------|
| `create_moe_traces.py` | MoE AlltoAll traces (`workload_phases` format) |
| `generate_pd_split_trace.py` | PD-split analytical (mismatched format, §8) |
| `capture_pd_trace.py` | ZMQ-based real PD capture (partial, §8) |

### Trace files (`configs/traces/`)
| Pattern | Format | Consumable by ns-3? |
|---------|--------|---------------------|
| `exp3_ar_*.json`, `llama70b_1mctx_ar*.json` | `workload_phases` | Yes (direct) |
| `*_emulator_untimed.json` | `{metadata, operations[]}` (emulator) | Via `trace_to_ns3.py` |
| `pd_split_llama70b_*.json` | `{phases: [...]}` (mismatched) | No (needs conversion) |
| `*_emulator_ns3.json` (in `src/gpu-cluster/configs/traces/`) | `workload_phases` | Yes (direct) |

## 8. Known Issues

1. **`convert_analytical_trace` is dead code.** In `trace_to_ns3.py`,
   the function body is defined after a `return` statement (line 362,
   following `return config` at line 361). Calls to it raise `NameError`.
   Method A traces that go through `trace_to_ns3.py` will fail; the
   working Method A path emits `workload_phases` directly (bypassing
   `trace_to_ns3.py`).

2. **`sglang_emulator_worker.py` format mismatch.** Emits
   `op_type: "gemm"` and `op_type: "nccl_all_reduce"`, but
   `trace_to_ns3.py` detects emulator format by `op_type == "GPU_KERNEL"`.
   Synthetic traces are not auto-detected as emulator format.

3. **`generate_pd_split_trace.py` format mismatch.** Emits
   `{phases: [{name, type, data_size, start_time_us}]}` with
   `type: allreduce`/`memory_read`, not `workload_phases` with
   `is_compute`/`is_memory`/`collective`. Not directly consumable by
   `gpu-cluster-sim.cc`.

4. **PD-split trace missing P-side SEND.** The existing
   `llama31-8b_pdsplit_tp1p1d_emulator_untimed.json` has 1 `RECV` (D
   side) and 0 `SEND` (P side). The P-side `SEND` was likely lost during
   trace merging or landed in a pid file that wasn't merged.

5. **`collect_nsys_metadata.py --do-run` is partial.** Only profiles a
   simple matmul for qwen3-0.6b (hardcoded), not a full SGLang forward
   pass.

6. **`capture_pd_trace.py` is half-implemented.** Attempts ZMQ-based
   real PD trace capture via `--kv-events-config`, but
   `pd_model_params.json` explicitly says "timing data requires running
   sglang PD disaggregation." The actual capture step was never
   completed.

7. **Mooncake bootstrap handshake fails (task #416).** Pipeline B (§6.2)
   cannot complete the P→D registration handshake. Pipeline A (NCCL P2P)
   is the working PD-split path.

8. **`mock_process_group.py` is legacy.** Python-level mock NCCL backend,
   opt-in via `CUDA_EMULATOR_NCCL_PYMOCK=1`. The default path uses
   C-level `intercept_nccl.c`. Kept as a fallback; not the primary
   mechanism.
