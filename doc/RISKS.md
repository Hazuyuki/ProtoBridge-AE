# GPU cluster simulator limitations

## Trace capture and replay

- A `workload_phases` trace runs the same sequence on every rank. For disaggregated prefill and decode, split the trace by pool, replay each pool at its own tensor-parallel width, and account for KV transfer between the pools. Rank rescaling and extrapolation across decode tokens are modeling assumptions. [Trace format and conversion](SGLANG_INTEGRATION.md)
- In the CUDA emulator environment used for the archived sweeps, PyTorch's signed 8-bit device index prevented native 128-rank capture. The 8+8 disaggregated GLM-5.2 and Qwen3-235B captures yielded empty operation streams. Check per-rank operation counts before using a capture. The scaled DeepSeek-V3 traces have a different provenance from the analytical GLM and Qwen inputs.
- In the historical G4 sweep, expert- and pipeline-parallel timing includes analytical AllToAll and point-to-point terms. The communication model omits pipeline bubbles. The assumed prefill/decode placement sets the available bisection bandwidth.

## Topology and memory

- The historical 128-GPU bufferless `multi_plane` trace terminated before the final timing record. The 128-GPU parallelism sweep also excludes `3d_torus` and `fullmesh_clos` after stalls. Its eight-group Dragonfly configuration requires at least 64 GPUs and cannot run at a 32-GPU pool size. Check the topology and completion status for the pool size being compared. [Sweep implementation](../scripts/run_parallelism_e2e128.py)
- A full mesh allocates a quadratic number of links. Large full meshes can exhaust time or memory. The memory injector bounds outstanding work through its access limit. A missing completion record or zero latency should be treated as a failed run.
- The memory-hierarchy sweep estimates HBM overflow into host DRAM or SSD using PCIe bandwidth and latency. Weight footprints, sparse-attention read fractions and assumed tier prices affect the capacity boundary and cost rankings. [Memory model](../scripts/memory_hierarchy.py)
- A per-message fit calibrated on small decode collectives can have large errors for a single 256 MiB collective. The AE guide describes how to compare surrogate predictions with packet measurements. [Experiment index](AE_REPRODUCE.md#run-an-individual-experiment)

The July pool sweep models the fabric bandwidth available to the decode group as the number of decode GPUs times 900 GB/s per GPU. Adding pool nodes can still expand capacity after their aggregate media bandwidth reaches that cap. The node-count sweep and decode-fetch validation record these two effects under their historical model assumptions. [Node-count measurements](../configs/results/pool_dse/nodecount_saturation.csv) · [Decode-fetch measurements](../configs/results/pool_dse/decodefetch_verification.csv)

## Calibration and AE results

The UB reference uses the independently configured ns-3-UB simulator. The hardware comparisons use the measured H200, C500 and NVL72 reference datasets. Cross-platform coefficients and the choice of successful seeds affect reported error. The AE guide gives the configurations and denominators. [Calibration](CALIBRATION.md) · [Paper results](../artifacts/paper/REPORT.md) · [Measurement definitions](AE_REPRODUCE.md#overall-surrogate-accuracy-and-figure-14-gain)
