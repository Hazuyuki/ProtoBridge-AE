#!/usr/bin/env python3
"""
Exp-3 Revised: PD-Split KV Transfer Contention at 8-GPU Scale

Uses REAL KV transfer sizes derived from sglang source formulas applied to
Llama-70B model config (extracted from actual config.json files):

  bytes_per_token_per_gpu = 2 * num_layers * kv_heads_per_gpu * head_dim * dtype_size
  kv_per_gpu = bytes_per_token_per_gpu * context_tokens

Context lengths and KV sizes (Llama-70B, TP=8, 1 KV head per GPU):
  - 4k tokens:  160 MB/GPU  (realistic short prompt)
  - 32k tokens: 1280 MB/GPU (realistic long context / RAG)
  - 128k tokens: 5120 MB/GPU (near context limit)

Experiment design:
1. Baseline: AllReduce with no memory traffic
2. PD-split single: AllReduce + ONE concurrent KV transfer (new request arrives)
3. PD-split concurrent: AllReduce + B concurrent KV transfers (batch arrival)
4. KV size sweep: 4k/32k/128k context lengths
5. AllReduce size sweep: 1MB/16MB/256MB (decode-step weight sync sizes)

The memory injection uses SendMemoryRead with accessSize=kv_per_gpu_bytes
to model a complete KV cache transfer as a single large RDMA-like read.
"""
import json
import os
import subprocess
import sys
import time

RESULTS_DIR = "configs/results/motivation_72gpu"
os.makedirs(RESULTS_DIR, exist_ok=True)

NS3_CMD = "./ns3 run"

# ============================================================
# Realistic KV sizes from sglang (Llama-70B, TP=8)
# ============================================================
# bytes_per_token_per_gpu = 2 * 80 * 1 * 128 * 2 = 40960
# 4k ctx: 40960 * 4096 = 167772160 = 160 MB
# 32k ctx: 40960 * 32768 = 1342177280 = 1280 MB
# 128k ctx: 40960 * 131072 = 5368709120 = 5120 MB (too large for single packet)

KV_CONFIGS = {
    "4k":  {"tokens": 4096,   "bytes_per_gpu": 167772160,  "mb_per_gpu": 160},
    "32k": {"tokens": 32768,  "bytes_per_gpu": 1342177280, "mb_per_gpu": 1280},
}

# For 128k, we chunk into multiple reads (ns-3 serializes anyway)
# 128k KV = 5120 MB per GPU → chunk into 8 x 640 MB reads
KV_CHUNKED = {
    "128k": {"tokens": 131072, "bytes_per_gpu": 5368709120, "mb_per_gpu": 5120,
             "chunk_count": 8, "chunk_size": 671088640},  # 640 MB per chunk
}

ALLREDUCE_SIZES = {
    "1MB":   1048576,
    "16MB":  16777216,
    "256MB": 268435456,
}


def run_ns3(params, timeout=300):
    """Run ns-3 simulation with given parameters, return simTimeUs or None."""
    args = " ".join(f"--{k}={v}" for k, v in params.items())
    cmd = f'{NS3_CMD} "gpu-cluster-sim {args}"'
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        output = result.stdout + result.stderr
        sim_time = None
        status = "unknown"
        for line in output.split('\n'):
            if line.startswith('simTimeUs='):
                sim_time = float(line.split('=')[1])
            if line.startswith('status='):
                status = line.split('=')[1].strip()
        return {"simTimeUs": sim_time, "status": status}
    except subprocess.TimeoutExpired:
        return {"simTimeUs": None, "status": "timeout"}
    except Exception as e:
        print(f"  ERROR: {e}")
        return {"simTimeUs": None, "status": "error"}


def run_8gpu_pd_split():
    """Run 8-GPU switched AllReduce with realistic PD-split KV transfers."""

    results = []

    # Base config: 8-GPU switched topology (NVSwitch)
    base = {
        "numGpus": 8,
        "topology": "switched",
        "collective": "allreduce",
        "algorithm": "ring",
        "bandwidth": 200,
        "latency": 500,
        "startupSIMPLE": 65000,
        "linksPerGpu": 4,
        "linkDataRate": 50,
        "fecEnabled": 0,
    }

    total_runs = 0
    done = 0

    # Count total runs first
    # Phase 1: baselines (3 sizes x 1 = 3)
    # Phase 2: single KV transfer (3 AR sizes x 2 KV configs = 6)
    # Phase 3: concurrent B KV transfers (3 AR sizes x 2 KV x 3 B = 18)
    # Phase 4: KV size detail sweep (1 AR size x 2 KV x 4 injection patterns = 8)
    total_runs = 3 + 6 + 18 + 8

    # ============================================================
    # Phase 1: Baseline (no memory traffic)
    # ============================================================
    print("\n=== Phase 1: Baseline (no memory) ===")
    baselines = {}

    for ar_name, ar_bytes in ALLREDUCE_SIZES.items():
        done += 1
        params = dict(base)
        params["dataSize"] = ar_bytes
        params["numMemoryNodes"] = 0
        params["injectMemTraffic"] = 0

        print(f"[{done}/{total_runs}] Baseline {ar_name} AllReduce ... ", end="", flush=True)
        res = run_ns3(params)
        sim_us = res["simTimeUs"]
        print(f"{sim_us:.1f} us" if sim_us else "FAILED")

        baselines[ar_name] = sim_us
        results.append({
            "experiment": "exp3_pd_split",
            "type": "ns3_baseline",
            "numGpus": 8,
            "collective": "allreduce",
            "dataSize": ar_bytes,
            "dataSizeName": ar_name,
            "kvContext": "none",
            "concurrentKvTransfers": 0,
            "simTimeUs": round(sim_us, 1) if sim_us else None,
            "status": res["status"],
        })

    # ============================================================
    # Phase 2: Single KV transfer concurrent with AllReduce
    # ============================================================
    # Models: a new request arrives during decode. The prefill GPU sends
    # the full KV cache to the decode GPU while decode is running AllReduce.
    # ============================================================
    print("\n=== Phase 2: Single KV transfer + AllReduce ===")

    for ar_name, ar_bytes in ALLREDUCE_SIZES.items():
        for kv_name, kv_cfg in KV_CONFIGS.items():
            done += 1
            kv_bytes = kv_cfg["bytes_per_gpu"]

            # For very large KV transfers, chunk into multiple reads
            # Each chunk is 160 MB max (fits in a single large RDMA read)
            chunk_size = min(kv_bytes, 167772160)  # 160 MB max chunk
            num_chunks = (kv_bytes + chunk_size - 1) // chunk_size

            params = dict(base)
            params["dataSize"] = ar_bytes
            params["numMemoryNodes"] = 2
            params["injectMemTraffic"] = 1
            params["memAccessSize"] = chunk_size
            # All chunks sent at t=0 (simultaneous KV transfer)
            params["memAccessIntervalNs"] = 100  # near-zero interval between chunks
            params["memAccessMaxCount"] = num_chunks

            label = f"{ar_name} AR + {kv_name} KV ({kv_cfg['mb_per_gpu']}MB)"
            print(f"[{done}/{total_runs}] {label} ... ", end="", flush=True)
            res = run_ns3(params, timeout=300)
            sim_us = res["simTimeUs"]
            baseline_us = baselines.get(ar_name)
            overhead_pct = ((sim_us / baseline_us - 1) * 100) if (sim_us and baseline_us) else None
            print(f"{sim_us:.1f} us (+{overhead_pct:.1f}%)" if overhead_pct is not None else "FAILED")

            results.append({
                "experiment": "exp3_pd_split",
                "type": "ns3_simulation",
                "numGpus": 8,
                "collective": "allreduce",
                "dataSize": ar_bytes,
                "dataSizeName": ar_name,
                "kvContext": kv_name,
                "kvTokens": kv_cfg["tokens"],
                "kvPerGpuBytes": kv_bytes,
                "kvPerGpuMb": kv_cfg["mb_per_gpu"],
                "concurrentKvTransfers": 1,
                "chunkSize": chunk_size,
                "numChunks": num_chunks,
                "simTimeUs": round(sim_us, 1) if sim_us else None,
                "baselineUs": round(baseline_us, 1) if baseline_us else None,
                "overheadPct": round(overhead_pct, 1) if overhead_pct is not None else None,
                "status": res["status"],
                "source": "sglang_kv_sizes_llama70b_tp8",
            })

    # ============================================================
    # Phase 3: Concurrent B KV transfers + AllReduce
    # ============================================================
    # Models: B new requests arrive simultaneously (batch prefill).
    # Each GPU receives B KV transfers concurrently.
    # ============================================================
    print("\n=== Phase 3: Concurrent B KV transfers + AllReduce ===")

    for ar_name, ar_bytes in ALLREDUCE_SIZES.items():
        for kv_name, kv_cfg in KV_CONFIGS.items():
            for B in [2, 4, 8]:
                done += 1
                kv_bytes = kv_cfg["bytes_per_gpu"]
                chunk_size = min(kv_bytes, 167772160)
                # B concurrent KV transfers: B * num_chunks reads at near-zero interval
                num_chunks = (kv_bytes + chunk_size - 1) // chunk_size
                total_reads = B * num_chunks

                params = dict(base)
                params["dataSize"] = ar_bytes
                params["numMemoryNodes"] = 2
                params["injectMemTraffic"] = 1
                params["memAccessSize"] = chunk_size
                params["memAccessIntervalNs"] = 100  # near-zero interval
                params["memAccessMaxCount"] = min(total_reads, 500)

                label = f"{ar_name} AR + B={B}x {kv_name} KV"
                print(f"[{done}/{total_runs}] {label} ... ", end="", flush=True)
                res = run_ns3(params, timeout=300)
                sim_us = res["simTimeUs"]
                baseline_us = baselines.get(ar_name)
                overhead_pct = ((sim_us / baseline_us - 1) * 100) if (sim_us and baseline_us) else None
                print(f"{sim_us:.1f} us (+{overhead_pct:.1f}%)" if overhead_pct is not None else "FAILED")

                results.append({
                    "experiment": "exp3_pd_split",
                    "type": "ns3_simulation",
                    "numGpus": 8,
                    "collective": "allreduce",
                    "dataSize": ar_bytes,
                    "dataSizeName": ar_name,
                    "kvContext": kv_name,
                    "kvTokens": kv_cfg["tokens"],
                    "kvPerGpuBytes": kv_bytes,
                    "kvPerGpuMb": kv_cfg["mb_per_gpu"],
                    "concurrentKvTransfers": B,
                    "chunkSize": chunk_size,
                    "numChunks": num_chunks,
                    "totalMemoryReads": total_reads,
                    "simTimeUs": round(sim_us, 1) if sim_us else None,
                    "baselineUs": round(baseline_us, 1) if baseline_us else None,
                    "overheadPct": round(overhead_pct, 1) if overhead_pct is not None else None,
                    "status": res["status"],
                    "source": "sglang_kv_sizes_llama70b_tp8",
                })

    # ============================================================
    # Phase 4: KV chunk injection pattern sweep
    # ============================================================
    # Test different injection patterns for the same total KV volume:
    # - Burst: all chunks at t=0
    # - Streaming: chunks spaced at serialization interval
    # - Stepped: chunks every 10µs (simulating incremental prefill)
    # ============================================================
    print("\n=== Phase 4: KV injection pattern sweep ===")

    ar_bytes = ALLREDUCE_SIZES["16MB"]
    kv_name = "4k"
    kv_bytes = KV_CONFIGS[kv_name]["bytes_per_gpu"]
    chunk_size = kv_bytes  # single chunk for 4k
    baseline_us = baselines.get("16MB")

    patterns = [
        {"name": "burst",     "intervalNs": 100,  "desc": "All chunks at t=0"},
        {"name": "streaming", "intervalNs": int(chunk_size / (50e9/8) * 1e9), "desc": "Chunks at serialization rate"},
        {"name": "stepped",   "intervalNs": 10000, "desc": "Chunks every 10µs (incremental prefill)"},
        {"name": "sparse",    "intervalNs": 100000, "desc": "Chunks every 100µs (light interleaving)"},
    ]

    for pat in patterns:
        done += 1
        params = dict(base)
        params["dataSize"] = ar_bytes
        params["numMemoryNodes"] = 2
        params["injectMemTraffic"] = 1
        params["memAccessSize"] = chunk_size
        params["memAccessIntervalNs"] = pat["intervalNs"]
        params["memAccessMaxCount"] = 1

        print(f"[{done}/{total_runs}] 16MB AR + 4k KV ({pat['name']}) ... ", end="", flush=True)
        res = run_ns3(params)
        sim_us = res["simTimeUs"]
        overhead_pct = ((sim_us / baseline_us - 1) * 100) if (sim_us and baseline_us) else None
        print(f"{sim_us:.1f} us (+{overhead_pct:.1f}%)" if overhead_pct is not None else "FAILED")

        results.append({
            "experiment": "exp3_pd_split",
            "type": "ns3_simulation",
            "numGpus": 8,
            "collective": "allreduce",
            "dataSize": ar_bytes,
            "dataSizeName": "16MB",
            "kvContext": kv_name,
            "kvPerGpuBytes": kv_bytes,
            "kvPerGpuMb": KV_CONFIGS[kv_name]["mb_per_gpu"],
            "concurrentKvTransfers": 1,
            "injectionPattern": pat["name"],
            "injectionIntervalNs": pat["intervalNs"],
            "injectionDesc": pat["desc"],
            "simTimeUs": round(sim_us, 1) if sim_us else None,
            "baselineUs": round(baseline_us, 1) if baseline_us else None,
            "overheadPct": round(overhead_pct, 1) if overhead_pct is not None else None,
            "status": res["status"],
            "source": "sglang_kv_sizes_llama70b_tp8",
        })

    return results


def compute_72gpu_analytical(baselines_8gpu):
    """Compute 72-GPU analytical contention for PD-split scenarios."""

    results = []

    # 72-GPU baseline from Exp-1 ns-3 results
    baseline_72 = {
        "1MB":   92889,
        "16MB":  97717,
        "256MB": 109726,
    }

    bw_agg_gbps = 900  # GB/s aggregate for NVL72

    for kv_name, kv_cfg in KV_CONFIGS.items():
        kv_bytes = kv_cfg["bytes_per_gpu"]
        # Time to transfer KV at full fabric bandwidth (per GPU)
        kv_transfer_us = (kv_bytes * 8) / (bw_agg_gbps * 1e9) * 1e6

        for ar_name, ar_bytes in ALLREDUCE_SIZES.items():
            baseline_us = baseline_72.get(ar_name)
            if not baseline_us:
                continue

            # AllReduce transfer component
            ar_transfer_us = (ar_bytes * 8) / (bw_agg_gbps * 1e9) * 1e6
            alpha_us = baseline_us - ar_transfer_us

            # Concurrent KV + AllReduce: both contend for NVSwitch output ports
            # With port serialization: KV transfer adds queuing delay
            # Worst case: KV transfer serializes before AllReduce packets
            # Best case: full overlap (AllReduce and KV on different ports)
            # Realistic: partial overlap

            # Single KV transfer contention
            for f_overlap in [0.0, 0.25, 0.5, 1.0]:
                # With overlap fraction f:
                # - f of KV transfer overlaps with AllReduce (contended)
                # - (1-f) doesn't overlap (no contention)
                contended_kv_us = f_overlap * kv_transfer_us
                contention_pct = (contended_kv_us / baseline_us) * 100

                results.append({
                    "experiment": "exp3_72gpu_analytical",
                    "type": "analytical_72gpu",
                    "numGpus": 72,
                    "topology": "leafspine",
                    "collective": "allreduce",
                    "dataSize": ar_bytes,
                    "dataSizeName": ar_name,
                    "kvContext": kv_name,
                    "kvPerGpuMb": kv_cfg["mb_per_gpu"],
                    "kvTransferUs": round(kv_transfer_us, 1),
                    "overlapFraction": f_overlap,
                    "baselineLatencyUs": round(baseline_us, 1),
                    "contentionPct": round(contention_pct, 1),
                    "status": "analytical_72gpu",
                    "source": "sglang_kv_sizes_llama70b_tp8",
                })

    # Batch KV transfer at 72 GPUs
    for B in [1, 2, 4, 8, 16]:
        kv_name = "4k"
        kv_bytes = KV_CONFIGS[kv_name]["bytes_per_gpu"]
        kv_transfer_us = (kv_bytes * 8) / (bw_agg_gbps * 1e9) * 1e6
        baseline_us = baseline_72["256MB"]
        ar_transfer_us = (ALLREDUCE_SIZES["256MB"] * 8) / (bw_agg_gbps * 1e9) * 1e6
        alpha_us = baseline_us - ar_transfer_us

        # B concurrent KV transfers: total KV BW demand = B * kv_bytes / kv_transfer_us
        # Contention = B * kv_transfer_us of extra queuing (worst case serialization)
        total_kv_us = B * kv_transfer_us
        contention_pct = (total_kv_us / baseline_us) * 100

        results.append({
            "experiment": "exp3_72gpu_batch",
            "type": "analytical_72gpu",
            "numGpus": 72,
            "topology": "leafspine",
            "collective": "allreduce",
            "dataSize": ALLREDUCE_SIZES["256MB"],
            "dataSizeName": "256MB",
            "kvContext": kv_name,
            "kvPerGpuMb": KV_CONFIGS[kv_name]["mb_per_gpu"],
            "batchSize": B,
            "totalKvTransferUs": round(total_kv_us, 1),
            "baselineLatencyUs": round(baseline_us, 1),
            "contentionPct": round(contention_pct, 1),
            "status": "analytical_72gpu",
            "source": "sglang_kv_sizes_llama70b_tp8",
        })

    return results


def main():
    print("=" * 70)
    print("EXP-3 REVISED: PD-Split KV Transfer Contention (sglang-grounded)")
    print("=" * 70)
    print(f"\nKV sizes derived from sglang source formulas:")
    print(f"  Model: Llama-3.3-70B, TP=8")
    print(f"  bytes_per_token_per_gpu = 40960 (40 KB)")
    print(f"  4k ctx:  160 MB/GPU")
    print(f"  32k ctx: 1280 MB/GPU")

    # Part 1: Run 8-GPU ns-3 experiments
    print("\n--- Part 1: 8-GPU ns-3 PD-Split Experiments ---")
    ns3_results = run_8gpu_pd_split()

    # Part 2: 72-GPU analytical extrapolation
    print("\n--- Part 2: 72-GPU Analytical Extrapolation ---")
    baselines = {}
    for r in ns3_results:
        if r["type"] == "ns3_baseline" and r["status"] == "complete":
            baselines[r["dataSizeName"]] = r["simTimeUs"]

    analytical_72 = compute_72gpu_analytical(baselines)

    # Combine
    all_results = ns3_results + analytical_72

    # Save
    results_file = os.path.join(RESULTS_DIR, "exp3_pd_split_results.json")
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {len(all_results)} results to {results_file}")

    # Summary
    ns3_base = sum(1 for r in all_results if r["type"] == "ns3_baseline")
    ns3_sim = sum(1 for r in all_results if r["type"] == "ns3_simulation")
    ana = sum(1 for r in all_results if r["type"] == "analytical_72gpu")
    print(f"  ns3_baseline:   {ns3_base}")
    print(f"  ns3_simulation: {ns3_sim}")
    print(f"  analytical_72gpu: {ana}")

    # Print contention summary
    print("\n=== Contentious Overhead Summary ===")
    for r in all_results:
        if r["type"] == "ns3_simulation" and r.get("overheadPct") is not None:
            ar = r.get("dataSizeName", "?")
            kv = r.get("kvContext", "?")
            B = r.get("concurrentKvTransfers", 1)
            pat = r.get("injectionPattern", "burst")
            ovh = r["overheadPct"]
            print(f"  {ar:5s} AR + {kv:3s} KV B={B} pat={pat:10s}: +{ovh:.1f}%")


if __name__ == "__main__":
    main()
