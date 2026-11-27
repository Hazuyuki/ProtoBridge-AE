#!/usr/bin/env python3
"""
Design Space Exploration (DSE) Driver for Supernode Fabric Simulator.

Executes batch experiment configurations with result caching, failure recovery,
and reproducibility tracking (seeds, git hash, config hash).

Usage:
  python3 dse_driver.py --spec experiment.json
  python3 dse_driver.py --spec experiment.json --resume
  python3 dse_driver.py --generate-sweep sweep_params.json
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Dict, List, Any

NS3_DIR = Path(__file__).resolve().parents[4]
NS3_CMD = f"{NS3_DIR}/ns3 run"


def get_git_hash() -> str:
    """Get current git commit hash for reproducibility."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True, text=True, cwd=NS3_DIR
    )
    return result.stdout.strip()[:8]


def compute_config_hash(spec: Dict) -> str:
    """Compute deterministic hash of experiment configuration (excluding seeds)."""
    # Remove seeds from hash computation since they vary per run
    hashable = {k: v for k, v in spec.items() if k != "seeds" and k != "numSeeds"}
    json_str = json.dumps(hashable, sort_keys=True)
    return hashlib.sha256(json_str.encode()).hexdigest()[:12]


def build_ns3_command(spec: Dict, seed: int) -> str:
    """Build ns-3 command from ExperimentSpec and seed."""
    hw = spec.get("hardware", {})
    topo = spec.get("topology", {})
    coll = spec.get("collective", {})
    workload = spec.get("workload", {})
    optical = spec.get("optical", {})
    fec = spec.get("fec", {})
    retry = spec.get("retry", {})
    memory = spec.get("memory", {})
    contention = spec.get("contention", {})
    serving = spec.get("serving", {})
    kv_model = workload.get("kvModel", {})

    num_gpus = hw.get("numGpus", 4)
    topology_type = topo.get("type", "ring")
    algorithm = topo.get("algorithm", "ring")
    collective_type = coll.get("type", "allreduce")

    # Determine bandwidth from hardware profile
    bandwidth = 25  # Default A800 (per-link unidirectional effective)
    latency = 500
    hw_profile = hw.get("profile", "a800")
    hw_path = NS3_DIR / "src" / "gpu-cluster" / "configs" / "hardware" / f"{hw_profile}.json"
    if hw_path.exists():
        with open(hw_path) as f:
            hw_data = json.load(f)
        nvlink = hw_data.get("nvlink", {})
        per_link_gb = nvlink.get("perLinkEffectiveBandwidthGBps", 0)
        if per_link_gb > 0:
            bandwidth = per_link_gb * 8  # Convert GB/s to Gbps
        latency = nvlink.get("latencyNs", 500)

    startup = hw_data.get("startupDelay", {}) if hw_path.exists() else {}
    startup_ll = startup.get("llNs", 65000)
    startup_ll128 = startup.get("ll128Ns", 65000)
    startup_simple = startup.get("simpleNs", 65000)
    ll_threshold = startup.get("llThreshold", 8192)
    ll128_threshold = startup.get("ll128Threshold", 2097152)

    args = [
        f"--numGpus={num_gpus}",
        f"--topology={topology_type}",
        f"--collective={collective_type}",
        f"--algorithm={algorithm}",
        f"--bandwidth={bandwidth}",
        f"--latency={latency}",
        f"--startupLL={startup_ll}",
        f"--startupLL128={startup_ll128}",
        f"--startupSIMPLE={startup_simple}",
        f"--llThreshold={ll_threshold}",
        f"--ll128Threshold={ll128_threshold}",
    ]

    # Optical parameters
    if optical:
        ber = optical.get("ber", 0)
        if ber > 0:
            args.append(f"--ber={ber}")
        plr = optical.get("packetLossRate", 0)
        if plr > 0:
            args.append(f"--packetLossRate={plr}")
        error_mode = optical.get("errorMode", "independent")
        if error_mode != "independent":
            args.append(f"--errorMode={error_mode}")
            cw_size = optical.get("codewordSize", 0)
            if cw_size > 0:
                args.append(f"--codewordSize={cw_size}")
            burst_len = optical.get("burstLength", 1)
            args.append(f"--burstLength={burst_len}")
            burst_rate = optical.get("burstArrivalRate", 0)
            if burst_rate > 0:
                args.append(f"--burstArrivalRate={burst_rate}")

    # FEC parameters
    if fec:
        fec_n = fec.get("N", 0)
        fec_k = fec.get("K", 0)
        fec_t = fec.get("T", 0)
        args.append(f"--fecN={fec_n}")
        args.append(f"--fecK={fec_k}")
        args.append(f"--fecT={fec_t}")
        fec_enabled = fec.get("enabled", True)
        args.append(f"--fecEnabled={1 if fec_enabled else 0}")
        enc_lat = fec.get("encodeLatencyNs", 50)
        args.append(f"--fecEncodeLatency={enc_lat}")
        dec_lat = fec.get("decodeLatencyNs", 80)
        args.append(f"--fecDecodeLatency={dec_lat}")

    # Retry parameters
    if retry:
        llr_enabled = retry.get("enabled", False)
        args.append(f"--llrEnabled={1 if llr_enabled else 0}")
        args.append(f"--llrMode={retry.get('mode', 'gobackn')}")
        args.append(f"--llrRetryLimit={retry.get('retryLimit', 3)}")
        args.append(f"--llrBufferSize={retry.get('bufferSize', 1000)}")
        args.append(f"--llrOverflowPolicy={retry.get('overflowPolicy', 'dropoldest')}")
        timeout_ns = retry.get("retryTimeoutNs", 0)
        if timeout_ns > 0:
            args.append(f"--llrRetryTimeout={timeout_ns}")

    # Memory parameters
    if memory:
        mem_bw = memory.get("bandwidthGBps", 0)
        if mem_bw > 0:
            args.append(f"--memServiceBandwidth={mem_bw}")
            args.append(f"--memServiceLatency={memory.get('accessLatencyNs', memory.get('latencyNs', 500))}")
            args.append(f"--memQueueDepth={memory.get('queueDepth', 64)}")
    # numMemoryNodes: check memory dict then hardware dict fallback
    num_mem_nodes = memory.get("numMemoryNodes",
                               hw.get("numMemoryNodes", 0)) if memory else hw.get("numMemoryNodes", 0)
    if num_mem_nodes > 0:
        args.append(f"--numMemoryNodes={num_mem_nodes}")
    # remoteFraction: check memory then workload.kvModel fallback
    remote_frac = (memory.get("remoteFraction",
                              memory.get("remoteMemFraction",
                                         kv_model.get("remoteFraction", 0.0))) if memory
                   else kv_model.get("remoteFraction", 0.0))
    if remote_frac > 0.0:
        args.append(f"--remoteMemFraction={remote_frac}")

    # Contention parameters
    if contention:
        args.append(f"--contentionCollectiveWeight={contention.get('collectiveWeight', 0.7)}")
        args.append(f"--contentionMemoryWeight={contention.get('memoryWeight', 0.2)}")
        args.append(f"--contentionP2pWeight={contention.get('p2pWeight', 0.1)}")

    # Serving parameters
    if serving:
        args.append(f"--sloThreshold={serving.get('sloThresholdMs', 100)}")

    # Workload-specific parameters
    wl_type = workload.get("type", "collective")
    if wl_type == "trace":
        trace_file = workload.get("traceFile", "")
        if trace_file:
            args.append(f"--traceFile={trace_file}")
        trace_iters = workload.get("traceIterations", 1)
        args.append(f"--traceIterations={trace_iters}")
    elif wl_type == "mixed":
        # Mixed workload: collective + memory traffic via remoteMemFraction
        # KV model params are used by the analytical surrogate only; the
        # ns-3 simulator handles mixed workloads via --remoteMemFraction
        pass

    # Data size
    data_sizes = coll.get("dataSizes", [1048576])
    # For sweep, data size is set per run
    if len(data_sizes) == 1:
        args.append(f"--dataSize={data_sizes[0]}")

    # Seed
    args.append(f"--RngRun={seed}")

    args_str = " ".join(args)
    return f"{NS3_CMD} 'gpu-cluster-sim {args_str}'"


def parse_ns3_output(stdout: str) -> Optional[Dict]:
    """Parse RESULT_START/RESULT_END block from ns-3 output."""
    result = {}
    in_block = False
    for line in stdout.split("\n"):
        if "RESULT_START" in line:
            in_block = True
            continue
        if "RESULT_END" in line:
            in_block = False
            break
        if in_block and "=" in line:
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            try:
                result[key] = float(val)
            except ValueError:
                result[key] = val

    # Check for incomplete result (simTimeUs=0 means collective didn't complete)
    if "simTimeUs" in result and result["simTimeUs"] <= 0.0:
        return None

    return result if in_block or result else None


def run_single(spec: Dict, data_size: int, seed: int, timeout: int = 120) -> Optional[Dict]:
    """Run a single ns-3 simulation experiment."""
    # Set data size for this specific run
    run_spec = spec.copy()
    coll = run_spec.get("collective", {}).copy()
    coll["dataSizes"] = [data_size]
    run_spec["collective"] = coll

    cmd = build_ns3_command(run_spec, seed)

    try:
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True,
            timeout=timeout, cwd=str(NS3_DIR)
        )
        output = result.stdout
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "dataSize": data_size, "seed": seed}

    parsed = parse_ns3_output(output)
    if parsed is None:
        return {"status": "failed", "dataSize": data_size, "seed": seed}

    parsed["status"] = "success"
    parsed["dataSize"] = data_size
    parsed["seed"] = seed
    parsed["configHash"] = compute_config_hash(run_spec)
    parsed["gitHash"] = get_git_hash()
    parsed["timestamp"] = time.time()
    return parsed


class ResultCache:
    """Cache simulation results to avoid re-running identical configurations."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = cache_dir / "dse_cache.json"
        self.cache = self._load()

    def _load(self) -> Dict:
        if self.cache_file.exists():
            with open(self.cache_file) as f:
                return json.load(f)
        return {}

    def _save(self):
        with open(self.cache_file, "w") as f:
            json.dump(self.cache, f, indent=2)

    def lookup(self, config_hash: str, data_size: int, seed: int) -> Optional[Dict]:
        key = f"{config_hash}-{data_size}-{seed}"
        entry = self.cache.get(key)
        if entry and entry.get("status") == "success":
            return entry
        return None

    def store(self, result: Dict):
        key = f"{result.get('configHash', 'unknown')}-{result.get('dataSize', 0)}-{result.get('seed', 0)}"
        self.cache[key] = result
        self._save()

    def clear_stale(self, current_git_hash: str):
        """Remove cache entries from different git commits."""
        stale_keys = [
            k for k, v in self.cache.items()
            if v.get("gitHash", "") != current_git_hash
        ]
        for k in stale_keys:
            del self.cache[k]
        if stale_keys:
            self._save()


class DSEDriver:
    """Drive design space exploration with caching and recovery."""

    def __init__(self, output_dir: Path, cache_dir: Optional[Path] = None):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache = ResultCache(cache_dir or output_dir / "cache")
        self.progress_file = output_dir / "dse_progress.json"
        self.results_file = output_dir / "dse_results.json"
        self.all_results: List[Dict] = []
        self.completed_keys: set = set()

    def _load_progress(self) -> Dict:
        if self.progress_file.exists():
            with open(self.progress_file) as f:
                return json.load(f)
        return {"completed": [], "failed": []}

    def _save_progress(self):
        progress = {
            "completed": list(self.completed_keys),
            "failed": [],
            "timestamp": time.time(),
            "gitHash": get_git_hash(),
        }
        with open(self.progress_file, "w") as f:
            json.dump(progress, f, indent=2)

    def _make_run_key(self, spec: Dict, data_size: int, seed: int) -> str:
        return f"{compute_config_hash(spec)}-{data_size}-{seed}"

    def run_spec(self, spec: Dict, timeout: int = 120, resume: bool = False) -> List[Dict]:
        """Run all seeds and data sizes for a single ExperimentSpec."""
        git_hash = get_git_hash()
        self.cache.clear_stale(git_hash)

        # Load progress for resume
        if resume:
            progress = self._load_progress()
            self.completed_keys = set(progress.get("completed", []))

        data_sizes = spec.get("collective", {}).get("dataSizes", [1048576])
        seeds = spec.get("seeds", list(range(1, spec.get("numSeeds", 5) + 1)))

        results = []
        for data_size in data_sizes:
            for seed in seeds:
                run_key = self._make_run_key(spec, data_size, seed)

                # Skip if already completed (resume mode)
                if run_key in self.completed_keys:
                    cached = self.cache.lookup(compute_config_hash(spec), data_size, seed)
                    if cached:
                        results.append(cached)
                        print(f"  SKIP (cached): size={format_size(data_size)} seed={seed}")
                        continue

                # Check cache
                config_hash = compute_config_hash(spec)
                cached = self.cache.lookup(config_hash, data_size, seed)
                if cached:
                    results.append(cached)
                    self.completed_keys.add(run_key)
                    print(f"  CACHE HIT: size={format_size(data_size)} seed={seed}")
                    continue

                # Run experiment
                print(f"  RUNNING: size={format_size(data_size)} seed={seed}")
                result = run_single(spec, data_size, seed, timeout)

                if result and result.get("status") == "success":
                    self.cache.store(result)
                    self.completed_keys.add(run_key)
                    sim_time = result.get("simTimeUs", 0)
                    print(f"    -> {sim_time:.1f} µs")
                else:
                    print(f"    -> {result.get('status', 'unknown') if result else 'no output'}")

                if result:
                    results.append(result)

                # Save progress after each run
                self._save_progress()

        return results

    def run_sweep(self, specs: List[Dict], timeout: int = 120, resume: bool = False) -> List[Dict]:
        """Run a batch of ExperimentSpecs with wall-clock timing."""
        all_results = []
        total = len(specs)
        sweep_start = time.time()

        for i, spec in enumerate(specs):
            exp_id = spec.get("experimentId", f"exp-{i}")
            spec_start = time.time()
            print(f"\n[{i+1}/{total}] Experiment: {exp_id}")

            results = self.run_spec(spec, timeout, resume)
            spec_elapsed = time.time() - spec_start

            # Add wall-clock timing to each result
            for r in results:
                r["wallClockSec"] = round(spec_elapsed, 2)

            all_results.extend(results)

            # Save results incrementally
            with open(self.results_file, "w") as f:
                json.dump(all_results, f, indent=2)

        sweep_elapsed = time.time() - sweep_start
        avg_per_spec = f"{sweep_elapsed/total:.1f}s/spec" if total > 0 else "N/A"
        print(f"\nSweep completed: {total} specs in {sweep_elapsed:.1f}s "
              f"({sweep_elapsed/60:.1f}min, avg {avg_per_spec})")

        self.all_results = all_results
        return all_results

    def generate_summary(self) -> Dict:
        """Generate summary statistics from all results."""
        summary = {}
        successes = [r for r in self.all_results if r.get("status") == "success"]

        # Group by data size and config hash
        by_group: Dict[str, List[float]] = {}
        for r in successes:
            key = f"{r.get('configHash', 'unknown')}-{r.get('dataSize', 0)}"
            if key not in by_group:
                by_group[key] = []
            by_group[key].append(r.get("simTimeUs", 0))

        for key, times in by_group.items():
            if not times:
                continue
            avg = sum(times) / len(times)
            std = (sum((t - avg) ** 2 for t in times) / len(times)) ** 0.5 if len(times) > 1 else 0
            summary[key] = {
                "avg": avg,
                "std": std,
                "min": min(times),
                "max": max(times),
                "count": len(times),
                "p50": sorted(times)[len(times) // 2],
                "p95": sorted(times)[int(len(times) * 0.95)] if len(times) >= 20 else max(times),
                "p99": sorted(times)[int(len(times) * 0.99)] if len(times) >= 100 else max(times),
            }

        return summary


def format_size(bytes_val: int) -> str:
    """Format bytes as human-readable size."""
    if bytes_val >= 1 << 30:
        return f"{bytes_val / (1 << 30):.0f}GB"
    elif bytes_val >= 1 << 20:
        return f"{bytes_val / (1 << 20):.0f}MB"
    elif bytes_val >= 1 << 10:
        return f"{bytes_val / (1 << 10):.0f}KB"
    return f"{bytes_val}B"


def generate_sweep_specs(sweep_params: Dict) -> List[Dict]:
    """Generate ExperimentSpec list from sweep parameters.

    sweep_params format:
    {
      "base": { ... base ExperimentSpec ... },
      "sweep": {
        "optical.ber": [0, 1e-10, 1e-9, 1e-8],
        "retry.mode": ["gobackn", "sack"],
        "fec.N": [0, 544],
        ...
      }
    }
    """
    base = sweep_params.get("base", {})
    sweep_axes = sweep_params.get("sweep", {})

    # Generate all combinations
    specs = []
    axis_keys = list(sweep_axes.keys())
    axis_values = [sweep_axes[k] for k in axis_keys]

    import itertools
    for combo in itertools.product(*axis_values):
        spec = json.loads(json.dumps(base))  # Deep copy
        for i, key in enumerate(axis_keys):
            value = combo[i]
            # Navigate nested keys like "optical.ber"
            parts = key.split(".")
            target = spec
            for part in parts[:-1]:
                if part not in target:
                    target[part] = {}
                target = target[part]
            target[parts[-1]] = value

        # Derive related fields automatically
        # If fec.N is 0, set fec.K and fec.T to 0 too
        fec_section = spec.get("fec", {})
        if fec_section.get("N", 0) == 0:
            fec_section["K"] = 0
            fec_section["T"] = 0
            fec_section["enabled"] = False

        # If retry.enabled is False, set mode to gobackn (irrelevant)
        retry_section = spec.get("retry", {})
        if not retry_section.get("enabled", False):
            retry_section["mode"] = "gobackn"

        # Generate experiment ID from sweep parameters
        parts_str = "_".join(f"{k}={v}" for k, v in zip(axis_keys, combo))
        spec["experimentId"] = f"sweep_{parts_str}"

        specs.append(spec)

    return specs


def main():
    parser = argparse.ArgumentParser(
        description="DSE Driver for Supernode Fabric Simulator"
    )
    parser.add_argument("--spec", help="ExperimentSpec JSON file path")
    parser.add_argument("--sweep", help="Sweep parameters JSON file path")
    parser.add_argument("--output", default="configs/results/dse",
                        help="Output directory")
    parser.add_argument("--timeout", type=int, default=120,
                        help="Timeout per simulation run (seconds)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from previous progress")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without running")
    parser.add_argument("--generate-only", action="store_true",
                        help="Generate specs only, don't run")

    args = parser.parse_args()

    output_dir = Path(args.output)

    if args.sweep:
        sweep_path = Path(args.sweep)
        with open(sweep_path) as f:
            sweep_params = json.load(f)

        specs = generate_sweep_specs(sweep_params)
        print(f"Generated {len(specs)} experiment specifications")

        if args.generate_only:
            for spec in specs:
                print(f"  {spec.get('experimentId', 'unknown')}")
            # Save generated specs
            specs_path = output_dir / "generated_specs.json"
            output_dir.mkdir(parents=True, exist_ok=True)
            with open(specs_path, "w") as f:
                json.dump(specs, f, indent=2)
            print(f"Saved to {specs_path}")
            return

    elif args.spec:
        spec_path = Path(args.spec)
        with open(spec_path) as f:
            specs = [json.load(f)]
    else:
        parser.print_help()
        return

    if args.dry_run:
        for spec in specs:
            seeds = spec.get("seeds", list(range(1, spec.get("numSeeds", 5) + 1)))
            data_sizes = spec.get("collective", {}).get("dataSizes", [1048576])
            for ds in data_sizes:
                for seed in seeds:
                    cmd = build_ns3_command(spec, seed)
                    print(f"size={format_size(ds)} seed={seed}: {cmd}")
        return

    driver = DSEDriver(output_dir)
    results = driver.run_sweep(specs, args.timeout, args.resume)

    # Generate summary
    summary = driver.generate_summary()
    summary_path = output_dir / "dse_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to {summary_path}")

    # Print summary
    print(f"\n{'='*70}")
    print(f"DSE Results Summary")
    print(f"{'='*70}")
    successes = [r for r in results if r.get("status") == "success"]
    failures = [r for r in results if r.get("status") != "success"]
    print(f"Total runs: {len(results)}")
    print(f"Successful: {len(successes)}")
    print(f"Failed/Timeout: {len(failures)}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()