"""Replay the 21 H200 curves in Figure 9 using their recorded native recipes."""
import copy
import json
import statistics
import sys
from collections import defaultdict

import reproduce as ae
from paper_native import build_native, prepare_frozen


DATA = ae.ROOT / "artifacts/paper/h200"
SIZES = [4**n * 1024 for n in range(11)]


def summarize(recipes, observations, dest):
    groups = defaultdict(dict)
    for row in observations:
        key = row["config"], int(row["size_bytes"])
        seed = int(row["seed"])
        if seed in groups[key]:
            raise ValueError(f"Duplicate H200 seed {key}, {seed}")
        groups[key][seed] = float(row["sim_time_us"])
    if len(groups) != len(recipes) * len(SIZES):
        raise ValueError("Incomplete H200 configuration/size table")
    details, summary = [], []
    for config, recipe in sorted(recipes.items()):
        canonical = recipe["canonical"]
        algo, collective, proto = canonical.split("-")
        path = ae.ROOT / f"src/gpu-cluster/configs/reference/h200-{algo}-{collective}-8gpu-{proto}.json"
        hardware = json.loads(path.read_text())["measurements"]
        errors = []
        for size in SIZES:
            values = groups[config, size]
            if set(values) != {1, 2, 3}:
                raise ValueError(f"Incomplete seeds for {config} at {size} bytes")
            simulated = statistics.mean(values.values())
            reference = hardware.get(str(size))
            if reference is not None:
                reference = float(reference)
                error = abs(simulated / reference - 1) * 100
                errors.append(error)
            else:
                error = None
            details.append(dict(config=config, canonical=canonical, data_size_bytes=size,
                                sim_time_us=simulated, reference_latency_us=reference, error_pct=error,
                                successful_seeds=3, published_point=reference is not None))
        summary.append(dict(config=config, canonical=canonical, paper_sizes=len(errors),
                            avg_mape=statistics.mean(errors)))
    ae.save_csv(dest / "details.csv", details)
    ae.save_csv(dest / "summary.csv", summary)
    ae.save_json(dest / "coverage.json", dict(configurations=len(summary), runs=3 * len(details),
                 hardware_points=sum(r["paper_sizes"] for r in summary),
                 mean_mape_pct=statistics.mean(r["avg_mape"] for r in summary)))


def run(args):
    manifest = json.loads((DATA / "recipes.json").read_text())
    root = args.output / "headlines"
    driver = ae.ROOT / "scripts/ae/reproduce_historical_claims.py"
    archive = root / "inputs/legacy-parent-source.tar.gz"
    if not archive.is_file():
        prepare_frozen(args)
    ae.command([sys.executable, driver, "build", "--output", root, "--workers", args.workers,
                "--resume"], args.output / "logs/h200-build.log", env=ae.environment(args.output))
    native = json.loads((root / "legacy-native/binaries.json").read_text())["gpu-cluster-sim"]
    original = build_native(args, DATA, manifest["collective_source"], args.output / "h200/native")
    binaries = {"h200-june": {"path": original, "sha256": ae.sha(original)}, "h200-frozen": native}
    config = copy.copy(args)
    config.binaries = args.output / "h200/binaries.json"
    ae.save_json(config.binaries, binaries)
    recipes = manifest["configuration_recipes"]
    jobs = []
    for name, recipe in recipes.items():
        for size in SIZES:
            for seed in (1, 2, 3):
                argv = [binaries[recipe["source"]]["path"], *recipe["args"],
                        f"--dataSize={size}", f"--RngRun={seed}"]
                jobs.append(dict(config_id=f"{name}_s{size}_r{seed}", command=argv))
    observations = []
    for row in ae.run_jobs(config, "h200", jobs):
        if row.get("status") != "complete" or row.get("exit_code") != 0:
            raise RuntimeError(f"H200 simulation failed: {row['config_id']}")
        name, size, seed = row["config_id"].rsplit("_", 2)
        observations.append(dict(config=name, size_bytes=size[1:], seed=seed[1:], sim_time_us=row["simTimeUs"]))
    summarize(recipes, observations, args.output / "h200")
