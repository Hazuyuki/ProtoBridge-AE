#!/usr/bin/env python3
"""Paper artifact reproduction for the ns-3.47 parent repository.

All generated files live below --output. See doc/AE_REPRODUCE.md.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import csv
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
import types
import uuid
from datetime import datetime, timezone

# Resolve inputs from the checkout and write generated measurements under --output.
ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "doc/paper/experiments"


def stamp():
    # Use UTC so records from different hosts can be compared.
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    # Some inputs are source archives. Hash them a block at a time.
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Status files are read during long runs. Publish each update in one rename.
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def save_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Failed jobs can have different fields from completed jobs in the same table.
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def archive(path):
    """Preserve an earlier attempt before replacing a generated artifact."""
    path = Path(path)
    if path.exists():
        index = 1
        while path.with_name(f"{path.stem}.attempt-{index}{path.suffix}").exists():
            index += 1
        path.replace(path.with_name(f"{path.stem}.attempt-{index}{path.suffix}"))


def native_fingerprint(args):
    # The packet model also lives in shared libraries beside the build's executables.
    manifest = args.binaries or args.output / "binaries.json"
    folders = {args.output / "build/lib"}
    if manifest.exists():
        folders = {Path(entry["path"]).parent.parent / "lib" for entry in json.loads(manifest.read_text()).values()}
    # The ns-3 test runner loads separate test libraries. Building those during
    # a paper experiment must not invalidate a packet simulation's fingerprint.
    paths = {p.resolve() for folder in folders for p in folder.glob("*.so*")
             if p.is_file() and not p.name.partition(".so")[0].endswith("-test")}
    return {str(p): sha(p) for p in sorted(paths)}


def module(path, name=None):
    # Paper scripts import sibling modules from their own experiment directory.
    path = Path(path)
    sys.path.insert(0, str(path.parent))
    name = name or "ae_" + path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def environment(out):
    # Jobs already run in parallel. Give each numerical library one thread per job.
    env = dict(os.environ)
    env.update(PYTHONHASHSEED="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1",
               XDG_CACHE_HOME=str(out / "cache"))
    env.pop("LD_PRELOAD", None)
    return env


def command(argv, logfile, *, cwd=ROOT, env=None, timeout=None):
    # Keep the command, exit status and wall time beside the combined stdout/stderr log.
    logfile = Path(logfile)
    logfile.parent.mkdir(parents=True, exist_ok=True)
    archive(logfile)
    metadata = logfile.with_suffix(logfile.suffix + ".command.json")
    archive(metadata)
    print(f"[{stamp()}] {shlex.join(map(str, argv))}", flush=True)
    info = dict(command=list(map(str, argv)), cwd=str(cwd), timeout_s=timeout, started_utc=stamp())
    start = time.monotonic()
    try:
        with logfile.open("w") as log:
            result = subprocess.run(list(map(str, argv)), cwd=cwd, env=env,
                                    stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        info["exit_code"] = result.returncode
    except Exception as exc:
        info["error"] = str(exc)
        raise
    finally:
        info.update(finished_utc=stamp(), elapsed_s=time.monotonic()-start)
        save_json(metadata, info)
    if result.returncode:
        raise RuntimeError(f"exit {result.returncode}; see {logfile}")


def inventory(args):
    # Capture the checkout, local edits, toolchain and package versions used for this run.
    out = args.output
    source = out / "source"
    source.mkdir(parents=True, exist_ok=True)
    versions = {}
    for name in ("numpy", "scipy", "pandas", "sklearn", "xgboost", "pyarrow", "yaml", "google.protobuf"):
        obj = __import__(name, fromlist=["__version__"])
        versions[name] = getattr(obj, "__version__", "unknown")
    info = dict(created_utc=stamp(), repository=str(ROOT),
                head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                python=sys.version, platform=platform.platform(), machine=platform.machine(),
                cpu_count=os.cpu_count(), packages=versions)
    for argv, name in [(["git", "status", "--short"], "initial-status.txt"),
                       (["git", "diff", "HEAD", "--binary"], "initial-tracked.patch"),
                       (["lscpu"], "lscpu.txt"), (["c++", "--version"], "compiler.txt"),
                       (["cmake", "--version"], "cmake.txt")]:
        target = source / name
        if not target.exists():
            target.write_bytes(subprocess.check_output(argv, cwd=ROOT))
    files = sorted(p for folder in ("src/gpu-cluster", "scratch", "scripts", "doc/paper/experiments")
                   for p in (ROOT / folder).rglob("*")
                   if p.is_file() and p.suffix in (".cc", ".h", ".py", ".sh") and "__pycache__" not in p.parts)
    info["source_files"] = {str(p.relative_to(ROOT)): sha(p) for p in files}
    # Keep the initial inventory available for comparison after a resumed run.
    if (source / "environment.json").exists():
        save_json(source / "environment-current.json", info)
    else:
        save_json(source / "environment.json", info)
    print(f"Inventoried {len(files)} source files at revision {info['head']}")


def build(args):
    # Serialize concurrent builds that share an output directory.
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".native-build.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build_programs(args)


def build_programs(args):
    # Build the packet simulator, including its microbenchmark subcommands.
    out = args.output
    cmake = out / "cmake"
    # Configuring ns-3 can rewrite its lock file in the source checkout.
    lock = ROOT / ".lock-ns3_linux_build"
    original = lock.read_bytes() if lock.exists() else None
    try:
        command(["cmake", "-S", ROOT, "-B", cmake,
                 f"-DNS3_OUTPUT_DIRECTORY={out / 'build'}",
                 "-DNS3_ENABLED_MODULES=core;network;point-to-point;gpu-cluster",
                 "-DCMAKE_BUILD_TYPE=Release", "-DNS3_TESTS=OFF", "-DNS3_EXAMPLES=OFF",
                 "-DNS3_ASSERT=ON", "-DNS3_SANITIZE=OFF", "-DNS3_CCACHE=OFF",
                 "-DNS3_WARNINGS_AS_ERRORS=OFF"], out / "logs/configure.log", env=environment(out))
        command(["cmake", "--build", cmake, "--parallel", args.workers, "--target",
                 "scratch_gpu-cluster-sim"],
                out / "logs/build.log", env=environment(out))
    finally:
        if original is None:
            lock.unlink(missing_ok=True)
        else:
            lock.write_bytes(original)
    exe = next((out / "build/scratch").glob("ns3.47-gpu-cluster-sim*"))
    save_json(out / "binaries.json", {"gpu-cluster-sim": {"path": str(exe), "sha256": sha(exe)}})


def binary(args, name="gpu-cluster-sim"):
    # Each stage can use the shared build or an explicitly supplied binary manifest.
    return json.loads((args.binaries or args.output / "binaries.json").read_text())[name]["path"]


def parse_result(text):
    # The simulator emits one key=value line per metric among its diagnostic messages.
    fields = {}
    for line in text.splitlines():
        match = re.fullmatch(r"([A-Za-z][A-Za-z0-9_]*)=(.*)", line.strip())
        if match:
            fields[match[1]] = match[2].strip()
    return fields


def run_jobs(args, stage, jobs, result_reader=None):
    """Keep every command, exit status and full raw log, including failures."""
    dest = args.output / stage
    dest.mkdir(parents=True, exist_ok=True)
    save_json(dest / "commands.json", jobs)
    env = environment(args.output)
    executable_hashes = {exe: sha(exe) for exe in {job["command"][0] for job in jobs}}
    libraries = native_fingerprint(args)
    save_json(dest / "executable-provenance.json", dict(executables=executable_hashes, shared_libraries=libraries))
    def run(job):
        cid = job["config_id"]
        log = dest / "raw" / f"{cid}.log"
        record = dest / "records" / f"{cid}.json"
        # Resume requires the same job specification, executable and shared libraries,
        # plus the raw log from the successful attempt.
        signature = hashlib.sha256(json.dumps([job, executable_hashes[job["command"][0]], libraries], sort_keys=True).encode()).hexdigest()
        if args.resume and record.exists():
            cached = json.loads(record.read_text())
            if (cached.get("command_sha256") == signature and cached.get("exit_code") == 0
                    and cached.get("status") == "complete" and log.exists()):
                return cached
        log.parent.mkdir(parents=True, exist_ok=True)
        archive(log)
        archive(record)
        t0 = time.monotonic()
        rec = dict(config_id=cid, started_utc=stamp(), command=job["command"],
                   command_sha256=signature, timeout_s=job.get("timeout", args.timeout))
        try:
            with log.open("w") as stream:
                proc = subprocess.run(job["command"], cwd=job.get("cwd", str(ROOT)), env=env,
                                      stdout=stream, stderr=subprocess.STDOUT, timeout=rec["timeout_s"])
            rec.update(parse_result(log.read_text(errors="replace")), exit_code=proc.returncode)
            # Some simulators, including ns-3-UB, write measurements to separate case files.
            if result_reader is not None:
                rec.update(result_reader(job))
            if proc.returncode:
                rec["status"] = "process_error"
            else:
                rec.setdefault("status", "no_result")
        except subprocess.TimeoutExpired:
            rec.update(status="timeout", exit_code=None)
        except OSError as exc:
            rec.update(status="launch_error", exit_code=None, error=str(exc))
        # elapsed_s measures host wall time. simTimeUs, when present, is simulated latency.
        rec.update(elapsed_s=time.monotonic() - t0, log=str(log.relative_to(args.output)))
        save_json(record, rec)
        return rec
    rows = []
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run, job): job["config_id"] for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            rows.append(future.result())
            if len(rows) % 30 == 0 or len(rows) == len(jobs):
                print(f"{stage}: {len(rows)}/{len(jobs)} ({time.monotonic()-start:.1f}s)", flush=True)
    # Parallel jobs finish in arbitrary order. Give the exported table a stable row order.
    rows.sort(key=lambda row: row["config_id"])
    save_csv(dest / "runs.csv", [{k: v for k, v in r.items() if k != "command"} for r in rows])
    counts = {status: sum(r.get("status") == status for r in rows) for status in sorted({r.get("status") for r in rows})}
    save_json(dest / "execution.json", dict(finished_utc=stamp(), elapsed_s=time.monotonic()-start,
                                            total=len(jobs), statuses=counts, workers=args.workers,
                                            default_timeout_s=args.timeout))
    print(stage, counts, flush=True)
    return rows


def csv_jobs(args, path):
    # Keep the recorded arguments and substitute the executable from the selected build.
    with Path(path).open() as stream:
        return [dict(config_id=r["config_id"], command=[binary(args), *shlex.split(r["command"])[1:]])
                for r in csv.DictReader(stream)]


def mechanisms(args):
    from packet_parameters import JOINT_RETRY_CREDIT
    dest = args.output / "mechanisms"
    dest.mkdir(parents=True, exist_ok=True)
    command([binary(args), "validate-mechanisms"], dest / "mechanism_validation_raw.csv",
            env=environment(args.output), timeout=args.timeout)
    command([binary(args), "validate-joint-mechanisms", *JOINT_RETRY_CREDIT], dest / "joint_mechanism_microbench.csv",
            env=environment(args.output), timeout=args.timeout)
    obj = module(EXP / "exp2_fabric_state/scripts/run_mechanism_validation.py")
    obj.RAW_PATH = dest / "mechanism_validation_raw.csv"
    obj.RESULT_PATH = dest / "mechanism_validation_results.csv"
    obj.SUMMARY_PATH = dest / "mechanism_validation_summary.csv"
    rows = obj.annotate()
    obj.write_summary(rows)
    joint = module(EXP / "exp2_fabric_state/scripts/analyze_joint_final.py")
    joint.SRC = dest / "joint_mechanism_microbench.csv"
    joint.OUT_CSV = dest / "joint_validation.csv"
    save_json(dest / "joint-mape.json", joint.main())
    obj.verify(rows)


def astra_baselines(args):
    # Run the three external ASTRA-sim backends for Figure 9. HTSim uses its
    # own batch because its UB endpoint delay differs from the other backends.
    dest = args.output / "baselines/astra"
    external = ROOT / "external/astra-sim"
    dest.mkdir(parents=True, exist_ok=True)
    save_json(dest / "source.json", dict(
        head=subprocess.check_output(["git", "-C", external, "rev-parse", "HEAD"], text=True).strip(),
        binaries={str(p.relative_to(ROOT)): sha(p) for p in (
            external / "build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware",
            external / "build/astra_htsim/build/bin/AstraSim_HTSim",
            external / "extern/network_backend/ns-3/build/scratch/ns3.42-AstraSimNetwork-default")}))
    tasks = []
    for group, backends, delay in (("analytical-ns3", "analytical,ns3", 10), ("htsim", "htsim", 142)):
        argv = [sys.executable, EXP / "exp1_protocolmodel/scripts/run_exp1_7_astra_matrix.py",
                "--out-dir", dest / group, "--backends", backends, "--endpoint-delay-ub", delay,
                "--workers", args.workers, "--timeout", args.timeout]
        tasks.append((argv, dest / f"{group}.log"))
    save_json(dest / "commands.json", [[str(v) for v in job[0]] for job in tasks])
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        pending = [executor.submit(command, argv, log, env=environment(args.output)) for argv, log in tasks]
        for result in concurrent.futures.as_completed(pending):
            result.result()
    rows = []
    for group, _, _ in (("analytical-ns3", "", 0), ("htsim", "", 0)):
        rows.extend(csv.DictReader((dest / group / "astra_sim_fidelity_matrix.csv").open()))
    save_csv(dest / "matrix.csv", rows)
    inputs = [dest / group / "astra_sim_fidelity_matrix.csv" for group in ("analytical-ns3", "htsim")]
    save_json(dest / "assembly.json", dict(total=len(rows),
        complete=sum(row.get("status") in ("complete", "ok") for row in rows),
        origins=[dict(path=str(path.resolve()), sha256=sha(path)) for path in inputs],
        scope="Latencies measured by the three ASTRA-sim backends."))


def astra_calibration(args):
    # The extra analytical run at 1,010 ns gives a second latency measurement
    # for fitting one endpoint delay per backend and platform.
    dest = args.output / "baselines/astra"
    rows = []
    for group in ("analytical-ns3", "htsim"):
        rows.extend(csv.DictReader((dest / group / "astra_sim_fidelity_matrix.csv").open()))
    save_csv(dest / "matrix.csv", rows)
    command([sys.executable, EXP / "exp1_protocolmodel/scripts/run_exp1_7_astra_matrix.py",
             "--out-dir", dest / "endpoint1010", "--backends", "analytical",
             "--endpoint-delay-h200", 1010, "--endpoint-delay-c500", 1010,
             "--endpoint-delay-nvl72", 1010, "--endpoint-delay-ub", 1010,
             "--workers", args.workers, "--timeout", args.timeout],
            dest / "endpoint1010.log", env=environment(args.output))
    command([sys.executable, EXP / "exp1_protocolmodel/scripts/calibrate_exp1_7_astra_endpoints.py",
             "--raw", dest / "matrix.csv", "--perturbed", dest / "endpoint1010/astra_sim_fidelity_matrix.csv",
             "--output", dest / "calibrated.csv", "--summary", dest / "calibration-summary.json"],
            dest / "calibration.log", env=environment(args.output))


def fidelity_summary(args):
    # Figure 9 compares ProtoBridge and the calibrated ASTRA backends across four platforms.
    import statistics
    dest = args.output
    c500 = list(csv.DictReader((dest / "platforms/c500/details.csv").open()))
    groups = {}
    for row in c500:
        if row["status"] != "complete":
            raise RuntimeError("C500 fidelity summary requires a complete size sweep")
        groups.setdefault(f"{row['collective']}-{row['num_gpus']}gpu",[]).append(float(row["error_pct"]))
    save_csv(dest / "platforms/c500/summary.csv",[dict(config=k,avg_mape=statistics.mean(v)) for k,v in groups.items()])
    nvl = json.loads((dest / "platforms/nvl72/summary.json").read_text())
    save_csv(dest / "platforms/nvl72/summary.csv",[dict(config="coreweave-allreduce",avg_mape=nvl["mape_pct"])])
    # Pair the two UB simulations by collective and byte count. Use the latency
    # from this ns-3-UB run as the reference for the final comparison.
    with (dest / "ub/reference/details.csv").open() as stream:
        ub_refs = {(r["collective"], r["data_size_bytes"]): r for r in csv.DictReader(stream)}
    with (dest / "ub/simulator/details.csv").open() as stream:
        ub_runs = list(csv.DictReader(stream))
    if len(ub_refs) != 67 or len(ub_runs) != 67:
        raise ValueError("Figure 9 requires 67 paired UB simulator and reference runs")
    for row in ub_runs:
        reference = ub_refs[(row["collective"], row["data_size_bytes"])]
        if row["status"] != "complete" or reference["status"] != "complete":
            raise ValueError(f"Unfinished UB pair: {row['collective']} {row['data_size_bytes']}")
        row["real_time_us"] = float(reference["reference_us"])
        row["error_pct"] = 100 * abs(float(row["sim_time_us"]) / row["real_time_us"] - 1)
    save_csv(dest / "ub/paired-latencies.csv", ub_runs)
    command([sys.executable, EXP / "exp1_protocolmodel/scripts/prepare_exp1_7_four_backend_fidelity.py",
        "--matrix", dest / "baselines/astra/calibrated.csv",
        "--h200-summary", dest / "h200/summary.csv", "--c500-summary",dest / "platforms/c500/summary.csv",
        "--ub-details",dest / "ub/paired-latencies.csv", "--nvl72-summary",dest / "platforms/nvl72/summary.csv",
        "--summary-output",dest / "figures/fidelity-summary.json"],
        dest / "logs/fidelity-summary.log",env=environment(dest))


def captured_argv(obj, function, *params):
    """Obtain the author's command without running it or changing its arguments."""
    original = obj.subprocess
    captured = []
    def capture(argv, **kwargs):
        captured.append(list(map(str, argv)))
        # The command builder expects parseable stdout. run_jobs executes the captured argv later.
        return types.SimpleNamespace(stdout="simTimeNs=0\n", returncode=0)
    obj.subprocess = types.SimpleNamespace(run=capture, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT)
    try:
        function(*params)
    finally:
        obj.subprocess = original
    assert len(captured) == 1
    return captured[0]


def platform_calibration(args):
    """Run every calibration probe; reject incomplete trials before fitting."""
    dest = args.output / "platforms"
    obj = module(EXP / "exp1_protocolmodel/scripts/run_c500_calibration.py")
    reference = obj.read_reference(obj.DEFAULT_REFERENCE)
    jobs = []
    # C500 probes vary wire efficiency and startup delay separately so both can be fitted.
    profiles = (("base", 1.0, 0), ("half", .5, 0), ("startup", 1.0, 1000))
    for row in reference:
        for profile, efficiency, startup in profiles:
            cid = f"n{row['num_gpus']}-{row['collective']}-s{row['data_size_bytes']}-{profile}"
            jobs.append(dict(config_id=cid, command=captured_argv(obj, obj.run_command, Path(binary(args)),
                row["num_gpus"], row["collective"], row["data_size_bytes"], efficiency, startup)))
    base_rows = run_jobs(args, "platforms/c500/probes", jobs)
    lookup = {r["config_id"]: r for r in base_rows}
    parameters, final_jobs, coverage = {}, [], []
    for ngpu in (4, 8):
        for coll in sorted(set(obj.COLLECTIVES.values())):
            group = [r for r in reference if r["num_gpus"] == ngpu and r["collective"] == coll]
            probes = {profile: [lookup[f"n{ngpu}-{coll}-s{r['data_size_bytes']}-{profile}"] for r in group]
                      for profile, _, _ in profiles}
            valid = all(r.get("status") == "complete" for rows in probes.values() for r in rows)
            coverage.append(dict(config=f"{coll}-{ngpu}gpu", probes_complete=valid,
                                 complete=sum(r.get("status") == "complete" for rows in probes.values() for r in rows), expected=66))
            if not valid:
                continue
            # Fit one parameter pair per collective and GPU count, then rerun its payload sizes.
            maps = [{r["data_size_bytes"]: int(float(q["simTimeNs"])) for r, q in zip(group, probes[p])}
                    for p, _, _ in profiles]
            fit = obj.fit_collective(group, *maps)
            parameters[f"{coll}-{ngpu}gpu"] = fit
            for row in group:
                final_jobs.append(dict(config_id=f"n{ngpu}-{coll}-s{row['data_size_bytes']}",
                    command=captured_argv(obj, obj.run_command, Path(binary(args)), ngpu, coll,
                                          row["data_size_bytes"], fit["wire_efficiency"], fit["startup_ns"])))
    save_json(dest / "c500/parameters.json", parameters)
    save_csv(dest / "c500/coverage.csv", coverage)
    finals = run_jobs(args, "platforms/c500/final", final_jobs)
    final_map = {r["config_id"]: r for r in finals}
    details = []
    for row in reference:
        result = final_map.get(f"n{row['num_gpus']}-{row['collective']}-s{row['data_size_bytes']}", {})
        value = float(result["simTimeNs"]) / 1000 if result.get("status") == "complete" else None
        details.append(dict(row, status=result.get("status", "unfitted_failed_probes"), sim_time_us=value,
                            error_pct=abs(value / row["reference_latency_us"] - 1) * 100 if value else None))
    save_csv(dest / "c500/details.csv", details)
    # For NVL72 the five CoreWeave hardware measurements serve as both the
    # calibration targets and the reference points for the reported error.
    nv = module(EXP / "exp1_protocolmodel/scripts/run_nvl72_calibration.py")
    commit = nv.verify_source()
    refs = nv.read_csv(nv.DEFAULT_REFERENCE)
    jobs = [dict(config_id=f"s{r['data_size_bytes']}", command=captured_argv(nv, nv.run_command,
                  Path(binary(args)), int(r["data_size_bytes"]), 1.0, 0)) for r in refs]
    probes = run_jobs(args, "platforms/nvl72/probes", jobs)
    good = {int(r["config_id"][1:]): int(float(r["simTimeNs"])) for r in probes if r.get("status") == "complete"}
    save_json(dest / "nvl72/source.json", dict(commit=commit, reference_sha256=sha(nv.DEFAULT_REFERENCE)))
    if len(good) != len(refs):
        save_json(dest / "nvl72/summary.json", dict(status="failed_probes", complete=len(good), expected=len(refs)))
        return
    startup, efficiency = nv.fit_parameters(refs, good)
    jobs = [dict(config_id=f"s{r['data_size_bytes']}", command=captured_argv(nv, nv.run_command,
                  Path(binary(args)), int(r["data_size_bytes"]), efficiency, startup)) for r in refs]
    finals = {int(r["config_id"][1:]): r for r in run_jobs(args, "platforms/nvl72/final", jobs)}
    details = []
    for row in refs:
        result = finals[int(row["data_size_bytes"])]
        value = float(result["simTimeNs"]) / 1000 if result.get("status") == "complete" else None
        details.append(dict(row, status=result.get("status"), sim_time_us=value,
                            error_pct=abs(value / float(row["reference_latency_us"]) - 1) * 100 if value else None))
    save_csv(dest / "nvl72/details.csv", details)
    errors = [r["error_pct"] for r in details if r["status"] == "complete"]
    save_json(dest / "nvl72/summary.json", dict(startup_ns=startup, efficiency=efficiency,
        complete=len(errors), total=len(refs), fit_split="calibration on all five sizes",
        mape_pct=sum(errors) / len(errors) if len(errors) == len(refs) else None))


def mechanism_formulas(args):
    # Each configuration has five seeded commands. Drop the repeat suffix to
    # average their simulated latencies and leave failed groups visible in the summary.
    source = EXP / "exp3_surrogate/commands/mechanism_formula_commands.csv"
    rows = run_jobs(args, "mechanism-formulas", csv_jobs(args, source))
    groups = {}
    for row in rows:
        cid = re.sub(r"_r\d+$", "", row["config_id"])
        groups.setdefault(cid, []).append(row)
    save_csv(args.output / "mechanism-formulas/summary.csv", [dict(config_id=cid,
        complete=sum(r.get("status") == "complete" for r in group), expected=5,
        mean_us=sum(float(r["simTimeUs"]) for r in group if r.get("status") == "complete") / 5
            if all(r.get("status") == "complete" for r in group) else None)
        for cid, group in sorted(groups.items())])


def contention(args):
    command([binary(args), "validate-contention"], args.output / "mechanisms/contention.csv",
            env=environment(args.output), timeout=args.timeout)
    # Figure 6 compares the formulas with single-mechanism microbenchmarks,
    # operation-level simulations and the contention trials just measured.
    obj = module(EXP / "exp3_surrogate/scripts/analyze_mechanism_formulas.py")
    obj.MECHANISM_RESULTS = args.output / "mechanisms/mechanism_validation_results.csv"
    obj.OPERATION_RESULTS = args.output / "mechanism-formulas/runs.csv"
    obj.CONTENTION_RESULTS = args.output / "mechanisms/contention.csv"
    obj.VALIDATION_CSV = args.output / "mechanisms/formula-validation.csv"
    obj.ABLATION_CSV = args.output / "mechanisms/formula-ablation.csv"
    supported = (obj.credit_rows(obj.load_microbenchmarks())
                 + obj.fec_rows(obj.load_microbenchmarks())
                 + obj.contention_rows(obj.load_contention_runs()))
    save_csv(args.output / "mechanisms/formula-supported-panels.csv", supported)
    save_csv(args.output / "mechanisms/formula-supported-summary.csv", [dict(mechanism=name,
        mape_pct=obj.mape([r["observed"] for r in supported if r["mechanism"]==name],
                           [r["formula"] for r in supported if r["mechanism"]==name]))
        for name in sorted({r["mechanism"] for r in supported})])
    # Use the restored parent theory's explicit FEC/retry parameters.
    obj.main()


def protocol_sweep(args):
    # The experiment CSV specifies the protocol, message size and seed for each packet run.
    run_jobs(args, "protocol-sweep", csv_jobs(args, EXP / "exp1_protocolmodel/commands/exp1_1_commands.csv"))


def runtime_scaling(args):
    # Hold the 256 MiB AllReduce workload fixed while varying GPU count and random seed.
    jobs = []
    for ngpu in (8, 16, 32, 64, 128):
        for seed in (1, 2, 3):
            jobs.append(dict(config_id=f"ring-n{ngpu}-s268435456-r{seed}", command=[binary(args),
                "--topology=switched", "--algorithm=ring", "--collective=allreduce", f"--numGpus={ngpu}",
                "--dataSize=268435456", "--bandwidth=850", "--latency=400", "--linksPerGpu=18", "--numLanes=18",
                "--linkDataRate=80", "--forceProtocol=3", "--sprayChunkSize=32768", "--bulkChunkSize=32768",
                "--vcCredits=512", "--fecEnabled=0", "--llrEnabled=0", "--ber=0", f"--RngRun={seed}"]))
    previous = args.workers
    args.workers = 1  # A runtime claim requires serial execution.
    try:
        run_jobs(args, "runtime-scaling", jobs)
    finally:
        args.workers = previous


def simai(args):
    # Figure 13 feeds the same AllReduce payload to the serving surrogate and SimAI.
    import numpy as np
    from serving.prefill_bulk_model import load_profile, predict_collective_us
    from serving.topo_grammar import enumerate_128gpu_specs
    from serving.case1_model import Case1Spec
    dest = args.output / "simai"
    (dest / "workloads").mkdir(parents=True, exist_ok=True)
    (dest / "results").mkdir(parents=True, exist_ok=True)
    ratios = Path("astra-sim-alibabacloud/inputs/ratio")
    shutil.copytree(args.simai_root / ratios, dest / ratios, dirs_exist_ok=True)
    exe = args.simai_root / "bin/SimAI_analytical"
    save_json(dest / "source.json", dict(binary=str(exe), sha256=sha(exe),
              head=subprocess.check_output(["git", "-c", f"safe.directory={args.simai_root}",
                                            "-C", args.simai_root, "rev-parse", "HEAD"], text=True).strip()))
    profile = load_profile()
    specs = {s.spec_id: Case1Spec(s) for s in enumerate_128gpu_specs()}
    bases = {tp: specs["topo002"].rebuild_at(tp) for tp in (8, 16, 32)}
    raw, rows, commands = [], [], []
    latencies = {}
    # The first three repeats supply SimAI latencies. The next ten supply wall times.
    for repeat in range(13):
        for tp in (8, 16, 32):
            for batch in (1, 8, 32, 64):
                for phase, tokens in (("prefill", 8192), ("decode", 1)):
                    # One collective transfers four bytes per hidden element for all tokens in the batch.
                    nbytes = 4 * batch * tokens * 7168
                    workload = dest / f"workloads/{phase}-tp{tp}-b{batch}.txt"
                    workload.write_text(f"HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: {tp} "
                        "ep: 1 pp: 1 vpp: 61 ga: 1 all_gpus: 128 checkpoints: 0 checkpoint_initiates: 0 pp_comm 0\n1\n"
                        f"layer0 -1 1 ALLREDUCE {nbytes} 1 NONE 0 1 NONE 0 100\n")
                    tag = f"ae-r{repeat}-{phase}-tp{tp}-b{batch}-"
                    argv = [str(exe), "-w", str(workload), "-g", "128", "-g_p_s", str(tp),
                            "-r", tag, "-nv", "94", "-nic", "50", "-n_p_s", "1", "-g_type", "H100"]
                    commands.append(dict(command=argv, cwd=str(dest)))
                    # Time the surrogate call in process. SimAI's timer includes CLI startup and file output.
                    start = time.perf_counter_ns()
                    prediction = predict_collective_us(bases[tp], nbytes, tp, profile, "allreduce")
                    surr_wall = time.perf_counter_ns() - start
                    with (dest / f"results/{tag}stdout.log").open("w") as log:
                        start = time.perf_counter_ns()
                        proc = subprocess.run(argv, cwd=dest, env=environment(args.output),
                                              stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
                        simai_wall = time.perf_counter_ns() - start
                    if proc.returncode:
                        raise RuntimeError(f"SimAI exited {proc.returncode}; {tag}")
                    with (dest / f"results/{tag}EndToEnd.csv").open() as stream:
                        report = list(csv.reader(stream))
                    latency = float(report[3][8])
                    key = (tp, batch, phase)
                    latencies.setdefault(key, []).append(latency)
                    raw.append(dict(repeat=repeat, phase=phase, tp=tp, batch=batch, bytes=nbytes,
                                    surrogate_us=prediction, simai_us=latency,
                                    surrogate_wall_ns=surr_wall, simai_wall_ns=simai_wall,
                                    timing_trial=repeat >= 3))
    save_json(dest / "commands.json", commands)
    save_csv(dest / "raw.csv", raw)
    for tp in (8, 16, 32):
        for batch in (1, 8, 32, 64):
            observed = {phase: next(r["surrogate_us"] for r in raw if r["tp"] == tp and r["batch"] == batch and r["phase"] == phase)
                        for phase in ("prefill", "decode")}
            actual = {phase: float(np.mean(latencies[tp, batch, phase][:3])) for phase in ("prefill", "decode")}
            # Both models use the same noncommunication times in microseconds. Add one
            # collective per layer during prefill and per layer per token during decode.
            non_pf = 2 * 8192 * batch * 671e9 / (16 * 989e12 * .25) * 1e6
            non_dc = (671e9 / 16 / 3350e9 * 1e6 * 1023) * batch / 8
            def serving(op):
                pf = non_pf + op["prefill"] * 61
                dc = non_dc + op["decode"] * 61 * 1023
                return dict(ttft_s=pf / 1e6, tpot_ms=dc / 1023 / 1e3,
                            tgs=(128 // tp) * batch * (8192 + 1024) / (128 * (pf + dc) / 1e6))
            ours, baseline = serving(observed), serving(actual)
            row = dict(tp=tp, batch=batch)
            for name in ("ttft_s", "tpot_ms", "tgs"):
                row[f"surrogate_{name}"] = ours[name]
                row[f"simai_{name}"] = baseline[name]
                row[f"ape_{name}_pct"] = abs(ours[name] / baseline[name] - 1) * 100
            rows.append(row)
    measured = [r for r in raw if r["timing_trial"]]
    # Batch size 1 contributes to the timing study. The paper's serving comparison starts at 8.
    paper_rows = [r for r in rows if r["batch"] in (8, 32, 64)]
    save_csv(dest / "e2e.csv", paper_rows)
    summary = dict(repeats_for_latency=3, repeats_for_timing=10,
                   timed_operations_per_model=len(measured),
                   timing_scope="SimAI public CLI wall time versus in-process surrogate; includes process startup and CSV output",
                   surrogate_median_us=float(np.median([r["surrogate_wall_ns"] for r in measured])) / 1e3,
                   simai_median_ms=float(np.median([r["simai_wall_ns"] for r in measured])) / 1e6)
    summary["paper_mape_pct"] = {name: float(np.mean([r[f"ape_{name}_pct"] for r in paper_rows]))
                                  for name in ("ttft_s", "tpot_ms", "tgs")}
    save_json(dest / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def packet_output(args, stage):
    # Keep each packet result directory tied to the executable and libraries that produced it.
    dest = args.output / stage
    fingerprint = dict(binary=binary(args), binary_sha256=sha(binary(args)),
                       shared_libraries=native_fingerprint(args))
    record = dest / "native-provenance.json"
    if dest.exists():
        if args.resume and record.is_file() and json.loads(record.read_text()) == fingerprint:
            return
        # Keep the previous measurements, then rerun with the selected model.
        archive(dest)
    save_json(record, fingerprint)


def cpo_operations(args):
    """Measure the 27 operations recorded for Figure 17."""
    import pandas as pd
    from packet_parameters import OPTICAL_OPERATIONS
    if args.binaries is None and not (args.output / "binaries.json").is_file():
        build(args)
    packet_output(args, "cpo/operations")
    # Use the recorded operator table first for the command arguments and later
    # to check the latency and packet counters returned by the Figure 17 binary.
    source = ROOT / "configs/results/case2_cpo_operation_validation/raw_runs.csv"
    fixtures = list(csv.DictReader(source.open()))
    jobs = []
    for row in fixtures:
        argv = ast.literal_eval(row["command"])
        jobs.append(dict(config_id=row["run_id"],command=[binary(args), *argv[1:], *OPTICAL_OPERATIONS]))
    # Reuse matching per-seed records even when regenerating the operation summary.
    previous = args.resume
    args.resume = True
    try:
        runs = run_jobs(args, "cpo/paper-operations", jobs)
    finally:
        args.resume = previous
    tasks, raw = {}, []
    metadata = {row["run_id"]:row for row in fixtures}
    # Check every seed's latency and packet counters before aggregating by operation and link profile.
    counters = ("simTimeNs", "endpointTxPackets", "switchTxPackets", "retransmittedPackets", "permanentLosses")
    if len(runs) != 810 or len(metadata) != 810:
        raise ValueError("Figure 17 requires a complete set of native runs and operation metadata")
    for row in runs:
        original = metadata[row["config_id"]]
        if (row.get("status") != "complete" or row.get("exit_code") != 0
                or any(int(row[key]) != int(original[key]) for key in counters)):
            raise ValueError(f"Figure 17 measurement mismatch for {row['config_id']}")
        profile = original["profile"]
        match = re.search(r"_(\d+)x(\d+)g$", profile)
        task = {key:original[key] for key in ("task_id","model","component","profile","collective","source_spec_id")}
        task.update(participants=int(original["participants"]),size_bytes=int(original["size_bytes"]),
                    family={"mesh":"mesh2d"}.get(original["topology"],original["topology"]),
                    media_policy="oe_original" if profile.startswith("oe_") else "cpo_full_optical",
                    channels=int(match[1]),serdes_gbps=int(match[2]))
        tasks[task["task_id"]] = task
        raw.append(dict(run_id=row["config_id"],task_id=task["task_id"],
            status="ok" if row.get("status")=="complete" else row.get("status"),
            sim_time_us=float(row["simTimeNs"])/1000 if row.get("status")=="complete" else None,
            retransmittedPackets=int(row.get("retransmittedPackets",0)),wall_seconds=row["elapsed_s"]))
    from cpo_operations import summarize_operations
    dest = args.output / "cpo/operations"
    task_frame, raw_frame = pd.DataFrame(tasks.values()), pd.DataFrame(raw)
    summary = summarize_operations(task_frame, raw_frame)
    task_frame.to_csv(dest / "tasks.csv",index=False)
    raw_frame.to_csv(dest / "raw_runs.csv",index=False)
    summary.to_csv(dest / "operation_summary.csv",index=False)
    save_json(dest / "summary.json",dict(operations=27,runs=len(raw),complete_runs=sum(r["status"]=="ok" for r in raw),
        profiles=10,seeds=[1,2,3],configuration_source=str(source.relative_to(ROOT)),
        source_sha256=sha(source),selection="Fixed Figure 17 operations, measured against the original per-run counters",
        matching_reference_latency_and_counters=len(runs), executable_sha256=sha(binary(args))))


def ub_calibration_rows():
    # Both UB simulators use the collective and payload sizes from the archived ns-3-UB sweep.
    obj = module(ROOT / "src/gpu-cluster/tools/huawei_ub_collective_calibration.py")
    defaults = obj.hardware_defaults(obj.load_hardware(ROOT, "huawei-ub"))
    source = ROOT / "src/gpu-cluster/configs/results/ns3-ub-collective-reference/ns3_ub_collective_latency.csv"
    rows = []
    with source.open() as stream:
        for row in csv.DictReader(stream):
            if row["status"] != "complete" or int(row["completed_tasks"]) != int(row["task_count"]):
                raise ValueError(f"Incomplete UB reference for {row['collective']} at {row['data_size_bytes']} bytes")
            # The released 8x8 AllToAll commands use a 350 ns startup.
            startup = 350 if row["collective"] == "alltoall" else defaults["startup_ns"]
            rows.append(dict(defaults, collective=row["collective"], data_size_bytes=row["data_size_bytes"],
                             startup_ns=startup, real_time_us=format(float(row["latency_us"]), ".12g")))
    return rows


def ub_simulator(args):
    # Run the ProtoBridge side of Figure 9 and compare it with the bundled UB reference.
    import numpy as np
    obj = module(ROOT / "src/gpu-cluster/tools/huawei_ub_collective_calibration.py")
    defaults = obj.hardware_defaults(obj.load_hardware(ROOT, "huawei-ub"))
    original = ub_calibration_rows()
    jobs = []
    for row in original:
        cmd = obj.build_program(defaults, row["collective"], int(row["data_size_bytes"]), row["topology"],
            row["algorithm"], int(row["bandwidth_gbps"]), int(row["latency_ns"]), int(row["startup_ns"]),
            int(row["per_step_ns"]), 8, 8, 1, 0, int(row["force_protocol"]), [])
        jobs.append(dict(config_id=f"{row['collective']}-{row['data_size_bytes']}",
                         command=[binary(args), *shlex.split(cmd)[1:]]))
    runs = run_jobs(args, "ub/simulator", jobs)
    lookup = {r["config_id"]: r for r in runs}
    details = []
    for row in original:
        result = lookup[f"{row['collective']}-{row['data_size_bytes']}"]
        value = float(result["simTimeUs"]) if result.get("status") == "complete" else None
        reference = float(row["real_time_us"])
        details.append(dict(collective=row["collective"], data_size_bytes=int(row["data_size_bytes"]),
                            sim_time_us=value, real_time_us=reference, status=result.get("status"),
                            error_pct=abs(value / reference - 1) * 100 if value else None))
    save_csv(args.output / "ub/simulator/details.csv", details)
    summary = {}
    for coll in ("allreduce", "allgather", "reducescatter", "alltoall"):
        sub = [r for r in details if r["collective"] == coll]
        good = [r["error_pct"] for r in sub if r["status"] == "complete"]
        summary[coll] = dict(total=len(sub), complete=len(good), mape_pct=float(np.mean(good)) if len(good) == len(sub) else None)
    save_json(args.output / "ub/simulator/summary.json", summary)


def ub_reference(args):
    """Regenerate the simulator reference using the parent's authored generator."""
    obj = module(ROOT / "src/gpu-cluster/tools/ns3_ub_collective_reference.py")
    external = args.ub_root.resolve()
    exe = external / "build/src/unified-bus/examples/ns3.44-ub-quick-example-default"
    dest = args.output / "ub/reference"
    dest.mkdir(parents=True, exist_ok=True)
    save_json(dest / "source.json", dict(source=str(external), binary=str(exe), sha256=sha(exe),
        head=subprocess.check_output(["git", "-C", external, "rev-parse", "HEAD"], text=True).strip(),
        dirty=subprocess.check_output(["git", "-C", external, "status", "--short"], text=True),
        generator=str(Path(obj.__file__).relative_to(ROOT)), generator_sha256=sha(obj.__file__),
        reference_kind="simulator-to-simulator, not physical UB hardware"))
    original = ub_calibration_rows()
    jobs = []
    for row in original:
        collective, size = row["collective"], int(row["data_size_bytes"])
        cid = f"{collective}-{size}"
        case = dest / "cases" / cid
        count = obj.generate_case(case, collective, size, 8, 8, "wavefront", 448.0, 100.0,
                                  "CBFC", False, False, False, True, "URMA_WRITE", 7, "10ns")
        jobs.append(dict(config_id=cid, case_dir=str(case), expected_tasks=count,
            command=[str(exe), f"--case-path={case}", "--stop-ms=1000", "--rng-run=1"], cwd=str(external)))
    def reader(job):
        # ns-3-UB reports task completions in its case directory. Recover one collective latency.
        status, latency, complete = obj.parse_task_latency(Path(job["case_dir"]), job["expected_tasks"])
        return dict(status=status, simTimeUs=latency, completed_tasks=complete, expected_tasks=job["expected_tasks"])
    rows = run_jobs(args, "ub/reference", jobs, result_reader=reader)
    # fidelity_summary uses reference_us from this run. Keep the archived value alongside it for comparison.
    lookup = {r["config_id"]: r for r in rows}
    details = []
    for row in original:
        run = lookup[f"{row['collective']}-{row['data_size_bytes']}"]
        value = float(run["simTimeUs"]) if run.get("status") == "complete" else None
        previous = float(row["real_time_us"])
        details.append(dict(collective=row["collective"], data_size_bytes=row["data_size_bytes"],
            reference_us=value, archived_reference_us=previous, status=run["status"],
            archived_difference_pct=abs(value / previous - 1) * 100 if value else None))
    save_csv(dest / "details.csv", details)

    assembly = args.output / "ub/reference-complete"
    save_json(assembly / "assembly.json", dict(total=len(rows),
        complete=sum(row.get("status") == "complete" for row in rows),
        origins=[dict(path=str((dest / "runs.csv").resolve()), sha256=sha(dest / "runs.csv"))],
        scope="Fresh ns-3-UB reference; all sizes attempted in this stage"))


def replay_paper_commands(args):
    # Use the task manifest to select the packet workloads.
    sources = {
        "pool/paper-packet": ROOT / "configs/results/case1_frontier_ns3_validation/task_manifest.csv",
    }
    for stage, source in sources.items():
        jobs = []
        for index, row in enumerate(csv.DictReader(source.open())):
            value = row.get("command", "")
            if not value:
                raise ValueError(f"{source} has no executable command column")
            # Manifests encode commands either as argument lists or as shell-quoted strings.
            cmd = ast.literal_eval(value) if value.lstrip().startswith("[") else shlex.split(value)
            if isinstance(cmd, str):
                cmd = shlex.split(cmd)
            jobs.append(dict(config_id=str(row.get("run_id") or row.get("task_id") or index),
                             command=[binary(args), *cmd[1:]]))
        save_json(args.output / stage / "configuration-source.json", dict(path=str(source.relative_to(ROOT)), sha256=sha(source),
                  purpose="Run the packet workloads listed in the task manifest."))
        run_jobs(args, stage, jobs)


def paper_claims(args):
    # The driver builds the paper simulator, measures overall surrogate accuracy
    # and evaluates the two serving designs used for the G1 gain.
    argv = [sys.executable, ROOT / "scripts/ae/reproduce_surrogate_and_g1.py", "all",
            "--output", args.output / "headlines", "--build-dir", args.output, "--workers", args.workers]
    if args.resume:
        argv.append("--resume")
    command(argv, args.output / "logs/paper-claims.log", env=environment(args.output))


def h200_paper(args):
    # The H200 recipes specify the packet mechanisms and average seeds at each payload size.
    from paper_h200 import run
    if args.binaries is None and not (args.output / "binaries.json").is_file():
        build(args)
    run(args)


def figure14(args):
    # Prepare the serving model, evaluate the G1 pair and rerun the memory-pool design search.
    dest = args.output / "fig14"
    dest.mkdir(parents=True, exist_ok=True)
    data = ROOT / "artifacts/paper/fig14"
    driver = ROOT / "scripts/ae/reproduce_surrogate_and_g1.py"
    for step in ("prepare", "g1"):
        command([sys.executable, driver, step, "--output", args.output / "headlines"],
                args.output / f"logs/fig14-{step}.log", env=environment(args.output))
    source = json.loads((args.output / "headlines/model-source-provenance.json").read_text())["source"]
    command([sys.executable, ROOT / "scripts/ae/replay_pool_points.py",
             "--source", source, "--output", dest,
             "--workers", str(args.workers)],
            args.output / "logs/fig14-designs.log", env=environment(args.output))
    # Compare the selected designs, interactivity and throughput with the released G1 endpoints.
    with (data / "g1-selected.csv").open() as stream:
        reference = list(csv.DictReader(stream))
    with (dest / "g1-selected.csv").open() as stream:
        selected = list(csv.DictReader(stream))
    if len(selected) != 2 or len(reference) != 2:
        raise ValueError("Figure 14 requires both selected frontier points")
    for measured, published in zip(selected, reference):
        if measured["spec_id"] != published["spec_id"].split("_")[0]:
            raise ValueError("Figure 14 topology mismatch")
        for key in ("point", "strategy", "pool_tier", "pool_nodes"):
            if measured[key] != published[key]:
                raise ValueError(f"Figure 14 selection mismatch in {key}")
        for key in ("interactivity_per_s", "tgs_tok_s"):
            if not math.isclose(float(measured[key]), float(published[key]), rel_tol=1e-9):
                raise ValueError(f"Figure 14 measurement mismatch in {key}")


def per_figure_measurements(args):
    from packet_parameters import ALLREDUCE_PREDICTION, SURROGATE_FIGURES
    from serving.pool_sensitivity import evaluate_sensitivity

    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
    sys.path[:0] = [str(EXP / "exp3_surrogate/scripts"), str(EXP)]
    from aggregate_rerun import aggregate_a2a, aggregate_ar
    from paper_plot_inputs import load_configs
    from surrogate_measurements import allreduce_errors, evaluate_model_baselines, fec_latency_and_ranking

    if args.stage != "all" and args.binaries is None:
        build(args)
    exe = binary(args)
    commands = json.loads((ROOT / "configs/ae/surrogate-commands.json").read_text())
    command_ids = {row["config_id"] for row in commands}
    if len(commands) != 2640 or len(command_ids) != len(commands):
        raise ValueError("Incomplete packet command list or duplicate seed IDs")

    # Figure 7 uses a separate transport configuration and the published AllReduce seed cohort.
    reference = ROOT / "artifacts/paper"
    with (reference / "fig07/packet-runs.csv").open(newline="") as stream:
        cohort = list(csv.DictReader(stream))
    selected = {row["config_id"] for row in cohort if row["status"] == "complete"}
    if not selected or not selected <= command_ids or len({row["config_id"] for row in cohort}) != len(cohort):
        raise ValueError("Invalid Figure 7 seed cohort or missing packet command")
    jobs = [dict(config_id=row["config_id"], command=[exe, *row["argv"], *ALLREDUCE_PREDICTION])
            for row in commands if row["config_id"] in selected]
    fig7 = args.output / "fig07"
    packet_args = argparse.Namespace(**vars(args))
    packet_args.timeout = 450
    rows = run_jobs(packet_args, "fig07/packets", jobs)
    allreduce_errors(rows, selected, fig7)
    save_json(fig7 / "measurement-source.json",
              dict(mode="simulation", path="packets/runs.csv", sha256=sha(fig7 / "packets/runs.csv")))

    # Figures 11 and 12 use the same measured AllReduce and AllToAll latency means.
    packet_args.timeout = 300
    batch = "surrogate-figures/packets"
    jobs = [dict(config_id=row["config_id"], command=[exe, *row["argv"], *SURROGATE_FIGURES])
            for row in commands]
    rows = run_jobs(packet_args, batch, jobs)
    src = args.output / "surrogate-figures"
    aggregate_ar(src / "packets/runs.csv", src / "allreduce.csv")
    aggregate_a2a(src / "packets/runs.csv", src / "alltoall.csv")
    configs = load_configs(src / "allreduce.csv", src / "alltoall.csv")
    completed = sum(row["status"] == "complete" for row in rows)
    if not completed or sum(row["repeats"] for row in configs) != completed:
        raise ValueError("Aggregated measurements do not account for all completed packet simulations")
    fec_latency_and_ranking(configs, args.output / "fig11")
    evaluate_model_baselines(configs, args.output / "fig12", reference / "fig12/plotdata_panel_a.csv")
    evaluate_sensitivity(args.output / "fig16/sensitivity.csv")


def paper_report(args):
    # Compare selected measurements with the paper. A full run also exports all figure values.
    from paper_results import report
    report(args.output, include_figure_results=args.stage == "all")


def figure_results(args):
    # Read completed experiment outputs and write one row per configuration and metric.
    from paper_results import write_figure_results
    write_figure_results(args.output, args.figure)


# Ordered so that every consumer sees the measurements produced by its prerequisites.
PAPER_STAGES = {
    "inventory": inventory, "paper-claims": paper_claims, "build": build,
    "h200": h200_paper, "platform-calibration": platform_calibration, "ub-simulator": ub_simulator,
    "mechanisms": mechanisms, "mechanism-formulas": mechanism_formulas, "contention": contention,
    "protocol-sweep": protocol_sweep, "simai": simai, "figure14": figure14,
    "replay-paper-commands": replay_paper_commands, "cpo-operations": cpo_operations,
    "ub-reference": ub_reference, "astra-baselines": astra_baselines, "astra-calibration": astra_calibration,
    "fidelity-summary": fidelity_summary, "runtime-scaling": runtime_scaling,
    "per-figure-measurements": per_figure_measurements, "report": paper_report,
}
# These additional stages run only when explicitly selected.
STAGES = {**PAPER_STAGES, "figure-results": figure_results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*STAGES, "all"])
    parser.add_argument("--output", type=Path, default=ROOT / "runs/paper")
    parser.add_argument("--figure", type=int, help="Export only this figure in the figure-results stage")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--resume", action="store_true", help="Reuse matching recorded jobs")
    parser.add_argument("--simai-root", type=Path, default=os.environ.get("AE_SIMAI_ROOT") or ROOT / "external/SimAI")
    parser.add_argument("--ub-root", type=Path, default=os.environ.get("AE_UB_ROOT") or ROOT / "external/ns-3-ub-work")
    parser.add_argument("--binaries", type=Path, help="Native binary manifest for individual parent stages")
    args = parser.parse_args()
    if args.figure is not None:
        if args.stage != "figure-results":
            parser.error("--figure applies to the figure-results stage")
        from paper_results import FIGURE_TABLES
        if args.figure not in FIGURE_TABLES:
            parser.error(f"Choose a figure from {', '.join(map(str, FIGURE_TABLES))}")
    if args.workers < 1 or args.timeout <= 0:
        parser.error("workers and timeout must be positive")
    args.simai_root = args.simai_root.expanduser().resolve()
    args.ub_root = args.ub_root.expanduser().resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.binaries:
        args.binaries = args.binaries.resolve()
    os.environ.update(environment(args.output))
    # "all" runs the stages in dependency order. A single stage expects its prerequisites to be ready.
    for name in PAPER_STAGES if args.stage == "all" else [args.stage]:
        stage_args = argparse.Namespace(**vars(args))
        # Give the external baseline runs more time per job and limit their parallelism.
        if args.stage == "all" and name in {"ub-reference", "astra-baselines", "astra-calibration"}:
            stage_args.timeout = max(2400, args.timeout)
            stage_args.workers = min(8, args.workers)
        if name == "runtime-scaling":
            stage_args.workers = 1
        # This status describes the stage as a whole. For run_jobs batches, runs.csv records each outcome.
        status_name = f"{name}-fig{args.figure:02d}" if args.figure is not None else name
        status = args.output / f"status/{status_name}.json"
        start = time.monotonic()
        parameters = {k: str(v) if isinstance(v, Path) else v for k, v in vars(stage_args).items()}
        save_json(status, dict(stage=name, status="running", started_utc=stamp(), parameters=parameters))
        try:
            STAGES[name](stage_args)
        except Exception as exc:
            save_json(status, dict(stage=name, status="failed", finished_utc=stamp(), error=str(exc),
                                   elapsed_s=time.monotonic() - start, parameters=parameters))
            raise
        save_json(status, dict(stage=name, status="finished", finished_utc=stamp(),
                               elapsed_s=time.monotonic() - start, parameters=parameters))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
