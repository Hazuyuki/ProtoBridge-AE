#!/usr/bin/env python3
"""Replay the paper headline values using the archived commands and Figure 14 selection.

The estimator uses successful-seed configuration means. The G1 replay checks
the two selected points against the Figure 14 plotting data.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from itertools import combinations
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile

import reproduce as ae

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "configs/ae/historical-claims.json"
COMMANDS = ROOT / "configs/ae/historical-surrogate-commands.json"


def read(path):
    return json.loads(Path(path).read_text())


def prepare(args):
    spec = read(SPEC)
    archive = (args.source_archive or ROOT / spec["source_archive_default"]).resolve()
    archive_hash = ae.sha(archive)
    accepted_hashes = {spec["source_archive_sha256"], spec.get("original_source_archive_sha256")}
    accepted_hashes.update(spec.get("previous_public_source_sha256", []))
    if archive_hash not in accepted_hashes:
        raise RuntimeError("Historical source archive does not match the frozen SHA256")
    source = args.output / "legacy-source"
    if not source.exists():
        source.mkdir(parents=True)
        with tarfile.open(archive) as stream:
            stream.extractall(source, filter="data")
        relocations = []
        for folder in (source / "scripts", source / "doc/paper/experiments"):
            for path in folder.rglob("*.py"):
                before = path.read_text()
                after = before.replace("/share_data/zhuyu/ns-3.47", str(source))
                if before != after:
                    path.write_text(after)
                    relocations.append(dict(path=str(path.relative_to(source)),
                        original_sha256=hashlib.sha256(before.encode()).hexdigest(),
                        relocated_sha256=ae.sha(path)))
        ae.save_json(args.output / "legacy-path-relocations.json", dict(
            transformation="Repository path relocation only; equations and constants unchanged",
            files=relocations))
    else:
        provenance = args.output / "legacy-source-provenance.json"
        if not provenance.exists() or read(provenance)["sha256"] != archive_hash:
            raise RuntimeError("Existing historical source lacks matching preparation provenance")
    ae.save_json(args.output / "legacy-source-provenance.json", dict(
        archive=str(archive), sha256=archive_hash, source=str(source),
        scope="Frozen first-AE parent source; no latency tables are used as new measurements"))
    inputs = args.output / "inputs"
    inputs.mkdir(exist_ok=True)
    local_archive = inputs / "legacy-parent-source.tar.gz"
    if not local_archive.exists():
        shutil.copy2(archive, local_archive)
    if ae.sha(local_archive) != archive_hash:
        raise RuntimeError("Local historical source copy failed its checksum")
    shutil.copy2(SPEC, inputs / SPEC.name)
    shutil.copy2(COMMANDS, inputs / COMMANDS.name)


def build(args):
    path = args.output / "legacy-native/binaries.json"
    if args.resume and path.exists() and all(
            Path(v["path"]).is_file() and ae.sha(v["path"]) == v["sha256"]
            for v in read(path).values()):
        return
    ae.command([sys.executable, args.output / "legacy-source/scripts/ae/reproduce.py",
        "build", "--output", args.output / "legacy-native", "--workers", args.workers],
        args.output / "logs/legacy-build.log", env=ae.environment(args.output))


def native_args(args):
    return argparse.Namespace(output=args.output,
        binaries=args.output / "legacy-native/binaries.json", workers=args.workers,
        timeout=args.timeout, resume=args.resume)


def surrogate(args):
    config = native_args(args)
    jobs = [dict(config_id=row["config_id"], command=[ae.binary(config), *row["argv"]])
            for row in read(COMMANDS)]
    stage = args.output / "surrogate"
    libraries = ae.native_fingerprint(config)
    binary_hash = ae.sha(ae.binary(config))
    cached, pending = [], []
    for job in jobs:
        record = stage / "records" / f"{job['config_id']}.json"
        signature = hashlib.sha256(json.dumps([job, binary_hash, libraries], sort_keys=True).encode()).hexdigest()
        if args.resume and record.exists():
            row = read(record)
            if (row.get("command_sha256") == signature
                    and row.get("timeout_s") == args.timeout
                    and row.get("status") and (args.output / row["log"]).is_file()):
                # Recorded failures belong to this estimator. Reusing them does
                # not convert them into successes or omit them from coverage.
                cached.append(row)
                continue
        pending.append(job)
    if (not pending and all((stage / name).is_file() for name in ("runs.csv", "commands.json", "execution.json"))
            and read(stage / "execution.json").get("total") == len(jobs)
            and read(stage / "commands.json") == jobs):
        return
    if pending:
        config.resume = False
        fresh = ae.run_jobs(config, "surrogate", pending)
    else:
        fresh = []
    rows = sorted(cached + fresh, key=lambda row: row["config_id"])
    ae.save_json(stage / "commands.json", jobs)
    ae.save_csv(stage / "runs.csv", [{k: v for k, v in row.items() if k != "command"} for row in rows])
    now = datetime.now(timezone.utc)
    earliest = min(datetime.fromisoformat(row["started_utc"]) for row in rows)
    statuses = dict(Counter(row["status"] for row in rows))
    ae.save_json(stage / "execution.json", dict(finished_utc=now.isoformat(),
        total=len(jobs), statuses=statuses, workers=args.workers, default_timeout_s=args.timeout,
        elapsed_s=(now - earliest).total_seconds(), resumed_records=len(cached),
        newly_executed=len(fresh),
        archived_prior_stdout_attempts=len(list((stage / "raw").glob("*.attempt-*.log"))),
        scope="Wall span includes orchestration restarts. All completed and unsuccessful attempts remain explicit."))


def g1(args):
    ae.command([sys.executable, ROOT / "scripts/ae/replay_historical_g1.py",
        "--source", args.output / "legacy-source", "--output", args.output / "g1"],
        args.output / "g1/replay.log", env=ae.environment(args.output))


def three_seed_ranking(predictions):
    """Replay the original within-task ranking on fully measured configurations."""
    tasks = defaultdict(list)
    for row in predictions:
        if int(row["successful_seeds"]) == 3:
            tasks[int(row["num_gpus"]), int(row["data_size"])].append(
                (float(row["actual_us"]), float(row["surrogate_us"])))
    workloads = []
    for (gpus, size), points in sorted(tasks.items()):
        correct = pairs = predicted_ties = actual_ties = 0
        for (a, x), (b, y) in combinations(points, 2):
            if a == b:
                actual_ties += 1
            elif x == y:
                predicted_ties += 1
            else:
                pairs += 1
                correct += (a < b) == (x < y)
        workloads.append(dict(num_gpus=gpus, data_size=size, configurations=len(points),
            comparable_pairs=pairs, correct_pairs=correct, actual_ties=actual_ties,
            predicted_ties=predicted_ties))
    totals = {key: sum(group[key] for group in workloads) for key in
              ("configurations", "comparable_pairs", "correct_pairs", "actual_ties", "predicted_ties")}
    if not totals["comparable_pairs"]:
        raise ValueError("No comparable latency pairs with three complete seeds")
    totals["accuracy_pct"] = 100 * totals["correct_pairs"] / totals["comparable_pairs"]
    return workloads, totals


def analyze(args):
    source = args.output / "surrogate"
    raw = list(csv.DictReader((source / "runs.csv").open()))
    grouped = defaultdict(list)
    for row in raw:
        grouped[re.sub(r"_r\d+$", "", row["config_id"])].append(row)
    model_path = args.output / "legacy-source/doc/paper/experiments/exp3_surrogate/scripts/unified_analytic_surrogate_v2.py"
    model = ae.module(model_path, "historical_claims_surrogate")
    predictions, exclusions, coverage = [], [], []
    for cid, rows in sorted(grouped.items()):
        good = [r for r in rows if r["status"] == "complete" and r["exit_code"] == "0"
                and math.isfinite(float(r["simTimeUs"])) and float(r["simTimeUs"]) > 0]
        coverage.append(dict(config_id=cid, planned_seeds=len(rows), complete_seeds=len(good),
            included=bool(good)))
        exclusions.extend(dict(config_id=r["config_id"], reason=r["status"], log=r["log"])
            for r in rows if r not in good)
        if not good:
            continue
        match = re.fullmatch(r"e3a?_n(\d+)_(\w+)_s(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)", cid)
        if not match:
            raise ValueError(cid)
        n, algo, size, ber, fec, llr, credits = match.groups()
        n, size, fec, llr, credits = map(int, (n, size, fec, llr, credits))
        algo = {"rin": "ring", "tre": "tree", "nvl": "nvls", "cnd": "cnd"}[algo]
        key = "startupNVLSNs" if algo == "nvls" else "startupLLNs"
        startup = float(good[0][key]) / 1000
        actual = sum(float(r["simTimeUs"]) for r in good) / len(good)
        prediction = model.predict(size, n, algo, credits, ber=float(ber),
            fec=bool(fec), llr=bool(llr), startup_us=startup)
        if not math.isfinite(prediction):
            raise RuntimeError(f"Nonfinite prediction for an included configuration: {cid}")
        predictions.append(dict(config_id=cid, algorithm=algo, num_gpus=n,
            data_size=size, ber=float(ber), fec=fec, llr=llr, credits=credits,
            successful_seeds=len(good), actual_us=actual, surrogate_us=prediction,
            ape_pct=abs(prediction / actual - 1) * 100))
    mean = lambda rows: sum(r["ape_pct"] for r in rows) / len(rows)
    summary = dict(expected_mape_pct=13.4, reproduced_mape_pct=mean(predictions),
        matches_rounded_13_4=round(mean(predictions), 1) == 13.4,
        attempted_runs=len(raw), candidate_configurations=len(grouped),
        complete_runs=sum(r["status"] == "complete" for r in raw),
        included_configurations=len(predictions), excluded_runs=len(exclusions),
        excluded_configurations=len(grouped) - len(predictions),
        partial_seed_configurations=sum(r["successful_seeds"] != 3 for r in predictions),
        statuses=dict(Counter(r["status"] for r in raw)),
        paper_cardinality_matches=len(predictions) == 860,
        statistic="Configuration-weighted MAPE of successful-seed means; unsuccessful runs retained and excluded explicitly",
        model_path=str(model_path.relative_to(args.output)), model_sha256=ae.sha(model_path),
        source_archive_sha256=read(args.output / "legacy-source-provenance.json")["sha256"],
        runs_sha256=ae.sha(source / "runs.csv"),
        driver_sha256=ae.sha(Path(__file__)), command_fixture_sha256=ae.sha(COMMANDS),
        native_provenance="surrogate/executable-provenance.json")
    workloads, ranking = three_seed_ranking(predictions)
    summary["three_seed_ranking"] = ranking
    summary["matches_rounded_87_8"] = round(ranking["accuracy_pct"], 1) == 87.8
    ae.save_csv(args.output / "analysis/ranking-by-workload.csv", workloads)
    ae.save_csv(args.output / "analysis/predictions.csv", predictions)
    ae.save_csv(args.output / "analysis/excluded-runs.csv", exclusions)
    ae.save_csv(args.output / "analysis/seed-coverage.csv", coverage)
    ae.save_json(args.output / "analysis/surrogate-summary.json", summary)
    gain = read(args.output / "g1/g1-summary.json")
    values = gain["historical_gains"]
    lines = ["# Paper headline results", "",
        "| Measurement | Paper | Replay |",
        "|---|---:|---:|",
        f"| Surrogate MAPE | 13.4% | {summary['reproduced_mape_pct']:.8f}% |",
        f"| Within-task pairwise ranking (three complete seeds) | 87.8% | {ranking['accuracy_pct']:.8f}% |",
        f"| Fig. 14 G1 interactivity | 1.31× | {values['interactivity_per_s']:.10f}× |",
        f"| Fig. 14 G1 TGS | 1.31× | {values['tgs_tok_s']:.10f}× |", "",
        f"The native run attempted {len(raw)} jobs. The estimator uses the mean of available seeds "
        f"for each of {len(predictions)} configurations. The paper describes 860 configurations. "
        f"The exclusion ledger accounts for {len(exclusions)} unsuccessful jobs.", "",
        "The Fig. 14 arrow compares the selected LPDDR5X disaggregated point with its no-pool frontier reference. "
        "The paper text also describes an HBF colocated design.", "",
        "[Seed coverage](analysis/seed-coverage.csv) · [Excluded jobs](analysis/excluded-runs.csv) · "
        "[G1 inputs and outputs](g1/g1-summary.json) · [Frozen source](legacy-source-provenance.json)", ""]
    (args.output / "TWO_CLAIMS_REPORT.md").write_text("\n".join(lines))
    print(json.dumps(summary, indent=2))


def verify(args):
    summary = read(args.output / "analysis/surrogate-summary.json")
    gain = read(args.output / "g1/g1-summary.json")
    provenance = read(args.output / "surrogate/executable-provenance.json")
    files = {**provenance["executables"], **provenance["shared_libraries"]}
    rows = list(csv.DictReader((args.output / "surrogate/runs.csv").open()))
    expected = {row["config_id"] for row in read(COMMANDS)}
    with (ROOT / "artifacts/paper/fig14/g1-selected.csv").open() as stream:
        frontier = {row["point"]: row for row in csv.DictReader(stream)}
    recipes = read(SPEC)["g1_recipes"]
    g1_points_match = gain["recipes"] == recipes and len(gain["results"]) == 2
    for point, result in zip(("G1", "no-pool maximum"), gain["results"]):
        reference = frontier[point]
        g1_points_match &= (
            reference["spec_id"].split("_")[0] == result["spec_id"]
            and reference["strategy"] == result["strategy"]
            and reference["pool_tier"] == result["pool_tier"]
            and int(reference["pool_nodes"]) == result["pool_nodes"]
            and all(math.isclose(float(reference[key]), result[key], rel_tol=1e-9)
                    for key in ("interactivity_per_s", "tgs_tok_s")))
    input_roots = {"source": args.output / "legacy-source", "artifact": ROOT}
    hashes = gain["source_and_input_sha256"]
    inputs_match = all(hashes.get(key) and all(ae.sha(base / p) == value for p, value in hashes[key].items())
                       for key, base in input_roots.items())
    checks = dict(all_planned_ids_attempted={r["config_id"] for r in rows} == expected,
        unique_ids=len(rows) == len(expected) == 2640,
        all_raw_logs_present=all((args.output / row["log"]).is_file() for row in rows),
        native_hashes=all(ae.sha(p) == value for p, value in files.items()),
        raw_table_hash=ae.sha(args.output / "surrogate/runs.csv") == summary["runs_sha256"],
        surrogate_model_hash=ae.sha(args.output / summary["model_path"]) == summary["model_sha256"],
        driver_hash=ae.sha(Path(__file__)) == summary["driver_sha256"],
        command_fixture_hash=ae.sha(COMMANDS) == summary["command_fixture_sha256"],
        g1_source_and_input_hashes=inputs_match,
        g1_points_match_figure14=bool(g1_points_match),
        g1_ratios_recompute=all(abs(gain["historical_gains"][key]
            - gain["results"][0][key] / gain["results"][1][key]) < 1e-12
            for key in ("interactivity_per_s", "tgs_tok_s")),
        historical_surrogate_rounded_match=summary["matches_rounded_13_4"],
        historical_g1_rounded_match=gain["matches_rounded_1_31"],
        unsuccessful_attempts_explicitly_recorded=summary["complete_runs"] + summary["excluded_runs"] == 2640)
    if "three_seed_ranking" in summary:
        with (args.output / "analysis/predictions.csv").open() as stream:
            workloads, ranking = three_seed_ranking(csv.DictReader(stream))
        with (args.output / "analysis/ranking-by-workload.csv").open() as stream:
            recorded = [{key: int(value) for key, value in row.items()} for row in csv.DictReader(stream)]
        checks["three_seed_ranking_recomputed"] = ranking == summary["three_seed_ranking"] and workloads == recorded
        checks["three_seed_ranking_matches_paper"] = round(ranking["accuracy_pct"], 1) == 87.8
    result = dict(all_checks_pass=all(checks.values()), checks=checks,
        scope="Successful-seed configuration means and the selected Figure 14 frontier points.",
        paper_configuration_count=860, reproduced_configuration_count=summary["included_configurations"])
    ae.save_json(args.output / "verification.json", result)
    print(json.dumps(result, indent=2))
    return 0 if result["all_checks_pass"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "build", "surrogate", "g1", "analyze", "verify", "all"))
    parser.add_argument("--output", type=Path, default=ROOT / "runs/paper/headlines",
                        help="Run directory (default: runs/paper/headlines)")
    parser.add_argument("--source-archive", type=Path)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    for key in ("MPLCONFIGDIR", "XDG_CACHE_HOME", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = ae.environment(args.output)[key]
    stages = ("prepare", "build", "surrogate", "g1", "analyze", "verify") if args.stage == "all" else (args.stage,)
    for stage in stages:
        result = globals()[stage](args)
        if result:
            return result
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
