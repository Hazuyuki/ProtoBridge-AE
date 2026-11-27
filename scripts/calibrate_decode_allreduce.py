#!/usr/bin/env python3
"""Run every distinct scale-DSE decode AllReduce configuration in ns-3."""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from pdsplit_strategies import load_arch  # noqa: E402
import run_pdsplit_longctx_sweep as g4  # noqa: E402
import run_scale_oe_dse as scale_oe  # noqa: E402
from scale_pdsplit_strategies import scale_strategies  # noqa: E402
from topo_grammar import parametric_specs  # noqa: E402


INPUT_GLOB = str(
    REPO / "configs/results/scale_oe_dse/scale_oe_pdsplit_sweep_*_*.csv"
)
OUT_DIR = REPO / "configs/results/scale_oe_dse"
TASKS_CSV = OUT_DIR / "decode_allreduce_tasks.csv"
RESULTS_CSV = OUT_DIR / "decode_allreduce_direct.csv"
CHECKPOINT_JSON = OUT_DIR / "decode_allreduce_direct_checkpoint.json"
NEAR_PARETO_CSV = (
    REPO / "configs/results/near_pareto_validation/phase_results.csv"
)
NS3_NATIVE = REPO / "build/scratch/ns3.47-gpu-cluster-sim"


@lru_cache(maxsize=None)
def _specs(fabric_gpus: int) -> dict[str, object]:
    return {spec.spec_id: spec for spec in parametric_specs(fabric_gpus)}


def task_key(cli: list[str]) -> str:
    encoded = json.dumps(cli, separators=(",", ":")).encode("ascii")
    return hashlib.sha1(encoded).hexdigest()[:20]


def task_for_config(
    fabric_gpus: int,
    spec_id: str,
    strategy_name: str,
    model_name: str,
    batch: int,
    vc_buffer: str,
) -> dict[str, object] | None:
    strategy = scale_strategies(fabric_gpus).get(strategy_name)
    if strategy is None:
        return None
    participants = int(strategy["tp_d"])
    base_spec = _specs(fabric_gpus)[spec_id]
    phase_spec = base_spec.rebuild_at(participants) or base_spec
    size = (
        g4.AR_PER_LAYER
        * int(batch)
        * int(load_arch(model_name)["hidden"])
        * g4.DTYPE
    )
    cli = scale_oe.build_collective_cli(
        phase_spec,
        participants,
        "allreduce",
        size,
        vc_buffer,
        "auto",
    )
    return {
        "task_id": task_key(cli),
        "fabric_gpus": fabric_gpus,
        "base_spec_id": spec_id,
        "phase_spec_id": phase_spec.spec_id,
        "family": phase_spec.family,
        "participants": participants,
        "model": model_name,
        "batch": int(batch),
        "size": size,
        "vc_buffer": vc_buffer,
        "cli": cli,
    }


def enumerate_tasks() -> dict[str, dict[str, object]]:
    tasks: dict[str, dict[str, object]] = {}
    for path_string in sorted(glob.glob(INPUT_GLOB)):
        frame = pd.read_csv(path_string)
        frame = frame[frame["status"] != "topo_infeasible"]
        for row in frame.itertuples(index=False):
            task = task_for_config(
                int(row.N),
                str(row.spec_id),
                str(row.strategy),
                str(row.model),
                int(row.batch),
                str(row.vc_buffer),
            )
            if task is not None:
                tasks.setdefault(str(task["task_id"]), task)
    return tasks


def _load_checkpoint() -> dict[str, dict[str, object]]:
    if not CHECKPOINT_JSON.exists():
        return {}
    return json.loads(CHECKPOINT_JSON.read_text(encoding="ascii"))


def _save_checkpoint(results: dict[str, dict[str, object]]) -> None:
    temporary = CHECKPOINT_JSON.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(results, indent=2, sort_keys=True), encoding="ascii"
    )
    temporary.replace(CHECKPOINT_JSON)


def _seed_near_pareto(
    tasks: dict[str, dict[str, object]], results: dict[str, dict[str, object]]
) -> int:
    if not NEAR_PARETO_CSV.exists():
        return 0
    seeded = 0
    for row in csv.DictReader(NEAR_PARETO_CSV.open(encoding="utf-8")):
        if row.get("phase") != "decode-allreduce" or row.get("status") != "ok":
            continue
        command = json.loads(row["command"])
        task_id = task_key(command[1:])
        if task_id not in tasks or task_id in results:
            continue
        results[task_id] = {
            "status": "ok",
            "sim_time_us": float(row["sim_time_us"]),
            "wall_seconds": float(row.get("wall_seconds") or 0.0),
            "source": "near-pareto-cache",
        }
        seeded += 1
    return seeded


def _run_one(task: dict[str, object], timeout: int) -> tuple[str, dict[str, object]]:
    task_id = str(task["task_id"])
    command = [str(NS3_NATIVE), *task["cli"]]
    start = time.monotonic()
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            start_new_session=True,
        )
    except subprocess.TimeoutExpired:
        return task_id, {
            "status": "timeout",
            "sim_time_us": -1.0,
            "wall_seconds": time.monotonic() - start,
            "source": "decode-calibration",
        }
    sim_time = -1.0
    simulator_status = ""
    for line in proc.stdout.splitlines():
        if line.startswith("simTimeUs="):
            sim_time = float(line.split("=", 1)[1])
        elif line.startswith("collectiveStatus="):
            simulator_status = line.split("=", 1)[1].strip()
    status = "ok" if proc.returncode == 0 and 0 < sim_time < 3.6e9 else "failed"
    return task_id, {
        "status": status,
        "sim_time_us": sim_time,
        "wall_seconds": time.monotonic() - start,
        "returncode": proc.returncode,
        "simulator_status": simulator_status,
        "source": "decode-calibration",
    }


def _write_csv(
    destination: Path,
    tasks: dict[str, dict[str, object]],
    results: dict[str, dict[str, object]] | None = None,
) -> None:
    rows = []
    for task_id, task in sorted(tasks.items()):
        row = {key: value for key, value in task.items() if key != "cli"}
        row["command"] = json.dumps([str(NS3_NATIVE), *task["cli"]])
        if results is not None:
            row.update(results.get(task_id, {"status": "not-run"}))
        rows.append(row)
    pd.DataFrame(rows).to_csv(destination, index=False)


def load_direct_results() -> dict[str, float]:
    if not RESULTS_CSV.exists():
        return {}
    frame = pd.read_csv(RESULTS_CSV)
    frame = frame[
        frame["status"].isin(["ok", "surrogate-route-corrected"])
        & (frame["sim_time_us"] > 0)
    ]
    return dict(zip(frame["task_id"], frame["sim_time_us"], strict=True))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not NS3_NATIVE.exists():
        raise FileNotFoundError(f"build the simulator first: {NS3_NATIVE}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = enumerate_tasks()
    _write_csv(TASKS_CSV, tasks)
    results = _load_checkpoint()
    seeded = _seed_near_pareto(tasks, results)
    pending = [task for key, task in tasks.items() if results.get(key, {}).get("status") != "ok"]
    if args.limit is not None:
        pending = pending[: args.limit]
    print(
        f"[decode-ar] {len(tasks):,} distinct configurations, "
        f"{seeded:,} seeded, {len(pending):,} to run"
    )

    completed = 0
    if pending:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(_run_one, task, args.timeout): task
                for task in pending
            }
            for future in as_completed(futures):
                task_id, result = future.result()
                results[task_id] = result
                completed += 1
                if completed % 100 == 0:
                    _save_checkpoint(results)
                    ok = sum(value.get("status") == "ok" for value in results.values())
                    print(f"[decode-ar] completed {completed:,}; {ok:,} total ok")
    _save_checkpoint(results)
    _write_csv(RESULTS_CSV, tasks, results)
    counts = pd.Series(
        [results.get(key, {}).get("status", "not-run") for key in tasks]
    ).value_counts()
    print(counts.to_string())
    print(f"[decode-ar] results -> {RESULTS_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
