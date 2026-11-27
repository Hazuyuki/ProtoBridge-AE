#!/usr/bin/env python3
"""Validate the Case Study II O/E and CPO knee regions with ProtoBridge.

The full CPO sweep is intentionally surrogate-driven. This script selects the
reported point and its nearest alternatives on each relevant frontier, runs
their collective operations through the native ns-3 simulator, and recomputes
TTFT, TPOT, interactivity, and TGS from the packet timings.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import case2_cpo_model as cpo  # noqa: E402
import optical_reliability_cosearch as reliability  # noqa: E402
import optical_scale_cosearch as scale_search  # noqa: E402
import run_case2_cpo_surrogate as case2_runner  # noqa: E402
from serving_roofline import load_model_profile  # noqa: E402


DEFAULT_SOURCE = REPO / "configs/results/case2_cpo_surrogate_gb200"
DEFAULT_OUTPUT = REPO / "configs/results/case2_cpo_ns3_validation"
DEFAULT_FIGURE = REPO / "doc/paper/figures/fig-case2-cpo-validation.pdf"
HARDWARE_FIGURE = (
    REPO / "doc/paper/figures/fig-case2-cpo-hardware-sweep.pdf"
)
BER_FIGURE = REPO / "doc/paper/figures/fig-case2-cpo-ber-sensitivity.pdf"
NATIVE = (
    REPO
    / "build-validation/scratch/ns3.47-gpu-cluster-sim-optimized"
)
MODELS = ("deepseek-v3", "glm-5.2", "qwen3-235b")
BERS = (1e-9, 1e-3)
NUM_GPUS = 1024
OUTPUT_TOKENS = 1024
DECODE_STEPS = OUTPUT_TOKENS - 1
CHUNK_BYTES = 128 * 1024
PROFILE_INTERACTIVITY_TARGET_FRACTION = 0.60
MAX_A2A_VALIDATION_RANKS = 128
PROFILES = (
    cpo.CpoHardwareProfile(18, 400, "oe_original"),
    *tuple(
        cpo.CpoHardwareProfile(channels, rate, "cpo_full_optical")
        for channels in (32, 64, 128)
        for rate in (200, 400, 800)
    ),
)
MODEL_LABELS = {
    "deepseek-v3": "DeepSeek-V3",
    "glm-5.2": "GLM-5.2",
    "qwen3-235b": "Qwen3-235B",
}
TERMINAL = {"ok"}


def stable_id(payload: dict[str, object], length: int = 20) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("ascii")
    return hashlib.sha1(encoded).hexdigest()[:length]


def profile_path(source: Path, model: str, profile: cpo.CpoHardwareProfile) -> Path:
    return source / f"frontier_{model}_{profile.key}.csv.gz"


def oe_target(source: Path, model: str, ber: float) -> tuple[float, float]:
    frame = pd.read_csv(profile_path(source, model, PROFILES[0]))
    frame = frame[np.isclose(frame.ber, ber)].copy()
    score = (
        frame.interactivity_per_s
        / max(float(frame.interactivity_per_s.max()), 1e-30)
        * frame.tgs_tok_s
        / max(float(frame.tgs_tok_s.max()), 1e-30)
    )
    knee = float(frame.loc[score.idxmax(), "interactivity_per_s"])
    return 0.95 * knee, knee


def select_frontier_points(source: Path) -> pd.DataFrame:
    """Select the claim point and alternatives capable of changing its rank."""
    selected: list[pd.DataFrame] = []
    for model in MODELS:
        for ber in BERS:
            target, knee = oe_target(source, model, ber)
            for profile in PROFILES:
                frame = pd.read_csv(profile_path(source, model, profile))
                frame = frame[np.isclose(frame.ber, ber)].copy()
                if frame.empty:
                    raise RuntimeError(
                        f"missing {model}, {profile.key}, BER={ber:g} frontier"
                    )
                frame["distance_to_target"] = (
                    (frame.interactivity_per_s - target).abs() / target
                )
                eligible = frame[
                    frame.interactivity_per_s >= target * (1.0 - 1e-12)
                ].sort_values(
                    ["tgs_tok_s", "interactivity_per_s"], ascending=False
                )
                below = frame[
                    frame.interactivity_per_s < target * (1.0 - 1e-12)
                ].sort_values("distance_to_target")
                pieces = []
                if not eligible.empty:
                    head = eligible.head(3).copy()
                    head["selection_reason"] = [
                        "reported" if index == 0 else "eligible-alternative"
                        for index in range(len(head))
                    ]
                    pieces.append(head)
                if not below.empty:
                    neighbor = below.head(1).copy()
                    neighbor["selection_reason"] = "target-neighbor"
                    pieces.append(neighbor)
                nearest = frame.nsmallest(1, "distance_to_target").copy()
                nearest["selection_reason"] = "nearest-target"
                pieces.append(nearest)
                max_interactivity = frame.sort_values(
                    ["interactivity_per_s", "tgs_tok_s"], ascending=False
                ).head(1).copy()
                max_interactivity["selection_reason"] = "max-interactivity"
                pieces.append(max_interactivity)
                group = pd.concat(pieces, ignore_index=True)
                group = group.drop_duplicates(
                    [
                        "candidate_id",
                        "fec_profile",
                        "retry_mode",
                        "retry_buffer_bytes",
                    ],
                    keep="first",
                )
                group["validation_point_id"] = group.apply(
                    lambda row: stable_id(
                        {
                            "candidate": row.candidate_id,
                            "ber": float(row.ber),
                            "fec": row.fec_profile,
                            "retry": row.retry_mode,
                            "buffer": int(row.retry_buffer_bytes),
                        }
                    ),
                    axis=1,
                )
                group["target_interactivity_per_s"] = target
                group["oe_knee_interactivity_per_s"] = knee
                selected.append(group)
    result = pd.concat(selected, ignore_index=True)
    result = result.drop_duplicates("validation_point_id", keep="first")
    return result.sort_values(
        ["model", "ber", "media_policy", "interactivity_per_s"]
    ).reset_index(drop=True)


def regenerate_candidates(
    selected: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, cpo.CpoSpec]]:
    """Regenerate only the base candidates referenced by selected frontiers."""
    outputs = []
    all_specs: dict[str, cpo.CpoSpec] = {}
    for profile in PROFILES:
        profile_rows = selected[
            selected.media_policy.eq(profile.media_policy)
            & selected.channels.eq(profile.channels)
            & selected.serdes_gbps.eq(profile.serdes_gbps)
        ]
        if profile_rows.empty:
            continue
        case2_runner.configure_profile(profile)
        profile_specs = cpo.case2_specs(NUM_GPUS, profile)
        all_specs.update({spec.spec_id: spec for spec in profile_specs})
        selected_specs = set(profile_rows.spec_id.astype(str))
        subset_specs = [
            spec for spec in profile_specs if spec.spec_id in selected_specs
        ]
        if len(subset_specs) != len(selected_specs):
            missing = sorted(selected_specs - {spec.spec_id for spec in subset_specs})
            raise RuntimeError(f"cannot regenerate CPO specs: {missing}")

        original_case2_specs = scale_search.case2_specs
        scale_search.case2_specs = (
            lambda _n, values=tuple(subset_specs): list(values)
        )
        try:
            for model in MODELS:
                wanted = set(
                    profile_rows[
                        profile_rows.model.eq(model)
                    ].candidate_id.astype(str)
                )
                if not wanted:
                    continue
                candidates, _ = scale_search.serving_candidates(
                    model,
                    NUM_GPUS,
                    decode_steps=DECODE_STEPS,
                )
                candidates = candidates[
                    candidates.candidate_id.astype(str).isin(wanted)
                ].copy()
                found = set(candidates.candidate_id.astype(str))
                if found != wanted:
                    raise RuntimeError(
                        f"candidate regeneration mismatch for {model}, "
                        f"{profile.key}: {sorted(wanted - found)}"
                    )
                optics = cpo.CpoOpticalLookup(profile_specs, NUM_GPUS)
                outputs.append(
                    reliability.prepare_candidates(
                        candidates,
                        optics,
                        decode_steps=DECODE_STEPS,
                    )
                )
        finally:
            scale_search.case2_specs = original_case2_specs
    prepared = pd.concat(outputs, ignore_index=True)
    prepared = prepared.drop_duplicates("candidate_id", keep="first")
    return prepared, all_specs


def topology_cli(
    spec: cpo.CpoSpec, participants: int
) -> tuple[list[str], dict[str, object]]:
    rebuilt = spec.rebuild_at(participants)
    args = rebuilt.source.to_ns3_cli(participants)
    rewritten = []
    for arg in args:
        if arg.startswith("--fabricType="):
            rewritten.append("--fabricType=NVLink")
        elif arg.startswith("--bandwidth="):
            rewritten.append(
                f"--bandwidth={round(rebuilt.endpoint_bandwidth_gbps)}"
            )
        elif arg.startswith("--linkDataRate="):
            rewritten.append(
                f"--linkDataRate={round(rebuilt.logical_link_gbps)}"
            )
        else:
            rewritten.append(arg)
    physics = cpo.compute_cpo_physics(rebuilt)
    return rewritten, {
        "family": rebuilt.family,
        "ns3_topology": rebuilt.ns3_topology,
        "participant_dims": "x".join(str(value) for value in rebuilt.dims),
        "endpoint_bandwidth_gbps": rebuilt.endpoint_bandwidth_gbps,
        "logical_link_gbps": rebuilt.logical_link_gbps,
        "link_latency_ns": max(1, round(physics.mean_latency_ns)),
        "reduced_optical_fraction": physics.optical_fraction,
    }


def protection_cli(point: pd.Series) -> tuple[list[str], dict[str, object]]:
    is_cpo = str(point["media_policy"]) == "cpo_full_optical"
    ber = float(point["ber"]) if is_cpo else 0.0
    name = str(point["fec_profile"]) if is_cpo else "off"
    fec = reliability.FEC_PROFILES[name]
    buffer_bytes = int(point["retry_buffer_bytes"]) if is_cpo else 0
    retry_mode = str(point["retry_mode"]) if is_cpo else "sack"
    llr_enabled = int(is_cpo and ber > 0)
    args = [
        f"--ber={ber:.12g}",
        "--fecScope=all",
        f"--fecEnabled={int(fec.enabled)}",
        f"--fecN={fec.n}",
        f"--fecK={fec.k}",
        f"--fecT={fec.t}",
        "--fecEncodeLatency=50",
        "--fecDecodeLatency=80",
        f"--llrEnabled={llr_enabled}",
        f"--llrMode={retry_mode}",
        "--llrRetryLimit=16",
        f"--llrBufferSizeBytes={buffer_bytes}",
        f"--llrBufferSize={buffer_bytes // CHUNK_BYTES}",
        "--llrReloadBandwidth=4800",
        "--llrReloadLatency=300",
    ]
    return args, {
        "simulated_ber": ber,
        "simulated_fec_profile": name,
        "simulated_retry_mode": retry_mode,
        "simulated_retry_buffer_bytes": buffer_bytes,
        "oe_reliability_scope": (
            "reduced communicator is electrical" if not is_cpo else "all links optical"
        ),
    }


def common_cli(
    collective: str,
    size_bytes: int,
    vc_buffer_bytes: int,
    latency_ns: int,
    seed: int,
) -> list[str]:
    return [
        f"--collective={collective}",
        f"--dataSize={size_bytes}",
        "--algorithm=auto",
        "--protocolModel=ns3::NcclProtocolModel",
        f"--RngRun={seed}",
        f"--latency={latency_ns}",
        "--startupLL=15000",
        "--startupLL128=15000",
        "--startupSIMPLE=15000",
        "--startupNVLS=23000",
        "--llThreshold=8192",
        "--ll128Threshold=2097152",
        "--numLanes=1",
        f"--sprayChunkSize={CHUNK_BYTES}",
        f"--bulkChunkSize={CHUNK_BYTES}",
        "--forceProtocol=0",
        "--switchVoqDepth=10000",
        "--switchArbInterval=100",
        f"--vcBufferSizeBytes={vc_buffer_bytes}",
        "--useTransactionModel=1",
        "--verbose=0",
    ]


def operation_rows(candidate: pd.Series) -> list[dict[str, object]]:
    model = load_model_profile(str(candidate["model"]))
    layers = int(candidate["_layers"])
    context = int(candidate["_context_tokens"])
    hidden = int(candidate["_hidden"])
    kv_per_token = float(candidate["_kv_per_token"])
    batch = int(candidate["batch"])
    tp_p = int(candidate["tp_p"])
    tp_d = int(candidate["tp_d"])
    pcp = int(candidate["pcp"])
    dcp = int(candidate["dcp"])
    ep = int(candidate["ep"])
    decode_operations = layers * DECODE_STEPS
    operations: list[dict[str, object]] = []

    def add(
        component: str,
        collective: str,
        participants: int,
        size_bytes: int,
        repetitions: int,
    ) -> None:
        if participants <= 1 or size_bytes <= 0 or repetitions <= 0:
            return
        operations.append(
            {
                "component": component,
                "collective": collective,
                "participants": participants,
                "size_bytes": max(1, int(size_bytes)),
                "repetitions": repetitions,
            }
        )

    add(
        "prefill_bulk",
        "allreduce",
        max(1, tp_p // pcp),
        4 * context * hidden // pcp,
        layers,
    )
    if pcp > 1:
        add(
            "prefill_pcp_output",
            "allgather",
            pcp,
            2 * context * hidden // pcp,
            1,
        )
        add(
            "prefill_pcp_kv",
            "allgather",
            pcp,
            int(kv_per_token * context / layers / pcp),
            layers,
        )
    if ep > 1:
        prefill_ep_bytes = 4 * context * hidden // max(1, ep * pcp)
        add(
            "prefill_ep_dispatch",
            "alltoall",
            ep,
            max(1, prefill_ep_bytes // ep),
            layers,
        )
        add(
            "prefill_ep_combine",
            "alltoall",
            ep,
            max(1, prefill_ep_bytes // ep),
            layers,
        )

    add(
        "decode_allreduce",
        "allreduce",
        tp_d,
        4 * batch * hidden,
        decode_operations,
    )
    if dcp > 1:
        attention_tp = max(1, tp_d // dcp)
        heads = max(1, math.ceil(model.attention_heads / attention_tp))
        add(
            "decode_dcp_query",
            "allgather",
            dcp,
            batch * hidden * 2 // tp_d,
            decode_operations,
        )
        add(
            "decode_dcp_lse",
            "allgather",
            dcp,
            batch * heads * 4,
            decode_operations,
        )
        add(
            "decode_dcp_output",
            "reducescatter" if model.uses_mla else "allreduce",
            dcp,
            batch * hidden * 2 // attention_tp,
            decode_operations,
        )

    decode_ep_group = int(candidate["ep"])
    if float(candidate["decode_ep_dispatch_us"]) > 0 and decode_ep_group > 1:
        per_peer = max(1, 4 * batch * hidden // decode_ep_group)
        add(
            "decode_ep_dispatch",
            "alltoall",
            decode_ep_group,
            per_peer,
            decode_operations,
        )
        add(
            "decode_ep_combine",
            "alltoall",
            decode_ep_group,
            per_peer,
            decode_operations,
        )
    return operations


def build_tasks(
    selected: pd.DataFrame,
    prepared: pd.DataFrame,
    specs: dict[str, cpo.CpoSpec],
    seeds: tuple[int, ...],
) -> tuple[dict[str, dict[str, object]], pd.DataFrame]:
    candidate_map = {
        str(row["candidate_id"]): row
        for _, row in prepared.iterrows()
    }
    tasks: dict[str, dict[str, object]] = {}
    mappings = []
    for point in selected.itertuples(index=False):
        point_series = pd.Series(point._asdict())
        candidate = candidate_map[str(point.candidate_id)]
        spec = specs[str(point.spec_id)]
        vc_buffer_bytes = int(candidate["vc_credits"]) * CHUNK_BYTES
        protection_args, protection_meta = protection_cli(point_series)
        for operation in operation_rows(candidate):
            target_participants = int(operation["participants"])
            validation_participants = (
                min(target_participants, MAX_A2A_VALIDATION_RANKS)
                if str(operation["collective"]) == "alltoall"
                else target_participants
            )
            topology_args, topology_meta = topology_cli(
                spec, validation_participants
            )
            if validation_participants < target_participants:
                target_work = sum(
                    min(step, target_participants - step)
                    for step in range(1, target_participants)
                )
                validation_work = sum(
                    min(step, validation_participants - step)
                    for step in range(1, validation_participants)
                )
                participant_scale_factor = target_work / validation_work
                validation_mode = "scaled-ring-alltoall"
            else:
                participant_scale_factor = 1.0
                validation_mode = "full-rank"
            task_key = {
                "spec_id": str(point.spec_id),
                "media_policy": str(point.media_policy),
                "ber": float(protection_meta["simulated_ber"]),
                "fec_profile": str(protection_meta["simulated_fec_profile"]),
                "retry_mode": str(protection_meta["simulated_retry_mode"]),
                "retry_buffer_bytes": int(
                    protection_meta["simulated_retry_buffer_bytes"]
                ),
                "vc_buffer_bytes": vc_buffer_bytes,
                "collective": str(operation["collective"]),
                "participants": validation_participants,
                "size_bytes": int(operation["size_bytes"]),
            }
            if validation_participants < target_participants:
                task_key["target_participants"] = target_participants
            task_id = stable_id(task_key)
            if task_id not in tasks:
                latency_ns = int(topology_meta["link_latency_ns"])
                tasks[task_id] = {
                    **task_key,
                    **topology_meta,
                    **protection_meta,
                    "task_id": task_id,
                    "validation_mode": validation_mode,
                    "participant_scale_factor": participant_scale_factor,
                    "commands": {
                        str(seed): [
                            str(NATIVE),
                            *topology_args,
                            *common_cli(
                                str(operation["collective"]),
                                int(operation["size_bytes"]),
                                vc_buffer_bytes,
                                latency_ns,
                                seed,
                            ),
                            *protection_args,
                        ]
                        for seed in seeds
                    },
                }
            mappings.append(
                {
                    "validation_point_id": str(point.validation_point_id),
                    "candidate_id": str(point.candidate_id),
                    "model": str(point.model),
                    "ber": float(point.ber),
                    "media_policy": str(point.media_policy),
                    "component": str(operation["component"]),
                    "task_id": task_id,
                    "repetitions": int(operation["repetitions"]),
                }
            )
    return tasks, pd.DataFrame(mappings)


def parent_death_signal() -> None:
    try:
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL, 0, 0, 0)
    except (AttributeError, OSError):
        pass


def kill_group(pid: int) -> None:
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
        time.sleep(0.25)
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except ProcessLookupError:
        pass


def parse_output(text: str) -> dict[str, object]:
    parsed: dict[str, object] = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or " " in key:
            continue
        try:
            parsed[key] = float(value) if any(ch in value for ch in ".eE") else int(value)
        except ValueError:
            parsed[key] = value
    return parsed


def run_once(
    run: dict[str, object], timeout: int, retry_timeout: int, log_dir: str
) -> dict[str, object]:
    run_id = str(run["run_id"])

    def attempt(limit: int, suffix: str) -> dict[str, object]:
        stdout_path = Path(log_dir) / f"{run_id}.{suffix}.stdout"
        stderr_path = Path(log_dir) / f"{run_id}.{suffix}.stderr"
        started = time.monotonic()
        timed_out = False
        with stdout_path.open("w", encoding="ascii") as stdout, stderr_path.open(
            "w", encoding="ascii"
        ) as stderr:
            process = subprocess.Popen(
                run["command"],
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
                text=True,
                preexec_fn=parent_death_signal,
            )
            try:
                process.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                timed_out = True
                kill_group(process.pid)
                process.wait()
        parsed = parse_output(
            stdout_path.read_text(encoding="ascii", errors="replace")
        )
        simulator_status = str(parsed.get("status", "unknown"))
        sim_time_us = float(parsed.get("simTimeUs", -1.0))
        if timed_out:
            status = "timeout"
        elif process.returncode == 0 and simulator_status == "complete" and sim_time_us > 0:
            status = "ok"
        elif simulator_status == "incomplete":
            status = "incomplete"
        else:
            status = "error"
        return {
            **run,
            **parsed,
            "status": status,
            "simulator_status": simulator_status,
            "sim_time_us": sim_time_us,
            "wall_seconds": time.monotonic() - started,
            "return_code": process.returncode,
            "stdout": str(stdout_path),
            "stderr": str(stderr_path),
            "timeout_seconds": limit,
        }

    result = attempt(timeout, "initial")
    if result["status"] == "timeout" and retry_timeout > timeout:
        result = attempt(retry_timeout, "retry")
        if result["status"] == "timeout":
            result["status"] = "timeout-after-retry"
    return result


def load_checkpoint(path: Path) -> dict[str, dict[str, object]]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="ascii"))


def atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="ascii",
    )
    os.replace(temporary, path)


def scalar_pipeline(stages: list[float], items: float) -> float:
    count = max(float(items), 1.0)
    per_item = [max(float(stage), 0.0) / count for stage in stages]
    return sum(per_item) + (count - 1.0) * max(per_item)


def packet_adjusted_points(
    selected: pd.DataFrame,
    prepared: pd.DataFrame,
    mappings: pd.DataFrame,
    task_summary: pd.DataFrame,
) -> pd.DataFrame:
    candidates = {
        str(row["candidate_id"]): row
        for _, row in prepared.iterrows()
    }
    mapped = mappings.merge(
        task_summary[["task_id", "status", "effective_sim_time_us"]],
        on="task_id",
        how="left",
    )
    outputs = []
    for point in selected.itertuples(index=False):
        point_data = pd.Series(point._asdict())
        candidate = candidates[str(point.candidate_id)]
        operations = mapped[
            mapped.validation_point_id.eq(str(point.validation_point_id))
        ]
        complete = (
            not operations.empty
            and operations.status.eq("ok").all()
            and operations.effective_sim_time_us.notna().all()
        )
        row = point_data.to_dict()
        row["validation_status"] = "complete" if complete else "incomplete"
        if not complete:
            outputs.append(row)
            continue

        totals = (
            operations.assign(
                total_us=(
                    operations.effective_sim_time_us * operations.repetitions
                )
            )
            .groupby("component")
            .total_us.sum()
            .to_dict()
        )
        get = lambda name: float(totals.get(name, 0.0))
        prefill_bulk = get("prefill_bulk")
        prefill_pcp = get("prefill_pcp_output") + get("prefill_pcp_kv")
        prefill_dispatch = get("prefill_ep_dispatch")
        prefill_combine = get("prefill_ep_combine")
        prefill_other = (
            prefill_bulk
            + float(candidate["prefill_aux_comm_us"])
            + prefill_pcp
        )

        use_deepep = (
            str(candidate["moe_backend"]) == "deepep"
            and (
                float(candidate["prefill_ep_dispatch_us"])
                + float(candidate["prefill_ep_combine_us"])
                + float(candidate["decode_ep_dispatch_us"])
                + float(candidate["decode_ep_combine_us"])
            )
            > 0
        )
        if use_deepep:
            prefill_core = scalar_pipeline(
                [
                    float(candidate["_prefill_nonexpert_us"]),
                    prefill_dispatch,
                    float(candidate["_prefill_expert_us"]),
                    prefill_combine,
                ],
                float(candidate["deepep_prefill_microbatches"]),
            )
        else:
            prefill_core = (
                float(candidate["prefill_compute_us"])
                + prefill_dispatch
                + prefill_combine
            )
        layers = float(candidate["_layers"])
        packet_ttft = scalar_pipeline(
            [
                prefill_core + prefill_other,
                float(candidate["prefill_memory_us"]),
                float(candidate["kv_transfer_us"]),
            ],
            layers,
        )

        decode_allreduce = get("decode_allreduce")
        decode_dcp = (
            get("decode_dcp_query")
            + get("decode_dcp_lse")
            + get("decode_dcp_output")
        )
        decode_dispatch = get("decode_ep_dispatch")
        decode_combine = get("decode_ep_combine")
        if use_deepep:
            decode_core = scalar_pipeline(
                [
                    float(candidate["_decode_nonexpert_us"]),
                    decode_dispatch,
                    float(candidate["_decode_expert_us"]),
                    decode_combine,
                ],
                float(candidate["deepep_decode_microbatches"]),
            )
        else:
            decode_core = (
                float(candidate["decode_compute_us"])
                + decode_dispatch
                + decode_combine
            )
        decode_operations = layers * DECODE_STEPS
        packet_decode = decode_allreduce + decode_dcp + scalar_pipeline(
            [decode_core, float(candidate["decode_memory_us"])],
            decode_operations,
        )

        packet_interactivity = DECODE_STEPS * 1e6 / packet_decode
        tokens = float(candidate["_context_tokens"]) + OUTPUT_TOKENS
        packet_tgs = (
            float(candidate["effective_replicas"])
            * float(candidate["batch"])
            * tokens
            * 1e6
            / (NUM_GPUS * (packet_ttft + packet_decode))
        )
        row.update(
            {
                "packet_ttft_us": packet_ttft,
                "packet_decode_us": packet_decode,
                "packet_tpot_us": packet_decode / DECODE_STEPS,
                "packet_interactivity_per_s": packet_interactivity,
                "packet_tgs_tok_s": packet_tgs,
                "packet_prefill_collective_us": prefill_other
                + prefill_dispatch
                + prefill_combine,
                "packet_decode_collective_us": decode_allreduce
                + decode_dcp
                + decode_dispatch
                + decode_combine,
                "tgs_absolute_percentage_error": abs(
                    float(point.tgs_tok_s) - packet_tgs
                )
                / packet_tgs
                * 100.0,
                "interactivity_absolute_percentage_error": abs(
                    float(point.interactivity_per_s) - packet_interactivity
                )
                / packet_interactivity
                * 100.0,
            }
        )
        outputs.append(row)
    return pd.DataFrame(outputs)


def validated_profile_headlines(points: pd.DataFrame) -> pd.DataFrame:
    """Packet-rerank each endpoint profile at a common O/E target."""
    rows = []
    complete = points[points.validation_status.eq("complete")].copy()
    for model in MODELS:
        for ber in BERS:
            group = complete[
                complete.model.eq(model) & np.isclose(complete.ber, ber)
            ]
            oe = group[group.media_policy.eq("oe_original")]
            if oe.empty:
                continue
            score = (
                oe.packet_interactivity_per_s
                / max(float(oe.packet_interactivity_per_s.max()), 1e-30)
                * oe.packet_tgs_tok_s
                / max(float(oe.packet_tgs_tok_s.max()), 1e-30)
            )
            knee = float(oe.loc[score.idxmax(), "packet_interactivity_per_s"])
            target = PROFILE_INTERACTIVITY_TARGET_FRACTION * knee
            oe_eligible = oe[
                oe.packet_interactivity_per_s >= target * (1.0 - 1e-12)
            ]
            if oe_eligible.empty:
                continue
            oe_best = oe_eligible.nlargest(1, "packet_tgs_tok_s").iloc[0]
            for profile in PROFILES[1:]:
                cpo_rows = group[
                    group.media_policy.eq(profile.media_policy)
                    & group.channels.eq(profile.channels)
                    & group.serdes_gbps.eq(profile.serdes_gbps)
                ]
                cpo_eligible = cpo_rows[
                    cpo_rows.packet_interactivity_per_s
                    >= target * (1.0 - 1e-12)
                ]
                row = {
                    "model": model,
                    "ber": ber,
                    "channels": profile.channels,
                    "serdes_gbps": profile.serdes_gbps,
                    "profile": profile.key,
                    "packet_target_interactivity_per_s": target,
                    "packet_oe_tgs_tok_s": float(oe_best.packet_tgs_tok_s),
                    "packet_oe_ttft_us": float(oe_best.packet_ttft_us),
                    "packet_oe_tpot_us": float(oe_best.packet_tpot_us),
                    "packet_oe_point_id": str(oe_best.validation_point_id),
                    "packet_profile_max_interactivity_per_s": (
                        float(cpo_rows.packet_interactivity_per_s.max())
                        if not cpo_rows.empty
                        else np.nan
                    ),
                }
                if cpo_eligible.empty:
                    row.update(
                        {
                            "packet_cpo_tgs_tok_s": np.nan,
                            "packet_cpo_vs_oe_tgs_pct": np.nan,
                            "packet_cpo_ttft_us": np.nan,
                            "packet_cpo_tpot_us": np.nan,
                            "packet_cpo_vs_oe_ttft_reduction_pct": np.nan,
                            "packet_cpo_vs_oe_tpot_reduction_pct": np.nan,
                            "packet_cpo_point_id": "",
                            "packet_cpo_family": "",
                            "packet_cpo_fec_profile": "",
                            "packet_cpo_retry_mode": "",
                            "packet_cpo_retry_buffer_kb": np.nan,
                        }
                    )
                else:
                    cpo_best = cpo_eligible.nlargest(
                        1, "packet_tgs_tok_s"
                    ).iloc[0]
                    row.update(
                        {
                            "packet_cpo_tgs_tok_s": float(
                                cpo_best.packet_tgs_tok_s
                            ),
                            "packet_cpo_vs_oe_tgs_pct": 100.0
                            * (
                                float(cpo_best.packet_tgs_tok_s)
                                / float(oe_best.packet_tgs_tok_s)
                                - 1.0
                            ),
                            "packet_cpo_ttft_us": float(
                                cpo_best.packet_ttft_us
                            ),
                            "packet_cpo_tpot_us": float(
                                cpo_best.packet_tpot_us
                            ),
                            "packet_cpo_vs_oe_ttft_reduction_pct": 100.0
                            * (
                                1.0
                                - float(cpo_best.packet_ttft_us)
                                / float(oe_best.packet_ttft_us)
                            ),
                            "packet_cpo_vs_oe_tpot_reduction_pct": 100.0
                            * (
                                1.0
                                - float(cpo_best.packet_tpot_us)
                                / float(oe_best.packet_tpot_us)
                            ),
                            "packet_cpo_point_id": str(
                                cpo_best.validation_point_id
                            ),
                            "packet_cpo_family": str(cpo_best.family),
                            "packet_cpo_fec_profile": str(
                                cpo_best.fec_profile
                            ),
                            "packet_cpo_retry_mode": str(cpo_best.retry_mode),
                            "packet_cpo_retry_buffer_kb": int(
                                cpo_best.retry_buffer_kb
                            ),
                            "surrogate_gain_on_packet_selected_points_pct": (
                                100.0
                                * (
                                    float(cpo_best.tgs_tok_s)
                                    / float(oe_best.tgs_tok_s)
                                    - 1.0
                                )
                            ),
                        }
                    )
                rows.append(row)
    return pd.DataFrame(rows)


def validated_headlines(points: pd.DataFrame) -> pd.DataFrame:
    rows = []
    complete = points[points.validation_status.eq("complete")].copy()
    for model in MODELS:
        for ber in BERS:
            group = complete[
                complete.model.eq(model) & np.isclose(complete.ber, ber)
            ]
            oe = group[group.media_policy.eq("oe_original")]
            cpo_rows = group[
                group.media_policy.eq("cpo_full_optical")
                & group.channels.eq(128)
                & group.serdes_gbps.eq(800)
            ]
            if oe.empty or cpo_rows.empty:
                continue
            score = (
                oe.packet_interactivity_per_s
                / max(float(oe.packet_interactivity_per_s.max()), 1e-30)
                * oe.packet_tgs_tok_s
                / max(float(oe.packet_tgs_tok_s.max()), 1e-30)
            )
            knee = float(oe.loc[score.idxmax(), "packet_interactivity_per_s"])
            target = 0.95 * knee
            oe_eligible = oe[
                oe.packet_interactivity_per_s >= target * (1.0 - 1e-12)
            ]
            cpo_eligible = cpo_rows[
                cpo_rows.packet_interactivity_per_s >= target * (1.0 - 1e-12)
            ]
            oe_best = oe_eligible.nlargest(1, "packet_tgs_tok_s").iloc[0]
            if cpo_eligible.empty:
                rows.append(
                    {
                        "model": model,
                        "ber": ber,
                        "packet_target_interactivity_per_s": target,
                        "packet_oe_tgs_tok_s": oe_best.packet_tgs_tok_s,
                        "packet_cpo_tgs_tok_s": np.nan,
                        "packet_cpo_vs_oe_tgs_pct": np.nan,
                    }
                )
                continue
            cpo_best = cpo_eligible.nlargest(1, "packet_tgs_tok_s").iloc[0]
            rows.append(
                {
                    "model": model,
                    "ber": ber,
                    "packet_target_interactivity_per_s": target,
                    "packet_oe_tgs_tok_s": float(oe_best.packet_tgs_tok_s),
                    "packet_cpo_tgs_tok_s": float(cpo_best.packet_tgs_tok_s),
                    "packet_cpo_vs_oe_tgs_pct": 100.0
                    * (
                        float(cpo_best.packet_tgs_tok_s)
                        / float(oe_best.packet_tgs_tok_s)
                        - 1.0
                    ),
                    "packet_oe_point_id": str(oe_best.validation_point_id),
                    "packet_cpo_point_id": str(cpo_best.validation_point_id),
                    "packet_oe_family": str(oe_best.family),
                    "packet_cpo_family": str(cpo_best.family),
                    "surrogate_oe_tgs_tok_s": float(oe_best.tgs_tok_s),
                    "surrogate_cpo_tgs_tok_s": float(cpo_best.tgs_tok_s),
                    "surrogate_gain_on_packet_selected_points_pct": 100.0
                    * (
                        float(cpo_best.tgs_tok_s) / float(oe_best.tgs_tok_s)
                        - 1.0
                    ),
                }
            )
    return pd.DataFrame(rows)


def plot_validation(headlines: pd.DataFrame, output: Path) -> None:
    expected = {
        (model, ber)
        for model in MODELS
        for ber in BERS
    }
    available = {
        (str(row.model), float(row.ber))
        for row in headlines.itertuples(index=False)
    }
    if headlines.empty or not all(
        any(model == item[0] and np.isclose(ber, item[1]) for model, ber in available)
        for item in expected
    ):
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.0), sharey=True)
    width = 0.34
    x = np.arange(len(MODELS))
    for axis, ber in zip(axes, BERS):
        subset = headlines[np.isclose(headlines.ber, ber)].set_index("model")
        surrogate = [
            subset.loc[model, "surrogate_gain_on_packet_selected_points_pct"]
            for model in MODELS
        ]
        packet = [
            subset.loc[model, "packet_cpo_vs_oe_tgs_pct"] for model in MODELS
        ]
        surrogate_bars = axis.bar(
            x - width / 2,
            surrogate,
            width,
            label="Surrogate",
            color="#8AA7BD",
        )
        packet_bars = axis.bar(
            x + width / 2,
            np.nan_to_num(packet, nan=0.0),
            width,
            label="ProtoBridge",
            color="#C74732",
        )
        axis.axhline(0.0, color="#555555", linewidth=0.6)
        for bar, value in zip(surrogate_bars, surrogate):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.45,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.2,
            )
        for bar, value in zip(packet_bars, packet):
            center = bar.get_x() + bar.get_width() / 2
            if np.isfinite(value):
                offset = 0.45 if value >= 0 else -0.35
                axis.text(
                    center,
                    value + offset,
                    f"{value:.1f}",
                    ha="center",
                    va="bottom" if value >= 0 else "top",
                    fontsize=6.2,
                    fontweight="bold",
                )
            else:
                axis.plot(
                    center,
                    0.0,
                    marker="x",
                    markersize=4.0,
                    markeredgewidth=0.9,
                    color="#C74732",
                )
                axis.text(
                    center,
                    0.8,
                    "no selected\npoint",
                    ha="center",
                    va="bottom",
                    fontsize=5.8,
                )
        axis.set_xticks(x, [MODEL_LABELS[model] for model in MODELS])
        axis.tick_params(axis="x", labelrotation=18, labelsize=7)
        axis.set_title(f"Pre-FEC BER = {ber:.0e}", fontsize=8)
        axis.set_ylim(-1.8, 24.0)
        axis.grid(axis="y", alpha=0.2, linewidth=0.5)
    axes[0].set_ylabel("CPO TGS gain over O/E (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=2,
        frameon=False,
    )
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.25, top=0.73, wspace=0.18)
    fig.savefig(output, bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_packet_hardware_sweep(
    profile_headlines: pd.DataFrame, output: Path
) -> None:
    if profile_headlines.empty:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 5.8,
            "axes.labelsize": 6.0,
            "axes.titlesize": 6.3,
            "xtick.labelsize": 5.2,
            "ytick.labelsize": 5.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    finite = profile_headlines.packet_cpo_vs_oe_tgs_pct.dropna()
    if finite.empty:
        return
    vmin = max(-10.0, min(-1.0, float(finite.min())))
    vmax = max(1.0, float(finite.max()))
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    fig, axes = plt.subplots(2, 3, figsize=(3.45, 2.25))
    image = None
    for ber_index, ber in enumerate(BERS):
        for model_index, model in enumerate(MODELS):
            axis = axes[ber_index, model_index]
            subset = profile_headlines[
                profile_headlines.model.eq(model)
                & np.isclose(profile_headlines.ber, ber)
            ]
            matrix = np.full((3, 3), np.nan)
            for item in subset.itertuples(index=False):
                row = (32, 64, 128).index(int(item.channels))
                column = (200, 400, 800).index(int(item.serdes_gbps))
                matrix[row, column] = item.packet_cpo_vs_oe_tgs_pct
            image = axis.imshow(
                matrix,
                origin="lower",
                aspect="auto",
                cmap="RdYlBu_r",
                norm=norm,
            )
            for row in range(3):
                for column in range(3):
                    value = matrix[row, column]
                    label = "--" if not np.isfinite(value) else f"{value:+.1f}%"
                    axis.text(
                        column,
                        row,
                        label,
                        ha="center",
                        va="center",
                        fontsize=4.3,
                        fontweight="bold" if np.isfinite(value) else "normal",
                    )
            axis.set_xticks(range(3), (200, 400, 800))
            axis.set_yticks(range(3), (32, 64, 128))
            if ber_index == 0:
                axis.set_title(MODEL_LABELS[model], pad=2)
                axis.tick_params(axis="x", labelbottom=False)
            if model_index == 0:
                axis.set_ylabel(
                    rf"BER $10^{{{int(np.log10(ber))}}}$" + "\nChannels",
                    labelpad=2,
                )
            else:
                axis.tick_params(axis="y", labelleft=False)
    fig.supxlabel("SerDes rate (Gb/s)", fontsize=5.8, y=0.12)
    if image is not None:
        color_axis = fig.add_axes([0.22, 0.055, 0.72, 0.022])
        colorbar = fig.colorbar(
            image,
            cax=color_axis,
            orientation="horizontal",
            extend="min" if float(finite.min()) < vmin else "neither",
        )
        colorbar.set_label(
            "CPO TGS change from O/E (%)",
            fontsize=5.4,
            labelpad=0.5,
        )
        colorbar.ax.tick_params(labelsize=4.8, pad=0.5)
    fig.subplots_adjust(
        left=0.18,
        right=0.99,
        bottom=0.25,
        top=0.91,
        hspace=0.18,
        wspace=0.08,
    )
    fig.savefig(output, bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ber_sensitivity_with_packet_checks(
    profile_headlines: pd.DataFrame, source: Path, output: Path
) -> None:
    surrogate_path = source / "best_media_by_ber.csv"
    if profile_headlines.empty or not surrogate_path.exists():
        return
    surrogate = pd.read_csv(surrogate_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 7.4,
            "axes.labelsize": 7.7,
            "axes.titlesize": 8.2,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.15))
    for axis, model in zip(axes, MODELS):
        model_surrogate = surrogate[
            surrogate.model.eq(model)
            & surrogate.media_policy.eq("cpo_full_optical")
        ].sort_values("ber")
        axis.plot(
            model_surrogate.ber,
            model_surrogate.gain_over_case1_oe_pct,
            color="#C74732",
            linewidth=1.0,
            marker="o",
            markersize=2.5,
            label="Surrogate screen",
        )
        packet_rows = profile_headlines[
            profile_headlines.model.eq(model)
        ].dropna(subset=["packet_cpo_vs_oe_tgs_pct"])
        best_rows = []
        for _, group in packet_rows.groupby("ber", sort=True):
            best_rows.append(
                group.nlargest(1, "packet_cpo_vs_oe_tgs_pct").iloc[0]
            )
        if best_rows:
            packet = pd.DataFrame(best_rows).sort_values("ber")
            axis.scatter(
                packet.ber,
                packet.packet_cpo_vs_oe_tgs_pct,
                marker="D",
                s=22,
                facecolor="#202020",
                edgecolor="white",
                linewidth=0.4,
                zorder=4,
                label="ProtoBridge rerank",
            )
        available_bers = {
            float(value)
            for value in packet_rows.ber.unique()
            if np.isfinite(value)
        }
        for ber in BERS:
            if any(np.isclose(ber, value) for value in available_bers):
                continue
            axis.scatter(
                [ber],
                [0.0],
                marker="x",
                s=24,
                color="#202020",
                linewidth=1.0,
                zorder=5,
                label="Target not reached",
            )
            axis.annotate(
                "no target",
                (ber, 0.0),
                xytext=(-3, 5),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=5.2,
            )
        axis.axhline(
            0.0,
            color="#356A91",
            linewidth=0.8,
            linestyle="--",
            label="O/E baseline",
        )
        axis.set_xscale("log")
        axis.set_title(MODEL_LABELS[model])
        axis.set_xlabel("Pre-FEC BER")
        axis.grid(True, alpha=0.22, linewidth=0.5)
    axes[0].set_ylabel("TGS change from O/E (%)")
    legend_items = {}
    for axis in axes:
        handles, labels = axis.get_legend_handles_labels()
        legend_items.update(zip(labels, handles))
    fig.legend(
        list(legend_items.values()),
        list(legend_items.keys()),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=len(legend_items),
        frameon=False,
    )
    fig.text(0.005, 0.965, "(b)", fontsize=8.2, fontweight="bold", va="top")
    fig.subplots_adjust(
        left=0.08,
        right=0.995,
        bottom=0.22,
        top=0.76,
        wspace=0.30,
    )
    fig.savefig(output, bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(
    output: Path,
    selected: pd.DataFrame,
    task_summary: pd.DataFrame,
    points: pd.DataFrame,
    profile_headlines: pd.DataFrame,
) -> None:
    completed = task_summary[task_summary.status.eq("ok")]
    scaled_tasks = int(
        task_summary.validation_mode.eq("scaled-ring-alltoall").sum()
    )
    lines = [
        "# Case Study II CPO Packet Validation",
        "",
        "## Scope",
        "",
        "This experiment validates the O/E and all nine CPO endpoint-profile "
        "frontier regions at pre-FEC BER 1e-9 and 1e-3. For each model, BER, "
        "and endpoint, the selected set contains the reported point, nearby "
        "eligible alternatives, the closest point below the interactivity "
        "target, and the maximum-interactivity point. "
        "Each communication operation runs through the same ProtoBridge "
        "packet path used by the paper's simulator evaluation.",
        "",
        f"- Selected serving points: {len(selected)}",
        f"- Unique packet tasks: {len(task_summary)}",
        f"- Completed packet tasks: {len(completed)}",
        "- Packet size for flow-control and retransmission accounting: "
        f"{CHUNK_BYTES // 1024} KiB.",
        "- Full-optical CPO links use the selected BER, FEC profile, "
        "retransmission strategy, and retransmission-buffer capacity.",
        f"- {scaled_tasks} high-rank ring All-to-All tasks use 128-rank "
        "packet runs and scale the post-startup latency by the ratio of "
        "summed ring-hop work; all other tasks run at their target rank count.",
        "- Reduced O/E communicators are simulated as electrical paths. "
        "The 1024-rank O/E topology contains a small optical fraction that "
        "the current direct-topology builder cannot tag per edge.",
        "- Remote KV movement remains at its existing analytical timing; "
        "the packet checks cover the CPO-dependent collective operations.",
        "",
        "## Result",
        "",
    ]
    if profile_headlines.empty:
        lines.append("The packet runs did not produce a complete matched comparison.")
    else:
        for (model, ber), group in profile_headlines.groupby(
            ["model", "ber"], sort=True
        ):
            finite = group.dropna(subset=["packet_cpo_vs_oe_tgs_pct"])
            if not finite.empty:
                row = finite.nlargest(1, "packet_cpo_vs_oe_tgs_pct").iloc[0]
                lines.append(
                    f"- {MODEL_LABELS[model]}, BER {ber:.0e}: "
                    f"{int(row.channels)} x {int(row.serdes_gbps)}-Gb/s CPO "
                    f"changes TGS by {row.packet_cpo_vs_oe_tgs_pct:+.2f}% "
                    "at 60% of the packet-derived O/E interactivity knee."
                )
            else:
                lines.append(
                    f"- {MODEL_LABELS[model]}, BER {ber:.0e}: "
                    "no validated CPO point reaches the packet-derived target."
                )
    complete_points = points[points.validation_status.eq("complete")]
    if not complete_points.empty:
        lines.extend(
            [
                "",
                f"Median point-level TGS error is "
                f"{complete_points.tgs_absolute_percentage_error.median():.2f}%; "
                f"the maximum is "
                f"{complete_points.tgs_absolute_percentage_error.max():.2f}%.",
            ]
        )
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="ascii")


def table_directories(output: Path, paper_output: Path | None) -> tuple[Path, ...]:
    directories = (output,)
    if paper_output is not None and paper_output.resolve() != output.resolve():
        directories += (paper_output,)
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    return directories


def write_outputs(
    output: Path,
    paper_output: Path | None,
    source: Path,
    selected: pd.DataFrame,
    prepared: pd.DataFrame,
    tasks: dict[str, dict[str, object]],
    mappings: pd.DataFrame,
    results: dict[str, dict[str, object]],
    figure: Path,
) -> dict[str, object]:
    run_rows = []
    for task_id, task in tasks.items():
        for seed_text, command in task["commands"].items():
            run_id = stable_id({"task_id": task_id, "seed": int(seed_text)})
            result = results.get(run_id, {})
            run_rows.append(
                {
                    "run_id": run_id,
                    "task_id": task_id,
                    "seed": int(seed_text),
                    "status": result.get("status", "pending"),
                    "simulator_status": result.get("simulator_status", ""),
                    "sim_time_us": result.get("sim_time_us", np.nan),
                    "wall_seconds": result.get("wall_seconds", np.nan),
                    "retransmitted_packets": result.get(
                        "retransmittedPackets", np.nan
                    ),
                    "retry_buffer_overflows": result.get(
                        "retryBufferOverflows", np.nan
                    ),
                    "retry_misses": result.get("retryMisses", np.nan),
                    "source_reloads": result.get("retrySourceReloads", np.nan),
                    "permanent_losses": result.get("permanentLosses", np.nan),
                    "fec_correctable": result.get("fecCorrectable", np.nan),
                    "fec_uncorrectable": result.get("fecUncorrectable", np.nan),
                    "command": json.dumps(command),
                }
            )
    run_frame = pd.DataFrame(run_rows)
    summary_rows = []
    for task_id, task in tasks.items():
        group = run_frame[run_frame.task_id.eq(task_id)]
        successful = group[group.status.eq("ok")]
        row = {key: value for key, value in task.items() if key != "commands"}
        row.update(
            {
                "status": (
                    "ok"
                    if len(successful) == len(group) and len(group) > 0
                    else "incomplete"
                ),
                "successful_seeds": len(successful),
                "total_seeds": len(group),
                "median_sim_time_us": (
                    float(successful.sim_time_us.median())
                    if not successful.empty
                    else np.nan
                ),
                "mean_sim_time_us": (
                    float(successful.sim_time_us.mean())
                    if not successful.empty
                    else np.nan
                ),
            }
        )
        median_us = row["median_sim_time_us"]
        if np.isfinite(median_us):
            startup_us = 15.0
            scale = float(task.get("participant_scale_factor", 1.0))
            row["effective_sim_time_us"] = (
                startup_us + max(0.0, median_us - startup_us) * scale
            )
        else:
            row["effective_sim_time_us"] = np.nan
        summary_rows.append(row)
    task_summary = pd.DataFrame(summary_rows)
    adjusted = packet_adjusted_points(
        selected, prepared, mappings, task_summary
    )
    profile_headlines = validated_profile_headlines(adjusted)
    headlines = validated_headlines(adjusted)

    frames = {
        "selected_points.csv": selected,
        "candidate_base.csv": prepared,
        "operation_map.csv": mappings,
        "raw_runs.csv": run_frame,
        "task_summary.csv": task_summary,
        "packet_adjusted_points.csv": adjusted,
        "profile_headline_comparison.csv": profile_headlines,
        "headline_comparison.csv": headlines,
    }
    for directory in table_directories(output, paper_output):
        for name, frame in frames.items():
            frame.to_csv(directory / name, index=False)
    plot_validation(headlines, figure)
    plot_packet_hardware_sweep(profile_headlines, HARDWARE_FIGURE)
    plot_ber_sensitivity_with_packet_checks(
        profile_headlines, source, BER_FIGURE
    )
    write_report(
        output,
        selected,
        task_summary,
        adjusted,
        profile_headlines,
    )
    summary = {
        "selected_points": len(selected),
        "unique_tasks": len(tasks),
        "runs": len(run_frame),
        "completed_runs": int(run_frame.status.eq("ok").sum()),
        "completed_points": int(adjusted.validation_status.eq("complete").sum()),
        "profile_headline_rows": len(profile_headlines),
        "headline_rows": len(headlines),
        "model_version": cpo.CASE2_MODEL_VERSION,
    }
    atomic_json(output / "summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--paper-output", type=Path, help="Also export tables to this directory")
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--retry-timeout", type=int, default=1800)
    parser.add_argument("--max-runs", type=int, default=0)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not NATIVE.exists():
        raise FileNotFoundError(f"native simulator is missing: {NATIVE}")
    output = args.output_dir.resolve()
    paper_output = args.paper_output
    log_dir = output / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    selected = select_frontier_points(args.source.resolve())
    prepared, specs = regenerate_candidates(selected)
    tasks, mappings = build_tasks(
        selected,
        prepared,
        specs,
        tuple(sorted(set(args.seeds))),
    )
    checkpoint_path = output / "checkpoint.json"
    results = {} if args.force else load_checkpoint(checkpoint_path)
    valid_run_ids = {
        stable_id({"task_id": task_id, "seed": int(seed)})
        for task_id, task in tasks.items()
        for seed in task["commands"]
    }
    results = {
        run_id: result
        for run_id, result in results.items()
        if run_id in valid_run_ids
    }
    summary = write_outputs(
        output,
        paper_output,
        args.source.resolve(),
        selected,
        prepared,
        tasks,
        mappings,
        results,
        args.figure.resolve(),
    )
    print(
        f"prepared {len(selected)} points, {len(tasks)} tasks, "
        f"{len(valid_run_ids)} seeded runs",
        flush=True,
    )
    if args.prepare_only:
        print(json.dumps(summary, indent=2), flush=True)
        return 0

    runs = []
    for task_id, task in tasks.items():
        for seed_text, command in task["commands"].items():
            run_id = stable_id({"task_id": task_id, "seed": int(seed_text)})
            if (
                not args.force
                and results.get(run_id, {}).get("status") in TERMINAL
            ):
                continue
            runs.append(
                {
                    "run_id": run_id,
                    "task_id": task_id,
                    "seed": int(seed_text),
                    "command": command,
                }
            )
    runs.sort(key=lambda run: run["run_id"])
    if args.max_runs > 0:
        runs = runs[: args.max_runs]
    print(f"running {len(runs)} ns-3 jobs with {args.workers} workers", flush=True)
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                run_once,
                run,
                args.timeout,
                args.retry_timeout,
                str(log_dir),
            ): run
            for run in runs
        }
        for future in as_completed(futures):
            result = future.result()
            results[str(result["run_id"])] = result
            completed += 1
            if completed % 10 == 0 or completed == len(futures):
                atomic_json(checkpoint_path, results)
            if completed == 1 or completed % 100 == 0 or completed == len(futures):
                summary = write_outputs(
                    output,
                    paper_output,
                    args.source.resolve(),
                    selected,
                    prepared,
                    tasks,
                    mappings,
                    results,
                    args.figure.resolve(),
                )
                print(
                    f"[{completed}/{len(futures)}] "
                    f"{result['status']} sim={result['sim_time_us']:.3f} us; "
                    f"points={summary['completed_points']}/{len(selected)}",
                    flush=True,
                )
    summary = write_outputs(
        output,
        paper_output,
        args.source.resolve(),
        selected,
        prepared,
        tasks,
        mappings,
        results,
        args.figure.resolve(),
    )
    (output / "DONE").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="ascii"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
