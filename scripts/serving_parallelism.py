#!/usr/bin/env python3
"""SGLang-style context parallelism and DeepEP scheduling for serving DSE."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

from serving_roofline import ModelProfile, pipelined_makespan_us


REPO = Path(__file__).resolve().parents[1]
PROFILE_PATH = REPO / "configs/serving_parallelism/sglang-h200.json"


@dataclass(frozen=True)
class ParallelVariant:
    pcp: int
    dcp: int
    moe_backend: str

    @property
    def label(self) -> str:
        suffix = f"pcp{self.pcp}_dcp{self.dcp}"
        if self.moe_backend == "deepep":
            suffix += "_deepep"
        return suffix


def load_parallelism_profile(path: Path = PROFILE_PATH) -> dict[str, object]:
    return json.loads(path.read_text(encoding="ascii"))


def _candidate_cp_sizes(
    group_size: int,
    attention_heads: int,
    configured_sizes: list[int],
) -> list[int]:
    """Return legal CP sizes without inventing ranks outside the TP group.

    Context-parallel ranks subdivide the configured TP group. The remaining
    attention-TP width must not exceed the model's query-head count.
    """
    group_size = max(1, int(group_size))
    legal = [
        int(size)
        for size in configured_sizes
        if size >= 1
        and group_size % int(size) == 0
        and group_size // int(size) <= max(1, attention_heads)
    ]
    if legal:
        return sorted(set(legal))

    # Keep the search executable for unusual non-power-of-two groups by using
    # the smallest divisor that satisfies the attention-head limit.
    minimum = max(1, math.ceil(group_size / max(1, attention_heads)))
    fallback = next(
        (size for size in range(minimum, group_size + 1) if group_size % size == 0),
        group_size,
    )
    return [fallback]


def _candidate_dcp_sizes(
    group_size: int,
    profile: ModelProfile,
    configured_sizes: list[int],
) -> list[int]:
    """Return DCP groups that contain replicas of the same KV shard."""
    group_size = max(1, int(group_size))
    kv_shards = min(group_size, max(1, profile.kv_head_partitions))
    replicas_per_kv_shard = max(1, group_size // kv_shards)
    legal = [
        int(size)
        for size in configured_sizes
        if size >= 1
        and group_size % int(size) == 0
        and replicas_per_kv_shard % int(size) == 0
    ]
    return sorted(set(legal)) or [1]


def parallel_variants(
    strategy: dict[str, int],
    profile: ModelProfile,
    config: dict[str, object] | None = None,
    has_moe_exchange: bool | None = None,
    include_moe_baseline: bool = False,
) -> list[ParallelVariant]:
    """Enumerate PCP, DCP, and MoE-backend choices for one base strategy."""
    config = config or load_parallelism_profile()
    pcp_config = config["prefill_context_parallel"]
    dcp_config = config["decode_context_parallel"]
    pcp_sizes = _candidate_cp_sizes(
        int(strategy["tp_p"]),
        profile.attention_heads,
        [int(value) for value in pcp_config["candidate_sizes"]],
    )
    dcp_sizes = _candidate_dcp_sizes(
        int(strategy["tp_d"]),
        profile,
        [int(value) for value in dcp_config["candidate_sizes"]],
    )
    if has_moe_exchange is None:
        has_moe_exchange = int(strategy["ep"]) > 1
    if has_moe_exchange:
        backends = ["none", "deepep"] if include_moe_baseline else ["deepep"]
    else:
        backends = ["none"]
    return [
        ParallelVariant(pcp=pcp, dcp=dcp, moe_backend=backend)
        for pcp in pcp_sizes
        for dcp in dcp_sizes
        for backend in backends
    ]


def deepep_microbatches(
    phase: str,
    tokens: int,
    batch: int,
    config: dict[str, object] | None = None,
) -> int:
    """Resolve the explicit normal-mode or low-latency overlap depth."""
    config = config or load_parallelism_profile()
    deep_ep = config["deepep"]
    if phase == "prefill":
        chunk_tokens = max(1, int(deep_ep["prefill_chunk_tokens"]))
        return min(
            int(deep_ep["prefill_max_chunks"]),
            max(1, math.ceil(max(1, tokens) / chunk_tokens)),
        )
    if phase == "decode":
        return min(max(1, int(batch)), int(deep_ep["decode_microbatches"]))
    raise ValueError(f"unknown DeepEP phase {phase}")


def deepep_makespan_us(
    nonexpert_compute_us: float,
    expert_compute_us: float,
    dispatch_us: float,
    combine_us: float,
    microbatches: int,
) -> float:
    """Pipeline independent compute, dispatch, expert compute, and combine.

    The ordered stages preserve the dispatch-before-expert and
    expert-before-combine dependencies. Multiple token chunks or decode
    microbatches expose the overlap supported by DeepEP's asynchronous event
    interface; a single item reduces exactly to serialized execution.
    """
    return pipelined_makespan_us(
        [nonexpert_compute_us, dispatch_us, expert_compute_us, combine_us],
        max(1, int(microbatches)),
    )
