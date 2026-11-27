#!/usr/bin/env python3
"""Roofline compute and memory-residency model for serving studies.

The packet simulator supplies communication time.  This module supplies the
parts that were previously missing from the serving metrics: transformer
compute, HBM capacity, overflow service, and dependency-safe overlap.

H200 SXM remains the default profile.  Case Study II selects GB200 explicitly.
Model weights occupy FP8 storage, matching the existing long-context memory
model; activations and KV cache remain BF16.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO / "configs/model_configs"

WEIGHT_BYTES = 1.0
ACTIVATION_BYTES = 2.0
DECODE_TOKENS = 128
TGS_UNIT = "tokens/GPU/s"
INTERACTIVITY_UNIT = "tokens/s"

# The GB200 product page reports two-GPU Superchip totals.  The values below
# use the per-GPU half: 2.5 PFLOP/s dense BF16, 186 GB HBM, and 8 TB/s HBM
# bandwidth.  Grace memory is shared by the two GPUs; the profile assigns each
# GPU an equal 240-GB, 256-GB/s share.  Its latency remains an architectural
# assumption because NVIDIA does not publish a load-to-use value.
@dataclass(frozen=True)
class HardwareProfile:
    name: str
    peak_dense_bf16_tflops: float
    compute_efficiency: float
    hbm_bytes_per_s: float
    hbm_gb: float
    scaleup_bidirectional_gbytes_per_s: float
    host_dram_bw_gbytes_per_s: float
    host_dram_latency_us: float
    host_dram_capacity_gb: float

    @property
    def effective_flops(self) -> float:
        return (
            self.peak_dense_bf16_tflops
            * self.compute_efficiency
            * 1e12
        )


HARDWARE_PROFILES = {
    "h200": HardwareProfile(
        name="h200",
        peak_dense_bf16_tflops=989.0,
        compute_efficiency=0.55,
        hbm_bytes_per_s=4_800.0 * 1e9,
        hbm_gb=141.0,
        scaleup_bidirectional_gbytes_per_s=900.0,
        host_dram_bw_gbytes_per_s=64.0,
        host_dram_latency_us=2.0,
        host_dram_capacity_gb=256.0,
    ),
    "gb200": HardwareProfile(
        name="gb200",
        peak_dense_bf16_tflops=2_500.0,
        compute_efficiency=0.55,
        hbm_bytes_per_s=8_000.0 * 1e9,
        hbm_gb=186.0,
        scaleup_bidirectional_gbytes_per_s=1_800.0,
        host_dram_bw_gbytes_per_s=256.0,
        host_dram_latency_us=2.0,
        host_dram_capacity_gb=240.0,
    ),
}


def configure_hardware_profile(name: str) -> HardwareProfile:
    """Select the per-GPU compute and memory profile for subsequent calls."""
    try:
        profile = HARDWARE_PROFILES[name]
    except KeyError as error:
        raise ValueError(f"unknown hardware profile {name}") from error

    global ACTIVE_HARDWARE_PROFILE
    global GPU_EFFECTIVE_FLOPS, GPU_HBM_BYTES_PER_S, GPU_HBM_GB
    global GPU_SCALEUP_BIDIRECTIONAL_GBYTES_PER_S
    global HOST_DRAM_BW_GBPS, HOST_DRAM_LATENCY_US, HOST_DRAM_CAPACITY_GB
    ACTIVE_HARDWARE_PROFILE = profile
    GPU_EFFECTIVE_FLOPS = profile.effective_flops
    GPU_HBM_BYTES_PER_S = profile.hbm_bytes_per_s
    GPU_HBM_GB = profile.hbm_gb
    GPU_SCALEUP_BIDIRECTIONAL_GBYTES_PER_S = (
        profile.scaleup_bidirectional_gbytes_per_s
    )
    HOST_DRAM_BW_GBPS = profile.host_dram_bw_gbytes_per_s
    HOST_DRAM_LATENCY_US = profile.host_dram_latency_us
    HOST_DRAM_CAPACITY_GB = profile.host_dram_capacity_gb
    return profile


ACTIVE_HARDWARE_PROFILE = HARDWARE_PROFILES["h200"]
GPU_EFFECTIVE_FLOPS = ACTIVE_HARDWARE_PROFILE.effective_flops
GPU_HBM_BYTES_PER_S = ACTIVE_HARDWARE_PROFILE.hbm_bytes_per_s
GPU_HBM_GB = ACTIVE_HARDWARE_PROFILE.hbm_gb
GPU_SCALEUP_BIDIRECTIONAL_GBYTES_PER_S = (
    ACTIVE_HARDWARE_PROFILE.scaleup_bidirectional_gbytes_per_s
)


def time_per_output_token_us(
    decode_time_us: float,
    output_tokens: float,
) -> float:
    """Return the mean time per output token in microseconds."""
    if decode_time_us <= 0 or output_tokens <= 0:
        return math.inf
    return decode_time_us / output_tokens


def interactivity_from_tpot_us(tpot_us: float) -> float:
    """Return reciprocal TPOT in generated tokens per second."""
    if tpot_us <= 0 or not math.isfinite(tpot_us):
        return 0.0
    return 1e6 / tpot_us


def token_generation_speed_per_gpu(
    replicas: float,
    batch: float,
    output_tokens: float,
    decode_time_us: float,
    num_gpus: float,
) -> float:
    """Return generated tokens per GPU per second for the whole system."""
    if decode_time_us <= 0 or num_gpus <= 0:
        return 0.0
    return (
        replicas
        * batch
        * output_tokens
        * 1e6
        / (decode_time_us * num_gpus)
    )

# The default H200 host-memory values match ``memory_hierarchy.py``.  Calling
# ``configure_hardware_profile`` replaces them with the selected platform's
# values.  The SSD fallback remains the Micron 7450 E1.S PRO specification.
HOST_DRAM_BW_GBPS = ACTIVE_HARDWARE_PROFILE.host_dram_bw_gbytes_per_s
HOST_DRAM_LATENCY_US = ACTIVE_HARDWARE_PROFILE.host_dram_latency_us
HOST_DRAM_CAPACITY_GB = ACTIVE_HARDWARE_PROFILE.host_dram_capacity_gb
SSD_BW_GBPS = 6.8
SSD_LATENCY_US = 80.0
SSD_CAPACITY_GB = 3840.0

# Hugging Face safetensors metadata.total_size, expressed as BF16 bytes.
MODEL_WEIGHT_BF16_BYTES = {
    "deepseek-v3": 1_369_062_772_000,
    "glm-5.2": 1_506_659_919_872,
    "qwen3-235b": 470_187_269_120,
}


@dataclass(frozen=True)
class ModelProfile:
    name: str
    layers: int
    dense_layers: int
    hidden: int
    vocab: int
    num_experts: int
    top_k: int
    attention_heads: int
    qk_dim: int
    value_dim: int
    kv_head_partitions: int
    sparse_top_k: int | None
    dsa_indexer_layers: int
    indexer_heads: int
    indexer_head_dim: int
    uses_mla: bool
    compressed_kv_per_token_bytes: float
    indexer_kv_per_token_bytes: float
    kv_per_token_bytes: float
    attention_weight_params: float
    nonexpert_weight_params: float
    routed_expert_weight_params: float
    active_nonexpert_layer_params: float
    active_routed_expert_params: float
    output_head_params: float

    @property
    def sparse_layers(self) -> int:
        return self.layers if self.sparse_top_k else 0

    @property
    def dense_attention_layers(self) -> int:
        return 0 if self.sparse_top_k else self.layers


@dataclass(frozen=True)
class RooflineResult:
    latency_us: float
    compute_bound_us: float
    hbm_bound_us: float
    flops: float
    hbm_bytes: float
    nonexpert_latency_us: float
    expert_latency_us: float
    nonexpert_compute_us: float
    expert_compute_us: float
    nonexpert_hbm_us: float
    expert_hbm_us: float


@dataclass(frozen=True)
class ChunkedPrefillResult:
    roofline: RooflineResult
    chunks_per_request: int
    total_chunks: int


@dataclass(frozen=True)
class Residency:
    nonexpert_weight_gb: float
    expert_weight_gb: float
    kv_gb: float
    nonexpert_overflow_gb: float
    expert_overflow_gb: float
    dense_kv_overflow_gb: float
    sparse_kv_overflow_gb: float

    @property
    def total_gb(self) -> float:
        return self.nonexpert_weight_gb + self.expert_weight_gb + self.kv_gb

    @property
    def overflow_gb(self) -> float:
        return (
            self.nonexpert_overflow_gb
            + self.expert_overflow_gb
            + self.kv_overflow_gb
        )

    @property
    def kv_overflow_gb(self) -> float:
        return self.dense_kv_overflow_gb + self.sparse_kv_overflow_gb


@dataclass(frozen=True)
class RemoteMemoryResult:
    latency_us: float
    pool_latency_us: float
    host_latency_us: float
    pool_storage_gb: float
    host_storage_gb_per_gpu: float
    feasible: bool
    service: str
    pool_transfer_gb: float = 0.0
    pool_bandwidth_gbps: float = 0.0


@dataclass(frozen=True)
class PoolPlacement:
    """Shared-pool placement used by both prefill and decode."""

    expert_fraction: float = 0.0
    dense_kv_fraction: float = 0.0
    sparse_kv_fraction: float = 0.0
    storage_gb: float = 0.0
    required_gb: float = 0.0
    pooled_kv_gb: float = 0.0
    unique_kv_gb: float = 0.0

    def fraction(self, component: str) -> float:
        if component == "expert":
            return self.expert_fraction
        if component == "kv_dense":
            return self.dense_kv_fraction
        if component == "kv_sparse":
            return self.sparse_kv_fraction
        return 0.0

    @property
    def kv_handoff_fraction(self) -> float:
        if self.unique_kv_gb <= 0:
            return 0.0
        return min(1.0, self.pooled_kv_gb / self.unique_kv_gb)


def couple_pool_and_communication(
    communication_us: float,
    memory: RemoteMemoryResult,
    fabric_bandwidth_gbps: float,
    collective_weight: float = 0.7,
    memory_weight: float = 0.2,
) -> tuple[float, float]:
    """Couple communication and scale-up pool traffic on a shared fabric."""
    if (
        communication_us <= 0
        or memory.pool_transfer_gb <= 0
        or fabric_bandwidth_gbps <= 0
    ):
        return communication_us, memory.latency_us

    communication_work_us = communication_us
    memory_work_us = (
        memory.pool_transfer_gb / fabric_bandwidth_gbps * 1e6
    )
    if memory_work_us <= 0:
        return communication_us, memory.latency_us

    active_weight = collective_weight + memory_weight
    if active_weight <= 0:
        return communication_us, memory.latency_us
    collective_share = collective_weight / active_weight
    memory_share = memory_weight / active_weight
    offered_fraction = min(
        1.0,
        memory.pool_bandwidth_gbps / fabric_bandwidth_gbps,
    )
    if offered_fraction < memory_share:
        shared_memory = max(offered_fraction, 1e-12)
        shared_collective = 1.0 - shared_memory
    else:
        shared_memory = memory_share
        shared_collective = collective_share

    communication_first = (
        communication_work_us / shared_collective
        <= memory_work_us / shared_memory
    )
    if communication_first:
        communication_done_us = communication_work_us / shared_collective
        memory_done_us = (
            communication_done_us
            + memory_work_us
            - shared_memory * communication_done_us
        )
    else:
        memory_done_us = memory_work_us / shared_memory
        communication_done_us = (
            memory_done_us
            + communication_work_us
            - shared_collective * memory_done_us
        )

    memory_extra_us = max(0.0, memory_done_us - memory_work_us)
    return communication_done_us, memory.latency_us + memory_extra_us


def _attention_params(config: dict[str, object]) -> float:
    hidden = int(config["hidden_size"])
    heads = int(config["num_attention_heads"])
    q_lora = config.get("q_lora_rank")
    if q_lora:
        q_lora = int(q_lora)
        kv_lora = int(config["kv_lora_rank"])
        nope = int(config.get("qk_nope_head_dim", 0))
        rope = int(config.get("qk_rope_head_dim", 0))
        value = int(config.get("v_head_dim", nope + rope))
        return float(
            hidden * q_lora
            + q_lora * heads * (nope + rope)
            + hidden * (kv_lora + rope)
            + kv_lora * heads * (nope + value)
            + heads * value * hidden
        )

    head_dim = int(config["head_dim"])
    kv_heads = int(config.get("num_key_value_heads", heads))
    return float(
        hidden * heads * head_dim
        + 2 * hidden * kv_heads * head_dim
        + heads * head_dim * hidden
    )


def _dsa_indexer_params(config: dict[str, object]) -> tuple[int, float]:
    """Return the number and parameter count of full DSA indexers."""
    if not config.get("index_topk"):
        return 0, 0.0
    indexer_types = config.get("indexer_types")
    if indexer_types:
        indexer_layers = sum(kind == "full" for kind in indexer_types)
    else:
        indexer_layers = int(config["num_hidden_layers"])
    hidden = int(config["hidden_size"])
    q_lora = int(config.get("q_lora_rank") or hidden)
    indexer_heads = int(config["index_n_heads"])
    indexer_dim = int(config["index_head_dim"])
    per_indexer = (
        q_lora * indexer_heads * indexer_dim
        + hidden * indexer_dim
        + hidden * indexer_heads
    )
    return indexer_layers, float(indexer_layers * per_indexer)


@lru_cache(maxsize=None)
def load_model_profile(model: str) -> ModelProfile:
    config = json.loads((MODEL_DIR / model / "config.json").read_text())
    hidden = int(config["hidden_size"])
    layers = int(config["num_hidden_layers"])
    vocab = int(config.get("vocab_size", 0))
    dense_layers = int(config.get("first_k_dense_replace") or 0)
    num_experts = int(
        config.get("n_routed_experts") or config.get("num_experts") or 1
    )
    top_k = int(config.get("num_experts_per_tok") or 8)
    shared_experts = int(config.get("n_shared_experts") or 0)
    moe_layers = layers - dense_layers

    attention_per_layer = _attention_params(config)
    dsa_indexer_layers, dsa_indexer_params = _dsa_indexer_params(config)
    dense_mlp_per_layer = float(
        3 * hidden * int(config.get("intermediate_size", 4 * hidden))
    )
    expert_per_layer = float(
        3 * hidden * int(config.get("moe_intermediate_size", 4 * hidden))
    )
    router_per_layer = float(hidden * num_experts) if num_experts > 1 else 0.0
    embedding = float(hidden * vocab)
    output_head = embedding

    routed_total = moe_layers * num_experts * expert_per_layer
    shared_total = moe_layers * shared_experts * expert_per_layer
    nonexpert_total = (
        embedding
        + output_head
        + layers * attention_per_layer
        + dsa_indexer_params
        + dense_layers * dense_mlp_per_layer
        + shared_total
        + moe_layers * router_per_layer
    )
    raw_total = nonexpert_total + routed_total
    if raw_total <= 0:
        raise ValueError(f"invalid parameter decomposition for {model}")

    authoritative_params = MODEL_WEIGHT_BF16_BYTES[model] / 2.0
    scale = authoritative_params / raw_total

    active_nonexpert = (
        layers * attention_per_layer
        + dsa_indexer_params
        + dense_layers * dense_mlp_per_layer
        + shared_total
        + moe_layers * router_per_layer
    ) * scale
    active_expert = routed_total * (top_k / max(1, num_experts)) * scale

    if config.get("kv_lora_rank"):
        kv_width = int(config["kv_lora_rank"]) + int(
            config.get("qk_rope_head_dim", 0)
        )
        compressed_kv_per_token = layers * kv_width * ACTIVATION_BYTES
        indexer_kv_per_token = (
            dsa_indexer_layers
            * int(config.get("index_head_dim") or 0)
            * ACTIVATION_BYTES
        )
        kv_per_token = compressed_kv_per_token + indexer_kv_per_token
        qk_dim = int(config.get("qk_nope_head_dim", 0)) + int(
            config.get("qk_rope_head_dim", 0)
        )
        value_dim = int(config.get("v_head_dim", qk_dim))
        # MLA stores one compressed latent vector per token on every
        # attention-TP rank. Tensor parallelism does not partition that vector.
        kv_head_partitions = 1
    else:
        kv_heads = int(config.get("num_key_value_heads", config["num_attention_heads"]))
        head_dim = int(config["head_dim"])
        kv_per_token = 2 * layers * kv_heads * head_dim * ACTIVATION_BYTES
        compressed_kv_per_token = kv_per_token
        indexer_kv_per_token = 0.0
        qk_dim = head_dim
        value_dim = head_dim
        # MHA/GQA partitions KV heads until each rank owns one head. Wider TP
        # groups replicate those heads rather than reducing per-rank KV further.
        kv_head_partitions = kv_heads

    return ModelProfile(
        name=model,
        layers=layers,
        dense_layers=dense_layers,
        hidden=hidden,
        vocab=vocab,
        num_experts=num_experts,
        top_k=top_k,
        attention_heads=int(config["num_attention_heads"]),
        qk_dim=qk_dim,
        value_dim=value_dim,
        kv_head_partitions=kv_head_partitions,
        sparse_top_k=(int(config["index_topk"]) if config.get("index_topk") else None),
        dsa_indexer_layers=dsa_indexer_layers,
        indexer_heads=int(config.get("index_n_heads") or 0),
        indexer_head_dim=int(config.get("index_head_dim") or 0),
        uses_mla=bool(config.get("kv_lora_rank")),
        compressed_kv_per_token_bytes=float(compressed_kv_per_token),
        indexer_kv_per_token_bytes=float(indexer_kv_per_token),
        kv_per_token_bytes=float(kv_per_token),
        attention_weight_params=(
            layers * attention_per_layer + dsa_indexer_params
        ) * scale,
        nonexpert_weight_params=nonexpert_total * scale,
        routed_expert_weight_params=routed_total * scale,
        active_nonexpert_layer_params=active_nonexpert,
        active_routed_expert_params=active_expert,
        output_head_params=output_head * scale,
    )


def _causal_sparse_pairs(sequence: int, top_k: int) -> float:
    if sequence <= top_k:
        return sequence * (sequence + 1) / 2.0
    return top_k * (top_k + 1) / 2.0 + (sequence - top_k) * top_k


def _prefill_attention_pairs(
    profile: ModelProfile,
    sequence: int,
    batch: int,
    history_context: int = 0,
) -> float:
    history_context = max(0, int(history_context))
    dense_positions = (
        sequence * history_context + sequence * (sequence + 1) / 2.0
    )
    dense = profile.dense_attention_layers * dense_positions
    sparse = 0.0
    if profile.sparse_layers:
        top_k = int(profile.sparse_top_k)
        sparse_positions = (
            _causal_sparse_pairs(history_context + sequence, top_k)
            - _causal_sparse_pairs(history_context, top_k)
        )
        sparse = profile.sparse_layers * sparse_positions
    return batch * (dense + sparse)


def _decode_attention_pairs(
    profile: ModelProfile, context: int, batch: int, decode_tokens: int
) -> float:
    dense_per_sequence = (
        decode_tokens * context + decode_tokens * (decode_tokens - 1) / 2.0
    )
    dense = profile.dense_attention_layers * dense_per_sequence
    sparse = 0.0
    if profile.sparse_layers:
        sparse = profile.sparse_layers * sum(
            min(context + token, int(profile.sparse_top_k))
            for token in range(decode_tokens)
        )
    return batch * (dense + sparse)


def _prefill_indexer_pairs(
    profile: ModelProfile,
    sequence: int,
    batch: int,
    history_context: int = 0,
) -> float:
    if not profile.dsa_indexer_layers:
        return 0.0
    history_context = max(0, int(history_context))
    positions = sequence * history_context + sequence * (sequence + 1) / 2.0
    return (
        batch
        * profile.dsa_indexer_layers
        * positions
    )


def _decode_indexer_pairs(
    profile: ModelProfile, context: int, batch: int, decode_tokens: int
) -> float:
    if not profile.dsa_indexer_layers:
        return 0.0
    positions = (
        decode_tokens * context
        + decode_tokens * (decode_tokens - 1) / 2.0
    )
    return batch * profile.dsa_indexer_layers * positions


def _indexer_flops(profile: ModelProfile, pairs: float) -> float:
    return (
        2.0
        * profile.indexer_heads
        * profile.indexer_head_dim
        * pairs
    )


def _indexer_score_bytes(profile: ModelProfile, pairs: float) -> float:
    """Traffic for score production and the two TopK score scans."""
    if pairs <= 0:
        return 0.0
    return 3.0 * pairs * ACTIVATION_BYTES


def _pipeline_parallel_efficiency(pp: int, microbatches: int) -> float:
    if pp <= 1:
        return 1.0
    microbatches = max(1, microbatches)
    return pp * microbatches / (microbatches + pp - 1)


def kv_tensor_parallel_shards(profile: ModelProfile, tp: int) -> int:
    """Number of distinct per-token KV shards across a TP group."""
    return min(max(1, int(tp)), max(1, profile.kv_head_partitions))


def _combine_roofline(
    nonexpert_flops: float,
    expert_flops: float,
    nonexpert_hbm_bytes: float,
    expert_hbm_bytes: float,
    nonexpert_parallelism: float,
    expert_parallelism: float,
) -> RooflineResult:
    nonexpert_compute = nonexpert_flops / (
        max(1.0, nonexpert_parallelism) * GPU_EFFECTIVE_FLOPS
    )
    expert_compute = expert_flops / (
        max(1.0, expert_parallelism) * GPU_EFFECTIVE_FLOPS
    )
    nonexpert_memory = nonexpert_hbm_bytes / (
        max(1.0, nonexpert_parallelism) * GPU_HBM_BYTES_PER_S
    )
    expert_memory = expert_hbm_bytes / (
        max(1.0, expert_parallelism) * GPU_HBM_BYTES_PER_S
    )

    latency = max(nonexpert_compute, nonexpert_memory) + max(
        expert_compute, expert_memory
    )
    return RooflineResult(
        latency_us=latency * 1e6,
        compute_bound_us=(nonexpert_compute + expert_compute) * 1e6,
        hbm_bound_us=(nonexpert_memory + expert_memory) * 1e6,
        flops=nonexpert_flops + expert_flops,
        hbm_bytes=nonexpert_hbm_bytes + expert_hbm_bytes,
        nonexpert_latency_us=max(nonexpert_compute, nonexpert_memory) * 1e6,
        expert_latency_us=max(expert_compute, expert_memory) * 1e6,
        nonexpert_compute_us=nonexpert_compute * 1e6,
        expert_compute_us=expert_compute * 1e6,
        nonexpert_hbm_us=nonexpert_memory * 1e6,
        expert_hbm_us=expert_memory * 1e6,
    )


def _combine_component_roofline(
    nonexpert_flops: float,
    expert_flops: float,
    nonexpert_hbm_bytes: float,
    expert_hbm_bytes: float,
    nonexpert_compute_s: float,
    expert_compute_s: float,
    nonexpert_memory_s: float,
    expert_memory_s: float,
) -> RooflineResult:
    """Build a roofline result when components use different sharding rules."""
    return RooflineResult(
        latency_us=(
            max(nonexpert_compute_s, nonexpert_memory_s)
            + max(expert_compute_s, expert_memory_s)
        )
        * 1e6,
        compute_bound_us=(nonexpert_compute_s + expert_compute_s) * 1e6,
        hbm_bound_us=(nonexpert_memory_s + expert_memory_s) * 1e6,
        flops=nonexpert_flops + expert_flops,
        hbm_bytes=nonexpert_hbm_bytes + expert_hbm_bytes,
        nonexpert_latency_us=max(nonexpert_compute_s, nonexpert_memory_s) * 1e6,
        expert_latency_us=max(expert_compute_s, expert_memory_s) * 1e6,
        nonexpert_compute_us=nonexpert_compute_s * 1e6,
        expert_compute_us=expert_compute_s * 1e6,
        nonexpert_hbm_us=nonexpert_memory_s * 1e6,
        expert_hbm_us=expert_memory_s * 1e6,
    )


def prefill_roofline(
    profile: ModelProfile,
    context: int,
    tp: int,
    ep: int = 1,
    pp: int = 1,
    batch: int = 1,
    pcp: int = 1,
    history_context: int = 0,
) -> RooflineResult:
    """Latency of new prefill tokens with an optional resident KV prefix."""
    tp = max(1, int(tp))
    pcp = max(1, int(pcp))
    if tp % pcp:
        raise ValueError(f"prefill CP size {pcp} must divide TP group size {tp}")
    attention_tp = max(1, tp // pcp)
    tokens = batch * context
    attention_pairs = _prefill_attention_pairs(
        profile, context, batch, history_context
    )
    attention_flops = (
        2.0
        * profile.attention_heads
        * (profile.qk_dim + profile.value_dim)
        * attention_pairs
    )
    indexer_pairs = _prefill_indexer_pairs(
        profile, context, batch, history_context
    )
    indexer_flops = _indexer_flops(profile, indexer_pairs)
    nonexpert_flops = (
        2.0 * profile.active_nonexpert_layer_params * tokens
        + 2.0 * profile.output_head_params * batch
        + attention_flops
        + indexer_flops
    )
    expert_flops = 2.0 * profile.active_routed_expert_params * tokens

    # Large prefills normally touch every routed expert at least once.  Weight
    # matrices are loaded once per GEMM, while activation and KV traffic scale
    # with the token count.
    attention_weight_bytes = profile.attention_weight_params * WEIGHT_BYTES
    other_nonexpert_weight_bytes = (
        profile.active_nonexpert_layer_params
        - profile.attention_weight_params
        + profile.output_head_params
    ) * WEIGHT_BYTES
    nonexpert_weight_bytes = attention_weight_bytes + other_nonexpert_weight_bytes
    expert_weight_bytes = profile.routed_expert_weight_params * WEIGHT_BYTES
    activation_bytes = (
        6.0 * tokens * profile.hidden * profile.layers * ACTIVATION_BYTES
    )
    kv_bytes = 2.0 * profile.kv_per_token_bytes * tokens
    indexer_score_bytes = _indexer_score_bytes(profile, indexer_pairs)

    # TTFT follows one microbatch through all pipeline stages, so PP reduces
    # per-stage storage but does not divide single-request latency.
    nonexpert_compute_s = nonexpert_flops / (tp * GPU_EFFECTIVE_FLOPS)
    expert_parallelism = max(1, tp * min(ep, max(1, tokens * profile.top_k)))
    expert_compute_s = expert_flops / (expert_parallelism * GPU_EFFECTIVE_FLOPS)

    # Prefill CP reduces the attention execution group, but it does not reduce
    # persistent KV-cache capacity. The CP all-gather reconstructs the full
    # sequence view, so KV remains sharded by the original TP group.
    kv_tp_shards = kv_tensor_parallel_shards(profile, tp)
    nonexpert_memory_s = (
        attention_weight_bytes / (attention_tp * GPU_HBM_BYTES_PER_S)
        + other_nonexpert_weight_bytes / (tp * GPU_HBM_BYTES_PER_S)
        + activation_bytes / (tp * GPU_HBM_BYTES_PER_S)
        + indexer_score_bytes / (tp * GPU_HBM_BYTES_PER_S)
        + kv_bytes / (kv_tp_shards * GPU_HBM_BYTES_PER_S)
    )
    expert_memory_s = expert_weight_bytes / (
        expert_parallelism * GPU_HBM_BYTES_PER_S
    )
    return _combine_component_roofline(
        nonexpert_flops,
        expert_flops,
        nonexpert_weight_bytes + activation_bytes + indexer_score_bytes + kv_bytes,
        expert_weight_bytes,
        nonexpert_compute_s,
        expert_compute_s,
        nonexpert_memory_s,
        expert_memory_s,
    )


def chunked_prefill_roofline(
    profile: ModelProfile,
    context: int,
    tp: int,
    ep: int = 1,
    pp: int = 1,
    batch: int = 1,
    pcp: int = 1,
    chunk_tokens: int = 8192,
    history_context: int = 0,
) -> ChunkedPrefillResult:
    """Aggregate roofline work for a batch executed as prefill chunks.

    Chunking does not remove token or attention work. It changes the kernel
    granularity, repeats model-weight traffic for each chunk, and exposes
    pipeline overlap when pipeline parallelism is enabled.
    """
    batch = max(1, int(batch))
    pp = max(1, int(pp))
    chunk_tokens = max(1, int(chunk_tokens))
    chunks_per_request = max(1, math.ceil(context / chunk_tokens))
    total_chunks = batch * chunks_per_request

    base = prefill_roofline(
        profile,
        context,
        tp,
        ep,
        pp,
        batch=batch,
        pcp=pcp,
        history_context=history_context,
    )
    tp = max(1, int(tp))
    pcp = max(1, int(pcp))
    attention_tp = max(1, tp // pcp)

    attention_weight_bytes = profile.attention_weight_params * WEIGHT_BYTES
    other_nonexpert_weight_bytes = (
        profile.active_nonexpert_layer_params
        - profile.attention_weight_params
        + profile.output_head_params
    ) * WEIGHT_BYTES
    expert_weight_bytes = profile.routed_expert_weight_params * WEIGHT_BYTES
    nonexpert_weight_service_us = (
        attention_weight_bytes / (attention_tp * GPU_HBM_BYTES_PER_S)
        + other_nonexpert_weight_bytes / (tp * GPU_HBM_BYTES_PER_S)
    ) * 1e6
    expert_parallelism = max(
        1,
        tp * min(max(1, int(ep)), max(1, chunk_tokens * profile.top_k)),
    )
    expert_weight_service_us = (
        expert_weight_bytes / (expert_parallelism * GPU_HBM_BYTES_PER_S)
    ) * 1e6

    repeated_chunks = max(0, total_chunks - 1)
    nonexpert_hbm_us = (
        base.nonexpert_hbm_us
        + repeated_chunks * nonexpert_weight_service_us
    )
    expert_hbm_us = (
        base.expert_hbm_us
        + repeated_chunks * expert_weight_service_us
    )

    # With PP, chunks fill the pipeline and approach one stage's aggregate
    # work in steady state. A single chunk retains the full fill/drain cost.
    pp_factor = (total_chunks + pp - 1) / (total_chunks * pp)
    nonexpert_compute_us = base.nonexpert_compute_us * pp_factor
    expert_compute_us = base.expert_compute_us * pp_factor
    nonexpert_hbm_us *= pp_factor
    expert_hbm_us *= pp_factor
    roofline = RooflineResult(
        latency_us=(
            max(nonexpert_compute_us, nonexpert_hbm_us)
            + max(expert_compute_us, expert_hbm_us)
        ),
        compute_bound_us=(nonexpert_compute_us + expert_compute_us),
        hbm_bound_us=(nonexpert_hbm_us + expert_hbm_us),
        flops=base.flops,
        hbm_bytes=(
            base.hbm_bytes
            + repeated_chunks
            * (attention_weight_bytes + other_nonexpert_weight_bytes)
            + repeated_chunks * expert_weight_bytes
        ),
        nonexpert_latency_us=max(nonexpert_compute_us, nonexpert_hbm_us),
        expert_latency_us=max(expert_compute_us, expert_hbm_us),
        nonexpert_compute_us=nonexpert_compute_us,
        expert_compute_us=expert_compute_us,
        nonexpert_hbm_us=nonexpert_hbm_us,
        expert_hbm_us=expert_hbm_us,
    )
    return ChunkedPrefillResult(
        roofline=roofline,
        chunks_per_request=chunks_per_request,
        total_chunks=total_chunks,
    )


def decode_roofline(
    profile: ModelProfile,
    context: int,
    batch: int,
    tp: int,
    ep: int = 1,
    pp: int = 1,
    decode_tokens: int = DECODE_TOKENS,
    dcp: int = 1,
) -> RooflineResult:
    """Latency for ``decode_tokens`` autoregressive steps on one replica."""
    tp = max(1, int(tp))
    dcp = max(1, int(dcp))
    if tp % dcp:
        raise ValueError(f"decode CP size {dcp} must divide TP group size {tp}")
    token_positions = batch * decode_tokens
    attention_pairs = _decode_attention_pairs(profile, context, batch, decode_tokens)
    attention_flops = (
        2.0
        * profile.attention_heads
        * (profile.qk_dim + profile.value_dim)
        * attention_pairs
    )
    indexer_pairs = _decode_indexer_pairs(
        profile, context, batch, decode_tokens
    )
    indexer_flops = _indexer_flops(profile, indexer_pairs)
    nonexpert_flops = (
        2.0 * profile.active_nonexpert_layer_params * token_positions
        + 2.0 * profile.output_head_params * token_positions
        + attention_flops
        + indexer_flops
    )
    expert_flops = 2.0 * profile.active_routed_expert_params * token_positions

    nonexpert_weight_bytes = (
        profile.active_nonexpert_layer_params + profile.output_head_params
    ) * WEIGHT_BYTES * decode_tokens
    expected_expert_fraction = 1.0 - (
        1.0 - profile.top_k / max(1, profile.num_experts)
    ) ** max(1, batch)
    expert_weight_bytes = (
        profile.routed_expert_weight_params
        * WEIGHT_BYTES
        * expected_expert_fraction
        * decode_tokens
    )
    activation_bytes = (
        6.0
        * token_positions
        * profile.hidden
        * profile.layers
        * ACTIVATION_BYTES
    )
    full_positions = batch * (
        decode_tokens * context
        + decode_tokens * (decode_tokens - 1) / 2.0
    )
    selected_positions = batch * sum(
        min(context + token, int(profile.sparse_top_k))
        if profile.sparse_top_k
        else context + token
        for token in range(decode_tokens)
    )
    kv_bytes = (
        profile.indexer_kv_per_token_bytes * full_positions
        + profile.compressed_kv_per_token_bytes * selected_positions
    )
    indexer_score_bytes = _indexer_score_bytes(profile, indexer_pairs)

    pp_efficiency = _pipeline_parallel_efficiency(pp, batch)
    nonexpert_parallelism = max(1.0, tp * pp_efficiency)
    expert_parallelism = max(
        1.0,
        tp * min(ep, max(1, batch * profile.top_k)) * pp_efficiency,
    )
    nonexpert_compute_s = nonexpert_flops / (
        nonexpert_parallelism * GPU_EFFECTIVE_FLOPS
    )
    expert_compute_s = expert_flops / (
        expert_parallelism * GPU_EFFECTIVE_FLOPS
    )
    # DCP distributes KV positions across ranks that hold the same KV shard.
    # Projection weights and activation traffic retain their original TP
    # sharding; only the context-dependent KV read uses the DCP partition.
    kv_tp_shards = kv_tensor_parallel_shards(profile, tp)
    nonexpert_memory_s = (
        (nonexpert_weight_bytes + activation_bytes + indexer_score_bytes)
        / (nonexpert_parallelism * GPU_HBM_BYTES_PER_S)
        + kv_bytes
        / (kv_tp_shards * dcp * pp_efficiency * GPU_HBM_BYTES_PER_S)
    )
    expert_memory_s = expert_weight_bytes / (
        expert_parallelism * GPU_HBM_BYTES_PER_S
    )
    return _combine_component_roofline(
        nonexpert_flops,
        expert_flops,
        nonexpert_weight_bytes + activation_bytes + indexer_score_bytes + kv_bytes,
        expert_weight_bytes,
        nonexpert_compute_s,
        expert_compute_s,
        nonexpert_memory_s,
        expert_memory_s,
    )


def residency(
    profile: ModelProfile,
    context: int,
    batch: int,
    tp: int,
    ep: int = 1,
    pp: int = 1,
    weight_tp: int | None = None,
    attention_tp: int | None = None,
    kv_tp: int | None = None,
    kv_shards: int = 1,
) -> Residency:
    """Per-GPU persistent model and KV footprint with component-aware sharding."""
    tp = max(1, tp)
    weight_tp = max(1, int(weight_tp if weight_tp is not None else tp))
    attention_tp = max(
        1, int(attention_tp if attention_tp is not None else weight_tp)
    )
    kv_tp = max(1, int(kv_tp if kv_tp is not None else tp))
    kv_shards = max(1, int(kv_shards))
    ep = max(1, ep)
    pp = max(1, pp)
    other_nonexpert_params = (
        profile.nonexpert_weight_params - profile.attention_weight_params
    )
    nonexpert = (
        (
            profile.attention_weight_params / attention_tp
            + other_nonexpert_params / weight_tp
        )
        * WEIGHT_BYTES
        / pp
        / 1e9
    )
    expert = (
        profile.routed_expert_weight_params
        * WEIGHT_BYTES
        / (tp * ep * pp)
        / 1e9
    )
    kv_divisor = (
        kv_tensor_parallel_shards(profile, kv_tp) * pp * kv_shards * 1e9
    )
    dense_kv = (
        profile.indexer_kv_per_token_bytes * context * batch / kv_divisor
    )
    sparse_kv = (
        profile.compressed_kv_per_token_bytes * context * batch / kv_divisor
    )
    if not profile.sparse_top_k:
        dense_kv, sparse_kv = sparse_kv, 0.0
    kv = dense_kv + sparse_kv

    remaining = GPU_HBM_GB
    nonexpert_overflow = max(0.0, nonexpert - remaining)
    remaining = max(0.0, remaining - nonexpert)
    expert_overflow = max(0.0, expert - remaining)
    remaining = max(0.0, remaining - expert)
    # Full-read KV (dense attention or a DSA indexer) is placed before the
    # top-k-selected DSA cache to minimize remote traffic.
    dense_kv_overflow = max(0.0, dense_kv - remaining)
    remaining = max(0.0, remaining - dense_kv)
    sparse_kv_overflow = max(0.0, sparse_kv - remaining)
    return Residency(
        nonexpert_weight_gb=nonexpert,
        expert_weight_gb=expert,
        kv_gb=kv,
        nonexpert_overflow_gb=nonexpert_overflow,
        expert_overflow_gb=expert_overflow,
        dense_kv_overflow_gb=dense_kv_overflow,
        sparse_kv_overflow_gb=sparse_kv_overflow,
    )


def sparse_kv_read_fraction(profile: ModelProfile, context: int) -> float:
    if not profile.sparse_top_k or not profile.sparse_layers:
        return 1.0
    sparse_fraction = sparse_layer_kv_read_fraction(profile, context)
    return (
        profile.indexer_kv_per_token_bytes
        + profile.compressed_kv_per_token_bytes * sparse_fraction
    ) / profile.kv_per_token_bytes


def sparse_layer_kv_read_fraction(profile: ModelProfile, context: int) -> float:
    if not profile.sparse_top_k or not profile.sparse_layers:
        return 1.0
    return min(1.0, profile.sparse_top_k / max(1, context))


def sparse_overflow_read_fraction(profile: ModelProfile, context: int) -> float:
    """Fraction read from KV that belongs only to sparse-attention layers."""
    return sparse_layer_kv_read_fraction(profile, context)


def _host_service_us(
    storage_gb: dict[str, float],
    access_gb_per_step: dict[str, float],
    steps: int,
) -> tuple[float, bool, str]:
    """Service overflow from host DRAM and SSD according to its placement."""
    total_storage = sum(max(0.0, value) for value in storage_gb.values())
    if total_storage <= 0:
        return 0.0, True, "hbm"
    if total_storage > HOST_DRAM_CAPACITY_GB + SSD_CAPACITY_GB:
        return math.inf, False, "capacity"

    # Place components with the highest access density in host DRAM. Reads
    # within each component are assumed uniform across its stored bytes.
    host_remaining = HOST_DRAM_CAPACITY_GB
    host_access = 0.0
    ssd_access = 0.0
    components = sorted(
        storage_gb,
        key=lambda name: (
            access_gb_per_step.get(name, 0.0)
            / max(storage_gb.get(name, 0.0), 1e-12)
        ),
        reverse=True,
    )
    for name in components:
        stored = max(0.0, storage_gb.get(name, 0.0))
        if stored <= 0:
            continue
        accessed = max(0.0, access_gb_per_step.get(name, 0.0))
        in_host = min(stored, host_remaining)
        host_remaining -= in_host
        host_access += accessed * in_host / stored
        ssd_access += accessed * (stored - in_host) / stored

    per_step = 0.0
    services = []
    if host_access > 0:
        per_step += host_access / HOST_DRAM_BW_GBPS * 1e6 + HOST_DRAM_LATENCY_US
        services.append("host-dram")
    if ssd_access > 0:
        per_step += ssd_access / SSD_BW_GBPS * 1e6 + SSD_LATENCY_US
        services.append("ssd")
    service = "+".join(services) if services else "hbm"
    return per_step * steps, True, service


def _pool_components(content: str) -> set[str]:
    if content == "kv":
        return {"kv"}
    if content == "experts":
        return {"expert"}
    if content == "both":
        return {"kv", "expert"}
    return set()


def _allocate_pool_capacity(
    requirements_gb: dict[str, float],
    priority: dict[str, float],
    capacity_gb: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """Allocate finite shared capacity to the most frequently accessed data."""
    remaining = max(0.0, float(capacity_gb))
    fractions = {name: 0.0 for name in requirements_gb}
    allocated = {name: 0.0 for name in requirements_gb}
    for name in sorted(
        requirements_gb,
        key=lambda component: priority.get(component, 0.0),
        reverse=True,
    ):
        required = max(0.0, float(requirements_gb[name]))
        if required <= 0 or remaining <= 0:
            continue
        amount = min(required, remaining)
        allocated[name] = amount
        fractions[name] = amount / required
        remaining -= amount
    return fractions, allocated


def plan_pool_placement(
    profile: ModelProfile,
    prefill: Residency,
    decode: Residency,
    context: int,
    batch: int,
    effective_replicas: int,
    prefill_kv_copies: int,
    decode_kv_copies: int,
    prefill_expert_copies: int,
    decode_expert_copies: int,
    pool_tier: str,
    pool_nodes: int,
    pool_content: str,
    decode_tokens: int,
) -> PoolPlacement:
    """Plan one shared placement from the unique overflow in both phases.

    KV data can be replicated across GPUs by tensor or context parallelism.
    Those copies create traffic, but a shared pool stores each distinct shard
    only once.  The copy counts below therefore affect capacity independently
    from the number of devices that later read the data.
    """
    selected = _pool_components(pool_content) if pool_tier != "none" else set()
    if not selected or pool_nodes <= 0:
        return PoolPlacement()

    from pool_params import STORAGE_TIERS

    capacity_gb = float(STORAGE_TIERS[pool_tier]["capacity_gb"]) * pool_nodes
    requirements = {
        "expert": max(
            prefill.expert_overflow_gb * max(1, prefill_expert_copies),
            decode.expert_overflow_gb * max(1, decode_expert_copies),
        ) if "expert" in selected else 0.0,
        "kv_dense": max(
            prefill.dense_kv_overflow_gb * max(1, prefill_kv_copies),
            decode.dense_kv_overflow_gb * max(1, decode_kv_copies),
        ) if "kv" in selected else 0.0,
        "kv_sparse": max(
            prefill.sparse_kv_overflow_gb * max(1, prefill_kv_copies),
            decode.sparse_kv_overflow_gb * max(1, decode_kv_copies),
        ) if "kv" in selected else 0.0,
    }
    expert_read_fraction = 1.0 - (
        1.0 - profile.top_k / max(1, profile.num_experts)
    ) ** max(1, batch)
    priority = {
        "kv_dense": 1.0 + max(1, decode_tokens),
        "expert": 1.0 + max(1, decode_tokens) * expert_read_fraction,
        "kv_sparse": 1.0
        + max(1, decode_tokens) * sparse_overflow_read_fraction(profile, context),
    }
    fractions, allocated = _allocate_pool_capacity(
        requirements, priority, capacity_gb
    )
    unique_kv_gb = (
        profile.kv_per_token_bytes
        * context
        * batch
        * max(1, effective_replicas)
        / 1e9
    )
    pooled_kv_gb = allocated["kv_dense"] + allocated["kv_sparse"]
    return PoolPlacement(
        expert_fraction=fractions["expert"],
        dense_kv_fraction=fractions["kv_dense"],
        sparse_kv_fraction=fractions["kv_sparse"],
        storage_gb=sum(allocated.values()),
        required_gb=sum(requirements.values()),
        pooled_kv_gb=pooled_kv_gb,
        unique_kv_gb=unique_kv_gb,
    )


def remote_memory_service(
    profile: ModelProfile,
    placement: Residency,
    phase: str,
    context: int,
    batch: int,
    active_gpus: int,
    pool_tier: str = "none",
    pool_nodes: int = 0,
    pool_fanout: str = "sidecar",
    pool_content: str = "none",
    decode_tokens: int = DECODE_TOKENS,
    pool_bandwidth_cap_gbps: float | None = None,
    pool_placement: PoolPlacement | None = None,
    kv_storage_copies: int | None = None,
) -> RemoteMemoryResult:
    """Return overflow service time for one prefill or a decode iteration.

    A pool stores only the selected component. Other overflow follows the
    per-GPU host-DRAM/SSD cascade. Shared capacity counts unique data, while
    pool bandwidth includes concurrent requests from all active GPUs.
    """
    if phase not in {"prefill", "decode"}:
        raise ValueError(f"unknown phase {phase}")
    active_gpus = max(1, active_gpus)
    pooled = _pool_components(pool_content) if pool_tier != "none" else set()

    storage = {
        "nonexpert": placement.nonexpert_overflow_gb,
        "expert": placement.expert_overflow_gb,
        "kv_dense": placement.dense_kv_overflow_gb,
        "kv_sparse": placement.sparse_kv_overflow_gb,
    }
    if phase == "prefill":
        per_step = dict(storage)
        steps = 1
    else:
        expert_fraction = 1.0 - (
            1.0 - profile.top_k / max(1, profile.num_experts)
        ) ** max(1, batch)
        per_step = {
            "nonexpert": placement.nonexpert_overflow_gb,
            "expert": placement.expert_overflow_gb * expert_fraction,
            "kv_dense": placement.dense_kv_overflow_gb,
            "kv_sparse": placement.sparse_kv_overflow_gb
            * sparse_overflow_read_fraction(profile, context),
        }
        steps = decode_tokens

    if pool_placement is None and pooled and pool_nodes > 0:
        from pool_params import STORAGE_TIERS

        requirements = {}
        for name, value in storage.items():
            component = "kv" if name.startswith("kv_") else name
            copies = (
                max(1, int(kv_storage_copies or active_gpus))
                if name.startswith("kv_")
                else active_gpus
            )
            requirements[name] = value * copies if component in pooled else 0.0
        priority = {
            name: per_step.get(name, 0.0) / max(value, 1e-12)
            for name, value in storage.items()
        }
        fractions, allocated = _allocate_pool_capacity(
            requirements,
            priority,
            float(STORAGE_TIERS[pool_tier]["capacity_gb"]) * pool_nodes,
        )
        pool_placement = PoolPlacement(
            expert_fraction=fractions.get("expert", 0.0),
            dense_kv_fraction=fractions.get("kv_dense", 0.0),
            sparse_kv_fraction=fractions.get("kv_sparse", 0.0),
            storage_gb=sum(allocated.values()),
            required_gb=sum(requirements.values()),
            pooled_kv_gb=(
                allocated.get("kv_dense", 0.0)
                + allocated.get("kv_sparse", 0.0)
            ),
            unique_kv_gb=(
                storage.get("kv_dense", 0.0) + storage.get("kv_sparse", 0.0)
            ) * max(1, int(kv_storage_copies or active_gpus)),
        )
    placement_plan = pool_placement or PoolPlacement()
    fractions = {
        name: placement_plan.fraction(name) for name in storage
    }
    pool_storage = float(placement_plan.storage_gb)
    host_storage_components = {
        name: value * (1.0 - fractions[name]) for name, value in storage.items()
    }
    host_access_components = {
        name: value * (1.0 - fractions[name]) for name, value in per_step.items()
    }
    host_storage = sum(host_storage_components.values())

    if host_storage > HOST_DRAM_CAPACITY_GB + SSD_CAPACITY_GB:
        return RemoteMemoryResult(
            math.inf, 0.0, math.inf, pool_storage, host_storage, False, "capacity"
        )

    pool_latency = 0.0
    pool_transfer_gb = 0.0
    pool_bandwidth_gbps = 0.0
    # A pool may contain resident data that the current phase never reads.
    # Such storage must not add a fixed access latency or a bandwidth term.
    # The previous condition charged the tier latency whenever storage_gb was
    # nonzero, which made unused expert/KV pool placements slower than the
    # no-pool path even when their transfer volume was exactly zero.
    if pool_storage > 0:
        from pool_params import STORAGE_TIERS

        tier = STORAGE_TIERS[pool_tier]
        media_bw = float(tier["read_bw_gbps"]) * pool_nodes
        fanout_bw = (
            media_bw if pool_fanout == "sidecar" else 50.0 * pool_nodes
        )
        bandwidth_caps = [
            media_bw,
            fanout_bw,
            active_gpus * GPU_SCALEUP_BIDIRECTIONAL_GBYTES_PER_S,
        ]
        if pool_bandwidth_cap_gbps is not None:
            bandwidth_caps.append(max(0.0, pool_bandwidth_cap_gbps))
        pool_bw = min(bandwidth_caps)
        pool_gb_per_step = 0.0
        for name, value in per_step.items():
            multiplier = active_gpus
            if phase == "prefill" and name.startswith("kv_"):
                multiplier = max(1, int(kv_storage_copies or active_gpus))
            pool_gb_per_step += value * fractions[name] * multiplier
        if pool_gb_per_step > 0:
            if pool_bw <= 0:
                return RemoteMemoryResult(
                    math.inf,
                    math.inf,
                    math.inf,
                    pool_storage,
                    host_storage,
                    False,
                    "capacity",
                )
            pool_transfer_gb = pool_gb_per_step * steps
            pool_bandwidth_gbps = pool_bw
            pool_latency = (
                pool_gb_per_step / pool_bw * 1e6
                + float(tier["read_latency_ns"]) / 1e3
            ) * steps

    host_latency, feasible, host_service = _host_service_us(
        host_storage_components,
        host_access_components,
        steps,
    )
    if not feasible:
        return RemoteMemoryResult(
            math.inf,
            pool_latency,
            math.inf,
            pool_storage,
            host_storage,
            False,
            host_service,
        )
    services = []
    if pool_latency > 0:
        services.append(pool_tier)
    if host_latency > 0:
        services.append(host_service)
    return RemoteMemoryResult(
        latency_us=pool_latency + host_latency,
        pool_latency_us=pool_latency,
        host_latency_us=host_latency,
        pool_storage_gb=pool_storage,
        host_storage_gb_per_gpu=host_storage,
        feasible=True,
        service="+".join(services) if services else "hbm",
        pool_transfer_gb=pool_transfer_gb,
        pool_bandwidth_gbps=pool_bandwidth_gbps,
    )


def pipelined_makespan_us(stage_totals_us: list[float], items: int) -> float:
    """Makespan for equal-size items crossing ordered pipeline stages.

    Each stage total is its serialized time for all items.  The expression
    includes pipeline fill and drain, so it never reports less than the slowest
    stage and equals the serialized sum when ``items`` is one.
    """
    stages = [max(0.0, value) for value in stage_totals_us if value > 0]
    if not stages:
        return 0.0
    items = max(1, items)
    per_item = [value / items for value in stages]
    return sum(per_item) + (items - 1) * max(per_item)


def pipelined_progress_time_us(
    stage_totals_us: list[float],
    items: int,
    completed_items: float,
) -> float:
    """Time when ``completed_items`` have crossed an equal-item pipeline.

    This uses the same fill-and-steady-state approximation as
    :func:`pipelined_makespan_us`. ``completed_items`` may be fractional; this
    is useful for computing a mean completion time over several requests.
    """
    stages = [max(0.0, value) for value in stage_totals_us if value > 0]
    if not stages:
        return 0.0
    items = max(1, int(items))
    completed_items = min(float(items), max(1.0, float(completed_items)))
    per_item = [value / items for value in stages]
    return sum(per_item) + (completed_items - 1.0) * max(per_item)


def strategy_is_disaggregated(strategy: str) -> bool:
    """Return whether prefill and decode use disjoint GPU pools."""
    return (
        strategy.startswith("pd_")
        or strategy.startswith("pddp_")
        or "_pd" in strategy
    )


def strategy_resources(
    strategy: str,
    P: int,
    D: int,
    tp_p: int,
    tp_d: int,
    ep: int,
    pp: int,
    explicit_replicas: int,
) -> dict[str, int | bool]:
    """Resolve phase groups and replica counts from a strategy tuple."""
    group_p = max(1, tp_p * ep * pp)
    group_d = max(1, tp_d * ep * pp)
    if P < group_p or D < group_d or P % group_p or D % group_d:
        raise ValueError(
            "strategy has a partial TP x EP x PP group: "
            f"{strategy} P={P}, D={D}, group_p={group_p}, group_d={group_d}"
        )
    groups_p = P // group_p
    groups_d = D // group_d
    # Unequal phase pools are disjoint even when a legacy strategy name does
    # not carry the ``pd`` prefix. Equal P/D values reuse one pool unless the
    # strategy explicitly denotes prefill/decode disaggregation.
    disaggregated = strategy_is_disaggregated(strategy) or P != D
    if disaggregated:
        prefill_replicas = explicit_replicas * groups_p
        decode_replicas = explicit_replicas * groups_d
        internal_replicas = min(groups_p, groups_d)
        active_p = prefill_replicas * group_p
        active_d = decode_replicas * group_d
    else:
        internal_replicas = max(1, min(groups_p, groups_d))
        prefill_replicas = explicit_replicas * internal_replicas
        decode_replicas = prefill_replicas
        shared_group = max(group_p, group_d)
        active_p = prefill_replicas * shared_group
        active_d = active_p
    configured_p = explicit_replicas * P
    configured_d = explicit_replicas * D
    unused_p = max(0, configured_p - active_p)
    unused_d = max(0, configured_d - active_d)
    return {
        "disaggregated": disaggregated,
        "group_p": group_p,
        "group_d": group_d,
        "groups_p": groups_p,
        "groups_d": groups_d,
        "internal_replicas": internal_replicas,
        "prefill_replicas": prefill_replicas,
        "decode_replicas": decode_replicas,
        # Compatibility field for callers that still require a paired count.
        "effective_replicas": explicit_replicas * internal_replicas,
        "active_p_gpus": active_p,
        "active_d_gpus": active_d,
        "configured_p_gpus": configured_p,
        "configured_d_gpus": configured_d,
        "unused_p_gpus": unused_p,
        "unused_d_gpus": unused_d,
        "configured_gpus": (
            configured_p + configured_d if disaggregated else configured_p
        ),
        "active_gpus": (
            active_p + active_d if disaggregated else active_p
        ),
    }
