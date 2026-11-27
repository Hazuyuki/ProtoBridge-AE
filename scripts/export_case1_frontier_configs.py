#!/usr/bin/env python3
"""Export complete, readable configurations for every Case 1 frontier point."""

from __future__ import annotations

import csv
from pathlib import Path
import re
import sys

import pandas as pd


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from topo_grammar import enumerate_128gpu_specs  # noqa: E402


FRONTIER = (
    REPO
    / "doc/paper/experiments/dse_results/case1_h200_18x200_frontier.csv"
)
RAW = REPO / "configs/results/pool_dse/case1_h200_18x200_surrogate.parquet"
OUT_CSV = (
    REPO
    / "doc/paper/experiments/dse_results/"
    "case1_h200_18x200_frontier_configurations.csv"
)
OUT_TEX = (
    REPO
    / "doc/paper/experiments/dse_results/case1_frontier_rows.tex"
)
PACKET_ADJUSTMENTS = (
    REPO
    / "configs/results/case1_frontier_ns3_validation/"
    "packet_adjusted_pool_metrics.csv"
)

MODEL_ORDER = ["deepseek-v3", "glm-5.2", "qwen3-235b"]
MODEL_PREFIX = {"deepseek-v3": "D", "glm-5.2": "G", "qwen3-235b": "Q"}
MODEL_LATEX = {
    "deepseek-v3": "DeepSeek-V3",
    "glm-5.2": "GLM-5.2",
    "qwen3-235b": "Qwen3-235B",
}

JOIN_KEYS = [
    "model",
    "spec_id",
    "context",
    "batch",
    "strategy",
    "pcp",
    "dcp",
    "moe_backend",
    "pool_tier",
    "pool_nodes",
    "pool_content",
    "pool_fanout",
]


def topology_label(spec) -> str:
    if spec.family == "ring":
        return "Ring"
    if spec.family == "hypercube":
        return f"{spec.hypercube_dims}-D hypercube"
    if spec.family == "mesh2d":
        return f"{spec.dims[0]}x{spec.dims[1]} mesh"
    if spec.family == "nvl72":
        return (
            f"NVL-style {spec.num_planes}p/"
            f"{spec.nvl72_gpus_per_group}g"
        )
    if spec.family == "railfattree":
        return (
            f"Rail FT {spec.rail_count}r/"
            f"{spec.rail_nodes_per_leaf}n/"
            f"{spec.num_spine}s/"
            f"{spec.rail_links_per_spine}l"
        )
    raise ValueError(f"missing Case 1 topology label for {spec.family}")


def latex_topology(label: str) -> str:
    return re.sub(r"(?<=\d)x(?=\d)", r"$\\times$", label)


def pool_label(row: pd.Series) -> str:
    if row["pool_tier"] == "none":
        return "None"
    return (
        f"{str(row['pool_tier']).upper()}-{int(row['pool_nodes'])} "
        f"{str(row['pool_content']).upper()} {row['pool_fanout']}"
    )


def load_rows() -> pd.DataFrame:
    frontier = pd.read_csv(FRONTIER)
    raw_columns = JOIN_KEYS + [
        "P",
        "D",
        "tp_p",
        "tp_d",
        "ep",
        "pp",
        "effective_replicas",
        "prefill_memory_us",
        "decode_memory_us",
        "prefill_pool_transfer_gb",
        "decode_pool_transfer_gb",
        "prefill_pool_bandwidth_gbps",
        "decode_pool_bandwidth_gbps",
        "prefill_comm_us",
        "decode_comm_us",
        "d_decode_us",
    ]
    raw = pd.read_parquet(RAW, columns=raw_columns).drop_duplicates(JOIN_KEYS)
    merged = frontier.merge(
        raw,
        on=JOIN_KEYS,
        how="left",
        validate="one_to_one",
    )
    if merged[["P", "D", "tp_p", "tp_d"]].isna().any().any():
        raise RuntimeError("a frontier row has no matching raw configuration")

    specs = {spec.spec_id: spec for spec in enumerate_128gpu_specs(128)}
    counters = {model: 0 for model in MODEL_ORDER}
    records = []
    for row in merged.itertuples(index=False):
        model = str(row.model)
        counters[model] += 1
        source_id = str(row.spec_id).split("_h200", 1)[0]
        spec = specs[source_id]
        records.append(
            {
                "point_id": f"{MODEL_PREFIX[model]}{counters[model]}",
                "model": model,
                "context": row.context,
                "topology_id": source_id,
                "family": spec.family,
                "topology": topology_label(spec),
                "batch": int(row.batch),
                "strategy": row.strategy,
                "P": int(row.P),
                "D": int(row.D),
                "tp_p": int(row.tp_p),
                "tp_d": int(row.tp_d),
                "pcp": int(row.pcp),
                "dcp": int(row.dcp),
                "ep": int(row.ep),
                "pp": int(row.pp),
                "replicas": int(row.effective_replicas),
                "output_tokens": int(row.output_tokens),
                "decode_steps": int(row.decode_steps),
                "moe_backend": row.moe_backend,
                "pool_tier": row.pool_tier,
                "pool_nodes": int(row.pool_nodes),
                "pool_content": row.pool_content,
                "pool_fanout": row.pool_fanout,
                "pool": pool_label(pd.Series(row._asdict())),
                "prefill_memory_us": float(row.prefill_memory_us),
                "decode_memory_us": float(row.decode_memory_us),
                "prefill_pool_transfer_gb": float(row.prefill_pool_transfer_gb),
                "decode_pool_transfer_gb": float(row.decode_pool_transfer_gb),
                "prefill_pool_bandwidth_gbps": float(
                    row.prefill_pool_bandwidth_gbps
                ),
                "decode_pool_bandwidth_gbps": float(
                    row.decode_pool_bandwidth_gbps
                ),
                "prefill_comm_us": float(row.prefill_comm_us),
                "decode_comm_us": float(row.decode_comm_us),
                "ttft_us": float(row.ttft_us),
                "d_decode_us": float(row.d_decode_us),
                "interactivity_per_s": float(row.interactivity_per_s),
                "tgs_tok_s": float(row.tgs_tok_s),
            }
        )
    return pd.DataFrame(records)


def write_latex(frame: pd.DataFrame) -> None:
    lines = []
    for model in MODEL_ORDER:
        for row in frame[frame["model"] == model].itertuples(index=False):
            pool = "No pool" if row.pool_tier == "none" else (
                f"HBF-{row.pool_nodes} KV"
            )
            lines.append(
                " & ".join(
                    [
                        row.point_id,
                        MODEL_LATEX[model],
                        latex_topology(row.topology),
                        str(row.batch),
                        f"{row.P}/{row.D}",
                        f"{row.tp_p}/{row.tp_d}",
                        f"{row.pcp}/{row.dcp}",
                        str(row.replicas),
                        pool,
                        f"{row.interactivity_per_s:.6f}",
                        f"{row.tgs_tok_s:,.0f}",
                    ]
                )
                + " \\\\"
            )
    body = "\n".join(lines)
    OUT_TEX.write_text(
        "\\newcommand{\\caseonefrontierrows}{%\n" + body + "\n}\n",
        encoding="ascii",
    )


def apply_packet_adjustments(frame: pd.DataFrame) -> pd.DataFrame:
    if not PACKET_ADJUSTMENTS.exists():
        return frame
    adjustments = pd.read_csv(PACKET_ADJUSTMENTS)
    if adjustments.empty:
        return frame
    required = {
        "point_id",
        "model",
        "interactivity_surrogate_per_s",
        "tgs_surrogate_tok_s",
        "interactivity_protobridge_per_s",
        "tgs_protobridge_tok_s",
    }
    if not required.issubset(adjustments.columns):
        return frame
    adjusted = frame.merge(
        adjustments[
            list(required)
        ],
        on=["point_id", "model"],
        how="left",
        validate="one_to_one",
    )
    valid = (
        adjusted["interactivity_per_s"].sub(
            adjusted["interactivity_surrogate_per_s"]
        ).abs()
        <= 1e-9 * adjusted["interactivity_per_s"].abs().clip(lower=1.0)
    ) & (
        adjusted["tgs_tok_s"].sub(adjusted["tgs_surrogate_tok_s"]).abs()
        <= 1e-9 * adjusted["tgs_tok_s"].abs().clip(lower=1.0)
    )
    adjusted.loc[valid, "interactivity_per_s"] = adjusted.loc[
        valid, "interactivity_protobridge_per_s"
    ]
    adjusted.loc[valid, "tgs_tok_s"] = adjusted.loc[
        valid, "tgs_protobridge_tok_s"
    ]
    return adjusted.drop(
        columns=list(required - {"point_id", "model"})
    )


def main() -> int:
    frame = apply_packet_adjustments(load_rows())
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT_CSV, index=False, quoting=csv.QUOTE_MINIMAL)
    write_latex(frame)
    print(f"wrote {len(frame)} frontier configurations to {OUT_CSV}")
    print(f"wrote LaTeX rows to {OUT_TEX}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
