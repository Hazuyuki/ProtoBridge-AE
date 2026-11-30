"""Summarize memory-pool candidates and match measured frontier points."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _active_pool_mask(data: pd.DataFrame) -> pd.Series:
    """Identify pool rows that actually place overflow in the pool."""
    mask = data["pool_tier"].ne("none") & data["pool_content"].eq("kv")
    for column in ("pool_storage_gb", "pool_required_gb"):
        if column in data:
            values = pd.to_numeric(data[column], errors="coerce").fillna(0.0)
            mask &= values.gt(0.0)
    return mask


def pool_batch_summary(
    sweep: pd.DataFrame,
    frontier_candidates: pd.DataFrame | None = None,
) -> pd.DataFrame:
    data = sweep[
        (sweep["status"] == "ok")
        & (
            (sweep["pool_tier"] == "none")
            | (
                (sweep["pool_tier"] != "none")
                & (sweep["pool_content"] == "kv")
            )
        )
    ].copy()
    value_column = (
        "verified_tgs_tok_s" if "verified_tgs_tok_s" in data else "tgs_tok_s"
    )
    frontier = frontier_candidates if frontier_candidates is not None else data
    rows = []
    for model in ("deepseek-v3", "glm-5.2", "qwen3-235b"):
        for batch in [1, 8, 32, 64, 128, 256, 512]:
            x = data[(data["model"] == model) & (data["context"] == "1m") & (data["batch"] == batch)]
            no_pool = x[x["pool_tier"] == "none"]
            active_pool = x[_active_pool_mask(x)]
            # "Pool allowed" is an optional architectural feature. Its best
            # point must be selected from the union with the no-pool rows;
            # comparing against active-pool rows alone can manufacture a
            # regression by construction.
            pool_allowed = x
            best_no_pool = (
                no_pool[value_column].max() if len(no_pool) else np.nan
            )
            best_allowed = (
                pool_allowed[value_column].max() if len(pool_allowed) else np.nan
            )
            if (
                np.isfinite(best_no_pool)
                and np.isfinite(best_allowed)
                and best_allowed + 1e-9 < best_no_pool
            ):
                raise AssertionError(
                    "allowing a pool cannot lower the best TGS: "
                    f"model={model}, batch={batch}, "
                    f"allowed={best_allowed}, no_pool={best_no_pool}"
                )
            front = frontier[
                (frontier["model"] == model)
                & (frontier["context"] == "1m")
                & (frontier["batch"] == batch)
            ]
            rows.append(
                {
                    "model": model,
                    "batch": batch,
                    "best_no_pool_tgs": best_no_pool,
                    "best_pool_tgs": best_allowed,
                    "best_active_pool_tgs": (
                        active_pool[value_column].max()
                        if len(active_pool)
                        else np.nan
                    ),
                    "pool_allowed_points": int(len(pool_allowed)),
                    "active_pool_points": int(len(active_pool)),
                    "pool_option_includes_no_pool": bool(len(no_pool)),
                    "pool_front_points": int(
                        (
                            (front["verified_cost_throughput_front"] == True)  # noqa: E712
                            & (front["pool_tier"] != "none")
                        ).sum()
                    ) if "verified_cost_throughput_front" in front else 0,
                }
            )
    return pd.DataFrame(rows)


def apply_packet_adjustments(
    front: pd.DataFrame,
    adjustments: pd.DataFrame,
) -> pd.DataFrame:
    """Apply only adjustments derived from the same surrogate frontier row."""
    if adjustments.empty:
        return front
    required = {
        "point_id",
        "model",
        "interactivity_surrogate_per_s",
        "tgs_surrogate_tok_s",
        "interactivity_protobridge_per_s",
        "tgs_protobridge_tok_s",
    }
    if not required.issubset(adjustments.columns):
        return front
    merged = front.merge(
        adjustments[list(required)],
        on=["point_id", "model"],
        how="left",
        validate="one_to_one",
    )
    valid = np.isclose(
        merged["interactivity_per_s"],
        merged["interactivity_surrogate_per_s"],
        rtol=1e-9,
        atol=1e-12,
        equal_nan=False,
    ) & np.isclose(
        merged["tgs_tok_s"],
        merged["tgs_surrogate_tok_s"],
        rtol=1e-9,
        atol=1e-12,
        equal_nan=False,
    )
    merged.loc[valid, "interactivity_per_s"] = merged.loc[
        valid, "interactivity_protobridge_per_s"
    ]
    merged.loc[valid, "tgs_tok_s"] = merged.loc[
        valid, "tgs_protobridge_tok_s"
    ]
    return merged.drop(columns=list(required - {"point_id", "model"}))
