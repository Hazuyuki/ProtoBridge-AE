#!/usr/bin/env python3
"""Monte Carlo serving-level CPO timing robustness at 10% operation noise."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO / "configs/results/case2_cpo_complete_sweep/candidate_base.csv.gz"
DEFAULT_OUT = REPO / "doc/paper/experiments/case2_cpo_timing_robustness"


def pipeline(stage: np.ndarray, repetitions: np.ndarray) -> np.ndarray:
    # Same pipeline identity used by optical_reliability_cosearch._pipeline:
    # input stage values are totals over all repeated items.
    repetitions = np.maximum(repetitions, 1.0)
    per_item = stage / repetitions[:, None]
    return per_item.sum(axis=1) + (repetitions - 1.0) * per_item.max(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--sigma", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    frame = pd.read_csv(args.input)
    frame = frame[(frame.status == "ok") & frame.media_policy.isin(["oe_original", "cpo_full_optical"])].copy()
    frame = frame.drop_duplicates(["candidate_id", "media_policy", "source_spec_id", "channels", "serdes_gbps"])
    rng = np.random.default_rng(args.seed)
    trial_parts = []

    # Perturb communication operation timing only; compute/memory are fixed.
    comm_cols = [
        "prefill_bulk_us", "prefill_aux_comm_us", "prefill_pcp_comm_us",
        "prefill_ep_dispatch_us", "prefill_ep_combine_us",
        "decode_other_comm_us", "decode_ep_dispatch_us", "decode_ep_combine_us",
        "kv_transfer_us",
    ]
    for _, row in frame.iterrows():
        n = args.trials
        noise = rng.normal(1.0, args.sigma, size=(n, len(comm_cols)))
        noise = np.maximum(noise, 0.0)
        vals = np.array([float(row[c]) for c in comm_cols])[None, :] * noise
        idx = {c: i for i, c in enumerate(comm_cols)}

        prefill_other = vals[:, idx["prefill_bulk_us"]] + vals[:, idx["prefill_aux_comm_us"]] + vals[:, idx["prefill_pcp_comm_us"]]
        prefill_core = float(row["prefill_compute_us"]) + vals[:, idx["prefill_ep_dispatch_us"]] + vals[:, idx["prefill_ep_combine_us"]]
        layers = np.full(n, float(row["_layers"]))
        ttft = pipeline(np.column_stack([prefill_core + prefill_other, np.full(n, float(row["prefill_memory_us"])), vals[:, idx["kv_transfer_us"]]]), layers)

        decode_core = float(row["decode_compute_us"]) + vals[:, idx["decode_ep_dispatch_us"]] + vals[:, idx["decode_ep_combine_us"]]
        decode_ops = np.full(n, float(row["_layers"]) * 1023.0)
        decode = vals[:, idx["decode_other_comm_us"]] + pipeline(np.column_stack([decode_core, np.full(n, float(row["decode_memory_us"]))]), decode_ops)
        tpot = decode / 1023.0

        trial_parts.append(pd.DataFrame({
            "model": row["model"], "candidate_id": row["candidate_id"],
            "media_policy": row["media_policy"], "profile": row["spec_id"],
            "channels": row["channels"], "serdes_gbps": row["serdes_gbps"],
            "trial": np.arange(n), "sigma": args.sigma,
            "baseline_ttft_us": float(row["ttft_us"]), "perturbed_ttft_us": ttft,
            "ttft_change_pct": (ttft / float(row["ttft_us"]) - 1.0) * 100.0,
            "baseline_tpot_us": float(row["tpot_us"]), "perturbed_tpot_us": tpot,
            "tpot_change_pct": (tpot / float(row["tpot_us"]) - 1.0) * 100.0,
        }))

    trials = pd.concat(trial_parts, ignore_index=True)
    args.out.mkdir(parents=True, exist_ok=True)
    trials.to_csv(args.out / "trial_level.csv.gz", index=False, compression="gzip")

    def summarize(g: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "designs": g.candidate_id.nunique(), "trials": len(g),
            "ttft_mean_change_pct": g.ttft_change_pct.mean(),
            "ttft_mean_abs_change_pct": g.ttft_change_pct.abs().mean(),
            "ttft_p05_change_pct": g.ttft_change_pct.quantile(.05),
            "ttft_p95_change_pct": g.ttft_change_pct.quantile(.95),
            "tpot_mean_change_pct": g.tpot_change_pct.mean(),
            "tpot_mean_abs_change_pct": g.tpot_change_pct.abs().mean(),
            "tpot_p05_change_pct": g.tpot_change_pct.quantile(.05),
            "tpot_p95_change_pct": g.tpot_change_pct.quantile(.95),
        })
    summary = trials.groupby(["model", "media_policy"], as_index=False).apply(summarize, include_groups=False)
    overall = summarize(trials).to_frame().T
    overall.insert(0, "media_policy", "all")
    overall.insert(0, "model", "all")
    summary = pd.concat([summary, overall], ignore_index=True)
    summary.to_csv(args.out / "summary.csv", index=False)

    # Pair each CPO design to O/E with identical model/strategy/batch/TP settings.
    keys = ["model", "batch", "strategy", "tp_p", "tp_d", "ep", "pcp", "dcp", "vc_buffer"]
    oe = frame[frame.media_policy == "oe_original"].sort_values(keys).drop_duplicates(keys)
    cpo = frame[frame.media_policy == "cpo_full_optical"].copy()
    pairs = cpo.merge(oe[keys + ["ttft_us", "tpot_us"]], on=keys, suffixes=("_cpo", "_oe"))
    pair_rows=[]
    for p in pairs.itertuples(index=False):
        tc = trials[(trials.candidate_id == p.candidate_id) & (trials.media_policy == "cpo_full_optical")]
        # O/E candidate id is not retained by merge; locate exact key.
        mask=np.ones(len(oe),dtype=bool)
        for k in keys: mask &= oe[k].astype(str).to_numpy() == str(getattr(p,k))
        if not mask.any(): continue
        oid=str(oe.loc[mask].iloc[0].candidate_id)
        to=trials[(trials.candidate_id == oid) & (trials.media_policy == "oe_original")]
        m=min(len(tc),len(to)); tc=tc.iloc[:m];to=to.iloc[:m]
        base_ttft=np.sign(float(p.ttft_us_cpo)-float(p.ttft_us_oe)); base_tpot=np.sign(float(p.tpot_us_cpo)-float(p.tpot_us_oe))
        pair_rows.append({"model":p.model,"candidate_id_cpo":p.candidate_id,"candidate_id_oe":oid,"trials":m,
            "baseline_ttft_delta_pct":(float(p.ttft_us_cpo)/float(p.ttft_us_oe)-1)*100,
            "ttft_sign_flip_rate_pct":100*np.mean(np.sign(tc.perturbed_ttft_us.to_numpy()-to.perturbed_ttft_us.to_numpy())!=base_ttft),
            "baseline_tpot_delta_pct":(float(p.tpot_us_cpo)/float(p.tpot_us_oe)-1)*100,
            "tpot_sign_flip_rate_pct":100*np.mean(np.sign(tc.perturbed_tpot_us.to_numpy()-to.perturbed_tpot_us.to_numpy())!=base_tpot)})
    pd.DataFrame(pair_rows).to_csv(args.out / "cpo_vs_oe_sign.csv", index=False)
    print(summary.to_string(index=False))
    print(f"saved={args.out}")

if __name__ == "__main__": main()
