#!/usr/bin/env python3
"""Evaluate one unified, non-binned analytical surrogate on Exp. 3.

Rules enforced by this implementation:
  * no size-, BER-, GPU-count-, or algorithm-specific fitted lookup table;
  * mechanism terms are computed from the experiment configuration;
  * exactly one global empirical constant is permitted: ETA_GLOBAL, a single
    utilization factor shared by every collective, algorithm, size and BER.

ETA_GLOBAL=1.0 is the fully calculated model.  A different fixed value is a
single global empirical value; this script never estimates it from results.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AR_CSV = ROOT / "parsed/results.csv"
A2A_CSV = ROOT / "parsed/e3_a2a_cnd_runs.csv"
OUT_CSV = ROOT / "parsed/e3_unified_analytic_surrogate.csv"
SUMMARY_CSV = ROOT / "parsed/e3_unified_analytic_summary.csv"

CHUNK_BYTES = 131072
LINK_RATE_GBPS = 170.0
LINK_BW_BYTES_PER_US = LINK_RATE_GBPS * 1e9 / 8 / 1e6
NUM_LANES = 18
# The experiment records 850 Gbit/s aggregate bandwidth. Ring consumes the
# configured aggregate path; CND sprays over all 18 physical lanes.
RING_BW_BYTES_PER_US = 850.0 * 1e9 / 8 / 1e6
PORT_BW_BYTES_PER_US = LINK_BW_BYTES_PER_US * NUM_LANES
LINK_DELAY_US = 0.4
ARBITER_US = 0.1
CUT_THROUGH_US = 0.2
VOQ_WAIT_US = 0.3
FEC_N, FEC_K, FEC_T = 544, 514, 15
FEC_PIPELINE_US = (50.0 + 80.0) / 1000.0

# The only empirical value. It is global and never selected/fitted by regime.
ETA_GLOBAL = 1.0


def post_fec_ber(ber: float) -> float:
    if ber <= 0:
        return 0.0
    p_sym = 1.0 - (1.0 - ber) ** 8
    p_ok = 0.0
    for i in range(FEC_T + 1):
        log_comb = math.lgamma(FEC_N + 1) - math.lgamma(i + 1) - math.lgamma(FEC_N - i + 1)
        if 0.0 < p_sym < 1.0:
            p_ok += math.exp(log_comb + i * math.log(p_sym) + (FEC_N - i) * math.log1p(-p_sym))
        elif p_sym == 0.0 and i == 0:
            p_ok += 1.0
    p_bad_cw = max(0.0, 1.0 - min(1.0, p_ok))
    words = math.ceil(CHUNK_BYTES / FEC_K)
    p_bad_chunk = 1.0 - (1.0 - p_bad_cw) ** words
    if p_bad_chunk <= 0.0:
        return 0.0
    return 1.0 - (1.0 - p_bad_chunk) ** (1.0 / (CHUNK_BYTES * 8))


def credit_factor(credits: int, bandwidth: float, rtt_us: float, concurrent_flows: int = 1) -> float:
    if credits <= 0:
        return 1.0
    required_chunks = bandwidth * rtt_us / CHUNK_BYTES
    available_per_flow = credits / max(1, concurrent_flows)
    return max(1.0, required_chunks / available_per_flow)


def retry_time(total_bytes: float, bandwidth: float, ber: float, fec: bool, llr: bool,
               credits: int, rtt_us: float, concurrent_flows: int = 1) -> float:
    if not llr or ber <= 0 or total_bytes <= 0:
        return 0.0
    effective_ber = post_fec_ber(ber) if fec else ber
    p = 1.0 - math.exp(-effective_ber * CHUNK_BYTES * 8)
    if p <= 0.0:
        return 0.0
    # Geometric retries per chunk. A failed GBN window retransmits the expected
    # occupied window; this is computed from credits and BDP, not fitted.
    retries_per_chunk = p / max(1e-15, 1.0 - p)
    chunks = total_bytes / CHUNK_BYTES
    bdp = bandwidth * rtt_us / CHUNK_BYTES
    window = max(1.0, min(credits / max(1, concurrent_flows), bdp))
    mean_suffix = (window + 1.0) / 2.0
    return chunks * retries_per_chunk * mean_suffix * CHUNK_BYTES / bandwidth


def predict_ar(data: int, n: int, algo: str, credits: int, ber: float, fec: bool,
               llr: bool, startup_us: float, eta: float) -> float:
    if algo == "ring":
        steps = 2 * (n - 1)
        total_bytes = data * (n - 1) / n
        bw = RING_BW_BYTES_PER_US * eta
        base = total_bytes / bw + steps * LINK_DELAY_US
        rtt = CHUNK_BYTES / bw + 2 * LINK_DELAY_US + 2 * ARBITER_US
        phi = credit_factor(credits, bw, rtt)
        retry = retry_time(total_bytes, bw, ber, fec, llr, credits, rtt)
    elif algo == "tree":
        levels = max(1, math.ceil(math.log2(n)))
        steps = 2 * levels
        total_bytes = data * (n - 1) / n
        # log2(N) tree branches operate in parallel; no fitted tree coefficient.
        bw = LINK_BW_BYTES_PER_US * levels * eta
        base = total_bytes / bw + steps * (LINK_DELAY_US + ARBITER_US + CUT_THROUGH_US)
        rtt = CHUNK_BYTES / bw + 2 * LINK_DELAY_US + 2 * ARBITER_US
        # Only one of N/2 parallel pairs stalls for a local credit shortage.
        raw_phi = credit_factor(credits, bw, rtt)
        phi = 1.0 + (2.0 / n) * (raw_phi - 1.0)
        retry = retry_time(total_bytes, bw, ber, fec, llr, credits, rtt) * (2.0 / n)
    elif algo == "nvls":
        steps = 2
        total_bytes = data / n
        bw = PORT_BW_BYTES_PER_US * eta
        base = total_bytes / bw + steps * (LINK_DELAY_US + CUT_THROUGH_US)
        phi = 1.0
        rtt = CHUNK_BYTES / bw + 2 * LINK_DELAY_US + 2 * ARBITER_US
        retry = retry_time(total_bytes, bw, ber, fec, llr, credits, rtt)
    else:
        raise ValueError(algo)
    fec_ratio = FEC_N / FEC_K if fec else 1.0
    return startup_us + base * phi * fec_ratio + retry + (FEC_PIPELINE_US if fec else 0.0)


def predict_a2a(data: int, n: int, credits: int, ber: float, fec: bool, llr: bool,
                startup_us: float, eta: float) -> float:
    steps = n - 1
    total_bytes = data * (n - 1) / n
    bw = PORT_BW_BYTES_PER_US * eta
    serial = total_bytes / bw
    packets = max(steps, math.ceil(total_bytes / CHUNK_BYTES))
    spray_serial = CHUNK_BYTES / NUM_LANES / LINK_BW_BYTES_PER_US
    packet_pipeline = packets * (spray_serial + CUT_THROUGH_US + VOQ_WAIT_US)
    step_pipeline = steps * (LINK_DELAY_US + ARBITER_US)
    rtt = CHUNK_BYTES / bw + 2 * LINK_DELAY_US + 2 * ARBITER_US
    phi = credit_factor(credits, bw, rtt, concurrent_flows=steps)
    fec_ratio = FEC_N / FEC_K if fec else 1.0
    retry = retry_time(total_bytes, bw, ber, fec, llr, credits, rtt, concurrent_flows=steps)
    return startup_us + (serial * fec_ratio + packet_pipeline + step_pipeline) * phi + retry + (FEC_PIPELINE_US if fec else 0.0)


def load_rows(eta: float) -> list[dict]:
    out = []
    pattern = re.compile(r"e3_n(\d+)_(\w+)_s(\d+)_ber([\d.e-]+)_fec(\d+)_llr(\d+)_cr(\d+)_r(\d+)")
    ar_groups = defaultdict(list)
    with AR_CSV.open(newline="") as f:
        for row in csv.DictReader(f):
            m = pattern.fullmatch(row["config_id"])
            if m and row["status"] == "complete" and row.get("simTimeUs"):
                key = m.groups()[:7]
                ar_groups[key].append(row)
    names = {"rin": "ring", "tre": "tree", "nvl": "nvls"}
    for key, rows in sorted(ar_groups.items()):
        n, short, data, ber, fec, llr, credits = key
        actual = float(np.mean([float(r["simTimeUs"]) for r in rows]))
        startup = float(rows[0].get("startupLLNs") or 15000) / 1000.0
        pred = predict_ar(int(data), int(n), names[short], int(credits), float(ber), bool(int(fec)), bool(int(llr)), startup, eta)
        out.append(make_row("allreduce", names[short], n, data, ber, fec, llr, credits, actual, pred, len(rows), eta))

    a2a_groups = defaultdict(list)
    with A2A_CSV.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["status"] == "complete" and row.get("simTimeUs"):
                key = tuple(row[k] for k in ("num_gpus", "data_size", "ber", "fec", "llr", "credits"))
                a2a_groups[key].append(row)
    for key, rows in sorted(a2a_groups.items()):
        n, data, ber, fec, llr, credits = key
        actual = float(np.mean([float(r["simTimeUs"]) for r in rows]))
        pred = predict_a2a(int(data), int(n), int(credits), float(ber), bool(int(fec)), bool(int(llr)), 15.0, eta)
        out.append(make_row("alltoall", "cnd", n, data, ber, fec, llr, credits, actual, pred, len(rows), eta))
    return out


def make_row(coll, algo, n, data, ber, fec, llr, credits, actual, pred, repeats, eta):
    return {"collective": coll, "algorithm": algo, "num_gpus": int(n), "data_size_bytes": int(data),
            "ber": float(ber), "fec": int(fec), "llr": int(llr), "credits": int(credits),
            "ns3_us": actual, "surrogate_us": pred, "abs_err_pct": abs(pred-actual)/actual*100,
            "repetitions": repeats, "eta_global": eta, "parameter_policy": "calculated_plus_one_global_eta"}


def summarize(rows):
    groups = {"all": rows}
    for c in sorted(set(r["collective"] for r in rows)):
        groups[c] = [r for r in rows if r["collective"] == c]
    return [{"scope": k, "configurations": len(v), "mape_pct": float(np.mean([r["abs_err_pct"] for r in v])),
             "median_ape_pct": float(np.median([r["abs_err_pct"] for r in v])),
             "p95_ape_pct": float(np.percentile([r["abs_err_pct"] for r in v], 95))} for k, v in groups.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eta-global", type=float, default=ETA_GLOBAL)
    ap.add_argument("--output", type=Path, default=OUT_CSV)
    ap.add_argument("--summary", type=Path, default=SUMMARY_CSV)
    args = ap.parse_args()
    if not (0 < args.eta_global <= 1.0):
        raise SystemExit("eta-global must be in (0,1]")
    rows = load_rows(args.eta_global)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    summary = summarize(rows)
    with args.summary.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader(); w.writerows(summary)
    for r in summary:
        print(f"{r['scope']}: n={r['configurations']} MAPE={r['mape_pct']:.2f}% median={r['median_ape_pct']:.2f}% p95={r['p95_ape_pct']:.2f}%")
    print(f"eta_global={args.eta_global}; output={args.output}; summary={args.summary}")


if __name__ == "__main__":
    main()
