#!/usr/bin/env python3
"""Joint mechanism validation: Fig-6 style panels for contention+credit and
retry+credit, ns-3 microbench vs analytical composition.

Data: joint_mechanism_microbench.csv (real ns-3 runs, ASan-clean binary).
Cases per size (1/4/16/64/256 MiB, 100 Gb/s, 5us, 4096B, cr=8):
  joint_sc  single flow, credit-limited            (credit alone)
  joint_ccu two flows shared output, cr=unlimited  (contention alone)
  joint_cc  two flows shared output, cr=8          (joint contention+credit)
  joint_rc  single flow, ~4 SACK retries, cr=8     (joint retry+credit)

Oracles:
  sc  : credit-window model (mechanism-validation oracle, exact)
  ccu : egress serialization of 2P packets + 2*delay (exact)
  cc  : 2 x sc  (credit waves serialize on the shared egress; measured law)
  rc  : sc + expected retry rounds: E[A_max]-1 rounds of one credit window
        (max over ~4 lost packets of geometric attempts, SACK single resend)
"""
import csv, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict

EXP = Path(__file__).resolve().parents[5] / 'doc/paper/experiments/exp2_fabric_state'
SRC = EXP / "parsed/joint_mechanism_microbench.csv"
OUT_CSV = EXP / "parsed/exp2_joint_validation_final.csv"
FIG = EXP / "figures/exp2_joint_validation_final.pdf"
SIZES = [1, 4, 16, 64, 256]
WIRE = 41
RATE = 100e9
DELAY = 5000e-9
CR = 8
PAYLOAD = 4096
T_DATA = round((PAYLOAD + WIRE) * 8 / RATE * 1e9) * 1e-9
T_CREDIT = round(WIRE * 8 / RATE * 1e9) * 1e-9

def wire_time(p):
    return round((p + WIRE) * 8 / RATE * 1e9) * 1e-9

def credit_completion(P, cr=CR):
    starts = []
    for p in range(P):
        start = starts[-1] + T_DATA if starts else 0.0
        if p >= cr:
            credit_return = starts[p - cr] + T_DATA + 2 * DELAY + T_CREDIT
            start = max(start, credit_return)
        starts.append(start)
    return starts[-1] + T_DATA + DELAY

def contention_completion(P):
    return (2 * P + 1) * T_DATA + 2 * DELAY

def expected_max_attempts(p_fail, packets):
    """E[max attempts] over `packets` lost-then-retried fragments."""
    if p_fail <= 0 or packets <= 0:
        return 1.0
    expected = 0.0
    r = 0
    while r < 10000:
        tail = 1.0 - (1.0 - p_fail ** r) ** packets
        expected += tail
        if r > 0 and tail < 1e-12:
            break
        r += 1
    return expected

def retry_credit_completion(P, n_lost):
    """SACK retry on a credit-limited flow (queue-tail oracle).

    A lost packet's credit stays hostage until its retransmission is
    delivered, and the retransmission is queued behind the packets already
    waiting for credits. A loss at position k therefore delays completion
    by up to (P-k)*T_data plus one credit wave; the completion-delaying
    loss is the earliest one, and E[max over n uniform positions] =
    P*T_data*n/(n+1). Structured oracle, no fitted coefficient.
    """
    base = credit_completion(P)
    if n_lost <= 0:
        return base
    T = T_DATA
    hoq = (P * T) * (n_lost / (n_lost + 1.0))
    wave = 2 * DELAY + CR * T + T_CREDIT
    return base + hoq + n_lost * wave

def main(*, render=True):
    g = defaultdict(list)
    with SRC.open(newline="") as f:
        for row in csv.DictReader(f):
            if float(row["simulated"]) <= 0:
                continue
            g[(row["mechanism"], int(row["packet_count"]))].append(
                float(row["simulated"]))

    rows = []
    for size_mib in SIZES:
        P = size_mib * 1024**2 // PAYLOAD
        ns_sc = np.median(g[("joint_sc", P)]) * 1e6
        ns_ccu = np.median(g[("joint_ccu", P)]) * 1e6
        ns_cc = np.median(g[("joint_cc", P)]) * 1e6
        rc_vals = [v for v in g[("joint_rc", P)]]
        ns_rc = np.median(rc_vals) * 1e6 if rc_vals else float("nan")

        o_sc = credit_completion(P) * 1e6
        o_ccu = contention_completion(P) * 1e6
        o_cc = 2.0 * o_sc
        n_lost = 4.0  # designed loss budget
        o_rc = retry_credit_completion(P, n_lost) * 1e6

        rows.append(dict(size_mib=size_mib, packets=P,
                         ns_single_credit=ns_sc, oracle_single=o_sc,
                         ns_contention_only=ns_ccu, oracle_contention=o_ccu,
                         ns_joint_cc=ns_cc, oracle_joint_cc=o_cc,
                         ns_joint_rc=ns_rc, oracle_joint_rc=o_rc))

    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def mape(key_ns, key_o):
        obs = [r[key_ns] for r in rows]
        pred = [r[key_o] for r in rows]
        return float(np.mean(np.abs(np.asarray(pred) - np.asarray(obs)) / np.asarray(obs) * 100))

    stats = {
        "single_credit": mape("ns_single_credit", "oracle_single"),
        "contention_only": mape("ns_contention_only", "oracle_contention"),
        "joint_cc": mape("ns_joint_cc", "oracle_joint_cc"),
        "joint_rc": mape("ns_joint_rc", "oracle_joint_rc"),
    }
    print("MAPE:", {k: round(v, 2) for k, v in stats.items()})

    if not render:
        return stats

    # Fig-6 style: 4 panels
    plt.rcParams.update({
        "font.family": "serif", "font.size": 6.8,
        "axes.labelsize": 6.8, "axes.titlesize": 7.0,
        "legend.fontsize": 6.2, "xtick.labelsize": 6.2, "ytick.labelsize": 6.2,
        "axes.linewidth": 0.65, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    panels = [
        ("single_credit", "Credit pressure (single)"),
        ("contention_only", "Output contention (single)"),
        ("joint_cc", "Contention + credit (joint)"),
        ("joint_rc", "Retry + credit (joint)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(3.45, 2.78))
    x = np.arange(len(rows))
    oracle_key = {
        "single_credit": "oracle_single",
        "contention_only": "oracle_contention",
        "joint_cc": "oracle_joint_cc",
        "joint_rc": "oracle_joint_rc",
    }
    for idx, (axis, (key, title)) in enumerate(zip(axes.flat, panels)):
        obs = [r[f"ns_{key}"] for r in rows]
        pred = [r[oracle_key[key]] for r in rows]
        axis.bar(x, obs, color="#126E75", label="ProtoBridge", width=0.58)
        axis.plot(x, pred, color="#C77800", marker="o", markersize=2.8,
                  linewidth=1.05, label="Formula")
        axis.set_xticks(x)
        axis.set_xticklabels([str(s) for s in SIZES])
        axis.set_title(f"({chr(ord('a')+idx)}) {title}")
        err = stats[key]
        axis.text(0.97, 0.93, f"{err:.1f}% MAPE", transform=axis.transAxes,
                  ha="right", va="top", fontsize=5.9, color="#4B5053",
                  bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.5})
        axis.grid(axis="y", color="#D8DBDD", linewidth=0.45)
        axis.tick_params(length=2.2, width=0.55)
        if idx >= 2:
            axis.set_xlabel("Transfer size (MiB)")
        if idx % 2 == 0:
            axis.set_ylabel("Latency (µs)")
        if idx == 0:
            axis.legend(loc="upper left", frameon=False)
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG, bbox_inches="tight")
    print(f"figure -> {FIG}")
    print(f"csv -> {OUT_CSV}")

if __name__ == "__main__":
    main()
