#!/usr/bin/env python3
"""Analyze joint-mechanism runs: ns-3 vs surrogate on Fig-6 size points.

Produces exp2_joint_validation.csv + Fig-6-style subplot figure with two panels:
  (a) contention+credit joint (normalized to base)
  (b) retry+credit joint (normalized to base)
Each panel: ProtoBridge ns-3 bars vs surrogate formula line, MAPE annotation.
"""
import csv, math, sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
EXP = REPO / "doc/paper/experiments/exp2_fabric_state"
RESULTS = EXP / "parsed/joint_mechanism_results.csv"
OUT_CSV = EXP / "parsed/exp2_joint_validation.csv"
FIG = EXP / "figures/exp2_joint_validation.pdf"
SIZES_MIB = [1, 2, 4, 16, 64, 256]

sys.path.insert(0, str(REPO / "doc/paper/experiments"))
from whitebox_surrogate_v2 import make_surrogate  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_p50() -> dict:
    g = defaultdict(list)
    with RESULTS.open(newline="", encoding="ascii") as f:
        for row in csv.DictReader(f):
            if row["status"] != "complete":
                continue
            t = float(row["simTimeUs"])
            if t <= 0:
                continue
            cid = row["config_id"]
            # e2j_<name>_sz<sz>_cr<cr>_ber<ber>_r<seed>
            parts = cid.split("_")
            name = "_".join(parts[1:parts.index([p for p in parts if p.startswith("sz")][0])])
            sz = int([p for p in parts if p.startswith("sz")][0][2:])
            g[(name, sz)].append(t)
    return {k: sorted(v)[len(v)//2] for k, v in g.items()}


def main() -> None:
    p50 = load_p50()
    model = make_surrogate("tree")

    # surrogate params matching the ns-3 runs:
    # common: tree, 8 GPUs, credits per case, BER, FEC(550,514,18), SACK,
    # contention: memTrafficBandwidth=50 GB/s offered on the shared fabric
    def predict(sz, credits, ber, llr, competing_bw):
        return model.predict(
            data_bytes=sz, num_gpus=8, algo="tree", credits=credits,
            ber=ber, startup_us=15.0, fec_enabled=(ber > 0),
            fec_n=550, fec_k=514, fec_t=18,
            llr_enabled=llr, retry_mode="sack",
            competing_bw=competing_bw,
        )

    rows = []
    for sz_mib in SIZES_MIB:
        sz = sz_mib * 1024**2
        # ns-3 normalized
        ns_base = p50[("jbase", sz)]
        ns_credit = p50[("jcredit", sz)] / ns_base
        ns_cont = p50[("jcont", sz)] / ns_base
        ns_retry = p50[("jretry", sz)] / ns_base
        ns_cr_cont = p50[("jcr_cont", sz)] / ns_base
        ns_rel_cr = p50[("jrel_cr", sz)] / ns_base

        # surrogate normalized (same formula structure as Fig-6 panels)
        su_base = predict(sz, 128, 0.0, False, 0)
        su_credit = predict(sz, 8, 0.0, False, 0) / su_base
        su_cont = predict(sz, 128, 0.0, False, 50) / su_base
        su_retry = predict(sz, 128, 1e-3, True, 0) / su_base
        su_cr_cont = predict(sz, 8, 0.0, False, 50) / su_base
        su_rel_cr = predict(sz, 8, 1e-3, True, 0) / su_base

        rows.append(dict(
            size_mib=sz_mib,
            ns_credit=ns_credit, su_credit=su_credit,
            ns_cont=ns_cont, su_cont=su_cont,
            ns_retry=ns_retry, su_retry=su_retry,
            ns_cr_cont=ns_cr_cont, su_cr_cont=su_cr_cont,
            ns_rel_cr=ns_rel_cr, su_rel_cr=su_rel_cr,
        ))

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="ascii") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # MAPE for each series
    def mape(key):
        obs = [r[f"ns_{key}"] for r in rows]
        pre = [r[f"su_{key}"] for r in rows]
        return float(np.mean(np.abs(np.asarray(pre)-np.asarray(obs))/np.asarray(obs)*100))
    stats = {k: mape(k) for k in ("credit", "cont", "retry", "cr_cont", "rel_cr")}
    print("MAPE by mechanism:", {k: round(v, 2) for k, v in stats.items()})

    # Fig-6-style figure: 2 joint panels + 2 single-mechanism reference panels
    plt.rcParams.update({
        "font.family": "serif", "font.size": 6.8,
        "axes.labelsize": 6.8, "axes.titlesize": 7.0,
        "legend.fontsize": 6.2, "xtick.labelsize": 6.2, "ytick.labelsize": 6.2,
        "axes.linewidth": 0.65, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    panels = [
        ("credit", "Credit pressure (single)"),
        ("retry", "High-BER retry (single)"),
        ("cr_cont", "Contention + credit (joint)"),
        ("rel_cr", "Retry + credit (joint)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(3.45, 2.78))
    for idx, (axis, (key, title)) in enumerate(zip(axes.flat, panels)):
        x = np.arange(len(rows))
        obs = [r[f"ns_{key}"] for r in rows]
        pre = [r[f"su_{key}"] for r in rows]
        axis.bar(x, obs, color="#126E75", label="ProtoBridge", width=0.58)
        axis.plot(x, pre, color="#C77800", marker="o", markersize=2.8,
                  linewidth=1.05, label="Surrogate")
        axis.set_xticks(x)
        axis.set_xticklabels([str(s) for s in SIZES_MIB])
        axis.set_title(f"({chr(ord('a')+idx)}) {title}")
        axis.text(0.97, 0.93, f"{stats[key]:.1f}% MAPE", transform=axis.transAxes,
                  ha="right", va="top", fontsize=5.9, color="#4B5053",
                  bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.5})
        axis.grid(axis="y", color="#D8DBDD", linewidth=0.45)
        axis.tick_params(length=2.2, width=0.55)
        if idx >= 2:
            axis.set_xlabel("Transfer size (MiB)")
        if idx % 2 == 0:
            axis.set_ylabel("Normalized latency")
        if idx == 0:
            axis.legend(loc="upper left", frameon=False)
    fig.tight_layout(pad=0.4)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, bbox_inches="tight")
    print(f"Figure -> {FIG}")
    print(f"CSV -> {OUT_CSV}")


if __name__ == "__main__":
    main()
