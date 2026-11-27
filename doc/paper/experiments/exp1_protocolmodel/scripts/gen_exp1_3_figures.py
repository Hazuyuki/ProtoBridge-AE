#!/usr/bin/env python3
"""Generate C550 cross-platform validation PDF figures for Exp 1.3.

Produces 12 comparison PDFs (4 collectives x 2/4/8 GPU) showing sim vs.
reference hardware latency, plus one summary bar chart of avg MAPE per config.
Mirrors the exp1_2 figure style for visual consistency.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

REPO = Path("/share_data/zhuyu/ns-3.47")
DETAILS = REPO / "doc/paper/experiments/exp1_protocolmodel/parsed/exp1_3_c550_details.csv"
SUMMARY = REPO / "doc/paper/experiments/exp1_protocolmodel/parsed/exp1_3_c550_summary.csv"
FIG_DIR = REPO / "doc/paper/experiments/exp1_protocolmodel/figures"

COLLECTIVES = ["allreduce", "allgather", "reducescatter", "alltoall"]
GPU_COUNTS = [2, 4, 8]
COLL_TITLE = {
    "allreduce": "AllReduce",
    "allgather": "AllGather",
    "reducescatter": "ReduceScatter",
    "alltoall": "AllToAll",
}


def load_details():
    rows = defaultdict(list)
    with open(DETAILS) as f:
        for r in csv.DictReader(f):
            rows[(r["collective"], int(r["num_gpus"]))].append(r)
    for k in rows:
        rows[k].sort(key=lambda x: int(x["data_size_bytes"]))
    return rows


def fmt_size(x, pos):
    if x >= 1 << 30:
        return f"{x/(1<<30):.0f}GB"
    if x >= 1 << 20:
        return f"{x/(1<<20):.0f}MB"
    if x >= 1 << 10:
        return f"{x/(1<<10):.0f}KB"
    return f"{x:.0f}B"


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    details = load_details()

    for coll in COLLECTIVES:
        for ngpu in GPU_COUNTS:
            pts = details.get((coll, ngpu), [])
            if not pts:
                continue
            sizes = np.array([int(p["data_size_bytes"]) for p in pts])
            sim = np.array([float(p["sim_time_us"]) for p in pts])
            ref = np.array([float(p["ref_time_us"]) for p in pts])
            errs = np.array([float(p["deviation_percent"]) for p in pts])
            avg_err = errs.mean()

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8),
                                           gridspec_kw={"width_ratios": [2.2, 1]})
            ax1.loglog(sizes, ref, "o-", color="#1565C0", label="Hardware", markersize=5, linewidth=1.4)
            ax1.loglog(sizes, sim, "s--", color="#E65100", label="ProtoBridge", markersize=5, linewidth=1.4)
            ax1.set_xlabel("Data size (bytes)")
            ax1.set_ylabel(r"Latency ($\mu$s)")
            ax1.set_title(f"C550 {COLL_TITLE[coll]} {ngpu}GPU  avg err={avg_err:.1f}%", fontsize=11)
            ax1.legend(loc="upper left", fontsize=9)
            ax1.grid(True, which="both", alpha=0.3)
            ax1.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_size))

            ax2.barh(range(len(errs)), errs, color="#1E88E5", alpha=0.75)
            ax2.axvline(avg_err, color="#C62828", linestyle="--", linewidth=1.2, label=f"avg={avg_err:.1f}%")
            ax2.set_xlabel("Per-size error (%)")
            ax2.set_yticks(range(len(errs)))
            ax2.set_yticklabels([fmt_size(s, None) for s in sizes], fontsize=7)
            ax2.legend(loc="lower right", fontsize=8)
            ax2.grid(True, axis="x", alpha=0.3)

            plt.tight_layout()
            out = FIG_DIR / f"exp1_3_c550-{coll}-{ngpu}gpu_comparison.pdf"
            fig.savefig(out)
            plt.close(fig)
            print(f"  wrote {out.name}  avg={avg_err:.2f}%  max={errs.max():.2f}%")

    summary = []
    with open(SUMMARY) as f:
        for r in csv.DictReader(f):
            summary.append(r)
    summary.sort(key=lambda r: (r["label"]))
    labels = [r["label"].replace("C550 ", "") for r in summary]
    avgs = [float(r["avg_mape"]) for r in summary]
    mxs = [float(r["max_error"]) for r in summary]

    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = np.arange(len(labels))
    ax.bar(x - 0.2, avgs, 0.4, label="avg MAPE", color="#1565C0")
    ax.bar(x + 0.2, mxs, 0.4, label="max error", color="#E65100")
    ax.axhline(13.46, color="#C62828", linestyle="--", linewidth=1.2, label="overall=13.46%")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Error (%)")
    ax.set_title("C550 cross-platform validation: per-config avg/max error", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    out = FIG_DIR / "exp1_3_c550_summary_mape.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out.name}")


if __name__ == "__main__":
    main()
