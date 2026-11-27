#!/usr/bin/env python3
"""Analyze Exp 1.3 C550 cross-platform validation.

Parses the C550 fullmesh baseline (12 configs: 4 collectives x 2/4/8 GPU,
15 sizes each = 180 points) and produces a summary CSV comparable to
exp1_2_summary.csv for the H200 platform.

The underlying simulation uses the C550 calibration parameters documented in
doc/CALIBRATION.md (bandwidth 696/360/303 Gbps for 2/4/8 GPU, latency=500ns,
startupLL/LL128=5000, startupSIMPLE=10000, startupPerGpuNs=750,
llThreshold=8192, ll128Threshold=131072, sprayChunkSize=4096) against
reference hardware measurements in
src/gpu-cluster/configs/reference/c550-{collective}-{2,4,8}gpu.json.

Usage:
    python3 analyze_exp1_3_c550.py
"""

import csv
import json
from pathlib import Path

REPO = Path("/share_data/zhuyu/ns-3.47")
BASELINE = REPO / "doc/c550-figures/c550-fullmesh-baseline.json"
OUT_CSV = REPO / "doc/paper/experiments/exp1_protocolmodel/parsed/exp1_3_c550_summary.csv"
OUT_DETAILS = REPO / "doc/paper/experiments/exp1_protocolmodel/parsed/exp1_3_c550_details.csv"


def main():
    with open(BASELINE) as f:
        d = json.load(f)

    configs = d["configs"]
    rows = []
    details = []
    for cname, cdata in sorted(configs.items()):
        coll = cdata["collective"]
        ngpu = cdata["numGpus"]
        label = f"C550 {coll.upper()} {ngpu}GPU"
        avg = cdata["avgDeviationPercent"]
        mx = cdata["maxDeviationPercent"]
        points = cdata["points"]
        errs = [p["deviationPercent"] for p in points]
        mn = min(errs) if errs else 0.0
        rows.append({
            "config": cname,
            "label": label,
            "avg_mape": avg,
            "max_error": mx,
            "min_error": mn,
            "n_sizes": len(points),
        })
        for p in points:
            details.append({
                "config": cname,
                "label": label,
                "collective": coll,
                "num_gpus": ngpu,
                "data_size_bytes": p["dataSizeBytes"],
                "sim_time_us": p["simTimeUs"],
                "ref_time_us": p["refTimeUs"],
                "deviation_percent": p["deviationPercent"],
                "protocol": p.get("protocol", ""),
            })

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config", "label", "avg_mape", "max_error", "min_error", "n_sizes"])
        w.writeheader()
        w.writerows(rows)

    with open(OUT_DETAILS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config", "label", "collective", "num_gpus", "data_size_bytes", "sim_time_us", "ref_time_us", "deviation_percent", "protocol"])
        w.writeheader()
        w.writerows(details)

    overall = d["overallAvgDeviationPercent"]
    total_pts = sum(r["n_sizes"] for r in rows)
    print(f"C550 cross-platform validation: {len(rows)} configs, {total_pts} points")
    print(f"Overall avg deviation: {overall:.2f}%")
    print(f"Per-config (avg MAPE):")
    for r in rows:
        print(f"  {r['label']:>22s}: avg={r['avg_mape']:.2f}%  max={r['max_error']:.2f}%  n={r['n_sizes']}")
    print(f"\nWrote {OUT_CSV}")
    print(f"Wrote {OUT_DETAILS}")


if __name__ == "__main__":
    main()
