#!/usr/bin/env python3
"""Replay two H200 curves and the 4 MiB tree AllReduce PEX ablation."""
import csv
import json
import shlex
import sys
from types import SimpleNamespace

from common import PAPER, ROOT, options, stages


def ablation(args):
    sys.path.insert(0, str(ROOT / "scripts/ae"))
    import reproduce as ae
    from paper_native import build_native

    data = PAPER / "h200"
    spec = json.loads((data / "recipes.json").read_text())["collective_source"]
    exe = build_native(args, data, spec, args.output / "h200/native")
    manifest = args.dest / "binaries.json"
    ae.save_json(manifest, {"gpu-cluster-sim": {"path": exe, "sha256": ae.sha(exe)}})
    controls = {"Full": {}, "No credit": {"vcCredits": "104857600"},
                "No FEC": {"fecEnabled": "0"}, "No retry": {"llrEnabled": "0"},
                "No contention": {"injectMemTraffic": "0"}}
    jobs, labels = [], {}
    source = ROOT / "doc/paper/experiments/exp2_fabric_state/commands/exp2_3_commands.csv"
    with source.open() as stream:
        for row in csv.DictReader(stream):
            cid = row["config_id"]
            if not cid.startswith("e23_tre_all_sz4194304_"):
                continue
            argv = shlex.split(row["command"])[1:]
            seed = cid.rsplit("_r", 1)[1]
            for name, overrides in controls.items():
                key = f"{name.lower().replace(' ', '-')}-r{seed}"
                labels[key] = (name, seed)
                kept = [v for v in argv if v.partition("=")[0].removeprefix("--") not in overrides]
                jobs.append(dict(config_id=key, command=[exe, *kept, *(f"--{k}={v}" for k,v in overrides.items())]))
    if len(labels) != 50:
        raise ValueError("Expected five ablations with ten seeds each")
    run = SimpleNamespace(output=args.dest, workers=args.workers, timeout=300, resume=True, binaries=manifest)
    rows = ae.run_jobs(run, "ablation", jobs)
    if not all(row["status"] == "complete" for row in rows):
        raise RuntimeError("Incomplete PEX ablation job, see fig10/ablation/runs.csv")
    ae.save_csv(args.dest / "ablation-seeds.csv",
                [dict(control=labels[r["config_id"]][0], seed=labels[r["config_id"]][1], latency_us=r["simTimeUs"]) for r in rows])


def main():
    args = options(10, __doc__, workers=12)
    stages(args, "h200")
    ablation(args)
    import pandas as pd

    src = args.output
    detail = pd.read_csv(src / "h200/details.csv")
    pairs = detail[detail.config.isin(["cnd-a2a-simple", "tree-ar-simple"])].sort_values(["config", "data_size_bytes"])
    pairs.to_csv(args.dest / "h200-curves.csv", index=False)
    seeds = pd.read_csv(src / "fig10/ablation-seeds.csv")
    order = ["Full", "No credit", "No FEC", "No retry", "No contention"]
    if len(seeds) != 50 or seeds.duplicated(["control", "seed"]).any() or not seeds.groupby("control").size().reindex(order).eq(10).all():
        raise ValueError("Expected ten distinct measurements for every control")
    medians = seeds.groupby("control").latency_us.median().loc[order]
    medians.to_csv(args.dest / "ablation-medians.csv")
    print(args.dest / "h200-curves.csv", args.dest / "ablation-medians.csv")


if __name__ == "__main__":
    main()
