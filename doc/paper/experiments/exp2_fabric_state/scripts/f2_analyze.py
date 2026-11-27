#!/usr/bin/env python3
"""F-2 mechanism isolation analysis: individual deltas + additive vs coupled."""
import csv, json
from pathlib import Path

DATA = {
    "1MB": {
        "base": 37.9, "credit": 89.8, "reliab": 39.9, "contend": 38.3,
        "cred+rel": 96.9, "cred+cont": 656.4, "rel+cont": 43.4, "all": 842.5,
    },
    "4MB": {
        "base": 90.4, "credit": 229.6, "reliab": 95.4, "contend": 134.7,
        "cred+rel": 244.9, "cred+cont": 247.1, "rel+cont": 123.9, "all": 275.8,
    },
}

rows = []
for size, d in DATA.items():
    base = d["base"]
    dc = d["credit"] - base
    dr = d["reliab"] - base
    dt = d["contend"] - base
    print(f"== {size} (base={base}) ==")
    print(f"  credit alone:     {dc:7.1f} us ({dc/base*100:6.1f}%)")
    print(f"  reliability alone:{dr:7.1f} us ({dr/base*100:6.1f}%)")
    print(f"  contention alone: {dt:7.1f} us ({dt/base*100:6.1f}%)")
    print(f"  {'case':<10} {'coupled':>8} {'additive':>9} {'excess':>8} {'ratio':>7}")
    for name, coupled in [("cred+rel", d["cred+rel"]), ("cred+cont", d["cred+cont"]),
                           ("rel+cont", d["rel+cont"]), ("all", d["all"])]:
        deltas = {"cred+rel": dc+dr, "cred+cont": dc+dt, "rel+cont": dr+dt, "all": dc+dr+dt}[name]
        additive = base + deltas
        excess = coupled - additive
        ratio = (coupled - base) / deltas if deltas != 0 else float("nan")
        print(f"  {name:<10} {coupled:>8.1f} {additive:>9.1f} {excess:>8.1f} {ratio:>6.2f}x")
        rows.append(dict(size=size, case=name, base_us=base, coupled_us=coupled,
                         additive_us=additive, excess_us=excess, ratio=round(ratio, 3),
                         d_credit=dc, d_rel=dr, d_cont=dt))
    print()

out = Path("/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp2_fabric_state/parsed/f2_mechanism_isolation.csv")
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"-> {out}")
