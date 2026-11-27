#!/usr/bin/env python3
"""Parse ns-3 simulation logs into structured CSV for analysis."""
import csv, re, sys
from pathlib import Path

EXPERIMENTS = {
    "exp1_1": ("doc/paper/experiments/exp1_protocolmodel/logs",
               "doc/paper/experiments/exp1_protocolmodel/parsed/results.csv"),
    "exp1_2": ("doc/paper/experiments/exp1_protocolmodel/logs",
               "doc/paper/experiments/exp1_protocolmodel/parsed/results.csv"),
    "exp2_1": ("doc/paper/experiments/exp2_fabric_state/logs",
               "doc/paper/experiments/exp2_fabric_state/parsed/results.csv"),
    "exp2_2": ("doc/paper/experiments/exp2_fabric_state/logs",
               "doc/paper/experiments/exp2_fabric_state/parsed/results.csv"),
    "exp2_3": ("doc/paper/experiments/exp2_fabric_state/logs",
               "doc/paper/experiments/exp2_fabric_state/parsed/results.csv"),
    "exp3_1": ("doc/paper/experiments/exp3_surrogate/logs",
               "doc/paper/experiments/exp3_surrogate/parsed/results.csv"),
    "exp4":   ("doc/paper/experiments/exp4_dse/logs",
               "doc/paper/experiments/exp4_dse/parsed/results.csv"),
}


def parse_log(log_path):
    """Extract fields from a ns-3 log file."""
    try:
        with open(log_path) as f:
            content = f.read()
    except:
        return None

    fields = {}
    for key in ['status', 'topology', 'collective', 'algorithm', 'protocolModel',
                'numGpus', 'dataSize', 'bandwidthGbps', 'latencyNs',
                'startupLLNs', 'startupLL128Ns', 'startupSIMPLENs', 'startupNVLSNs',
                'simTimeUs', 'ber', 'fecN', 'fecK', 'fecT', 'llrEnabled',
                'vcCredits', 'numLanes', 'linkDataRate', 'injectMemTraffic',
                'memTrafficBandwidth']:
        m = re.search(rf'^{key}=([^\n]+)', content, re.MULTILINE)
        if m:
            fields[key] = m.group(1).strip()
    return fields


def parse_experiment(log_dir, out_csv, cid_prefix=None):
    log_dir = Path(log_dir)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    logs = list(log_dir.glob("*.log"))
    if not logs:
        print(f"No logs in {log_dir}")
        return

    rows = []
    for log_path in sorted(logs):
        cid = log_path.stem
        if cid == "status":
            continue
        fields = parse_log(log_path)
        if not fields:
            continue
        fields['config_id'] = cid
        rows.append(fields)

    if not rows:
        print(f"No parsed rows from {log_dir}")
        return

    all_keys = set()
    for r in rows:
        all_keys.update(r.keys())
    fieldnames = ['config_id'] + sorted(all_keys - {'config_id'})

    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(f"Parsed {len(rows)} logs -> {out_csv}")


def main():
    exp_filter = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, (log_dir, out_csv) in EXPERIMENTS.items():
        if exp_filter != "all" and exp_filter != name:
            continue
        parse_experiment(log_dir, out_csv)


if __name__ == "__main__":
    main()
