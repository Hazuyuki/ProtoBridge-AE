#!/usr/bin/env python3
"""Run the 1024-GPU optical reliability sensitivity study."""

import argparse
import csv
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_BINARY = ROOT / "build/scratch/ns3.47-gpu-cluster-sim"
DEFAULT_OUTPUT = (
    ROOT / "doc/paper/experiments/exp4_dse/parsed/optical_reliability_1024_runs.csv"
)

FEC_PROFILES = {
    "off": (0, 0, 0, 0),
    "weak_528_514_7": (1, 528, 514, 7),
    "kp4_544_514_15": (1, 544, 514, 15),
    "strong_576_514_31": (1, 576, 514, 31),
}

FIXED_ARGS = [
    "--numGpus=1024",
    "--topology=fattree",
    "--fattreeRadix=32",
    "--collective=allreduce",
    "--algorithm=tree",
    "--dataSize=268435456",
    "--bandwidth=600",
    "--linkDataRate=600",
    "--latency=400",
    "--interSwitchMedium=optical",
    "--fecScope=optical",
    "--llrEnabled=1",
    "--llrRetryLimit=16",
    "--llrReloadBandwidth=4800",
    "--llrReloadLatency=300",
    "--bulkChunkSize=131072",
    "--vcBufferSizeBytes=16777216",
    "--switchVoqDepth=10000",
]

RESULT_FIELDS = [
    "status",
    "simTimeUs",
    "endpointTxPackets",
    "endpointRxPackets",
    "switchTxPackets",
    "switchRxPackets",
    "switchDroppedPackets",
    "switchLinkErrorDrops",
    "switchVoqDrops",
    "retransmittedPackets",
    "retryBufferOverflows",
    "retryBufferPeak",
    "retryBufferCurrent",
    "retryMisses",
    "retrySourceReloads",
    "retrySourceReloadBytes",
    "retrySourceServiceNs",
    "permanentLosses",
    "fecNoError",
    "fecCorrectable",
    "fecUncorrectable",
]


def make_case(study, profile, ber, retry_mode, retry_buffer, seed):
    enabled, n, k, t = FEC_PROFILES[profile]
    return {
        "study": study,
        "fecProfile": profile,
        "fecEnabled": enabled,
        "fecN": n,
        "fecK": k,
        "fecT": t,
        "ber": ber,
        "retryMode": retry_mode,
        "retryBufferEntries": retry_buffer,
        "seed": seed,
    }


def build_cases(seeds):
    cases = []
    fec_bers = [0.0, 1e-9, 1e-6, 1e-5, 5e-5, 1e-4, 2e-4, 3e-4,
                5e-4, 8e-4, 1e-3]
    for profile in FEC_PROFILES:
        for ber in fec_bers:
            for seed in seeds:
                cases.append(make_case("fec_sweep", profile, ber, "sack", 8, seed))

    for ber in [2e-4, 3e-4, 5e-4]:
        for retry_mode in ["gobackn", "sack"]:
            for seed in seeds:
                cases.append(make_case(
                    "retry_strategy", "weak_528_514_7", ber,
                    retry_mode, 8, seed))

    for retry_mode in ["gobackn", "sack"]:
        for retry_buffer in [1, 2, 4, 6, 8, 16]:
            for seed in seeds:
                cases.append(make_case(
                    "retry_buffer", "weak_528_514_7", 3e-4,
                    retry_mode, retry_buffer, seed))
    return cases


def case_key(case):
    return tuple(str(case[name]) for name in [
        "study", "fecProfile", "ber", "retryMode", "retryBufferEntries", "seed"
    ])


def parse_result(stdout):
    parsed = {}
    in_result = False
    for line in stdout.splitlines():
        line = line.strip()
        if line == "RESULT_START":
            in_result = True
            continue
        if line == "RESULT_END":
            break
        if in_result and "=" in line:
            key, value = line.split("=", 1)
            parsed[key] = value
    return parsed


def run_case(binary, case, timeout):
    command = [str(binary), *FIXED_ARGS]
    command.extend([
        f"--berInterRackOptical={case['ber']}",
        f"--fecEnabled={case['fecEnabled']}",
        f"--fecN={case['fecN']}",
        f"--fecK={case['fecK']}",
        f"--fecT={case['fecT']}",
        f"--llrMode={case['retryMode']}",
        f"--llrBufferSize={case['retryBufferEntries']}",
        f"--RngRun={case['seed']}",
    ])
    start = time.monotonic()
    try:
        process = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        result = parse_result(process.stdout)
        row = dict(case)
        row.update({field: result.get(field, "") for field in RESULT_FIELDS})
        row["returnCode"] = process.returncode
        row["wallTimeSec"] = round(time.monotonic() - start, 6)
        row["error"] = process.stderr.strip()[-1000:]
        row["command"] = " ".join(command)
        return row
    except subprocess.TimeoutExpired:
        row = dict(case)
        row.update({field: "" for field in RESULT_FIELDS})
        row["status"] = "timeout"
        row["returnCode"] = -1
        row["wallTimeSec"] = round(time.monotonic() - start, 6)
        row["error"] = f"timeout after {timeout}s"
        row["command"] = " ".join(command)
        return row


def load_completed(path):
    if not path.exists():
        return {}, []
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {case_key(row): row for row in rows}, rows


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "study", "fecProfile", "fecEnabled", "fecN", "fecK", "fecT", "ber",
        "retryMode", "retryBufferEntries", "seed", *RESULT_FIELDS,
        "returnCode", "wallTimeSec", "error", "command",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(rows, key=case_key))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument(
        "--study",
        action="append",
        choices=["fec_sweep", "retry_strategy", "retry_buffer"],
        help="Run only the selected study; may be repeated",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cases = build_cases(range(1, args.seeds + 1))
    selected_studies = set(args.study or [
        "fec_sweep", "retry_strategy", "retry_buffer"
    ])
    cases = [case for case in cases if case["study"] in selected_studies]
    completed, rows = load_completed(args.output)
    if args.force:
        rows = [row for row in rows if row.get("study") not in selected_studies]
        completed = {case_key(row): row for row in rows}
    pending = [case for case in cases if case_key(case) not in completed]
    print(f"Running {len(pending)} of {len(cases)} cases with {args.workers} workers")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_case, args.binary, case, args.timeout): case
            for case in pending
        }
        for index, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows.append(row)
            if index % 10 == 0 or index == len(pending):
                write_rows(args.output, rows)
                print(f"[{index}/{len(pending)}] checkpointed {args.output}")

    write_rows(args.output, rows)


if __name__ == "__main__":
    main()
