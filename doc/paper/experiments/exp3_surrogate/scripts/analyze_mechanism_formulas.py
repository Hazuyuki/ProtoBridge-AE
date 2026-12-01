#!/usr/bin/env python3
"""Validate each surrogate mechanism and quantify leave-one-term-out error."""

from __future__ import annotations

import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path


import numpy as np


SCRIPT = Path(__file__).resolve()
PAPER_ROOT = SCRIPT.parents[3]
OUTPUT = SCRIPT.parents[5] / "runs/paper"
MECHANISM_RESULTS = OUTPUT / "mechanisms/mechanism_validation_results.csv"
OPERATION_RESULTS = OUTPUT / "mechanism-formulas/runs.csv"
CONTENTION_RESULTS = OUTPUT / "mechanisms/contention.csv"
VALIDATION_CSV = OUTPUT / "mechanisms/formula-validation.csv"
ABLATION_CSV = OUTPUT / "mechanisms/formula-ablation.csv"
SIZES = [1, 4, 16, 64, 256]
WIRE_HEADER_BYTES = 41

sys.path.insert(0, str(PAPER_ROOT / "experiments"))
from whitebox_surrogate_v2 import make_surrogate  # noqa: E402


def mape(observed: list[float], predicted: list[float]) -> float:
    return float(
        np.mean(
            np.abs(np.asarray(predicted) - np.asarray(observed))
            / np.asarray(observed)
            * 100.0
        )
    )


def wire_time(payload_bytes: int, rate_bps: float) -> float:
    """Match ns-3's nanosecond resolution for packet serialization."""
    return round(
        (payload_bytes + WIRE_HEADER_BYTES) * 8 / rate_bps * 1e9
    ) * 1e-9


def load_microbenchmarks() -> list[dict[str, str]]:
    with MECHANISM_RESULTS.open(newline="", encoding="ascii") as source:
        return list(csv.DictReader(source))


def load_operation_means() -> dict[tuple[str, int], float]:
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    pattern = re.compile(
        r"e3m_(\w+)_s(\d+)_cr(\d+)_ber([\d.]+)_r(\d+)"
    )
    with OPERATION_RESULTS.open(newline="", encoding="ascii") as source:
        for row in csv.DictReader(source):
            match = pattern.fullmatch(row["config_id"])
            if not match or row["status"] != "complete":
                continue
            grouped[(match.group(1), int(match.group(2)))].append(
                float(row["simTimeUs"])
            )
    return {
        key: float(np.mean(values))
        for key, values in grouped.items()
    }


def load_contention_runs() -> list[dict[str, str]]:
    with CONTENTION_RESULTS.open(newline="", encoding="ascii") as source:
        return list(csv.DictReader(source))


def credit_rows(microbenchmarks: list[dict[str, str]]) -> list[dict[str, float]]:
    rows = []
    for row in microbenchmarks:
        if row["mechanism"] != "credit" or row["scenario"] != "size_sweep":
            continue
        rate = float(row["rate_gbps"]) * 1e9
        delay = float(row["delay_ns"]) * 1e-9
        payload = int(row["payload_bytes"])
        packets = int(row["packet_count"])
        credits = int(row["credits"])
        packet_time = wire_time(payload, rate)
        credit_time = wire_time(0, rate)
        serial_latency = packets * packet_time
        base_latency = serial_latency + delay
        observed_latency = packets * payload / float(row["simulated"])
        credit_bdp = (packet_time + 2 * delay + credit_time) / packet_time
        credit_factor = max(1.0, credit_bdp / credits)
        formula_latency = serial_latency * credit_factor + delay
        rows.append(
            {
                "mechanism": "Credit pressure",
                "size_mib": packets * payload / 1024**2,
                "observed": observed_latency / base_latency,
                "formula": formula_latency / base_latency,
                "without_term": 1.0,
            }
        )
    return sorted(rows, key=lambda row: row["size_mib"])


def fec_rows(microbenchmarks: list[dict[str, str]]) -> list[dict[str, float]]:
    rows = []
    for row in microbenchmarks:
        if row["mechanism"] != "fec_wire" or row["scenario"] != "size_sweep":
            continue
        payload = int(row["payload_bytes"])
        codewords = math.ceil(payload * 8 / (514 * 10))
        formula_bytes = math.ceil(codewords * 544 * 10 / 8)
        rows.append(
            {
                "mechanism": "FEC coding",
                "size_mib": payload / 1024**2,
                "observed": float(row["simulated"]) / payload,
                "formula": formula_bytes / payload,
                "without_term": 1.0,
            }
        )
    return sorted(rows, key=lambda row: row["size_mib"])


def retry_rows(operation_means: dict[tuple[str, int], float]) -> list[dict[str, float]]:
    model = make_surrogate("tree")
    rows = []
    for size_mib in SIZES:
        size = size_mib * 1024**2
        observed = (
            operation_means[("retry", size)]
            / operation_means[("retry_base", size)]
        )
        common = dict(
            data_bytes=size,
            num_gpus=8,
            algo="tree",
            credits=128,
            startup_us=15.0,
            fec_enabled=True,
            fec_n=550,
            fec_k=514,
            fec_t=18,
        )
        base = model.predict(**common)
        formula = model.predict(
            **common,
            ber=1e-3,
            llr_enabled=True,
            retry_mode="sack",
        )
        rows.append(
            {
                "mechanism": "High-BER retry",
                "size_mib": size_mib,
                "observed": observed,
                "formula": formula / base,
                "without_term": 1.0,
            }
        )
    return rows


def contention_rows(
    contention_runs: list[dict[str, str]],
) -> list[dict[str, float]]:
    rows = []
    for row in contention_runs:
        if (
            not math.isclose(float(row["offered_load"]), 0.10)
            or int(row["burst_packets"]) != 1
        ):
            continue
        baseline = float(row["baseline_us"])
        rows.append(
            {
                "mechanism": "Output contention",
                "size_mib": float(row["size_mib"]),
                "observed": float(row["simulated_us"]) / baseline,
                "formula": float(row["formula_us"]) / baseline,
                "without_term": 1.0,
            }
        )
    rows.sort(key=lambda row: row["size_mib"])
    if [row["size_mib"] for row in rows] != [float(size) for size in SIZES]:
        raise ValueError("Static-contention results do not cover the size sweep")
    return rows


def write_csvs(rows: list[dict[str, float]]) -> list[dict[str, float]]:
    VALIDATION_CSV.parent.mkdir(parents=True, exist_ok=True)
    with VALIDATION_CSV.open("w", newline="", encoding="ascii") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    ablation = []
    mechanisms = list(dict.fromkeys(row["mechanism"] for row in rows))
    for mechanism in mechanisms:
        subset = [row for row in rows if row["mechanism"] == mechanism]
        observed = [row["observed"] for row in subset]
        formula = [row["formula"] for row in subset]
        without = [row["without_term"] for row in subset]
        ablation.append(
            {
                "mechanism": mechanism,
                "full_mape_pct": mape(observed, formula),
                "without_term_mape_pct": mape(observed, without),
            }
        )
    with ABLATION_CSV.open("w", newline="", encoding="ascii") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(ablation[0]))
        writer.writeheader()
        writer.writerows(ablation)
    return ablation


def main() -> None:
    microbenchmarks = load_microbenchmarks()
    operation_means = load_operation_means()
    contention_runs = load_contention_runs()
    rows = (
        credit_rows(microbenchmarks)
        + fec_rows(microbenchmarks)
        + retry_rows(operation_means)
        + contention_rows(contention_runs)
    )
    ablation = write_csvs(rows)
    for row in ablation:
        print(
            f"{row['mechanism']}: full={row['full_mape_pct']:.2f}% "
            f"without={row['without_term_mape_pct']:.2f}%"
        )
    print(f"validation: {VALIDATION_CSV}")
    print(f"ablation: {ABLATION_CSV}")


if __name__ == "__main__":
    main()
