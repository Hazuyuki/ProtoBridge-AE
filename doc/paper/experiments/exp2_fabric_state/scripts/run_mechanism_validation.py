#!/usr/bin/env python3
"""Run deterministic packet-mechanism checks and compare with independent oracles."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).resolve().parents[5] / "runs/paper/mechanisms"
RAW_PATH = OUTPUT / "mechanism_validation_raw.csv"
RESULT_PATH = OUTPUT / "mechanism_validation_results.csv"
SUMMARY_PATH = OUTPUT / "mechanism_validation_summary.csv"
FABRIC_HEADER_BYTES = 39
PPP_HEADER_BYTES = 2
WIRE_HEADER_BYTES = FABRIC_HEADER_BYTES + PPP_HEADER_BYTES


def ns_round(seconds: float) -> float:
    """Match ns-3's nanosecond time resolution for serialization delays."""
    return round(seconds * 1e9) * 1e-9


def wire_time(payload_bytes: int, rate_bps: float) -> float:
    return ns_round((payload_bytes + WIRE_HEADER_BYTES) * 8 / rate_bps)


def link_oracle(row: dict[str, str]) -> float:
    rate = float(row["rate_gbps"]) * 1e9
    delay = float(row["delay_ns"]) * 1e-9
    return delay + wire_time(int(row["payload_bytes"]), rate)


def credit_oracle(row: dict[str, str]) -> float:
    rate = float(row["rate_gbps"]) * 1e9
    delay = float(row["delay_ns"]) * 1e-9
    payload = int(row["payload_bytes"])
    packet_count = int(row["packet_count"])
    credits = int(row["credits"])
    data_tx = wire_time(payload, rate)
    credit_tx = ns_round(WIRE_HEADER_BYTES * 8 / rate)

    starts: list[float] = []
    for packet in range(packet_count):
        start = starts[-1] + data_tx if starts else 0.0
        if packet >= credits:
            credit_return = starts[packet - credits] + data_tx + 2 * delay + credit_tx
            start = max(start, credit_return)
        starts.append(start)
    completion = starts[-1] + data_tx + delay
    return payload * packet_count / completion


def contention_oracle(row: dict[str, str]) -> float:
    rate = float(row["rate_gbps"]) * 1e9
    delay = float(row["delay_ns"]) * 1e-9
    payload = int(row["payload_bytes"])
    packets_per_flow = int(row["packet_count"])
    data_tx = wire_time(payload, rate)
    output_packets = packets_per_flow if row["scenario"] == "disjoint_outputs" else 2 * packets_per_flow
    completion = (output_packets + 1) * data_tx + 2 * delay
    return 2 * payload * packets_per_flow / completion


def fec_oracle(row: dict[str, str]) -> float:
    ber = float(row["input_value"])
    symbol_error = 1.0 - (1.0 - ber) ** 10
    return math.fsum(
        math.exp(
            math.lgamma(545)
            - math.lgamma(errors + 1)
            - math.lgamma(545 - errors)
            + errors * math.log(symbol_error)
            + (544 - errors) * math.log1p(-symbol_error)
        )
        for errors in range(16, 545)
    )


def oracle(row: dict[str, str]) -> float:
    mechanism = row["mechanism"]
    if mechanism == "link":
        return link_oracle(row)
    if mechanism == "credit":
        return credit_oracle(row)
    if mechanism == "contention":
        return contention_oracle(row)
    if mechanism == "fec":
        return fec_oracle(row)
    if mechanism == "fec_wire":
        payload = int(row["payload_bytes"])
        codewords = math.ceil(payload * 8 / (514 * 10))
        return math.ceil(codewords * 544 * 10 / 8)
    if mechanism == "retry":
        return 5.0 if row["scenario"] == "gbn" else 1.0
    if mechanism == "retry_buffer":
        return 2.0
    raise ValueError(f"No oracle for {mechanism}")


def annotate() -> list[dict[str, str | float]]:
    with RAW_PATH.open(newline="", encoding="ascii") as source:
        rows = list(csv.DictReader(source))

    annotated: list[dict[str, str | float]] = []
    for row in rows:
        simulated = float(row["simulated"])
        expected = oracle(row)
        scale = max(abs(expected), 1e-30)
        relative_error = abs(simulated - expected) / scale * 100.0
        annotated.append(
            {
                **row,
                "simulated": simulated,
                "oracle": expected,
                "absolute_error": abs(simulated - expected),
                "relative_error_pct": relative_error,
            }
        )

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULT_PATH.open("w", newline="", encoding="ascii") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(annotated[0]))
        writer.writeheader()
        writer.writerows(annotated)
    return annotated


def write_summary(
    rows: list[dict[str, str | float]],
) -> dict[str, tuple[int, str, float, float]]:
    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["mechanism"])].append(
            (float(row["relative_error_pct"]), float(row["absolute_error"]))
        )

    summary: dict[str, tuple[int, str, float, float]] = {}
    for mechanism, errors in grouped.items():
        metric = "absolute_probability" if mechanism == "fec" else "relative_error_pct"
        index = 1 if mechanism == "fec" else 0
        values = [error[index] for error in errors]
        summary[mechanism] = (len(errors), metric, float(np.mean(values)), max(values))
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", newline="", encoding="ascii") as destination:
        writer = csv.writer(destination)
        writer.writerow(
            ["mechanism", "cases", "metric", "mean_error", "max_error"]
        )
        for mechanism, values in summary.items():
            writer.writerow([mechanism, *values])
    return summary


def verify(rows: list[dict[str, str | float]]) -> None:
    failures = [
        row
        for row in rows
        if (
            str(row["mechanism"]) == "fec"
            and float(row["absolute_error"]) > 5e-13
        )
        or (
            str(row["mechanism"]) != "fec"
            and float(row["relative_error_pct"]) > 1e-6
        )
    ]
    if failures:
        details = ", ".join(
            f"{row['mechanism']}/{row['case_id']}={float(row['relative_error_pct']):.3g}%"
            for row in failures
        )
        raise RuntimeError(f"Mechanism-oracle mismatch: {details}")
