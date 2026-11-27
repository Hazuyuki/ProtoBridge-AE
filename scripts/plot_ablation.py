#!/usr/bin/env python3
"""
Plot ablation study figures and tables (Table 10, Table 11).

Reads fec_strength_ablation.json (I5) and llr_policy_ablation.json (I7)
and emits Table 10 (FEC strength) and Table 11 (LLR policy) summaries.

Usage: python3 scripts/plot_ablation.py
"""

import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
I5_PATH = os.path.join(REPO_ROOT, "configs", "results", "calibration", "fec_strength_ablation.json")
I7_PATH = os.path.join(REPO_ROOT, "configs", "results", "calibration", "llr_policy_ablation.json")
I8_PATH = os.path.join(REPO_ROOT, "configs", "results", "calibration", "llr_unprotected_stress_ablation.json")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def avg_latency(results):
    """Return (avg_us, n_seeds) for completed entries."""
    valid = [r["simTimeUs"] for r in results if r["simTimeUs"] is not None]
    if not valid:
        return None, 0
    return sum(valid) / len(valid), len(valid)


def compute_p_uncorrectable(n, k, t, ber):
    """Compute P(uncorrectable) for RS(N,K,T) at given BER.
    RS symbol = 10 bits (GF(2^10)).
    """
    import math
    p_sym = 1.0 - (1.0 - ber) ** 10
    cumulative = 0.0
    for i in range(t + 1):
        log_term = (math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1))
        if i > 0:
            log_term += i * math.log(p_sym)
        if n > i:
            log_term += (n - i) * math.log(1.0 - p_sym)
        cumulative += math.exp(log_term)
    p = 1.0 - cumulative
    return max(0.0, p)  # clamp to [0,1] for floating-point stability


def table_10(i5_data):
    """Generate Table 10: Ablation — FEC strength."""
    print("## Table 10: Ablation — FEC Strength (RS(544,514,T))")
    print()
    print("| T | Latency 1MB BER=0 (us) | Latency 1MB BER=1e-8 (us) | Latency 1MB BER=1e-7 (us) | "
          "Latency 256MB BER=0 (us) | Latency 256MB BER=1e-8 (us) | Latency 256MB BER=1e-7 (us) | "
          "P(uncorrectable) BER=1e-8 | P(uncorrectable) BER=1e-7 |")
    print("|---|------------------------|---------------------------|---------------------------|"
          "--------------------------|----------------------------|----------------------------|"
          "---------------------------|---------------------------|")

    for t_val in sorted(set(r["fecT"] for r in i5_data)):
        row = [str(t_val)]
        for size_mb in [1, 256]:
            for ber in [0, 1e-8, 1e-7]:
                subset = [r for r in i5_data
                          if r["fecT"] == t_val
                          and abs(r["dataSizeMB"] - size_mb) < 0.1
                          and abs(r["ber"] - ber) < 1e-12]
                avg, n = avg_latency(subset)
                if avg is not None:
                    row.append(f"{avg:.1f}")
                else:
                    row.append("STALL")
        p_unc_1e8 = compute_p_uncorrectable(544, 514, t_val, 1e-8)
        p_unc_1e7 = compute_p_uncorrectable(544, 514, t_val, 1e-7)
        row.append(f"{p_unc_1e8:.2e}")
        row.append(f"{p_unc_1e7:.2e}")
        print("| " + " | ".join(row) + " |")

    # Verify: higher T should have lower or equal P(uncorrectable)
    print()
    print("**Assertions:**")
    for ber in [1e-8, 1e-7]:
        p_vals = []
        for t_val in sorted(set(r["fecT"] for r in i5_data)):
            p = compute_p_uncorrectable(544, 514, t_val, ber)
            p_vals.append((t_val, p))
        for i in range(len(p_vals) - 1):
            assert p_vals[i][1] >= p_vals[i+1][1], \
                f"FAIL: P(uncorrectable) at T={p_vals[i][0]} ({p_vals[i][1]:.2e}) " \
                f"< T={p_vals[i+1][0]} ({p_vals[i+1][1]:.2e}) at BER={ber}"
        print(f"  PASS: P(uncorrectable) monotonic decreasing with T at BER={ber}")

    # Verify: all FEC configs at BER=1e-8 should complete (vs no-FEC which stalls)
    for t_val in sorted(set(r["fecT"] for r in i5_data)):
        for size_mb in [1, 256]:
            subset = [r for r in i5_data
                      if r["fecT"] == t_val
                      and abs(r["dataSizeMB"] - size_mb) < 0.1
                      and abs(r["ber"] - 1e-8) < 1e-12]
            completed = sum(1 for r in subset if r["simTimeUs"] is not None)
            assert completed == len(subset), \
                f"FAIL: FEC T={t_val} {size_mb}MB BER=1e-8: {completed}/{len(subset)} complete"
    print(f"  PASS: all FEC configs complete at BER=1e-8")


def table_11(i7_data, i8_data=None):
    """Generate Table 11: Ablation — LLR policy.
    i7_data: FEC-protected sweep (BER=1e-8, RS(544,514,15))
    i8_data: Unprotected LLR stress sweep (BER=1e-7, no FEC) — optional.
    """
    print()
    print("## Table 11: Ablation — LLR Policy (A800 ring, 256MB)")
    print()

    # Part A: FEC-protected I7 results
    print("### FEC-Protected (RS(544,514,15), BER=1e-8)")
    print()
    print("| Parameter | Values Tested | Avg Latency (us) | Completed/Total | Finding |")
    print("|-----------|---------------|-----------------|-----------------|---------|")

    i7_buf = [r for r in i7_data if r["experiment"] == "I7_buffer"]
    i7_retry = [r for r in i7_data if r["experiment"] == "I7_retry"]

    buf_values = sorted(set(r["llrBufferSize"] for r in i7_buf))
    retry_values = sorted(set(r["llrRetryLimit"] for r in i7_retry))

    all_buf_avg, _ = avg_latency(i7_buf)
    all_buf_complete = sum(1 for r in i7_buf if r["simTimeUs"] is not None)
    print(f"| Buffer size | {{{','.join(str(v) for v in buf_values)}}} | {all_buf_avg:.1f} | {all_buf_complete}/{len(i7_buf)} | All buffer sizes complete identically — FEC absorbs all errors |")

    all_retry_avg, _ = avg_latency(i7_retry)
    all_retry_complete = sum(1 for r in i7_retry if r["simTimeUs"] is not None)
    print(f"| Retry limit | {{{','.join(str(v) for v in retry_values)}}} | {all_retry_avg:.1f} | {all_retry_complete}/{len(i7_retry)} | All retry limits complete identically — FEC absorbs all errors |")

    print()
    print("**FEC-Protected Assertions:**")
    # Verify all I7 records are FEC-enabled, BER=1e-8, fecT=15, dataSize=256MB, complete
    for r in i7_data:
        assert r.get("fecEnabled") == 1, f"FAIL I7: expected fecEnabled=1, got {r.get('fecEnabled')}"
        assert r.get("fecT") == 15, f"FAIL I7: expected fecT=15, got {r.get('fecT')}"
        assert abs(r.get("ber", 0) - 1e-8) < 1e-12, f"FAIL I7: expected BER=1e-8, got {r.get('ber')}"
        assert abs(r["dataSizeMB"] - 256) < 0.1, f"FAIL I7: expected 256MB, got {r['dataSizeMB']}"
        assert r["simTimeUs"] is not None, f"FAIL I7: expected complete, got status={r.get('status')}"
    print(f"  PASS: all {len(i7_data)} I7 records are FEC-enabled, BER=1e-8, fecT=15, complete")

    # Verify equal latency within 1us tolerance
    all_latencies = [r["simTimeUs"] for r in i7_data if r["simTimeUs"] is not None]
    if all_latencies:
        min_lat, max_lat = min(all_latencies), max(all_latencies)
        assert max_lat - min_lat < 1.0, \
            f"FAIL I7: latency range [{min_lat}, {max_lat}] exceeds 1us tolerance"
        print(f"  PASS: all {len(all_latencies)} I7 latencies within 1us (min={min_lat:.1f}, max={max_lat:.1f})")

    # Part B: Unprotected I8 results (if available)
    if i8_data is not None and len(i8_data) > 0:
        print()
        print("### Unprotected (no-FEC, BER=1e-7)")
        print()
        print("| Parameter | Value | Avg Latency (us) | Completed/Total | Notes |")
        print("|-----------|-------|-----------------|-----------------|-------|")

        i8_buf = [r for r in i8_data if r["config"].startswith("LLR_buf=")]
        i8_retry = [r for r in i8_data if r["config"].startswith("LLR_retryLimit=")]

        for buf_size in sorted(set(r.get("llrBufferSize", 0) for r in i8_buf)):
            subset = [r for r in i8_buf if r.get("llrBufferSize") == buf_size]
            avg, n = avg_latency(subset)
            completed = sum(1 for r in subset if r["simTimeUs"] is not None)
            total = len(subset)
            if avg is not None:
                print(f"| Buffer size | {buf_size} | {avg:.1f} | {completed}/{total} | |")
            else:
                print(f"| Buffer size | {buf_size} | STALL | {completed}/{total} | buffer overflow |")

        for rl in sorted(set(r.get("llrRetryLimit", 0) for r in i8_retry)):
            subset = [r for r in i8_retry if r.get("llrRetryLimit") == rl]
            avg, n = avg_latency(subset)
            completed = sum(1 for r in subset if r["simTimeUs"] is not None)
            total = len(subset)
            if avg is not None:
                print(f"| Retry limit | {rl} | {avg:.1f} | {completed}/{total} | |")
            else:
                print(f"| Retry limit | {rl} | STALL | {completed}/{total} | retry exhaustion |")

        print()
        print("**Unprotected Assertions:**")
        for r in i8_data:
            assert r.get("fecEnabled") == 0, f"FAIL I8: expected fecEnabled=0"
            assert abs(r.get("ber", 0) - 1e-7) < 1e-12, f"FAIL I8: expected BER=1e-7"
        print(f"  PASS: all {len(i8_data)} I8 records are no-FEC, BER=1e-7")


def assert_grid_coverage(i5_data, i7_data):
    """Verify expected parameter grids are fully covered."""
    print("## Grid Coverage Assertions")

    # I5 grid: fecT={0,5,10,15} × sizes={1,256} × BER={0,1e-8,1e-7} × seeds={1,2,3}
    expected_fecT = {0, 5, 10, 15}
    expected_sizes_mb = {1.0, 256.0}
    expected_bers = {0.0, 1e-8, 1e-7}
    expected_seeds = {1, 2, 3}

    actual_fecT = set(r["fecT"] for r in i5_data)
    actual_sizes = set(r["dataSizeMB"] for r in i5_data)
    actual_bers = set(r["ber"] for r in i5_data)
    actual_seeds = set(r["seed"] for r in i5_data)

    assert actual_fecT == expected_fecT, \
        f"FAIL I5 fecT: expected {expected_fecT}, got {actual_fecT}"
    print(f"  PASS I5 fecT: {sorted(actual_fecT)}")

    assert actual_sizes == expected_sizes_mb, \
        f"FAIL I5 sizes: expected {expected_sizes_mb}, got {actual_sizes}"
    print(f"  PASS I5 sizes: {sorted(actual_sizes)}")

    # BER fuzzy match (floating point)
    assert all(any(abs(b - eb) < 1e-12 for eb in expected_bers) for b in actual_bers), \
        f"FAIL I5 BER: expected {expected_bers}, got {actual_bers}"
    print(f"  PASS I5 BER: {sorted(actual_bers)}")

    assert actual_seeds == expected_seeds, \
        f"FAIL I5 seeds: expected {expected_seeds}, got {actual_seeds}"
    print(f"  PASS I5 seeds: {sorted(actual_seeds)}")

    # Verify every grid cell has exactly 3 seeds
    for t_val in expected_fecT:
        for size_mb in expected_sizes_mb:
            for ber in expected_bers:
                subset = [r for r in i5_data
                          if r["fecT"] == t_val
                          and abs(r["dataSizeMB"] - size_mb) < 0.1
                          and abs(r["ber"] - ber) < 1e-12]
                assert len(subset) == 3, \
                    f"FAIL I5 T={t_val} {size_mb}MB BER={ber}: {len(subset)} seeds (expected 3)"
    print(f"  PASS I5: all {len(expected_fecT) * len(expected_sizes_mb) * len(expected_bers)} grid cells have 3 seeds")

    # I7 grid: buffer={4,8,16,32} × seeds={1,2,3}, retryLimit={1,3,5,10} × seeds={1,2,3}
    i7_buf = [r for r in i7_data if r["experiment"] == "I7_buffer"]
    i7_retry = [r for r in i7_data if r["experiment"] == "I7_retry"]

    expected_buffers = {4, 8, 16, 32}
    expected_retry_limits = {1, 3, 5, 10}

    actual_buffers = set(r["llrBufferSize"] for r in i7_buf)
    actual_retry_limits = set(r["llrRetryLimit"] for r in i7_retry)

    assert actual_buffers == expected_buffers, \
        f"FAIL I7 buffers: expected {expected_buffers}, got {actual_buffers}"
    print(f"  PASS I7 buffers: {sorted(actual_buffers)}")

    assert actual_retry_limits == expected_retry_limits, \
        f"FAIL I7 retry limits: expected {expected_retry_limits}, got {actual_retry_limits}"
    print(f"  PASS I7 retry limits: {sorted(actual_retry_limits)}")

    for buf_size in expected_buffers:
        subset = [r for r in i7_buf if r["llrBufferSize"] == buf_size]
        assert len(subset) == 3, \
            f"FAIL I7 buffer={buf_size}: {len(subset)} seeds (expected 3)"
    print(f"  PASS I7 buffer: all {len(expected_buffers)} values have 3 seeds")

    for retry_limit in expected_retry_limits:
        subset = [r for r in i7_retry if r["llrRetryLimit"] == retry_limit]
        assert len(subset) == 3, \
            f"FAIL I7 retryLimit={retry_limit}: {len(subset)} seeds (expected 3)"
    print(f"  PASS I7 retry limit: all {len(expected_retry_limits)} values have 3 seeds")

    # Verify total record counts
    expected_i5_total = len(expected_fecT) * len(expected_sizes_mb) * len(expected_bers) * len(expected_seeds)
    expected_i7_total = (len(expected_buffers) + len(expected_retry_limits)) * len(expected_seeds)
    assert len(i5_data) == expected_i5_total, \
        f"FAIL I5 total: expected {expected_i5_total}, got {len(i5_data)}"
    assert len(i7_data) == expected_i7_total, \
        f"FAIL I7 total: expected {expected_i7_total}, got {len(i7_data)}"
    print(f"  PASS I5 total: {len(i5_data)} == {expected_i5_total}")
    print(f"  PASS I7 total: {len(i7_data)} == {expected_i7_total}")


def assert_i8_grid_coverage(i8_data):
    """Verify I8 parameter grid: 4 buffer values × 3 seeds + 4 retry limits × 3 seeds = 24 records."""
    expected_buffers = {4, 8, 16, 32}
    expected_retry_limits = {1, 3, 5, 10}
    expected_seeds = {1, 2, 3}

    i8_buf = [r for r in i8_data if r["experiment"] == "I8_buffer"]
    i8_retry = [r for r in i8_data if r["experiment"] == "I8_retry"]

    assert len(i8_buf) == 12, f"FAIL I8 buffer: expected 12, got {len(i8_buf)}"
    assert len(i8_retry) == 12, f"FAIL I8 retry: expected 12, got {len(i8_retry)}"
    assert len(i8_data) == 24, f"FAIL I8 total: expected 24, got {len(i8_data)}"

    actual_buffers = set(r["llrBufferSize"] for r in i8_buf)
    actual_retry_limits = set(r["llrRetryLimit"] for r in i8_retry)

    assert actual_buffers == expected_buffers, \
        f"FAIL I8 buffers: expected {expected_buffers}, got {actual_buffers}"
    assert actual_retry_limits == expected_retry_limits, \
        f"FAIL I8 retry limits: expected {expected_retry_limits}, got {actual_retry_limits}"

    for buf_size in expected_buffers:
        subset = [r for r in i8_buf if r["llrBufferSize"] == buf_size]
        actual_seeds = set(r["seed"] for r in subset)
        assert actual_seeds == expected_seeds, \
            f"FAIL I8 buffer={buf_size} seeds: expected {expected_seeds}, got {actual_seeds}"
    print(f"  PASS I8 buffer: all {len(expected_buffers)} values have 3 seeds")

    for rl in expected_retry_limits:
        subset = [r for r in i8_retry if r["llrRetryLimit"] == rl]
        actual_seeds = set(r["seed"] for r in subset)
        assert actual_seeds == expected_seeds, \
            f"FAIL I8 retryLimit={rl} seeds: expected {expected_seeds}, got {actual_seeds}"
    print(f"  PASS I8 retry limit: all {len(expected_retry_limits)} values have 3 seeds")

    # Verify all I8 records: no-FEC, BER=1e-7, 256MB, GBN, complete, non-null latency
    for r in i8_data:
        assert r["fecEnabled"] == 0, f"FAIL I8: expected fecEnabled=0, got {r['fecEnabled']}"
        assert abs(r["ber"] - 1e-7) < 1e-12, f"FAIL I8: expected BER=1e-7, got {r['ber']}"
        assert abs(r["dataSizeMB"] - 256) < 0.1, f"FAIL I8: expected 256MB, got {r['dataSizeMB']}"
        assert r["llrMode"] == "gobackn", f"FAIL I8: expected gobackn, got {r['llrMode']}"
        assert r["simTimeUs"] is not None, f"FAIL I8: expected complete, got status={r.get('status')}"
        assert r["status"] == "complete", f"FAIL I8: expected complete, got {r['status']}"
    print(f"  PASS: all {len(i8_data)} I8 records are no-FEC, BER=1e-7, 256MB, GBN, complete")


def main():
    assert os.path.exists(I5_PATH), f"FAIL: {I5_PATH} not found"
    assert os.path.exists(I7_PATH), f"FAIL: {I7_PATH} not found"
    assert os.path.exists(I8_PATH), f"FAIL: {I8_PATH} not found — run collect_ablation_data.py --i8-only"

    i5_data = load_json(I5_PATH)
    i7_data = load_json(I7_PATH)
    i8_data = load_json(I8_PATH)

    assert len(i5_data) > 0, "FAIL: I5 data is empty"
    assert len(i7_data) > 0, "FAIL: I7 data is empty"
    assert len(i8_data) > 0, "FAIL: I8 data is empty"

    print(f"# Ablation Study Results")
    print(f"I5 (FEC strength): {len(i5_data)} records")
    print(f"I7 (LLR policy): {len(i7_data)} records")
    print(f"I8 (LLR unprotected): {len(i8_data)} records")
    print()

    assert_grid_coverage(i5_data, i7_data)
    assert_i8_grid_coverage(i8_data)
    print()

    table_10(i5_data)
    table_11(i7_data, i8_data)

    print()
    print("All assertions passed.")


if __name__ == "__main__":
    main()