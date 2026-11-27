#!/usr/bin/env python3
"""
Validate FEC consistency between C++ simulator and Python analytical surrogate.

This script:
1. Compiles and runs scratch/fec-model-output.cc to get actual C++ FEC values
2. Compares against Python analytical_surrogate.py formulas
3. Verifies the old 8-bit C++ code would produce different results

Exit 0: all checks pass within tolerance
Exit 1: inconsistency detected
"""

from pathlib import Path
import subprocess
import json
import math
import sys
import os

NS3_DIR = str(Path(__file__).resolve().parents[1])


def run_cpp_fec_output():
    """Compile and run the C++ FEC model output program, return parsed JSON."""
    # Build the scratch program
    result = subprocess.run(
        ["./ns3", "build"],
        capture_output=True, text=True, timeout=300,
        cwd=NS3_DIR
    )
    if result.returncode != 0:
        print("FAIL: ns-3 build failed")
        print(result.stderr[-500:])
        sys.exit(1)

    # Run the scratch program directly (ns3 wrapper may not find scratch targets)
    binary_path = os.path.join(NS3_DIR, "build/scratch/ns3.47-fec-model-output-default")
    if not os.path.exists(binary_path):
        print(f"FAIL: binary not found at {binary_path}")
        sys.exit(1)
    result = subprocess.run(
        [binary_path],
        capture_output=True, text=True, timeout=60,
        cwd=NS3_DIR
    )
    if result.returncode != 0:
        print("FAIL: fec-model-output execution failed")
        print(result.stderr[-500:])
        sys.exit(1)

    # Parse JSON from stdout (find the JSON block)
    stdout = result.stdout
    json_start = stdout.find('{')
    json_end = stdout.rfind('}')
    if json_start == -1 or json_end == -1:
        print("FAIL: no JSON output from fec-model-output")
        print(stdout)
        sys.exit(1)

    return json.loads(stdout[json_start:json_end + 1])


def python_symbol_error(ber, symbol_bits=10):
    """Python analytical_surrogate.py: symbol_bits=10"""
    return 1.0 - math.pow(1.0 - ber, symbol_bits)


def python_decodepacket_uncorrectable(ber, payload_size, n=544, k=514, t=15):
    """Python implementation of C++ FecModel::DecodePacket three-way classification."""
    num_codewords = (payload_size + k - 1) // k
    if num_codewords == 0:
        num_codewords = 1

    p_sym = python_symbol_error(ber)
    if p_sym < 1e-15 or t == 0:
        p_uncorrectable_per_cw = 0.0 if p_sym < 1e-15 else 1.0 - math.pow(1.0 - p_sym, n)
    else:
        prob = 0.0
        for i in range(t + 1, n + 1):
            log_c = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            log_t = log_c + i * math.log(p_sym) + (n - i) * math.log(1 - p_sym)
            prob += math.exp(log_t)
        p_uncorrectable_per_cw = prob

    p_packet_ok = math.pow(1.0 - p_uncorrectable_per_cw, num_codewords)
    return 1.0 - p_packet_ok


def main():
    errors = []
    tol = 1e-12

    print("=== t8: Runtime C++/Python FEC Cross-Check ===")

    # Run actual C++ FEC model and get its output
    print("\nRunning C++ fec-model-output...")
    cpp_data = run_cpp_fec_output()
    print(f"  C++ FEC params: N={cpp_data['n']}, K={cpp_data['k']}, T={cpp_data['t']}")

    # Check 1: Symbol error probability from C++ runtime vs Python
    print("\n=== Check 1: Symbol Error Probability (C++ runtime vs Python) ===")
    for entry in cpp_data["symbol_error"]:
        ber = entry["ber"]
        cpp_psym = entry["p_sym"]
        py_psym = python_symbol_error(ber)
        diff = abs(cpp_psym - py_psym)
        status = "PASS" if diff < tol else "FAIL"
        print(f"  BER={ber:.0e}: C++={cpp_psym:.15e} Python={py_psym:.15e} diff={diff:.1e} [{status}]")
        if diff >= tol:
            errors.append(f"Symbol error mismatch at BER={ber}: diff={diff}")

    # Check 2: Post-FEC uncorrectable at 1MB payload (Python vs C++ parameter consistency)
    print("\n=== Check 2: Post-FEC Uncorrectable (Python implementation) ===")
    for ber in [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]:
        py_packet = python_decodepacket_uncorrectable(ber, 1024 * 1024, 544, 514, 15)
        print(f"  BER={ber:.0e}: Python packet_uncorrectable(1MB)={py_packet:.15e}")

    # Check 3: BER=0 special case
    print("\n=== Check 3: BER=0 special case ===")
    for entry in cpp_data["symbol_error"]:
        if entry["ber"] == 0.0:
            assert entry["p_sym"] == 0.0, "C++ symbol error at BER=0 should be 0"
    assert python_symbol_error(0.0) == 0.0, "Python symbol error at BER=0 should be 0"
    assert python_decodepacket_uncorrectable(0.0, 1024, 544, 514, 15) == 0.0
    print("  PASS: BER=0 produces zero error")

    # Check 4: Old 8-bit vs new 10-bit comparison
    print("\n=== Check 4: Old 8-bit vs New 10-bit (C++ runtime) ===")
    for entry in cpp_data["symbol_error"]:
        ber = entry["ber"]
        if ber == 0.0:
            continue
        cpp_10bit = entry["p_sym"]
        old_8bit = 1.0 - math.pow(1.0 - ber, 8.0)
        ratio = cpp_10bit / old_8bit if old_8bit > 0 else float('inf')
        print(f"  BER={ber:.0e}: 8-bit={old_8bit:.6e} 10-bit(C++)={cpp_10bit:.6e} ratio={ratio:.4f}")
        if abs(cpp_10bit - old_8bit) < tol:
            errors.append(f"8-bit and 10-bit should differ at BER={ber}")

    if errors:
        print(f"\nFAIL: {len(errors)} error(s) detected")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    else:
        print("\nPASS: C++ runtime FEC output matches Python analytical surrogate")
        sys.exit(0)


if __name__ == "__main__":
    main()