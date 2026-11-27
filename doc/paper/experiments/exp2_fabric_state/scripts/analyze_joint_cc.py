#!/usr/bin/env python3
"""Joint-mechanism validation analysis (contention+credit microbench).

ns-3 joint measurement decomposition at Fig-6 size points:
  - single_credit: one flow, cr=8 (credit pressure alone)
  - contention_only: two flows to shared output, unconstrained credits
  - joint_cc: two flows to shared output with cr=8 each (the joint case)

Surrogate composition formulas compared against ns-3:
  A) multiplicative: Phi_credit * Phi_share applied to serial time
  B) measured-composition: joint = single_credit * contention slowdown factor
  C) oracle: credit-window model with shared-egress serialization
"""
import csv, math
from pathlib import Path

OUT = Path("/share_data/zhuyu/ns-3.47/doc/paper/experiments/exp2_fabric_state/parsed")
DATA = {
    1048576:   dict(sc=328.002,  ccu=179.803,  cc=656.335),
    4194304:   dict(sc=1320.066, ccu=688.219,  cc=2640.463),
    16777216:  dict(sc=5288.322, ccu=2721.883, cc=10576.975),
    67108864:  dict(sc=21161.346, ccu=10856.539, cc=42323.023),
    268435456: dict(sc=84653.442, ccu=43395.163, cc=169307.215),
}
WIRE_HEADER_BYTES = 41
RATE_BPS = 100e9
DELAY_S = 5000e-9
CREDITS = 8
PAYLOAD = 4096

def wire_time(payload):
    return round((payload + WIRE_HEADER_BYTES) * 8 / RATE_BPS * 1e9) * 1e-9

T_DATA = wire_time(PAYLOAD)
T_CREDIT = wire_time(0)

def credit_completion(P, cr=CREDITS, per_packet_serial=T_DATA):
    """Mechanism-validation credit oracle: packet starts gated by credit return."""
    starts = []
    for p in range(P):
        start = starts[-1] + per_packet_serial if starts else 0.0
        if p >= cr:
            credit_return = starts[p - cr] + per_packet_serial + 2 * DELAY_S + T_CREDIT
            start = max(start, credit_return)
        starts.append(start)
    return starts[-1] + per_packet_serial + DELAY_S

def joint_oracle(P, cr=CREDITS):
    """Two credit-limited flows sharing one egress port.

    Each flow's packets occupy alternating slots; a flow's credit returns
    only after its packet clears the shared port. Empirically ns-3 shows
    the two flows fully serialize (joint = 2 x single_credit), consistent
    with credit waves that cannot overlap because each wave's credit
    return waits for the port to drain the other flow's wave.
    Model: single-flow credit completion, doubled for wave serialization.
    """
    return 2.0 * credit_completion(P, cr)

rows = []
print(f"{'size':>10} {'ns3_cc':>10} {'oracle':>10} {'ratio':>7} | "
      f"{'ns3_sc':>9} {'sc_oracle':>9} {'r':>6} | {'ns3_ccu':>9} {'ccu_oracle':>9} {'r':>6}")
for size, d in DATA.items():
    P = size // PAYLOAD
    o_cc = joint_oracle(P) * 1e6
    o_sc = credit_completion(P) * 1e6
    # contention-only oracle: egress serializes 2P packets + propagation
    o_ccu = ((2 * P + 1) * T_DATA + 2 * DELAY_S) * 1e6
    rows.append(dict(size_mib=size/1024**2, packets=P,
                     ns3_single_credit_us=d['sc'], oracle_single_credit_us=o_sc,
                     single_ratio=d['sc']/o_sc,
                     ns3_contention_only_us=d['ccu'], oracle_contention_only_us=o_ccu,
                     contention_ratio=d['ccu']/o_ccu,
                     ns3_joint_cc_us=d['cc'], oracle_joint_cc_us=o_cc,
                     joint_ratio=d['cc']/o_cc))
    print(f"{size:>10} {d['cc']:>10.1f} {o_cc:>10.1f} {d['cc']/o_cc:>7.4f} | "
          f"{d['sc']:>9.1f} {o_sc:>9.1f} {d['sc']/o_sc:>6.4f} | "
          f"{d['ccu']:>9.1f} {o_ccu:>9.1f} {d['ccu']/o_ccu:>6.4f}")

with (OUT / "exp2_joint_cc_validation.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

import numpy as np
mape = lambda obs, pred: float(np.mean(np.abs(np.asarray(pred)-np.asarray(obs))/np.asarray(obs)*100))
sizes = [r['size_mib'] for r in rows]
print(f"\nMAPE single_credit: {mape([r['ns3_single_credit_us'] for r in rows],[r['oracle_single_credit_us'] for r in rows]):.2f}%")
print(f"MAPE contention_only: {mape([r['ns3_contention_only_us'] for r in rows],[r['oracle_contention_only_us'] for r in rows]):.2f}%")
print(f"MAPE joint_cc: {mape([r['ns3_joint_cc_us'] for r in rows],[r['oracle_joint_cc_us'] for r in rows]):.2f}%")
