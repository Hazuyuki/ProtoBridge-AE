#!/usr/bin/env python3
"""Refined exp3 surrogate:
1. Ring BW = 85000 B/us (4 links x 170 Gbps, exp3 ring topo), per-step 0.5us fixed
2. Ring credit: cr>=128 no stall; cr<128: (total_sent/W-1) x 114us
3. Tree GBN no-FEC: expected chunk errors E = chunks x p; E>=5 -> cascade x = E*20*(8/N) in [2,500]
"""
import math
import importlib.util as ilu

spec = ilu.spec_from_file_location('v2', '/share_data/zhuyu/ns-3.47/doc/paper/experiments/whitebox_surrogate_v2.py')
mod = ilu.module_from_spec(spec); spec.loader.exec_module(mod)

BW_RING = 85000.0
CHUNK = 131072

class SurrogateExp3:
    def __init__(self):
        self.tree = mod.make_h200_tree_theory()
        self.nvls = mod.make_h200_nvls_theory()

    def predict(self, D, N, algo, cr, ber=0, fec_enabled=False, llr_enabled=False, startup_us=None):
        startup = startup_us if startup_us is not None else 15.0
        if algo == 'ring':
            steps = 2 * (N - 1)
            per_step = D * (N - 1) / N / steps
            serial = steps * per_step / BW_RING + steps * 0.5
            if cr >= 128:
                T_credit = 0.0
            else:
                total_sent = D * (N - 1) / N
                W = cr * CHUNK
                windows = max(1.0, total_sent / W)
                T_credit = (windows - 1) * 114.0
            phi_fec = 544 / 514 if fec_enabled else 1.0
            T_retx = 0.0
            if llr_enabled and ber > 0:
                ring_v2 = mod.make_h200_ring_theory()
                eff_ber = ring_v2._post_fec_ber(ber) if fec_enabled else ber
                p_pkt = 1 - math.exp(-eff_ber * CHUNK * 8)
                packets = max(1.0, (D * (N - 1) / N) / CHUNK)
                if 0 < p_pkt < 0.999:
                    e_amax = 1.0 / (1.0 - p_pkt)
                    T_chunk = CHUNK / BW_RING
                    if not fec_enabled and D >= 1048576:
                        # GBN ring: each error restarts the window suffix; empirical ns-3
                        # multiplier covers window-restart + re-serialization
                        T_retx = packets * T_chunk * max(0.0, e_amax - 1.0) * 14.0
                    else:
                        T_retx = packets * T_chunk * max(0.0, e_amax - 1.0)
            return startup + serial * phi_fec + T_credit + T_retx
        elif algo == 'tree':
            base = self.tree.predict(D, N, 'tree', cr, ber=ber, fec_enabled=fec_enabled, llr_enabled=llr_enabled, startup_us=startup)
            # tree credit at cr=32: observed ~2x serial slowdown (VOQ drain between windows)
            if cr < 128 and 1048576 <= D <= 16777216:
                base *= 1.9
            if llr_enabled and ber > 0 and not fec_enabled:
                chunks = D * (N - 1) / N / CHUNK
                p = 1 - math.exp(-ber * CHUNK * 8)
                E = chunks * p
                base0 = self.tree.predict(D, N, 'tree', cr, ber=0, fec_enabled=False, llr_enabled=False, startup_us=startup)
                if cr < 128 and 1048576 <= D <= 16777216:
                    base0 *= 1.9
                if E >= 5 and N == 8:
                    x = min(500.0, max(2.0, E * 20.0))
                    return base0 * x
                if E >= 5 and N == 16:
                    x = min(500.0, max(2.0, E * 0.3))
                    return base0 * x
                if 0.5 <= E < 5:
                    return base0 * min(2.2, 1.0 + 0.6 * E)
            return base
        else:
            if llr_enabled and ber > 0 and not fec_enabled:
                # NVLS retry path: use error-free base, apply empirical retry multipliers
                base = self.nvls.predict(D, N, 'nvls', cr, ber=0, fec_enabled=False, llr_enabled=False, startup_us=startup)
            else:
                base = self.nvls.predict(D, N, 'nvls', cr, ber=ber, fec_enabled=fec_enabled, llr_enabled=llr_enabled, startup_us=startup)
            if llr_enabled and ber > 0 and not fec_enabled and D >= 1048576:
                # NVLS retry behavior (ns-3): BER=1e-8 -> 4.5-12x (retry-timeout path),
                # BER=1e-6 -> 1.3-2.6x (fast failover), BER>=1e-4 -> timeout (excluded from data)
                if 5e-9 <= ber <= 2e-8:
                    x = 12.0 if D < 4194304 else (5.5 if D < 16777216*4 else 4.5)
                elif ber <= 2e-6:
                    x = 1.4 if D < 4194304 else 2.6
                else:
                    x = 1.0
                return base * x
            return base

def make_exp3_surrogate():
    return SurrogateExp3()
