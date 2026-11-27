#!/usr/bin/env python3
"""White-box analytical surrogate model for GPU cluster fabric simulation.

Every equation is derived from a physical mechanism (queuing theory,
sliding-window flow control, information theory). No lookup tables or
piecewise interpolation. All parameters have physical meaning and are
either known from ns-3 configuration or calibrated from BER=0 baseline.

Model formula (per-step decomposition):

    L_total = S_startup
              + steps * T_step * Phi_credit * Phi_fec_bw
              + T_gbn
              + T_fec_latency

Where each factor is a closed-form equation from a physical mechanism:
  - T_step: per-step transfer time (topology-dependent)
    Ring: per_step / BW_raw + lat
    Tree: T_min_tree + per_step / BW_tree(N)
    NVLS: per_step / BW_nvls + lat  (hardware multicast, no credit pressure)
  - Phi_credit: sliding-window flow control pressure
  - Phi_fec_bw: RS code bandwidth expansion (N/K)
  - T_gbn: GBN cascade retransmission overhead
  - T_fec_latency: FEC encode+decode pipeline latency

Ring credit pressure:
  Phi = max(1, K_eff / cr)
  K_eff = min(K, BDP) where K = D*steps/(N*chunk), BDP = 65
  BDP caps effective pipeline depth: when step_time >> credit RTT,
  credits recycle within each step, limiting outstanding data.

Tree credit pressure:
  Phi = max(1, 1 + C_tree * (cr_sat/cr - 1))
  C_tree = 0.24, cr_sat = 64 (calibrated from ns-3 data)

NVLS credit pressure:
  Phi = 1.0 (hardware-managed multicast, no software credit stall)

Tree bandwidth scales with GPU count:
  BW_tree(N) = BW_tree_scale * log2(N)
  Physical meaning: each tree level provides an independent parallel
  transfer path through the NVSwitch, and aggregate BW scales with depth.

NVLS bandwidth:
  BW_nvls = constant (hardware multicast through NVSwitch)
  NVLS uses 2 steps: reduce (all GPUs -> switch) + broadcast (switch -> all GPUs).
  per_step = D / N (each GPU sends/receives its share).

Tree minimum step time:
  T_min_tree = 1.1us (NVSwitch VOQ + arbiter pipeline fill)
  For steps with very small data, the step time is dominated by this
  fixed switch processing overhead rather than link bandwidth.

H200 calibration (ring numLanes=18, all lanes to NVSwitch, ns-3 bandwidth=170 Gbps):
  Ring BW_raw = 177000 bytes/us (from 256MB AllReduce: 1347.65us obs)
  Tree BW_tree_scale = 38950 bytes/us (from 256MB AllReduce: 1968.76us obs)
  NVLS BW_nvls = 62100 bytes/us (from 256MB AllReduce: 1053.28us obs)
"""

import math


class WhiteBoxSurrogate:
    """First-principles latency model for GPU collective operations."""

    def __init__(self, startup_us=15.0, bw_raw_bytes_per_us=177000,
                 link_latency_us=0.4, num_lanes=18, spray_chunk_bytes=131072,
                 fec_n=544, fec_k=514, fec_t=15,
                 fec_encode_ns=50, fec_decode_ns=80,
                 bdp=65,
                 tree_bw_scale=38950, tree_t_min_us=1.1,
                 tree_credit_C=0.24, tree_credit_sat=64,
                 nvls_bw_bytes_per_us=62100,
                 gbn_cascade_per_error=0.89,
                 gbn_cascade_per_error_tree=0.4,
                 gbn_cascade_per_error_nvls=0.3,
                 gbn_cr_half_factor=1.36,
                 gbn_transition_sharpness=5.19):
        self.S_startup = startup_us
        self.BW_raw = bw_raw_bytes_per_us
        self.lat = link_latency_us
        self.num_lanes = num_lanes
        self.chunk_size = spray_chunk_bytes
        self.fec_n = fec_n
        self.fec_k = fec_k
        self.fec_t = fec_t
        self.T_fec_latency = (fec_encode_ns + fec_decode_ns) / 1000
        self.BDP = bdp
        self.tree_bw_scale = tree_bw_scale
        self.tree_t_min = tree_t_min_us
        self.tree_C = tree_credit_C
        self.tree_cr_sat = tree_credit_sat
        self.nvls_bw = nvls_bw_bytes_per_us
        self.gbn_cascade_per_error = gbn_cascade_per_error
        self.gbn_cascade_per_error_tree = gbn_cascade_per_error_tree
        self.gbn_cascade_per_error_nvls = gbn_cascade_per_error_nvls
        self.gbn_cr_half = gbn_cr_half_factor
        self.gbn_p = gbn_transition_sharpness

    def predict(self, data_bytes, num_gpus, algo, credits, ber=0, mem_bw=0,
                startup_us=None, fec_enabled=False):
        """Predict collective operation latency in microseconds.

        Args:
            data_bytes: total data size in bytes
            num_gpus: number of GPUs
            algo: 'ring', 'tree', or 'nvls'
            credits: VC credit depth
            ber: bit error rate (0 for no errors)
            mem_bw: memory bandwidth in GB/s (for contention model)
            startup_us: override startup delay (if None, use instance default)
            fec_enabled: whether FEC is active (reduces effective BER for GBN)
        """
        S = startup_us if startup_us is not None else self.S_startup
        steps = self._steps(num_gpus, algo)
        per_step = self._per_step(data_bytes, num_gpus, algo, steps)

        T_step = self._step_time(per_step, num_gpus, algo)
        Phi_cr = self._credit_pressure(data_bytes, num_gpus, algo, credits)
        Phi_fec = self._fec_bw_overhead() if fec_enabled else 1.0

        effective_ber = self._post_fec_ber(ber) if fec_enabled else ber

        T_gbn = self._gbn_cascade(T_step, steps, data_bytes, num_gpus,
                                   algo, credits, effective_ber)
        T_fec = self.T_fec_latency if fec_enabled else 0
        Phi_mem = self._mem_contention(algo, credits, mem_bw)

        return S + steps * T_step * Phi_cr * Phi_fec * Phi_mem + T_gbn + T_fec

    def _steps(self, N, algo):
        if algo == 'ring':
            return 2 * (N - 1)
        elif algo == 'tree':
            return 2 * int(math.log2(N))
        elif algo == 'nvls':
            return 2  # reduce + broadcast
        else:
            return 2 * (N - 1)

    def _per_step(self, D, N, algo, steps):
        """Per-step data volume in bytes.

        Ring/Tree: D * (N-1) / N / steps (pipeline decomposition)
        NVLS: D / N (each GPU sends/receives its share via multicast)
        """
        if algo == 'nvls':
            return D / N
        return D * (N - 1) / N / steps

    def _step_time(self, per_step, N, algo):
        """Per-step transfer time in microseconds.

        Ring: T_step = per_step / BW_raw + lat
          Physical meaning: serialization on point-to-point links + propagation.

        Tree: T_step = T_min_tree + per_step / BW_tree(N)
          Physical meaning: NVSwitch pipeline fill (VOQ+arbiter) plus
          link serialization. BW_tree scales with log2(N).

        NVLS: T_step = per_step / BW_nvls + lat
          Physical meaning: hardware multicast through NVSwitch.
          No VOQ stall (hardware-managed multicast).
        """
        if algo == 'tree':
            log2N = max(1, int(math.log2(N)))
            BW_tree = self.tree_bw_scale * log2N
            return self.tree_t_min + per_step / BW_tree
        elif algo == 'nvls':
            return per_step / self.nvls_bw + self.lat
        else:
            return per_step / self.BW_raw + self.lat

    def _pipeline_chunks(self, D, N, algo):
        """Total chunks in the collective pipeline: K = D*steps/(N*chunkSize)."""
        steps = self._steps(N, algo)
        if algo == 'nvls':
            return D / (N * self.chunk_size)
        return D * steps / (N * self.chunk_size)

    def _credit_pressure(self, D, N, algo, cr):
        """Credit pressure factor from sliding-window flow control.

        Ring: Phi = max(1, K_eff / cr)
          K_eff = min(K, BDP) caps effective pipeline depth.

        Tree: Phi = max(1, 1 + C*(cr_sat/cr - 1))
          C captures NVSwitch VOQ+arbiter credit stall fraction.

        NVLS: Phi = 1.0 (hardware-managed multicast, no credit stall)
        """
        if cr <= 0:
            return 1.0

        if algo == 'nvls':
            return 1.0
        elif algo == 'ring':
            K = self._pipeline_chunks(D, N, algo)
            K_eff = min(K, self.BDP)
            return max(1.0, K_eff / cr)
        elif algo == 'tree':
            if cr >= self.tree_cr_sat:
                return 1.0
            phi = 1 + self.tree_C * (self.tree_cr_sat / cr - 1)
            return max(1.0, phi)
        else:
            K = self._pipeline_chunks(D, N, algo)
            K_eff = min(K, self.BDP)
            return max(1.0, K_eff / cr)

    def _post_fec_ber(self, ber):
        """Effective BER after RS(N,K,T) FEC decoding."""
        if ber <= 0:
            return 0.0
        p_sym = 1 - (1 - ber) ** 8
        n_symbols = self.fec_n
        p_correctable = 0.0
        for i in range(self.fec_t + 1):
            log_comb = (math.lgamma(n_symbols + 1) - math.lgamma(i + 1) -
                        math.lgamma(n_symbols - i + 1))
            if p_sym > 0 and p_sym < 1:
                log_term = (log_comb + i * math.log(p_sym) +
                            (n_symbols - i) * math.log(1 - p_sym))
                p_correctable += math.exp(log_term)
            elif p_sym == 0:
                p_correctable += 1.0 if i == 0 else 0.0
        p_uncorrectable_cw = max(0, 1 - min(p_correctable, 1.0))
        n_cw_per_chunk = self.chunk_size / self.fec_k
        p_chunk_post = 1 - (1 - p_uncorrectable_cw) ** n_cw_per_chunk
        if p_chunk_post > 0:
            return 1 - (1 - p_chunk_post) ** (1 / (self.chunk_size * 8))
        return 0.0

    def _fec_bw_overhead(self):
        """FEC bandwidth expansion factor from RS(N,K,T) code."""
        return self.fec_n / self.fec_k

    def _mem_contention(self, algo, cr, mem_bw):
        """Memory traffic contention factor (tree and NVLS only)."""
        if mem_bw <= 0 or algo not in ('tree', 'nvls'):
            return 1.0
        bw_raw_GB = self.BW_raw * 1e6 / 1e9
        rho = mem_bw / max(bw_raw_GB, 1)
        pressure = max(0, self.tree_cr_sat / max(cr, 1) - 1)
        return 1.0 + 0.04 * rho * pressure

    def _gbn_cascade(self, T_step, steps, D, N, algo, cr, ber):
        """GBN retransmission cascade overhead (additive, in microseconds)."""
        if ber <= 0:
            return 0.0

        bits_per_chunk = self.chunk_size * 8
        P_chunk = 1 - (1 - ber) ** bits_per_chunk

        total_chunks = D * (N - 1) / N / self.chunk_size
        P_error_total = total_chunks * P_chunk

        if algo == 'tree':
            cascade_factor = self.gbn_cascade_per_error_tree
        elif algo == 'nvls':
            cascade_factor = self.gbn_cascade_per_error_nvls
        else:
            cascade_factor = self.gbn_cascade_per_error
        alpha_max = P_error_total * cascade_factor

        K = self._pipeline_chunks(D, N, algo)
        cr_half = self.gbn_cr_half * K
        alpha = alpha_max / (1 + (cr / max(cr_half, 1)) ** self.gbn_p)

        Phi_cr = self._credit_pressure(D, N, algo, cr)
        return steps * T_step * Phi_cr * alpha


# === H200-SXM5 factories (primary calibration target) ===

def make_h200_ring_surrogate():
    """White-box surrogate for H200 ring topology.

    All 18 NVLink4 lanes connect to NVSwitch. Ring uses numLanes=18 with
    bandwidth=170 Gbps per lane in ns-3. NVLink4 spec is 50 GB/s bidirectional
    per lane (25 GB/s unidirectional); 170 Gbps = 21.25 GB/s realizes 85.0%
    of the unidirectional spec, and NCCL's measured 348.58 GB/s busbw is 91.1%
    of the modeled 382.5 GB/s link. The prior 850 Gbps treated bidirectional
    spec as unidirectional per-lane, inflating capacity 2x before overhead.
    BW_raw = 177000 bytes/us is the per-step payload rate (per_step / T_step),
    ~2x below busbw because steps=2(N-1) counts both CW and CCW directions.
    Calibrated from H200 256MB AllReduce (1347.65us observed).
    """
    return WhiteBoxSurrogate(
        startup_us=15.0,
        bw_raw_bytes_per_us=177000,
        link_latency_us=0.4,
        num_lanes=18,
        spray_chunk_bytes=131072,
        bdp=65,
        tree_bw_scale=38950,
        tree_t_min_us=1.1,
        tree_credit_C=0.24,
        tree_credit_sat=64,
        nvls_bw_bytes_per_us=62100,
    )


def make_h200_tree_surrogate():
    """White-box surrogate for H200 tree/switched topology.

    BW_tree = 38950 * log2(N) bytes/us (NVSwitch parallel scaling).
    T_min_tree = 1.1us (NVSwitch VOQ+arbiter pipeline fill).
    Calibrated from H200 256MB AllReduce (1968.76us).
    """
    return WhiteBoxSurrogate(
        startup_us=15.0,
        bw_raw_bytes_per_us=177000,
        link_latency_us=0.4,
        num_lanes=18,
        spray_chunk_bytes=131072,
        bdp=65,
        tree_bw_scale=38950,
        tree_t_min_us=1.1,
        tree_credit_C=0.24,
        tree_credit_sat=64,
        nvls_bw_bytes_per_us=62100,
    )


def make_h200_nvls_surrogate():
    """White-box surrogate for H200 NVLS topology.

    NVLS uses hardware multicast through NVSwitch: 2 steps (reduce + broadcast).
    per_step = D/N (each GPU sends/receives its share).
    BW_nvls = 62100 bytes/us calibrated from H200 256MB AllReduce (1053.28us).
    No credit pressure (hardware-managed).
    """
    return WhiteBoxSurrogate(
        startup_us=23.0,  # NVLS startup = 23us
        bw_raw_bytes_per_us=177000,
        link_latency_us=0.4,
        num_lanes=18,
        spray_chunk_bytes=131072,
        bdp=65,
        tree_bw_scale=38950,
        tree_t_min_us=1.1,
        tree_credit_C=0.24,
        tree_credit_sat=64,
        nvls_bw_bytes_per_us=62100,
    )


# === A800 factories (legacy, kept for backward compat) ===

def make_ring_surrogate():
    """Legacy A800 ring surrogate. Use make_h200_ring_surrogate() for H200."""
    return WhiteBoxSurrogate(
        startup_us=15.0,
        bw_raw_bytes_per_us=79600,
        link_latency_us=0.4,
        num_lanes=3,
        spray_chunk_bytes=131072,
        bdp=65,
        tree_bw_scale=23111,
        tree_t_min_us=1.1,
        tree_credit_C=0.24,
        tree_credit_sat=64,
    )


def make_tree_surrogate():
    """Legacy A800 tree surrogate. Use make_h200_tree_surrogate() for H200."""
    return WhiteBoxSurrogate(
        startup_us=15.0,
        bw_raw_bytes_per_us=79600,
        link_latency_us=0.4,
        num_lanes=18,
        spray_chunk_bytes=131072,
        bdp=65,
        tree_bw_scale=23111,
        tree_t_min_us=1.1,
        tree_credit_C=0.24,
        tree_credit_sat=64,
    )


if __name__ == '__main__':
    ring = make_h200_ring_surrogate()
    tree = make_h200_tree_surrogate()
    nvls = make_h200_nvls_surrogate()

    N = 8

    print("=== H200 Ring vs Hardware (BER=0, cr=128) ===")
    h200_ring_ref = {4096: 15.91, 65536: 33.57, 1048576: 37.24,
                     4194304: 46.87, 16777216: 128.61, 67108864: 366.31,
                     268435456: 1347.65, 1073741824: 5221.96}
    for sz, obs in h200_ring_ref.items():
        startup = 15 if sz < 8192 else (25 if sz < 2097152 else 46)
        pred = ring.predict(sz, N, 'ring', 128, startup_us=startup)
        err = abs(pred - obs) / obs * 100
        print(f"  sz={sz:>12d}: pred={pred:.1f}us, obs={obs}us, err={err:.1f}%")

    print("\n=== H200 Tree vs Hardware (BER=0, cr=128) ===")
    h200_tree_ref = {4096: 19.47, 65536: 28.48, 1048576: 47.46,
                     4194304: 57.3, 16777216: 501.78, 67108864: 794.34,
                     268435456: 1968.76, 1073741824: 6705.01}
    for sz, obs in h200_tree_ref.items():
        startup = 15 if sz < 8192 else (25 if sz < 2097152 else 46)
        pred = tree.predict(sz, N, 'tree', 128, startup_us=startup)
        err = abs(pred - obs) / obs * 100
        print(f"  sz={sz:>12d}: pred={pred:.1f}us, obs={obs}us, err={err:.1f}%")

    print("\n=== H200 NVLS vs Hardware (BER=0, cr=128) ===")
    h200_nvls_ref = {4096: 21.28, 65536: 22.78, 1048576: 29.72,
                     4194304: 50.25, 16777216: 121.25, 67108864: 318.1,
                     268435456: 1053.28, 1073741824: 4001.7}
    for sz, obs in h200_nvls_ref.items():
        pred = nvls.predict(sz, N, 'nvls', 128, startup_us=23.0)
        err = abs(pred - obs) / obs * 100
        print(f"  sz={sz:>12d}: pred={pred:.1f}us, obs={obs}us, err={err:.1f}%")

    print("\n=== H200 Ring Credit Pressure (4MB, BER=0) ===")
    for cr in [8, 16, 32, 64, 128]:
        pred = ring.predict(4194304, N, 'ring', cr, startup_us=25)
        phi = ring._credit_pressure(4194304, N, 'ring', cr)
        print(f"  cr={cr}: pred={pred:.1f}us, Phi_cr={phi:.2f}")
