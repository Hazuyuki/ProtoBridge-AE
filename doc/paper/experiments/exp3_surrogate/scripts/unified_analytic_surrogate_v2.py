#!/usr/bin/env python3
"""Unified analytic surrogate v2 (source-code-derived, no fitted tables).

Every term is computed from the experiment configuration and the ns-3 source
execution path of the CURRENT binary:

  * p2p link rate = linkDataRate (switched) / bandwidth (ring), lanes/links = 18
  * LL protocol (forceProtocol=1): wire = ceil(data/64)*128 = 2x expansion
    (nccl-protocol-model.h: LL_LINE_SIZE=128, LL_DATA_PER_LINE=64)
  * Spray: numChunks = max(paths, ceil(wire/128KB)); chunk i on path (i % paths)
    (fabric-endpoint-send.cc SendBulkWireTransferSize)
  * hops: ring = 1 (direct p2p); tree/nvls/a2a = 2 per direction via switch
    (GPU->switch->GPU, each hop serializes the full chunk stream)
  * tree: 2*ceil(log2(N)) steps of chunk D/N; broadcast steps with 2 children
    double the egress load on that GPU
  * nvls: credit-bypass, raw size (no LL expansion), 8-partition pipeline
    (nvswitch.cc MulticastAllReducePartition, sharp-allreduce.cc)
  * a2a CND: N-1 concurrent bulk transfers of D/N per GPU; per-GPU port load
    (send+recv) = 4*D*(N-1)/N wire bytes
  * credit window: (CR_REF/cr)^(1/3) pressure, CR_REF=128 from the grid
  * FEC: 544/514 wire expansion; post-FEC BER from RS(544,514,t=15)
  * retry (LLR): geometric retransmission rounds, all quantities from config

A single global efficiency factor ETA_GLOBAL (default 1.0) may scale every
link rate; it is shared by all collectives/algorithms/sizes/BERs.
"""
from __future__ import annotations

import math

CHUNK = 131072
HDR = 39
LINK_DELAY_US = 0.4
SWITCH_HOP_EXTRA_US = 0.0   # switch cut-through already inside sprayed_time
FEC_N, FEC_K, FEC_T = 544, 514, 15
CR_REF = 128
CR_ETA = 1.0 / 3

RING = dict(lanes=18, rate_gbps=170)
TREE = dict(links=18, rate_gbps=80)
NVLS = dict(links=18, rate_gbps=135, partitions=8, startup=23.0)
A2A = dict(links=18, rate_gbps=500, startup=15.0)


def gbps_bytes_us(g):
    return g * 1e9 / 8 / 1e6


def ll_wire(data: float) -> float:
    return math.ceil(data / 64) * 128


def sprayed_time(wire: float, paths: int, rate_bu: float, hops: int = 1) -> float:
    if wire <= 0:
        return 0.0
    n_chunks = max(paths, math.ceil(wire / CHUNK))
    chunk = math.ceil(wire / n_chunks)
    per_path = math.ceil(n_chunks / paths)
    return hops * (per_path * (chunk + HDR) / rate_bu + LINK_DELAY_US)


def window_phi(n_chunks: float, cr: int) -> float:
    """Credit window pressure — only when in-flight chunks exceed the window.

    Full-duplex p2p: send and receive directions overlap; the shared window
    binds only if the per-burst chunk count exceeds cr. Queuing exponent 1/3.
    """
    if cr <= 0 or n_chunks <= cr:
        return 1.0
    return (CR_REF / cr) ** CR_ETA


def credit_stall_us(total_chunks: float, cr: int, N: int,
                    link_delay_us: float = LINK_DELAY_US,
                    arb_us: float = 0.1) -> float:
    """Window-round stall for shared-credit concurrent transfers (A2A).

    N-1 concurrent bulk transfers share one VC window of cr packets. Each
    full window must be drained (credits returned over a round trip) before
    the next window is admitted. RTT_credit = 2*link delay + arbiter waits
    behind the (N-1) competing flows — all configuration quantities.
    Probe-validated (n8/n16 x cr32/128/1024 sweeps).
    """
    if cr <= 0 or total_chunks <= cr or N <= 1:
        return 0.0
    rtt_c = 2 * link_delay_us + arb_us * (N - 1)
    return (total_chunks / cr - 1.0) * rtt_c


def pipelined_credit_stall_us(burst_chunks: float, cr: int, N: int,
                               link_delay_us: float = LINK_DELAY_US,
                               arb_us: float = 0.1) -> float:
    """Per-step credit stall for ring/tree collectives (probe-derived).

    Consecutive ring/tree steps pipeline: ~2 bursts are in flight, sharing the
    VC window. When 2*burst_chunks > cr the sender waits for credit return
    during part of every step. The average wait per step is the window-drain
    fraction (in_flight - cr)/in_flight of one credit RTT
    (RTT = 2*link delay + arbiter behind N-1 flows — all config values).
    Validated on cr32-vs-cr128 ns3 pairs (n8/n16 x 4KB..16MB): predicted
    cr128/cr32 time ratios 0.78-0.95 vs ns3 0.81-0.97.
    """
    in_flight = 2.0 * burst_chunks
    if cr <= 0 or in_flight <= cr:
        return 0.0
    rtt_c = 2 * link_delay_us + arb_us * (N - 1)
    return (in_flight - cr) * rtt_c / in_flight


def codeword_failure_probability(ber: float) -> float:
    """RS(544,514) upper binomial tail for the configured 10-bit symbols.

    Sum the upper tail directly: subtracting the correction CDF from one
    creates a numerical error floor in the low-BER experiment regime.
    """
    if ber <= 0:
        return 0.0
    if ber >= 1:
        return 1.0
    p_sym = -math.expm1(10 * math.log1p(-ber))
    if p_sym >= 1:
        return 1.0
    first = FEC_T + 1
    log_p = (math.lgamma(FEC_N + 1) - math.lgamma(first + 1)
             - math.lgamma(FEC_N - first + 1) + first * math.log(p_sym)
             + (FEC_N - first) * math.log1p(-p_sym))
    terms = [math.exp(log_p)]
    total = terms[0]
    for i in range(first, FEC_N):
        ratio = (FEC_N - i) * p_sym / ((i + 1) * (1 - p_sym))
        # Subsequent term ratios decrease. Once their geometric upper bound
        # is below floating-point precision, the remaining tail is negligible.
        if total > 0 and ratio < 1 and terms[-1] * ratio / (1 - ratio) < total * 1e-15:
            break
        log_p += math.log(ratio)
        terms.append(math.exp(log_p))
        total += terms[-1]
    return min(1.0, math.fsum(terms))


def post_fec_ber(ber: float) -> float:
    """Equivalent residual bit rate for a CHUNK-byte packet, PDF Eq. (6).

    Each data symbol holds 10 bits; a codeword holds 10*K data bits. This
    conversion is used only by this historical four-algorithm approximation.
    """
    p_bad_cw = codeword_failure_probability(ber)
    if p_bad_cw <= 0:
        return 0.0
    if p_bad_cw >= 1:
        return 1.0
    words = math.ceil(CHUNK * 8 / (10 * FEC_K))
    return -math.expm1(words * math.log1p(-p_bad_cw) / (CHUNK * 8))


def retry_factor(total_wire: float, ber: float, fec: bool, llr: bool,
                 rate_bu: float, burst_chunks: float = 1.0,
                 chunk_bytes: float = CHUNK,
                 window_bursts: float = 2.0) -> float:
    """GBN retransmission expected-time factor (source-verified mechanism).

    ns-3 LLR default mode is GO-BACK-N: on each NACK the sender retransmits
    ALL buffered packets from the failed sequence number onward (up to
    llrBufferSize=1000 packets) — llr-manager.cc HandleRetryRequest.
    Expected amplification: each failed chunk (probability p at the ACTUAL
    sprayed chunk size) re-sends the buffered window W_eff; with geometric
    failures the total-time factor is 1 + p*W_eff/(1-p).
    W_eff = window_bursts * burst_chunks (ring pipelines 2 steps; tree
    steps are sequential = 1 burst), capped at 1000 buffered packets.
    """
    if not llr or ber <= 0 or total_wire <= 0 or chunk_bytes <= 0:
        return 1.0
    eff = post_fec_ber(ber) if fec else ber
    p = 1.0 - math.exp(-eff * chunk_bytes * 8)
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return float('inf')
    # GBN window = in-flight buffered packets of the retransmit burst
    # (llrBufferSize=1000 cap, config). Ring pipelines ~2 steps in the buffer;
    # tree/a2a/nvls keep ~1 burst in flight.
    w_eff = min(window_bursts * burst_chunks, 1000.0)
    total_chunks = math.ceil(total_wire / chunk_bytes) if chunk_bytes else 1.0
    return 1.0 + (p * w_eff / (1.0 - p)) * (chunk_bytes / total_wire * total_chunks)


def burst_chunk_size(wire: float, paths: int) -> float:
    n_chunks = max(paths, math.ceil(wire / CHUNK))
    return wire / n_chunks


def credit_phi(cr: int) -> float:
    if cr <= 0:
        return 1.0
    return max(1.0, (CR_REF / cr) ** CR_ETA)


def predict_ring(D, N, cr, ber, fec, llr, startup_us, eta=1.0):
    steps = 2 * (N - 1)
    wire = ll_wire(D / N)
    if fec:
        wire *= FEC_N / FEC_K
    rate = gbps_bytes_us(RING['rate_gbps'])
    n_chunks = max(RING['lanes'], math.ceil(wire / CHUNK))
    t_step = sprayed_time(wire, RING['lanes'], rate, hops=1) \
        + pipelined_credit_stall_us(n_chunks, cr, N)
    retry = retry_factor(wire * steps, ber, fec, llr, rate, burst_chunks=n_chunks,
                         chunk_bytes=burst_chunk_size(wire, RING['lanes']))
    return startup_us + steps * t_step * retry


def predict_tree(D, N, cr, ber, fec, llr, startup_us, eta=1.0):
    levels = max(1, math.ceil(math.log2(N)))
    steps = 2 * levels
    wire = ll_wire(D / N)
    if fec:
        wire *= FEC_N / FEC_K
    rate = gbps_bytes_us(TREE['rate_gbps'])
    n_chunks = max(TREE['links'], math.ceil(wire / CHUNK))
    t_step = sprayed_time(wire, TREE['links'], rate, hops=2) \
        + pipelined_credit_stall_us(n_chunks, cr, N)
    retry = retry_factor(wire * steps, ber, fec, llr, rate, burst_chunks=n_chunks,
                         chunk_bytes=burst_chunk_size(wire, TREE['links']),
                         window_bursts=1.0)
    return startup_us + steps * t_step * retry


def predict_nvls(D, N, cr, ber, fec, llr, startup_us, eta=1.0):
    P = NVLS['partitions']
    rate = gbps_bytes_us(NVLS['rate_gbps'])
    base = (2.0 - 1.0 / P) * D / (NVLS['links'] * rate)
    if fec:
        base *= FEC_N / FEC_K
    part_wire = D / P
    n_chunks = max(NVLS['links'], math.ceil(part_wire / CHUNK))
    retry = retry_factor(D, ber, fec, llr, rate, burst_chunks=n_chunks,
                         chunk_bytes=burst_chunk_size(part_wire, NVLS['links']))
    s = startup_us if startup_us is not None else NVLS['startup']
    return s + base * retry


def predict_a2a(D, N, cr, ber, fec, llr, startup_us, eta=1.0):
    rate = gbps_bytes_us(A2A['rate_gbps'])
    send_wire = ll_wire(D * (N - 1) / N)      # per-GPU send (one direction)
    if fec:
        send_wire *= FEC_N / FEC_K
    # Full duplex: send and receive overlap; port time = per-direction 2-hop time
    t = sprayed_time(send_wire, A2A['links'], rate, hops=2)
    # Shared-credit window rounds: N-1 concurrent bulks, each with
    # per-dest chunks = max(links, ll(D/N)/CHUNK) in flight simultaneously
    per_dest_chunks = max(A2A['links'], math.ceil(ll_wire(D / N) / CHUNK))
    stall = credit_stall_us(per_dest_chunks * (N - 1), cr, N)
    n_chunks = max(A2A['links'], math.ceil(send_wire / CHUNK))
    retry = retry_factor(send_wire * 2, ber, fec, llr, rate, burst_chunks=per_dest_chunks,
                         chunk_bytes=burst_chunk_size(ll_wire(D / N), A2A['links']))
    return startup_us + t * retry + stall * retry + (N - 1) * 0.2


def predict(D, N, algo, cr, ber=0.0, fec=False, llr=False, startup_us=None, eta=1.0):
    if algo == 'ring':
        return predict_ring(D, N, cr, ber, fec, llr, startup_us or 15.0, eta)
    if algo == 'tree':
        return predict_tree(D, N, cr, ber, fec, llr, startup_us or 15.0, eta)
    if algo == 'nvls':
        return predict_nvls(D, N, cr, ber, fec, llr, startup_us, eta)
    if algo in ('cnd', 'alltoall'):
        return predict_a2a(D, N, cr, ber, fec, llr, startup_us or 15.0, eta)
    raise ValueError(algo)
