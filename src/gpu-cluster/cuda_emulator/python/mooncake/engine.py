"""Fake TransferEngine for the LD_PRELOAD CUDA emulator.

Stubs the Mooncake TransferEngine API. Each transfer_sync_write call is
traced as a SEND op in the emulator trace file via the mock's ncclSend
interceptor (which calls trace_write_collective internally), so KV-cache
transfers appear in the untimed trace and flow through to ns-3 as P2P phases.

API matches mooncake-transfer-engine >= 0.3.4.post2 (batch_transfer_sync_write).
"""

from pathlib import Path
import ctypes
import logging
import os

logger = logging.getLogger(__name__)

_EMU_SO_PATH = os.environ.get(
    "SGLANG_NCCL_SO_PATH",
    str(Path(__file__).resolve().parents[5] / 'src/gpu-cluster/cuda_emulator/build/libcuda_emulator.so'),
)

NCCL_BFLOAT16 = 9

_lib = None
_comm = None


def _ensure_lib():
    global _lib
    if _lib is not None:
        return _lib
    try:
        _lib = ctypes.CDLL(_EMU_SO_PATH)
        _lib.ncclCommInitRank.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        _lib.ncclCommInitRank.restype = ctypes.c_int
        _lib.ncclSend.argtypes = [
            ctypes.c_void_p,  # sendbuff
            ctypes.c_size_t,  # count
            ctypes.c_int,     # datatype
            ctypes.c_int,     # peer
            ctypes.c_void_p,  # comm
            ctypes.c_void_p,  # stream
        ]
        _lib.ncclSend.restype = ctypes.c_int
        logger.info("[EMU-MOONCAKE] loaded mock nccl from %s", _EMU_SO_PATH)
    except Exception as e:
        logger.warning("[EMU-MOONCAKE] failed to load trace lib: %s", e)
        _lib = False
    return _lib


def _local_rank():
    for var in ("EMU_TP_RANK", "RANK", "LOCAL_RANK"):
        val = os.environ.get(var)
        if val:
            try:
                return int(val)
            except ValueError:
                pass
    return 0


def _pool_offset():
    return int(os.environ.get("EMU_POOL_OFFSET", "0"))


def _pool_size():
    return int(os.environ.get("EMU_POOL_SIZE", "1"))


def _ensure_comm():
    """Init a fake nccl comm for tracing. Global rank = pool_offset + local_rank."""
    global _comm
    if _comm is not None:
        return _comm
    lib = _ensure_lib()
    if not lib:
        return None
    global_rank = _pool_offset() + _local_rank()
    nranks = _pool_offset() + _pool_size()
    comm = ctypes.c_void_p()
    rc = lib.ncclCommInitRank(ctypes.byref(comm), nranks, None, global_rank)
    if rc != 0 or not comm:
        logger.warning("[EMU-MOONCAKE] ncclCommInitRank failed rc=%s", rc)
        return None
    _comm = comm
    return _comm


def _dest_rank():
    """Peer in the other pool. P rank i -> D rank N_P+i; D rank i -> P rank i."""
    if _pool_offset() == 0:
        return _pool_size() + _local_rank()
    return _local_rank()


def _trace_send(total_bytes):
    """Trace a mooncake KV transfer as a SEND op via ncclSend.

    NCCL count = elements (not bytes); bf16 = 2 bytes/elem, so count = bytes//2.
    The mock's ncclSend writes op_type "SEND" with data_size_bytes = count*2.
    """
    lib = _ensure_lib()
    comm = _ensure_comm()
    if not lib or not comm or total_bytes <= 0:
        return
    count = total_bytes // 2  # bf16
    buf = ctypes.c_void_p(0x3000)
    peer = _dest_rank()
    rc = lib.ncclSend(buf, count, NCCL_BFLOAT16, peer, comm, None)
    logger.debug("[EMU-MOONCAKE] traced SEND %d bytes (count=%d peer=%d) rc=%d",
                 total_bytes, count, peer, rc)


class TransferEngine:
    """Stub of mooncake.engine.TransferEngine."""

    def __init__(self):
        self._rpc_port = 20000 + (os.getpid() % 10000)
        self._initialized = False
        logger.info("[EMU-MOONCAKE] TransferEngine() created (fake)")

    def initialize(self, hostname, protocol, transport, device_name):
        self._initialized = True
        logger.info("[EMU-MOONCAKE] initialize(host=%s, proto=%s, transport=%s, dev=%s) -> 0",
                    hostname, protocol, transport, device_name)
        return 0

    def get_rpc_port(self):
        return self._rpc_port

    def get_engine(self):
        return self

    def register_memory(self, ptr, length):
        return 0

    def unregister_memory(self, ptr):
        return 0

    def batch_register_memory(self, ptrs, lengths):
        return 0

    def batch_unregister_memory(self, ptrs):
        return 0

    def transfer_sync_write(self, session_id, buffer, peer_buffer_address, length):
        _trace_send(length)
        return length

    def batch_transfer_sync_write(self, session_id, buffers, peer_buffer_addresses, lengths):
        total = sum(lengths) if lengths else 0
        _trace_send(total)
        return total
