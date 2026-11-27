"""NCCL P2P KV-transfer patch for SGLang's FakeKVSender/FakeKVReceiver.

SGLang has no native NCCL PD-split transport (backends: mooncake/nixl/ascend/
fake/mori). This patch makes the `fake` backend issue real ncclSend/ncclRecv
calls — intercepted by the LD_PRELOAD mock — so KV-cache transfer appears in
the untimed trace as SEND/RECV ops with real byte counts.

Byte formula (per the sglang-derived PD-split memory entry):
    bytes_per_token_per_gpu =
        2 * num_layers * kv_heads_per_gpu * head_dim * dtype_size

The launch wrapper pre-computes this from the model's config.json and passes
it via EMU_BYTES_PER_TOKEN_PER_GPU. page_size comes from KVArgs.

Each FakeKVSender/FakeKVReceiver instance inits its own fake nccl comm via
ncclCommInitRank. P ranks use global rank 0..N_P-1; D ranks use
N_P..N_P+N_D-1 (set via EMU_POOL_OFFSET). The mock's ncclSend/ncclRecv
dereference the comm to read cudaDev/rank for the trace entry.
"""

from pathlib import Path
import ctypes
import json
import logging
import os
import sys

logger = logging.getLogger(__name__)

# NCCL datatype enum (from nccl.h)
NCCL_FLOAT = 0
NCCL_BFLOAT16 = 9

# Load our mock .so (already LD_PRELOADed, but we need the symbol table)
_EMU_SO_PATH = os.environ.get(
    "SGLANG_NCCL_SO_PATH",
    str(Path(__file__).resolve().parents[3] / 'src/gpu-cluster/cuda_emulator/build/libcuda_emulator.so'),
)

_lib = None
_comm_counter = 0  # each instance gets a unique global rank


def _ensure_lib():
    global _lib
    if _lib is not None:
        return _lib
    try:
        _lib = ctypes.CDLL(_EMU_SO_PATH)
        _lib.ncclCommInitRank.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),  # comm*
            ctypes.c_int,                      # nranks
            ctypes.c_void_p,                   # cliqueId
            ctypes.c_int,                      # rank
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
        _lib.ncclRecv.argtypes = [
            ctypes.c_void_p,  # recvbuff
            ctypes.c_size_t,  # count
            ctypes.c_int,     # datatype
            ctypes.c_int,     # peer
            ctypes.c_void_p,  # comm
            ctypes.c_void_p,  # stream
        ]
        _lib.ncclRecv.restype = ctypes.c_int
        logger.info("[EMU-P2P] loaded mock nccl from %s", _EMU_SO_PATH)
    except Exception as e:
        logger.warning("[EMU-P2P] failed to load mock nccl: %s", e)
        _lib = False
    return _lib


def _init_fake_comm(global_rank, nranks=2):
    """Init a fake nccl comm. The mock allocates a fake_nccl_comm_t with
    cudaDev = rank % 8 and rank = global_rank."""
    lib = _ensure_lib()
    if not lib:
        return None
    comm = ctypes.c_void_p()
    rc = lib.ncclCommInitRank(ctypes.byref(comm), nranks, None, global_rank)
    if rc != 0 or not comm:
        logger.warning("[EMU-P2P] ncclCommInitRank failed rc=%s", rc)
        return None
    return comm


def _parse_bytes_per_token():
    """Read EMU_BYTES_PER_TOKEN_PER_GPU env var (set by launch wrapper from
    model config.json). Falls back to Llama-3.1-8B TP=8 default."""
    val = os.environ.get("EMU_BYTES_PER_TOKEN_PER_GPU")
    if val:
        try:
            return int(val)
        except ValueError:
            pass
    # Llama-3.1-8B TP=8: 2 * 32 layers * 1 kv_head/gpu * 128 head_dim * 2 (bf16)
    return 2 * 32 * 1 * 128 * 2


def _pool_offset():
    """P pool ranks start at 0; D pool ranks start at N_P (set by wrapper)."""
    return int(os.environ.get("EMU_POOL_OFFSET", "0"))


def _tp_rank():
    """Local TP rank of this process."""
    return int(os.environ.get("EMU_TP_RANK", os.environ.get("RANK", "0")))


def _pool_size():
    """Number of ranks in this pool (P or D)."""
    return int(os.environ.get("EMU_POOL_SIZE", os.environ.get("TP_SIZE", "1")))


def _global_rank():
    """Global rank across both pools: P ranks 0..N_P-1, D ranks N_P..N_P+N_D-1."""
    return _pool_offset() + _tp_rank()


def _dest_rank():
    """Peer rank in the other pool. P rank i → D rank N_P+i; D rank i → P rank i."""
    if _pool_offset() == 0:
        # This is P pool; dest is in D pool
        return _pool_size() + _tp_rank()
    else:
        # This is D pool; dest is in P pool
        return _tp_rank()


# Module-level state, set by install()
_installed = False


def install():
    """Monkey-patch FakeKVSender and FakeKVReceiver to issue traced ncclSend/
    ncclRecv. Idempotent."""
    global _installed
    if _installed:
        return
    try:
        from sglang.srt.disaggregation.fake.conn import (
            FakeKVSender,
            FakeKVReceiver,
        )
    except ImportError:
        logger.warning("[EMU-P2P] sglang.srt.disaggregation.fake not available")
        return

    bytes_per_token = _parse_bytes_per_token()
    pool_offset = _pool_offset()
    global_rank = _global_rank()
    dest_rank = _dest_rank()
    nranks = pool_offset + _pool_size()  # P + D total (assumes D pool same size; conservative)

    logger.info(
        "[EMU-P2P] install: bytes_per_token=%d pool_offset=%d global_rank=%d dest_rank=%d",
        bytes_per_token, pool_offset, global_rank, dest_rank,
    )

    # ---- Patch FakeKVSender ----
    orig_sender_init = FakeKVSender.__init__

    def patched_sender_init(self, mgr, bootstrap_addr, bootstrap_room,
                            dest_tp_ranks, pp_rank):
        orig_sender_init(self, mgr, bootstrap_addr, bootstrap_room,
                         dest_tp_ranks, pp_rank)
        # Try to read page_size from manager's kv_args
        page_size = 1
        try:
            if hasattr(mgr, "kv_args") and mgr.kv_args and mgr.kv_args.page_size:
                page_size = int(mgr.kv_args.page_size)
        except Exception:
            pass
        self._emu_page_size = page_size
        self._emu_bytes_per_token = bytes_per_token
        self._emu_comm = _init_fake_comm(global_rank, nranks)
        self._emu_dest_rank = dest_rank
        logger.debug(
            "[EMU-P2P] sender init: page_size=%d bytes/token=%d dest=%d",
            page_size, bytes_per_token, dest_rank,
        )

    def patched_sender_send(self, kv_indices, state_indices=None):
        # Original fake behavior
        self.has_sent = True
        # Traced ncclSend. NCCL count = number of elements (not bytes); the
        # mock multiplies count * datatype_size to get bytes.
        if self._emu_comm:
            num_pages = len(kv_indices) if kv_indices is not None else 0
            num_tokens = num_pages * self._emu_page_size
            total_bytes = num_tokens * self._emu_bytes_per_token
            if total_bytes > 0:
                buf = ctypes.c_void_p(0x1000)  # dummy buffer
                count = total_bytes // 2  # bf16 = 2 bytes/elem
                rc = _lib.ncclSend(
                    buf, count, NCCL_BFLOAT16,
                    self._emu_dest_rank, self._emu_comm, None,
                )
                logger.debug(
                    "[EMU-P2P] sender send: pages=%d tokens=%d bytes=%d dest=%d rc=%d",
                    num_pages, num_tokens, total_bytes,
                    self._emu_dest_rank, rc,
                )

    FakeKVSender.__init__ = patched_sender_init
    FakeKVSender.send = patched_sender_send

    # ---- Patch FakeKVReceiver ----
    orig_recv_init = FakeKVReceiver.__init__

    def patched_receiver_init(self, mgr, bootstrap_addr, bootstrap_room=None):
        orig_recv_init(self, mgr, bootstrap_addr, bootstrap_room)
        page_size = 1
        try:
            if hasattr(mgr, "kv_args") and mgr.kv_args and mgr.kv_args.page_size:
                page_size = int(mgr.kv_args.page_size)
        except Exception:
            pass
        self._emu_page_size = page_size
        self._emu_bytes_per_token = bytes_per_token
        self._emu_comm = _init_fake_comm(global_rank, nranks)
        self._emu_src_rank = dest_rank  # peer in the other pool
        logger.debug(
            "[EMU-P2P] receiver init: page_size=%d bytes/token=%d src=%d",
            page_size, bytes_per_token, dest_rank,
        )

    def patched_receiver_send_metadata(self, kv_indices, aux_index=None,
                                       state_indices=None):
        # Original fake behavior
        self.has_sent_metadata = True
        # Traced ncclRecv (matches the sender's ncclSend). count = elements.
        if self._emu_comm and kv_indices is not None:
            num_tokens = len(kv_indices)
            total_bytes = num_tokens * self._emu_bytes_per_token
            if total_bytes > 0:
                buf = ctypes.c_void_p(0x2000)  # dummy buffer
                count = total_bytes // 2  # bf16 = 2 bytes/elem
                rc = _lib.ncclRecv(
                    buf, count, NCCL_BFLOAT16,
                    self._emu_src_rank, self._emu_comm, None,
                )
                logger.debug(
                    "[EMU-P2P] receiver send_metadata: tokens=%d bytes=%d src=%d rc=%d",
                    num_tokens, total_bytes, self._emu_src_rank, rc,
                )

    FakeKVReceiver.__init__ = patched_receiver_init
    FakeKVReceiver.send_metadata = patched_receiver_send_metadata

    # ---- Patch get_kv_class to provide a bootstrap server for FAKE backend ----
    # SGLang's FAKE backend omits BOOTSTRAP_SERVER from its class map, so
    # disagg_service.py gets None and crashes. Reuse CommonKVBootstrapServer
    # (pure-Python aiohttp TCP server, no GPU/RDMA deps). Patch the function
    # in both utils and disagg_service modules, AND wrap start_disagg_service
    # to handle the None case directly.
    try:
        from sglang.srt.disaggregation.utils import (
            get_kv_class as orig_get_kv_class,
            KVClassType, TransferBackend,
        )
        from sglang.srt.disaggregation.common.conn import CommonKVBootstrapServer

        def patched_get_kv_class(transfer_backend, class_type):
            if (transfer_backend == TransferBackend.FAKE
                    and class_type == KVClassType.BOOTSTRAP_SERVER):
                return CommonKVBootstrapServer
            return orig_get_kv_class(transfer_backend, class_type)

        import sglang.srt.disaggregation.utils as disagg_utils
        disagg_utils.get_kv_class = patched_get_kv_class
        # disagg_service.py imports get_kv_class BY NAME, so patch its bound
        # reference too. This is the actual call site that crashes.
        import sglang.srt.managers.disagg_service as disagg_svc
        disagg_svc.get_kv_class = patched_get_kv_class
        logger.info("[EMU-P2P] patched get_kv_class in utils + disagg_service")

        # Patch start_disagg_service directly to use our class when backend
        # is FAKE. This is the most robust path since disagg_service may have
        # already bound get_kv_class at import time.
        import sglang.srt.managers.disagg_service as disagg_svc
        orig_start = disagg_svc.start_disagg_service

        def patched_start_disagg(server_args):
            if (server_args.disaggregation_mode == "prefill"
                    and server_args.disaggregation_transfer_backend == "fake"):
                bs = CommonKVBootstrapServer(
                    host=server_args.host,
                    port=server_args.disaggregation_bootstrap_port,
                )
                logger.info("[EMU-P2P] injected CommonKVBootstrapServer for "
                            "FAKE prefill backend")
                return bs
            return orig_start(server_args)

        disagg_svc.start_disagg_service = patched_start_disagg
        # tokenizer_manager and multi_tokenizer_mixin import start_disagg_service
        # by name — patch those bound references too.
        for mod_name in ("sglang.srt.managers.tokenizer_manager",
                         "sglang.srt.managers.multi_tokenizer_mixin"):
            try:
                mod = __import__(mod_name, fromlist=["start_disagg_service"])
                if hasattr(mod, "start_disagg_service"):
                    mod.start_disagg_service = patched_start_disagg
                    logger.info("[EMU-P2P] patched %s.start_disagg_service", mod_name)
            except ImportError:
                pass
        logger.info("[EMU-P2P] patched get_kv_class + start_disagg_service: "
                    "FAKE backend now has bootstrap server")
    except (ImportError, AttributeError) as e:
        logger.warning("[EMU-P2P] could not patch get_kv_class: %s", e)

    _installed = True
    logger.info("[EMU-P2P] FakeKVSender/Receiver patched for NCCL P2P tracing")


# Auto-install when sglang.srt.disaggregation.fake is imported, if enabled.
if os.environ.get("EMU_NCCL_P2P_PATCH") == "1":
    try:
        import sglang.srt.disaggregation.fake.conn as _fake_conn  # noqa: F401
        install()
    except ImportError:
        # Defer to sitecustomize hook, which re-runs after sglang imports
        pass
