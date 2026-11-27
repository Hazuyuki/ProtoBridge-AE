"""Mooncake KV-transfer patch: bypass real network, trace bytes locally.

SGLang's Mooncake backend does real TCP/ZMQ/bootstrap-server operations that
fail under the LD_PRELOAD CUDA driver emulator (no real network between P/D
pool processes that share a single mocked GPU). This patch replaces the
network-bound methods on MooncakeKVManager / MooncakeKVReceiver /
CommonKVReceiver with trace-only counterparts so that:

  - MooncakeKVSender.send() → MooncakeKVManager.add_transfer_request() traces
    the KV bytes as an ncclSend op (intercepted by the mock .so) and
    immediately marks the room KVPoll.Success.
  - MooncakeKVReceiver skips get_session_id() / _register_kv_args() (no ZMQ)
    and CommonKVReceiver.init() skips the bootstrap table lookup, marking the
    room KVPoll.WaitingForInput then KVPoll.Success.
  - Both sender.poll() and receiver.poll() then observe Success and the
    PD-split flow completes end-to-end, producing an untimed trace.

Byte formula (matches nccl_p2p_kvpatch.py):
    bytes_per_token_per_gpu =
        2 * num_layers * kv_heads_per_gpu * head_dim * dtype_size
"""

from pathlib import Path
import ctypes
import logging
import os

logger = logging.getLogger(__name__)

NCCL_BFLOAT16 = 9

_EMU_SO_PATH = os.environ.get(
    "SGLANG_NCCL_SO_PATH",
    str(Path(__file__).resolve().parents[3] / 'src/gpu-cluster/cuda_emulator/build/libcuda_emulator.so'),
)

_lib = None
_installed = False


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
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        _lib.ncclSend.restype = ctypes.c_int
        logger.info("[EMU-MOONCAKE] loaded mock nccl from %s", _EMU_SO_PATH)
    except Exception as e:
        logger.warning("[EMU-MOONCAKE] failed to load mock nccl: %s", e)
        _lib = False
    return _lib


def _init_fake_comm(global_rank, nranks=2):
    lib = _ensure_lib()
    if not lib:
        return None
    comm = ctypes.c_void_p()
    rc = lib.ncclCommInitRank(ctypes.byref(comm), nranks, None, global_rank)
    if rc != 0 or not comm:
        logger.warning("[EMU-MOONCAKE] ncclCommInitRank failed rc=%s", rc)
        return None
    return comm


def _parse_bytes_per_token():
    val = os.environ.get("EMU_BYTES_PER_TOKEN_PER_GPU")
    if val:
        try:
            return int(val)
        except ValueError:
            pass
    return 2 * 32 * 1 * 128 * 2  # Llama-3.1-8B TP=8 default


def _pool_offset():
    return int(os.environ.get("EMU_POOL_OFFSET", "0"))


def _tp_rank():
    return int(os.environ.get("EMU_TP_RANK", os.environ.get("RANK", "0")))


def _pool_size():
    return int(os.environ.get("EMU_POOL_SIZE", os.environ.get("TP_SIZE", "1")))


def _global_rank():
    return _pool_offset() + _tp_rank()


def _dest_rank():
    if _pool_offset() == 0:
        return _pool_size() + _tp_rank()
    return _tp_rank()


def install():
    """Monkey-patch Mooncake KV classes to bypass network and trace locally."""
    global _installed
    if _installed:
        return
    try:
        from sglang.srt.disaggregation.mooncake.conn import (
            MooncakeKVManager,
            MooncakeKVReceiver,
        )
        from sglang.srt.disaggregation.common.conn import CommonKVReceiver
        from sglang.srt.disaggregation.base.conn import KVPoll
    except ImportError as e:
        import sys
        sys.stderr.write(f"[EMU-MOONCAKE] sglang mooncake import failed: {e}\n")
        logger.warning("[EMU-MOONCAKE] sglang mooncake not available: %s", e)
        return

    import sys as _sys
    _sys.stderr.write("[EMU-MOONCAKE] install() applying patches\n")

    bytes_per_token = _parse_bytes_per_token()
    pool_offset = _pool_offset()
    global_rank = _global_rank()
    dest_rank = _dest_rank()
    nranks = pool_offset + _pool_size()

    logger.info(
        "[EMU-MOONCAKE] install: bytes_per_token=%d pool_offset=%d "
        "global_rank=%d dest_rank=%d nranks=%d",
        bytes_per_token, pool_offset, global_rank, dest_rank, nranks,
    )

    # ---- Patch MooncakeKVManager ----
    # get_session_id: original does real network. Return a dummy string.
    def patched_get_session_id(self):
        return "emu_session_0"

    # add_transfer_request: original spawns network transfer threads.
    # Trace the KV bytes via ncclSend and mark the room Success.
    comm_holder = {"comm": _init_fake_comm(global_rank, nranks)}

    def patched_add_transfer_request(
        self, bootstrap_room, kv_indices, index_slice, is_last_chunk,
        aux_index=None, state_indices=None,
    ):
        import sys as _sys
        _sys.stderr.write(f"[EMU-MOONCAKE] add_transfer_request: room={bootstrap_room} pages={len(kv_indices) if kv_indices is not None else 0} last={is_last_chunk}\n")
        try:
            num_pages = len(kv_indices) if kv_indices is not None else 0
            # page_size: prefer kv_args, fall back to 1
            page_size = 1
            if getattr(self, "kv_args", None) and self.kv_args.page_size:
                try:
                    page_size = int(self.kv_args.page_size)
                except (TypeError, ValueError):
                    pass
            num_tokens = num_pages * page_size
            total_bytes = num_tokens * bytes_per_token
            if total_bytes > 0 and comm_holder["comm"]:
                buf = ctypes.c_void_p(0x1000)
                count = total_bytes // 2  # bf16
                _lib.ncclSend(
                    buf, count, NCCL_BFLOAT16,
                    dest_rank, comm_holder["comm"], None,
                )
                logger.debug(
                    "[EMU-MOONCAKE] sender: room=%s pages=%d tokens=%d "
                    "bytes=%d dest=%d",
                    bootstrap_room, num_pages, num_tokens, total_bytes, dest_rank,
                )
        except Exception as e:
            logger.warning("[EMU-MOONCAKE] add_transfer_request trace failed: %s", e)
        # Mark the room as Success so sender.poll() completes.
        self.update_status(bootstrap_room, KVPoll.Success)

    # init_engine / register_buffer_to_engine: touch the real TransferEngine
    # (RDMA). No-op them — we trace bytes directly in add_transfer_request.
    def patched_init_engine(self):
        self.engine = None

    def patched_register_buffer_to_engine(self):
        return None

    # start_decode_thread: spawns decode_thread + heartbeat_checker that
    # segfault under the emulator (triton driver call). No-op it. We set
    # D's room status to Success directly in patched send_metadata instead.
    # start_prefill_thread is LEFT RUNNING — P's bootstrap_thread (ZMQ) is
    # pure Python and is how P learns D has registered, so P can prefill.
    def patched_start_decode_thread(self):
        return None

    MooncakeKVManager.get_session_id = patched_get_session_id
    MooncakeKVManager.add_transfer_request = patched_add_transfer_request
    MooncakeKVManager.init_engine = patched_init_engine
    MooncakeKVManager.register_buffer_to_engine = patched_register_buffer_to_engine
    MooncakeKVManager.start_decode_thread = patched_start_decode_thread
    logger.info("[EMU-MOONCAKE] patched MooncakeKVManager.get_session_id + "
                "add_transfer_request + init_engine/register_buffer/"
                "start_decode_thread (no-op)")

    # ---- Patch MooncakeKVReceiver.send_metadata → trace ncclRecv, set Success ----
    # Original send_metadata does ZMQ send_multipart to P's bootstrap server
    # (works under emulator). But after send_metadata, D's decode_thread would
    # normally receive the KV transfer completion signal — since we no-op'd
    # start_decode_thread, we set D's room status to Success here after tracing
    # the matching ncclRecv.
    recv_comm_holder = {"comm": _init_fake_comm(global_rank, nranks)}
    orig_send_metadata = MooncakeKVReceiver.send_metadata

    def patched_receiver_send_metadata(self, kv_indices, aux_index=None,
                                       state_indices=None):
        import sys as _sys
        _sys.stderr.write(f"[EMU-MOONCAKE] send_metadata called: room={self.bootstrap_room} pages={len(kv_indices) if kv_indices is not None else 0}\n")
        # First, call the original send_metadata to perform the ZMQ exchange
        # with P's bootstrap_thread (pure Python, works under emulator).
        try:
            orig_send_metadata(self, kv_indices, aux_index, state_indices)
            _sys.stderr.write(f"[EMU-MOONCAKE] original send_metadata ok: room={self.bootstrap_room}\n")
        except Exception as e:
            _sys.stderr.write(f"[EMU-MOONCAKE] original send_metadata failed: {e}\n")
            logger.warning("[EMU-MOONCAKE] original send_metadata failed: %s", e)
        # Trace the matching ncclRecv and mark Success (replaces decode_thread).
        try:
            num_pages = len(kv_indices) if kv_indices is not None else 0
            page_size = 1
            if getattr(self.kv_mgr, "kv_args", None) and self.kv_mgr.kv_args.page_size:
                try:
                    page_size = int(self.kv_mgr.kv_args.page_size)
                except (TypeError, ValueError):
                    pass
            num_tokens = num_pages * page_size
            total_bytes = num_tokens * bytes_per_token
            if total_bytes > 0 and recv_comm_holder["comm"]:
                buf = ctypes.c_void_p(0x2000)
                count = total_bytes // 2  # bf16
                _lib.ncclRecv(
                    buf, count, NCCL_BFLOAT16,
                    dest_rank, recv_comm_holder["comm"], None,
                )
                logger.debug(
                    "[EMU-MOONCAKE] receiver: room=%s pages=%d tokens=%d "
                    "bytes=%d src=%d",
                    self.bootstrap_room, num_pages, num_tokens, total_bytes, dest_rank,
                )
        except Exception as e:
            logger.warning("[EMU-MOONCAKE] send_metadata trace failed: %s", e)
        self.init_time = None  # disable WaitingForInput timeout
        self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Success)

    MooncakeKVReceiver.send_metadata = patched_receiver_send_metadata
    logger.info("[EMU-MOONCAKE] patched MooncakeKVReceiver.send_metadata -> "
                "wrap+trace ncclRecv+set Success")

    # ---- Patch _commit_transfer_to_req → skip metadata buffer check ----
    # Original checks output_bootstrap_room[0] against expected room, but the
    # metadata buffer is populated by decode_thread (which we no-op'd). Under
    # the emulator, skip the check so poll()==Success commits immediately.
    try:
        import sglang.srt.disaggregation.decode as sgl_decode_mod

        def patched_commit(self, decode_req):
            import sys as _sys
            _sys.stderr.write(f"[EMU-MOONCAKE] _commit_transfer_to_req: room={decode_req.req.bootstrap_room} (skipping metadata check)\n")
            try:
                decode_req.transferred = True
            except Exception:
                pass
            return True  # should_remove = True → proceed to decode

        sgl_decode_mod.DecodeTransferQueue._commit_transfer_to_req = patched_commit
        logger.info("[EMU-MOONCAKE] patched _commit_transfer_to_req -> skip metadata check")
    except (ImportError, AttributeError) as e:
        logger.warning("[EMU-MOONCAKE] could not patch _commit_transfer_to_req: %s", e)

    # ---- Patch process_prebuilt → handle empty output_ids under emulator ----
    # Under the emulator, CUDA kernels don't run so req.output_ids stays empty.
    # process_prebuilt does `req.output_ids[-1]` which crashes with IndexError.
    # Patch to append a dummy token (0) when empty — trace values don't matter.
    try:
        import sglang.srt.disaggregation.decode_schedule_batch_mixin as _mixin_mod
        _orig_process = _mixin_mod.ScheduleBatchDisaggregationDecodeMixin.process_prebuilt

        def patched_process_prebuilt(self, server_args, future_map):
            for _req in self.reqs:
                if not _req.output_ids:
                    _req.output_ids = [0]
            return _orig_process(self, server_args, future_map)

        _mixin_mod.ScheduleBatchDisaggregationDecodeMixin.process_prebuilt = patched_process_prebuilt
        logger.info("[EMU-MOONCAKE] patched process_prebuilt -> handle empty output_ids")
    except (ImportError, AttributeError) as e:
        logger.warning("[EMU-MOONCAKE] could not patch process_prebuilt: %s", e)

    _installed = True
    logger.info("[EMU-MOONCAKE] Mooncake KV classes patched for local tracing")
