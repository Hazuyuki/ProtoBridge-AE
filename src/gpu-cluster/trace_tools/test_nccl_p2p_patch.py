#!/usr/bin/env python3
"""Minimal unit test for the NCCL P2P KV-transfer patch.

Validates that FakeKVSender.send() and FakeKVReceiver.send_metadata() issue
traced ncclSend/ncclRecv calls (intercepted by the LD_PRELOAD mock) with the
correct KV byte counts. Does NOT boot full SGLang — just imports the fake
disaggregation module, installs the patch, and drives one send/recv pair.

Usage:
    EMU_NCCL_P2P_PATCH=1 EMU_BYTES_PER_TOKEN_PER_GPU=16384 \
    LD_PRELOAD=.../libcuda_emulator.so \
    PYTHONPATH=.../cuda_emulator/python:.../trace_tools \
    python3 test_nccl_p2p_patch.py
"""

from pathlib import Path
import json
import os
import sys
import glob
import tempfile


def main():
    # Force the patch to activate
    os.environ.setdefault("EMU_NCCL_P2P_PATCH", "1")
    os.environ.setdefault("EMU_BYTES_PER_TOKEN_PER_GPU", "16384")
    os.environ.setdefault("EMU_POOL_OFFSET", "0")
    os.environ.setdefault("EMU_TP_RANK", "0")
    os.environ.setdefault("EMU_POOL_SIZE", "1")

    # Clear old traces
    for f in glob.glob("/tmp/emulator_trace_*.jsonl"):
        os.remove(f)

    # Import + install patch
    print("[test] importing nccl_p2p_kvpatch...")
    import nccl_p2p_kvpatch
    nccl_p2p_kvpatch.install()
    print("[test] patch installed")

    # Import SGLang's fake disaggregation classes
    from sglang.srt.disaggregation.fake.conn import (
        FakeKVSender, FakeKVReceiver, FakeKVManager,
    )
    from sglang.srt.disaggregation.base.conn import KVArgs, KVPoll
    from sglang.srt.disaggregation.utils import DisaggregationMode

    # Build a minimal KVArgs-like manager
    class FakeMgr:
        class kv_args:
            page_size = 16
            kv_head_num = 1
            total_kv_head_num = 1

    # Create sender (P rank 0)
    sender = FakeKVSender(
        mgr=FakeMgr(),
        bootstrap_addr="127.0.0.1:5555",
        bootstrap_room=1,
        dest_tp_ranks=[0],
        pp_rank=0,
    )
    print(f"[test] sender created, comm={sender._emu_comm}")

    # Simulate 7 pages × 16 tokens/page = 112 tokens
    # bytes = 112 * 16384 = 1835008 bytes (1.75 MB)
    import numpy as np
    page_indices = np.array([0, 1, 2, 3, 4, 5, 6], dtype=np.int32)
    expected_bytes = 7 * 16 * 16384
    print(f"[test] calling sender.send({len(page_indices)} pages), "
          f"expected {expected_bytes} bytes")
    sender.send(page_indices)

    # Create receiver (D rank 0, pool_offset=1)
    os.environ["EMU_POOL_OFFSET"] = "1"
    os.environ["EMU_TP_RANK"] = "0"
    # Re-install with new env (the patch reads env at install time, so we
    # need to re-read the globals — but install() is idempotent. For the
    # test, manually recompute.)
    nccl_p2p_kvpatch._installed = False
    nccl_p2p_kvpatch.install()

    from sglang.srt.disaggregation.fake.conn import FakeKVReceiver as FKR2
    receiver = FKR2(
        mgr=FakeMgr(),
        bootstrap_addr="127.0.0.1:5555",
        bootstrap_room=1,
    )
    receiver.init(0)
    # 112 tokens on receiver side
    kv_indices = list(range(112))
    print(f"[test] calling receiver.send_metadata({len(kv_indices)} tokens), "
          f"expected {len(kv_indices) * 16384} bytes")
    receiver.send_metadata(kv_indices)

    # Flush trace (the mock may buffer)
    import ctypes
    try:
        lib = ctypes.CDLL(os.environ.get(
            "SGLANG_NCCL_SO_PATH",
            str(Path(__file__).resolve().parents[3] / 'src/gpu-cluster/cuda_emulator/build/libcuda_emulator.so'),
        ))
        if hasattr(lib, "trace_flush"):
            lib.trace_flush()
    except Exception as e:
        print(f"[test] trace_flush failed (may be OK): {e}")

    # Read trace files
    files = glob.glob("/tmp/emulator_trace_*.jsonl")
    print(f"[test] found {len(files)} trace files")
    send_ops = []
    recv_ops = []
    for fp in files:
        with open(fp) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("op_type") == "SEND":
                    send_ops.append(obj)
                elif obj.get("op_type") == "RECV":
                    recv_ops.append(obj)

    print(f"\n[test] SEND ops: {len(send_ops)}")
    for o in send_ops:
        print(f"  size={o.get('data_size_bytes')}B device={o.get('device_id')} "
              f"stream={o.get('stream_id')} name={o.get('kernel_name','')[:50]}")
    print(f"[test] RECV ops: {len(recv_ops)}")
    for o in recv_ops:
        print(f"  size={o.get('data_size_bytes')}B device={o.get('device_id')} "
              f"stream={o.get('stream_id')} name={o.get('kernel_name','')[:50]}")

    # Assertions
    ok = True
    if len(send_ops) < 1:
        print("[test] FAIL: no SEND ops traced")
        ok = False
    elif send_ops[0].get("data_size_bytes") != expected_bytes:
        print(f"[test] FAIL: SEND size {send_ops[0].get('data_size_bytes')} "
              f"!= expected {expected_bytes}")
        ok = False
    else:
        print(f"[test] PASS: SEND size matches ({expected_bytes}B)")

    expected_recv = 112 * 16384
    if len(recv_ops) < 1:
        print("[test] FAIL: no RECV ops traced")
        ok = False
    elif recv_ops[0].get("data_size_bytes") != expected_recv:
        print(f"[test] FAIL: RECV size {recv_ops[0].get('data_size_bytes')} "
              f"!= expected {expected_recv}")
        ok = False
    else:
        print(f"[test] PASS: RECV size matches ({expected_recv}B)")

    # Untimed check
    time_fields = {"timestamp", "timestamp_ns", "start", "end", "duration",
                   "elapsed_ms", "start_ns", "end_ns", "duration_ns", "time"}
    for o in send_ops + recv_ops:
        for k in o:
            if k in time_fields:
                print(f"[test] FAIL: time field {k} in op {o}")
                ok = False

    print(f"\n[test] {'ALL PASS' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
