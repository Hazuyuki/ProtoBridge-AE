#!/usr/bin/env python3
"""Unit test for the fake mooncake TransferEngine interceptor.

Verifies that transfer_sync_write traces a SEND op with correct byte count
via the emulator's trace_write_collective, WITHOUT booting full SGLang.
"""

from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile

REPO = str(Path(__file__).resolve().parents[3])
EMU_BUILD = os.path.join(REPO, "src/gpu-cluster/cuda_emulator/build")
EMU_PY = os.path.join(REPO, "src/gpu-cluster/cuda_emulator/python")


def main():
    os.environ["LD_PRELOAD"] = os.path.join(EMU_BUILD, "libcuda_emulator.so")
    os.environ["LD_LIBRARY_PATH"] = EMU_BUILD + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["PYTHONPATH"] = EMU_PY + ":" + os.environ.get("PYTHONPATH", "")
    os.environ["SGLANG_NCCL_SO_PATH"] = os.path.join(EMU_BUILD, "libcuda_emulator.so")
    os.environ["CUDA_EMULATOR"] = "1"
    os.environ["SGLANG_EMULATOR_GPU_TRACE"] = "1"
    os.environ["EMU_TP_RANK"] = "0"

    # Clear old traces
    for f in os.listdir("/tmp"):
        if f.startswith("emulator_trace_"):
            os.unlink(os.path.join("/tmp", f))

    # Import and use the fake TransferEngine
    sys.path.insert(0, EMU_PY)
    from mooncake.engine import TransferEngine

    eng = TransferEngine()
    rc = eng.initialize("127.0.0.1", "P2PHANDSHAKE", "rdma", "")
    assert rc == 0, f"initialize failed: {rc}"
    port = eng.get_rpc_port()
    assert port > 0, f"invalid port: {port}"

    # Register memory (stub)
    assert eng.register_memory(0x10000, 1048576) == 0
    assert eng.batch_register_memory([0x10000, 0x20000], [524288, 524288]) == 0

    # Transfer 256KB
    transferred = eng.transfer_sync_write("session1", 0x10000, 0x20000, 262144)
    assert transferred == 262144, f"transfer_sync_write returned {transferred}"

    # Batch transfer 512KB total
    transferred = eng.batch_transfer_sync_write(
        "session1", [0x10000, 0x20000], [0x30000, 0x40000], [131072, 393216]
    )
    assert transferred == 524288, f"batch_transfer returned {transferred}"

    # Read trace file
    trace_files = [f for f in os.listdir("/tmp") if f.startswith("emulator_trace_")]
    assert len(trace_files) >= 1, f"no trace files produced: {trace_files}"

    sends = []
    for tf in trace_files:
        path = os.path.join("/tmp", tf)
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("{\"source\""):
                    continue
                try:
                    op = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if op.get("op_type") == "SEND":
                    sends.append(op)

    print(f"SEND ops traced: {len(sends)}")
    for s in sends:
        print(f"  size={s.get('data_size_bytes')}B dev={s.get('device_id')} "
              f"kernel={s.get('kernel_name')}")

    assert len(sends) == 2, f"expected 2 SEND ops, got {len(sends)}"
    assert sends[0]["data_size_bytes"] == 262144, f"first SEND size: {sends[0]['data_size_bytes']}"
    assert sends[1]["data_size_bytes"] == 524288, f"second SEND size: {sends[1]['data_size_bytes']}"

    print("\n[PASS] mooncake interceptor traces KV transfers correctly")
    print(f"  transfer_sync_write: 262144B traced as SEND")
    print(f"  batch_transfer_sync_write: 524288B traced as SEND")
    return 0


if __name__ == "__main__":
    sys.exit(main())
