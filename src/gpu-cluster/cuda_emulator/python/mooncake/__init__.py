"""Fake mooncake package for LD_PRELOAD CUDA emulator.

SGLang's mooncake PD-split backend imports `mooncake.engine.TransferEngine`
to transfer KV cache over RDMA. This stub provides the same API surface but
traces each transfer via the emulator's trace_writer instead of doing real
RDMA. Enables `--disaggregation-transfer-backend mooncake` on CPU-only boxes.

Only the methods called by SGLang's MooncakeTransferEngine wrapper and
MooncakeKVManager are implemented. See:
  sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py
  sglang/srt/disaggregation/mooncake/conn.py
"""
