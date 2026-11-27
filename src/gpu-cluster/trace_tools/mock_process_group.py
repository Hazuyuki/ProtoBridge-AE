"""
Mock ProcessGroup backend for PyTorch distributed.

Intercepts all collective operations (allreduce, allgather, reducescatter,
broadcast, send, recv), logs them as structured trace entries, and returns
zero-filled tensors instantly. This enables extracting the LLM inference
communication pattern without real GPU execution.

Usage:
    # In your SGLang/vLLM launch script, replace:
    #   dist.init_process_group(backend="nccl", ...)
    # with:
    #   from trace_tools.mock_process_group import install_mock_backend
    #   install_mock_backend()
    #   dist.init_process_group(backend="mock_nccl", ...)

    # Or standalone:
    python3 trace_tools/trace_capture.py \
        --model meta-llama/Llama-3-8B \
        --tp-size 4 \
        --batch-size 32 \
        --seq-len 2048
"""

import json
import os
import time
import threading
from typing import List, Optional, Dict, Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup, Work, ReduceOp


class TraceEntry:
    """A single collective operation trace entry."""

    def __init__(self, op_type: str, tensor_shape: tuple, tensor_dtype: str,
                 data_size_bytes: int, group_size: int, group_rank: int,
                 layer_name: str = "", phase: str = "", step_index: int = 0,
                 timestamp_ns: int = 0):
        self.op_type = op_type
        self.tensor_shape = list(tensor_shape)
        self.tensor_dtype = tensor_dtype
        self.data_size_bytes = data_size_bytes
        self.group_size = group_size
        self.group_rank = group_rank
        self.layer_name = layer_name
        self.phase = phase
        self.step_index = step_index
        self.timestamp_ns = timestamp_ns

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_type": self.op_type,
            "tensor_shape": self.tensor_shape,
            "tensor_dtype": self.tensor_dtype,
            "data_size_bytes": self.data_size_bytes,
            "group_size": self.group_size,
            "group_rank": self.group_rank,
            "layer_name": self.layer_name,
            "phase": self.phase,
            "step_index": self.step_index,
            "timestamp_ns": self.timestamp_ns,
        }


class MockWork(Work):
    """A Work object that completes instantly."""

    def __init__(self):
        super().__init__()

    def wait(self, timeout=None):
        return True

    def get_future_result(self):
        return torch.futures.Future()


class MockProcessGroup(ProcessGroup):
    """
    Mock ProcessGroup that logs collective operations and returns zeros.

    All collective ops (allreduce, allgather, reducescatter, broadcast)
    are intercepted, logged to a trace file, and return zero-filled tensors
    instantly. This extracts the communication pattern without real execution.
    """

    def __init__(self, store, rank, size, trace_file: str = "trace.json"):
        super().__init__(rank, size)
        self._rank = rank
        self._size = size
        self._trace_file = trace_file
        self._trace_entries: List[TraceEntry] = []
        self._step_index = 0
        self._phase = ""
        self._lock = threading.Lock()
        self._start_time_ns = int(time.time() * 1e9)

    def _record_op(self, op_type: str, tensor: torch.Tensor,
                   layer_name: str = ""):
        """Record a collective operation in the trace."""
        entry = TraceEntry(
            op_type=op_type,
            tensor_shape=tuple(tensor.shape),
            tensor_dtype=str(tensor.dtype),
            data_size_bytes=tensor.numel() * tensor.element_size(),
            group_size=self._size,
            group_rank=self._rank,
            layer_name=layer_name,
            phase=self._phase,
            step_index=self._step_index,
            timestamp_ns=int(time.time() * 1e9) - self._start_time_ns,
        )
        with self._lock:
            self._trace_entries.append(entry)
            self._step_index += 1

    def set_phase(self, phase: str):
        """Set the current phase label (e.g. 'prefill', 'decode')."""
        self._phase = phase

    def set_layer_name(self, name: str):
        """Set the current layer name for next op."""
        self._current_layer = name

    def allreduce(self, tensors: List[torch.Tensor], op=ReduceOp.SUM):
        """Mock allreduce: log and return zeros."""
        for t in tensors:
            self._record_op("ALLREDUCE", t)
            t.fill_(0)
        return MockWork()

    def allgather(self, output_tensors: List[List[torch.Tensor]],
                  input_tensors: List[List[torch.Tensor]]):
        """Mock allgather: log and fill output with zeros."""
        for in_list in input_tensors:
            for t in in_list:
                self._record_op("ALLGATHER", t)
        for out_list in output_tensors:
            for t in out_list:
                t.fill_(0)
        return MockWork()

    def reducescatter(self, output_tensors: List[torch.Tensor],
                      input_tensors: List[torch.Tensor], op=ReduceOp.SUM):
        """Mock reducescatter: log and return zeros."""
        for t in input_tensors:
            self._record_op("REDUCESCATTER", t)
        for t in output_tensors:
            t.fill_(0)
        return MockWork()

    def broadcast(self, tensors: List[torch.Tensor], root_rank: int):
        """Mock broadcast: log and fill zeros."""
        for t in tensors:
            entry = TraceEntry(
                op_type="BROADCAST",
                tensor_shape=tuple(t.shape),
                tensor_dtype=str(t.dtype),
                data_size_bytes=t.numel() * t.element_size(),
                group_size=self._size,
                group_rank=self._rank,
                layer_name=self._current_layer if hasattr(self, '_current_layer') else "",
                phase=self._phase,
                step_index=self._step_index,
                timestamp_ns=int(time.time() * 1e9) - self._start_time_ns,
            )
            with self._lock:
                self._trace_entries.append(entry)
                self._step_index += 1
            t.fill_(0)
        return MockWork()

    def send(self, tensor: torch.Tensor, dst_rank: int, tag: int = 0):
        """Mock send: log and return."""
        self._record_op("SEND", tensor)
        return MockWork()

    def recv(self, tensor: torch.Tensor, src_rank: int, tag: int = 0):
        """Mock recv: log and fill zeros."""
        self._record_op("RECV", tensor)
        tensor.fill_(0)
        return MockWork()

    def barrier(self):
        """Mock barrier: instant completion."""
        return MockWork()

    def save_trace(self):
        """Save collected trace entries to JSON file."""
        with self._lock:
            entries = [e.to_dict() for e in self._trace_entries]
        trace_data = {
            "metadata": {
                "group_size": self._size,
                "group_rank": self._rank,
                "num_ops": len(entries),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "operations": entries,
        }
        with open(self._trace_file, "w") as f:
            json.dump(trace_data, f, indent=2)
        return len(entries)


def _mock_pg_factory(store, rank, size, timeout=None, **kwargs):
    """Factory function for creating MockProcessGroup instances.
    Accepts timeout parameter that torch.distributed passes."""
    trace_file = kwargs.get("trace_file", f"trace_rank{rank}.json")
    return MockProcessGroup(store, rank, size, trace_file=trace_file)


def install_mock_backend(trace_dir: str = "."):
    """
    Register the mock_nccl backend with torch.distributed.

    After calling this, you can use:
        dist.init_process_group(backend="mock_nccl", ...)

    Trace files will be written to trace_dir.
    """
    def factory(store, rank, size, timeout=None, **kwargs):
        trace_file = os.path.join(trace_dir, f"trace_rank{rank}.json")
        return MockProcessGroup(store, rank, size, trace_file=trace_file)

    # Register under the name "mock_nccl" with extended_api=False
    dist.Backend.register_backend("mock_nccl", factory, extended_api=False,
                                   devices=["cpu", "cuda"])
    return factory