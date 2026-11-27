"""
CUDA Emulator Python Patcher.

Patches torch.cuda and SGLang to work without real GPU.
LD_PRELOAD handles C-level CUDA/NCCL calls.
This module patches the Python-level initialization and configuration.
"""

from pathlib import Path
import os
import sys
import types

_EMU_SO = os.environ.get("CUDA_EMULATOR_SO",
    str(Path(__file__).resolve().parents[4] / 'src/gpu-cluster/cuda_emulator/build/libcuda_emulator.so'))
_EMU_ENABLED = os.environ.get("CUDA_EMULATOR", "") == "1" or \
               os.environ.get("SGLANG_EMULATOR_GPU_TRACE", "") == "1"
_TRACE_ENABLED = os.environ.get("SGLANG_EMULATOR_GPU_TRACE", "") == "1"

# Ensure accessible memory allocations
if _EMU_ENABLED and not os.environ.get("CUDA_EMULATOR_ACCESSIBLE_ALLOC"):
    os.environ["CUDA_EMULATOR_ACCESSIBLE_ALLOC"] = "1"

# Set env vars that prevent real CUDA/NCCL issues
if _EMU_ENABLED:
    os.environ.setdefault("CUDA_EMULATOR_DEVICE_COUNT", "8")
    os.environ.setdefault("NCCL_DEBUG", "INFO")
    os.environ.setdefault("NCCL_SOCKET_IFNAME", "^docker0,lo")
    os.environ.setdefault("FLASH_ATTENTION_FORCE_BUILD", "FALSE")


# ----------------------------------------------------------------
# Fake device properties (matches A800-SXM4-80GB)
# ----------------------------------------------------------------

_FakeDeviceProperties = type('FakeDeviceProperties', (), {
    'name': 'NVIDIA A800-SXM4-80GB',
    'major': 8, 'minor': 0,
    'total_memory': 85899345920,
    'multi_processor_count': 108,
    'is_integrated': False,
    'is_multi_gpu_board': True,
    'multi_gpu_board_group_id': 0,
    'warp_size': 32,
    'max_threads_per_multi_processor': 2048,
    'max_threads_per_block': 1024,
    'max_block_dim_x': 1024, 'max_block_dim_y': 1024, 'max_block_dim_z': 64,
    'max_grid_dim_x': 2147483647, 'max_grid_dim_y': 65535, 'max_grid_dim_z': 65535,
    'max_register_per_block': 65536,
    'max_register_per_multiprocessor': 65536,
    'total_constant_memory': 65536,
    'shared_memory_per_block': 49152,
    'shared_memory_per_block_optin': 167936,
    'shared_memory_per_multiprocessor': 167936,
    'memory_clock_rate': 1592000,
    'memory_bus_width': 512,
    'l2_cache_size': 40960,
    'clock_rate': 1410000,
    'concurrent_kernels': True,
    'pci_bus_id': '00000000:00',
    'pci_device_id': 0,
    'pci_domain_id': 0,
    'compute_capability': (8, 0),
    'compute_mode': 0,
})


def fake_get_device_properties(device=None):
    return _FakeDeviceProperties()


# ----------------------------------------------------------------
# Torch patches
# ----------------------------------------------------------------

def patch_torch_cuda():
    """Patch torch.cuda to work without real GPU."""
    import torch
    import torch.cuda

    # 1. Let torch._C._cuda_init run for real. With LD_PRELOAD the dlopen of
    # libcuda.so.1 resolves to our emulator, and _cuda_init populates the
    # C++ c10::cuda::DeviceManager device count (needed by ProcessGroupNCCL:
    # "only supported with GPUs, no GPUs found!" otherwise). Do NOT stub it.
    try:
        torch._C._cuda_init()
        print("[EMU] torch._C._cuda_init() ok — C++ device count populated")
    except Exception as e:
        print(f"[EMU] torch._C._cuda_init() failed (continuing): {e}")

    # 2. Mark CUDA as initialized so _lazy_init() doesn't retry
    torch.cuda._initialized = True

    # 3. Patch device properties and name
    torch.cuda._get_device_properties = fake_get_device_properties
    torch.cuda.get_device_properties = fake_get_device_properties
    torch.cuda.get_device_name = lambda device=None: 'NVIDIA A800-SXM4-80GB'

    # 4. Patch device count (C++ path returns 8 via fake cudaGetDeviceCount;
    # this Python override keeps the Python-level count consistent)
    n = int(os.environ.get("CUDA_EMULATOR_DEVICE_COUNT", "8"))
    torch.cuda.device_count = lambda: n

    # 4b. Patch is_available — torch._C._cuda_getDeviceCount() goes through a
    # C++ path that errors on the fake driver ("invalid argument"), so bypass
    # it. SGLang checks is_available() to pick GPU vs CPU mode.
    torch.cuda.is_available = lambda: True

    # 5. current_device / set_device: let them call the real C path so the
    # emulator's g_current_device tracks per-rank device (kernel device_id
    # tagging). Only synchronize is stubbed (real sync would block on the
    # fake driver).
    torch.cuda.synchronize = lambda device=None: None

    # 6. Patch memory functions
    torch.cuda.memory_allocated = lambda device=None: 0
    torch.cuda.memory_reserved = lambda device=None: 0
    torch.cuda.max_memory_allocated = lambda device=None: 0
    torch.cuda.memory_stats = lambda device=None: {}

    # 7. Patch _lazy_init to skip real init
    torch.cuda._lazy_init = lambda: None

    print("[EMU] torch.cuda patched")


def patch_torch_cpu_fallback():
    """Patch torch ops that produce metadata tensors to fall back to CPU.

    Under the emulator, CUDA kernels are intercepted and traced but not
    executed, so any op that computes on GPU produces zero/garbage. SGLang's
    control flow depends on metadata tensors (indptr, lengths, indices) having
    correct values. Patch these ops to compute on CPU and move the result
    back to the original device. Only small INTEGER metadata ops are patched —
    float tensors (weights/activations) stay on GPU so their device attribute
    is correct for flashinfer/sgl_kernel DLPack checks.
    """
    import torch

    _CPU_FALLBACK_THRESHOLD = 100000

    def _should_fallback(t):
        if not (hasattr(t, 'is_cuda') and t.is_cuda and t.numel() <= _CPU_FALLBACK_THRESHOLD):
            return False
        # Only fall back integer tensors (metadata: seq_lens, indptr, indices)
        return not t.is_floating_point()

    # cumsum — fall back ALL small CUDA tensors (integer AND float) to CPU.
    # cumsum produces a NEW tensor (no in-place device mismatch risk), and
    # SGLang uses float cumsum for position metadata that must be correct.
    orig_cumsum = torch.cumsum
    def patched_cumsum(input, dim, *, dtype=None, out=None):
        if hasattr(input, 'is_cuda') and input.is_cuda and input.numel() <= _CPU_FALLBACK_THRESHOLD:
            r = orig_cumsum(input.cpu(), dim, dtype=dtype)
            return r.to(input.device)
        if out is not None:
            return orig_cumsum(input, dim, dtype=dtype, out=out)
        return orig_cumsum(input, dim, dtype=dtype)
    torch.cumsum = patched_cumsum

    # argmax — fall back ALL small CUDA tensors to CPU. SGLang's sampler uses
    # torch.argmax(logits, -1) for greedy decoding. Under the emulator the CUDA
    # kernel doesn't run, producing garbage token IDs that crash the detokenizer
    # (out-of-vocab overflow). CPU fallback returns a valid index. Use a larger
    # threshold than _CPU_FALLBACK_THRESHOLD because logits have vocab_size
    # elements (128K for Llama-3.1-8B), which exceeds the 100K default.
    orig_argmax = torch.argmax
    _ARGMAX_FALLBACK_THRESHOLD = 2_000_000
    def patched_argmax(input, dim=None, keepdim=False):
        if hasattr(input, 'is_cuda') and input.is_cuda and input.numel() <= _ARGMAX_FALLBACK_THRESHOLD:
            r = orig_argmax(input.cpu(), dim, keepdim=keepdim)
            return r.to(input.device)
        return orig_argmax(input, dim, keepdim=keepdim)
    torch.argmax = patched_argmax

    # Constructors (arange/zeros/ones/full) — only fall back for small tensors.
    # Large tensors (KV cache, weight buffers) use cuMemsetD8 (now implemented)
    # or cudaMemcpy, so they work correctly on GPU without fallback.
    def _patch_constructor(name, orig_fn):
        def patched(*args, **kwargs):
            device = kwargs.get('device', None)
            if device is not None and str(device).startswith('cuda'):
                # Estimate numel from args (size tuple or int)
                size_arg = args[0] if args else kwargs.get('size', None)
                if isinstance(size_arg, int):
                    n = size_arg
                elif isinstance(size_arg, (tuple, list)):
                    n = 1
                    for s in size_arg:
                        n *= s
                else:
                    n = 0
                if n <= _CPU_FALLBACK_THRESHOLD:
                    kwargs['device'] = 'cpu'
                    r = orig_fn(*args, **kwargs)
                    return r.to(device)
            return orig_fn(*args, **kwargs)
        return patched

    torch.arange = _patch_constructor('arange', torch.arange)
    torch.zeros = _patch_constructor('zeros', torch.zeros)
    torch.ones = _patch_constructor('ones', torch.ones)
    torch.full = _patch_constructor('full', torch.full)

    print("[EMU] torch metadata ops (cumsum/arange/zeros/ones/full) fall back to CPU for small integer tensors")

    # Patch element-wise arithmetic on small CUDA INTEGER tensors to compute on CPU.
    # Under the emulator, CUDA kernels don't run, so GPU arithmetic produces 0.
    # SGLang computes metadata (seq_lens - prefix_lens, etc.) on GPU; these must
    # be correct for control flow. Only fall back for integer tensors (metadata),
    # NOT float tensors (model weights/activations) — those must stay on GPU so
    # their device attribute is correct for flashinfer/sgl_kernel DLPack checks.

    def _binary_op_fallback(op_name, orig_op):
        def wrapper(a, b, *args, **kwargs):
            a_cuda = _should_fallback(a)
            b_cuda = isinstance(b, torch.Tensor) and _should_fallback(b)
            if a_cuda or b_cuda:
                a_cpu = a.cpu() if isinstance(a, torch.Tensor) and a.is_cuda else a
                b_cpu = b.cpu() if isinstance(b, torch.Tensor) and b.is_cuda else b
                r = orig_op(a_cpu, b_cpu, *args, **kwargs)
                dev = a.device if isinstance(a, torch.Tensor) else b.device
                if isinstance(r, torch.Tensor):
                    return r.to(dev)
                return r
            return orig_op(a, b, *args, **kwargs)
        return wrapper

    orig_cat = torch.cat
    def patched_cat(tensors, dim=0, **kwargs):
        if any(_should_fallback(t) for t in tensors):
            cpu_tensors = [t.cpu() if isinstance(t, torch.Tensor) and t.is_cuda else t
                           for t in tensors]
            r = orig_cat(cpu_tensors, dim=dim, **kwargs)
            dev = next((t.device for t in tensors
                       if isinstance(t, torch.Tensor) and t.is_cuda), None)
            if dev is not None:
                return r.to(dev)
            return r
        return orig_cat(tensors, dim=dim, **kwargs)
    torch.cat = patched_cat

    orig_sum = torch.sum
    def patched_sum(input, *args, **kwargs):
        if _should_fallback(input):
            r = orig_sum(input.cpu(), *args, **kwargs)
            if isinstance(r, torch.Tensor) and input.is_cuda:
                return r.to(input.device)
            return r
        return orig_sum(input, *args, **kwargs)
    torch.sum = patched_sum

    # Patch Tensor arithmetic methods
    for method_name in ['__sub__', '__rsub__', '__add__', '__radd__',
                        '__mul__', '__rmul__', '__truediv__', '__rtruediv__',
                        '__floordiv__', '__rfloordiv__', '__mod__', '__rmod__',
                        '__lt__', '__le__', '__gt__', '__ge__', '__eq__', '__ne__']:
        orig_method = getattr(torch.Tensor, method_name, None)
        if orig_method is None:
            continue
        setattr(torch.Tensor, method_name,
                _binary_op_fallback(method_name, orig_method))

    # Patch __setitem__ for small integer CUDA tensors. Slice/item assignment
    # on a CUDA tensor dispatches a CUDA kernel (aten::index_put_) that doesn't
    # run under the emulator, so the write is silently lost. Fall back to CPU:
    # copy the tensor to CPU, perform the assignment, copy back via copy_()
    # which uses cudaMemcpy (intercepted and working).
    orig_setitem = torch.Tensor.__setitem__
    def patched_setitem(self, key, value):
        if _should_fallback(self):
            cpu_self = self.cpu()
            cpu_val = value.cpu() if isinstance(value, torch.Tensor) and value.is_cuda else value
            cpu_self[key] = cpu_val
            self.copy_(cpu_self)
            return
        # Self is CPU but value may be a CUDA tensor or Python int with garbage
        # (cuBLAS/sampler kernels don't run under the emulator). Move to CPU
        # and cast to self's dtype. If the value overflows (e.g., garbage int64
        # → int32), clamp to the dtype range — actual values don't matter for
        # tracing.
        if isinstance(value, torch.Tensor) and value.is_cuda:
            if getattr(self, "is_cuda", False):
                # self is a CUDA mock (e.g. the per-layer KV cache in MLA
                # decode). Align value to self's device/dtype and let
                # orig_setitem dispatch index_put_ (stubbed under the emulator
                # → write lost, which is fine: the dummy attention path never
                # reads real KV content). Avoids a whole-tensor CPU round-trip
                # on a multi-hundred-MB cache slice.
                try:
                    val = value.to(self.dtype) if value.dtype != self.dtype else value
                    return orig_setitem(self, key, val.to(self.device))
                except Exception:
                    pass  # fall through to CPU detour below
            cpu_val = value.cpu()
            if cpu_val.dtype != self.dtype:
                try:
                    cpu_val = cpu_val.to(self.dtype)
                except (RuntimeError, OverflowError):
                    if self.dtype in (torch.int32, torch.int64, torch.int16, torch.int8):
                        info = torch.iinfo(self.dtype)
                        cpu_val = cpu_val.to(torch.int64).clamp_(info.min, info.max).to(self.dtype)
                    else:
                        cpu_val = cpu_val.to(self.dtype)
            return orig_setitem(self, key, cpu_val)
        # Python int value that may overflow self's int dtype.
        if isinstance(value, int) and self.dtype in (torch.int32, torch.int64, torch.int16, torch.int8):
            info = torch.iinfo(self.dtype)
            if value < info.min or value > info.max:
                value = max(info.min, min(info.max, value))
        return orig_setitem(self, key, value)
    torch.Tensor.__setitem__ = patched_setitem

    # Also patch index_put_ (used by some codepaths instead of __setitem__)
    orig_index_put = torch.Tensor.index_put_
    def patched_index_put(self, indices, values, accumulate=False):
        if _should_fallback(self):
            cpu_self = self.cpu()
            cpu_indices = [i.cpu() if isinstance(i, torch.Tensor) and i.is_cuda else i
                           for i in indices]
            cpu_values = values.cpu() if isinstance(values, torch.Tensor) and values.is_cuda else values
            cpu_self.index_put_(cpu_indices, cpu_values, accumulate=accumulate)
            self.copy_(cpu_self)
            return self
        return orig_index_put(self, indices, values, accumulate=accumulate)
    torch.Tensor.index_put_ = patched_index_put

    print("[EMU] torch arithmetic + setitem ops on small CUDA tensors fall back to CPU")


def patch_torch_compile():
    """Disable torch.compile — run in eager mode."""
    import torch

    def fake_compile(fn=None, **kwargs):
        if fn is not None:
            return fn
        return lambda f: f

    torch.compile = fake_compile

    try:
        import torch._dynamo
        original_disable = torch._dynamo.disable

        def fake_disable(fn=None, recursive=True, **kwargs):
            if fn is not None:
                return fn
            return lambda f: f

        torch._dynamo.disable = fake_disable
        torch._dynamo.config.suppress_errors = True
    except Exception:
        pass

    print("[EMU] torch.compile disabled (eager mode)")


def patch_torch_distributed():
    """Patch torch.distributed so the nccl backend loads the emulator's fake
    libnccl.so.2 (C-level intercept), NOT a Python mock.

    Collectives must be captured at the driver level by intercept_nccl.c so
    the trace stays untimed and in emulator_ldpreload format. The Python
    MockProcessGroup writes timestamp_ns in a different format and is kept
    only as an opt-in fallback via CUDA_EMULATOR_NCCL_PYMOCK=1.
    """
    try:
        import torch.distributed as dist
        dist.is_nccl_available = lambda: True

        if os.environ.get("CUDA_EMULATOR_NCCL_PYMOCK") == "1":
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'trace_tools'))
            try:
                from mock_process_group import install_mock_backend
                install_mock_backend()
                original_init = dist.init_process_group
                def patched_init(backend=None, **kwargs):
                    if backend == "nccl":
                        backend = "mock_nccl"
                        print("[EMU] Replacing nccl backend with mock_nccl")
                    return original_init(backend=backend, **kwargs)
                dist.init_process_group = patched_init
                print("[EMU] mock_nccl backend registered (pymock fallback)")
            except ImportError:
                print("[EMU] mock_process_group not available, skipping pymock")
        else:
            print("[EMU] nccl backend -> C-level intercept_nccl (untimed)")

    except Exception as e:
        print(f"[EMU] torch.distributed patch failed: {e}")
    print("[EMU] torch.distributed patched")


# ----------------------------------------------------------------
# SGLang patches
# ----------------------------------------------------------------

def patch_sglang():
    """Patch SGLang to run in GPU mode with emulator."""
    try:
        import sglang
    except ImportError:
        print("[EMU] SGLang not installed, skipping")
        return

    try:
        import sglang.srt.utils as srt_utils
        srt_utils.is_cuda_alike = lambda: True
        print("[EMU] patched is_cuda_alike -> True")
    except (ImportError, AttributeError):
        pass

    # --load-format dummy: SGLang's initialize_dummy_weights() fills every
    # parameter via param.uniform_(..., generator=<cuda generator>), which
    # dispatches a CUDA philox RNG kernel. Under the emulator that kernel
    # launch hits a stub and raises SIGFPE (Floating point exception),
    # killing the worker. Weight VALUES are irrelevant here — the emulator
    # never executes real compute (matmuls are traced + no-oped), so only
    # tensor SHAPES matter, and those are already fixed by _initialize_model
    # from config.json before this fill runs. No-op the fill so dummy-load
    # boots without touching the RNG path. Parameters keep their mock-cuda
    # storage (PROT_NONE mmap, no real RAM) and correct shapes.
    try:
        import sglang.srt.model_loader.weight_utils as wu
        _dummy_noop = lambda model, *a, **k: None
        if hasattr(wu, "initialize_dummy_weights"):
            wu.initialize_dummy_weights = _dummy_noop
            print("[EMU] patched weight_utils.initialize_dummy_weights -> no-op")
        # loader.py does `from ...weight_utils import initialize_dummy_weights`
        # which binds its own module-level reference at import time; patching
        # weight_utils alone is not enough. Overwrite the loader's bound name too.
        import sglang.srt.model_loader.loader as wloader
        if hasattr(wloader, "initialize_dummy_weights"):
            wloader.initialize_dummy_weights = _dummy_noop
            print("[EMU] patched loader.initialize_dummy_weights -> no-op (dummy load skips RNG fill)")
    except (ImportError, AttributeError):
        pass

    try:
        from sglang.srt.layers.radix_attention import _DEVICE_TO_DISTRIBUTED_BACKEND
        _DEVICE_TO_DISTRIBUTED_BACKEND['cuda'] = 'nccl'
        print("[EMU] patched _DEVICE_TO_DISTRIBUTED_BACKEND[cuda] = nccl")
    except (ImportError, AttributeError):
        pass

    try:
        from sglang.srt.model_executor.model_runner import GroupCoordinator
        original_init = GroupCoordinator.__init__
        def patched_init(self, *args, **kwargs):
            kwargs['custom_allreduce'] = False
            kwargs['enable_torch_symm_mem'] = False
            kwargs['enable_pymscclpp'] = False
            original_init(self, *args, **kwargs)
        GroupCoordinator.__init__ = patched_init
        print("[EMU] patched GroupCoordinator")
    except (ImportError, AttributeError):
        pass

    try:
        from sglang.srt.layers.quantization.utils import MultiPlatformOp
        MultiPlatformOp._is_cuda = lambda self: False
        print("[EMU] patched MultiPlatformOp._is_cuda -> False")
    except (ImportError, AttributeError):
        pass

    # PD-split: SGLang forbids `fake` transfer backend for prefill server
    # (asserts it's warmup-only). Under the emulator we patch FakeKVSender/
    # FakeKVReceiver to issue real traced ncclSend/ncclRecv, so `fake` IS a
    # real transport for tracing purposes. Bypass the assertion.
    try:
        from sglang.srt.server_args import ServerArgs
        orig_handle_pd = ServerArgs._handle_pd_disaggregation
        def patched_handle_pd(self):
            if os.environ.get("EMU_NCCL_P2P_PATCH") == "1":
                # Temporarily pretend backend isn't 'fake' for the assertion,
                # then restore. The fake backend still gets used at runtime.
                orig_backend = self.disaggregation_transfer_backend
                if orig_backend == "fake":
                    self.disaggregation_transfer_backend = "mooncake"
                    try:
                        orig_handle_pd(self)
                    finally:
                        self.disaggregation_transfer_backend = orig_backend
                    return
            orig_handle_pd(self)
        ServerArgs._handle_pd_disaggregation = patched_handle_pd
        print("[EMU] patched ServerArgs._handle_pd_disaggregation (fake allowed for prefill)")
    except (ImportError, AttributeError) as e:
        print(f"[EMU] could not patch _handle_pd_disaggregation: {e}")

    # FakeKVManager doesn't store kv_args, but SGLang's prefill event loop
    # accesses kv_manager.kv_args.kv_item_lens. Patch __init__ to save it.
    try:
        from sglang.srt.disaggregation.fake.conn import FakeKVManager
        orig_fkm_init = FakeKVManager.__init__
        def patched_fkm_init(self, args, *a, **kw):
            orig_fkm_init(self, args, *a, **kw)
            self.kv_args = args
        FakeKVManager.__init__ = patched_fkm_init
        print("[EMU] patched FakeKVManager.__init__ to store kv_args")
    except (ImportError, AttributeError) as e:
        print(f"[EMU] could not patch FakeKVManager: {e}")

    # Under the emulator, requests may go directly to D's HTTP endpoint without
    # PD-split router assignment, so bootstrap_host/port/room can be None.
    # This fallback assigns all three in handle_generate_request so P and D
    # agree on the room. For the Mooncake backend, the launch script should
    # dual-dispatch to both P and D with a shared client-generated room
    # (replicating sglang_router's generate_room_id); this patch is a no-op
    # when the client already provides bootstrap_room. For the fake backend,
    # there is no router and D does both prefill+decode, so this patch is the
    # primary room assignment path.
    #   - bootstrap_host = 127.0.0.1 (bootstrap server runs locally)
    #   - bootstrap_port = server_args.disaggregation_bootstrap_port
    #   - bootstrap_room = process-local counter (unique per request)
    try:
        import sglang.srt.disaggregation.decode as sgl_dec
        from sglang.srt.utils.network import NetworkAddress
        def patched_bootstrap_addr(req):
            host = req.bootstrap_host or "127.0.0.1"
            port = req.bootstrap_port or 0
            return NetworkAddress(host, port).to_host_port_str()
        sgl_dec._bootstrap_addr = patched_bootstrap_addr
        print("[EMU] patched decode._bootstrap_addr to handle None host")
    except (ImportError, AttributeError) as e:
        print(f"[EMU] could not patch _bootstrap_addr: {e}")

    try:
        import sglang.srt.managers.scheduler as sgl_sched
        from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST
        orig_handle_gen = sgl_sched.Scheduler.handle_generate_request
        _emu_room_counter = [1000]
        def patched_handle_gen(self, recv_req, *a, **kw):
            if getattr(recv_req, 'bootstrap_room', None) is None:
                _emu_room_counter[0] += 1
                recv_req.bootstrap_room = _emu_room_counter[0]
                # For fake backend, use FAKE_BOOTSTRAP_HOST so _is_fake_transfer
                # returns True and the fake codepath is used (avoids accessing
                # prefill_info_table which FakeKVManager doesn't have).
                # For Mooncake, use 127.0.0.1 + the real bootstrap port.
                backend = getattr(self.server_args,
                                  'disaggregation_transfer_backend', 'fake')
                if backend == 'fake':
                    recv_req.bootstrap_host = FAKE_BOOTSTRAP_HOST
                    recv_req.bootstrap_port = 0
                else:
                    recv_req.bootstrap_host = "127.0.0.1"
                    recv_req.bootstrap_port = getattr(
                        self.server_args,
                        'disaggregation_bootstrap_port', 5555)
            return orig_handle_gen(self, recv_req, *a, **kw)
        sgl_sched.Scheduler.handle_generate_request = patched_handle_gen
        print("[EMU] patched Scheduler.handle_generate_request to assign bootstrap_room/host/port")
    except (ImportError, AttributeError) as e:
        print(f"[EMU] could not patch handle_generate_request: {e}")

    # Patch flashinfer/sgl_kernel C++ ops that check DLPack device type.
    # Under the emulator, CUDA tensors' DLPack device_type is kDLCPU (not
    # kDLCUDA), so flashinfer's compiled extensions abort. Replace with pure
    # PyTorch implementations that work on CPU (actual output doesn't matter
    # for tracing — we just need SGLang to not crash and continue launching
    # kernels that get traced at the driver level).
    try:
        import torch
        import torch.nn.functional as F

        # RMSNorm: variance = mean(x^2); x_normed = x * rsqrt(var + eps) * weight
        def _py_rmsnorm(input, weight, eps, out=None, enable_pdl=False):
            cpu_input = input.cpu() if input.is_cuda else input
            cpu_weight = weight.cpu() if weight.is_cuda else weight
            variance = cpu_input.float().pow(2).mean(-1, keepdim=True)
            x_normed = cpu_input.float() * torch.rsqrt(variance + eps)
            result = (x_normed * cpu_weight.float()).to(cpu_input.dtype)
            if out is not None:
                out.copy_(result)
                return out
            return result.to(input.device) if input.is_cuda else result

        def _py_fused_add_rmsnorm(input, residual, weight, eps, enable_pdl=False):
            cpu_input = input.cpu() if input.is_cuda else input
            cpu_res = residual.cpu() if residual.is_cuda else residual
            cpu_weight = weight.cpu() if weight.is_cuda else weight
            x = cpu_input.float() + cpu_res.float()
            variance = x.pow(2).mean(-1, keepdim=True)
            x_normed = x * torch.rsqrt(variance + eps)
            result = (x_normed * cpu_weight.float()).to(cpu_input.dtype)
            input.copy_(result.to(input.device)) if input.is_cuda else input.copy_(result)
            residual.copy_(x.to(residual.dtype).to(residual.device)) if residual.is_cuda else residual.copy_(x.to(residual.dtype))

        # Patch sgl_kernel.elementwise rmsnorm
        try:
            import sgl_kernel.elementwise as sgl_elem
            if hasattr(sgl_elem, 'rmsnorm'):
                sgl_elem.rmsnorm = _py_rmsnorm
                print("[EMU] patched sgl_kernel.elementwise.rmsnorm -> pure PyTorch")
            if hasattr(sgl_elem, 'fused_add_rmsnorm'):
                sgl_elem.fused_add_rmsnorm = _py_fused_add_rmsnorm
                print("[EMU] patched sgl_kernel.elementwise.fused_add_rmsnorm -> pure PyTorch")
        except ImportError:
            pass

        # Patch flashinfer.norm directly
        try:
            import flashinfer.norm as fi_norm
            if hasattr(fi_norm, 'rmsnorm'):
                fi_norm.rmsnorm = _py_rmsnorm
                print("[EMU] patched flashinfer.norm.rmsnorm -> pure PyTorch")
            if hasattr(fi_norm, 'fused_add_rmsnorm'):
                fi_norm.fused_add_rmsnorm = _py_fused_add_rmsnorm
                print("[EMU] patched flashinfer.norm.fused_add_rmsnorm -> pure PyTorch")
        except ImportError:
            pass

        # Patch fused_inplace_qknorm (Qwen3 / GLM MoE apply per-head RMSNorm to
        # q and k). sglang.jit_kernel.norm.fused_inplace_qknorm dispatches a
        # compiled tvm_ffi kernel (qknorm.cuh) that rejects mock tensors
        # (DLPack device=cpu). Replace with pure-PyTorch in-place RMSNorm along
        # head_dim. Values don't matter for tracing (attention is dummy), but
        # the in-place write must land so downstream shape-dependent ops see
        # the right sizes.
        def _py_fused_inplace_qknorm(q: torch.Tensor, k: torch.Tensor,
                                     q_weight: torch.Tensor, k_weight: torch.Tensor,
                                     eps: float = 1e-6, *, head_dim: int = 0) -> None:
            hd = head_dim or q.size(-1)
            for t, w in ((q, q_weight), (k, k_weight)):
                ct = t.cpu() if t.is_cuda else t
                cw = w.cpu() if w.is_cuda else w
                var = ct[..., :hd].float().pow(2).mean(-1, keepdim=True)
                normed = ct[..., :hd].float() * torch.rsqrt(var + eps) * cw.float()
                ct[..., :hd].copy_(normed.to(ct.dtype))
                if t.is_cuda:
                    t.copy_(ct.to(t.dtype))
            return

        try:
            import sglang.jit_kernel.norm as sgl_norm
            if hasattr(sgl_norm, 'fused_inplace_qknorm'):
                sgl_norm.fused_inplace_qknorm = _py_fused_inplace_qknorm
                print("[EMU] patched sglang.jit_kernel.norm.fused_inplace_qknorm -> pure PyTorch")
        except (ImportError, AttributeError):
            pass

        # Patch SiLUAndMul (activation): out = silu(x[..., :half]) * x[..., half:]
        def _py_silu_and_mul(x, out=None):
            cpu_x = x.cpu() if x.is_cuda else x
            half = cpu_x.shape[-1] // 2
            result = F.silu(cpu_x[..., :half]) * cpu_x[..., half:]
            if out is not None:
                out.copy_(result)
                return out
            return result.to(x.device) if x.is_cuda else result

        try:
            import sgl_kernel.elementwise as sgl_elem
            if hasattr(sgl_elem, 'silu_and_mul'):
                sgl_elem.silu_and_mul = _py_silu_and_mul
                print("[EMU] patched sgl_kernel.elementwise.silu_and_mul -> pure PyTorch")
        except ImportError:
            pass

        try:
            import flashinfer.activation as fi_act
            if hasattr(fi_act, 'silu_and_mul'):
                fi_act.silu_and_mul = _py_silu_and_mul
                print("[EMU] patched flashinfer.activation.silu_and_mul -> pure PyTorch")
        except ImportError:
            pass

        # Patch RoPE — sglang.jit_kernel.rope uses a tvm_ffi C++ module that
        # requires real CUDA tensors. Replace with a pure PyTorch implementation.
        def _py_apply_rope_inplace(q, k, cos_sin_cache, positions, *,
                                    is_neox, rope_dim=0):
            rope_dim = rope_dim or cos_sin_cache.size(-1)
            # Move all tensors to CPU for compute, then back to original device
            q_dev = q.device
            k_dev = k.device
            qc = q.detach().cpu().float()
            kc = k.detach().cpu().float()
            cs = cos_sin_cache.detach().cpu().float()
            pos = positions.detach().cpu().long()
            # Clamp positions to valid range — under the emulator, positions may
            # hold garbage from CUDA kernels that didn't run. Actual values
            # don't matter for tracing (RoPE output is discarded by dummy attn).
            pos = pos.clamp(0, cs.shape[0] - 1)

            half = rope_dim // 2
            # cos_sin_cache: [max_pos, rope_dim] — first half is cos, second is sin
            cos_full = cs.index_select(0, pos)  # [num_tokens, rope_dim]
            cos = cos_full[..., :half]
            sin = cos_full[..., half:]
            # q/k shape: [num_tokens, num_heads, rope_dim] — need cos/sin to
            # broadcast across the num_heads axis.
            if q.dim() == 3:
                cos = cos.unsqueeze(1)  # [num_tokens, 1, half]
                sin = sin.unsqueeze(1)

            # q shape: [num_tokens, num_qo_heads, rope_dim] (or [num_tokens, rope_dim])
            # Apply rotary embedding to the first rope_dim columns
            def rotate(x):
                if is_neox:
                    x1 = x[..., :half]
                    x2 = x[..., half:rope_dim]
                    out1 = x1 * cos - x2 * sin
                    out2 = x1 * sin + x2 * cos
                    return torch.cat([out1, out2], dim=-1)
                else:
                    # GPT-J interleaved: pairs (2i, 2i+1)
                    x1 = x[..., 0:rope_dim:2]
                    x2 = x[..., 1:rope_dim:2]
                    out1 = x1 * cos - x2 * sin
                    out2 = x1 * sin + x2 * cos
                    out = torch.empty_like(x[..., :rope_dim])
                    out[..., 0::2] = out1
                    out[..., 1::2] = out2
                    return out

            q_rot = rotate(qc)
            k_rot = rotate(kc)
            # Copy rotated portion back, preserve any remaining columns (if head_dim > rope_dim)
            if qc.shape[-1] > rope_dim:
                q_out = torch.cat([q_rot.to(qc.dtype), qc[..., rope_dim:]], dim=-1)
            else:
                q_out = q_rot.to(qc.dtype)
            if kc.shape[-1] > rope_dim:
                k_out = torch.cat([k_rot.to(kc.dtype), kc[..., rope_dim:]], dim=-1)
            else:
                k_out = k_rot.to(kc.dtype)

            q.copy_(q_out.to(dtype=q.dtype, device=q_dev))
            k.copy_(k_out.to(dtype=k.dtype, device=k_dev))

        def _py_apply_rope_with_cos_sin_cache_inplace(q, k, cos_sin_cache, positions, *,
                                                       is_neox, rope_dim=0,
                                                       fused_args=None):
            # Ignore fused_args (KV cache store) — not needed for tracing
            _py_apply_rope_inplace(q, k, cos_sin_cache, positions,
                                    is_neox=is_neox, rope_dim=rope_dim)

        try:
            import sglang.jit_kernel.rope as sgl_rope
            sgl_rope.apply_rope_inplace = _py_apply_rope_inplace
            sgl_rope.apply_rope_with_cos_sin_cache_inplace = _py_apply_rope_with_cos_sin_cache_inplace
            print("[EMU] patched sglang.jit_kernel.rope.apply_rope_inplace -> pure PyTorch")
        except ImportError:
            pass

        # base.py imports apply_rope_with_cos_sin_cache_inplace by name, so patch
        # its local reference too.
        try:
            import sglang.srt.layers.rotary_embedding.base as sgl_rope_base
            sgl_rope_base.apply_rope_with_cos_sin_cache_inplace = _py_apply_rope_with_cos_sin_cache_inplace
            print("[EMU] patched rotary_embedding.base.apply_rope_with_cos_sin_cache_inplace -> pure PyTorch")
        except ImportError:
            pass

        # Patch flashinfer attention wrappers — the ragged prefill wrapper calls
        # a CUDA kernel that requires qo_indptr (computed via cumsum + slice
        # assignment, which doesn't work under the emulator since CUDA in-place
        # writes are no-ops). Return a zero tensor of the right shape instead;
        # we only need the forward pass to complete for tracing, not correct
        # attention outputs.
        def _make_dummy_attn_forward(orig_forward):
            def dummy_forward(self, q, *args, **kwargs):
                # q: [num_tokens, num_qo_heads, head_dim]. For MLA the ragged
                # prefill passes q with head_dim = qk_head_dim (rope+nope, e.g.
                # 192 for DeepSeek-V3) but the attention output must carry
                # v_head_dim channels (e.g. 128) — returning zeros_like(q)
                # makes the downstream `o.view(-1, tp_q_head_num*v_head_dim)`
                # fail with a non-divisible size. v is the 3rd positional arg
                # (after k); use its last dim as v_head_dim when available.
                # Fall back to zeros_like(q) for non-MLA models where q's
                # head_dim already equals v_head_dim.
                try:
                    v = kwargs.get("v")
                    if v is None and len(args) >= 2:
                        v = args[1]  # args[0]=k, args[1]=v
                    if isinstance(v, torch.Tensor) and v.dim() >= 1:
                        v_head_dim = v.shape[-1]
                        return torch.zeros(q.shape[0], q.shape[1], v_head_dim,
                                           dtype=q.dtype, device=q.device)
                except Exception:
                    pass
                return torch.zeros_like(q)
            return dummy_forward

        # begin_forward/plan validates kv_indptr and other metadata tensors
        # which hold garbage under the emulator (CUDA kernels don't run).
        # Since forward/run returns dummy output, begin_forward can be a no-op.
        def _make_noop(method_name):
            def noop(self, *args, **kwargs):
                return None
            return noop

        try:
            import flashinfer.prefill as fi_prefill
            if hasattr(fi_prefill, 'BatchPrefillWithRaggedKVCacheWrapper'):
                cls = fi_prefill.BatchPrefillWithRaggedKVCacheWrapper
                cls.forward = _make_dummy_attn_forward(cls.forward)
                cls.run = _make_dummy_attn_forward(getattr(cls, 'run', None))
                for m in ('begin_forward', 'plan', 'end_forward'):
                    if hasattr(cls, m):
                        setattr(cls, m, _make_noop(m))
                print("[EMU] patched flashinfer BatchPrefillWithRaggedKVCacheWrapper.forward/run/begin_forward -> dummy")
        except (ImportError, AttributeError) as e:
            print(f"[EMU] could not patch flashinfer ragged prefill: {e}")

        try:
            import flashinfer.prefill as fi_prefill
            if hasattr(fi_prefill, 'BatchPrefillWithPagedKVCacheWrapper'):
                cls = fi_prefill.BatchPrefillWithPagedKVCacheWrapper
                cls.forward = _make_dummy_attn_forward(cls.forward)
                cls.run = _make_dummy_attn_forward(getattr(cls, 'run', None))
                for m in ('begin_forward', 'plan', 'end_forward'):
                    if hasattr(cls, m):
                        setattr(cls, m, _make_noop(m))
                print("[EMU] patched flashinfer BatchPrefillWithPagedKVCacheWrapper.forward/run/begin_forward -> dummy")
        except (ImportError, AttributeError) as e:
            print(f"[EMU] could not patch flashinfer paged prefill: {e}")

        try:
            import flashinfer.decode as fi_decode
            if hasattr(fi_decode, 'BatchDecodeWithPagedKVCacheWrapper'):
                cls = fi_decode.BatchDecodeWithPagedKVCacheWrapper
                cls.forward = _make_dummy_attn_forward(cls.forward)
                cls.run = _make_dummy_attn_forward(getattr(cls, 'run', None))
                for m in ('begin_forward', 'plan', 'end_forward'):
                    if hasattr(cls, m):
                        setattr(cls, m, _make_noop(m))
                print("[EMU] patched flashinfer BatchDecodeWithPagedKVCacheWrapper.forward/run/begin_forward -> dummy")
        except (ImportError, AttributeError) as e:
            print(f"[EMU] could not patch flashinfer decode: {e}")

        # Patch the MLA-specific paged wrapper. SGLang's flashinfer MLA backend
        # uses BatchMLAPagedAttentionWrapper (not the standard paged wrapper
        # above) for prefill/decode/verify. Its run() drives the compiled
        # batch_mla_run.cu kernel which needs a real GPU. The caller pre-
        # allocates `out` ([num_tokens, num_qo_heads, v_head_dim]); return it
        # zeroed. plan/begin_forward are no-ops (metadata is unused by dummy).
        def _make_mla_run_dummy():
            def run_dummy(self, q_nope, q_pe, ckv_cache, kpe_cache,
                          out=None, *a, **k):
                # Determine the output buffer: `out` is passed positionally or
                # by keyword. Shape it from q_nope ([N, H, qk_nope]) + v_head_dim
                # if absent (defensive — sglang always passes out).
                if isinstance(out, torch.Tensor):
                    return out.zero_()
                # Build a zero output of shape [N, H, v_head_dim]. v_head_dim
                # is not directly available; use ckv_cache's last dim (head_dim_ckv
                # == v_head_dim for MLA common-Paged-KV).
                vhd = ckv_cache.shape[-1] if isinstance(ckv_cache, torch.Tensor) \
                    else q_nope.shape[-1]
                return torch.zeros(q_nope.shape[0], q_nope.shape[1], vhd,
                                   dtype=q_nope.dtype, device=q_nope.device)
            return run_dummy
        try:
            import flashinfer
            mla_cls = getattr(flashinfer, "BatchMLAPagedAttentionWrapper", None)
            if mla_cls is None:
                try:
                    import flashinfer.mla as fi_mla
                    mla_cls = getattr(fi_mla, "BatchMLAPagedAttentionWrapper", None)
                except ImportError:
                    mla_cls = None
            if mla_cls is not None:
                mla_cls.run = _make_mla_run_dummy()
                for m in ('plan', 'begin_forward', 'end_forward'):
                    if hasattr(mla_cls, m):
                        setattr(mla_cls, m, _make_noop(m))
                # forward_return_lse may exist on subclasses; dummy it too.
                if hasattr(mla_cls, 'forward_return_lse'):
                    mla_cls.forward_return_lse = _make_dummy_attn_forward(
                        mla_cls.forward_return_lse)
                print("[EMU] patched flashinfer BatchMLAPagedAttentionWrapper.run/plan -> dummy")
        except (ImportError, AttributeError) as e:
            print(f"[EMU] could not patch flashinfer MLA paged: {e}")

        # Patch SGLang's own attention index builders. The flashinfer wrappers'
        # forward is already dummy (above), but SGLang's FlashInferIndicesUpdater
        # .call_begin_forward builds kv_indices/qo_indptr via torch.empty + a
        # triton kernel (create_flashinfer_kv_indices_triton). The torch.empty
        # size argument goes non-concrete under the emulator (SymIntArrayRef
        # error) and the triton kernel needs real index tensors. Since the
        # dummy wrapper forward ignores indices, no-op the index builder.
        try:
            from sglang.srt.layers.attention.flashinfer_backend import (
                FlashInferIndicesUpdaterPrefill,
                FlashInferIndicesUpdaterDecode,
            )
            FlashInferIndicesUpdaterPrefill.call_begin_forward = lambda self, *a, **k: None
            FlashInferIndicesUpdaterDecode.call_begin_forward = lambda self, *a, **k: None
            print("[EMU] patched FlashInferIndicesUpdater{Prefill,Decode}.call_begin_forward -> no-op")
        except (ImportError, AttributeError) as e:
            print(f"[EMU] could not patch FlashInferIndicesUpdater.call_begin_forward: {e}")

        # Patch SGLang's MLA-specific backend index builder. DeepSeek-V3 / GLM-5.2
        # use FlashInferMLAAttnBackend (separate from FlashInferIndicesUpdater
        # above). Its init_forward_metadata calls the MLA index updaters
        # (FlashInferMLAIndicesUpdaterPrefill/Decode.update) which build
        # qo_indptr / kv_indices / page-table tensors via torch.empty whose size
        # goes non-concrete (SymIntArrayRef, storage-overflow) under the
        # PROT_NONE emulator -- at high TP (>=64) this crashes the first forward
        # before any trace is produced (R-F1). The dummy MLA .run above ignores
        # indices, so no-op the metadata builder -- unblocks tp=64 MLA capture.
        try:
            from sglang.srt.layers.attention.flashinfer_mla_backend import (
                FlashInferMLAAttnBackend,
                FlashInferMLAIndicesUpdaterPrefill,
                FlashInferMLAIndicesUpdaterDecode,
            )
            patched_mla = []
            if hasattr(FlashInferMLAAttnBackend, "init_forward_metadata"):
                FlashInferMLAAttnBackend.init_forward_metadata = lambda self, *a, **k: None
                patched_mla.append("FlashInferMLAAttnBackend.init_forward_metadata")
            for _cls, _name in (
                (FlashInferMLAIndicesUpdaterPrefill, "FlashInferMLAIndicesUpdaterPrefill"),
                (FlashInferMLAIndicesUpdaterDecode, "FlashInferMLAIndicesUpdaterDecode"),
            ):
                for _m in ("update", "call_begin_forward"):
                    if hasattr(_cls, _m):
                        setattr(_cls, _m, lambda self, *a, **k: None)
                        patched_mla.append(f"{_name}.{_m}")
            print(f"[EMU] patched MLA metadata no-op: {patched_mla}")
        except (ImportError, AttributeError) as e:
            print(f"[EMU] could not patch FlashInferMLA metadata: {e}")

        # No-op'ing init_forward_metadata leaves self.forward_metadata=None, so
        # the MHA attention path (deepseek_common/.../forward_mha.py:
        # forward_normal_core -> self.attn_mha -> forward_metadata.prefill_wrapper)
        # crashes with 'NoneType' has no attribute 'prefill_wrapper'. Bypass
        # attn_mha entirely: feed o_proj a zero tensor of the expected output
        # shape ([tokens, num_local_heads * v_head_dim]). The q/kv/o_proj GEMMs
        # and the per-layer AllReduce are still traced -- only the attention
        # score math (irrelevant to the comm op sequence) is skipped.
        try:
            from sglang.srt.models.deepseek_common.attention_forward_methods.\
forward_mha import DeepseekMHAForwardMixin

            def _emu_forward_normal_core(self, q, k, v, forward_batch):
                attn_output = q.new_zeros(
                    q.shape[0], self.num_local_heads * self.v_head_dim)
                output, _ = self.o_proj(attn_output)
                return output
            DeepseekMHAForwardMixin.forward_normal_core = _emu_forward_normal_core
            print("[EMU] patched DeepseekMHAForwardMixin.forward_normal_core "
                  "-> bypass attn_mha (dummy o_proj input)")
        except (ImportError, AttributeError) as e:
            print(f"[EMU] could not patch DeepseekMHAForwardMixin: {e}")

        # Disable DeepSeek-V3 / GLM-5.2 Native Sparse Attention (NSA). NSA's
        # Indexer requires `deep_gemm` (specialized fp8 paged-MQA kernels that
        # are not cuBLAS, so they would not trace as Roofline GEMMs anyway) and
        # its forward hits SymIntArrayRef / deep_gemm symbol gaps under the
        # emulator. is_deepseek_nsa(config) gates both Indexer construction and
        # the NSA forward branch; forcing it False makes the model use plain MLA
        # attention. The MoE communication trace (AllReduce for TP, AllToAll for
        # EP) is determined by the MoE structure, not the attention variant, so
        # the collective op sequence we capture is unchanged.
        try:
            from sglang.srt.configs import model_config as _mc
            _nsa_false = lambda config: False
            if hasattr(_mc, "is_deepseek_nsa"):
                _mc.is_deepseek_nsa = _nsa_false
                print("[EMU] patched model_config.is_deepseek_nsa -> False (disable NSA)")
            # Several modules do `from ...configs.model_config import
            # is_deepseek_nsa`, binding their own reference at import time.
            # Patch every bound reference so all guards agree (a mismatch
            # between a caller's bound True and get_nsa_index_head_dim's
            # internal assert triggers an AssertionError in KV-cache sizing).
            import importlib
            for _modname in (
                "sglang.srt.server_args",
                "sglang.srt.models.deepseek_v2",
                "sglang.srt.models.deepseek_nextn",
                "sglang.srt.layers.attention.nsa_backend",
                "sglang.srt.model_executor.model_runner_kv_cache_mixin",
            ):
                try:
                    _m = importlib.import_module(_modname)
                    if hasattr(_m, "is_deepseek_nsa"):
                        _m.is_deepseek_nsa = _nsa_false
                        print(f"[EMU] patched {_modname}.is_deepseek_nsa -> False")
                except Exception:
                    pass
        except (ImportError, AttributeError) as e:
            print(f"[EMU] could not patch is_deepseek_nsa: {e}")

        # Redirect biased_grouped_topk / grouped_topk to the simple fused_topk
        # path. DeepSeek-V3 / GLM-5.2 set use_grouped_topk=True (n_group>0) and
        # take biased_grouped_topk, whose grouped topk CUDA kernel hits an
        # integer divide-by-zero (SIGFPE) under the emulator. fused_topk is the
        # path Qwen3-MoE uses and is emulator-safe. Expert *selection* (which
        # experts each token routes to) does not affect the collective
        # communication trace we capture (AR/EP op sequence is determined by
        # the MoE topology, not the gating result), so redirecting is sound.
        try:
            import sglang.srt.layers.moe.topk as _topk
            _orig_select_experts = _topk.select_experts

            def _select_experts_no_grouped(*a, **k):
                tc = k.get("topk_config")
                if tc is None and len(a) >= 3:
                    tc = a[2]
                if tc is not None:
                    tc.use_grouped_topk = False
                return _orig_select_experts(*a, **k)

            _topk.select_experts = _select_experts_no_grouped
            print("[EMU] patched topk.select_experts -> force use_grouped_topk=False (fused_topk path)")
        except (ImportError, AttributeError) as e:
            print(f"[EMU] could not patch topk.select_experts: {e}")

    except Exception as e:
        print(f"[EMU] could not patch flashinfer/sgl_kernel ops: {e}")

    print("[EMU] SGLang patched")


# ----------------------------------------------------------------
# Apply all patches
# ----------------------------------------------------------------

def apply_all_patches():
    """Apply all emulator patches."""
    if not _EMU_ENABLED:
        return

    print(f"[EMU] Applying patches (trace={'ON' if _TRACE_ENABLED else 'OFF'})")
    patch_torch_cuda()
    patch_torch_cpu_fallback()
    patch_torch_compile()
    patch_torch_distributed()
    # SGLang patches applied lazily when sglang is imported
    print("[EMU] All patches applied")