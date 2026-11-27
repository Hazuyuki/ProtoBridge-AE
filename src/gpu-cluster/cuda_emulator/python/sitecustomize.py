"""
CUDA Emulator environment setup + auto-patch hook.

When CUDA_EMULATOR=1 or SGLANG_EMULATOR_GPU_TRACE=1:
  1. Sets env defaults (fake device count, NCCL, flash-attn).
  2. Installs a sys.meta_path import hook that applies the torch + SGLang
     patches the moment those packages are imported — before any torch.cuda
     call can run. This lets `python -m sglang.launch_server` boot under the
     emulator without a custom launch script.

The hook wraps the real loader's exec_module so the patches run after the
module body has executed but before the importing code touches torch.cuda.
"""

import os
import sys
import importlib.abc
import importlib.util

_ENABLED = (os.environ.get("CUDA_EMULATOR") == "1" or
            os.environ.get("SGLANG_EMULATOR_GPU_TRACE") == "1")

if _ENABLED:
    os.environ.setdefault("CUDA_EMULATOR_ACCESSIBLE_ALLOC", "1")
    os.environ.setdefault("CUDA_EMULATOR_DEVICE_COUNT", "8")
    os.environ.setdefault("NCCL_DEBUG", "INFO")
    os.environ.setdefault("NCCL_SOCKET_IFNAME", "^docker0,lo")
    os.environ.setdefault("FLASH_ATTENTION_FORCE_BUILD", "FALSE")

    _PATCHED = {"torch": False, "sglang": False,
                "sglang.srt.disaggregation.fake.conn": False,
                "sglang.srt.disaggregation.mooncake.conn": False}

    def _apply_torch_patches():
        try:
            import cuda_emulator_py
            cuda_emulator_py.patch_torch_cuda()
            cuda_emulator_py.patch_torch_cpu_fallback()
            cuda_emulator_py.patch_torch_compile()
            cuda_emulator_py.patch_torch_distributed()
        except Exception as e:
            sys.stderr.write(f"[EMU] torch auto-patch failed: {e}\n")

    def _apply_sglang_patches():
        try:
            import cuda_emulator_py
            cuda_emulator_py.patch_sglang()
        except Exception as e:
            sys.stderr.write(f"[EMU] sglang auto-patch failed: {e}\n")

    def _apply_p2p_kv_patch():
        # NCCL P2P KV-transfer patch for PD-split tracing. Only activates when
        # the launch wrapper sets EMU_NCCL_P2P_PATCH=1.
        if os.environ.get("EMU_NCCL_P2P_PATCH") != "1":
            return
        try:
            import nccl_p2p_kvpatch
            nccl_p2p_kvpatch.install()
        except Exception as e:
            sys.stderr.write(f"[EMU] NCCL P2P KV patch failed: {e}\n")

    def _apply_mooncake_kv_patch():
        # Mooncake KV-transfer patch: bypass real network, trace bytes locally.
        # Only activates when EMU_MOONCAKE_PATCH=1.
        if os.environ.get("EMU_MOONCAKE_PATCH") != "1":
            sys.stderr.write("[EMU] EMU_MOONCAKE_PATCH != 1, skipping mooncake patch\n")
            return
        try:
            import mooncake_kvpatch
            mooncake_kvpatch.install()
            sys.stderr.write("[EMU] mooncake_kvpatch.install() returned ok\n")
        except Exception as e:
            sys.stderr.write(f"[EMU] Mooncake KV patch failed: {e}\n")

    class _WrapLoader(importlib.abc.Loader):
        def __init__(self, real_loader, target):
            self._real = real_loader
            self._target = target

        def create_module(self, spec):
            if hasattr(self._real, "create_module"):
                return self._real.create_module(spec)
            return None

        def exec_module(self, module):
            self._real.exec_module(module)
            if not _PATCHED[self._target]:
                _PATCHED[self._target] = True
                if self._target == "torch":
                    _apply_torch_patches()
                elif self._target == "sglang":
                    _apply_sglang_patches()
                    # Install P2P patch immediately after sglang import so it's
                    # active before any disaggregation code runs. The patch
                    # itself defers FakeKVSender/Receiver import to first use.
                    _apply_p2p_kv_patch()
                    _apply_mooncake_kv_patch()
                elif self._target == "sglang.srt.disaggregation.fake.conn":
                    _apply_p2p_kv_patch()
                elif self._target == "sglang.srt.disaggregation.mooncake.conn":
                    _apply_mooncake_kv_patch()

        def load_module(self, fullname):
            if hasattr(self._real, "load_module"):
                return self._real.load_module(fullname)
            return None

    class _EmuPatcher(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            targets = ("torch", "sglang")
            if os.environ.get("EMU_NCCL_P2P_PATCH") == "1":
                targets = targets + ("sglang.srt.disaggregation.fake.conn",)
            if os.environ.get("EMU_MOONCAKE_PATCH") == "1":
                targets = targets + ("sglang.srt.disaggregation.mooncake.conn",)
            if fullname not in targets:
                return None
            if _PATCHED.get(fullname, False):
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(fullname)
            finally:
                sys.meta_path.insert(0, self)
            if spec is not None and spec.loader is not None:
                spec.loader = _WrapLoader(spec.loader, fullname)
            return spec

    sys.meta_path.insert(0, _EmuPatcher())
