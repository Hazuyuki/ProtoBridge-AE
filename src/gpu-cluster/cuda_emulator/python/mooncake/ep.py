"""Stub of mooncake.ep for torch.distributed backend compatibility.

SGLang's parallel_state.py imports MooncakeBackendOptions only when the
torch.distributed backend is set to "mooncake". For PD-split with default
nccl backend, this module is not imported. Provided here as a safety net.
"""


class MooncakeBackendOptions:
    def __init__(self, *args, **kwargs):
        pass


def set_host_ip(ip):
    pass


def set_device_name(name):
    pass
