# local macOS engineering shim (not part of the repository): the released code requests the "cpu:gloo,cuda:nccl" backend, and macOS torch has no NCCL
import torch.distributed as d
_o = d.init_process_group
def _f(*a, **k):
    if k.get("backend") == "cpu:gloo,cuda:nccl": k["backend"] = "gloo"
    return _o(*a, **k)
d.init_process_group = _f
# the released agent builds torch.Generator(device="cuda:0") unconditionally; on a CPU-only machine fall back to a CPU generator (changes only which RNG stream is used)
import torch
_G = torch.Generator
class _Gen(_G):
    def __new__(cls, device="cpu"):
        return _G.__new__(cls, "cpu" if str(device).startswith("cuda") and not torch.cuda.is_available() else device)
torch.Generator = _Gen
