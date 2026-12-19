"""Runtime SDPA policy for TabPFN 2.0.9 on SM 12.0. No changes to the installed model."""
from contextlib import contextmanager, ExitStack
from importlib.metadata import version
import math

ACTIVE = {"shared":0, "native":0, "short":0}


@contextmanager
def grouped_backend(model):
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from tabpfn.model.multi_head_attention import MultiHeadAttention, HAVE_FLASH_ATTN
    from pair5070 import need
    need(torch.__version__=="2.7.1+cu128" and version("tabpfn")=="2.0.9"
         and torch.cuda.get_device_capability(0)==(12,0) and not HAVE_FLASH_ATTN,
         "Unreviewed SDPA runtime")
    layers = [m for m in model.executor_.model.modules() if isinstance(m, MultiHeadAttention)]
    need(bool(layers), "SDPA layer check")
    need(model.use_autocast_ and torch.get_autocast_dtype("cuda")==torch.float16, "Unknown AMP mode")
    stacks = {layer: [] for layer in layers}
    for key in ACTIVE:
        ACTIVE[key]=0

    def enter(layer, args, kwargs):
        stack = stacks[layer]
        stack.append(None)
        if not kwargs.get("reuse_first_head_kv", False):
            return
        q = args[0]
        kv = args[1] if len(args) > 1 else kwargs.get("x_kv")
        need(kv is not None and q.is_cuda and kv.is_cuda and q.shape[:-2]==kv.shape[:-2],
             "Shared KV layout")
        need(kv.shape[-2] == 3000 and q.shape[-2] in (1536,1379,128), "Unexpected attention row count")
        need(not torch.is_grad_enabled() and torch.is_autocast_enabled("cuda"), "Inference mode required")
        ctx=sdpa_kernel(SDPBackend.MATH)
        ctx.__enter__()
        stack[-1]=ctx
        ACTIVE["shared"]+=1
        ACTIVE["short" if q.shape[-2]==128 else "native"]+=1
        # Native attention can exceed the VRAM on a 12 GB device. Use the
        # library's own grouping across independent feature groups only.
        # Never split the 3000-row support, native query rows, or fixed short batches.
        groups = math.prod(q.shape[:-2])
        if q.shape[-2] != 128 and groups > 12 and kwargs.get("save_peak_mem_factor") is None:
            need(kwargs.get("allow_inplace",False), "Incompatible memory mode")
            return args,dict(kwargs,save_peak_mem_factor=max(8,math.ceil(groups/10)))

    def leave(layer,args,kwargs,out):
        if stacks[layer]:
            ctx=stacks[layer].pop()
            if ctx is not None:
                ctx.__exit__(None,None,None)

    with ExitStack() as release:
        for layer in layers:
            release.callback(layer.register_forward_pre_hook(enter,with_kwargs=True).remove)
            release.callback(layer.register_forward_hook(leave,with_kwargs=True,always_call=True).remove)
        try:
            yield ACTIVE
        finally:
            for stack in stacks.values():
                while stack:
                    ctx=stack.pop()
                    if ctx is not None:
                        ctx.__exit__(None,None,None)
