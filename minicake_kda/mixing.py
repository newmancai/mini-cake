"""FP32 normalization for the four residual streams of GLM-5.3-Flash."""
import ctypes as ct
from dataclasses import dataclass
from pathlib import Path
from minicake import Cache
from minicake.compiler.api import Module
from minicake.errors import require


@dataclass(frozen=True)
class Mixing:
    row: str = "cross"
    column: str = "serial"
    streams: int = 4
    iterations: int = 20
    eps: float = 1e-6
    owner: str = "thread"


ORDERS = {"cross": "(a+c)+(b+d)", "serial": "((a+b)+c)+d", "pair": "(a+b)+(c+d)"}


def lower_mix(p):
    require(type(p) is Mixing and p.row in ORDERS and p.column in ORDERS,
            "MIX_ORDER", "reduction", "unsupported reduction tree")
    require(type(p.streams) is int and type(p.iterations) is int and
            (p.streams, p.iterations, p.eps)==(4,20,1e-6), "MIX_DOMAIN", "mix",
            "four streams, 20 iterations, eps=1e-6", "unsupported")
    require(p.owner in ("thread","warp"),"MIX_OWNER","owner","expected warp or thread")
    name="sinkhorn.cu.in" if p.owner=="thread" else "sinkwarp.cu.in"
    src=Path(__file__).with_name(name).read_text(encoding="utf8")
    src=src.replace("@ROWS@",ORDERS[p.row]).replace("@COLS@",ORDERS[p.column])
    return Module("mhc_sinkhorn",p,dict(steps=39,streams=4,threads=32),src)


class Normalize:
    def __init__(self, program):
        self.artifact=Cache(track="mix").build(lower_mix(program))
        self.lib=ct.CDLL(str(self.artifact.path))
        self.fn=self.lib.normalize
        self.fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p]
        self.fn.restype=ct.c_int

    def __call__(self, x):
        import torch
        require(x.dtype==torch.float32 and x.shape[-2:]==(4,4) and x.is_cuda
                and x.is_contiguous() and 0 < x.numel() <= 16*65536 and
                not x.is_neg() and not torch.is_grad_enabled(),
                "MIX_INPUT","matrix","contiguous FP32 CUDA in inference mode")
        require(torch.cuda.get_device_capability(x.device)==(9,0),
                "MIX_DEVICE","arch","Hopper only","unsupported")
        with torch.cuda.device(x.device):
            dst=torch.empty_like(x)
            rc=self.fn(x.data_ptr(),dst.data_ptr(),x.numel()//16,
                       torch.cuda.current_stream(x.device).cuda_stream)
            if rc:
                raise RuntimeError(f"mix launch status {rc}")
            return dst


def mix(module, streams, op):
    """Only the alternating normalization is lowered. Keep the surrounding math in Torch."""
    import torch
    hidden=module.input_norm(streams.flatten(-2).float())
    raw=torch.nn.functional.linear(hidden, module.fn.float())
    a,b,c=raw.split((4,4,16),-1)
    u,v,w=module.scale.unbind()
    pre=torch.sigmoid(a*u+module.base[:4])+module.hc_eps
    post=torch.sigmoid(b*v+module.base[4:8])*2.
    logits=(c*w+module.base[8:]).unflatten(-1,(4,4))
    seed=(logits.softmax(-1)+module.hc_eps).contiguous()
    merged=(streams*pre.unsqueeze(-1)).sum(-2).to(streams.dtype)
    return post,op(seed),merged
