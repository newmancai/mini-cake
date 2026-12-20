"""Optional internal centroid norms, matching the row decomposition of FlashLib #18."""
import ctypes as ct
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache
from typing import Literal
import torch

from minicake.core.ir import Node
from minicake.compiler.api import Module
from minicake.errors import require
from . import Family, stream_handle


@dataclass(frozen=True)
class RowNorm(Node):
    rows: int
    d: int
    arch: Literal["sm_90a"] = "sm_90a"
    threads: Literal[256] = 256
    elements_per_load: Literal[8] = 8
    accumulation: Literal["f32"] = "f32"


def norm_program(p):
    require(type(p) is RowNorm,"TYPE","norm","expected RowNorm")
    require(0<p.d<=512 and p.d%p.elements_per_load==0,"DIM","norm","D in 8..512 in steps of 8")
    require(0<p.rows<2**31,"ROWS","norm","positive int32 row count")
    v=dict(grid=min(4096,(p.rows+p.threads-1)//p.threads),threads=p.threads,
           alignment=16,rows=p.rows,d=p.d,launches=1,workspace=0)
    src=Path(__file__).with_name("norm.cu").read_text()
    return Module("row_norm",p,v,src)


@lru_cache(None)
def _capability(device):
    return torch.cuda.get_device_capability(device)


class KMeansAssign(Family):
    """Dynamic production path. Pass c_sq explicitly to avoid computing it in the call."""

    def __init__(self,session,**kw):
        super().__init__(session,**kw)
        self._norms=OrderedDict()
        self._norm_fn=None

    def compute_norms(self,src,*,out=None):
        """Compute FP32 row norms. If out is absent the next same-stream call can overwrite them."""
        if not (isinstance(src,torch.Tensor) and src.is_cuda and src.layout==torch.strided
                and src.dtype==torch.bfloat16 and src.ndim>=2 and src.is_contiguous()
                and src.device.index==torch.cuda.current_device()):
            raise ValueError("expected current-device contiguous BF16 matrix or batch")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("for graph capture, prepare Assign with explicit norms before capture")
        d=src.shape[-1]
        if not 0<d<=512 or d%8 or not src.numel() or src.data_ptr()%16:
            raise ValueError("invalid D, empty tensor or unaligned vector source")
        rows=src.numel()//d
        if rows>=2**31:
            raise ValueError("row count exceeds int32")
        device=src.device
        if _capability(device)!=(9,0):
            raise ValueError("row norms require SM90a")
        stream=stream_handle(device)
        if out is None:
            key=(device,stream,tuple(src.shape[:-1]))
            out=self._norms.get(key)
            if out is None:
                out=torch.empty(src.shape[:-1],device=device,dtype=torch.float32)
                self._norms[key]=out
                if len(self._norms)>self._size:
                    self._norms.popitem(last=False)
            else:
                self._norms.move_to_end(key)
        elif not (isinstance(out,torch.Tensor) and out.layout==torch.strided and out.is_contiguous()
                  and out.dtype==torch.float32 and out.device==device and out.shape==src.shape[:-1]):
            raise ValueError("expected contiguous FP32 output with the row dimensions")
        a,b=src.data_ptr(),out.data_ptr()
        if b%4 or (b<a+src.numel()*2 and a<b+rows*4):
            raise ValueError("unaligned or overlapping norm output")
        if self._norm_fn is None:
            art=self.session.cache.build(norm_program(RowNorm(rows,d)))
            fn=ct.CDLL(str(art.path)).mc_norm
            fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p]
            fn.restype=ct.c_int
            self._norm_fn=fn
            self.norm_stats=art.stats
        rc=self._norm_fn(a,b,rows,d,stream)
        if rc:
            raise RuntimeError(f"row norm launch failed {rc}")
        return out

    def __call__(self,x,c,*,c_sq=None,out):
        if c_sq is None:
            c_sq=self.compute_norms(c)
        return super().__call__(x,c,c_sq=c_sq,out=out)
