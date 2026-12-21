"""Prepared callable for integer token counts with graph-safe launches."""
from minicake import Cache
import ctypes as ct
from .post import lower


class Kernel:
    def __init__(self,schedule):
        self.artifact=Cache(track='sgl_post').build(lower(schedule))
        self.lib=ct.CDLL(str(self.artifact.path))
        self.launch=self.lib.launch
        self.launch.argtypes=[ct.c_void_p]*5+[ct.c_int,ct.c_void_p]
        self.launch.restype=ct.c_int

    @staticmethod
    def accepts(x,r,p,c):
        import torch
        if not (x.is_cuda and x.ndim==2 and 0<x.shape[0]<=8192 and x.shape[1]==4096
                and x.dtype==r.dtype==torch.bfloat16 and p.dtype==c.dtype==torch.float32
                and torch.cuda.get_device_capability(x.device)==(9,0) and
                'H200' in torch.cuda.get_device_name(x.device)):
            return False
        n=x.shape[0]
        return (r.shape==(n,4,4096) and p.shape==(n,4,1) and c.shape==(n,4,4)
                and all(v.is_contiguous() and v.device==x.device and v.layout==torch.strided
                        and not v.is_neg() and not v.requires_grad for v in (x,r,p,c))
                and all(v.data_ptr()%16==0 for v in (x,r,p,c)))

    def __call__(self,x,r,p,c):
        import torch
        if not self.accepts(x,r,p,c):
            raise ValueError("out of scope mHC residual input")
        with torch.cuda.device(x.device):
            dst=torch.empty_like(r)
            err=self.launch(x.data_ptr(),r.data_ptr(),p.data_ptr(),c.data_ptr(),
                            dst.data_ptr(),x.shape[0],torch.cuda.current_stream(x.device).cuda_stream)
            if err:
                raise RuntimeError(f"post launch error {err}")
            return dst
