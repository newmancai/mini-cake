"""A fixed launch and the routed launch share validation and the same stream-local scratch."""
import ctypes as ct
from dataclasses import dataclass
import torch
from .assign import validate
from .dispatch import Dispatch
from ..ops import assign
from ..ops.assign.ir import check_shape
from ..ops.assign.router import hardware
from ..errors import require


@dataclass(frozen=True)
class FixedLaunch:
    """No tensor addresses. The function and workspace allocator are shared on one thread."""
    key: tuple
    parts: int
    need: int
    fn: object
    scratch: object
    tma: bool

    def launch(self,key,ptr):
        device,q=key
        p,need,fn=self.parts,self.need,self.fn
        stream=torch.cuda.current_stream().cuda_stream
        if not self.tma and p==1:
            rc=fn(*ptr,*q,stream,-1,0)
        else:
            scratch=self.scratch(device,stream,need) if need else None
            tmp=scratch.data_ptr() if need else None
            if self.tma:
                # The old ABI uses one call for host descriptor encoding and one to launch.
                # Re-encode every time, even if the allocator recycles an address.
                maps=ct.create_string_buffer(319)
                args=(*ptr,tmp,*q,p,need,(ct.addressof(maps)+63)&~63)
                rc=fn(*args,None,1)
                if not rc:
                    rc=fn(*args,stream,0)
            else:
                rc=fn(*ptr,tmp,*q[:3],p,need,stream,0)
        if rc:
            raise RuntimeError(f"Assign launch failed {rc}")

    def __call__(self,x,c,*,c_sq,out):
        key,ptr=inputs(x,c,c_sq,out)
        if key!=self.key:
            raise ValueError("fixed launch device or shape changed")
        self.launch(key,ptr)
        return out


def inputs(x,c,sq,out):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("prepare before graph capture")
    shape,ptr=validate(x,c,sq,out)
    if (ptr[0]|ptr[1])%16 or ptr[2]%8 or ptr[3]%4:
        raise ValueError("misaligned tensors")
    return (x.device,shape),ptr


class Portfolio(Dispatch):
    """Common fixed-code path for measuring and executing all legal schedules."""
    def fixed(self,x,c,c_sq,out,code):
        key,ptr=inputs(x,c,c_sq,out)
        return self._link(key,ptr,code)

    def _link(self,key,ptr,code):
        device,q=key
        check_shape(q)
        family,p=code.split("/")
        p=int(p)
        if torch.cuda.get_device_capability()!=(9,0):
            raise ValueError("SM90a required")
        binding=assign.bind(hardware(family),q,p)
        from .. import verify
        plan=verify(binding,limit=min(self._limit,self.session.limit))
        engine=self.session.engine(binding)
        fn=engine.fn if plan["kind"]=="assign" else engine.f
        need=plan["workspace"]
        if plan["kind"]=="assign":
            rc=fn(*ptr,*q,None,-1,1)
        elif plan["kind"]=="split":
            scratch=self._scratch(device,torch.cuda.current_stream().cuda_stream,need)
            rc=fn(*ptr,scratch.data_ptr(),*q[:3],p,need,None,1)
        else:
            rc=0
        if rc:
            raise RuntimeError(f"Assign prepare failed {rc}")
        return FixedLaunch(key,p,need,
                           fn,self._scratch,plan["kind"]=="tma_assign")
