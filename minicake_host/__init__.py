"""Host path for the frozen H200 family with a per-call stream handle.

One object per calling thread, as in the original Dispatch. This module never
holds a live user pointer. The plan key is a device and (B,N,K,D).
"""
import ctypes as ct
import torch
from minicake.runtime.portfolio import inputs
from minicake_family.runtime import Family as BaseFamily

_get_raw = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def stream_handle(device):
    if _get_raw is None:
        return torch.cuda.current_stream(device).cuda_stream
    return int(_get_raw(device.index))


class Family(BaseFamily):
    """Reuse decisions and stream-local scratch. Rebind all user addresses on every call."""
    def __call__(self,x,c,*,c_sq,out):
        key,ptr=inputs(x,c,c_sq,out)
        device,q=key
        hit=self._plans.get(key)
        if hit is None:
            decision=self._decision(q,"live")
            plan=self._link(key,ptr,decision.code)
            self._plans[key]=(decision.code,plan)
            if len(self._plans)>self._size:
                self._plans.popitem(last=False)
        else:
            self._plans.move_to_end(key)
            plan=hit[1]
        stream=stream_handle(device)
        f,p,need=plan.fn,plan.parts,plan.need
        if plan.tma:
            buf=self._scratch(device,stream,need) if need else None
            maps=ct.create_string_buffer(319)
            args=(*ptr,buf.data_ptr() if need else None,*q,p,need,(ct.addressof(maps)+63)&~63)
            rc=f(*args,None,1)
            if not rc:
                rc=f(*args,stream,0)
        elif p==1:
            rc=f(*ptr,*q,stream,-1,0)
        else:
            buf=self._scratch(device,stream,need)
            rc=f(*ptr,buf.data_ptr(),*q[:3],p,need,stream,0)
        if rc:
            raise RuntimeError(f"Assign launch failed {rc}")
        return out
