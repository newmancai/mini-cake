"""Dynamic tensor addresses, cached kernel plans, stream-local temporary storage."""
from collections import OrderedDict
import torch
from .assign import validate
from ..ops.assign.split import Split


class Dispatch:
    """One instance per calling thread. Pass precomputed norms and an output every time.

    Plans retain no user tensor, output or raw pointer. On the first call per
    device/shape we validate and bind via the regular IR path. Even on a hit we
    validate the buffers and use their current pointers. For CUDA graphs call
    prepare() once outside capture and keep the returned object alive.
    """
    def __init__(self, session, *, max_workspace=4<<20, cache_size=128, max_streams=8):
        if (any(type(x) is not int for x in (max_workspace,cache_size,max_streams))
             or min(cache_size,max_streams)<1 or max_workspace<0):
            raise ValueError("invalid dispatch limits")
        self.session=session
        self._plans=OrderedDict()
        self._arena=OrderedDict()
        self._limit=max_workspace
        self._size=cache_size
        self._streams=max_streams

    def prepare(self,x,c,c_sq,out):
        shape,_=validate(x,c,c_sq,out)
        p=self.session.route(shape,budget=self._limit)
        return self.session.prepare(p,x,c,c_sq,out)

    def _miss(self,key,x,c,sq,out):
        p=self.session.route(key[1],budget=self._limit)
        engine=self.session.engine(p)
        if isinstance(p,Split):
            op=engine.prepare(x,c,sq,out,p.parts)
            plan=(p.parts,op.tensors[3].numel(),engine.f)
        else:
            engine.prepare(x,c,sq,out)
            plan=(1,0,engine.fn)
        self._plans[key]=plan
        if len(self._plans)>self._size:
            self._plans.popitem(last=False)
        return plan

    def _scratch(self,device,stream,need):
        # Reuse only on the original allocation stream. Eviction can rely on
        # the CUDA allocator's normal same-stream ordering.
        key=device,stream
        item=self._arena.get(key)
        if item is None or item[0]<need:
            buf=torch.empty(need,dtype=torch.uint8,device=device)
            self._arena[key]=(need,buf)
            if len(self._arena)>self._streams:
                self._arena.popitem(last=False)
            return buf
        self._arena.move_to_end(key)
        return item[1]

    def __call__(self,x,c,*,c_sq,out):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("use Dispatch.prepare before CUDA graph capture")
        shape,ptr=validate(x,c,c_sq,out)
        if (ptr[0]|ptr[1])%16 or ptr[2]%8 or ptr[3]%4:
            raise ValueError("misaligned tensors")
        device=x.device
        key=device,shape
        plan=self._plans.get(key)
        if plan is None:
            plan=self._miss(key,x,c,c_sq,out)
        else:
            self._plans.move_to_end(key)
        p,need,fn=plan
        stream=torch.cuda.current_stream().cuda_stream
        if p==1:
            rc=fn(*ptr,*shape,stream,-1,0)
        else:
            scratch=self._scratch(device,stream,need)
            rc=fn(*ptr,scratch.data_ptr(),*shape[:3],p,need,stream,0)
        if rc:
            raise RuntimeError("dispatch failed: "+str(rc))
        return out
