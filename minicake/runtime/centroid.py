"""Checked buffers, explicit auxiliary storage, no implicit copies on the hot path."""
import ctypes as ct
from dataclasses import dataclass

import torch
from .assign import Prepared
from ..ops.assign.ir import check_shape
from ..ops.centroid.ir import Schedule, bind, verify


@dataclass
class Result:
    sums: torch.Tensor
    counts: torch.Tensor
    new: torch.Tensor
    shift: torch.Tensor
    peak: torch.Tensor
    bad: torch.Tensor

    @classmethod
    def allocate(cls, shape, device, new=None):
        b,_,k,d=check_shape(shape)
        def buf(size,dtype=torch.float32):
            return torch.empty(size,dtype=dtype,device=device)
        return cls(buf((b,k,d)),buf((b,k),torch.int32),
                   new if new is not None else buf((b,k,d),torch.bfloat16),
                   buf((b,k)),buf(()),buf((),torch.int32))

    def values(self):
        return self.sums,self.counts,self.new,self.shift,self.peak,self.bad

    def check(self):
        rc=int(self.bad.item())
        if rc==1:
            raise ValueError("cluster IDs must be in [0, K)")
        if rc:
            raise FloatingPointError(f"nonfinite FP32 shift or invalid inputs ({rc})")


def validate(x,y,old,result=None):
    ts=(x,y,old)
    if any(not isinstance(t,torch.Tensor) or t.layout!=torch.strided for t in ts):
        raise TypeError("expected three strided tensors")
    if x.ndim!=3 or old.ndim!=3:
        raise ValueError("expected [B,N,D] and [B,K,D]")
    b,n,d=x.shape
    k=old.shape[1]
    shape=check_shape((b,n,k,d))
    if not x.is_cuda or x.device.index!=torch.cuda.current_device():
        raise ValueError("select the input CUDA device")
    shapes=((b,n,d),(b,n),(b,k,d))
    bf,i,f=torch.bfloat16,torch.int32,torch.float32
    types=(bf,i,bf)
    if result is not None:
        if not isinstance(result,Result): raise TypeError("expected Result")
        ts+=result.values()
        shapes+=((b,k,d),(b,k),(b,k,d),(b,k),(),())
        types+=(f,i,bf,f,f,i)
    regions=[]
    for j,(t,sh,ty) in enumerate(zip(ts,shapes,types)):
        if not isinstance(t,torch.Tensor) or t.layout!=torch.strided or t.dtype!=ty:
            raise TypeError(f"argument {j} requires {ty}")
        if t.device!=x.device or t.shape!=sh or not t.is_contiguous() or t.requires_grad or t.is_neg():
            raise ValueError(f"bad device, shape, layout or autograd for argument {j}")
        ptr=t.data_ptr()
        if ptr%(16 if j in (0,3) else t.element_size()):
            raise ValueError(f"misaligned argument {j}")
        end=ptr+t.numel()*t.element_size()
        if j>=3 and any(ptr<hi and lo<end for lo,hi in regions):
            raise ValueError("result aliases another argument")
        regions.append((ptr,end))
    return shape


class Bound:
    """Keeps the tensors alive. Do not resize them or share scratch across streams."""
    def __init__(self,fn,p,result,x,y,old,trust_labels,plan,*,reuse=None):
        self.program=p
        self.plan=plan
        self.shape=p.shape
        self.route=self.plan.route
        self.result=result
        self.y=y
        self.stream=torch.cuda.current_stream()
        self.trust=trust_labels
        tensors=(x,y,old)+result.values()
        b,n,k,d=p.shape
        keys=idx=wide=ranks=starts=None
        if reuse is None:
            if p.schedule.layout!="input":
                keys=torch.empty_like(y)
                idx=torch.empty_like(y)
            if p.schedule.layout=="bucket":
                ranks=torch.empty_like(y)
                starts=torch.empty_like(result.counts)
            if p.schedule.layout=="sorted":
                wide=torch.empty_like(y,dtype=torch.int64)
        else:
            if reuse.stream!=self.stream or reuse.y is not y or reuse.program!=p:
                raise RuntimeError("aliasing workspace requires the same stream, labels and program")
            keys,idx,ranks,starts,wide=reuse.scratch
        aux=(keys,idx,ranks,starts)
        assert self.plan.workspace==sum(t.numel()*t.element_size() for t in (*aux,wide) if t is not None)
        self.order=(keys,idx,wide)
        self.scratch=(*aux,wide)
        self.args=tuple(t.data_ptr() if t is not None else None for t in tensors+aux)+p.shape+(self.plan.launch,)
        args=self.args
        self.fn=fn
        fixed=p.schedule.merge=="owner"
        def invoke(stream):
            if wide is not None:
                torch.sort(y,dim=-1,stable=fixed,out=(keys,wide))
                idx.copy_(wide)
            rc=fn(*args,0,stream)
            if rc: raise RuntimeError(f"centroid launch failed {rc}")
        self.prepared=Prepared(tensors+aux+(wide,result.new),p.shape,self.route,invoke)

    def __call__(self):
        if self.stream!=torch.cuda.current_stream():
            raise RuntimeError("prepare one centroid workspace per stream")
        if not self.trust and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("synchronous input validation is unavailable during graph capture")
        self.prepared()
        if not self.trust: self.result.check()
        return self.result.new,self.y,self.result.peak

    def fixed_reduction(self):
        """Benchmark only. Sort once here, then time reset + segment accumulation."""
        if self.program.schedule.layout!="sorted": raise ValueError("requires sorted input")
        self()
        self.result.check()
        def fixed():
            if self.stream!=torch.cuda.current_stream(): raise RuntimeError("wrong stream")
            rc=self.fn(*self.args,1,self.stream.cuda_stream)
            if rc: raise RuntimeError(f"reduction launch failed {rc}")
        return fixed


class Engine:
    def __init__(self,artifact):
        p=artifact.module.program
        self.support={(p.shape[-1],artifact.module.plan["launch"])}
        self.fn=ct.CDLL(str(artifact.path)).mc03
        self.fn.argtypes=[ct.c_void_p]*13+[ct.c_int]*6+[ct.c_void_p]
        self.fn.restype=ct.c_int

    def prepare(self,x,y,old,*,result=None,program=None,trust_labels=False,limit=256<<20):
        shape=validate(x,y,old,result)
        if torch.cuda.get_device_capability(x.device)!=(9,0):
            raise RuntimeError("requires SM90a")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare buffers before graph capture")
        if type(trust_labels) is not bool: raise TypeError("trust_labels must be boolean")
        if program is None:
            from ..ops.centroid.policy import choose
            program=bind(shape,choose(shape))
        plan=verify(program,limit=limit)
        if plan.shape!=shape or (shape[-1],plan.launch) not in self.support:
            raise ValueError("unavailable specialization or mismatched shape")
        if result is None: result=Result.allocate(shape,x.device)
        return Bound(self.fn,program,result,x,y,old,trust_labels,plan)

    def _ping_pong(self,first,x,y,old,result):
        # The two buffers must trade roles. All remaining tensors and the workspace are live.
        if first.prepared.tensors[0] is not x or first.prepared.tensors[2] is not result.new or first.result.new is not old:
            raise ValueError("not the reverse centroid pair")
        if any(t is not u for i,(t,u) in enumerate(zip(first.result.values(),result.values())) if i!=2):
            raise ValueError("the same statistics are required")
        validate(x,y,old,result)
        return Bound(self.fn,first.program,result,x,y,old,first.trust,first.plan,reuse=first)

    def __call__(self,x,y,old,**kwargs):
        return self.prepare(x,y,old,**kwargs)()
