"""Prepared ordered segment reductions and optional CUB radix sort."""
import ctypes as ct
from dataclasses import replace
import torch
from ..errors import require
from .assign import Prepared
from .centroid import Result, validate
from ..ops.centroid.ordered import SplitRuns, ordered, PackedKey


class FixedStep:
    def __init__(self,fn,program,plan,x,y,old,r,trust,*,arena=None):
        self.stream=torch.cuda.current_stream()
        self.plan,self.program,self.result,self.route=plan,program,r,plan.route
        self.trust=trust
        self.y=y
        b,n,k,d=program.root.shape
        if arena is None:
            keys=torch.empty_like(y)
            idx=torch.empty_like(y,dtype=torch.int64)
            edges=torch.empty((b,k,2),dtype=torch.int32,device=x.device)
            slots=torch.empty((b,plan.slots,d),dtype=torch.float32,device=x.device)
            arena=(keys,idx,edges,slots)
        self.arena=arena
        assert plan.workspace==sum(t.numel()*t.element_size() for t in arena)
        ts=(x,y,old)+r.values()+arena
        ptr=tuple(t.data_ptr() for t in ts)
        args=ptr+(b,n,k,d,program.width,program.root.schedule.warps)
        def launch(stream):
            if not trust and bool(((y<0)|(y>=k)).any()): raise ValueError("invalid external cluster ID")
            torch.sort(y,dim=-1,stable=True,out=arena[:2])
            rc=fn(*args,stream)
            if rc: raise RuntimeError(f"fixed reduction failed {rc}")
        self.native=Prepared(ts+(r.new,),program.root.shape,plan.route,launch)

    def __call__(self):
        if self.stream!=torch.cuda.current_stream(): raise RuntimeError("wrong prepared stream")
        if not self.trust and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("graph requires a checked producer")
        self.native()
        if not self.trust: self.result.check()
        return self.result.new,self.y,self.result.peak


class Fixed:
    def __init__(self,artifact):
        p=artifact.module.program
        width,warps=p.width,p.root.schedule.warps
        self.fn=ct.CDLL(str(artifact.path)).mc03_ordered
        self.fn.argtypes=[ct.c_void_p]*13+[ct.c_int]*6+[ct.c_void_p]
        self.fn.restype=ct.c_int
        self.width,self.warps=width,warps

    def prepare(self,x,y,old,*,result=None,program=None,trust_labels=False,limit=256<<20):
        s=validate(x,y,old,result)
        if torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability(x.device)!=(9,0):
            raise RuntimeError("initialize on SM90a before graph capture")
        if type(trust_labels) is not bool: raise TypeError("expected boolean trust_labels")
        p=ordered(s,self.warps) if program is None else program
        spec=SplitRuns(p,self.width)
        plan=spec.verify(limit)
        if p.shape!=s: raise ValueError("mismatched shape")
        r=result if result is not None else Result.allocate(s,x.device)
        return FixedStep(self.fn,spec,plan,x,y,old,r,trust_labels)

    def _ping_pong(self,first,x,y,old,result):
        if first.stream!=torch.cuda.current_stream() or first.y is not y or first.native.tensors[0] is not x:
            raise ValueError("wrong alternate producer")
        if first.native.tensors[2] is not result.new or first.result.new is not old:
            raise ValueError("wrong buffer swap")
        if any(t is not u for i,(t,u) in enumerate(zip(first.result.values(),result.values())) if i!=2):
            raise ValueError("mismatched statistic buffers")
        validate(x,y,old,result)
        # Use just the base arena here. Optional sorting storage is attached
        # separately to both directions by the derived engine.
        return FixedStep(self.fn,first.program,first.program.verify(),x,y,old,result,first.trust,arena=first.arena)


class Radix:
    def __init__(self,artifact):
        self.fn=ct.CDLL(str(artifact.path)).mc03_radix
        self.fn.argtypes=[ct.c_void_p]*3+[ct.c_int]*5+[ct.c_void_p,ct.POINTER(ct.c_size_t),ct.c_void_p]
        self.fn.restype=ct.c_int

    def prepare(self,s,y,keys,order,available):
        spec=PackedKey.make(s)
        low,high=spec.verify()
        base=(y.data_ptr(),keys.data_ptr(),order.data_ptr(),*s[:3],low,high)
        cap=ct.c_size_t(0)
        stream=torch.cuda.current_stream()
        rc=self.fn(*base,None,ct.byref(cap),stream.cuda_stream)
        if rc: raise RuntimeError(f"radix scratch query {rc}")
        require(available is None or cap.value<=available,"WORKSPACE","radix","CUB temporary storage limit")
        buf=torch.empty(max(1,cap.value),dtype=torch.uint8,device=y.device)
        def run(st):
            n=ct.c_size_t(buf.numel())
            rc=self.fn(*base,buf.data_ptr(),ct.byref(n),st)
            if rc: raise RuntimeError(f"radix launch {rc}")
        return run,buf


class Packed(Fixed):
    def __init__(self,artifact):
        super().__init__(artifact)
        self.radix=Radix(artifact)

    def _use(self,bound,sort,buf):
        p=bound.program
        s=p.root.shape
        a=bound.native.tensors
        args=tuple(t.data_ptr() for t in a[:13])+s+(p.width,p.root.schedule.warps)
        y=bound.y
        trust=bound.trust
        def launch(stream):
            if not trust and bool(((y<0)|(y>=s[2])).any()): raise ValueError("invalid external cluster ID")
            sort(stream)
            rc=self.fn(*args,stream)
            if rc: raise RuntimeError(f"packed reduction failed {rc}")
        bound.plan=replace(bound.plan,workspace=bound.plan.workspace+buf.numel(),
                           route="packed/"+bound.plan.route)
        bound.route=bound.plan.route
        bound.sort_args=sort,buf
        bound.native=Prepared(a+(buf,bound.result.new),s,bound.route,launch)
        return bound

    def prepare(self,x,y,old,*,result=None,program=None,trust_labels=False,limit=256<<20):
        op=super().prepare(x,y,old,result=result,program=program,trust_labels=trust_labels,limit=limit)
        s=op.program.root.shape
        sorter,buf=self.radix.prepare(s,y,*op.arena[:2],None if limit is None else limit-op.plan.workspace)
        return self._use(op,sorter,buf)

    def _ping_pong(self,first,x,y,old,result):
        other=super()._ping_pong(first,x,y,old,result)
        return self._use(other,*first.sort_args)
