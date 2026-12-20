"""Lloyd composition binds two verified kernels and one live workspace per stage."""
import math
import torch
from .assign import validate
from .centroid import Result
from ..ops import centroid
from ..ops.centroid.policy import choose
from ..ops.centroid.ordered import SplitRuns
from ..compiler.api import verify
from ..errors import require


class Loop:
    """Last assignment and its updated centers. Outputs are borrowed until the next invocation."""
    def __init__(self, session, x, initial, *, steps=5, assignment=None, update=None):
        if x.ndim!=3 or initial.ndim!=3:
            raise ValueError("expected two batched tensors")
        self.stream=torch.cuda.current_stream()
        b,n,d=x.shape
        k=initial.shape[1]
        shape=(b,n,k,d)
        a=session.route(shape) if assignment is None else assignment
        u=centroid.bind(shape,choose(shape)) if update is None else update
        self.link=verify(centroid.LloydPlan(a,u,steps),limit=session.limit)
        require(self.link["shape"]==shape, "LINK","assign","inconsistent shape")
        uv=u.root if isinstance(u,SplitRuns) else u
        self.limit=self.link["update_limit"]
        device = x.device
        self.sq = torch.empty((b,k),dtype=torch.float32,device=device)
        self.labels = torch.empty((b,n),dtype=torch.int32,device=device)
        validate(x, initial, self.sq, self.labels)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare and warm up before graph capture")
        self.x, self.initial, self.steps = x, initial, steps
        self.centers = [torch.empty_like(initial), torch.empty_like(initial)]
        self.sums = torch.empty_like(initial,dtype=torch.float32)
        self.counts = torch.empty_like(self.sq,dtype=torch.int32)
        self.shift = torch.empty_like(self.sq)
        self.assign=[session.prepare(a,x,c,self.sq,self.labels) for c in self.centers]
        peak=torch.empty((),device=x.device,dtype=torch.float32)
        bad=torch.empty((),device=x.device,dtype=torch.int32)
        engine=session.engine(u)
        self.updates=[]
        for i in (0,1):
            r=Result(self.sums,self.counts,self.centers[1-i],self.shift,peak,bad)
            if not i:
                bound=engine.prepare(x,self.labels,self.centers[i],result=r,program=uv,
                                     trust_labels=True,limit=self.limit)
                self.workspace=bound.plan.workspace+session.limit-self.limit
            else:
                bound=engine._ping_pong(self.updates[0],x,self.labels,self.centers[i],r)
            self.updates.append(bound)
        self.route=self.assign[0].route+" + "+self.updates[0].route
        self.program=(a,u)

    def fit(self,*,tol=0.,audit=None,after=None):
        if self.stream!=torch.cuda.current_stream(): raise RuntimeError("use the prepared stream")
        if not math.isfinite(tol) or tol<0: raise ValueError("expected a non-negative finite tolerance")
        if tol and torch.cuda.is_current_stream_capturing(): raise RuntimeError("fixed steps required for graphs")
        self.centers[0].copy_(self.initial)
        for i in range(self.steps):
            slot=i%2
            src=self.centers[slot]
            torch.sum(src.float().square(),dim=-1,out=self.sq)
            self.assign[slot]()
            if audit is not None: audit(i,src,self.sq,self.labels)
            nxt,_,peak=self.updates[slot]()
            if after is not None: after(i,src,self.labels,self.updates[slot].result)
            if tol>0 and peak<tol: break
        return self.labels,nxt,i+1

    def __call__(self):
        return self.fit()[:2]
