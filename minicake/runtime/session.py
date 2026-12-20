"""The public runtime. Session caches loaded engines, never tensor addresses."""
from collections import OrderedDict
import torch
from .. import Cache, verify
from ..compiler.api import DEFAULT_LIMIT
from ..ops import assign, csr, argmax
from ..ops.assign import policy
from ..ops.assign.split import Split
from ..ops.assign.schedule import normalize
from ..errors import require
from .assign import Assign, SplitRuntime, Native, Tiled
from .centroid import Engine
from .ordered import Packed, Fixed
from .ragged import bind_argmax, bind_csr
from .loop import Loop


class Session:
    def __init__(self,cache=None,*,limit=DEFAULT_LIMIT,capacity=64):
        require(type(limit) is int and limit>=0 and type(capacity) is int and capacity>=1,
                "LIMIT","session","invalid budget or capacity")
        self.cache=cache or Cache()
        self.limit,self.capacity=limit,capacity
        self._engines=OrderedDict()

    def route(self,shape,*,budget=None,schedule=None):
        p=assign.Program(tuple(shape))
        verify(p)
        dev=torch.cuda.get_device_properties(torch.cuda.current_device())
        if schedule=="auto":
            from ..ops.assign.router import plan
            limit=self.limit if budget is None else min(budget,self.limit)
            return plan(tuple(shape),dev.multi_processor_count,dev.name,limit).program
        parts=policy.choose(shape,dev.multi_processor_count,dev.name,
                            self.limit if budget is None else min(budget,self.limit))
        if schedule is not None:
            program = assign.bind(schedule,shape,parts)
            verify(program,limit=self.limit)
            return program
        return p if parts==1 else Split(p,parts)

    @staticmethod
    def _key(p,plan):
        # The executable is shared across bindings. Validation, slices, workspaces,
        # tensor maps and user buffers are always specific to the current call.
        if type(p) in (assign.Binding,assign.Program,Split):
            return (normalize(p).schedule,plan["kind"],plan["compute_d"])
        return p

    def engine(self,p):
        key = self._key(p,verify(p,limit=self.limit))
        if key in self._engines:
            self._engines.move_to_end(key)
            return self._engines[key]
        art=self.cache.compile(p,limit=self.limit)
        obj=self.load(art)
        self._engines[key]=obj
        if len(self._engines)>self.capacity:
            self._engines.popitem(last=False)
        return obj

    @staticmethod
    def load(art):
        m=art.module
        cls={"core":Native,"assign":Assign,"split":SplitRuntime,"tma_assign":Tiled,"centroid":Engine,
             "stable":Packed if m.plan.get("radix") else Fixed}
        if m.kind in ("csr","argmax"):
            return art
        obj=cls[m.kind](art)
        obj.artifact=art
        return obj

    def prepare(self,p,*inputs,lengths=None,**kw):
        verify(p,lengths=lengths,limit=self.limit)
        return self.bind(self.engine(p),p,*inputs,lengths=lengths,**kw)

    def bind(self,engine,p,*inputs,lengths=None,**kw):
        art=getattr(engine,"artifact",engine)
        plan = verify(p,lengths=lengths,limit=self.limit)
        require(self._key(art.module.program,art.module.plan)==self._key(p,plan),
                "LINK","engine","schedule and compiled specialization do not agree")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare outside graph capture")
        if type(p) is argmax.Program:
            require(lengths is not None,"SHAPE","lengths","bind the row lengths first")
            return bind_argmax(engine,*inputs,lengths=lengths,limit=self.limit,**kw)
        if type(p) is csr.Program:
            return bind_csr(engine,*inputs,**kw)
        if isinstance(engine,(Fixed,Engine)):
            return engine.prepare(*inputs,program=p.root if isinstance(engine,Fixed) else p,
                                  limit=self.limit,**kw)
        from .assign import validate
        shape,_=validate(*inputs)
        base=p.program if type(p) is Split else p
        require(base.shape==shape,"LINK","shape","IR and tensor shapes differ")
        if type(p) is Split or (type(p) is assign.Binding and plan["kind"]!="assign"):
            return engine.prepare(*inputs,parts=p.parts,**kw)
        return engine.prepare(*inputs,**kw)

    def lloyd(self,x,initial,**kw):
        return Loop(self,x,initial,**kw)
