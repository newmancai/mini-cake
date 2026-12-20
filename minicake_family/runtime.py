"""Same stream, ownership, launch and workspace contract as minicake.runtime."""
import ctypes as ct
from dataclasses import dataclass
import torch
from minicake.errors import require
from minicake.runtime import Routed
from minicake.runtime.portfolio import FixedLaunch, inputs
from minicake.runtime.assign import Prepared
from .wide import verify, lower
from .rank import artifact, domain, rank


class Portfolio(Routed):
    def __init__(self,session,**options):
        super().__init__(session,**options)
        self._wide = {}

    def _wide_fn(self, device, program):
        require(torch.cuda.get_device_capability(device)==(9,0),"TARGET","wide","SM90a required")
        v = verify(program,min(self.session.limit,self._limit))
        key = (device,program.stream,v["storage_d"])
        if key not in self._wide:
            art = self.session.cache.build(lower(program,min(self.session.limit,self._limit)))
            f = ct.CDLL(str(art.path)).mc_tma_assign
            f.argtypes = [ct.c_void_p]*5+[ct.c_int]*5+[ct.c_size_t,ct.c_void_p,ct.c_void_p,ct.c_int]
            f.restype = ct.c_int
            self._wide[key] = f
        return v,self._wide[key]

    def _link(self,key,ptr,code):
        device,q=key
        if q[-1]<=128:
            return super()._link(key,ptr,code)
        p = artifact(q,code)
        plan,fn = self._wide_fn(device,p)
        return FixedLaunch(key,p.parts,plan["workspace"],fn,self._scratch,True)

    def fixed_prepare(self,x,c,c_sq,out,code):
        (device,q),ptr = inputs(x,c,c_sq,out)
        p = artifact(q,code)
        if q[-1]<=128:
            return self.session.prepare(p,x,c,c_sq,out)
        v,fn = self._wide_fn(device,p)
        need = v["workspace"]
        scratch = torch.empty(need,device=device,dtype=torch.uint8) if need else None
        maps = ct.create_string_buffer(319)
        args = (*ptr,scratch.data_ptr() if need else None,*q,p.parts,need,(ct.addressof(maps)+63)&~63)
        rc = fn(*args,None,1)
        if rc:
            raise RuntimeError(f"TMA prepare failed {rc}")
        def call(stream):
            err = fn(*args,stream,0)
            if err:
                raise RuntimeError(f"wide launch failed {err}")
        result = Prepared((x,c,c_sq,scratch,out),q,code,call)
        result.maps = maps
        return result


@dataclass(frozen=True)
class WidePlan:
    code: str
    program: object
    reason: str


class Family(Portfolio):
    """Retain the frozen narrow rules. Wide plans use the independent calibrated ordering."""
    def _decision(self,shape,mode):
        require(mode in ("graph","live"),"MODE","mode","graph or live")
        require(len(shape)==4 and all(type(x) is int for x in shape),
                "SHAPE","decision","B,N,K,D required")
        if shape[-1]<=128:
            return super()._decision(shape,mode)
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        sm,name = props.multi_processor_count,props.name
        limit = min(self._limit,self.session.limit)
        if domain(shape,sm,name):
            from minicake.errors import Finding
            try:
                top = rank(shape,sm,name,budget=limit,mode=mode)[0]
                return WidePlan(top.code,top.program,"calibrated")
            except Finding as exc:
                if exc.code!="UNCALIBRATED":
                    raise
        # A legal uncalibrated shape can still execute on SM90a. Never borrow an estimate.
        p = artifact(shape,"slab2/1")
        verify(p,limit)
        return WidePlan("slab2/1",p,"no-calibration")

    def prepare(self,x,c,c_sq,out):
        (_,q),_ = inputs(x,c,c_sq,out)
        return self.fixed_prepare(x,c,c_sq,out,self.plan(q).code)
