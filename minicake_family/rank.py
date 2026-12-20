"""Calibrated, optional ranking. Timing estimates neither bypass legality nor run CUDA."""
from dataclasses import dataclass
import math
from minicake import verify as core_verify
from minicake.errors import require
from minicake.ops.assign.router import hardware
from minicake.ops.assign.schedule import bind
from minicake.ops.assign.ir import check_shape as small
from .wide import FeatureStream, Bound, check_shape as large, verify
from ._calibrated import TABLE


@dataclass(frozen=True)
class Estimate:
    code: str
    us: float
    program: object
    waves: int
    longest_tiles: int
    workspace: int
    launches: int


def artifact(shape, code):
    name, parts = code.split("/")
    if shape[-1] <= 128:
        return bind(hardware(name),shape,int(parts))
    require(name in ("slab2","slab3"),"ROUTE","slab","unknown wide code")
    return Bound(FeatureStream(int(name[-1])),shape,int(parts))


def domain(q, sm, name):
    require(type(q) is tuple and len(q)==4 and all(type(x) is int for x in q),
            "SHAPE","rank","expected an integer tuple B,N,K,D")
    b,n,k,d = (large if q[3]>128 else small)(q)
    g,t = b*((n+127)//128),(k+127)//128
    return (sm==132 and name=="NVIDIA H200" and b<=8 and g<=1056 and t<=64 and g*t<=20000)


def rank(shape,sm,name,*,budget=4<<20,mode="graph"):
    """Validate every surviving schedule before returning a sorted shortlist.

    Transferable first/further work terms, H200-specific coefficients. The
    extra bytes, occupancy and tail indicators model this Assign implementation.
    """
    require(domain(shape,sm,name),"UNCALIBRATED","shape/device","no H200 fit for this input","unsupported")
    require(mode in ("graph","live"),"MODE","mode","graph or live")
    require(type(budget) is int and budget>=0,"WORKSPACE","budget","nonnegative integer")
    budget = min(budget,4<<20)
    b,n,k,d = shape
    g,t = b*((n+127)//128),(k+127)//128
    names = ("cp","tma2","tma3") if d<=128 else ("slab2","slab3")
    table = TABLE[("narrow_" if d<=128 else "wide_")+mode]
    choices=[]
    for p in (1,2,4,8):
        if p>t or (p>1 and 8*b*n*p>budget):
            continue
        for family in names:
            code=f"{family}/{p}"
            prog=artifact(shape,code)
            plan=(core_verify(prog,limit=budget) if d<=128 else verify(prog,budget))
            width=d if family=="cp" else (d+63)//64*64
            weights=table[f"{family}/{width}"]
            steps=max(end-begin for begin,end in plan["slices"])
            waves=(g*p+sm-1)//sm
            extra=waves-1
            busy=g*p/sm
            features=(1,steps,extra,extra*steps,int(p>1),plan["workspace"]/(8*sm*128),
                      busy,busy*(t/p),int(n%128!=0),int(k%128!=0))
            value=sum(x*w for x,w in zip(features,weights))
            require(math.isfinite(value) and value>0,"UNCALIBRATED","cost",
                    "invalid extrapolation, use explicit fallback","unsupported")
            choices.append(Estimate(code,value,prog,waves,steps,plan["workspace"],plan["launches"]))
    return tuple(sorted(choices,key=lambda r:r.us))
