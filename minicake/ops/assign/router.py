"""Frozen, shape-only host guards. Never time a candidate during inference."""
from dataclasses import dataclass
from functools import lru_cache
from . import _guards,policy
from .ir import check_shape
from .schedule import bind,from_legacy,tma,verify_binding
from ...errors import require

LIMIT=4<<20


@dataclass(frozen=True)
class Choice:
    family: str
    parts: int
    mode: str
    reason: str
    digest: str
    program: object

    @property
    def code(self):
        return f"{self.family}/{self.parts}"


@lru_cache(3)
def hardware(family):
    if family=="cp":
        return from_legacy()
    require(family in ("tma2","tma3"),"ROUTE","family","unknown Assign implementation")
    return tma(int(family[-1]))


def select_unchecked(q,sm,name,budget,mode):
    """The caller supplies checked shape, mode and limits. Pure shape decision, no CUDA calls."""
    b,n,k,d=q
    g,t=b*((n+127)//128),(k+127)//128
    if sm!=132 or "H200" not in name or b>8 or g>1056 or t>64 or g*t>20000:
        return "cp",policy.choose(q,sm,name,budget),"fallback"
    table=_guards.graph if mode=="graph" else _guards.live
    family,requested=table(g,t,d,n,k)
    p=requested
    while p>1 and (p>t or 8*b*n*p>budget):
        p//=2
    return family,p,"guard" if p==requested else "bounded"


def select(q,sm,name,budget=LIMIT,mode="graph"):
    """Read-only, CPU-only caller interface. Use the same numerical domain as Assign."""
    check_shape(q)
    require(type(budget) is int and budget>=0,"WORKSPACE","budget","nonnegative integer")
    require(mode in ("graph","live"),"ROUTE","mode","graph or live")
    require(type(sm) is int and sm>0 and type(name) is str,"DEVICE","route","SM count and device name")
    return select_unchecked(q,sm,name,min(budget,LIMIT),mode)


def plan(q,sm,name,budget=LIMIT,mode="graph"):
    family,p,reason=select(q,sm,name,budget,mode)
    prog=bind(hardware(family),q,p)
    verify_binding(prog,limit=budget)
    digest=_guards.CALIBRATION if mode=="graph" else _guards.LIVE_CALIBRATION
    return Choice(family,p,mode,reason,digest,prog)
