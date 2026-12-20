"""Assign's semantics and launch decisions are separate from its hardware loop."""
from dataclasses import dataclass, asdict
from functools import lru_cache
from typing import Literal
from ...core import schedules, verifier
from ...core.ir import Node, Epilogue, Math, Program as Fixed, decode, require
from ...core.loop import TileLoop, TileRange, pack, check_loop
from .ir import Schedule, Boundary, Program, check_shape, check_schedule, check_boundary, layout


@dataclass(frozen=True)
class Scores(Node):
    norm: Literal["inline","early"]
    score: Literal["fmaf","ptx_rn"]
    minimum: Literal["pair","predicated"]
    shuffle: tuple[int,...]
    tie: Literal["select","min"]
    initial: Literal["start","K"]


@dataclass(frozen=True)
class ScheduleIR(Node):
    loop: TileLoop
    scores: Scores
    feature_tail: Literal["zero"] = "zero"
    norm_tail: Literal["inf"] = "inf"
    write: Literal["valid_rows"] = "valid_rows"
    version: Literal["assign-loop-1"] = "assign-loop-1"

    def dump(self):
        return asdict(self)

    @classmethod
    def read(cls,data):
        return decode(data,cls)


@dataclass(frozen=True)
class Binding:
    schedule: ScheduleIR
    shape: tuple
    parts: int = 1
    boundary: Boundary = Boundary()
    merge: str = "min_score_then_index"


def _lift(p):
    e = p.epilogue
    return ScheduleIR(pack(p),Scores(e.norm,e.score,e.min,e.shuffle,e.tie,
                                    "K" if e.initial_index else "start"))


def from_core(p):
    """Import core-1 decisions only after checking the entire original contract."""
    require(type(p) is Fixed,"TYPE","core","expected a fixed core program")
    verifier.verify(p)
    return _lift(p)


@lru_cache(1024)
def from_legacy(s=Schedule()):
    check_schedule(s)
    p = schedules.assign(depth=s.c_slots,x_warps=schedules.ALL,c_warps=schedules.ALL,
                         separate_commit=s.prologue=="split",transfer=s.transfer,
                         math=Math(s.mma,(64,128,16),s.first,s.predicate),
                         epilogue=Epilogue(s.norm,s.score,s.minimum,s.shuffle,s.tie,
                                           0 if s.initial_index=="zero" else schedules.SHAPE[2]),
                         body=schedules.expand(s.pipeline))
    return _lift(p)


def tma(depth=3):
    """One rank-3 tensor map per input preserves batch isolation even on short rows."""
    return from_core(schedules.tma_schedule(depth))


def bind(schedule,shape,parts=1,*,boundary=Boundary()):
    require(type(schedule) is ScheduleIR,"TYPE","schedule","expected ScheduleIR")
    return Binding(schedule,tuple(shape),parts,boundary)


def normalize(p):
    if type(p) is Binding:
        return p
    from .split import Split
    base = p.program if type(p) is Split else p
    require(type(base) is Program and base.version=="0.2","VERSION","program","expected v0.2")
    check_shape(base.shape)
    require(type(base.schedule) is Schedule, "TYPE", "schedule", "expected legacy Schedule")
    check_schedule(base.schedule)
    return Binding(from_legacy(base.schedule),base.shape,p.parts if type(p) is Split else 1,
                   base.boundary,p.merge if type(p) is Split else "min_score_then_index")


def verify_binding(p,limit=None):
    require(type(p) is Binding and type(p.schedule) is ScheduleIR,"TYPE","assign","expected binding")
    b,n,k,d = check_shape(p.shape)
    check_boundary(p.boundary,n,k)
    s, parts = p.schedule,p.parts
    require(s.loop.domain==TileRange(),"RANGE","K","expected centroid tiles of 128")
    require(s.scores.shuffle in ((1,2),(2,1)),"SHUFFLE","scores","four-lane XOR minimum")
    require(type(parts) is int and parts in (1,2,4,8),"PARTS","grid.z","expected 1/2/4/8")
    require(p.merge=="min_score_then_index","MERGE","merge","stable minimum")
    slices = s.loop.domain.divide(k,parts)
    workspace = 0 if parts==1 else b*n*parts*8
    require(parts==1 or b*n*parts < 2**31,"WORKSPACE","pairs","32-bit merge indices")
    require(limit is None or workspace<=limit,"WORKSPACE","split","insufficient room for pairs")
    tma_route = s.loop.transfer=="tma3d"
    if tma_route:
        require(max(n,k)*d*2 < 2**40,"STRIDE","tensor map","outer stride outside tensor map")
    width = ((d+63)//64)*64
    phys = check_loop(s.loop,width,s.scores.norm)
    tile_bytes,offsets = layout(width if tma_route else d)
    require(phys["tile_bytes"]==tile_bytes,"LAYOUT","tile","size mismatch")
    nt,kt = n%128,k%128
    family = "nk" if nt and kt else "n" if nt else "k" if kt else "aligned"
    return dict(shape=p.shape,grid=((n+127)//128,b,parts),threads=phys["threads"],
                iterations=(k+127)//128,smem_bytes=phys["shared"],tile_bytes=tile_bytes,
                mma_offsets16=offsets,tail_n=nt,tail_k=kt,route=f"d{d}/{family}",
                parts=parts,slices=slices,bytes=workspace,workspace=workspace,
                launches=1 if parts==1 else 2,
                sink="labels" if parts==1 else "winner_then_merge",
                storage_d=width,compute_d=width if tma_route else d,
                slots=dict(phys["slots"]),mbarriers={k:tuple(v) for k,v in phys["mbarriers"].items()},
                checked_lengths=phys["tested_lengths"])
