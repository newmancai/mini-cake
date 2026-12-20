"""SM90a lowering of the 64-column feature loop in FlashLib #18.

A new schedule composes the checked 128x128 contraction with an inner feature
pipeline. Only the final slab may commit a minimum. X and C are both streamed.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from string import Template
from typing import Literal

from minicake.core.ir import Node, decode
from minicake.core.loop import TileRange, check_loop
from minicake.core.tma_lower import BARRIERS
from minicake.compiler.api import Module
from minicake.errors import require
from minicake.ops import assign
from minicake.ops.assign.ir import MAX_AXIS, layout
from minicake.ops.assign.lower import template, reduction
from minicake.primitives.wgmma import issue

SLOT = 128 * 64 * 2
DOMAIN = tuple(range(144, 513, 16))


@dataclass(frozen=True)
class FeatureStream(Node):
    depth: int
    issue_x: int = 0
    issue_c: int = 1
    target: Literal["sm_90a"] = "sm_90a"
    col_tile: Literal[64] = 64
    tail: Literal["tma_zero"] = "tma_zero"
    handoff: tuple[str, ...] = ("wait_x", "wait_c", "fence", "mma", "drain", "release", "refill")
    combine: Literal["all_slabs_before_min"] = "all_slabs_before_min"

    @classmethod
    def read(cls, obj):
        return decode(obj, cls)


@dataclass(frozen=True)
class Bound:
    stream: FeatureStream
    shape: tuple
    parts: int = 1


def check_shape(q):
    require(type(q) is tuple and len(q)==4 and all(type(i) is int and i>0 for i in q),
            "SHAPE","wide","positive integer B,N,K,D required")
    b,n,k,d=q
    require(d in DOMAIN,"DIM","wide","D in 144..512, multiples of 16")
    require(b<=65535 and max(n,k)<=MAX_AXIS,"GRID","wide","batch or row index out of range")
    require(max(n,k)*2*d < 1<<40,"STRIDE","wide","TMA batch stride exceeds 40 bits")
    return q


@lru_cache(None)
def slab_contract(depth):
    # Resolve the already checked roles, fragment, descriptors and scores at slab width.
    core = assign.tma(depth)
    cfg = check_loop(core.loop,64,core.scores.norm)
    return core,cfg


def verify(bound, limit=4<<20):
    require(type(bound) is Bound and type(bound.stream) is FeatureStream,"TYPE","wide","expected Bound")
    s,p = bound.stream,bound.parts
    b,n,k,d = check_shape(bound.shape)
    require(type(limit) is int and limit>=0,"WORKSPACE","limit","nonnegative byte count")
    require(type(p) is int and p in (1,2,4,8),"PARTS","grid.z","choose 1/2/4/8 parts")
    cuts = TileRange().divide(k,p)
    ws = b*n*p*8 if p>1 else 0
    require(ws<=limit and ws//8<2**31,"WORKSPACE","partials","size or int32 index overflow")
    require(s.depth in (2,3),"DEPTH","features","two or three paired slab buffers")
    core,cfg = slab_contract(s.depth)
    roles = {r.name:r.warps for r in core.loop.roles}
    require(s.issue_x in roles["points"] and s.issue_c in roles["centroids"],
            "ROLE","feature producer","expected the two declared producer warps")
    require(s.handoff==FeatureStream(s.depth).handoff,"ORDER","feature handoff",
            "wait for both operands and drain WGMMA before CTA release and slot refill")
    slabs = (d+63)//64
    require(slabs>=s.depth,"PREFILL","feature slab","partial ring at startup")
    tile,offsets = layout(64)
    require(tile==SLOT==cfg["tile_bytes"] and cfg["registers"]==64,
            "LAYOUT","slab","unexpected SM90a operand view")
    a, c = 1024, 1024+s.depth*SLOT
    shared = c + s.depth*SLOT
    require(shared<=227328 and a%1024==c%1024==0,"RESOURCE","feature slabs","shared allocation")
    # A and C have separate full barriers. One phase per use of a circular slot.
    edges = {"X":tuple(8*i for i in range(s.depth)),
             "C":tuple(8*(i+s.depth) for i in range(s.depth))}
    require(max(edges["C"])+8<=a,"OVERLAP","barrier prefix","overlapping operand storage")
    return dict(kind="feature_assign",shape=bound.shape,parts=p,grid=((n+127)//128,b,p),
                workspace=ws,launches=1+(p>1),slices=cuts,slabs=slabs,shared=shared,
                offsets16=offsets,mbarriers=edges,x=a,c=c,threads=cfg["threads"],
                min_ctas=min(2,227328//shared),storage_d=64*slabs,producer=(s.issue_x,s.issue_c))


def render(s,v):
    core,cfg = slab_contract(s.depth)
    e = core.scores
    # Irrespective of the exact D, the physical bucket is an integral number of slabs.
    width,depth,slabs = v["storage_d"],s.depth,v["slabs"]
    desc = cfg["descriptor"]
    def own(name):
        return Template(Path(__file__).with_name(name+".cu.in").read_text()).substitute(
            depth=depth, slabs=slabs, width=width, max_axis=MAX_AXIS, shared=v["shared"],
            issuer_x=s.issue_x*32, issuer_c=s.issue_c*32, wg_step=desc["wg_bytes"])
    ops = []
    for j,off in enumerate(v["offsets16"]):
        if j==0:
            ops.append("if(u==0) dot<0>(acc,sa,sb); else dot<1>(acc,sa,sb);")
        else:
            ops.append(f"dot<{j}>(acc,sa+{off},sb+{off});")
    actions = own("feature_body").replace("/*DOT*/","\n            ".join(ops))
    actions += "\n        " + reduction(e)
    assert core.loop.math.first=="overwrite" and e.norm=="inline" and e.tie=="select"
    output = """if(gridDim.z==1) static_cast<int*>(output)[base+rel]=idx[r];
            else static_cast<Winner*>(output)[size_t(blockIdx.z)*gridDim.y*n+base+rel]={best[r],idx[r]};"""
    return template("assign",transport=BARRIERS+own("feature_fetch"),
            inputs="const __grid_constant__ CUtensorMap mapX, const __grid_constant__ CUtensorMap mapC",
            setup="unsigned sm=unsigned(__cvta_generic_to_shared(sh));",output="void* __restrict__ output",
            interval="const int first=tiles*blockIdx.z/gridDim.z, end=tiles*(blockIdx.z+1)/gridDim.z;",
            threads=v["threads"],min_ctas=v["min_ctas"],kernel="wide_tiled",alignment=1024,
            x_offset=v["x"],c_offset=v["c"],wg_step=desc["wg_bytes"],stride16=desc["stride16"],
            dot=issue(core.loop.math,cfg),initial="first*128",store=output,
            prologue=own("feature_init"),actions=actions,shuffles="int h=1;h<=2;h*=2",
            take="if(z<best[r] || (z==best[r] && pos<idx[r])){idx[r]=pos;best[r]=z;}",
            merge="static int merge_labels(const Winner*,int*,int,int,cudaStream_t);",
            host=own("feature_host")+template("merge"))


def lower(bound,limit=4<<20):
    v = verify(bound,limit)
    return Module(v["kind"],bound,v,render(bound.stream,v),("cuda",))
