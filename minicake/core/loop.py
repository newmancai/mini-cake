"""Typed, shape-free hardware schedule for a tiled BF16 SS contraction on SM90a.

Tile offsets are affine in the physical tile size. In particular the barrier
prefix is in bytes and does not shrink when a width bucket changes.
"""
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal
from .ir import Node, Role, View, Pool, Fragment, Pipeline, Barrier, Math, Op, require
from .verifier import check_resources, walk


@dataclass(frozen=True)
class Offset(Node):
    tiles: int
    bytes: int = 0

    def resolve(self, size):
        require(min(self.tiles,self.bytes) >= 0, "OFFSET","shared","expected nonnegative offsets")
        return self.tiles*size + self.bytes


@dataclass(frozen=True)
class Region(Node):
    name: str
    source: str
    start: Offset
    rows: int
    dtype: str
    stages: int
    swizzle: int
    producer: str
    consumer: str
    pipeline: str
    lifetime: Literal["cta", "iteration"]


@dataclass(frozen=True)
class TileRange(Node):
    axis: str = "K"
    tile: int = 128
    slot_index: Literal["local"] = "local"
    address_index: Literal["global"] = "global"

    def divide(self, length, parts):
        require(self.tile > 0 and length > 0 and type(parts) is int and parts>0,
                "RANGE",self.axis,"positive length, tile size and partition count")
        count = (length+self.tile-1)//self.tile
        require(parts <= count, "PARTS",self.axis,"empty partition")
        cuts = [i*count//parts for i in range(parts+1)]
        return tuple(zip(cuts,cuts[1:]))


@dataclass(frozen=True)
class TileLoop(Node):
    target: str
    domain: TileRange
    roles: tuple[Role, ...]
    extent: Offset
    alignment: int
    regions: tuple[Region, ...]
    accumulator: Fragment
    pipelines: tuple[Pipeline, ...]
    barriers: tuple[Barrier, ...]
    transfer: Literal["linear_vec","linear_bf16","slab32","tma3d"]
    math: Math
    prologue: tuple[Op, ...]
    body: tuple[Op, ...]
    exit: tuple[Op, ...]

    def resolve(self, width):
        require(self.target=="sm_90a","TARGET","hardware","SM90a only","unsupported")
        size = 128*width*2
        pool = Pool("shared","smem",self.extent.resolve(size),self.alignment)
        views = tuple(View(v.name,pool.name,v.source,v.start.resolve(size),(v.rows,width),
                           v.dtype,v.stages,v.swizzle,v.producer,v.consumer,v.pipeline,v.lifetime)
                      for v in self.regions)
        return Resolved(self,pool,views)


@dataclass(frozen=True)
class Resolved:
    loop: TileLoop
    pool: Pool
    views: tuple[View,...]

    def __getattr__(self, key):
        return getattr(self.loop,key)


def trace(loop, width, norm, length):
    """Debug a concrete local interval. Refuse unbounded trace allocation."""
    require(type(length) is int and 0 < length <= 256,"TRACE","length","expected 1..256")
    resolved = loop.resolve(width)
    return walk(resolved,dict(check_resources(resolved,width),iterations=length),norm)


@lru_cache(1024)
def check_loop(loop, width, norm):
    """Check short intervals, wraparound, a reader release and parity reuse.

    The admitted language has no user branches. Only fixed +1 cp.async or
    depth-1 TMA lookahead is legal. CTA group numbers advance even on masked
    copies. Test both sides of every boundary before admitting the family.
    """
    p = loop.resolve(width)
    base = check_resources(p,width)
    depth = next(v.stages for v in p.views if v.name=="C")
    require(1 <= depth <= 3,"PIPELINE","C","one through three stages","unsupported")
    lengths = tuple(range(1,2*depth+3))
    for steps in lengths:
        tested = walk(p,dict(base,trace=[],iterations=steps),norm)
    return dict(base, tested_lengths=lengths, mbarriers=tested.get("mbarriers",{}))


def pack(p):
    """Convert a checked fixed-width graph. Preserve explicit aligned gaps."""
    def offset(n):
        return Offset(*divmod(n,32768))
    regions = tuple(Region(v.name,v.source,offset(v.offset),v.shape[0],v.dtype,
                           v.stages,v.swizzle,v.producer,v.consumer,v.pipeline,v.lifetime)
                    for v in p.views)
    return TileLoop(p.target,TileRange(),p.roles,offset(p.pool.capacity),p.pool.alignment,regions,
                    p.accumulator,p.pipelines,p.barriers,
                    "tma3d" if p.transfer=="tma2d" else p.transfer,
                    p.math,p.prologue,p.body,p.exit)
