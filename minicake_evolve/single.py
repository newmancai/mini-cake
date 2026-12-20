"""One 64-point owner tile with all its centroids. No workspace or stage recycling."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from string import Template
from typing import Literal

from minicake.core.ir import Node, Role, decode
from minicake.core.tma_lower import BARRIERS
from minicake.compiler.api import Module
from minicake.ops.assign.ir import MAX_AXIS
from minicake.errors import require


@dataclass(frozen=True)
class SingleTile(Node):
    target: Literal["sm_90a"]="sm_90a"
    points: Role=Role("load_x",(0,))
    centers: Role=Role("load_c",(1,))
    consumer: Role=Role("dot",(0,1,2,3))
    rows: Literal[64]=64
    feature_tile: Literal[64]=64
    centroid_buckets: tuple[int,...]=(64,128)
    swizzle: Literal[128]=128
    issue: tuple[str,...]=("init","publish","tma_x","tma_c","wait_x","wait_c","fence","mma","drain","min")
    reduction: Literal["first_argmin"]="first_argmin"
    tail: Literal["zero_inputs_mask_norms"]="zero_inputs_mask_norms"

    @classmethod
    def read(cls,obj):
        return decode(obj,cls)


@dataclass(frozen=True)
class Single:
    schedule: SingleTile
    shape: tuple
    parts: int=1


def verify(p,limit=4<<20):
    require(type(p) is Single and type(p.schedule) is SingleTile,"TYPE","tile","expected Single and SingleTile")
    require(type(limit) is int and limit>=0,"WORKSPACE","tile","expected a non-negative integer")
    require(type(p.shape) is tuple and len(p.shape)==4 and all(type(x) is int and x>0 for x in p.shape),
            "SHAPE","tile","positive B,N,K,D")
    b,n,k,d=p.shape
    h=p.schedule
    require(b<=65535 and n<=MAX_AXIS and 2*n*d<1<<40,"GRID","tile","grid or TMA descriptor out of range")
    require(d%16==0 and d<=512,"DIM","features","16..512 in multiples of 16")
    require(h.centroid_buckets==(64,128) and k<=128,"COVERAGE","centers","all centers must fit one bounded tile")
    require(type(p.parts) is int and p.parts==1,"PARTS","tile","one owner, no partial buffers")
    require(h.consumer==Role("dot",(0,1,2,3)),"ROLE","consumer","one entire warp group is required")
    for role,name in [(h.points,"load_x"),(h.centers,"load_c")]:
        require(role.name==name and len(role.warps)==1 and role.warps[0] in h.consumer.warps,
                "ROLE",name,"expected a producer in the consuming warp group")
    require(h.points.warps!=h.centers.warps,"ROLE","producer","distinct X and C issuers required")
    require(h.issue==SingleTile().issue,"ORDER","tile","both arrivals precede use and MMA must drain before reduction")
    cols=next(c for c in h.centroid_buckets if k<=c)
    slabs=(d+63)//64
    sizes=(h.rows*h.swizzle*slabs,cols*h.swizzle*slabs)
    xs=1024
    cs=xs+sizes[0]
    total=cs+sizes[1]
    require(total<=227328 and xs%1024==cs%1024==0,"RESOURCE","smem","shared memory budget or swizzle alignment")
    for offset,height,size in [(xs,h.rows,sizes[0]),(cs,cols,sizes[1])]:
        require(0<size<1<<20,"BARRIER","tx","invalid transaction byte count")
        for u in range(slabs):
            start=offset+u*height*h.swizzle
            for j in range(4):
                addr=start+32*j
                require(addr%16==0 and addr+(height-1)*128+32<=offset+size,"ADDRESS","mma","descriptor out of range")
    return dict(kind="single_tile",grid=((n+63)//64,b,1),cols=cols,slabs=slabs,
                issuers=(h.points.warps[0]*32,h.centers.warps[0]*32),tx=sizes,barriers=(0,8),
                offsets=(xs,cs),threads=128,groups=slabs,shared=total,slices=[(0,1)],
                workspace=0,launches=1,registers=cols//2)


def dot(cols):
    require(cols in (64,128),"MMA","tile","expected BF16 WGMMA width")
    count=cols//2
    outputs=",".join("%"+str(i) for i in range(count))
    def instruction(op):
        regs=",".join(f'"{op}f"(v[{i}])' for i in range(count))
        return f'''asm volatile("{{ .reg .pred p; setp.ne.b32 p, %{count+2}, 0; "
           "wgmma.mma_async.sync.aligned.m64n{cols}k16.f32.bf16.bf16 "
           "{{{outputs}}}, %{count}, %{count+1}, p, 1, 1, 0, 0; }}"
           : {regs}: "l"(a),"l"(b),"n"(k):"memory");'''
    return (f"template<int k> __device__ __forceinline__ void dot{cols}(float *v,U a,U b){{"
            +"if constexpr(k==0){"+instruction("=")+"}else{"+instruction("+")+"}}")


@lru_cache(maxsize=12)
def render(schedule):
    calls=[]
    for c in schedule.centroid_buckets:
        for s in range(1,9):
            v=verify(Single(schedule,(1,1,c,s*64)))
            index=(0 if c==64 else 8)+s
            calls.append(f"case {index}:return call<{c},{s}>(x,c,sq,labels,b,n,k,d,maps,stream,prepare);")
    src=Template(Path(__file__).with_name("single.cu.in").read_text())
    return src.substitute(barriers=BARRIERS,issue=dot(64)+"\n"+dot(128),
                          issuer_x=v["issuers"][0],issuer_c=v["issuers"][1],
                          max_axis=MAX_AXIS,cases="\n        ".join(calls))


def lower(p,limit=4<<20):
    plan=verify(p,limit)
    return Module("single_tile",p,plan,render(p.schedule),("cuda",))
