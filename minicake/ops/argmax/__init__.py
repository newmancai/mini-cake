"""Segmented ArgMax with distinct host mappings and device code families."""
from dataclasses import dataclass,asdict
from pathlib import Path
from dataclasses import replace
from ...errors import require
from ...primitives import BOUND

@dataclass(frozen=True)
class Schedule:
    team:int       # lanes per row, up to one block
    block:int      # threads per block
    vector:int     # contiguous fp32s per lane
    ilp:int        # grouped load rounds
    cut:int        # rows longer than cut enter the heavy queue
    heavy:int      # threads per fragment
    chunk:int      # bounded fragment length or 0
    order:int      # original or descending/bucketed segments
    packed:int     # compare unsigned keys or explicit pairs

    def code(self):return list(asdict(self).values())

@dataclass(frozen=True)
class Program:
    schedule:Schedule
    op:str='segmented_argmax'
    inputs:tuple=('offsets:i32','x:f32')
    output:str='pair<i32,f32>'
    tie:str='first_local'
    empty:tuple=(1,'f32.lowest')
    odd:str='scalar_peel'
    stages:tuple=()
    target:str='sm_90a'
    def dump(self):return asdict(self)
    @classmethod
    def read(cls,d):
        must=require
        must(type(d) is dict and set(d)==set(cls.__dataclass_fields__),'FIELDS','program','bad schema')
        must(type(d['schedule']) is dict and set(d['schedule'])==set(Schedule.__dataclass_fields__),'FIELDS','schedule','bad schema')
        a=dict(d)
        for k in ('stages','empty','inputs'):
            must(type(d[k]) in (list,tuple),'FIELDS',k,'sequence required')
            a[k]=tuple(d[k])
        a['schedule']=Schedule(**a['schedule'])
        v=cls(**a)
        verify(v)
        return v

def bind(s):
    return Program(s,stages=('short',)+(('heavy',) if s.cut else ())+(('merge',) if s.chunk else ()))

def parse(payload):
    import re
    must=require
    pieces=payload.strip().split()
    must(len(pieces)==10 and all(re.fullmatch('[0-9]{1,7}',z) for z in pieces[:9]),'SHAPE','request','9 integers and 1 experiment tag')
    must(pieces[9] in ['initial','tail','split','group','loads','order','pair','occupancy','merge','balance','control','refine'],'TAG','request','unknown tag')
    p=bind(Schedule(*map(int,pieces[:9])))
    verify(p)
    return p,pieces[9]

def verify(p):
    must=require
    must(isinstance(p,Program) and type(p.schedule) is Schedule,'TYPE','program','invalid')
    s=p.schedule
    must(all(type(x) is int for x in s.code()),'TYPE','fields','integer schedules only')
    must(s.team in (1,2,4,8,16,32,64,128,256),'TEAM','team','power of two, 1..256')
    must(s.block in (64,128,256) and (s.team<=32 or s.team==s.block),'BLOCK','block','64/128/256, whole block for team>32')
    must(s.vector in (1,2,4) and s.ilp in (1,2,4,8),'LOAD','vector/ilp','unsupported vector or unroll')
    must(s.order in (0,1,2) and s.packed in (0,1),'POLICY','order/key','order 0..2 and packed 0..1')
    must(s.cut==0 or (32<=s.cut<=65536 and s.cut&(s.cut-1)==0),'CUT','cut','0 or power of 2 32..65536')
    must((s.cut==0 and s.heavy==s.chunk==0) or (s.cut and s.heavy in (64,128,256)),'FLOW','heavy','cut=0 needs H=C=0, else H=64/128/256')
    must(s.chunk==0 or (256<=s.chunk<=65536 and s.chunk&(s.chunk-1)==0),'SLICE','chunk','0 or power of 2 256..65536')
    canonical=bind(s)
    for k in ('op','target','tie','inputs','output','empty','odd','stages'):
        must(getattr(p,k)==getattr(canonical,k),'SEMANTICS',k,'signature, first tie, empty rule, safe tails and merge order are mandatory')
    return p

def trace_shape(p,d,limit=16777216):
    verify(p)
    s=p.schedule
    must=require
    must(0<len(d)<=131072 and all(type(x) is int and 0<=x<=1048576 for x in d) and sum(d)<=33554432,
         'EXTENT','lengths','supported nonnegative i32 ragged domain only')
    big=[n for n in d if s.cut and n>s.cut]
    cuts=[(n+s.chunk-1)//s.chunk if s.chunk else 1 for n in big]
    count=sum(cuts)
    partials=sum(k for k in cuts if k>1)
    merges=sum(k>1 for k in cuts)
    short=len(d)-len(big)
    # Actual bytes requested by the lowering, excluding allocator padding.
    bytes_=(4*short if s.order or s.cut else 0)+16*count+4*merges+12*partials
    must(bytes_<=limit,'WORKSPACE','budget','insufficient bytes')
    per=s.block//s.team
    grid=((short+per-1)//per,count,merges)
    must(count<2**31 and grid[0]*per>=short and (not grid[0] or (grid[0]-1)*per<short),'COVER','grid','gap')
    must(sum(big)==sum(((k-1)*s.chunk+(n-(k-1)*s.chunk)) for n,k in zip(big,cuts)) and
       all(k==1 or (k-1)*s.chunk<n<=k*s.chunk for k,n in zip(cuts,big)),'COVER','chunk','unassigned fragment')
    return dict(rows=len(d),values=sum(d),short=short,long=len(big),partials=partials,merges=merges,tasks=count,
       grid=grid,launches=sum(bool(z) for z in grid),workspace=bytes_,shared_bytes=8*max(s.block,s.heavy,128)//32)


def device_family(p):
    """Cut/chunk magnitudes and ordering live in the host plan. Boolean presence alone is compiled."""
    s = verify(p).schedule
    return replace(s, cut=32 if s.cut else 0, chunk=256 if s.chunk else 0,
                   order=int(not s.cut and s.order != 0))


def emit(p):
    family = device_family(p)
    root = Path(__file__).parent
    view = (root / "view.h").read_text().replace("#pragma once", "")
    config = ",".join(map(str, family.code()))
    return ((root / "reduce.cu.in").read_text().replace("@@VIEW@@", view)
            .replace("@@BOUND@@", BOUND).replace("@@CONFIG@@", config))
