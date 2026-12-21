"""Calibrated estimates for checked H200 programs. The fast chooser runs no CUDA work."""
from dataclasses import dataclass
from functools import lru_cache
import math

from minicake import Finding,verify as verify_old
from minicake.core.schedules import SHAPE as PAPER_SHAPE
from minicake.errors import require
from minicake_family.rank import domain,artifact
from minicake_family.wide import verify as verify_wide
from .single import Single,SingleTile,verify as verify_one

LIMIT=4<<20
NARROW=("cp","tma2","tma3")
WIDE=("slab2","slab3")
MODES=("graph","live","cold")
TERMS=("fixed","longest","extra_waves","extra_longest","merge_launch","partial_rows",
       "cta_load","mean_work","extra_pairs","pair_longest","first_load","first_longest",
       "k_tail","n_tail","split4","split8","beyond_first","extra_mean","pair_load",
       "pair_mean","uneven_split","uneven_work","merge_waves","beyond_pair","after_one",
       "after_two","after_four","split2","even_split","single_centroid_tile","single_step","double_step")


@lru_cache(maxsize=1)
def table():
    from ._prices import TABLE
    return TABLE


def features(q,p,one=False):
    b,n,k,d=q
    g=b*((n+63)//64 if one else (n+127)//128)
    t=(k+127)//128
    l=(t+p-1)//p
    u=g*p/132
    extra=(g*p+131)//132-1
    pairs=(g*p+263)//264-1
    avg=t/p
    waste=l-avg
    r=int(p>1)
    partial=r*b*n*p/(128*132)
    return (1,l,extra,extra*l,r,partial,u,u*avg,pairs,pairs*l,min(u,1),min(u,1)*l,
            int(k%128!=0),int(n%128!=0),int(p==4),int(p==8),max(0,u-1),extra*avg,
            min(u,2),min(u,2)*avg,waste,u*waste,((b*n+33791)//33792)*r,
            max(0,u-2)*avg,max(0,l-1),max(0,l-2),max(0,l-4),int(p==2),
            int(t%p==0),int(t==1),int(l==1),int(l==2))


def _price(x,coeff):
    # Match the scalar order of the offline evaluator. Avoid platform-specific compensated sums.
    v=0.
    for index,weight in coeff:
        v+=x[index]*weight
    return v


def _bucket(f,q):
    d=q[3]
    width=d if f=="cp" else (d+63)//64*64
    return f"{f}/{width}"+(("/64" if q[2]<=64 else "/128") if f=="one" else "")


def _abi(f,p):
    return ("cp" if f=="cp" else "tma")+("_split" if p!=1 else "")


def _inputs(q,sm,name,budget,mode):
    require(type(sm) is int and type(name) is str and domain(q,sm,name),
            "UNCALIBRATED","shape/device","no H200 fit for this input","unsupported")
    require(mode in MODES,"MODE","call","expected graph, live or cold")
    require(type(budget) is int and budget>=0,"WORKSPACE","budget","expected nonnegative bytes")
    require(mode!="cold" or q[2]<=128,"UNCALIBRATED","cold","cold profile is bounded to K<=128","unsupported")
    return min(budget,LIMIT)


def _prices(q,mode,budget,enable_single):
    b,n,k,d=q
    bank=table()[mode]["small" if k<=128 else "narrow" if d<=128 else "wide"]
    t=(k+127)//128
    families=NARROW if d<=128 else WIDE
    if k<=128 and enable_single:
        families=families+("one",)
    for p in (1,2,4,8):
        if p>t or p>1 and b*n*p*8>budget:
            continue
        regular=features(q,p)
        for family in families:
            x=features(q,1,True) if family=="one" else regular
            coeff=bank["kernel"].get(_bucket(family,q))
            require(bool(coeff),"UNCALIBRATED","model","missing kernel terms","unsupported")
            raw=_price(x,coeff)
            host=bank.get("host")
            if host:
                a,beta,c,delta=host[_abi(family,p)]
                value=max(a+beta*raw,c+delta*raw)
            else:
                value=raw
            require(raw>0 and value>0 and math.isfinite(value),"UNCALIBRATED","model","invalid cost","unsupported")
            yield value,f"{family}/{p}",raw,x,coeff,host


def bind(q,code,limit):
    if code=="one/1":
        p=Single(SingleTile(),q)
        return p,verify_one(p,limit)
    p=artifact(q,code)
    return p,verify_old(p,limit=limit) if q[3]<=128 else verify_wide(p,limit)


@dataclass(frozen=True)
class Decision:
    code: str
    program: object
    reason: str
    us: float


@dataclass(frozen=True)
class Estimate:
    code: str
    us: float
    program: object
    workspace: int
    launches: int
    components: tuple
    regime: str
    model_us: float
    bucket: str


def _paper(shape):
    return type(shape) is tuple and all(type(d) is int for d in shape) and shape==PAPER_SHAPE


def choose(shape,sm,name,*,budget=LIMIT,mode="graph",enable_single=True,measured=False):
    """The warmed host path caches this decision with the exact device and shape."""
    if _paper(shape):
        from .paper import first
        return first(sm,name,budget,mode,measured=measured)
    limit=_inputs(shape,sm,name,budget,mode)
    best=min(_prices(shape,mode,limit,enable_single),key=lambda t:t[0])
    value,code=best[:2]
    p,_=bind(shape,code,limit)
    return Decision(code,p,"calibrated-"+mode,value)


def rank(shape,sm,name,*,budget=LIMIT,mode="graph",enable_single=True):
    """Validate every candidate, attach a transparent cost report, then rank."""
    if _paper(shape):
        from .paper import ranking
        return ranking(sm,name,budget,mode)
    limit=_inputs(shape,sm,name,budget,mode)
    result=[]
    for value,code,raw,x,coeff,host in _prices(shape,mode,limit,enable_single):
        prog,plan=bind(shape,code,limit)
        family,s=code.split("/")
        regime=mode
        if host:
            a,b,c,d=host[_abi(family,int(s))]
            regime="enqueue" if a+b*raw>=c+d*raw else "device"
        parts=tuple((TERMS[i],x[i]*w) for i,w in coeff if x[i])
        result.append(Estimate(code,value,prog,plan["workspace"],plan["launches"],
                               parts,regime,raw,_bucket(family,shape)))
    return tuple(sorted(result,key=lambda r:r.us))
