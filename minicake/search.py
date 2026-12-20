"""Historical 11-axis domain and proposal policies, independent of trial paths and datasets."""
import hashlib
import itertools
import math
import random
from . import core, verify
from .ops import assign

BASES=[3,5,6]+[2]*8
PIPES=[
 'P W1 S I C D S R','P W0 S I C D S R','W0 S P I C D R',
 'W0 S I C P D R','W0 S I C D P R']
names=dict(W0='wait0',W1='wait1',S='sync',I='issue',C='commit',D='drain',P='prefetch',R='reduce')
def decode(code):
    v=list(map(int,code))
    if len(v)!=len(BASES) or any(x>=b or x<0 for x,b in zip(v,BASES)):raise ValueError('invalid schedule code')
    t,p,n,pro,first,pred,score,red,sh,tie,init=v
    seq=PIPES[p].split()
    gaps=[i for i in range(len(seq)) if seq[i] not in ('S','C')]
    assert len(gaps)==5
    actions=[names[k] for k in seq]
    if n:actions.insert(gaps[n-1],'norms')
    return dict(version='0.1',target='sm_90a',op='euclidean_assign',shape=[32,65536,1024,128],
        types=['bf16','bf16','f32','i32'],tile=[128,128,16],roles=dict(copy=[0,1],compute=[0,1]),
        shared=dict(x=1,c=2,swizzle=128,align=1024),
        transfer=['linear_vec','linear_bf16','slab32'][t],prologue=['joint','split'][pro],pipeline=actions,
        mma=dict(kind='wgmma.ss',acc='f32',first=['overwrite','zero_rw'][first],predicate=['register','immediate'][pred]),
        epilogue=dict(norm=['inline','early'][int(n>0)],score=['fmaf','ptx_rn'][score],min=['pair','predicated'][red],
            shuffle=[[1,2],[2,1]][sh],tie=['min','select'][tie],initial_index=[0,1024][init]))
def pack(v):return ''.join(map(str,v))



INITIAL=pack([x%b for x,b in zip(hashlib.sha256(b'Mini Cake IR feedback v1').digest(),BASES)])
assert INITIAL=='04401011001'
def mutate(hist,rng):
    inc=min(hist,key=lambda h:h['ms'])['code']
    seen={h['code'] for h in hist}
    pool=[]
    for j,b in enumerate(BASES):
        options=[inc[:j]+str(v)+inc[j+1:] for v in range(b)]
        if diff:=[s for s in options if s not in seen]:pool.append(diff)
    if not pool: raise StopIteration("one-step neighborhood exhausted")
    return rng.choice(rng.choice(pool)),dict(parent=inc)

def chol(a):
    L=[]
    for i,row in enumerate(a):
        v=[]
        for j in range(i):
            v.append((row[j]-sum(x*y for x,y in zip(v,L[j])))/L[j][j])
        v.append(math.sqrt(row[i]-sum(x*x for x in v)))
        L.append(v)
    return L
def solve(L,b):
    v=[]
    for row,y in zip(L,b):
        v.append((y-sum(u*w for u,w in zip(row,v)))/row[-1])
    return v

def bayes(hist,rng):
    # GP on categorical schedules. Kernel is a convex sum of additive and product kernels.
    X=[tuple(map(int,h['code'])) for h in hist]
    seen=set(X)
    y=[h['ms'] for h in hist]
    n=len(X)
    center=sum(y)/n
    scale=max(.015,math.sqrt(sum((v-center)**2 for v in y)/n))
    noise=.004
    K=[.55*(1-d/11)+.45*math.exp(-.45*d) for d in range(12)]
    def k(a,b):return K[sum(x!=z for x,z in zip(a,b))]
    L=chol([[k(a,b)+(i==j)*(noise/scale)**2 for j,b in enumerate(X)] for i,a in enumerate(X)])
    u=solve(L,[(v-center)/scale for v in y])
    best=min(y)
    high=-math.inf;ties=0
    for q in itertools.product(*map(range,BASES)):
        if q in seen:continue
        v=solve(L,[k(a,q) for a in X])
        mu=center+scale*sum(a*b for a,b in zip(v,u))
        sd=scale*math.sqrt(max(1e-14,1-sum(a*a for a in v)))
        diff=best-mu-.001
        z=diff/sd
        ei=diff*.5*math.erfc(-z/math.sqrt(2))+sd*math.exp(-z*z/2)/math.sqrt(2*math.pi)
        if ei>high+1e-14:
            ties=0;high=ei
        if abs(ei-high)<=1e-14:
            ties+=1
            if rng.randrange(ties)==0:
                winner=pack(q);meta=dict(mu=mu,sd=sd,ei=ei,noise=noise,scale=scale)
    return winner,dict(meta,ties=ties)

def program(code, *, shape=None):
    """Same categorical decisions, two checked backends. Dynamic binding is explicit."""
    ir=decode(code)
    if shape is None:
        p=core.migrate(ir)
    else:
        p=assign.Program(tuple(shape),assign.Program.read(ir).schedule)
    verify(p)
    return p


class Proposer:
    """One isolated policy per run. External LLMs may instead submit programs directly."""
    def __init__(self,mode,seed,*,initial=INITIAL):
        if mode not in ("enum","random","mutate","bayes"):
            raise ValueError("unknown proposal policy")
        decode(initial)
        self.initial,self.mode=initial,mode
        self.rng=random.Random(seed)
        self.history=[]
        self.seen=set()
        self.space=itertools.product(*map(range,BASES))

    def suggest(self):
        if not self.seen:
            code=self.initial
        elif len(self.seen)>=math.prod(BASES):
            raise StopIteration
        elif self.mode=="enum":
            code=next(k for k in map(pack,self.space) if k not in self.seen)
        elif self.history and self.mode in ("mutate","bayes"):
            fn=bayes if self.mode=="bayes" else mutate
            code,_=fn(self.history,self.rng)
        else:
            code=None
        if code is None or code in self.seen:
            code=self.rng.choice([pack(v) for v in itertools.product(*map(range,BASES)) if pack(v) not in self.seen])
        self.seen.add(code)
        return code

    def observe(self,code,result):
        if code not in self.seen or any(h["code"]==code for h in self.history):
            raise ValueError("unexpected or already observed proposal")
        if result["status"]=="ok":
            self.history.append(dict(code=code,ms=result["device_us"]*.001))
