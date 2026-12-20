"""Mini Cake 0.4. Shape and schedule diagnostics. No expert/latency tables or code selection."""
from dataclasses import dataclass,field
from math import ceil,log2
from typing import Sequence
from collections import Counter
from functools import cached_property

@dataclass(frozen=True)
class Workload:
    lengths:tuple
    sms:int=132
    def __post_init__(self):
        if not isinstance(self.lengths,tuple) or not self.lengths or type(self.sms)!=int or self.sms<1:raise ValueError("workload requires lengths and SM count")
        if any(type(k)!=int or k<0 for k in self.lengths):raise ValueError('negative or non-integer length')
        if sum(self.lengths)>2147483647:raise ValueError('i32 offsets overflow')
    @classmethod
    def from_offsets(cls,offsets,sms=132):
        if len(offsets)<2 or offsets[0]!=0 or any(type(x)!=int for x in offsets):raise ValueError('offset signature')
        return cls(tuple(b-a for a,b in zip(offsets,offsets[1:])),sms)
    @cached_property
    def ordered(self):return tuple(sorted(self.lengths))
    @cached_property
    def total(self):return sum(self.lengths)
    def q(self,p):
        if not 0<=p<=1:raise ValueError('quantile')
        return self.ordered[max(0,ceil(len(self.lengths)*p)-1)]
    def share(self,q):
        if not 0<q<=1:raise ValueError('tail fraction')
        return sum(self.ordered[-ceil(len(self.lengths)*q):])/max(1,self.total)
    @cached_property
    def summary(self):
        n=len(self.lengths)
        return dict(rows=n,items=self.total,empty=self.lengths.count(0),mean=round(self.total/n,3),
             p50=self.q(.5),p90=self.q(.9),p95=self.q(.95),p99=self.q(.99),p999=self.q(.999),max=self.q(1),
             top1=round(self.share(.01),6),top01=round(self.share(.001),6),
             peak_over_mean=round(self.q(1)*n/max(1,self.total),3))
    @cached_property
    def histogram(self):
        return dict(sorted(Counter((x-1).bit_length() if x>0 else -1 for x in self.lengths).items()))
def describe(w):return dict(w.summary)

def csr_signal(w):
    """Grade work concentration. Learned boundary from the legacy 160 vs 512 probe.
    Reports workload risk only, never disallows a legal schedule."""
    if w.total==0:return 'empty'
    if len(w.lengths)<100:return 'small_sample'
    if w.share(.01)>=.20 and w.q(1)*len(w.lengths)>=8*w.total:return 'concentrated'
    if w.share(.01)>=.10:return 'watch'
    return 'diffuse'

def scale(x,lo,hi):
    return max(lo,min(hi,2**round(log2(max(1,x)))))

def exposure(w):
    z=w.summary
    # A single cooperative group on any one SM cannot outrun its own longest row.
    peak=round(w.q(1)/max(1,w.total/w.sms),3)
    risk=csr_signal(w)
    if w.total==0:return dict(risk=risk,critical_over_sm=0,ideas=['skip empty reductions'])
    tail=sum(n for n in w.lengths if n>z['p99'])
    f=dict(risk=risk,critical_over_sm=peak,work_gt_p99=round(tail/w.total,4))
    if risk=='concentrated' or (peak>1 and len(w.lengths)>=100):
        cut=scale(max(z['p99'],1),32,65536)
        work=sum(n for n in w.lengths if n>cut)
        f['near_p99']=cut
        f['fragment_scale']=[scale(work/(w.sms*d),256,65536) for d in (16,4)]
        f['ideas']=['isolate sparse large rows','bound the longest job; trade split width against merge traffic']
    elif risk=='watch':f['ideas']=['compare team sizes and length buckets']
    else:f['ideas']=['compare a single pass with any extra launch cost']
    return f

def _group(w,d,s):
    # SIMT slot estimate for the short kernel. It intentionally omits cache, peel, instruction and occupancy costs.
    if not d:return dict(useful=1.,peak_steps=0,p50_steps=0,warps=0)
    group=max(1,32//s.team)
    if s.order==1:d=sorted(d,reverse=True)
    if s.order==2:d=sorted(d,key=lambda n:(1+n).bit_length(),reverse=True)
    capacity=s.team*s.vector
    steps=[max(1,(n+capacity-1)//capacity) for n in d]
    scheduled=steps if group==1 else [max(steps[i:i+group]) for i in range(0,len(d),group)]
    return dict(useful=round(sum(d)/max(1,sum(scheduled)*group*capacity),4),
        peak_steps=max(steps),p50_steps=sorted(steps)[(len(d)-1)//2],
        warps=len(scheduled)*max(1,s.team//32))

def analyze(w,program=None,*,observed=None):
    """Return evidence and optional counterfactuals, never a rewritten schedule."""
    note=exposure(w)
    if program is None:return note
    from ..ops.argmax import verify
    verify(program)
    s=program.schedule
    a=[n for n in w.lengths if not s.cut or n<=s.cut]
    b=[n for n in w.lengths if s.cut and n>s.cut]
    metrics=_group(w,a,s)
    count=[(n+s.chunk-1)//s.chunk if s.chunk else 1 for n in b]
    tiles=sum(count);parts=sum(k for k in count if k>1)
    tail=max(b,default=0)
    if s.chunk:tail=min(tail,s.chunk)
    frac=round(sum(b)/max(1,w.total),4)
    tips=[]
    if not b and note['risk']=='concentrated':
        tips.append('one group inherits peak; test a separate capped heavy queue')
    if metrics['peak_steps']>max(12,16*metrics['p50_steps']):
        tips.append('short queue has stragglers; lower cut or increase its team/load width')
    if metrics['useful']<.45 and a:
        if s.team<32 and not s.order:tips.append('short groups diverge; bucket lengths or fill a warp')
        else:tips.append('short groups waste slots; compare smaller team or vector')
    if b:
        if tiles<2*w.sms and frac>.2 or (not s.chunk and tail>sum(b)/w.sms):
            tips.append('heavy queue underfilled or serial peak; bound chunk length')
        if tiles>64*w.sms or (s.chunk and s.chunk/(s.heavy*s.vector)<=2):
            tips.append('little work per fragment or many CTAs; try a larger chunk')
        if parts>0 and max(count)>128:tips.append('fan-in exceeds a merge block; compare larger fragments')
        if sum(b)<.06*w.total:tips.append('few heavy bytes; verify that the extra launches amortize')
    if observed:
        if observed.get('spill'):tips.append('spills in emitted code; reduce unroll or vector')
        elif observed.get('reg',0)>=80:tips.append('high register footprint; test a smaller register tile')
    if not tips:tips=['test load/compare cost at fixed mapping; model does not predict cache effects']
    return dict(risk=note['risk'],short=metrics,heavy=dict(rows=len(b),work=frac,jobs=tiles,jobs_per_sm=round(tiles/w.sms,2),
       peak_steps=ceil(tail/max(1,s.heavy*s.vector)),merge_pairs=parts,max_fanin=max(count,default=0)),
       advice=tips[:3])
