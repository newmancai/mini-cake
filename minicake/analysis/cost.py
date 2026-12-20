"""Length-only transfer rule and cost analysis; no expert or proposal lookup tables."""
import math
from .lengths import Workload

def cost(t, reuse):
    if type(reuse) is not int or reuse < 1:
        raise ValueError("positive integer reuse required")
    if len(t) != 2 or not all(math.isfinite(v) and v >= 0 for v in t):
        raise ValueError("expected non-negative finite device and setup times")
    return t[0] + t[1] / reuse

def profile(lengths):
    w=Workload(tuple(lengths))
    return dict(rows=len(lengths),q=[w.q(v) for v in (.25,.5,.75,.9,.99,.999)],empty=w.summary['empty']/len(lengths))
def distance(a,b):
    return sum(abs(math.log2(1+i)-math.log2(1+j)) for i,j in zip(a['q'],b['q']))+2*abs(a['empty']-b['empty'])
def nearest(a,train):
    d={k:distance(a,t) for k,t in train.items()}
    return dict(train=min(d,key=d.get),distance=d)
def pair_features(sets):
    a,b=[profile(w.lengths) for w in sets]
    return dict(distance=round(distance(a,b),3),
        median=[a['q'][1],b['q'][1]],p99=[a['q'][4],b['q'][4]],
        rows=[a['rows'],b['rows']],
        mapping="host stable sort for either ordered plan; unsorted split still scans all rows; unmapped direct has zero table cost",
        tradeoff="when medians diverge, check ordinary team width separately and compare reuse cost on each input")

def reuse_region(a,b):
    """All positive integer reuse counts N where kernel_a + prep_a/N <= kernel_b + prep_b/N."""
    d=a[0]-b[0];e=a[1]-b[1]
    if d==0:return 'all' if e<=0 else 'none'
    # Use measured medians. Do not claim this is an error interval.
    if d<0:
        n=max(1,math.ceil(e/(-d)-1.e-10))
        return 'all' if n<=1 else '>='+str(n)
    n=math.floor(-e/d+1.e-10)
    return 'none' if n<1 else '<='+str(n)

def compare(measured, *, reference=None, reuse=1):
    """Use measured (steady, setup) pairs, one per input profile."""
    if reference is not None and set(measured)!=set(reference):
        raise ValueError("profile sets differ")
    answer={}
    for name,times in measured.items():
        value=cost(times,reuse)
        part=times[1]/reuse/value if value else 0.
        row={"total_us":value,"setup_pct":100*part}
        if reference is not None:
            ref=reference[name]
            baseline=cost(ref,reuse)
            row.update(speedup=baseline/value if value else None,
                       wins_at=reuse_region(times,ref),
                       rank_flip=(value<=baseline)!=(times[0]<=ref[0]))
        answer[name]=row
    return answer


def route(lengths,profiles,measurements,reuse=1):
    """Use only measured candidates from the closest known workload."""
    choice=nearest(profile(lengths),profiles)
    known=measurements[choice["train"]]
    choice["selected"]=min(known,key=lambda k:cost(known[k],reuse))
    return choice
