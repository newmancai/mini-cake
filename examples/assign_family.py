"""Run with an installed wheel. Use the existing GPU and the current non-default stream."""
import sys
import torch
from minicake import Finding
from minicake.runtime import Session
from minicake_family.rank import rank
from minicake_host.kmeans import KMeansAssign


def shortlist(q,props):
    """Use only with the example's default budget. An absent price is never a speed."""
    try:
        return rank(q,props.multi_processor_count,props.name,mode="graph")[:3]
    except Finding as f:
        if f.code!="UNCALIBRATED":
            raise
        return ()


def check_fallback():
    """Regression corpus of the frozen cp/112 graph model. No model fitting here."""
    props=torch.cuda.get_device_properties(0)
    api=KMeansAssign(Session())
    assert props.name=="NVIDIA H200" and props.multi_processor_count==132
    controls=[(1,128,128,112),(1,127,127,112),(1,127,129,112),(1,132*128+1,128,112)]
    assert all(shortlist(q,props) for q in controls)
    torch.manual_seed(16384)
    labels=0
    for group in range(1,133):
        q=(1,group*128-1,128,112)
        assert not shortlist(q,props)
        b,n,k,d=q
        def data(m):
            return torch.randint(-3,4,(b,m,d),device="cuda",dtype=torch.int32).bfloat16()
        x,c=data(n),data(k)
        c[:,-1].copy_(c[:,0])
        x[:,0].copy_(c[:,0])
        sq=c.float().square().sum(-1)
        out=torch.full((b,n),-1,dtype=torch.int32,device=x.device)
        truth=(sq[:,None,:]-2*torch.bmm(x.float(),c.float().transpose(1,2))).argmin(-1).int()
        prepared=api.prepare(x,c,sq,out)
        assert torch.equal(prepared(),truth)
        graph=torch.cuda.CUDAGraph()
        graph.capture_begin()
        prepared()
        graph.capture_end()
        out.fill_(-1)
        graph.replay()
        assert torch.equal(out,truth)
        out.fill_(-1)
        assert torch.equal(api(x,c,c_sq=sq,out=out),truth)
        labels+=n
    print("PASS 132 unpriced graph groups x3",labels,"labels per path and 4 positive controls")


def run():
    props=torch.cuda.get_device_properties(0)
    api=KMeansAssign(Session())
    q=(2,257,1025,352)
    b,n,k,d=q
    x=torch.randint(-2,3,(b,n,d),device="cuda",dtype=torch.int32).bfloat16()
    c=torch.randint(-2,3,(b,k,d),device="cuda",dtype=torch.int32).bfloat16()
    sq=api.compute_norms(c,out=torch.empty((b,k),device=x.device,dtype=torch.float32))
    labels=torch.empty((b,n),device=x.device,dtype=torch.int32)
    truth=(sq[:,None,:]-2*torch.bmm(x.float(),c.float().transpose(1,2))).argmin(-1).int()
    assert torch.equal(api(x,c,c_sq=sq,out=labels),truth)
    assert torch.equal(api(x,c,out=labels),truth)
    print("live",api.current(x.device,q))
    # Offline screening. Keep the top three legal kernels and use measured time for the decision.
    entries=shortlist(q,props)
    if not entries:
        prepared=api.prepare(x,c,sq,labels)
        assert torch.equal(prepared(),truth)
        print("prepared without estimate",api.plan(q).code)
        return
    candidates=[]
    for item in entries:
        op=api.fixed_prepare(x,c,sq,labels,item.code)
        assert torch.equal(op(),truth)
        g=torch.cuda.CUDAGraph()
        g.capture_begin()
        for _ in range(12):
            op()
        g.capture_end()
        g.replay()
        assert torch.equal(labels,truth)
        candidates.append((item,g,op,[]))
    for _ in range(3):
        for seq in [candidates,candidates[::-1]]:
            for item,g,op,times in seq:
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                g.replay()
                b.record()
                b.synchronize()
                times.append(1000*a.elapsed_time(b)/12)
    from statistics import median
    for item,_,_,times in candidates:
        print(item.code,"estimated us",round(item.us,3),"measured us",round(median(times),3))
    best,_,prepared,_=min(candidates,key=lambda v:median(v[3]))
    print("prepared",best.code)
    # Same input storage and stream. Change values in place and refresh sq when centroids change.
    labels.fill_(-1)
    assert torch.equal(prepared(),truth)


if __name__=="__main__":
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
        if "--check-fallback" in sys.argv:
            check_fallback()
