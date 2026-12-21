"""Audit all schedules against FP64. Freeze the cheapest measured shortlist winner."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
import random
import socket
from statistics import median
import subprocess
import torch
from minicake_kda import candidates
from minicake_kda.schedule import shortlist
from minicake_kda.runtime import Kernel
from .cake_span import Activity


def oracle(q,k,v,g,b,s,dtype=torch.float64):
    q,k,v,g,b = [x.to(dtype) for x in (q,k,v,g,b)]
    s = s.to(dtype) if s is not None else torch.zeros(q.size(0),q.size(2),128,128,device=q.device,dtype=dtype)
    def norm(x):
        return x / (x.square().sum(-1, keepdim=True)+1e-6).sqrt()
    outs = []
    for i in range(q.size(1)):
        u = norm(k[:,i])
        s = s * g[:,i].exp().unsqueeze(-1)
        delta = (v[:,i] - (s * u.unsqueeze(-1)).sum(-2))*b[:,i].unsqueeze(-1)
        s = torch.addcmul(s, u.unsqueeze(-1), delta.unsqueeze(-2))
        outs.append((s * (norm(q[:,i])/128**0.5).unsqueeze(-1)).sum(-2))
    return torch.stack(outs,dim=1), s


def inputs(b,t,h,mode):
    shape=(b,t,h,128)
    rnd=lambda *sz:torch.randn(*sz,device="cuda")
    q,k,v=rnd(b,t,h*3*128).to(torch.bfloat16).view(b,t,3,h,128).unbind(2)
    g=-5*torch.sigmoid(rnd(*shape))
    beta=rnd(b,t,h).sigmoid()
    s=rnd(b,h,128,128)*0.1
    if mode=="start":
        s=None
    elif mode=="long":
        beta=beta.bfloat16()
        g.mul_(0.001)
    elif mode=="zero":
        q,k,g,beta=[torch.zeros_like(z) for z in (q,k,g,beta)]
    return q,k,v,g,beta,s


def check(actual, target):
    result={}
    for name,x,r in zip(("out","state"), actual,target):
        d=(x.double()-r).abs()
        rms=(d.square().mean()/(r.square().mean()+1e-20)).sqrt().item()
        result[name]=dict(max_abs=d.max().item(),nrms=rms)
        assert rms < (0.003 if name=="out" else 0.00001), result
        torch.testing.assert_close(x.double(),r,atol=(3e-5 if name=="out" else 2e-5),
                                   rtol=(0.005 if name=="out" else 2e-5))
    return result


def gpu():
    return subprocess.check_output(["nvidia-smi","-i",os.environ["CUDA_VISIBLE_DEVICES"],
        "--query-gpu=name,utilization.gpu,memory.used","--format=csv,noheader,nounits"],text=True).strip()


@torch.inference_mode()
def run():
    start = gpu()
    print(start,flush=True)
    assert torch.cuda.device_count()==1 and int(start.split(",")[-1])<128
    torch.manual_seed(510301)
    pool=candidates()
    ids=[pool.index(a) for a in shortlist(pool,64,1)]
    with ThreadPoolExecutor(4) as jobs:
        ks=list(jobs.map(Kernel,pool))
    audit=[]
    for b,t,h,m in ((1,1,64,'decode'),(1,1,64,'zero'),(2,7,8,'start'),(1,37,12,'long'),
                    (1,2,96,'decode'),(3,5,3,'long'),(1,64,1,'decode')):
        inp=inputs(b,t,h,m)
        ref=oracle(*inp)
        src=None if inp[-1] is None else inp[-1].clone()
        results=[check(f(*inp),ref) for f in ks]
        if src is not None:
            assert torch.equal(inp[-1],src)
        audit.append(dict(shape=[b,t,h],mode=m,checks=results))
    timer=Activity()
    results=[]
    gen=random.Random(20261221)
    for b,t,h in ((1,1,64),(1,2,64),(1,8,64),(1,1,8),(4,1,64)):
        inp=inputs(b,t,h,'decode')
        row=dict(shape=[b,t,h],order=[],ns=[[] for _ in pool])
        with timer:
            for rep in range(3):
                perm=gen.sample(range(len(ks)),len(ks))
                row["order"].append(perm)
                for i in perm:
                    block=timer.measure(lambda:ks[i](*inp),count=13,warm=4,kernels=1)
                    row["ns"][i].extend(block["span_ns"])
        means=[median(x)/1000 for x in row['ns']]
        top=[pool.index(a) for a in shortlist(pool,b*h,t)]
        best=min(top,key=means.__getitem__)
        row.update(median_us=means,selected=best,top=top,oracle=means.index(min(means)))
        print(row['shape'],top,best,means,flush=True)
        results.append(row)
    i=results[0]['selected']
    assert i in ids
    inp=inputs(1,1,64,'long')
    ref=oracle(*inp)
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.cuda.synchronize()
        for _ in range(4):
            ks[i](*inp)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            go=ks[i](*inp)
        graph.replay()
        capture=check(go,ref)
    torch.cuda.synchronize()
    res=dict(node=os.environ.get("MC_RUN","runA"),gpu=start,torch=torch.__version__,
             kernels=[f.describe() for f in ks], tests=audit,measurements=results,
             cupti=timer.version,device_names=timer.names,graph=capture,
             selected=asdict(pool[i]),end=gpu())
    Path("kda.json").write_text(json.dumps(res,allow_nan=False,indent=1))
    print("PASS",res["selected"],flush=True)


if __name__=="__main__":
    run()
