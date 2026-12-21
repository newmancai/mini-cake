import json
from pathlib import Path
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from statistics import median
import torch
from minicake_kda.mixing import Mixing, Normalize, ORDERS
from .flash_kda import gpu


def reference(x):
    for dim in [-2]+[-1,-2]*19:
        x=x/(x.sum(dim,keepdim=True)+1e-6)
    return x


def time_graph(f, x):
    for _ in range(2):
        f(x)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y=f(x)
    graph.replay()
    torch.cuda.synchronize()
    ts=[]
    for _ in range(9):
        a,b=[torch.cuda.Event(enable_timing=True) for _ in (0,1)]
        a.record()
        for _ in range(32):
            graph.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b)*1000/32)
    return median(ts)


@torch.inference_mode()
def main():
    assert int(gpu().split(',')[-1])<128
    torch.manual_seed(1203)
    with ThreadPoolExecutor(4) as pool:
        fs=list(pool.map(lambda p:Normalize(Mixing(*p)),product(ORDERS,repeat=2)))
    fs.append(Normalize(Mixing(owner="warp")))
    choices=[]
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in (1,4,7,16,31,64,129,256):
            x=[(torch.randn(1,n,4,4,device='cuda')*s).softmax(-1)+1e-6 for s in (0.1,1.,3.,10.,50.)]
            ref=[reference(t) for t in x]
            errors=[max((f(t)-v).abs().max().item() for t,v in zip(x,ref)) for f in fs]
            assert errors[-1]==errors[1]==0
            best=len(fs)-1
            chosen=fs[best]
            info=dict(n=n,err=errors,match=asdict(chosen.artifact.module.program),
                      eager_graph_us=time_graph(reference,x[2]),cake_graph_us=time_graph(chosen,x[2]),
                      thread_graph_us=time_graph(fs[1],x[2]))
            print(n,best,errors[best],info['match'],info['eager_graph_us'],info['cake_graph_us'],flush=True)
            choices.append(info)
    Path("mix.json").write_text(json.dumps(dict(rows=choices,artifacts=[
        dict(schedule=asdict(f.artifact.module.program), stats=f.artifact.stats, source=f.artifact.module.digest,
             key=f.artifact.key,hit=f.artifact.hit) for f in fs]),indent=1,allow_nan=False))


if __name__=='__main__':
    main()
