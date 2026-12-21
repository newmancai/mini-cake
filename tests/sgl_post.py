"""H200 physical schedule search, against SGLang's own TileLang kernel."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import sys
from importlib.metadata import version
from pathlib import Path
from random import Random
from statistics import median
import torch
from sglang.kernels.ops.layernorm import mhc
from minicake_sgl.post import candidates,Post
from minicake_sgl.kernel import Kernel


def stock(x,r,p,c):
    n=x.shape[0]
    y=torch.empty_like(r)
    mhc.mhc_post_tilelang(c,r,p.squeeze(-1),x,y,4,4096,num_h_blocks=4 if n<=256 else 1)
    return y


def inputs(n,seed,scaled=False):
    g=torch.Generator(device="cuda").manual_seed(seed)
    def gen(*shape):
        return torch.randn(n,*shape,device="cuda",generator=g)
    x=gen(4096).bfloat16()
    r=gen(4,4096).bfloat16()
    p=gen(4,1)
    c=gen(4,4)
    if scaled:
        p=p.sigmoid()*2
        c=c.softmax(-1)
    return x,r,p,c


def diff(x,y):
    bad=(x!=y).sum().item()
    return dict(different=bad,max_abs=(x.float()-y.float()).abs().amax().item())


def timed(fs,inp,seed,repeat=7):
    # A single graph contains 32 identical calls to amortize host replay overhead.
    reps=32
    graphs=[]
    for f in fs:
        for _ in range(4):
            f(*inp)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(reps):
                y=f(*inp)
        graph.replay()
        graphs.append((graph,y))
    torch.cuda.synchronize()
    samples=[[] for _ in graphs]
    rng=Random(seed)
    for _ in range(repeat):
        for i in rng.sample(range(len(graphs)),len(graphs)):
            a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            g=graphs[i][0]
            a.record()
            for j in range(4):
                g.replay()
            b.record()
            b.synchronize()
            samples[i].append(a.elapsed_time(b)*1000/(4*reps))
    return samples


def report(f):
    a=f.artifact
    return dict(schedule=asdict(a.module.program),source=a.module.digest,key=a.key,hit=a.hit,
                stats=a.stats,build=a.build_s,sass_s=a.sass_s)


@torch.inference_mode()
def main():
    extended='--wide' in sys.argv
    assert torch.cuda.device_count()==1 and 'H200' in torch.cuda.get_device_name(0)
    out=dict(sglang=version('sglang'),torch=torch.__version__,tilelang=version('tilelang'),
             reference={},calibration={},audit={})
    with torch.cuda.stream(torch.cuda.Stream()):
        probes=[Kernel(Post(128,4,4,v)) for v in ('fma','separate','residual_first')]
        ys=inputs(65,122103)
        want=stock(*ys)
        for f in probes:
            name=f.artifact.module.program.order
            out['reference'][name]=diff(f(*ys),want)
        print('rounding',out['reference'],flush=True)
        order=min(out['reference'], key=lambda k:out['reference'][k]['different'])
        if out['reference'][order]['different']:
            raise RuntimeError("no exact FP32 ordering")
        with ThreadPoolExecutor(4) as pool:
            fs=list(pool.map(Kernel,candidates(order,extended)))
        out['artifacts']=list(map(report,fs))
        for n in (1,4,16,64,256,512,2048):
            data=inputs(n,314+n,True)
            y=stock(*data)
            assert all(torch.equal(f(*data),y) for f in fs)
            times=timed([stock]+fs,data,1043+n)
            med=list(map(median,times))
            best=min(range(len(fs)),key=lambda j:med[j+1])
            out['calibration'][str(n)]=dict(samples=times,selected=best)
            print('fit',n,best,round(med[0],3),round(med[best+1],3),flush=True)
        for n in (1,2,4,7,8,12,16,24,32,63,64,128,255,256,257,512,1024,2048,3072,4096):
            bucket=min((1,4,16,64,256,512,2048),key=lambda t:max(n/t,t/n))
            selected=out['calibration'][str(bucket)]['selected']
            f=fs[selected]
            inp=inputs(n,3977+n,True)
            for example in [inp,inputs(n,3341+n)]:
                assert torch.equal(f(*example),stock(*example))
            times=timed([stock,f],inp,5656+n,15)
            ratio=median(times[0])/median(times[1])
            out['audit'][str(n)]=dict(bucket=bucket,selected=selected,samples=times,ratio=ratio)
            print('hold',n,selected,round(median(times[0]),3),round(median(times[1]),3),round(ratio,3),flush=True)
    Path('wide.json' if extended else 'post.json').write_text(json.dumps(out,indent=1,allow_nan=False))
    print('OK')


if __name__=='__main__':
    main()
