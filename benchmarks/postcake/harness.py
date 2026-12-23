"""Page-64 single-cache P sweep from FlashInfer #5959. No model service."""
from pathlib import Path
from hashlib import sha256
from statistics import median,geometric_mean
import json,math,sys,time
import torch
import os, ctypes as ct, subprocess, importlib.util
from unittest.mock import patch
from benchmarks import activity

def preflight():
    if not __debug__: raise RuntimeError('Run without -O')
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not visible or ',' in visible or torch.cuda.device_count()!=1:
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES to exactly one allocated RTX 5090 before starting')
    gpu=torch.cuda.get_device_properties(0)
    assert 'RTX 5090' in gpu.name and gpu.multi_processor_count==170
    return dict(device=gpu.name,sm=gpu.multi_processor_count,torch=torch.__version__,cuda=torch.version.cuda)

def recorder():
    src=Path(__file__).resolve().parents[1]/'cake_cupti.cu'
    out=Path('results/postcake/cupti.so')
    out.parent.mkdir(exist_ok=True,parents=True)
    lib=Path(os.environ.get('CUDA_HOME','/usr/local/cuda'))/'lib64'
    subprocess.run(['nvcc','-O3','-std=c++17','-arch=sm_120','--shared','-Xcompiler=-fPIC',
                    str(src),'-lcupti','-Xlinker=-rpath','-Xlinker='+str(lib),'-o',str(out)],check=True)
    return ct.CDLL(str(out.resolve()))

def Activity(factory):
    with patch.object(activity,'build',factory):
        return activity.Activity()

def clean(timer):
    torch.cuda.synchronize()
    n=timer.lib.mc_read(timer.records,len(timer.records))
    if n<0: activity.ok(n)


D=512
POOL=1<<20
PIN="076a58d6e7f79a5efcc28c19c8ee8af6656b56de1124d243ff18ddeefb026617"


def start():
    info=preflight()
    torch.backends.cuda.matmul.allow_tf32=False
    path=Path(os.environ.get('POSTCAKE_BENCH','upstream/bench.py'))
    if sha256(path.read_bytes()).hexdigest()!=PIN: raise ValueError('Unexpected FlashInfer benchmark')
    import flashinfer as fi
    spec=importlib.util.spec_from_file_location('pinned_bench',path)
    bench=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    info.update(flashinfer=fi.__version__,benchmark=PIN)
    assert fi.__version__=="0.7.6.post1"
    torch.manual_seed(42)
    pool=bench._pool(POOL,64,42)
    assert pool.is_contiguous() and pool.dtype==torch.uint8 and pool.numel()==POOL*384
    return info,bench,pool


def cases(bench,pool,rows,seed=42):
    # Preserve the benchmark's query RNG stream independently of the CUPTI eviction buffer.
    gen=torch.Generator(device="cuda").manual_seed(seed)
    for t,h,k in rows:
        ids=bench._request_indices(t,k,POOL,seed+7)
        q=(torch.randn(t,h,D,device="cuda",dtype=torch.bfloat16,generator=gen)/10.).clamp(-1,1)
        y=torch.empty_like(q)
        lse=torch.empty((t,h),device="cuda",dtype=torch.float32)
        yield (t,h,k),(q,pool,ids,y,lse)


def official(bench,tensors):
    q,pool,ids,y,lse=tensors
    t,h,_=q.shape
    k=ids.size(1)
    chunks=bench.cake_sparse_mla_sm120_dsv4_nvfp4_num_chunks(k,0)
    mid=torch.empty((t,h,chunks,D),dtype=q.dtype,device=q.device)
    extra=torch.empty((t,h,chunks),dtype=torch.float32,device=q.device)
    def create(b):
        wrapper=bench.flashinfer.mla.SparseMLASm120Wrapper(kv_cache_format="nvfp4",backend=b,device=q.device)
        return lambda: wrapper.run(q,pool,ids,y,D**-0.5,out_lse=lse,mid_out=mid,mid_lse=extra)
    plan=bench.cake_sparse_mla_sm120_dsv4_nvfp4_select_kernel(
        num_tokens=t,num_heads=h,topk=k,extra_topk=0,num_sms=170)
    return {"native":create("sparse"),"cake":create("cake")},str(plan)


def unpack(packed,scales):
    lut=torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],device="cuda")
    f=lut[torch.stack((packed&15,packed>>4),-1).long()].reshape(-1,448)
    return (f.view(-1,28,16)*scales.contiguous().view(torch.float8_e4m3fn).float().view(-1,28,1)).view(-1,448)


def reference(tensors):
    import flashinfer as fi
    q,pool,ids,_,_=tensors
    t,h,_=q.shape
    k=ids.size(1)
    count=((t+2047)//2048)*65536
    assert ids.amin()>=0 and ids.amax()<count
    # Pool packs 64 rows first then 64 scale footers per page.
    pages=pool[:count//64].view(-1,64*384)
    unpacked=torch.empty((count,D),device="cuda")
    for i,p in enumerate(pages.split(256)):
        body=p[:,:64*352].reshape(-1,352)
        scale=p[:,64*352:].reshape(-1,32)
        v=unpacked[i*16384:i*16384+len(body)]
        v[:,:448]=unpack(body[:,:224],scale[:,:28])
        v[:,448:]=body[:,224:].contiguous().view(torch.bfloat16)
    ref=torch.empty_like(q)
    logz=torch.empty((t,h),device=q.device)
    one=torch.ones(1,device="cuda")
    for start in range(0,t,128):
        sl=slice(start,start+128)
        x=q[sl].float()
        pack,sc=fi.nvfp4_kv_quantize(q[sl,:,:448].reshape(-1,448).contiguous(),one)
        x[:,:,:448]=unpack(pack,sc).reshape(-1,h,448)
        kv=unpacked.index_select(0,ids[sl].flatten()).view(-1,k,D)
        scores=torch.bmm(x,kv.transpose(1,2))*(D**-0.5)
        z=torch.logsumexp(scores,dim=-1)
        logz[sl]=z*math.log2(math.e)
        ref[sl]=torch.bmm(torch.exp(scores-z.unsqueeze(-1)),kv)
    return ref,logz


def validate(tensors,calls,ref):
    y,lse=tensors[-2:]
    report={}
    for name,fn in calls.items():
        y.fill_(float("nan"));lse.fill_(float("nan"))
        fn()
        row={}
        for label,a,b,tol in [("out",y,ref[0],.05),("lse",lse,ref[1],.02)]:
            peak=err=denom=normalized=0.
            for x,z in zip(a.split(128),b.split(128)):
                delta=(x.float()-z.float()).abs()
                assert torch.isfinite(delta).all(),(name,label)
                peak=max(peak,float(delta.amax()))
                normalized=max(normalized,float((delta/(tol+tol*z.float().abs())).amax()))
                err+=float(delta.square().sum())
                denom+=float(z.float().square().sum())
            row[label]=[peak,math.sqrt(err/max(1.e-16,denom)),normalized]
            assert normalized<=1,(name,label,row)
        report[name]=row
    return report


def measure(timer,calls,groups=4,repeat=2):
    order=list(calls)
    values={n:[] for n in order}
    names={}
    for fn in calls.values():
        for _ in range(3): fn()
    torch.cuda.synchronize()
    with timer:
        clean(timer)
        for g in range(groups):
            seq=order if g%2==0 else order[::-1]
            if len(order)>2 and g//2:
                z=(g//2)%len(order)
                seq=seq[z:]+seq[:z]
            series=seq*(2*repeat)
            for name in series:
                timer.flush_l2()
                torch.cuda.synchronize()
                calls[name]()
                torch.cuda.synchronize()
            torch.cuda.synchronize()
            n=timer.lib.mc_read(timer.records,len(timer.records))
            assert n>0,n
            buckets=[]
            for r in timer.records[:n]:
                sym=r.name.decode()
                if "mc_evict_l2" in sym:
                    buckets.append([])
                else:
                    buckets[-1].append((r.start,r.end,sym))
            assert len(buckets)==len(series),(len(buckets),len(series))
            for name,rows in zip(series,buckets):
                assert rows
                syms=[r[2] for r in rows]
                assert names.setdefault(name,syms)==syms,(name,syms)
                total=end=0
                for lo,hi,_ in rows:
                    total+=max(0,hi-max(lo,end))
                    end=max(end,hi)
                values[name].append(total/1000.)
    return dict(names=names,us=values,p50={n:median(v) for n,v in values.items()})
