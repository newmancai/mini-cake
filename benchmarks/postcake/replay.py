"""Synthetic hot replay, rotating KV windows and mixed effective lengths. No model server."""
import ctypes as ct
import json, sys
from statistics import median
from time import perf_counter_ns
import torch
from .harness import start, cases, official
from .build import OUT
from .bench import bind
from flashinfer.mla._sparse_mla_sm120 import _cake_dsv4_nvfp4 as api

def full(which, ts, lens, sink, order, evict):
    t,h,_=ts[0].shape
    k=ts[2].size(1)
    fn=ct.CDLL(str((OUT/which/f'stress{h}.so').resolve())).test
    fn.argtypes=[ct.c_void_p]*7+[ct.c_int]*4+[ct.c_void_p]
    args=[x.data_ptr() if x is not None else None for x in (*ts,lens,sink)]
    def run():
        err=fn(*args,t,k,order,evict,torch.cuda.current_stream().cuda_stream)
        if err: raise RuntimeError((which,err))
    return run

def capture(fn, y, lse, ref):
    fn()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    y.fill_(float('nan'))
    lse.fill_(float('nan'))
    graph.replay()
    assert torch.equal(y.view(torch.int16),ref[0].view(torch.int16))
    assert torch.equal(lse.view(torch.int32),ref[1].view(torch.int32))
    return graph

def sample(arms,ids=None,reverse=False):
    # Same number of synchronous call boundaries per arm. The scan is intentionally
    # outside the graph and included in the synchronized wall-clock measurement.
    keys=list(arms)
    if reverse: keys.reverse()
    samples={key:[] for key in keys}
    for cycle in range(12):
        for key in (keys if cycle%2==0 else keys[::-1]):
            graphs=arms[key]
            torch.cuda.synchronize()
            start_ns=perf_counter_ns()
            for i in range(16):
                if key=='scan':
                    assert ids.amin().item()>=0
                graphs[i%len(graphs)].replay()
            torch.cuda.synchronize()
            if cycle>=2:
                samples[key].append((perf_counter_ns()-start_ns)/16000)
    return samples

@torch.inference_mode()
def run(reverse=False):
    info,bench,pool=start()
    rows=[]
    for seed in ([10859,12101,13963] if reverse else [8041,8539,9277]):
        shapes=[(t,h,k) for t in (128,512,2048) for h in (64,128) for k in (128,512)]
        if (seed in (8539,12101)) != reverse: shapes.reverse()
        for (t,h,k),ts in cases(bench,pool,shapes,seed):
            q,_,ids,y,lse=ts
            args=dict(num_tokens=t,num_heads=h,topk=k,num_sms=170)
            assert api.cake_sparse_mla_sm120_dsv4_nvfp4_select_kernel(**args)=='prefill'
            assert api.cake_sparse_mla_sm120_dsv4_nvfp4_plan_prefill(**args)==4
            order=int(api.cake_sparse_mla_sm120_dsv4_nvfp4_plan_prefill_grid_head_blocks_first(head_tiles=4,topk=k,num_tokens=t))
            evict=int(api.cake_sparse_mla_sm120_dsv4_nvfp4_plan_prefill_q_evict_first(num_tokens=t))
            assert ids.min()>=0 and ids.max()<65536
            for profile in ('repeat','rotate','mixed'):
                keep=[]
                arms={'original':[],'modified':[]}
                for j in range(4 if profile=='rotate' else 1):
                    indices=ids+j*65536
                    data=(q,pool,indices,y,lse)
                    lens=sink=None
                    if profile=='mixed':
                        indices[:,::11]=-1
                        lens=torch.randint(1,k+1,(t,),device='cuda',dtype=torch.int32)
                        lens[::23]=0
                        sink=torch.randn(h,device='cuda')
                    keep.append((data,lens,sink))
                    if lens is None:
                        official(bench,data)[0]['cake']()
                    else:
                        wrapper=bench.flashinfer.mla.SparseMLASm120Wrapper(kv_cache_format='nvfp4',backend='cake',device=q.device)
                        wrapper.run(q,pool,indices,y,512**-.5,topk_length=lens,attn_sink=sink,out_lse=lse)
                    ref=(y.clone(),lse.clone())
                    for key in arms:
                        arms[key].append(capture(full(key,data,lens,sink,order,evict),y,lse,ref))
                samples=sample(arms,reverse=reverse)
                row=dict(seed=seed,t=t,h=h,k=k,profile=profile,order=order,evict=evict,
                         bit_equal=True,samples=samples)
                if k==512 and profile=='repeat':
                    spec=capture(bind('routevalidearly',data,order,evict),y,lse,ref)
                    row['guard']=sample({'original':arms['original'],'trusted':[spec],'scan':[spec]},indices,reverse)
                print(seed,t,h,k,profile,round(median(samples['original'])/median(samples['modified']),4),flush=True)
                rows.append(row)
                del arms,keep
    with (OUT/('reverse.json' if reverse else 'replay.json')).open('x') as f:
        json.dump(dict(info=info,records=rows),f)

if __name__=='__main__':run('--reverse' in sys.argv)
