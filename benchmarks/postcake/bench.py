"""Direct generated-source challenge. Single RTX 5090, cold L2 kernel timing."""
import ctypes as ct
import json,sys,hashlib
from pathlib import Path
from statistics import geometric_mean as gm
import torch
from .harness import start,cases,official,reference,validate,measure,Activity,recorder
from .build import OUT, MODES
TRAIN=[1024,3328]
HOLD=[897,1920,3713,5888]
SEEDS=[19763,25117,33641]

def bind(mode,tensors,order,evict):
    q,pool,ids,out,lse=tensors
    t,h,d=q.shape
    assert tuple(ids.shape)==(t,512) and d==512 and h in (64,128) and 0<t<=8192
    assert pool.numel()==384*(1<<20) and all(x.is_contiguous() for x in tensors)
    assert ids.dtype==torch.int32 and ids.max().item()<(1<<20)
    key=mode.split('-')[0]
    if key not in MODES and key!='exported': raise ValueError(key)
    if 'valid' in key: assert ids.min().item()>=0
    if '-swap' in mode: order=1-order
    if '-flip' in mode: evict=1-evict
    if key=='exported':
        assert order==0 and evict==1
        fn=ct.CDLL(str((OUT/f'exported/stress{h}.so').resolve())).test
        fn.argtypes=[ct.c_void_p]*7+[ct.c_int]*2+[ct.c_void_p]
        args=[x.data_ptr() for x in tensors]+[None,None,t,512]
        def full():
            err=fn(*args,torch.cuda.current_stream().cuda_stream)
            if err: raise RuntimeError(err)
        return full
    path=OUT/f'{key}{h}.so'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads(path.with_suffix('.json').read_text())['binary']
    fn=ct.CDLL(str(path.resolve())).launch
    fn.argtypes=[ct.c_void_p]*5+[ct.c_int]*3+[ct.c_void_p]
    args=[x.data_ptr() for x in tensors]+[t,order,evict]
    def run():
        err=fn(*args,torch.cuda.current_stream().cuda_stream)
        if err: raise RuntimeError((mode,err))
    return run

@torch.inference_mode()
def main(tag,modes):
    if not tag.replace('_','').isalnum() or not modes:
        raise ValueError('Specify a run name and at least one compiled variant')
    info,b,pool=start()
    from flashinfer import mla
    phase=tag.split('_')[0]
    timer=Activity(recorder)
    masked=phase=='mask'
    records=[]
    seeds=SEEDS if phase=='hold' else [3161]
    lengths=HOLD if phase=='hold' else [191,1536] if masked else TRAIN
    rows=[(n,h,512) for n in lengths for h in (64,128)]
    for rep,seed in enumerate(seeds):
        for (t,h,k),ts in cases(b,pool,rows if rep==0 else rows[::-1] if rep==1 else rows[4:]+rows[:4],seed):
            off,plan=official(b,ts)
            assert 'prefill' in plan
            order=int(mla.cake_sparse_mla_sm120_dsv4_nvfp4_plan_prefill_grid_head_blocks_first(head_tiles=4,topk=k,num_tokens=t))
            evict=int(mla.cake_sparse_mla_sm120_dsv4_nvfp4_plan_prefill_q_evict_first(num_tokens=t))
            if masked:
                ts[2][:,::7]=-1
                ts[2][::31,:]=-1
            calls={'cake':off['cake'],**{m:bind(m,ts,order,evict) for m in modes}}
            checks={}
            if not masked:
                checks=validate(ts,calls,reference(ts))
            y,lse=ts[-2:]
            calls['cake']()
            a,bz=y.clone(),lse.clone()
            bits={}
            for m,fn in calls.items():
                for _ in range(2):
                    y.fill_(float('nan'));lse.fill_(float('nan'))
                    fn()
                    bits[m]=[torch.equal(y.view(torch.int16),a.view(torch.int16)),
                             torch.equal(lse.view(torch.int32),bz.view(torch.int32))]
                    if not all(bits[m]):
                        raise ValueError((t,h,m,bits[m],(a.float()-y).abs().max().item(),(bz-lse).abs().max().item()))
            del a,bz
            # Capture all paths; replay always enters the same CUDA graph API.
            if tag!='train_one':
                replay={}
                for m,fn in calls.items():
                    g=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        fn()
                    y.fill_(float("nan"));lse.fill_(float("nan"))
                    g.replay()
                    if not replay: orig=(y.clone(),lse.clone())
                    assert torch.equal(y,orig[0]) and torch.equal(lse,orig[1]),m
                    replay[m]=g.replay
                calls=replay
                del orig
            keys=list(calls)
            keys=keys[rep:]+keys[:rep]
            rec=measure(timer,{k:calls[k] for k in keys},groups=6 if phase=='hold' else 4,repeat=2)
            assert len(rec['names']['cake'])==1 and 'ht4' in rec['names']['cake'][0]
            records.append(dict(t=t,h=h,k=k,seed=seed,order=order,evict=evict,bits=bits,checks=checks,**rec))
            print(t,h,order,evict,{n:round(v,2) for n,v in rec['p50'].items()},flush=True)
            del ts,off,fn,calls,y,lse
    with (OUT/(tag+'.json')).open('x') as file:
        json.dump(dict(info=info,records=records),file)
    for head in (64,128):
        print(head,{m:round(gm(x['p50']['cake']/x['p50'][m] for x in records if x['h']==head),5) for m in modes})

if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:])
