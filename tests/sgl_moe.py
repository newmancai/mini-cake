"""Auxiliary TP4-local synthetic MoE scheduling, using SGLang's unmodified API."""
from pathlib import Path
import json
import sys
from statistics import median
from random import Random
from time import perf_counter
import torch,os
from sglang.srt.server_args import ServerArgs
from sglang.srt.runtime_context import publish
args=ServerArgs(model_path=os.environ["W"],tp_size=4,context_length=8192,disable_multimodal=True,kv_cache_dtype='bfloat16',dsa_prefill_backend="tilelang",dsa_decode_backend="tilelang")
publish(args,role="scheduler")
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils import fused_experts,override_config
from sglang.srt.layers.moe.topk import StandardTopKOutput
D=4096;H=512;E=289
torch.manual_seed(532)
torch.set_default_device('cuda')
cfg=MoeRunnerConfig(num_experts=E,num_local_experts=E,hidden_size=D,intermediate_size_per_partition=H,top_k=9,num_fused_shared_experts=1,params_dtype=torch.bfloat16,inplace=True,swiglu_limit=10.)
def weight(n,k):
    return (torch.randn((E,n,k),dtype=torch.bfloat16)*18).to(torch.float8_e4m3fn),0.0005+torch.rand(E,n//128,k//128)*0.0005
wu,su=weight(1024,D)
wd,sd=weight(D,H)
def example(m):
    x=torch.randn((m,D),dtype=torch.bfloat16)
    logits=torch.randn(m,E-1)
    values,indices=logits.topk(8,dim=-1)
    out=StandardTopKOutput(torch.cat([values.softmax(-1),torch.ones((m,1))],-1),torch.cat([indices,torch.full((m,1),E-1,dtype=torch.long)],-1).int(),logits)
    return x,out
def op(x,r):
    return fused_experts(x.clone(),wu,wd,r,cfg,use_fp8_w8a8=True,w1_scale=su,w2_scale=sd,block_shape=[128,128])

from sglang.srt.layers.moe.moe_runner.triton_utils import get_config_file_name,try_get_optimal_moe_config
import triton


def choices():
    # The same BLOCK_SIZE_M must sort both projections. FP8 groups are 128x128.
    for m,n,w,s,g in ((16,64,4,3,1),(16,128,4,3,1),(32,64,4,3,1),(32,128,4,3,1),
                      (64,64,4,3,1),(64,128,4,3,1),(16,32,2,3,1),(16,64,2,3,1),
                      (16,128,4,4,1),(32,128,4,4,1),(16,64,4,4,1),(32,64,4,4,1),
                      (16,64,4,3,16),(16,128,4,3,16)):
        assert 128%n==0 and m in (16,32,64)
        yield dict(BLOCK_SIZE_M=m,BLOCK_SIZE_N=n,BLOCK_SIZE_K=128,GROUP_SIZE_M=g,
                   num_warps=w,num_stages=s)


def test(configs,n,seed,reps):
    torch.manual_seed(seed)
    data=[example(n) for _ in range(8)]
    truth=[op(*a) for a in data]
    records=[]
    results=[]
    for i,config in enumerate(configs):
        start=perf_counter()
        with override_config(config):
            y=op(*data[0])
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                ys=[op(*a) for a in data]
            g.replay()
            delta=torch.stack([(a!=b).sum() for a,b in zip(ys,truth)]).sum().item()
            assert not i==0 or delta==0
            records.append(g)
            results.append(dict(warm_s=perf_counter()-start,different=delta,us=[]))
    rng=Random(seed)
    for j in range(reps+2):
        for i in rng.sample(range(len(records)),len(records)):
            a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(3):
                records[i].replay()
            b.record()
            b.synchronize()
            if j>=2:
                results[i]["us"].append(a.elapsed_time(b)*1000/24)
    return results


def time_of(row):
    return median(row["us"])


@torch.inference_mode()
def main():
    assert not os.environ.get('SGLANG_MOE_CONFIG_DIR')
    assert 'H200' in torch.cuda.get_device_name() and torch.cuda.device_count()==1
    extend='--extend' in sys.argv
    native=try_get_optimal_moe_config(wu.shape,wd.shape,9,'fp8_w8a8',1,block_shape=[128,128])
    configs=[None]+[c for c in choices() if not extend or c['num_warps']==4]
    print('stock',native)
    report=dict(stock=native,configs=configs,fit={},audit={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in ((512,3072,4096) if extend else (1,8,16,32)):
            rows=test(configs,n,3328+n,9)
            best=min((i for i,r in enumerate(rows) if not r["different"]),key=lambda k:time_of(rows[k]))
            report['fit'][n]=dict(selected=best,rows=rows)
            print("fit",n,best,[(round(time_of(r),1),r["different"]) for r in rows])
        picked={}
        for n in ((128,256,512,1024,2048,3072,3584,4096) if extend else (1,2,4,8,12,16,24,32,64)):
            b=min(report["fit"],key=lambda k:max(n/k,k/n))
            idx=report["fit"][b]["selected"]
            r=test([None,configs[idx]],n,7844+n,15)
            ratio=time_of(r[0])/time_of(r[1])
            passed=ratio>1.04 and not r[1]['different']
            print('audit',n,idx,round(time_of(r[0]),2),round(time_of(r[1]),2),round(ratio,3),r[1]["different"],passed)
            report["audit"][n]=dict(bucket=b,selected=idx,ratio=ratio,accepted=passed,rows=r)
            if passed:
                picked[n]=configs[idx]
        # Native guards at adjacent sizes. The upstream loader chooses nearest M.
        table={m:native for k in picked for m in (k-1,k+1) if m>=1}
        if extend:
            prev=json.loads(Path('moe.json').read_text())
            assert prev['stock']==native
            table.update({int(k):v for k,v in prev['table'].items()})
        table.update(picked)
        report["table"]=table
        Path('moelarge.json' if extend else 'moe.json').write_text(json.dumps(report,allow_nan=False))
        if picked:
            fname=get_config_file_name(E,H,'fp8_w8a8',[128,128])
            root=Path("moe_multi/configs" if extend else "moe_configs/configs")/("triton_"+triton.__version__.replace(".","_"))
            root.mkdir(parents=True,exist_ok=True)
            (root/fname).write_text(json.dumps(table,sort_keys=True,indent=2))
            print(root/fname)
    print('OK')


if __name__=="__main__":
    main()
