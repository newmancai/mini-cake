"""Compile exported full translation units and compare masked, short and mixed lengths."""
from pathlib import Path
import ctypes as ct, sys, subprocess, json, hashlib
import torch
from .harness import start,cases
from .build import OUT
from .export import export

def compile_full(src,h,variant='exported'):
    work=OUT/variant
    work.mkdir(exist_ok=True)
    if variant!='original':
        export(src,work,h)
    else:
        from .build import PIN
        path=src/f'cake_sparse_mla_dsv4_nvfp4_prefill_h{h}.cu'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==PIN[h]

    file=work/f'stress{h}.cu'
    file.write_text(f'''
#include "cake_sparse_mla_dsv4_nvfp4_prefill_h{h}.cu"
using namespace cake_sm120_dsv4_nvfp4::h{h};
extern "C" int test(__nv_bfloat16* q,uint8_t* kv,int* ids,__nv_bfloat16* y,float* lse,
                    int* lengths,float* sink,int t,int k,cudaStream_t stream){{
    auto kernel=prefill_ht4::kernel_sm120_dsv4_nvfp4_sparse_mla_prefill_h{h}_ht4_io72_vio_gs;
    auto err=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,96896);
    if(err!=cudaSuccess)return err;
    prefill_ht4::kernel_sm120_dsv4_nvfp4_sparse_mla_prefill_h{h}_ht4_io72_vio_gs<<<dim3(t,{h//64}),384,96896,stream>>>(
        q,kv,ids,nullptr,nullptr,lengths,nullptr,sink,y,lse,t,k,0,64,24576,0,0,0.04419417382415922f,1.f,1,0);
    return cudaGetLastError();
}}
''')
    if variant!='exported':
        # Follow both flags chosen by FlashInfer. Same ABI and options on both sides.
        code=file.read_text().replace('int t,int k,cudaStream_t','int t,int k,int order,int evict,cudaStream_t')
        code=code.replace(f'<<<dim3(t,{h//64}),',f'<<<(order?dim3({h//64},t):dim3(t,{h//64})),')
        code=code.replace('1.f,1,0);','1.f,evict,order);')
        file.write_text(code)
    subprocess.run(['nvcc','-O3','-std=c++17','--use_fast_math','--expt-relaxed-constexpr',
                    '-gencode=arch=compute_120a,code=sm_120a','-Xcompiler=-fPIC','-I'+str(src),
                    '-w','-shared',str(file),'-o',str(file.with_suffix('.so'))],check=True)

@torch.inference_mode()
def test(small=False):
    info,b,pool=start()
    log=[]
    for h in [64,128]:
        so=OUT/f'exported/stress{h}.so'
        fn=ct.CDLL(str(so.resolve())).test
        fn.argtypes=[ct.c_void_p]*7+[ct.c_int]*2+[ct.c_void_p]
        wrapper=b.flashinfer.mla.SparseMLASm120Wrapper(kv_cache_format="nvfp4",backend="cake",device=pool.device)
        for k in [128,512]:
            t=17 if small else 769
            _,ts=next(cases(b,pool,[(t,h,k)],seed=9137+k))
            q,kv,ids,y,lse=ts
            chunks=b.cake_sparse_mla_sm120_dsv4_nvfp4_num_chunks(k,0)
            mid=torch.empty((t,h,chunks,512),dtype=q.dtype,device='cuda')
            extra=torch.empty((t,h,chunks),dtype=torch.float32,device='cuda')
            original=ids.clone()
            for variant in ('base','holes','var','sink'):
                ids.copy_(original)
                if variant!='base':
                    ids[:,2::5]=-1
                    ids[3::23,:]=-1
                lengths=sink=None
                if variant in ('var','sink'):
                    lengths=torch.randint(0,k+1,(t,),device='cuda',dtype=torch.int32)
                    lengths[:8]=torch.tensor([0,1,63,64,65,95,k-1,k],device='cuda')
                if variant=='sink':
                    sink=torch.randn(h,dtype=torch.float32,device='cuda')
                wrapper.run(q,kv,ids,y,512**-.5,out_lse=lse,mid_out=mid,mid_lse=extra,topk_length=lengths,attn_sink=sink)
                a,bz=y.clone(),lse.clone()
                for _ in range(2):
                    y.fill_(float('nan'));lse.fill_(float('nan'))
                    err=fn(*[x.data_ptr() if x is not None else None for x in (*ts,lengths,sink)],
                           t,k,torch.cuda.current_stream().cuda_stream)
                    assert err==0,err
                    assert torch.equal(y.view(torch.int16),a.view(torch.int16)) and torch.equal(lse.view(torch.int32),bz.view(torch.int32)),(t,h,k,variant)
                log.append(dict(t=t,h=h,k=k,case=variant,bit_equal=True,repeat=2))
                print(h,k,variant,'ok',flush=True)
    (OUT/('small.json' if small else 'stress.json')).write_text(json.dumps(log))

if __name__=='__main__':
    if sys.argv[1]=='pair':
        for key in ('original','modified'):
            for h in (64,128):compile_full(Path(sys.argv[2]),h,key)
    elif sys.argv[1]=='build':
        for h in (64,128):compile_full(Path(sys.argv[2]),h)
    else:test(sys.argv[1]=='small')
