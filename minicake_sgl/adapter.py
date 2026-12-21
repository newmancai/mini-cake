"""Experimental process-local mHC Post replacement for one qualified environment."""
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import median
from .kernel import Kernel
from .post import Post, candidates


def routes(plan):
    allowed=candidates("residual_first",extended=True)
    if plan['reference']['residual_first']['different']!=0:
        raise ValueError("precision mismatch")
    for size,info in plan['audit'].items():
        n=int(size)
        if n<1 or n>4096:
            continue
        i=info['selected']
        if i!=plan['calibration'][str(info['bucket'])]['selected']:
            raise ValueError("unexpected audit choice")
        a,b=info['samples']
        if len(a)<15 or len(b)<15 or not median(a)>1.02*median(b)>0:
            continue
        record=plan['artifacts'][i]
        sched=Post(**record['schedule'])
        if sched not in allowed or record['stats']['spill']:
            continue
        yield n,i,sched,record


def install(module):
    import torch
    native=module.mhc_post
    try:
        plan=json.loads(Path(os.environ["MC_SGL_POST"]).read_text())
        if (plan['sglang'],plan['torch'],plan['tilelang'])!=(
                version('sglang'),torch.__version__,version('tilelang')):
            raise ValueError('version mismatch')
        kernels={}
        dispatch={}
        for n,i,s,record in routes(plan):
            if i not in kernels:
                kernel=Kernel(s)
                art=kernel.artifact
                if (art.module.digest!=record['source'] or
                        art.stats['sass_sha256']!=record['stats']['sass_sha256']):
                    raise ValueError("binary mismatch")
                kernels[i]=kernel
            dispatch[n]=kernels[i]
        if not dispatch:
            raise ValueError('no qualified schedules')
    except Exception as exc:
        print('MC_NATIVE',type(exc).__name__,str(exc)[:190],flush=True)
        return
    print('MC_READY',sorted(dispatch),flush=True)
    seen=set()

    def wrapped(x,residual,post_layer_mix,comb_res_mix):
        args=(x,residual,post_layer_mix,comb_res_mix)
        if not torch.is_grad_enabled() and not module.is_dsa_prefill_cp_interleave():
            n=x.shape[0]
            f=dispatch.get(n)
            if f is not None and f.accepts(*args):
                if n not in seen:
                    seen.add(n)
                    print('MC_ROUTE',n,flush=True)
                return f(*args)
        return native(*args)
    wrapped.mc_native=native
    module.mhc_post=wrapped
