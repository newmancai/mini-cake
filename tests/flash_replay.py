"""Measure decode on real activations held entirely on-device. Never save activation tensors."""
from statistics import median
from .flash_kda import check,oracle
from .cake_span import Activity
import torch


def replay(samples, kernel):
    from fla.ops.kda import fused_recurrent_kda
    def fla(q,k,v,g,b,s):
        return fused_recurrent_kda(q,k,v,g,b,initial_state=s,
                                   output_final_state=True,use_qk_l2norm_in_kernel=True)
    comparisons=[]
    for args,keys,ok in samples:
        assert ok and 'input_ids' in keys
        with torch.cuda.device(args[0].device):
            target=oracle(*args)
            comparisons.append(dict(cake=check(kernel(*args),target),fla=check(fla(*args),target)))
    print('FP64 checks',len(comparisons),flush=True)
    args=samples[0][0]
    assert args[0].device.index==0
    graphs={}
    raw={'fla':[], 'cake':[]}
    names={}
    with torch.cuda.device(0),torch.cuda.stream(torch.cuda.Stream(device=0)):
        for name,fun in [('fla',fla),('cake',kernel)]:
            for _ in range(4):
                fun(*args)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                x=fun(*args)
            graph.replay()
            graphs[name]=(graph,x)
        timer=Activity()
        with timer:
            for j in range(8):
                for name in (('cake','fla') if j%2 else ('fla','cake')):
                    block=timer.measure(graphs[name][0].replay,count=16,warm=3)
                    raw[name].extend(block['span_ns'])
                    names[name]=[list(timer.names)[v[0]] for v in block['activities'][0]]
    print('CUPTI graph replay ns', {k:median(v) for k,v in raw.items()},flush=True)
    return dict(comparisons=comparisons,layer=0,cold_ns=raw,names=names)
