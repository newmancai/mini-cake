"""Supplement to the frozen model test. No selection or model-path change."""
import json
from pathlib import Path
from time import perf_counter
import torch
from .flash_mix import reference,time_graph
from .flash_kda import gpu
from minicake_kda.mixing import Normalize,Mixing


@torch.inference_mode()
def run():
    report=json.loads(Path("mix.json").read_bytes())
    op=Normalize(Mixing(**report["rows"][0]["match"]))
    torch.manual_seed(532)
    rows=[]
    with torch.cuda.stream(torch.cuda.Stream()):
        fn=torch.compile(reference,fullgraph=True,dynamic=False,backend="inductor")
        for tokens in (1,16,64):
            x=torch.randn(1,tokens,4,4,device='cuda').softmax(-1)+1e-6
            exp=reference(x)
            torch.cuda.synchronize()
            start=perf_counter()
            y=fn(x)
            torch.cuda.synchronize()
            cold=perf_counter()-start
            z=op(x)
            assert torch.equal(z,exp)
            torch.testing.assert_close(y,exp,rtol=1e-4,atol=5e-6)
            r=dict(n=tokens,inductor_max=float((exp-y).abs().max()),cake_max=float((exp-z).abs().max()),
                   inductor_first_s=cold,inductor_us=time_graph(fn,x),cake_us=time_graph(op,x),
                   torch_us=time_graph(reference,x))
            print(r,flush=True)
            rows.append(r)
    Path("inductor.json").write_text(json.dumps(dict(torch=torch.__version__,rows=rows),indent=2,allow_nan=False))


if __name__=='__main__':
    assert int(gpu().split(',')[-1])<128
    run()
