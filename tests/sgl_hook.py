"""Exercise the installed wrapper inside CUDA graphs with new independent data."""
import torch
from sgl_post import inputs,mhc,stock


@torch.inference_mode()
def main():
    assert hasattr(mhc.mhc_post,'mc_native')
    mhc.is_dsa_prefill_cp_interleave=lambda:False  # no server state in this unit test
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in (1,2,4,8,12,16,29,32,64,128,255,256,257,512,1024,2048,3072,4096):
            example=inputs(n,n+77777,True)
            target=stock(*example)
            for rep in range(2):
                v=mhc.mhc_post(*example)
                assert torch.equal(v,target)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                v=mhc.mhc_post(*example)
            for seed in (10001,20002,30003):
                for a,b in zip(example,inputs(n,n+seed,False)):
                    a.copy_(b)
                g.replay()
                assert torch.equal(v,stock(*example)),n
        print("graph checks passed")


if __name__=='__main__':
    main()
