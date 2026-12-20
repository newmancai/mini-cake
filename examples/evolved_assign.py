"""H200 BF16 Euclidean nearest-centroid Assign. Run with an installed wheel."""
import argparse
import json

import torch
from minicake.runtime import Session
from minicake_evolve.runtime import CalibratedAssign
from minicake_evolve.pricing import rank


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--shape",type=int,nargs=4,default=[2,129,128,112],metavar=("B","N","K","D"))
    cli.add_argument("--no-single",action="store_true",help="Use the calibrated legacy portfolio")
    args=cli.parse_args()
    q=tuple(args.shape)
    b,n,k,d=q
    device=torch.device("cuda",0)
    desc=torch.cuda.get_device_properties(device)
    if desc.name!="NVIDIA H200" or desc.multi_processor_count!=132:
        raise RuntimeError("The supplied price table was fitted on 132-SM H200")
    if b*n*k>100_000_000:
        raise ValueError("Keep the dense verification example below 100M distances")
    api=CalibratedAssign(Session(limit=4<<20),enable_single=not args.no_single)
    torch.manual_seed(200)
    x=torch.randint(-3,4,(b,n,d),device=device,dtype=torch.int32).bfloat16()
    c=torch.randint(-3,4,(b,k,d),device=device,dtype=torch.int32).bfloat16()
    y=torch.empty((b,n),device=device,dtype=torch.int32)
    target=(c.double().square().sum(-1)[:,None]-2*torch.bmm(x.double(),c.double().transpose(1,2))).argmin(-1)
    # Recompute sq after the centroids change. The automatic version accepts api(x,c,out=y).
    sq=api.compute_norms(c,out=torch.empty((b,k),device=device,dtype=torch.float32))
    assert torch.equal(api(x,c,c_sq=sq,out=y),target)
    selected=api.current(device,q)
    # The prepared binding retains these exact tensor addresses and the current stream.
    prepared=api.prepare(x,c,sq,y)
    y.fill_(-1)
    assert torch.equal(prepared(),target)
    info={"shape":q,"dynamic":selected,"prepared":api.plan(q).code,"reason":api.plan(q).reason}
    if api.plan(q).reason=="calibrated-graph":
        for mode in ["live","graph"]+(["cold"] if k<=128 else []):
            entries=rank(q,132,desc.name,mode=mode,enable_single=not args.no_single)
            info[mode]=[{key:getattr(e,key) for key in ("code","us","workspace","launches","regime","bucket","components")}
                        for e in entries[:3]]
            if mode=="cold":
                # Only request this plan for known cold-L2 use. It is never inferred from a call.
                code=api.plan(q,"cold").code
                forced=api.fixed(x,c,sq,y,code)
                y.fill_(-1)
                assert torch.equal(forced(x,c,c_sq=sq,out=y),target)
    torch.cuda.synchronize()
    print(json.dumps({"verified":True,**info},ensure_ascii=False))


if __name__=="__main__":
    main()
