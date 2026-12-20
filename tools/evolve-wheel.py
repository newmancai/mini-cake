"""Import only the wheel in a temporary directory. No original source on sys.path."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import hashlib
import json
import sys


def rejects(f):
    try:
        f()
    except (ValueError, TypeError, RuntimeError):
        return
    raise AssertionError("invalid call accepted")


def smoke():
    import torch
    from minicake.runtime import Session
    from minicake_evolve.pricing import rank
    from minicake_evolve.runtime import CalibratedAssign
    from minicake_host.kmeans import RowNorm,norm_program
    torch.set_num_threads(4)
    session=Session(limit=4<<20)
    api=CalibratedAssign(session,cache_size=3,max_streams=2)
    device=torch.device("cuda",0)
    current=torch.cuda.current_stream()
    streams=[torch.cuda.Stream(),torch.cuda.Stream()]
    torch.manual_seed(72021)
    checks=0
    results=[]
    for i,d in enumerate(range(16,513,16)):
        b,n,k=2,129,519
        q=(b,n,k,d)
        x=torch.randint(-2,3,(b,n,d),device=device,dtype=torch.int32).bfloat16()
        c=torch.randint(-2,3,(b,k,d),device=device,dtype=torch.int32).bfloat16()
        c[:,-1].copy_(c[:,0])
        x[:,0].copy_(c[:,0])
        xc,cc=x.cpu().double(),c.cpu().double()
        expected=(cc.square().sum(-1)[:,None]-2*torch.bmm(xc,cc.transpose(1,2))).argmin(-1).int().cuda()
        sq=cc.square().sum(-1).float().cuda()
        out=torch.full_like(expected,-1)
        assert torch.equal(api.compute_norms(c),sq)
        assert torch.equal(api(x,c,out=out),expected)
        assert torch.equal(api(x,c,c_sq=sq,out=out),expected)
        fn=api.prepare(x,c,sq,out)
        assert torch.equal(fn(),expected)
        g=torch.cuda.CUDAGraph()
        g.capture_begin()
        fn()
        g.capture_end()
        out.fill_(-1)
        g.replay()
        assert torch.equal(out,expected)
        entries=rank(q,132,"NVIDIA H200",budget=0)
        assert all(item.workspace==0 and item.code.endswith("/1") for item in entries)
        assert len(api._norms)<=3 and len(api._arena)<=2 and len(api._plans)<=3
        copies=[]
        for j,stream in enumerate(streams):
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                rejects(fn)
                other_c=c.roll(j+1,dims=1).contiguous()
                buf=torch.empty_like(out)
                api(x,other_c,out=buf)
                copies.append((other_c,buf))
        for stream,(other_c,buf) in zip(streams,copies):
            current.wait_stream(stream)
            cd=other_c.cpu().double()
            ref=(cd.square().sum(-1)[:,None]-2*torch.bmm(xc,cd.transpose(1,2))).argmin(-1).int()
            assert torch.equal(buf.cpu(),ref)
        checks+=7
        results.append(api.current(device,q))
    # Verify both physical buckets, descriptor re-encoding, and the full 16..512 feature domain.
    from minicake_evolve.single import SingleTile,Single,verify
    from dataclasses import replace
    from minicake.core.ir import Role
    checked=0
    chosen=Counter()
    for d in range(16,513,16):
        for k in (64,65,128):
            small=(2,127,k,d)
            px=x[:,:127,:d].contiguous()
            pc=c[:,:k,:d].contiguous()
            exact=pc.cpu().double()
            sqc=exact.square().sum(-1).float().cuda()
            target=(exact.square().sum(-1)[:,None]-2*torch.bmm(px.cpu().double(),exact.transpose(1,2))).argmin(-1).int().cuda()
            z=torch.full_like(target,-1)
            cold=api.plan(small,"cold")
            for m in ["cold","graph","live"]:
                entries=rank(small,132,"NVIDIA H200",mode=m)
                assert api.plan(small,m).code==entries[0].code
                assert all(v.us>0 and v.model_us>0 and v.launches==1 and not v.workspace for v in entries)
                assert all(abs(sum(t[1] for t in v.components)-v.model_us)<1e-7 for v in entries)
                assert all(v.code!="one/1" for v in rank(small,132,"NVIDIA H200",enable_single=False,mode=m))
                chosen[m+"/"+entries[0].code]+=1
            fixed=api.fixed(px,pc,sqc,z,cold.code)
            single=api.fixed_prepare(px,pc,sqc,z,"one/1")
            warm=api.prepare(px,pc,sqc,z)
            for fn in (lambda:api(px,pc,c_sq=sqc,out=z),lambda:api(px,pc,out=z),
                       lambda:fixed(px,pc,c_sq=sqc,out=z),single,warm):
                z.fill_(-1)
                assert torch.equal(fn(),target)
            graph=torch.cuda.CUDAGraph()
            graph.capture_begin()
            single()
            graph.capture_end()
            z.fill_(-1)
            graph.replay()
            assert torch.equal(z,target)
            checked+=6
    # Assert the 128/129 transition. Boundaries that used to generate negative estimates now have a positive price.
    for g in range(1,133):
        for m in ["live","graph","cold"]:
            e=rank((1,g*128-1,128,112),132,"NVIDIA H200",mode=m)
            assert len(e)==4 and all(x.us>0 for x in e)
    assert not any(v.code=="one/1" for v in rank((2,127,129,112),132,"NVIDIA H200"))
    extra=[lambda:api.plan((1,128,129,112),"cold"),
           lambda:api.fixed(x,c,sq,out,"one/1"),
           lambda:api.fixed_prepare(x,c,sq,out,"one/1"),
           lambda:CalibratedAssign(session,enable_single=1),
           lambda:verify(Single(replace(SingleTile(),centers=Role("load_c",(0,))),small)),
           lambda:verify(Single(replace(SingleTile(),issue=()),small)),
           lambda:rank(small,132,"NVIDIA H200",mode="automatic"),
           lambda:verify(Single(SingleTile(),small,2))]
    for f in extra:
        rejects(f)
    # Explicit unsupported-device/shape and fallback behavior.
    invalid=[lambda:rank(q,132,"NVIDIA H100"),lambda:rank(q,120,"NVIDIA H200"),
             lambda:rank((1,1,1,528),132,"NVIDIA H200"),
             lambda:rank(q,132,"NVIDIA H200",budget=-1),
             lambda:api.compute_norms(c.transpose(1,2)),lambda:api.compute_norms(c.float()),
             lambda:api.compute_norms(c,out=sq[:,:-1]),lambda:api.compute_norms(c,out=c.view(torch.float32).flatten()[:b*k].view(b,k)),
             lambda:api(x,c,c_sq=sq,out=out.long()),lambda:api(x,c,c_sq=sq,out=sq.view(torch.int32).flatten()[:b*n].view(b,n)),
             lambda:api.compute_norms(c[...,:0]),lambda:norm_program(RowNorm(10,513)),
             lambda:norm_program(RowNorm(0,64)),lambda:api.fixed(x,c,sq,out,"slab3/8")]
    for f in invalid:
        rejects(f)
    # Exercise the library's uncalibrated-input path with actual buffers.
    q=(9,129,193,352)
    assert api.plan(q).reason=="no-calibration"
    x=torch.zeros((9,129,352),device=device,dtype=torch.bfloat16)
    c=torch.ones((9,193,352),device=device,dtype=torch.bfloat16)
    out=torch.full((9,129),-1,device=device,dtype=torch.int32)
    assert torch.count_nonzero(api(x,c,out=out)).item()==0
    torch.cuda.synchronize()
    return dict(widths=len(results),checks=checks,small_checks=checked,small_picks=dict(chosen),rejects=len(invalid)+len(extra),histogram=dict(Counter(results)),fallback=True)


def main():
    wheel=Path(sys.argv[1]).resolve()
    with TemporaryDirectory() as tmp:
        with ZipFile(wheel) as z:
            names=[n for n in z.namelist() if n.startswith(("minicake/","minicake_family/","minicake_host/","minicake_evolve/"))]
            assert len(names)==86 and "minicake_evolve/single.cu.in" in names and not any(n.endswith(".so") for n in z.namelist())
            z.extractall(tmp)
        sys.path.insert(0,tmp)
        import torch
        import minicake,minicake_family,minicake_host,minicake_evolve
        for pkg in (minicake,minicake_family,minicake_host,minicake_evolve):
            assert Path(pkg.__file__).is_relative_to(tmp)
        with torch.cuda.stream(torch.cuda.Stream()):
            data=smoke()
        print(json.dumps(dict(wheel=hashlib.sha256(wheel.read_bytes()).hexdigest(),**data)))


if __name__=="__main__":
    main()
