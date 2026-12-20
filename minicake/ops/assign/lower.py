"""One lowering of a checked Assign loop across widths, masks and partition counts."""
from pathlib import Path
from string import Template
from .ir import Schedule, MAX_AXIS, DIMS, layout, check_shape
from .schedule import bind, from_legacy, verify_binding
from ...core import tma_lower
from ...core.loop import check_loop
from ...primitives.wgmma import issue


def template(name,**kw):
    src = Path(__file__).with_name(name+".cu.in").read_text(encoding="utf8")
    return Template(src).substitute(kw)


def asm(op):
    return 'asm volatile("'+op+';":::"memory");'


def reduction(s):
    load = "norms[j]" if s.norm=="early" else "norms_at<KT>(sq,col,k)"
    score = "float u=fmaf(-2.f,acc[4*j+2*r],q.x), v=fmaf(-2.f,acc[4*j+2*r+1],q.y);"
    if s.score=="ptx_rn":
        score = '''float u,v;
                asm("fma.rn.f32 %0,%1,0fc0000000,%2;" : "=f"(u):"f"(acc[4*j+2*r]),"f"(q.x));
                asm("fma.rn.f32 %0,%1,0fc0000000,%2;" : "=f"(v):"f"(acc[4*j+2*r+1]),"f"(q.y));'''
    update = '''float z=fminf(u,v);
                int pos=col+(v<u);
                idx[r]=z<best[r]?pos:idx[r];
                best[r]=fminf(best[r],z);'''
    if s.minimum=="predicated":
        update = '''asm("{ .reg .pred p,q; "
                    "setp.lt.f32 p,%2,%0; min.f32 %0,%0,%2; @p mov.b32 %1,%4; "
                    "setp.lt.f32 q,%3,%0; min.f32 %0,%0,%3; @q mov.b32 %1,%5; }"
                    :"+f"(best[r]),"+r"(idx[r]):"f"(u),"f"(v),"r"(col),"r"(col+1));'''
    return f'''#pragma unroll
        for(int j=0;j<16;++j){{
            int col=tile*128+j*8+(t&3)*2;
            float2 q={load};
            #pragma unroll
            for(int r=0;r<2;++r){{
                {score}
                {update}
            }}
        }}'''


def cp_transport(mode,narrow,sliced):
    indices = "int r=u*lanes+t/width, j=t%width;"
    addr = "auto *from=reinterpret_cast<const uint4*>(src)+r*width+j;"
    if sliced:
        indices = "int r=u*lanes+(t>>(width==16?4:3)), j=t&(width-1);"
        addr = "const bf *from=src+r*D+j*8;"
    if mode=="slab32":
        indices = "int r=(u%4)*32+t/8, j=(u/4)*8+t%8;"
        addr = "const bf *from=src+r*D+j*8;"
    elif mode=="linear_bf16":
        indices = "int i=u*256+t, r=i/width, j=i%width;"
        addr = "const bf *from=src+8*i;"
    return template("copy",copy_indices=indices,full_address=addr,
                    extra=", int t" if narrow else "",
                    thread="" if narrow else "const int t = threadIdx.x;")


def direct_host(dims,shared):
    cases = []
    for d in dims:
        cases.append(f"    case {d}:")
        for nt,kt in [(False,False),(True,False),(False,True),(True,True)]:
            test = ("nt" if nt else "!nt")+" && "+("kt" if kt else "!kt")
            params=f"{d},{str(nt).lower()},{str(kt).lower()}"
            cases.append(f"        if({test}) return enqueue<{params}>(x,c,sq,labels,b,n,k,stream,prepare);")
        cases.append("        return cudaErrorInvalidValue;")
    return template("direct",cases="\n".join(cases),max_axis=MAX_AXIS,shared=shared)


def emit(s=Schedule(), dims=DIMS):
    """Compatibility path for the multi-D single-pass translation unit."""
    dims = tuple(sorted(set(dims)))
    if not dims:
        raise ValueError("no D variants requested")
    schedule = from_legacy(s)
    for d in dims:
        p = bind(schedule,(1,129,129,d))
        verify_binding(p)
    return _render(p,dims)


def emit_binding(p):
    verify_binding(p)
    return _render(p,(p.shape[3],))


def _render(p,dims):
    loop,e = p.schedule.loop,p.schedule.scores
    tma = loop.transfer=="tma3d"
    sliced = tma or p.parts!=1
    width = ((max(dims)+63)//64)*64
    cfg = check_loop(loop,width,e.norm)
    desc = cfg["descriptor"]
    roles = {r.name:r.warps for r in loop.roles}
    views = {v.name:v for v in loop.regions}
    depth = views["C"].stages
    narrow = any(len(roles[v.producer])<8 for v in views.values())
    dim = width if tma else max(dims)
    shared = cfg["shared"] if len(dims)==1 else f"{loop.extent.tiles}*((D+63)/64)*16384+{loop.extent.bytes}"
    def address(name):
        v = views[name].start
        return f"{v.tiles}*bytes+{v.bytes}"

    def slot(local):
        if depth==1:
            return "B"
        index = f"(({local})&1)" if depth==2 else f"(({local})%{depth})"
        return f"B+{index}*bytes"

    def copy(op):
        name = op.args[0]
        mask = "NT" if name=="X" else "KT"
        if name=="X":
            args = "A,x+base*D,n-start"
        elif op.index==0:
            args = "B,c+size_t(first)*(128*D),k-first*128" if sliced else "B,c,k"
        elif sliced:
            args = f"{slot('tile-first+1')},c+size_t(tile+1)*(128*D),k-(tile+1)*128"
        else:
            args = f"{slot('tile+1')},c+size_t(next)*D,k-next"
        stem = f"copy_tile<D,{mask}>({args}"
        if not narrow:
            call = stem+");"
        else:
            warps = roles[op.role]
            begin,lanes = warps[0]*32,len(warps)*32
            call = " ".join(f"{stem},t-{begin}+{j});" for j in range(0,256,lanes))
            if lanes!=256:
                call = f"if(t>={begin} && t<{begin+lanes}){{ {call} }}"
        if not op.index:
            return call
        # Keep the bounded row number in i32, widening before the global product.
        next_row = "" if sliced else "int next=(tile+1)*128; "
        return f"if(tile+1<end){{ {next_row}{call} }}"

    def transfer(op,body):
        offsets = cfg["mbarriers"]
        if op.kind in ("mbarrier.init","fence.proxy"):
            return tma_lower.emit_op(op,cfg,views,roles,body)
        if op.kind=="mbarrier.wait":
            edges = offsets[op.args[0]]
            local = "(tile-first)" if body else "0"
            return (f"acquire(sbase+{edges[0]}+8*({local}%{len(edges)}),"
                    f"({local}/{len(edges)})&1);")
        name,edge = op.args
        guard = f"t=={roles[op.role][0]*32}"
        if name=="X":
            dst,row,idx = "A","start","0"
        else:
            absolute = f"({'tile' if body else 'first'}+{op.index})"
            local = f"({absolute}-first)"
            guard += f" && {absolute}<end"
            dst,row,idx = slot(local),f"{absolute}*128",f"({local}%{depth})"
        return f"if({guard}) fetch3({dst},&map{name},{row},sbase+{offsets[edge][0]}+8*{idx});"

    def statement(op,body):
        kind = op.kind
        if kind in ("tma.load","mbarrier.init","mbarrier.wait","fence.proxy"):
            return transfer(op,body)
        if kind=="cp.async":
            return copy(op)
        if kind=="cp.commit":
            return asm("cp.async.commit_group")
        if kind=="cp.wait":
            return asm(f"cp.async.wait_group {op.index}")
        if kind=="barrier":
            return "__syncthreads();"
        if kind=="wgmma.fence":
            init = "={}" if loop.math.first=="zero_rw" else ""
            return (f"U bd=desc({slot('tile-first')});\n        float acc[{cfg['registers']}]{init};\n        "
                    +asm("wgmma.fence.sync.aligned"))
        if kind=="wgmma":
            return "\n        ".join(f"if constexpr(D>{i*16}) dot<{i}>(acc,ad+{a},bd+{a});"
                                     for i,a in enumerate(layout(dim)[1]))
        if kind=="wgmma.commit":
            return asm("wgmma.commit_group.sync.aligned")
        if kind=="wgmma.wait":
            return asm("wgmma.wait_group.sync.aligned 0")
        if kind=="load.norms":
            return """float2 norms[16];
        #pragma unroll
        for(int j=0;j<16;++j)norms[j]=norms_at<KT>(sq,tile*128+j*8+(t&3)*2,k);"""
        if kind=="reduce":
            return reduction(e)
        raise AssertionError(kind)

    single = "const int first=0, end=tiles;"
    partition = ("const int first=(tiles*blockIdx.z)/gridDim.z;\n"
                 "    const int end=(tiles*(blockIdx.z+1))/gridDim.z;")
    setup = "c+=size_t(blockIdx.y)*k*D;"
    inputs = "const bf* __restrict__ x, const bf* __restrict__ c"
    label = "idx[r]" if e.initial=="start" else "(idx[r]==k?first*128:idx[r])"
    dest = "size_t(blockIdx.z)*gridDim.y*n+base+rel"
    pair = f"{{best[r],{label}}}"
    if tma:
        kernel = "tiled"
        inputs = "const __grid_constant__ CUtensorMap mapX, const __grid_constant__ CUtensorMap mapC"
        transport = tma_lower.BARRIERS + template("fetch",tile_bytes=cfg["tile_bytes"],slabs=width//64)
        setup = "unsigned sbase=unsigned(__cvta_generic_to_shared(sh));"
        output = "void* __restrict__ output"
        store = (f"if(gridDim.z==1) static_cast<int*>(output)[base+rel]={label};\n"
                 f"            else static_cast<Winner*>(output)[{dest}]={pair};")
        host = template("tma",dim=dim,shared=shared,max_axis=MAX_AXIS)
    else:
        transport = cp_transport(loop.transfer,narrow,sliced)
        if sliced:
            kernel,output = "partial","Winner* __restrict__ workspace"
            store = f"workspace[{dest}]={pair};"
            host = template("split",dim=dim,shared=shared,max_axis=MAX_AXIS)
        else:
            kernel,output = "assign_kernel","int* __restrict__ labels"
            store = f"labels[base+rel]={label};"
            host = direct_host(dims,shared)
    take = "if(z<best[r] || (z==best[r] && pos<idx[r]))idx[r]=pos; best[r]=fminf(best[r],z);"
    if e.tie=="select":
        take = "if(z<best[r] || (z==best[r] && pos<idx[r])){idx[r]=pos;best[r]=z;}"
    return template("assign",transport=transport,inputs=inputs,setup=setup,output=output,
        interval=partition if sliced else single,threads=cfg["threads"],min_ctas=cfg["min_ctas"],
        kernel=kernel,alignment=loop.alignment,x_offset=address("X"),c_offset=address("C"),
        wg_step=desc["wg_bytes"],stride16=desc["stride16"],dot=issue(loop.math,cfg),take=take,
        initial="first*128" if e.initial=="start" else "k",store=store,
        prologue="\n    ".join(statement(op,False) for op in loop.prologue),
        actions="\n        ".join(statement(op,True) for op in loop.body),
        shuffles="int h=1;h<=2;h*=2" if e.shuffle[0]==1 else "int h=2;h;h>>=1",
        merge="static int merge_labels(const Winner*,int*,int,int,cudaStream_t);" if sliced else "",
        host=host+(template("merge") if sliced else ""))
