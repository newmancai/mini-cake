"""Lower four-stream residual mixing, keeping SGLang's FP32 operation order."""
from dataclasses import dataclass
from pathlib import Path
from minicake.compiler.api import Module
from minicake.errors import require


@dataclass(frozen=True)
class Post:
    threads: int
    vector: int
    outputs: int = 4
    order: str = "residual_first"
    streams: int = 4
    hidden: int = 4096
    wide: bool = False
    pdl: bool = False


def verify(p):
    require(type(p) is Post, "POST_TYPE", "schedule", "expected a Post")
    for name, choices in (("threads",(32,64,128,256)),("vector",(1,2,4,8)),
                          ("outputs",(1,2,4)),("streams",(4,)),("hidden",(4096,))):
        x = getattr(p,name)
        require(type(x) is int and x in choices, "POST_TILE", name, str(choices))
    require(p.order in ("fma","separate","residual_first"),"POST_PRECISION","order","unknown rounding")
    require(type(p.wide) is bool and type(p.pdl) is bool and
            (not p.wide or p.outputs==4),"POST_MEMORY","wide","vector loads require all streams")
    tile = p.threads*p.vector
    require(p.hidden%tile==0,"POST_COVERAGE","tile","tile must divide hidden")
    return dict(rows=p.outputs, groups=4//p.outputs, columns=tile,
                ctas_per_token=(p.hidden//tile)*(4//p.outputs), vector_bytes=p.vector*2,
                registers_min=p.vector*(p.outputs+1), shared_bytes=0, workspace=0)


def lower(p):
    plan=verify(p)
    src=Path(__file__).with_name("post.cu.in").read_text(encoding="utf8")
    if p.wide:
        src=src.replace("const Pack base=", """const Coeff a4=*reinterpret_cast<const Coeff*>(post+4*tok);
    Coeff m4[4];
    #pragma unroll
    for (int i=0;i<4;i++) m4[i]=*reinterpret_cast<const Coeff*>(matrix+16*tok+4*i);
    const Pack base=""").replace("post[S*tok+col]","a4.val[col]").replace(
            "matrix[16*tok+col]","m4[0].val[col]").replace("matrix[16*tok+i*S+col]","m4[i].val[col]")
        src=src.replace("using B=", "struct alignas(16) Coeff { float val[4]; };\nusing B=")
    if p.pdl:
        src=src.replace("const int group=","cudaGridDependencySynchronize();\n    const int group=")
        src=src.replace('\n}\nextern','\n    cudaTriggerProgrammaticLaunchCompletion();\n}\nextern')
        src=src.replace("mc_sgl_post<<<tokens*(S/R)*tiles,T,0,stream>>>(x,r,post,matrix,output);", """cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute attr{};
    attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed=1;
    cfg.attrs=&attr;
    cfg.numAttrs=1;
    cfg.gridDim=dim3(tokens*(S/R)*tiles);
    cfg.blockDim=dim3(T);
    cfg.stream=stream;
    return int(cudaLaunchKernelEx(&cfg,mc_sgl_post,x,r,post,matrix,output));""")
    for key,val in (("V",p.vector),("T",p.threads),("R",p.outputs),
                    ("FMA",int(p.order!="separate")),("FIRST",int(p.order=="residual_first"))):
        src=src.replace("@"+key+"@",str(val))
    return Module("sgl_mhc_post",p,plan,src)


def candidates(order,extended=False):
    if extended:
        return [Post(t,v,4,order,wide=True,pdl=pdl) for pdl in (False,True)
                for t,v in ((64,2),(64,4),(64,8),(128,2),(128,4),(128,8),
                            (256,2),(256,4),(256,8),(32,4))]
    return [Post(t,v,r,order) for t,v,r in (
        (32,4,4),(64,2,4),(64,4,4),(64,8,4),(128,2,4),(128,4,4),(128,8,4),
        (256,4,4),(256,8,4),(64,4,2),(128,8,2),(128,4,1))]
