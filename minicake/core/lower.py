"""SM90a emitter. Reuse the three small PTX/epilogue printers from v0.1."""
from .verifier import verify
from ..primitives.wgmma import issue


def transfer(mode):
    # Each logical vector is 8 BF16 values. Store the two K halves as separate SW128 slabs.
    if mode=='slab32':
        return '''int t=threadIdx.x, r=t>>3, v=t&7;
    int off=r*128+((v^(r&7))<<4);
    #pragma unroll
    for(int j=0;j<8;++j){
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
            "r"(dst+off+(j<<12)), "l"(src+(r+(j%4)*32)*128+(j/4)*64+8*v):"memory");
    }'''
    if mode=='linear_vec':
        return '''uint4* dest=(uint4*)dst;
    const uint4* g=(const uint4*)src;
    #pragma unroll
    for(int i=0;i<128;i+=16){
        int r=i+threadIdx.x/16, j=threadIdx.x&15;
        unsigned sm=(unsigned)__cvta_generic_to_shared(dest+(j>>3)*1024+r*8+((j&7)^(r&7)));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(sm),"l"(g+r*16+j):"memory");
    }'''
    return '''#pragma unroll
    for(int u=0;u<8;++u){
        int i=threadIdx.x+256*u,r=i>>4;
        unsigned off=((i&8)*128+8*r+((i&7)^(r&7)))*16;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dst+off),"l"(src+8*i):"memory");
    }'''

def reduce_scores(e):
    n='norms[j]' if e.norm=='early' else 'local'
    load='' if e.norm=='early' else 'float2 local=*(const float2*)(sq+col);'
    if e.score=='ptx_rn':
        score=f'''float u,v;
            asm("fma.rn.f32 %0,%1,0fc0000000,%2;" : "=f"(u):"f"(acc[4*j+2*r]),"f"({n}.x));
            asm("fma.rn.f32 %0,%1,0fc0000000,%2;" : "=f"(v):"f"(acc[4*j+2*r+1]),"f"({n}.y));'''
    else:
        score=f'float u=fmaf(-2.f,acc[4*j+2*r],{n}.x),v=fmaf(-2.f,acc[4*j+2*r+1],{n}.y);'
    if e.min=='predicated':
        update='''asm("{ .reg .pred p,q; "
                "setp.lt.f32 p,%2,%0; min.f32 %0,%0,%2; @p mov.b32 %1,%4; "
                "setp.lt.f32 q,%3,%0; min.f32 %0,%0,%3; @q mov.b32 %1,%5; }"
                :"+f"(best[r]),"+r"(idx[r]):"f"(u),"f"(v),"r"(col),"r"(col+1));'''
    else:
        update='''float z=fminf(u,v);
            int pos=col+(v<u);
            idx[r]=z<best[r]?pos:idx[r];
            best[r]=fminf(best[r],z);'''
    return f'''#pragma unroll
        for(int j=0;j<16;++j){{
          int col=tile*128+j*8+(t&3)*2;
          {load}
          #pragma unroll
          for(int r=0;r<2;++r){{
            {score}
            {update}
          }}
        }}'''


def emit(program):
    """The only compiler entry point. Recheck even if a caller supplies a serialized IR."""
    p = verify(program)
    v = {x.name: x for x in program.views}
    roles = {r.name: r.warps for r in program.roles}
    e = program.epilogue
    d = p['descriptor']
    vec = program.transfer == 'linear_vec'
    shared_type = 'char*' if vec else 'unsigned'
    address = 'sh' if vec else '(unsigned)__cvta_generic_to_shared(sh)'
    sm = '(unsigned)__cvta_generic_to_shared(a)' if vec else 'a'
    init = '={}' if program.math.first == 'zero_rw' else ''
    depth = v["C"].stages
    size = p["tile_bytes"]
    b, n, k, dim = program.shape
    threads = p["threads"]
    # A cooperative subset covers the same logical vector lanes in two sweeps.
    narrow = any(len(roles[x.producer]) < 8 for x in v.values())
    load_body = transfer(program.transfer)
    extra_param = ''
    if narrow:
        load_body = load_body.replace("threadIdx.x", "copy_tid")
        extra_param = ",int copy_tid"

    def copy(name, dst, src):
        warps = roles[v[name].producer]
        if not narrow:
            return f'load({dst},{src});'
        begin, width = warps[0] * 32, len(warps) * 32
        calls = ' '.join(f'load({dst},{src},t-{begin}+{j});' for j in range(0, threads, width))
        if width == threads:
            return calls
        return f'if(t>={begin} && t<{begin+width}){{ {calls} }}'

    def slot(expr):
        if depth == 1:
            return 'B'
        index = f'({expr}&1)' if depth == 2 else f'({expr}%{depth})'
        return f'B+{index}*{size}'

    def asm(code):
        return 'asm volatile("'+code+';":::"memory");'

    tma = program.transfer == "tma2d"
    header = f'''__device__ __forceinline__ void load({shared_type} dst,const bf* src{extra_param}){{
    {load_body}
}}'''
    params = "const bf* __restrict__ x,const bf* __restrict__ c"
    setup = f"c+=blockIdx.y*{k}*{dim};"
    host = ''
    arguments = "(const bf*)x,(const bf*)c"
    if tma:
        from . import tma_lower
        from .tma import Handoff
        header = tma_lower.DEVICE
        params = "const __grid_constant__ CUtensorMap mapX, const __grid_constant__ CUtensorMap mapC"
        setup = f"unsigned sbase={address};"
        host = tma_lower.HOST
        arguments = f"map_for(x,{b*n}),map_for(c,{b*k})"

    def statement(op, body=False):
        kind = op.kind
        if tma and kind in Handoff.ops:
            return tma_lower.emit_op(op, p, v, roles, body)
        if kind == "cp.async":
            name = op.args[0]
            if not op.index:
                return copy(name, 'A', f'x+base*{dim}') if name == "X" else copy(name, 'B', 'c')
            call = copy(name, slot('(tile+1)'), f'c+(tile+1)*{size//2}')
            return f"if(tile+1<{p['iterations']}){{{call}}}"
        if kind == "cp.commit":
            return asm("cp.async.commit_group")
        if kind == "cp.wait":
            return asm(f"cp.async.wait_group {op.index}")
        if kind == "barrier":
            return "__syncthreads();"
        if kind == "wgmma.fence":
            return f"""U bd=desc({slot('tile')});
        float acc[{p['registers']}]{init};
        """ + asm("wgmma.fence.sync.aligned")
        if kind == "wgmma":
            inner = []
            for i in range(p["steps"]):
                delta = (i//4)*d["half16"] + (i%4)*d["inner16"]
                inner.append(f'dot<{i}>(acc,ad+{delta},bd+{delta});')
            return '\n        '.join(inner)
        if kind == "wgmma.commit":
            return asm("wgmma.commit_group.sync.aligned")
        if kind == "wgmma.wait":
            return asm("wgmma.wait_group.sync.aligned 0")
        if kind == "load.norms":
            return """float2 norms[16];
        #pragma unroll
        for(int j=0;j<16;++j)norms[j]=*(const float2*)(sq+tile*128+2*(t&3)+j*8);"""
        if kind == "reduce":
            return reduce_scores(e)
        if kind == "argmin.store":
            return store_labels(e)
        raise AssertionError(kind)

    prologue = '\n    '.join(map(statement, program.prologue))
    steps = '\n        '.join(statement(op, True) for op in program.body)
    finish = '\n    '.join(map(statement, program.exit))
    grid = ','.join(map(str, p['grid']))
    aoff = f"+{v['X'].offset}" if v['X'].offset else ""
    cbase = 'A' if not aoff else address
    src = f'''// CTA: {threads} {p['shared']}
// GRID: {grid.replace(',',' ')}
// Generated from explicit Hopper schedule.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
using bf=__nv_bfloat16;
using U=unsigned long long;
{header}
__device__ __forceinline__ U desc({shared_type} a){{
    return (1ull<<62)|({d['stride16']}ull<<32)|(1ull<<16)|(({sm})>>4);
}}
{issue(program.math,p)}
__global__ __launch_bounds__({threads},{p['min_ctas']})
void kernel({params},const float* __restrict__ sq,int* __restrict__ labels){{
    extern __shared__ __align__({program.pool.alignment}) char sh[];
    {shared_type} A={address}{aoff};
    {shared_type} B={cbase}+{v['C'].offset};
    int t=threadIdx.x;
    int base=blockIdx.y*{n}+blockIdx.x*128;
    {setup}
    sq+=blockIdx.y*{k};
    {prologue}
    U ad=desc(A+(t>>7)*{d['wg_bytes']});
    float best[2]={{__int_as_float(0x7f800000),__int_as_float(0x7f800000)}};
    int idx[2]={{{e.initial_index},{e.initial_index}}};
    #pragma unroll 1
    for(int tile=0;tile<{p['iterations']};++tile){{
        {steps}
    }}
    {finish}
}}
{host}extern "C" void launch(const void* x,const void* c,const float* sq,int* labels,cudaStream_t stream){{
    cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,{p['shared']});
    kernel<<<dim3({grid}),{threads},{p['shared']},stream>>>({arguments},sq,labels);
}}
'''
    return src, p


def store_labels(e):
    loop = 'int h=1;h<=2;h*=2' if e.shuffle[0] == 1 else 'int h=2;h;h>>=1'
    take = 'if(z<best[r] || (z==best[r] && pos<idx[r]))idx[r]=pos; best[r]=fminf(best[r],z);'
    if e.tie == 'select':
        take = 'if(z<best[r] || (z==best[r] && pos<idx[r])){idx[r]=pos;best[r]=z;}'
    val = 'idx[r]' if not e.initial_index else 'idx[r]==1024?0:idx[r]'
    return f'''#pragma unroll
    for(int r=0;r<2;r++){{
        #pragma unroll
        for({loop}){{
            float z=__shfl_xor_sync(0xffffffff,best[r],h);
            int pos=__shfl_xor_sync(0xffffffff,idx[r],h);
            {take}
        }}
        if(!(t&3))labels[base+16*(t>>5)+((t>>2)&7)+8*r]={val};
    }}'''
