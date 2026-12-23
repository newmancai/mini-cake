"""Postprocess the pinned Apache-2.0 FlashInfer generated prefill kernel in a scratch tree."""
import hashlib, sys, re, subprocess, time, json, concurrent.futures as cf
from pathlib import Path
if not __debug__:
    raise RuntimeError("Use Python without -O so validation checks remain enabled")
OUT=Path('results/postcake')
PIN={64:'bd90b2c7e83dbd7276f6a8b3723125114799cf6b1c96c741964f7c6c0d0cfce4',
     128:'d6e784bbea8f7ff0f4a876c01444033c59121ac9248a5b0f9c89188fc65dcad0'}

MODES = frozenset("""
fixed gather gathervalid gathervalidvec
genericroute genericrouteflag genericrouteflagsolo genericrouteio56
genericrouteio88 genericroutepack genericroutesolo genericvec
route routevalid routevalidearly routevalidhint
routevalidio56 routevalidio88 routevalidpack routevalidpackearly
routevalidvec stock valid
""".split())

def source(path,h,mode):
    if mode not in MODES: raise ValueError(mode)
    data=(path/f'cake_sparse_mla_dsv4_nvfp4_prefill_h{h}.cu').read_bytes()
    assert hashlib.sha256(data).hexdigest()==PIN[h]
    raw=data.decode()
    pre=raw[:raw.index('#include "cake_')]
    f=raw.split('namespace prefill_ht4 {')[1].split('}  // namespace prefill_ht4')[0]
    sym=f'kernel_sm120_dsv4_nvfp4_sparse_mla_prefill_h{h}_ht4_io72_vio_gs'
    assert sym in f
    if mode!='stock':
        # Fixed K/page/stride, no length or sink, LSE in log2. Allow masked indices by default.
        initial='topk=512; page_size=64; page_stride_bytes=24576; topk_length=nullptr; attn_sink=nullptr; lse_scale=1.f;'
        if 'generic' not in mode:
            f=f.replace('const int tid = threadIdx.x;', initial+'\n    const int tid = threadIdx.x;')
        if 'valid' in mode:
            f,n=re.subn(r'gidx\[[0-3]\] = itab\[.*?;',lambda m:m[0].split(' =')[0]+' = 0;',f)
            assert n==4
            f=f.replace('itab[(int)io_stage * 64 + entry] = idx;', '')
            f=f.replace('((idx >= 0) ? idx : 0)','idx').replace('((idx >= 0) ? 16 : 0)','16')
        if 'gather' in mode:
            # 16 rows per warp. Each lane holds a row offset for the payload or the scale.
            # 8 pairs of 16-lane groups issue 14 payload + 2 scale sectors, then
            # 4 sets of 8-lane groups issue the eight RoPE sectors per row.
            a=f.index('unsigned long long _shfl_0 =',f.index('int vbytes ='))
            b=f.index('mbarrier_arrive(kv_full_addr',a)
            assert f[a:b].count('cp.async.cg.')==12
            code=r'''
                const unsigned addr=page*24576u+(io_lane<16 ? local*352u : 22528u+local*32u);
                #pragma unroll
                for (int i=0;i<8;i++) {
                    int j=io_lane&15, r=2*i+(io_lane>>4);
                    int row=cand_base+r;
                    int dest=j<14 ? row*224+(j^((row>>2)&1))*16 : 22528+row*32+(j-14)*16;
                    unsigned src=__shfl_sync(0xffffffff,addr,r+(j>=14?16:0))+(j<14?j:j-14)*16;
                    int validbytes=__shfl_sync(0xffffffff,vbytes,r);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;" ::
                       "r"(kv_u8_addr+stage_byte+dest),"l"(kv_cache+src),"r"(validbytes));
                }
                #pragma unroll
                for(int i=0;i<4;i++){
                    int j=io_lane&7, r=4*i+(io_lane>>3);
                    int row=cand_base+r;
                    int dest=14336+row*128+(j^(row&7))*16;
                    unsigned src=__shfl_sync(0xffffffff,addr,r)+224+j*16;
                    int validbytes=__shfl_sync(0xffffffff,vbytes,r);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;" ::
                       "r"(kv_u8_addr+stage_byte+dest),"l"(kv_cache+src),"r"(validbytes));
                }
            '''
            f=f[:a]+code+f[b:]
        if 'route' in mode:
            # Payload in lanes 0..15, scale line in 16..31. One indexed shuffle per copy.
            a=f.index('unsigned long long _shfl_0 =',f.index('int vbytes ='))
            b=f.index('mbarrier_arrive(kv_full_addr',a)
            wide='generic' in mode
            code=('const unsigned long long route=io_lane<16?data_u64:sc_u64;\n' if wide else
                  'const unsigned route=page*24576u+(io_lane<16?local*352u:22528u+local*32u);\n')
            copies=[x for x in f[a:b].splitlines() if ':: "r"(kv_u8_addr' in x]
            assert len(copies)==12
            for i,line in enumerate(copies):
                j=i%3
                src=f'{4*(i//3)}+cp_cl[{j}]'
                code+=f'auto off{i}=__shfl_sync(0xffffffff,route,{src}+(cp_kind[{j}]==2?16:0));\n'
                code+=f'int vb{i}=__shfl_sync(0xffffffff,vbytes,{src});\n'
                dst=line.split(', "l"')[0]
                ptr=('' if wide else 'kv_cache+')+f'off{i}+cp_src_add[{j}]'
                code+=f'asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;" {dst}, "l"({ptr}), "r"(vb{i}));\n'
            f=f[:a]+code+f[b:]
        if 'vec' in mode:
            for i in range(0,128,2):
                j=i+1
                scale=(i//2)%2
                pair=rf'acc\[{i}\] = acc\[{i}\] \* alpha\[{scale}\];\s*acc\[{j}\] = acc\[{j}\] \* alpha\[{scale}\];'
                asm='asm("mul.rn.ftz.f32x2 %0,%1,%2;" : "=l"(za) : "l"(xa), "l"(ya));'
                emit=f'''{{
                    unsigned long long xa,ya,za;
                    asm("mov.b64 %0, {{%1,%2}};" : "=l"(xa) : "f"(acc[{i}]),"f"(acc[{j}]));
                    asm("mov.b64 %0, {{%1,%1}};" : "=l"(ya) : "f"(alpha[{scale}]));
                    {asm}
                    asm("mov.b64 {{%0,%1}}, %2;" : "=f"(acc[{i}]),"=f"(acc[{j}]) : "l"(za));
                }}'''
                f,n=re.subn(pair,emit,f)
                assert n==1,i
        if 'pack' in mode:
            # Pack each four pairs directly into a register; balance max-reduction.
            def packed(m):
                name=m[1]
                operands=re.findall(r': "=r"\(_fp4_pair_\d+\) : (.*)\);',m[0])
                assert len(operands)==4
                return (f'uint32_t _fp4_pair_{name};\n'
                    'asm volatile("{ .reg .b8 a,b,c,d; cvt.rn.satfinite.e2m1x2.f32 a,%2,%1; '
                    'cvt.rn.satfinite.e2m1x2.f32 b,%4,%3; cvt.rn.satfinite.e2m1x2.f32 c,%6,%5; '
                    'cvt.rn.satfinite.e2m1x2.f32 d,%8,%7; mov.b32 %0,{a,b,c,d}; }" '
                    f': "=r"(_fp4_pair_{name}) : '+','.join(operands)+');')
            f,n=re.subn(r'uint32_t _fp4_pair_(\d+);\s*asm volatile\([^\n]+(?:\s*uint32_t _fp4_pair_\d+;\s*asm volatile\([^\n]+){3}',packed,f)
            assert n==28,n
            f,n=re.subn(r'(\b_fp4_pair_\d+)(?: \| _fp4_pair_\d+ << \d+){3};',r'\1;',f)
            assert n==28
            def tree(m):
                parts=re.findall(r'fabsf\(_vec_load_\d+\[\d\]\)',m[0])
                name=re.findall(r'float (_fmax_\d+) =',m[0])[-1]
                assert len(parts)==16
                while len(parts)>1:
                    parts=[f'fmaxf({x},{y})' for x,y in zip(parts[::2],parts[1::2])]
                return 'float '+name+' = '+parts[0]+';'
            f,n=re.subn(r'float _fabs_\d+ = fabsf\(_vec_load_[^;]+;.*?(?=\s*uint8_t _fp8_encode_raw_)',tree,f,flags=re.S)
            assert n==14
        if 'io88' in mode:
            f=f.replace('u32 216;', 'u32 208;').replace('u32 72;', 'u32 88;')
        if 'io56' in mode:
            f=f.replace('u32 216;', 'u32 224;').replace('u32 72;', 'u32 56;')
        if 'early' in mode:
            assert 'generic' not in mode
            a=f.index('int _min_1 = ((entry)')
            b=f.index('for (int chunk_1',a)
            f=f[:a]+'''int queue[8];
                #pragma unroll
                for(int j=0;j<8;j++) queue[j]=__ldg(indices+token_1*512+j*64+entry);
                '''+f[b:]
            a=f.index('int _min_2 = ((chunk_1')
            b=f.index('mbarrier_wait(kv_empty',a)
            f=f[:a]+f[b:]
            f=f.replace('int idx = idxq[0];','int idx = queue[0];').replace('idxq[0] = idxq[1];',
                '\n#pragma unroll\nfor(int j=0;j<7;j++) queue[j]=queue[j+1];')
        if 'hint' in mode:
            assert 'generic' not in mode
            f=f.replace('int idx = idxq[0];', r'''
                int idx=idxq[0];
                auto off=unsigned(idxq[1] < 0 ? 0 : idxq[1]);
                unsigned ofs=(off>>6)*24576u+(off&63)*352u;
                asm volatile("prefetch.global.L2 [%0];" :: "l"(kv_cache+ofs+((io_lane>>4)*192)));
                asm volatile("prefetch.global.L2 [%0];" :: "l"(kv_cache+ofs+96+((io_lane>>4)*192)));
            ''')
        if 'flag' in mode:
            assert 'genericroute' in mode
            f=f.replace('long route=io_lane<16?data_u64:sc_u64;', 'long route=(io_lane<16?data_u64:sc_u64) | (unsigned long long)vbytes / 16u;')
            for i in range(12):
                f,n=re.subn(f'int vb{i}=__shfl_sync[^;]+;',f'int vb{i}=(off{i}&1)*16; off{i}&=~1ull;',f)
                assert n==1
        if 'solo' in mode:
            f=f.replace('itab[(int)io_stage * 64 + entry] = idx;',
                'if(io_lane<16) itab[(int)io_stage * 64 + entry] = idx;')
    launch=r'''
extern "C" int launch(__nv_bfloat16* q, uint8_t* kv, int* ids, __nv_bfloat16* out, float* lse,
                      int t, int order, int evict, cudaStream_t stream){
    auto err=cudaFuncSetAttribute(KERNEL,cudaFuncAttributeMaxDynamicSharedMemorySize,96896);
    if(err!=cudaSuccess)return err;
    dim3 grid=order?dim3(HEADS/64,t):dim3(t,HEADS/64);
    KERNEL<<<grid,384,96896,stream>>>(q,kv,ids,nullptr,nullptr,nullptr,nullptr,nullptr,
        out,lse,t,512,0,64,24576,0,0,0.04419417382415922f,1.f,evict,order);
    return cudaGetLastError();
}
'''
    return pre+f'// Extracted by Mini Cake for direct comparison. Modification mode {mode}.\n'+f+launch.replace('KERNEL',sym).replace('HEADS',str(h))

def build(arg):
    path,h,mode=arg
    tag=f'{mode}{h}'
    code=source(path,h,mode)
    cu=OUT/(tag+'.cu')
    cu.write_text(code)
    so=cu.with_suffix('.so')
    t=time.monotonic()
    flags=['-O3','-std=c++17','--use_fast_math','-gencode=arch=compute_120a,code=sm_120a','-Xcompiler=-fPIC','--shared','-Xptxas=-v']
    p=subprocess.run(['nvcc',*flags,str(cu),'-o',str(so)],capture_output=True,text=True)
    cu.with_suffix('.log').write_text(p.stdout+p.stderr)
    if p.returncode: raise RuntimeError(p.stderr[-850:])
    rec=dict(h=h,mode=mode,flags=flags,source=hashlib.sha256(code.encode()).hexdigest(),
        origin=PIN[h],binary=hashlib.sha256(so.read_bytes()).hexdigest(),seconds=time.monotonic()-t,
        reg=int(re.search(r'Used (\d+) registers',p.stderr)[1]),
        spill=[int(x) for x in re.search(r'(\d+) bytes spill stores, (\d+) bytes spill loads',p.stderr).groups()])
    cu.with_suffix('.json').write_text(json.dumps(rec))
    print(tag,rec['reg'],rec['spill'],round(rec['seconds'],2),flush=True)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    with cf.ThreadPoolExecutor(3) as pool:
        list(pool.map(build, [(Path(sys.argv[1]),h,m) for m in sys.argv[2:] for h in PIN]))
