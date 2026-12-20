"""Single printer for shared/shared BF16 M64N128K16. Both front ends verify before emission."""
from ..errors import require


def issue(s,p):
    count=p['registers']
    require(count==64 and tuple(s.tile)==(64,128,16), "MMA","wgmma","expected m64n128k16")
    dest=','.join('%'+str(i) for i in range(count))
    def instr(constraint):
        outs=','.join(f'"{constraint}f"(v[{i}])' for i in range(count))
        pred='"r"(k)' if s.predicate=='register' else '"n"(k)'
        return f'''asm volatile("{{ .reg .pred p; setp.ne.b32 p, %{count+2}, 0; "
          "wgmma.mma_async.sync.aligned.m64n{s.tile[1]}k{s.tile[2]}.f32.bf16.bf16 "
          "{{{dest}}}, %{count}, %{count+1}, p, 1, 1, 0, 0; }}"
          : {outs} : "l"(a),"l"(b),{pred}:"memory");'''
    body=instr('+')
    if s.first=='overwrite':
        body='if constexpr(k==0){'+instr('=')+'}else{'+body+'}'
    return 'template<int k> __device__ __forceinline__ void dot(float *v,U a,U b){\n'+body+'\n}'
