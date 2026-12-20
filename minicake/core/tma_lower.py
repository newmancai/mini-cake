"""SM90a: tensor maps are derived, never authored as CUDA fragments in the schedule."""

BARRIERS = r'''
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
__device__ __forceinline__ void init_full(unsigned a) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(a) : "memory");
}
__device__ __forceinline__ void acquire(unsigned a, unsigned phase) {
    int done;
    do {
        asm volatile("{ .reg .pred ready; "
                     "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 ready, [%1], %2; "
                     "selp.b32 %0, 1, 0, ready; }"
                     : "=r"(done) : "r"(a), "r"(phase) : "memory");
    } while (!done);
}
'''
DEVICE = BARRIERS + r'''__device__ __forceinline__ void fetch_tile(unsigned dst, const CUtensorMap *map, int row, unsigned edge) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
                 :: "r"(edge), "r"(32768) : "memory");
    #pragma unroll
    for (int half_id=0; half_id<2; ++half_id) {
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%2,%3}], [%4];"
                     :: "r"(dst+half_id*16384), "l"(map), "r"(64*half_id),
                        "r"(row), "r"(edge) : "memory");
    }
}
'''

# No per-call map cache. This path is for correctness testing of the IR.
HOST = r'''
static CUtensorMap map_for(const void *ptr, cuuint64_t rows) {
    alignas(64) CUtensorMap map{};
    cuuint64_t dims[] = {128,rows}, stride[] = {256};
    cuuint32_t box[] = {64,128}, step[] = {1,1};
    auto result = cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
        const_cast<void*>(ptr), dims, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (result != CUDA_SUCCESS) {
        fprintf(stderr, "cuTensorMapEncodeTiled failed, code %d\n", int(result));
        std::abort();
    }
    return map;
}
'''


def emit_op(op, plan, views, roles, body):
    addrs = plan["mbarriers"]
    if op.kind == "mbarrier.init":
        init = " ".join(f"init_full(sbase+{offset});" for offsets in addrs.values() for offset in offsets)
        return ('if(t==0){' + init + ' asm volatile("fence.proxy.async.shared::cta;":::"memory");'
                ' asm volatile("fence.mbarrier_init.release.cluster;":::"memory"); } __syncthreads();')
    if op.kind == "fence.proxy":
        return 'asm volatile("fence.proxy.async.shared::cta;":::"memory");'
    if op.kind == "tma.load":
        name, edge = op.args
        depth = views[name].stages
        idx = f"(tile+{op.index})" if body else str(op.index)
        slot = f"({idx}%{depth})"
        row = "base" if name == "X" else f"blockIdx.y*1024+128*{idx}"
        dst = "A" if name == "X" else "B"
        guard = f"t=={roles[op.role][0]*32}"
        if body:
            guard += f" && {idx}<{plan['iterations']}"
        return (f"if({guard}) fetch_tile({dst}+{plan['tile_bytes']}*{slot}, &map{name}, {row}, "
                f"sbase+{addrs[edge][0]}+8*{slot});")
    if op.kind == "mbarrier.wait":
        offsets = addrs[op.args[0]]
        idx = 'tile' if body else '0'
        return (f"acquire(sbase+{offsets[0]}+8*({idx}%{len(offsets)}), "
                f"({idx}/{len(offsets)})&1);")
    raise AssertionError(op)
