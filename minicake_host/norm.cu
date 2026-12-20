// SM90a BF16 row norms. One owner per row, vector reads, full-precision squares.
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ float square_pair(unsigned bits, float sum) {
    float even=__uint_as_float(bits<<16);
    float odd=__uint_as_float(bits & 0xffff0000u);
    return fmaf(odd,odd,fmaf(even,even,sum));
}

__global__ void row_norm(const uint4* __restrict__ values, float* __restrict__ result,
                         int rows, int packs) {
    unsigned step=gridDim.x*blockDim.x;
    for (unsigned row=blockIdx.x*blockDim.x+threadIdx.x;row<unsigned(rows);row+=step) {
        size_t base=size_t(row)*packs;
        float sum=0;
        #pragma unroll 1
        for (int j=0;j<packs;++j) {
            uint4 v=values[base+j];
            sum=square_pair(v.x,sum);
            sum=square_pair(v.y,sum);
            sum=square_pair(v.z,sum);
            sum=square_pair(v.w,sum);
        }
        result[row]=sum;
    }
}

extern "C" int mc_norm(const uint4* x,float* y,int rows,int d,cudaStream_t stream) {
    if(!x || !y || uintptr_t(x)%16 || uintptr_t(y)%4 || rows<=0 || d<8 || d>512 || d%8)
        return int(cudaErrorInvalidValue);
    unsigned count=(unsigned(rows)+255)/256;
    row_norm<<<count>4096?4096:count,256,0,stream>>>(x,y,rows,d/8);
    return int(cudaGetLastError());
}
