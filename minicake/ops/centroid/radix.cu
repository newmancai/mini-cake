#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>
#include <cstdint>

using U=uint32_t;
__global__ void encode_keys(const int* labels,U* buf,int n,int k,int shift) {
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if (r<n) {
        const int b=blockIdx.y, p=b*n+r;
        const int label=labels[p];
        // Never let an out-of-contract key address a different batch.
        const U group=U(b*k)+((U(label)<U(k))?U(label):0u);
        buf[p]=(group<<shift)|U(r);
    }
}

__global__ void decode_keys(U* keys,int64_t* idx,int n,int k,int shift) {
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if (r<n) {
        int b=blockIdx.y, p=b*n+r;
        U bits=keys[p];
        idx[p]=int64_t(bits&((1u<<shift)-1u));
        keys[p]=(bits>>shift)-U(b*k);
    }
}

// Use order's unused space for the input keys. It is live as indices only
// AFTER the stable sort has consumed the input on this same stream.
extern "C" int mc03_radix(const int* labels,U* keys,int64_t* order,
                          int b,int n,int k,int bits,int end,
                          void* temp,size_t* bytes,cudaStream_t stream) {
    if(b<1 || n<1 || k<1 || b>65535 || bits<0 || bits>=31 || end>32 || end<=bits ||
       int64_t(b)*n>2147482624LL || int64_t(b)*k>2147482624LL ||
       uint64_t(n)>(1ull<<bits) || uint64_t(b)*k>(1ull<<(end-bits))) return -1;
    U* initial=reinterpret_cast<U*>(order);
    dim3 grid((n+255)/256,b);
    if(temp) encode_keys<<<grid,256,0,stream>>>(labels,initial,n,k,bits);
    int rc=cub::DeviceRadixSort::SortKeys(temp,*bytes,initial,keys,b*n,bits,end,stream);
    if(rc || !temp)return rc;
    decode_keys<<<grid,256,0,stream>>>(keys,order,n,k,bits);
    return int(cudaGetLastError());
}
