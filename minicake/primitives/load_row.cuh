// Each group of 16 lanes cooperatively loads one BF16 row. For powers of
// two this is a vector load, otherwise it is a set of unit-stride 16-lane loads.
template<int D>
__device__ __forceinline__ void load_row(const BF* row, int lane, float* v) {
  constexpr int V=D/G;
  if constexpr (V==8 || V==4 || V==2) {
    using T=typename std::conditional<V==8,uint4,typename std::conditional<V==4,uint2,uint32_t>::type>::type;
    T t=reinterpret_cast<const T*>(row)[lane];
    #pragma unroll
    for(int j=0;j<V/2;++j) {
      float2 pair=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&t)[j]);
      v[j*2]=pair.x;
      v[j*2+1]=pair.y;
    }
  } else {
    #pragma unroll
    for(int i=0;i<V;i++) v[i]=__bfloat162float(row[i*G+lane]);
  }
}
template<int D> __device__ __forceinline__ int col(int lane,int i) {
  constexpr int V=D/G;
  return (V==8||V==4||V==2) ? lane*V+i : i*G+lane;
}
