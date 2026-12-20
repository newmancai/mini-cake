__device__ __forceinline__ int bound(const int* keys,int n,int k) {
  int a=0;
  while (a<n) {
    int mid=a+(n-a)/2;
    if(keys[mid]<k) a=mid+1;
    else n=mid;
  }
  return a;
}
