// Memory-access smoke test, no Python driver discovery during instrumentation.
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <initializer_list>
#include <stdio.h>
#include <stdlib.h>
#define OK(e) do{int rc=(e);if(rc){fprintf(stderr,"line %d: %d\n",__LINE__,rc);exit(1);}}while(0)
template<typename T> T* buffer(int n,int byte=0){
    T* ptr;
    OK(cudaMalloc(&ptr,n*sizeof(T)));
    OK(cudaMemset(ptr,byte,n*sizeof(T)));
    return ptr;
}
int main(){
    int count=0;
    OK(cudaGetDeviceCount(&count));
    if(count!=1)return 1;
    int t=17;
    for(int h: {64,128}){
        auto q=buffer<unsigned short>(t*h*512,60);
        auto out=buffer<unsigned short>(t*h*512);
        auto lse=buffer<float>(t*h);
        auto kv=buffer<unsigned char>(512*384,51);
        auto ids=buffer<int>(512*t);
        auto lens=buffer<int>(t);
        int host[512*17], ln[17];
        for(int i=0;i<512*t;i++) host[i]=(i*79)%512;
        for(int i=0;i<t;i++)ln[i]=i*32;
        OK(cudaMemcpy(ids,host,sizeof(host),cudaMemcpyHostToDevice));
        for(const char* mode: {"genericroute","routevalidearly","exported/stress"}){
            char so[256];
            snprintf(so,sizeof so,"results/postcake/%s%d.so",mode,h);
            void* lib=dlopen(so,RTLD_NOW);
            if(!lib){fprintf(stderr,"%s\n",dlerror()); return 2;}
            if(mode[0]!='e'){
                auto fn=(int(*)(void*,void*,int*,void*,float*,int,int,int,cudaStream_t)) dlsym(lib,"launch");
                if(!fn)return 3;
                OK(fn(q,kv,ids,out,lse,t,0,1,nullptr));
            }else{
                auto fn=(int(*)(void*,void*,int*,void*,float*,int*,float*,int,int,cudaStream_t)) dlsym(lib,"test");
                if(!fn)return 4;
                for(int i=0;i<512*t;i+=5)host[i]=-1;
                OK(cudaMemcpy(ids,host,sizeof host,cudaMemcpyHostToDevice));
                OK(cudaMemcpy(lens,ln,sizeof ln,cudaMemcpyHostToDevice));
                OK(fn(q,kv,ids,out,lse,lens,nullptr,t,512,nullptr));
            }
            OK(cudaDeviceSynchronize());
            printf("%s %d ok\n",mode,h);
        }
        OK(cudaFree(ids)); OK(cudaFree(kv)); OK(cudaFree(q)); OK(cudaFree(out));
        OK(cudaFree(lse)); OK(cudaFree(lens));
    }
}
