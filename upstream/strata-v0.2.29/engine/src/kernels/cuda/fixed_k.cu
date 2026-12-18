// sm_86, direct Q8_0 x Q8_1. Use a single output row per CTA.
// Each thread holds the two K positions it owns and keeps the original sum order.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
namespace {
struct W34 {half d; uint16_t q[16];};
struct X36 {half2 ds; int q[8];};
static_assert(sizeof(W34)==34 && sizeof(X36)==36);
template<int T>
__global__ void __launch_bounds__(128,4) k2048(const W34* __restrict__ w,const X36* x,float* y,int n) {
    const int lane=threadIdx.x,warp=threadIdx.y,tid=32*warp+lane;
    const int start=tid>>2, u=(tid&3)*2;
    const int row=blockIdx.x;
    int packed[2][2];
    float weight[2];
#pragma unroll
    for(int it=0;it<2;it++){
        auto& b=w[row*64+start+it*32];
        weight[it]=__half2float(b.d);
#pragma unroll
        for(int h=0;h<2;h++){
            int off=(u+h)*2;
            packed[it][h]=int(uint32_t(b.q[off])|(uint32_t(b.q[off+1])<<16));
        }
    }
    float sum[T]={};
#pragma unroll
    for(int it=0;it<2;it++){
#pragma unroll
        for(int t=0;t<T;t++){
            auto &a=x[64*t+start+32*it];
            int s=__dp4a(packed[it][0],a.q[u],0);
            s=__dp4a(packed[it][1],a.q[u+1],s);
            sum[t]+=weight[it]*__low2float(a.ds)*float(s);
        }
    }
    __shared__ float others[3][T][32];
    if(warp){
#pragma unroll
        for(int t=0;t<T;t++)others[warp-1][t][lane]=sum[t];
    }
    __syncthreads();
    if(!warp){
#pragma unroll
        for(int t=0;t<T;t++){
#pragma unroll
            for(int j=0;j<3;j++)sum[t]+=others[j][t][lane];
#pragma unroll
            for(int width=16;width;width>>=1)sum[t]+=__shfl_xor_sync(0xffffffffu,sum[t],width,32);
            if(!lane)y[t*n+row]=sum[t];
        }
    }
}
}
extern "C" void fixed_run(const void* w,const void* x,float* y,int n,int t,cudaStream_t st){
    if(t==2)k2048<2><<<n,dim3(32,4),0,st>>>((const W34*)w,(const X36*)x,y,n);
    if(t==3)k2048<3><<<n,dim3(32,4),0,st>>>((const W34*)w,(const X36*)x,y,n);
    if(t==4)k2048<4><<<n,dim3(32,4),0,st>>>((const W34*)w,(const X36*)x,y,n);
    if(t==5)k2048<5><<<n,dim3(32,4),0,st>>>((const W34*)w,(const X36*)x,y,n);
    if(t==6)k2048<6><<<n,dim3(32,4),0,st>>>((const W34*)w,(const X36*)x,y,n);
    if(t==7)k2048<7><<<n,dim3(32,4),0,st>>>((const W34*)w,(const X36*)x,y,n);
    if(t==8)k2048<8><<<n,dim3(32,4),0,st>>>((const W34*)w,(const X36*)x,y,n);
}
