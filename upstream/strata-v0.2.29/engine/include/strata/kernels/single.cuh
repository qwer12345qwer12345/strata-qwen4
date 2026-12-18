#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

// SM86. Each tile holds a separate 2048-byte payload and 16 fp32 scales.
// Four uint4 fetches per lane cover all A fragments for 16 x 128.
namespace singleq {
struct alignas(16) Tile { uint4 a[128]; float scale[16]; };
static_assert(sizeof(Tile)==16*132);
constexpr unsigned FULL=0xffffffffu;
__device__ __forceinline__ float signval(float v,int d) {
  unsigned u=d<32?0xe3a2dcf0u:d<64?0x1ec60230u:d<96?0x790b8161u:0x016c4a3au;
  return (u>>(d&31))&1 ? -v:v;
}
__device__ __forceinline__ float butterfly(float x,int lane){
  #pragma unroll
  for(int b=1;b<32;b*=2){
    float y=__shfl_xor_sync(FULL,x,b);
    x=(lane&b)?y-x:x+y;
  }
  return x;
}
__device__ __forceinline__ float warpmax(float v){
  #pragma unroll
  for(int b=16;b;b>>=1)v=fmaxf(v,__shfl_xor_sync(FULL,v,b));
  return v;
}
__device__ __forceinline__ float warpsum(float v){
  #pragma unroll
  for(int b=16;b;b>>=1)v+=__shfl_xor_sync(FULL,v,b);
  return v;
}
__device__ __forceinline__ void sync128(){asm volatile("bar.sync 1, 128;" ::: "memory");}
// Called by exactly the first four warps of an indexer's CTA.
__device__ __forceinline__ void store(Tile* dst,int row,int d,float v){
  __shared__ float tmp[128],sums[8];
  int g=d>>5,l=d&31;
  tmp[d]=butterfly(signval(v,d),d);
  sync128();
  float x0=tmp[l],x1=tmp[l+32],x2=tmp[l+64],x3=tmp[l+96];
  float p=g&1?x0-x1:x0+x1, q=g&1?x2-x3:x2+x3;
  float x=(g&2?p-q:p+q)*0.08838834764831845f;
  float a=warpmax(fabsf(x));
  if(!l)sums[g]=a;
  sync128();
  float mx=fmaxf(fmaxf(sums[0],sums[1]),fmaxf(sums[2],sums[3]));
  int k=mx>0?max(-127,min(127,__float2int_rn(x*(127.f/mx)))):0;
  Tile &tile=dst[row>>4];
  int r=row&15;
  int vec=(d>>6)*64+(r>>3)*32+(r&7)*4+((d>>2)&3);
  reinterpret_cast<signed char*>(tile.a+vec)[((d>>4)&3)*4+(d&3)]=(signed char)k;
  float dot=warpsum(x*k), norm=warpsum(float(k*k));
  sync128();
  if(!l){sums[g]=dot;sums[g+4]=norm;}
  sync128();
  if(d==0){
    float den=(sums[4]+sums[5])+(sums[6]+sums[7]);
    tile.scale[r]=den>0?((sums[0]+sums[1])+(sums[2]+sums[3]))/den:0.f;
  }
  sync128();
}
struct Enc {unsigned b[8][32];float scale[4];};
// One warp per query head. Column pair (2h,2h+1) = signed high, signed low.
__device__ __forceinline__ void encode(Enc &e,const float* in,int h,int l){
  float4 f=reinterpret_cast<const float4*>(in+128*h)[l];
  float u=signval(f.x,l*4),v=signval(f.y,l*4+1);
  float w=signval(f.z,l*4+2),z=signval(f.w,l*4+3);
  float a[4]={(u+v)+(w+z),(u-v)+(w-z),(u+v)-(w+z),(u-v)-(w-z)};
  float mx=0;
  #pragma unroll
  for(int j=0;j<4;j++){
    a[j]=butterfly(a[j],l)*0.08838834764831845f;
    mx=fmaxf(mx,fabsf(a[j]));
  }
  mx=warpmax(mx);
  float inv=mx>0?32639.f/mx:0;
  if(!l)e.scale[h]=mx*(1.f/32639.f);
  unsigned H=0,L=0;
  #pragma unroll
  for(int j=0;j<4;j++){
    int b=max(-32639,min(32639,__float2int_rn(a[j]*inv)));
    int hi=(b+128)>>8;
    H|=unsigned(hi&255)<<(8*j);
    L|=unsigned((b-hi*256)&255)<<(8*j);
  }
  e.b[l>>2][h*8+(l&3)]=H;
  e.b[l>>2][h*8+(l&3)+4]=L;
}
__device__ __forceinline__ void mma(int &x,int &y,int &z,int &w,unsigned a,unsigned b,unsigned c,unsigned d,unsigned e,unsigned f){
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+r"(x),"+r"(y),"+r"(z),"+r"(w) : "r"(a),"r"(b),"r"(c),"r"(d),"r"(e),"r"(f));
}
__device__ __forceinline__ float sum4(float x){
  x+=__shfl_xor_sync(FULL,x,1);
  return x+__shfl_xor_sync(FULL,x,2);
}
template<int N> __global__ void score8(const Tile* __restrict__ keys,const float* __restrict__ queries,
  const int* __restrict__ steps,int stride,float* __restrict__ dst){
  constexpr int NW=4;
  steps+=blockIdx.y*N*4; queries+=blockIdx.y*N*512; dst+=size_t(blockIdx.y)*N*stride;
  int t=threadIdx.x,l=t&31,w=t>>5;
  int first=blockIdx.x*NW*16;
  int upper=min(stride,steps[(N-1)*4+2]);
  if(first>=upper)return;
  __shared__ Enc e[N];
  #pragma unroll 1
  for(int q=0;q<N;q++)encode(e[q],queries+512*q,w,l);
  __syncthreads();
  int tile=blockIdx.x*NW+w;
  if(tile*16>=upper)return;
  const Tile &a=keys[tile];
  uint4 x=a.a[l],y=a.a[32+l],z=a.a[64+l],v=a.a[96+l];
  int row=l>>2,h=l&3,b=tile*16+row;
  float s0=a.scale[row],s1=a.scale[row+8];
  #pragma unroll 1
  for(int q=0;q<N;q++){
    int n=min(steps[4*q+2],stride);
    int lo0=0,hi0=0,lo1=0,hi1=0;
    auto &p=e[q].b;
    mma(hi0,lo0,hi1,lo1,x.x,y.x,x.y,y.y,p[0][l],p[1][l]);
    mma(hi0,lo0,hi1,lo1,x.z,y.z,x.w,y.w,p[2][l],p[3][l]);
    mma(hi0,lo0,hi1,lo1,z.x,v.x,z.y,v.y,p[4][l],p[5][l]);
    mma(hi0,lo0,hi1,lo1,z.z,v.z,z.w,v.w,p[6][l],p[7][l]);
    float sq=e[q].scale[h];
    float a0=sum4(max(0,hi0*256+lo0)*sq);
    float a1=sum4(max(0,hi1*256+lo1)*sq);
    if(!h && b<n)dst[q*stride+b]=a0*s0;
    if(!h && b+8<n)dst[q*stride+b+8]=a1*s1;
  }
}
template<int N> void launch(const void* k,const float* q,const int* st,int stride,float* out,cudaStream_t stream,int reach=0,int batches=1){
  int grid=((reach>0?reach:stride)+63)/64;
  score8<N><<<dim3(grid,batches),128,0,stream>>>(static_cast<const Tile*>(k),q,st,stride,out);
}
}
