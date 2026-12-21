// src/kernels/cuda/kv_stream.cu - see include/strata/kernels/kv_stream.hpp.
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_stream: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int RT = 1024;   // the resolve block

// The per-block byte runs of the (up to four) pool arrays: block b of array i is bytes [b * len, (b + 1) * len).
struct Runs {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
};

Runs runs_of(const QsaAttnPools& slots, const KvHostPools& host, int fmt, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    Runs r{};
    if (fmt == kKvHybrid) {   // K8V4: int8 K codes, their scales, rotated q4_0 V
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        const int v = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.k_scale; r.dst[1] = (uint8_t*) slots.k_scale; r.len[1] = scales;
        r.src[2] = (const uint8_t*) host.v_q4;    r.dst[2] = (uint8_t*) slots.v_q4;    r.len[2] = v;
        r.n = 3;
    } else if (fmt == kKvQ4) {
        const int bytes = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q4; r.dst[0] = (uint8_t*) slots.k_q4; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_q4; r.dst[1] = (uint8_t*) slots.v_q4; r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == kKvInt8) {
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.v_q;     r.dst[1] = (uint8_t*) slots.v_q;     r.len[1] = codes;
        r.src[2] = (const uint8_t*) host.k_scale; r.dst[2] = (uint8_t*) slots.k_scale; r.len[2] = scales;
        r.src[3] = (const uint8_t*) host.v_scale; r.dst[3] = (uint8_t*) slots.v_scale; r.len[3] = scales;
        r.n = 4;
    } else {
        const int bytes = rows * (int) s.head_dim * 2;
        r.src[0] = (const uint8_t*) host.k_pool; r.dst[0] = (uint8_t*) slots.k_pool; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_pool; r.dst[1] = (uint8_t*) slots.v_pool; r.len[1] = bytes;
        r.n = 2;
    }
    return r;
}

// Block-wide exclusive prefix sum of one int per thread (RT threads); `total` is the sum over the block.
__device__ int block_scan(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

__device__ __forceinline__ void resolve_body(KvStreamMap m, const int32_t* __restrict__ ids,
                                             const int32_t* __restrict__ steps, int n_q, int cap, int page_size) {
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    __syncthreads();
    // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2)
    int lookups = 0;
    for (int q = 0; q < n_q; ++q) {
        const int width = steps[q * kStepCount + kStepWidth];
        const int32_t* qi = ids + (long long) q * cap;
        for (int i = threadIdx.x; i < width; i += RT) {
            const int b = qi[i] / page_size;
            if (i > 0 && qi[i - 1] / page_size == b) continue;   // ids are ascending: one lookup per block
            ++lookups;
            const int sl = m.page_table[b];
            if (sl >= 0) {
                m.slot_stamp[sl] = epoch;
                m.slot_ref[sl] = 1;
            } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
                m.miss_block[atomicAdd(&s_nmiss, 1)] = b;
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);   // (#783, stuchapin909) most threads see none: skip the shared atomic
    __syncthreads();
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never taken;
    //    a referenced one loses its bit as the hand passes it and is taken on the next pass.
    const int need = s_nmiss, n = (int) m.n_slots;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;   // the hand stops just past the last slot taken
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;   // taken: a sweep that wraps around must not take it twice
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }
    // 3. re-point the table; the copy kernel fills the slots
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }   // overflow: never happens with a legal n_slots
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] += 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }
}

__global__ void __launch_bounds__(RT) resolve_kernel(KvStreamMap m, const int32_t* __restrict__ ids,
                                                     const int32_t* __restrict__ steps, int n_q, int cap,
                                                     int page_size) {
    resolve_body(m, ids, steps, n_q, cap, page_size);
}

// Stage the exact page set for each query. A thread sees both sides of
// each possible interior boundary. The first 512 entries of each result
// are sufficient except for the clipped threshold and the final page.
template<int Q>
__global__ void __launch_bounds__(1024) resolve_fast_kernel(KvStreamMap m,const int* ids,const int* steps,int nq) {
    __shared__ int used[4096],misses[4096],prefix[128],count,lookups,stop;
    __shared__ unsigned seen[3201];
    int t=threadIdx.x,lane=t&31,warp=t>>5;
    int epoch=m.ctl[0]+1,hand=m.ctl[1];
    int old[4],ref[4];
    if(!t) count=lookups=stop=0;
#pragma unroll
    for(int u=0;u<4;++u) {
        int j=(hand+t+1024*u)&4095;
        old[u]=m.slot_block[j];
        ref[u]=m.slot_ref[j];
        used[t+1024*u]=0;
        if(t+1024*u<3201) seen[t+1024*u]=0;
    }
    int hits=0;
    auto visit=[&](int b,int sl) {
        ++hits;
        if(sl>=0) atomicExch(used+sl,1);
        else {
            unsigned bit=1u<<(b&31);
            if(!(atomicOr(seen+(b>>5),bit)&bit)) {
                int index=atomicAdd(&count,1);
                if(index<4096) misses[index]=b;
            }
        }
    };
    int i=(t&511)*4;
    int b[Q],sl[Q],extra[Q],width[Q];
#pragma unroll
    for(int u=0;u<Q;++u) {
        int q=(t>>9)+2*u;
        const int* p=ids+2051*q;
        int w=q<nq?steps[q*kStepCount+kStepWidth]:0;
        width[u]=w;
        b[u]=i<w?p[i]>>2:-1;
        extra[u]=-1;
        if(i<w) {
            int d=p[min(i+3,w-1)]>>2;
            int next=i+4<w?p[i+4]>>2:-1;
            if(d!=b[u] && d!=next) extra[u]=d;
        }
    }
#pragma unroll
    for(int u=0;u<Q;++u) sl[u]=b[u]>=0?m.page_table[b[u]]:-1;
    __syncthreads();
#pragma unroll
    for(int u=0;u<Q;++u) {
        int q=(t>>9)+2*u;
        const int* p=ids+2051*q;
        int w=width[u];
        if(b[u]>=0) visit(b[u],sl[u]);
        if(extra[u]>=0) visit(extra[u],m.page_table[extra[u]]);
        if(i+2<w) {
            int x=p[i+1]>>2,y=p[i+2]>>2,z=p[min(i+3,w-1)]>>2;
            if(x!=b[u] && x!=y) visit(x,m.page_table[x]);
            if(y!=b[u] && y!=z) visit(y,m.page_table[y]);
        }
    }
    if(t<3*nq) {
        int q=t/3,k=t%3;
        const int* p=ids+2051*q+2048;
        if(2048+k<steps[q*kStepCount+kStepWidth] && (!k || (p[k-1]>>2)!=(p[k]>>2))) visit(p[k]>>2,m.page_table[p[k]>>2]);
    }
    int nh=__reduce_add_sync(~0u,hits);
    if(!lane) atomicAdd(&lookups,nh);
    __syncthreads();
    // Two disjoint sweeps. Pack counts of cold and referenced candidates
    // into separate half words. A referenced victim requires a full first pass.
    int local[4], kind[4];
#pragma unroll
    for (int u=0;u<4;++u) {
        int j = (hand+t+1024*u)&4095;
        int mine = used[j];
        int k = mine ? 0 : (old[u] < 0 || !ref[u]) ? 1 : 65536;
        kind[u] = k;
        unsigned cold = __ballot_sync(~0u,k==1), hot = __ballot_sync(~0u,k==65536);
        unsigned before = (1u<<lane)-1;
        local[u] = __popc(cold&before) + (__popc(hot&before)<<16);
        if (!lane) prefix[32*u+warp] = __popc(cold) + (__popc(hot)<<16);
    }
    __syncthreads();
    int p0=prefix[lane],p1=prefix[32+lane],p2=prefix[64+lane],p3=prefix[96+lane];
    int s0=__reduce_add_sync(~0u,p0),s1=__reduce_add_sync(~0u,p1);
    int s2=__reduce_add_sync(~0u,p2),s3=__reduce_add_sync(~0u,p3);
    int offset[4]={0,s0,s0+s1,s0+s1+s2};
    int total=s0+s1+s2+s3, cold=total&65535, need=count;
    int placed = min(need,cold+(total>>16));
    int rank[4];
#pragma unroll
    for (int u=0;u<4;++u) {
        int v = local[u]+offset[u]+__reduce_add_sync(~0u,lane<warp?prefix[32*u+lane]:0);
        local[u]=v&65535;
        rank[u] = kind[u]==1 ? (v&65535) : cold+(v>>16);
        if (kind[u] && rank[u]+1 == need) stop = t+1024*u+1;
    }
    // Each cold prefix already tells us whether the hand reached
    // that slot, even before the winning lane publishes the final cut.
#pragma unroll
    for (int u=0;u<4;++u) {
        int j=(hand+t+1024*u)&4095;
        int k=rank[u];
        if (!kind[u] || k<placed) {
            m.slot_stamp[j]=epoch;
            m.slot_ref[j]=1;
        } else if (kind[u]==65536 && local[u]<need) m.slot_ref[j]=0;
        if (kind[u] && k<placed) {
            m.miss_slot[k]=j;
            if(old[u]>=0) m.page_table[old[u]]=-1;
            int b=misses[k];
            m.slot_block[j]=b;
            m.page_table[b]=j;
        }
    }
    for (int k=t;k<min(need,4096);k+=1024) {
        int b=misses[k];
        m.miss_block[k]=b;
        if (k>=placed) m.page_table[b]=-1;
    }
    __syncthreads();
    int cut=stop;
    if (!t) {
        m.ctl[0]=epoch;
        m.ctl[1]=(hand+cut)&4095;
        m.ctl[2]=placed;
        if (placed<need) ++m.ctl[3];
        auto c=reinterpret_cast<unsigned long long*>(m.ctl+4);
        c[0]+=placed; c[1]+=lookups; ++c[2];
    }
}

void launch_resolve_fast(KvStreamMap m,const int* ids,const int* steps,int nq,cudaStream_t cs) {
    if(nq<=2) resolve_fast_kernel<1><<<1,1024,0,cs>>>(m,ids,steps,nq);
    else if(nq<=4) resolve_fast_kernel<2><<<1,1024,0,cs>>>(m,ids,steps,nq);
    else resolve_fast_kernel<4><<<1,1024,0,cs>>>(m,ids,steps,nq);
}

template<int Q>
__global__ void __launch_bounds__(1024) resolve_cached_kernel(KvStreamMap m,const int* ids,const int* steps,int nq) {
    __shared__ int used[4096],misses[4096],prefix[128],count,lookups,stop;
    __shared__ unsigned seen[3201];
    int t=threadIdx.x,lane=t&31,warp=t>>5;
    int epoch=m.ctl[0]+1,hand=m.ctl[1];
    int pre[Q];
#pragma unroll
    for(int u=0;u<Q;++u) {
        int q=(t>>9)+2*u;
        pre[u]=q<nq?ids[q*9552+(t&511)]:INT_MIN;
    }
    int extra=t<2*nq?ids[9552*(t>>1)+512+(t&1)]:INT_MIN;
    int nn=t<nq?ids[9552*t+514]:0;
    int4 stamp=reinterpret_cast<const int4*>(m.slot_stamp)[t];
    int stamps[]={stamp.x,stamp.y,stamp.z,stamp.w};
    int old[4],ref[4];
    int4 o=reinterpret_cast<const int4*>(m.slot_block)[t];
    int4 f=reinterpret_cast<const int4*>(m.slot_ref)[t];
    old[0]=o.x;old[1]=o.y;old[2]=o.z;old[3]=o.w;
    ref[0]=f.x;ref[1]=f.y;ref[2]=f.z;ref[3]=f.w;
    if(!t) count=stop=0;
#pragma unroll
    for(int u=0;u<4;++u) {

        used[t+1024*u]=0;
        if(t+1024*u<3201) seen[t+1024*u]=0;
    }
    // Page codes occupy [0,514). The following count includes cross-query duplicates.
    __syncthreads();
    auto mark=[&](int code) {
        if(code>=0) atomicExch(used+code,1);
        else if(code!=INT_MIN) {
            int b=~code;
            unsigned bit=1u<<(b&31);
            if(!(atomicOr(seen+(b>>5),bit)&bit)) {
                int index=atomicAdd(&count,1);
                if(index<4096) misses[index]=b;
            }
        }
    };
#pragma unroll
    for(int u=0;u<Q;++u) mark(pre[u]);
    if(!warp) {
        int tot=__reduce_add_sync(~0u,nn);
        if(!lane) lookups=tot;
        mark(extra);
    }
    __syncthreads();
    // Two disjoint sweeps. Pack counts of cold and referenced candidates
    // into separate half words. A referenced victim requires a full first pass.
    int local[4],kind[4],sum=0;
    __shared__ int base;
#pragma unroll
    for(int u=0;u<4;++u) {
        int j=t*4+u;
        int k=used[j]?0:(old[u]<0 || !ref[u])?1:65536;
        local[u]=sum;
        kind[u]=k;
        sum+=k;
    }
    int part=sum;
    for(int o=1;o<32;o*=2) {
        int y=__shfl_up_sync(~0u,part,o);
        if(lane>=o)part+=y;
    }
    if(lane==31)prefix[warp]=part;
    if(t==hand/4) {
        int pos=0;
#pragma unroll
        for(int u=0;u<4;++u) if(u<(hand&3)) pos+=kind[u];
        base=part-sum+pos;
    }
    __syncthreads();
    int pv=prefix[lane];
    int total=__reduce_add_sync(~0u,pv),cold=total&65535,need=count;
    int off=part-sum+__reduce_add_sync(~0u,lane<warp?pv:0)-base-__reduce_add_sync(~0u,lane<hand/128?pv:0);
    int placed = min(need,cold+(total>>16));

#pragma unroll
    for(int u=0;u<4;++u) {
        int j=4*t+u;
        int v=local[u]+off+(j<hand?total:0);
        int k=kind[u]==1?(v&65535):cold+(v>>16);
        bool take=kind[u] && k<placed;
        if(kind[u] && k+1==need) stop=j-hand+1;
        if(!kind[u] || take) stamps[u]=epoch;
        if(!kind[u] || take || (v&65535)<need) ref[u]=!kind[u] || take;
        if(take) {
            if(old[u]>=0) m.page_table[old[u]]=-1;
            old[u]=misses[k];
            used[k]=j;
        }
    }
    reinterpret_cast<int4*>(m.slot_block)[t]=make_int4(old[0],old[1],old[2],old[3]);
    reinterpret_cast<int4*>(m.slot_stamp)[t]=make_int4(stamps[0],stamps[1],stamps[2],stamps[3]);
    reinterpret_cast<int4*>(m.slot_ref)[t]=make_int4(ref[0],ref[1],ref[2],ref[3]);
    __syncthreads();
    for(int k=t;k<min(need,4096);k+=1024) {
        int b=misses[k];
        m.miss_block[k]=b;
        if(k<placed) {
            int j=used[k];m.miss_slot[k]=j;m.page_table[b]=j;
        }
    }
    int cut=stop;
    if (!t) {
        m.ctl[0]=epoch;
        m.ctl[1]=(hand+cut)&4095;
        m.ctl[2]=placed;
        if (placed<need) ++m.ctl[3];
        auto c=reinterpret_cast<unsigned long long*>(m.ctl+4);
        c[0]+=placed; c[1]+=lookups; ++c[2];
    }
}

void launch_resolve_cached(KvStreamMap m,const int* ids,const int* steps,int nq,cudaStream_t cs) {
    if(nq<=2) resolve_cached_kernel<1><<<1,1024,0,cs>>>(m,ids,steps,nq);
    else if(nq<=4) resolve_cached_kernel<2><<<1,1024,0,cs>>>(m,ids,steps,nq);
    else resolve_cached_kernel<4><<<1,1024,0,cs>>>(m,ids,steps,nq);
}

// Lean per-kernel parameter structs to stay well within CUDA's 4 KB pass-by-value kernel argument limit.
struct KvResolveMapGroups {
    KvStreamMap map[kKvResolveMaxGroups];
    int first[kKvResolveMaxGroups];
    int ntok[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvResolveMapGroups) <= 2048, "sm_86 4KB kernel param limit");

struct KvCopyGroups {
    int32_t* ctl[kKvResolveMaxGroups];
    int32_t* miss_block[kKvResolveMaxGroups];
    int32_t* miss_slot[kKvResolveMaxGroups];
    Runs runs[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvCopyGroups) <= 2048, "sm_86 4KB kernel param limit");

// One block per distinct streamed slot: resolves all ntok[g] contiguous rows of slot g in a single epoch.
__global__ void __launch_bounds__(RT) resolve_groups_kernel(KvResolveMapGroups mg, const int32_t* __restrict__ ids,
                                                            const int32_t* __restrict__ steps, int cap, int page_size) {
    const unsigned g = blockIdx.x;
    if ((int) g >= mg.ng) return;
    const KvStreamMap m = mg.map[g];
    const int first = mg.first[g];
    const int n_q = mg.ntok[g];
    resolve_body(m, ids + (long long) first * cap, steps + (long long) first * kStepCount, n_q, cap, page_size);
}

// One block-row per distinct streamed slot (blockIdx.y = g): copies that slot's missed blocks from host into VRAM.
__global__ void copy_groups_kernel(KvCopyGroups cg) {
    const unsigned g = blockIdx.y;
    if ((int) g >= cg.ng) return;
    const int need = cg.ctl[g][2];
    if (need <= 0) return;
    const int32_t* miss_block = cg.miss_block[g];
    const int32_t* miss_slot = cg.miss_slot[g];
    const Runs r = cg.runs[g];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = miss_block[k], sl = miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
}

// One block per missed block (grid-stride): copy its runs from the host copy into its slot, 16 B per thread.
__global__ void copy_kernel(KvStreamMap m, Runs r) {
    const int need = m.ctl[2];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
}

__global__ void reset_kernel(KvStreamMap m) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    for (long long i = i0; i < m.n_blocks; i += st) m.page_table[i] = -1;
    for (long long i = i0; i < m.n_slots; i += st) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < kKvCtlInts) m.ctl[i0] = 0;
}

__global__ void ring_kernel(int32_t* table, long long n_blocks, long long n_slots) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n_blocks;
         i += (long long) gridDim.x * blockDim.x)
        table[i] = (int32_t) (i % n_slots);
}

}  // namespace

uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvHybrid)
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 +
               rows * kv_q4_bytes_per_head((int) s.head_dim);
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                : rows * (uint64_t) s.head_dim * 2 * 2;
}

void kv_stream_reset(const KvStreamMap& m, void* stream) {
    reset_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m);
    check("reset");
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream) {
    kv_stream_resolve_cached(m,slots,host,fmt,ids,steps,n_q,cap,s,stream,nullptr);
}

void kv_stream_resolve_cached(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream, const int32_t* cached) {
    if (n_q <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    // one sweep step looks at RT consecutive slots `(hand + thread) % n_slots`; with fewer slots than RT two
    // threads see the same slot and may both take it for two different misses.  The engine never streams with fewer
    // than qsa_kv_resident_min() / page_size = 5,120 slots, so this is a guard, not a limit.
    if (m.n_slots < RT) {
        std::fprintf(stderr, "kv_stream: %lld slots is fewer than the resolve block (%d): the clock sweep would take a "
                             "slot twice\n", (long long) m.n_slots, RT);
        std::exit(1);
    }
    static const bool fast = [] {
        const char* v = std::getenv("STRATA_QSA_RESOLVE_FAST");
        return v && std::atoi(v) == 1;
    }();
    if (fast && m.n_blocks <= 102402 && m.n_slots == 4096 && cap == 2051 && s.page_size == 4 && n_q <= 8) {
        static std::atomic<bool> noted{false};
        if (n_q >= 2 && !noted.exchange(true)) std::fprintf(stderr, "STRATA_QSA_RESOLVE_FAST=1 n=%d\n", int(n_q));
        if (cached) launch_resolve_cached(m,cached,steps,int(n_q),(cudaStream_t)stream);
        else launch_resolve_fast(m,ids,steps,int(n_q),(cudaStream_t)stream);
    } else resolve_kernel<<<1, RT, 0, (cudaStream_t) stream>>>(m, ids, steps, (int) n_q, (int) cap, (int) s.page_size);
    check("resolve");
    copy_kernel<<<96, 128, 0, (cudaStream_t) stream>>>(m, runs_of(slots, host, fmt, s));
    check("copy");
}

void kv_stream_resolve_groups(const KvResolveGroups& g, const int32_t* ids, const int32_t* steps, int64_t cap,
                              const QsaShapes& s, void* stream) {
    if (g.ng <= 0) return;
    if (g.ng > kKvResolveMaxGroups) {
        std::fprintf(stderr, "kv_stream_resolve_groups: ng %d exceeds %d\n", g.ng, kKvResolveMaxGroups);
        std::exit(1);
    }
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream_resolve_groups: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    KvResolveMapGroups mg{};
    KvCopyGroups cg{};
    mg.ng = cg.ng = g.ng;
    for (int i = 0; i < g.ng; ++i) {
        if (g.ntok[i] < 1 || g.map[i].n_slots < RT || !g.map[i].page_table || !g.map[i].ctl) {
            std::fprintf(stderr, "kv_stream_resolve_groups: invalid group %d (ntok=%d, n_slots=%lld)\n", i, g.ntok[i],
                         (long long) g.map[i].n_slots);
            std::exit(1);
        }
        // Hard invariant: every group MUST target a physically distinct KvStreamMap so CTAs never race on one map.
        for (int j = 0; j < i; ++j) {
            if (g.map[i].page_table == g.map[j].page_table || g.map[i].ctl == g.map[j].ctl) {
                std::fprintf(stderr, "kv_stream_resolve_groups: duplicate KvStreamMap between groups %d and %d\n", j, i);
                std::exit(1);
            }
        }
        mg.map[i] = g.map[i];
        mg.first[i] = g.first[i];
        mg.ntok[i] = g.ntok[i];
        cg.ctl[i] = g.map[i].ctl;
        cg.miss_block[i] = g.map[i].miss_block;
        cg.miss_slot[i] = g.map[i].miss_slot;
        cg.runs[i] = runs_of(g.slots[i], g.host[i], g.fmt[i], s);
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    resolve_groups_kernel<<<(unsigned) g.ng, RT, 0, cs>>>(mg, ids, steps, (int) cap, (int) s.page_size);
    check("resolve groups");
    const unsigned copy_x = g.ng <= 1 ? 96u : (g.ng == 2 ? 48u : 32u);
    copy_groups_kernel<<<dim3(copy_x, (unsigned) g.ng), 128, 0, cs>>>(cg);
    check("copy groups");
}

void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream) {
    ring_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(page_table, n_blocks, n_slots);
    check("ring table");
}

void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots, run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync(r.dst[a] + sl * r.len[a], r.src[a] + b * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("ring restore");
        b += run;
    }
}

void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream) {
    if (n_blocks <= 0) return;
    const Runs r = runs_of(stage, host, fmt, s);
    for (int a = 0; a < r.n; ++a)
        if (cudaMemcpyAsync(r.dst[a], r.src[a], (size_t) (n_blocks * r.len[a]), cudaMemcpyDefault,
                            (cudaStream_t) stream) != cudaSuccess)
            check("stage");
}

void kv_unstage_to_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                        const QsaShapes& s, void* stream) {
    if (b1 <= b0) return;
    const Runs r = runs_of(stage, host, fmt, s);   // src: the host copy, dst: the staging pool (identity layout both)
    for (int a = 0; a < r.n; ++a)
        if (cudaMemcpyAsync((void*) (r.src[a] + b0 * r.len[a]), r.dst[a] + b0 * r.len[a], (size_t) ((b1 - b0) * r.len[a]),
                            cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
            check("unstage");
}

KvStreamCounters kv_stream_counters(const KvStreamMap& m) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (m.ctl == nullptr || cudaMemcpy(c, m.ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) return r;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    r.overflow_count = (uint32_t) c[3];
    return r;
}

}  // namespace strata::kernels
