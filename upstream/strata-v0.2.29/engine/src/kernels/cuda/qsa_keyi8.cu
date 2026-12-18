// src/kernels/cuda/qsa_keyi8.cu - the STRATA_QSA_KEYI8 module: the env-gate definitions (moved from
// qsa.cu), the int8-capable TC block scorers, the DX decode scorers (fp32 tiled / int8 IDP.4A / fp16 MMA /
// s8 MMA), the two-stage scan's stage-1 kernels and the DX launch/routing (scores_dx_device /
// scores_dx_launch / qsa_block_scores_dx).  Split out of qsa_select.cu.
#include "strata/kernels/single_layout.hpp"
#include "strata/kernels/single.cuh"
#include "strata/kernels/qsa_keyi8.hpp"

#include "strata/kernels/qsa_select.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {

// the module's own copies of qsa_select.cu's anonymous-namespace indexer geometry (the moved kernels use these)
constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;

// the tail block n_bid of each query: exactly block_scores_kernel's arithmetic for that block (qsa_select.cu's;
// declared in qsa_keyi8.hpp, defined here so both TUs link to this one instance)
__global__ void __launch_bounds__(32) block_scores_tail_kernel(const float* __restrict__ dead,
                                                               const float* __restrict__ q_idx,
                                                               const int32_t* __restrict__ steps,
                                                               int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    if (n_bid >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + n_bid] = score;
    }
}

// ---- the env gates (moved from qsa.cu) ----

int qsa_key_i8() {
#if defined(__HIPCC__)
    return 0;   // the int8-key hybrid is this tree's CUDA DX-scorer feature (qsa.hpp's gate doc)
#else
    // STRATA_QSA_KEYI8, read once (the qsa_key_f16 pattern): 0 off, 1 int8 keys + fp16 dot, 2 int8 + __dp4a
    static const int v = [] {
        const char* e = std::getenv("STRATA_QSA_KEYI8");
        const int n = e == nullptr ? 0 : std::atoi(e);
        const int c = n < 0 ? 0 : (n > 2 ? 2 : n);
        // Gate-active marker (the e2e A/B's proof arm B really engaged the gate): printed exactly once, at the
        // first query - engine start.  "off" prints too, so arm A's log states the baseline positively.
        if (singleq::enabled()) {
            std::fprintf(stderr, "strata: STRATA_SINGLE_MMA=1 INT8 m16n8k32, 16 rows/2112 B, 132 B per key\n");
            return c;
        }
        std::fprintf(stderr, "strata: STRATA_QSA_KEYI8=%d (%s) pooled rows %s\n", c,
                     c == 0 ? "off" : c == 1 ? "int8+fp16 (deprecated)" : "int8+dp4a",
                     c == 0 ? "fp32/fp16" : "int8_g32 160 B");
        return c;
    }();
    return v;
#endif
}

int qsa_2s() {
#if defined(__HIPCC__)
    return 0;   // two-stage scan needs the DX int8 stage-2 consumer; this tree's CUDA feature
#else
    // STRATA_QSA_2S, read once (the qsa_key_f16 pattern): stage 1 = chunk-mean summary (bsum), stage 2 = DX int8
    static const int v = [] {
        const char* e = std::getenv("STRATA_QSA_2S");
        const int c = e != nullptr && e[0] == '1' && e[1] == '\0' ? 1 : 0;
        if (c != 0)
            std::fprintf(stderr, "strata: STRATA_QSA_2S=1 (two-stage block scan: chunk-mean stage 1 -> DX int8 stage 2)\n");
        return c;
    }();
    return v;
#endif
}

int qsa_dxmma() {
#if defined(__HIPCC__)
    return 0;   // the MMA consumer is CUDA-only (mma.sync.aligned.m16n8k16)
#else
    // STRATA_QSA_DXMMA, read once: the fp16 MMA int8 scorer replaces the per-thread IDP.4A stream when NCU
    // says the LSU/MIO pipe, not DRAM, is the ceiling.  Same scores (per-head relu, head sum), fp16-rounded.
    static const int v = [] {
        const char* e = std::getenv("STRATA_QSA_DXMMA");
        const int c = e != nullptr && e[0] == '1' && e[1] == '\0' ? 1
                    : e != nullptr && e[0] == '2' && e[1] == '\0' ? 2 : 0;
        if (c != 0)
            std::fprintf(stderr, "strata: STRATA_QSA_DXMMA=%d (%s)\n", c,
                         c == 1 ? "fp16 m16n8k16 MMA int8 scorer" : "int8 m16n8k16 MMA scorer, per-group scale");
        return c;
    }();
    return v;
#endif
}

// ---- the FP16/BF16 pack helpers and the guarded TC scorer kernels (qsa_select.cu's TC region) ----

// ---- QSA select on tensor cores (perf-review, after D-1): the block scores of many queries are one GEMM,
// rows (query, indexer head) x columns (blocks), K = 128, with relu per head summed. 3xTF32 (each operand split
// into a TF32 hi and lo part, hi*hi + hi*lo + lo*hi) keeps FP32-level accuracy; the summation order differs from
// the warp kernel, so a score can move in its last bits and a near-tie can select differently (not bitwise).
// Blocks < n_bid only; the tail block n_bid (the `dead` key, +1e9) is scored by the warp kernel's own code.

#if !defined(__HIPCC__)
template <bool USE_BF16>
__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
#if !STRATA_SEL_SM80
    (void) a; (void) b;
    return 0u;
#else
    uint32_t r;
    if constexpr (USE_BF16) {
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    } else {
        asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    }
    return r;
#endif
}
// Exact 22-bit Ozaki FP16 pair split: x ~= hi + lo / 2048.0f, with |hi| <= 65504 and |x - hi| < 16 -> |(x - hi) * 2048| < 32768.
// Finite guard avoids inf - inf -> NaN if |x| >= 65520 or x is non-finite.
constexpr float kOzakiF16Scale = 2048.0f;
constexpr float kOzakiF16InvScale = 1.0f / 2048.0f;
__device__ __forceinline__ void pack_ozaki_fp16x2(float a, float b, uint32_t& hi, uint32_t& lo) {
#if !STRATA_SEL_SM80
    (void) a; (void) b;
    hi = 0u; lo = 0u;
#else
    uint32_t h;
    float ha, hb;
    asm("{\n\t"
        "  .reg .b16 h0, h1;\n\t"
        "  cvt.rn.f16x2.f32 %0, %4, %3;\n\t"
        "  mov.b32 {h0, h1}, %0;\n\t"
        "  cvt.f32.f16 %1, h0;\n\t"
        "  cvt.f32.f16 %2, h1;\n\t"
        "}"
        : "=r"(h), "=f"(ha), "=f"(hb)
        : "f"(a), "f"(b));
    const float ra = (fabsf(ha) <= 65504.0f) ? (a - ha) * kOzakiF16Scale : 0.0f;
    const float rb = (fabsf(hb) <= 65504.0f) ? (b - hb) * kOzakiF16Scale : 0.0f;
    uint32_t l;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(l) : "f"(ra), "f"(rb));
    hi = h;
    lo = l;
#endif
}
template <bool USE_BF16>
__device__ __forceinline__ void mma_f16_k16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
#if !STRATA_SEL_SM80
    (void) c; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
    __trap();
#else
    if constexpr (USE_BF16) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
#endif
}


constexpr int TC2_BK = IDX_DIM / 2;       // 64 dims per SMEM half-stage -> 16,384 B <= 32 KiB carveout!
union SmemTcV2 {
    uint2 sK[TC_NB][TC2_BK];                   // 16,384 B (3xTF32 half-K): {bh, bl} XOR-swizzled by (row & 3) << 2
    float red[IDX_HEADS][TC_QT][TC_NB + 1];    //  8,448 B (epilogue): per-head ReLU partial scores
};

// V2 exact 3xTF32 tensor-core block scorer (sm_80+, default ON, opt-out STRATA_SELECT_TC_V2=0):
// Bit-for-bit identical scores to block_scores_tc_kernel:
//   (1) early CTA exit before loading q_idx when b_first >= hi_nbid;
//   (2) 1 warp = 1 indexer head holding its 16-query slice in registers (0 sQ SMEM, 0 spills, 4x fewer Q cvt.rna.tf32);
//   (3) half-K pre-split uint2 sK[32][64] = {bh, bl} XOR-swizzled (16.4 KB SMEM <= 32 KiB carveout -> 3+ CTAs/SM);
//   (4) grid (qtiles, btiles) with TC2_ITER=8 for L2 key sharing + 100% coalesced 128-B output stores.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__global__ void __launch_bounds__(128, 3)
#else
__global__ void __launch_bounds__(128, 2)
#endif
block_scores_tc_v2_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                          const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                          float* __restrict__ out, int key_f16, int key_i8) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2 U;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TC_QT;
    const int64_t b_first = (int64_t) blockIdx.y * TC2_ITER * TC_NB;
    const int my_nbid = (lane < TC_QT && q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    hi_nbid = __shfl_sync(0xffffffffu, hi_nbid, 0);
    if (b_first >= reach || b_first >= hi_nbid) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    float qv[16][4];
    {
        const bool r0 = q0 + gid < nq, r1 = q0 + gid + 8 < nq;
        const float* qa = q_idx + (r0 ? q0 + gid : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
        const float* qb = q_idx + (r1 ? q0 + gid + 8 : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            qv[s][0] = r0 ? qa[8 * s] : 0.f;
            qv[s][1] = r1 ? qb[8 * s] : 0.f;
            qv[s][2] = r0 ? qa[8 * s + 4] : 0.f;
            qv[s][3] = r1 ? qb[8 * s + 4] : 0.f;
        }
    }
#else
    uint32_t qh[16][4], ql[16][4];
    {
        const bool r0 = q0 + gid < nq, r1 = q0 + gid + 8 < nq;
        const float* qa = q_idx + (r0 ? q0 + gid : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
        const float* qb = q_idx + (r1 ? q0 + gid + 8 : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const float f0 = r0 ? qa[8 * s] : 0.f;
            const float f1 = r1 ? qb[8 * s] : 0.f;
            const float f2 = r0 ? qa[8 * s + 4] : 0.f;
            const float f3 = r1 ? qb[8 * s + 4] : 0.f;
            qh[s][0] = tf32_hi(f0); ql[s][0] = tf32_hi(f0 - __uint_as_float(qh[s][0]));
            qh[s][1] = tf32_hi(f1); ql[s][1] = tf32_hi(f1 - __uint_as_float(qh[s][1]));
            qh[s][2] = tf32_hi(f2); ql[s][2] = tf32_hi(f2 - __uint_as_float(qh[s][2]));
            qh[s][3] = tf32_hi(f3); ql[s][3] = tf32_hi(f3 - __uint_as_float(qh[s][3]));
        }
    }
#endif
    for (int it = 0; it < TC2_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TC2_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int i = t; i < TC_NB * (TC2_BK / 4); i += 128) {
                const int r = i >> 4, c = i & 15;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (b0 + r < hi_nbid && b0 + r < max_blocks)
                    v = qsa_key4(pooled, (b0 + r) * IDX_DIM + kh * TC2_BK + c * 4, key_f16, key_i8);
                const int c_swz = (c ^ (r & 3)) * 4;
                const uint32_t h0 = tf32_hi(v.x), h1 = tf32_hi(v.y), h2 = tf32_hi(v.z), h3 = tf32_hi(v.w);
                const uint32_t l0 = tf32_hi(v.x - __uint_as_float(h0)), l1 = tf32_hi(v.y - __uint_as_float(h1));
                const uint32_t l2 = tf32_hi(v.z - __uint_as_float(h2)), l3 = tf32_hi(v.w - __uint_as_float(h3));
                uint2* dst = &U.sK[r][c_swz];
                dst[0] = make_uint2(h0, l0);
                dst[1] = make_uint2(h1, l1);
                dst[2] = make_uint2(h2, l2);
                dst[3] = make_uint2(h3, l3);
            }
            __syncthreads();
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int sg = kh * 8 + s;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                uint32_t ah_s[4], al_s[4];
                ah_s[0] = tf32_hi(qv[sg][0]); ah_s[1] = tf32_hi(qv[sg][1]);
                ah_s[2] = tf32_hi(qv[sg][2]); ah_s[3] = tf32_hi(qv[sg][3]);
                al_s[0] = tf32_hi(qv[sg][0] - __uint_as_float(ah_s[0]));
                al_s[1] = tf32_hi(qv[sg][1] - __uint_as_float(ah_s[1]));
                al_s[2] = tf32_hi(qv[sg][2] - __uint_as_float(ah_s[2]));
                al_s[3] = tf32_hi(qv[sg][3] - __uint_as_float(ah_s[3]));
#endif
                const int swz = (gid & 3) << 2;
                const int c0 = (8 * s + tig) ^ swz, c1 = (8 * s + 4 + tig) ^ swz;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint2* kr = &U.sK[n * 8 + gid][0];
                    const uint2 k0 = kr[c0], k1 = kr[c1];
                    const uint32_t bh[2] = {k0.x, k1.x};
                    const uint32_t bl[2] = {k0.y, k1.y};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    mma_tf32(acc[n], al_s, bh);
                    mma_tf32(acc[n], ah_s, bl);
                    mma_tf32(acc[n], ah_s, bh);
#else
                    mma_tf32(acc[n], ql[sg], bh);
                    mma_tf32(acc[n], qh[sg], bl);
                    mma_tf32(acc[n], qh[sg], bh);
#endif
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            U.red[h][gid][c] = acc[n][0] > 0.0f ? acc[n][0] : 0.0f;
            U.red[h][gid][c + 1] = acc[n][1] > 0.0f ? acc[n][1] : 0.0f;
            U.red[h][gid + 8][c] = acc[n][2] > 0.0f ? acc[n][2] : 0.0f;
            U.red[h][gid + 8][c + 1] = acc[n][3] > 0.0f ? acc[n][3] : 0.0f;
        }
        __syncthreads();
        for (int e = t; e < TC_QT * TC_NB; e += 128) {
            const int r = e >> 5, c = e & 31;
            const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
            const int64_t qi = q0 + r, b = b0 + c;
            if (qi >= nq || b >= nbid_r || b >= max_blocks) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += U.red[h2][r][c];
            out[qi * max_blocks + b] = score;
        }
    }
#endif
}

union SmemTcV2F16 {
    uint32_t sK[TCF_NB][IDX_DIM / 2];          //  8,192 B (packed f16x2/bf16x2, XOR-swizzled by (r & 7) << 2)
    float red[IDX_HEADS][TCF_QT][TCF_NB + 8];  // 20,480 B (epilogue: stride 40, 0-way STS.64)
};

// Opt-in FP16/BF16 Tensor Core block scorer (STRATA_SELECT_F16=1 FP16 / =2 BF16, sm_80+):
// 2x TC throughput (m16n8k16 vs m16n8k8 TF32) + 2x larger query tile (TCF_QT=32 -> 2x fewer pooled loads),
// 20.5 KB SMEM -> 4 blocks/SM, STACK:0.
template <bool USE_BF16>
__global__ void __launch_bounds__(128, 3)
block_scores_tc_v2_f16_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                              const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                              float* __restrict__ out, int key_f16, int key_i8) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2F16 U;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TCF_QT;
    const int64_t b_first = (int64_t) blockIdx.y * TCF_ITER * TCF_NB;
    const int my_nbid = (q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    if (b_first >= reach || b_first >= hi_nbid) return;
    const int64_t b_lim = (int64_t) hi_nbid < max_blocks ? (int64_t) hi_nbid : max_blocks;

    uint32_t aq[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int64_t row_a = q0 + m * 16 + gid;
        const int64_t row_b = q0 + m * 16 + gid + 8;
        const bool ra = row_a < nq, rb = row_b < nq;
        const float2* qa2 = reinterpret_cast<const float2*>(q_idx + (ra ? row_a : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        const float2* qb2 = reinterpret_cast<const float2*>(q_idx + (rb ? row_b : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 va0 = ra ? qa2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 vb0 = rb ? qb2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 va1 = ra ? qa2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const float2 vb1 = rb ? qb2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            aq[m][s][0] = pack_f16x2<USE_BF16>(va0.x, va0.y);
            aq[m][s][1] = pack_f16x2<USE_BF16>(vb0.x, vb0.y);
            aq[m][s][2] = pack_f16x2<USE_BF16>(va1.x, va1.y);
            aq[m][s][3] = pack_f16x2<USE_BF16>(vb1.x, vb1.y);
        }
    }

    for (int it = 0; it < TCF_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TCF_ITER + it) * TCF_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        __syncthreads();
#pragma unroll 1
        for (int i = t; i < TCF_NB * (IDX_DIM / 4); i += 128) {
            const int r = i >> 5, c = i & 31;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < b_lim) v = qsa_key4(pooled, (b0 + r) * IDX_DIM + c * 4, key_f16, key_i8);
            const uint32_t p0 = pack_f16x2<USE_BF16>(v.x, v.y);
            const uint32_t p1 = pack_f16x2<USE_BF16>(v.z, v.w);
            const int col_swz = (2 * c) ^ ((r & 7) << 2);
            *reinterpret_cast<uint2*>(&U.sK[r][col_swz]) = make_uint2(p0, p1);
        }
        __syncthreads();
        float acc0[4][4], acc1[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc0[n][0] = acc0[n][1] = acc0[n][2] = acc0[n][3] = 0.f;
            acc1[n][0] = acc1[n][1] = acc1[n][2] = acc1[n][3] = 0.f;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int swz = gid << 2;
            const int c0 = (8 * s + tig) ^ swz;
            const int c1 = (8 * s + 4 + tig) ^ swz;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint32_t* kr = &U.sK[n * 8 + gid][0];
                const uint32_t k0 = kr[c0], k1 = kr[c1];
                mma_f16_k16<USE_BF16>(acc0[n], aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], k0, k1);
                mma_f16_k16<USE_BF16>(acc1[n], aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], k0, k1);
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&U.red[h][gid][c]) =
                make_float2(fmaxf(acc0[n][0], 0.0f), fmaxf(acc0[n][1], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][gid + 8][c]) =
                make_float2(fmaxf(acc0[n][2], 0.0f), fmaxf(acc0[n][3], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][16 + gid][c]) =
                make_float2(fmaxf(acc1[n][0], 0.0f), fmaxf(acc1[n][1], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][16 + gid + 8][c]) =
                make_float2(fmaxf(acc1[n][2], 0.0f), fmaxf(acc1[n][3], 0.0f));
        }
        __syncthreads();
        for (int e = t; e < TCF_QT * TCF_NB; e += 128) {
            const int r = e >> 5, c = e & 31;
            const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
            const int64_t qi = q0 + r, b = b0 + c;
            if (qi >= nq || b >= nbid_r || b >= max_blocks) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += U.red[h2][r][c];
            out[qi * max_blocks + b] = score;
        }
    }
#endif
}

union SmemTcV2Fp16x3 {
    uint2 sK[TC_NB][IDX_DIM / 2];              // 16,384 B (full K=128 {kh, kl} f16x2, XOR-swizzled by (r & 3) << 2)
    float red[IDX_HEADS][TC_QT][TC_NB + 8];    // 10,240 B (epilogue: stride 40 -> 0-way STS.64 & LDS)
};

// Ozaki 3xFP16 Tensor Core block scorer (STRATA_SELECT_F16=3, default on desktop sm_120, sm_80+ capable):
// Same 22-bit mantissa precision as 3xTF32 (q*k ~= qh*kh + (qh*kl + ql*kh)/2048 with separate acc_lo -> zero swamping),
// at 2x peak TC throughput (m16n8k16 vs m16n8k8), single K-stage (all K=128 fits in 16 KiB SMEM -> half the barriers),
// zero Q reconversion inside the tile loop, and 0-spill <=128-reg footprint (4 CTAs/SM on sm_120).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__global__ void __launch_bounds__(128, 4)
#else
__global__ void __launch_bounds__(128, 3)
#endif
block_scores_tc_v2_fp16x3_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                                 const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                                 float* __restrict__ out, int key_f16, int key_i8) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2Fp16x3 U;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TC_QT;
    const int64_t b_first = (int64_t) blockIdx.y * TC2_ITER * TC_NB;
    const int my_nbid = (lane < TC_QT && q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    hi_nbid = __shfl_sync(0xffffffffu, hi_nbid, 0);
    if (b_first >= reach || b_first >= hi_nbid) return;
    const int64_t b_lim = (int64_t) hi_nbid < max_blocks ? (int64_t) hi_nbid : max_blocks;

    uint32_t aq_hi[8][4], aq_lo[8][4];
    {
        const int64_t row_a = q0 + gid;
        const int64_t row_b = q0 + gid + 8;
        const bool ra = row_a < nq, rb = row_b < nq;
        const float2* qa2 = reinterpret_cast<const float2*>(q_idx + (ra ? row_a : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        const float2* qb2 = reinterpret_cast<const float2*>(q_idx + (rb ? row_b : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 va0 = ra ? qa2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 vb0 = rb ? qb2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 va1 = ra ? qa2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const float2 vb1 = rb ? qb2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            pack_ozaki_fp16x2(va0.x, va0.y, aq_hi[s][0], aq_lo[s][0]);
            pack_ozaki_fp16x2(vb0.x, vb0.y, aq_hi[s][1], aq_lo[s][1]);
            pack_ozaki_fp16x2(va1.x, va1.y, aq_hi[s][2], aq_lo[s][2]);
            pack_ozaki_fp16x2(vb1.x, vb1.y, aq_hi[s][3], aq_lo[s][3]);
        }
    }

    for (int it = 0; it < TC2_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TC2_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#pragma unroll
#else
#pragma unroll 1
#endif
        for (int i = t; i < TC_NB * (IDX_DIM / 4); i += 128) {
            const int r = i >> 5, c = i & 31;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < b_lim) v = qsa_key4(pooled, (b0 + r) * IDX_DIM + c * 4, key_f16, key_i8);
            uint32_t kh0, kl0, kh1, kl1;
            pack_ozaki_fp16x2(v.x, v.y, kh0, kl0);
            pack_ozaki_fp16x2(v.z, v.w, kh1, kl1);
            // Pair {8*s+tig, 8*s+4+tig} across lane^2 so LDS.64 feeds HMMA directly with 0 MOVs:
            // sK[r][8*s + 0..3] holds kh pairs, sK[r][8*s + 4..7] holds kl pairs (0-way STS.128 & LDS.64).
            const bool is_lo = (c & 2) != 0;
            const uint32_t recv0 = __shfl_xor_sync(0xffffffffu, is_lo ? kh0 : kl0, 2);
            const uint32_t recv1 = __shfl_xor_sync(0xffffffffu, is_lo ? kh1 : kl1, 2);
            const uint4 packed = is_lo ? make_uint4(recv0, kl0, recv1, kl1) : make_uint4(kh0, recv0, kh1, recv1);
            const int col_swz = (2 * c) ^ ((r & 3) << 2);
            *reinterpret_cast<uint4*>(&U.sK[r][col_swz]) = packed;
        }
        __syncthreads();
        float acc_hi[4][4], acc_lo[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc_hi[n][0] = acc_hi[n][1] = acc_hi[n][2] = acc_hi[n][3] = 0.f;
            acc_lo[n][0] = acc_lo[n][1] = acc_lo[n][2] = acc_lo[n][3] = 0.f;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int c_hi = (8 * s + tig) ^ ((gid & 3) << 2);
            const int c_lo = c_hi ^ 4;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint2* kr = &U.sK[n * 8 + gid][0];
                const uint2 kh = kr[c_hi];
                const uint2 kl = kr[c_lo];
                mma_f16_k16<false>(acc_lo[n], aq_hi[s][0], aq_hi[s][1], aq_hi[s][2], aq_hi[s][3], kl.x, kl.y);
                mma_f16_k16<false>(acc_hi[n], aq_hi[s][0], aq_hi[s][1], aq_hi[s][2], aq_hi[s][3], kh.x, kh.y);
                mma_f16_k16<false>(acc_lo[n], aq_lo[s][0], aq_lo[s][1], aq_lo[s][2], aq_lo[s][3], kh.x, kh.y);
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            const float v0 = fmaf(acc_lo[n][0], kOzakiF16InvScale, acc_hi[n][0]);
            const float v1 = fmaf(acc_lo[n][1], kOzakiF16InvScale, acc_hi[n][1]);
            const float v2 = fmaf(acc_lo[n][2], kOzakiF16InvScale, acc_hi[n][2]);
            const float v3 = fmaf(acc_lo[n][3], kOzakiF16InvScale, acc_hi[n][3]);
            *reinterpret_cast<float2*>(&U.red[h][gid][c])     = make_float2(fmaxf(v0, 0.0f), fmaxf(v1, 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][gid + 8][c]) = make_float2(fmaxf(v2, 0.0f), fmaxf(v3, 0.0f));
        }
        __syncthreads();
        for (int e = t; e < TC_QT * TC_NB; e += 128) {
            const int r = e >> 5, c = e & 31;
            const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
            const int64_t qi = q0 + r, b = b0 + c;
            if (qi >= nq || b >= nbid_r || b >= max_blocks) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += U.red[h2][r][c];
            out[qi * max_blocks + b] = score;
        }
    }
#endif
}
#endif   // !__HIPCC__

// qsa_select.cu's qsa_block_scores_tc f16/bf16 TC launch, moved wholesale into this TU: the template kernel's
// device stubs stay here (nvcc's cross-TU template __global__ instantiation emits local stubs, so the launch
// goes through this plain function instead).  Returns false when the grid would not fit the 65535 limit.
#if !defined(__HIPCC__)
bool block_scores_tc_v2_f16_run(int f16_sel, int adev, const float* pooled, const float* dead,
                                const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                                int64_t reach, float* scores, int kf, int ki8, cudaStream_t stream) {
    const int64_t per_f16 = (int64_t) TCF_NB * TCF_ITER;
    const int64_t btiles_f16 = (reach + per_f16 - 1) / per_f16;
    if (btiles_f16 > 65535 || (nq + TCF_QT - 1) / TCF_QT > 65535) return false;
    static std::atomic<bool> carve_f16[64];
    if (!carve_f16[adev].load(std::memory_order_acquire)) {
        cudaFuncSetAttribute(block_scores_tc_v2_f16_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(block_scores_tc_v2_f16_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
        carve_f16[adev].store(true, std::memory_order_release);
    }
    const dim3 grid((unsigned) ((nq + TCF_QT - 1) / TCF_QT), (unsigned) btiles_f16);
    if (f16_sel == 2) {
        block_scores_tc_v2_f16_kernel<true><<<grid, 128, 0, stream>>>(
            pooled, q_idx, steps, nq, max_blocks, reach, scores, kf, ki8);
    } else {
        block_scores_tc_v2_f16_kernel<false><<<grid, 128, 0, stream>>>(
            pooled, q_idx, steps, nq, max_blocks, reach, scores, kf, ki8);
    }
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc (f16): %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}
#endif

__global__ void __launch_bounds__(128) block_scores_tc_kernel(const float* __restrict__ pooled,
                                                              const float* __restrict__ q_idx,
                                                              const int32_t* __restrict__ steps, int64_t nq,
                                                              int64_t max_blocks, int64_t reach,
                                                              float* __restrict__ out, int key_f16, int key_i8) {
    extern __shared__ __align__(16) float sm[];
    float* sQ = sm;                                   // [TC_QT][TC_QS]
    float* sK = sm + TC_QT * TC_QS;                   // [TC_NB][TC_KS]
    __shared__ int s_nbid[TC_QT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * TC_QT;
    for (int i = t; i < TC_QT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int r = i / (IDX_HEADS * IDX_DIM / 4), c = i % (IDX_HEADS * IDX_DIM / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + r < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + r) * IDX_HEADS * IDX_DIM)[c];
        *reinterpret_cast<float4*>(sQ + r * TC_QS + c * 4) = v;
    }
    if (t < TC_QT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    int lo_nbid = 0x7fffffff, hi_nbid = 0;
    __syncthreads();
    for (int i = 0; i < TC_QT; ++i) {
        if (q0 + i >= nq) break;
        lo_nbid = min(lo_nbid, s_nbid[i]);
        hi_nbid = max(hi_nbid, s_nbid[i]);
    }
    for (int it = 0; it < TC_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.x * TC_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;      // blocks >= every query's n_bid: nothing to score
        __syncthreads();                              // the previous tile's reads are done
        for (int i = t; i < TC_NB * IDX_DIM / 4; i += 128) {
            const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < hi_nbid) v = qsa_key4(pooled, (b0 + r) * IDX_DIM + c * 4, key_f16, key_i8);
            *reinterpret_cast<float4*>(sK + r * TC_KS + c * 4) = v;
        }
        __syncthreads();
        float acc[IDX_HEADS][4];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
        const float* kr = sK + (warp * 8 + gid) * TC_KS;
#pragma unroll 4
        for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
            const float kx0 = kr[k0 + tig], kx1 = kr[k0 + tig + 4];
            uint32_t bh[2], bl[2];
            bh[0] = tf32_hi(kx0);
            bh[1] = tf32_hi(kx1);
            bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
            bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float* qa = sQ + h * IDX_DIM + k0 + tig;
                const float x0 = qa[gid * TC_QS], x1 = qa[(gid + 8) * TC_QS];
                const float x2 = qa[gid * TC_QS + 4], x3 = qa[(gid + 8) * TC_QS + 4];
                uint32_t ah[4], al[4];
                ah[0] = tf32_hi(x0); ah[1] = tf32_hi(x1); ah[2] = tf32_hi(x2); ah[3] = tf32_hi(x3);
                al[0] = tf32_hi(x0 - __uint_as_float(ah[0]));
                al[1] = tf32_hi(x1 - __uint_as_float(ah[1]));
                al[2] = tf32_hi(x2 - __uint_as_float(ah[2]));
                al[3] = tf32_hi(x3 - __uint_as_float(ah[3]));
                mma_tf32(acc[h], al, bh);
                mma_tf32(acc[h], ah, bl);
                mma_tf32(acc[h], ah, bh);
            }
        }
        // relu per head, heads added in order (as the warp kernel), written where the block completed for the query
        const int64_t bc = b0 + warp * 8 + 2 * tig;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int qr = gid + half * 8;
            const int64_t qi = q0 + qr;
            if (qi >= nq) continue;
            const int nb = s_nbid[qr];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int64_t b = bc + j;
                if (b >= nb || b >= max_blocks) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc[h][half * 2 + j];
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

// ---- the DX decode scorers, the two-stage scan's stage-1 kernels and the width round-trip ----

#if !defined(__HIPCC__)
// STRATA_SELECT_LONG (verify.cpp): the long-context decode select, qsa_block_scores_long / qsa_block_topk_long.
// ---- decode block scores bit for bit block_scores_multi_kernel's, without its shuffles (STRATA_SCORES_DX, default on
// 6.x, under STRATA_SELECT_LONG).  The multi kernel gives a block to a warp and pays 5 shuffles per head per (block, query) for 4 products per
// lane: on GP100 a decode window's call costs ~88 us more per query at 300K cells.  Here lane i of warp h builds, for
// block i of a 32-block tile and indexer head h, the same 32-leaf tree as block_scores_multi_kernel's xor butterfly (lanes visited in
// 5-bit-reversed order, depth-first: the xor butterfly's association) for every query of the call at once, the key
// staged once per tile in shared memory and read by all of the queries; the relu sum over the heads then runs in the
// warp kernel's order (0 + r0 + r1 + r2 + r3) from shared memory.  Blocks < n_bid; the tail block n_bid is
// block_scores_tail_kernel's (the multi kernel's arithmetic for it).  A fixed grid strides over the tiles below the
// call's largest n_bid (capturable).

// STRATA_QSA_KEYI8 (qsa.hpp): the pooled rows are int8_g32 - IDX_DIM x int8 + IDX_DIM/32 x __half per-32-dim
// group scales, IDX_DIM + IDX_DIM/16 bytes per row (136 at IDX_DIM 128) - and this kernel is the only scorer.
// key_i8 == 1 dequantizes the keys to fp16 at load (one __half mul per element by its group scale) against
// queries folded fp32 -> fp16 at load, the 4-dim leaf dot in fp16 and the octet tree unchanged; key_i8 == 2
// keeps both sides int8 (queries quantized per 8-dim group at load, the variant the capture sim passed) and
// dots with __dp4a: score_b = sum_h relu(sum_g u_hg * v_bg * D_hg), D the EXACT int32 dot of the 8-dim group,
// the scale product one fp32 FMA per group.  The tail block stays block_scores_tail_kernel's (fp32 `dead`).
template <int NQ>
__global__ void __launch_bounds__(DX_T) block_scores_dx_kernel(const float* __restrict__ pooled,
                                                               const float* __restrict__ q_idx,
                                                               const int32_t* __restrict__ steps, int64_t max_blocks,
                                                               float* __restrict__ out, int key_f16, int key_i8) {
    extern __shared__ __align__(16) float dx_smem[];
    float* Ks = dx_smem;                                 // [DX_NB][DX_KS]
    float* Qs = Ks + DX_NB * DX_KS;                      // [NQ][IDX_HEADS][IDX_DIM]
    float* Ds = Qs + NQ * IDX_HEADS * IDX_DIM;           // [NQ][IDX_HEADS][DX_NB]: each head's sum, for the relu pass
    __shared__ int64_t s_nbid[NQ];
    const int t = threadIdx.x, lane = t & 31, h = t >> 5;
    if (t < NQ) s_nbid[t] = steps[t * kStepCount + kStepNBid];
    __syncthreads();
    int64_t top = 0;
#pragma unroll
    for (int q = 0; q < NQ; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if (top > max_blocks) top = max_blocks;
    if ((int64_t) blockIdx.x * DX_NB >= top) return;     // CTA-uniform
    const int64_t stride = (int64_t) gridDim.x * DX_NB;

    if (key_i8 != 0) {
        const size_t rowb = IDX_DIM + IDX_DIM / 16 + 24;      // the int8_g32 row: data + __half group scales
        const int8_t* src8 = (const int8_t*) pooled;
        if (key_i8 == 1) {
            __half* Kh = reinterpret_cast<__half*>(dx_smem);            // [DX_NB][IDX_DIM] dequantized fp16 keys
            __half* Sch = Kh + DX_NB * IDX_DIM;                         // [DX_NB][IDX_DIM/32] group scales
            __half2* Qs = reinterpret_cast<__half2*>(Sch + DX_NB * (IDX_DIM / 32));  // [NQ][IDX_HEADS][IDX_DIM/2]
            float* Ds = reinterpret_cast<float*>(Qs + NQ * IDX_HEADS * IDX_DIM / 2);
            for (int i = t; i < NQ * IDX_HEADS * IDX_DIM / 4; i += DX_T) {   // queries: fp32 -> fp16 at load
                const float4 q4 = reinterpret_cast<const float4*>(q_idx)[i];
                __half2* dst = Qs + 2 * i;
                dst[0] = __halves2half2(__float2half_rn(q4.x), __float2half_rn(q4.y));
                dst[1] = __halves2half2(__float2half_rn(q4.z), __float2half_rn(q4.w));
            }
            const __half2* krow2 = reinterpret_cast<const __half2*>(Kh) + lane * (IDX_DIM / 2);
            for (int64_t b0 = (int64_t) blockIdx.x * DX_NB; b0 < top; b0 += stride) {
                for (int i = t; i < DX_NB * (IDX_DIM / 32); i += DX_T) {   // the tile's group scales
                    const int64_t row = b0 + i / (IDX_DIM / 32);
                    Sch[i] = row < top ? __ldg(reinterpret_cast<const __half*>(src8 + (size_t) row * rowb + IDX_DIM)
                                               + i % (IDX_DIM / 32))
                                       : __float2half_rn(0.f);
                }
                __syncthreads();
                for (int i = t; i < DX_NB * (IDX_DIM / 8); i += DX_T) {    // dequantize: 8 int8 x one scale
                    const int row = i / (IDX_DIM / 8), c8 = i % (IDX_DIM / 8);
                    int2 w = make_int2(0, 0);
                    if (b0 + row < top)
                        w = __ldg(reinterpret_cast<const int2*>(src8 + (size_t) (b0 + row) * rowb + c8 * 8));
                    const float sf = __half2float(Sch[row * (IDX_DIM / 32) + c8 / 4]);
                    // an 8-int8 chunk dequantizes to 8 halves = FOUR half2: the offset is c8*4, not c8*2
                    // (c8*2 overlapped chunks and left half of each row unwritten - stale smem).
                    __half2* dst = reinterpret_cast<__half2*>(Kh) + row * (IDX_DIM / 2) + c8 * 4;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int w32 = e < 2 ? w.x : w.y, sh = 8 * (e & 1);
                        int v0 = ((w32 >> sh) & 0xff) << 24, v1 = ((w32 >> (sh + 8)) & 0xff) << 24;
                        v0 >>= 24;
                        v1 >>= 24;
                        dst[e] = __halves2half2(__float2half_rn((float) v0 * sf), __float2half_rn((float) v1 * sf));
                    }
                }
                __syncthreads();
                float half0[NQ], half1[NQ];
#pragma unroll 1
                for (int c = 0; c < 4; ++c) {
                    float l0[NQ], l1[NQ], l2[NQ];
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        const int L = dx_lane(8 * c + jj);
                        const __half2 k2a = krow2[L * 2], k2b = krow2[L * 2 + 1];
#pragma unroll
                        for (int q = 0; q < NQ; ++q) {
                            const __half2 q2a = Qs[(q * IDX_HEADS + h) * (IDX_DIM / 2) + L * 2];
                            const __half2 q2b = Qs[(q * IDX_HEADS + h) * (IDX_DIM / 2) + L * 2 + 1];
                            const __half2 p = __hfma2(q2b, k2b, __hmul2(q2a, k2a));   // the 4-dim leaf in fp16
                            const float d = __low2float(p) + __high2float(p);
                            // the depth-first tree over the slice's 8 leaves (pairs, quads, the octet), then the octets
                            if (jj == 0 || jj == 2 || jj == 4 || jj == 6) l0[q] = d;
                            else if (jj == 1 || jj == 5) l1[q] = l0[q] + d;
                            else if (jj == 3) l2[q] = l1[q] + (l0[q] + d);
                            else {
                                const float oct = l2[q] + (l1[q] + (l0[q] + d));
                                if (c == 0) half0[q] = oct;
                                else if (c == 1) half0[q] = half0[q] + oct;
                                else if (c == 2) half1[q] = oct;
                                else half1[q] = half1[q] + oct;
                            }
                        }
                    }
                }
#pragma unroll
                for (int q = 0; q < NQ; ++q) Ds[(q * IDX_HEADS + h) * DX_NB + lane] = half0[q] + half1[q];
                __syncthreads();                                 // every warp is done reading Kh before the next tile
                for (int q = h; q < NQ; q += IDX_HEADS) {
                    const int64_t b = b0 + lane;
                    if (b >= s_nbid[q]) continue;
                    float score = 0.0f;
#pragma unroll
                    for (int hh = 0; hh < IDX_HEADS; ++hh) {
                        const float d = Ds[(q * IDX_HEADS + hh) * DX_NB + lane];
                        score += d > 0.0f ? d : 0.0f;
                    }
                    out[q * max_blocks + b] = score;
                }
            }
            return;
        }
        // key_i8 == 2: the __dp4a consumer lives in block_scores_dx_i8_kernel below (scores_dx_launch dispatches
        // it there); this kernel keeps fp32 and the deprecated mode 1 only.
    }

    for (int i = t; i < NQ * IDX_HEADS * IDX_DIM / 4; i += DX_T)
        reinterpret_cast<float4*>(Qs)[i] = reinterpret_cast<const float4*>(q_idx)[i];
    const float* krow = Ks + lane * DX_KS;
    // the next tile's keys in registers while this one is scored (coalesced: thread t row (t + 128 i) / 32, float4 t % 32)
    constexpr int PF = DX_NB * (IDX_DIM / 4) / DX_T;
    float4 pre[PF];
    auto fetch = [&](int64_t tb) {
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int idx = t + i * DX_T, row = idx / (IDX_DIM / 4), c4 = idx % (IDX_DIM / 4);
            pre[i] = tb + row < top ? qsa_key4(pooled, (tb + row) * IDX_DIM + c4 * 4, key_f16)
                                    : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    fetch((int64_t) blockIdx.x * DX_NB);
    for (int64_t b0 = (int64_t) blockIdx.x * DX_NB; b0 < top; b0 += stride) {
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int idx = t + i * DX_T, row = idx / (IDX_DIM / 4), c4 = idx % (IDX_DIM / 4);
            *reinterpret_cast<float4*>(Ks + row * DX_KS + c4 * 4) = pre[i];
        }
        __syncthreads();
        if (b0 + stride < top) fetch(b0 + stride);
        float half0[NQ], half1[NQ];
#pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            float l0[NQ], l1[NQ], l2[NQ];
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const int L = dx_lane(8 * c + jj);
                const float4 k4 = *reinterpret_cast<const float4*>(krow + L * 4);
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const float4 q4 = *reinterpret_cast<const float4*>(Qs + (q * IDX_HEADS + h) * IDX_DIM + L * 4);
                    const float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                    // the depth-first tree over the slice's 8 leaves (pairs, quads, the octet), then the octets
                    if (jj == 0 || jj == 2 || jj == 4 || jj == 6) l0[q] = d;
                    else if (jj == 1 || jj == 5) l1[q] = l0[q] + d;
                    else if (jj == 3) l2[q] = l1[q] + (l0[q] + d);
                    else {
                        const float oct = l2[q] + (l1[q] + (l0[q] + d));
                        if (c == 0) half0[q] = oct;
                        else if (c == 1) half0[q] = half0[q] + oct;
                        else if (c == 2) half1[q] = oct;
                        else half1[q] = half1[q] + oct;
                    }
                }
            }
        }
#pragma unroll
        for (int q = 0; q < NQ; ++q) Ds[(q * IDX_HEADS + h) * DX_NB + lane] = half0[q] + half1[q];
        __syncthreads();                                 // also: every warp is done reading Ks before the next tile
        for (int q = h; q < NQ; q += IDX_HEADS) {
            const int64_t b = b0 + lane;
            if (b >= s_nbid[q]) continue;
            float score = 0.0f;
#pragma unroll
            for (int hh = 0; hh < IDX_HEADS; ++hh) {
                const float d = Ds[(q * IDX_HEADS + hh) * DX_NB + lane];
                score += d > 0.0f ? d : 0.0f;
            }
            out[q * max_blocks + b] = score;
        }
    }
}

// STRATA_QSA_KEYI8=2's dedicated consumer (perf_classify.md's GO).  The old mode-2 branch of
// block_scores_dx_kernel measured 0.84 IDP.4A/clk/SM against the qsa_dp4a_rate microbenchmark's ~60 for a SINGLE
// dependent chain at high occupancy - 71x below, so the lever was work distribution, not ILP.  Two structural
// fixes here: (1) the old K8 rows were 128 B = exactly 32 words, so every k32 read put all 32 lanes in ONE bank
// (32-way conflicts serializing each LDS); every shared row below is padded so no read conflicts (see the NCU
// paragraph below for the final strides).  (2) 256 threads (8 warps) with thread = a (block, query,
// head) unit: 128*NQ units/tile, each walking the 16 key groups serially - the chain latency hides in the 2x
// warp count (launch_bounds(256, 4): REG <= 64 -> 4 CTAs/SM = 32 warps vs the old 20).  Per-score arithmetic is
// UNCHANGED from the old branch (same j-ascending u*v*D chain, same int32 group dots), so the mode-2 quality
// gate's selection carries over bitwise.
// NCU (window 1) classified the first version's remainder: mio_throttle 8.88 warps/issue-active, l1tex 85%
// of peak, issue 30% - shared-memory INSTRUCTION count, not conflicts (1.6%) and not DRAM (170 GB/s).  So the
// K8/Q8 rows are 36 words (144 B = 16 B-aligned): the unit loop reads each key/query pair-of-groups with one
// LDS.128 (4 words = 2 groups), 2 shared reads per group instead of 5 scalar ones; banks stay conflict-free
// (36 = 4 mod 32, so an 8-thread LDS.128 phase spans 8 distinct 4-bank groups).  Same accumulation order.
template <int NQ>
__global__ void __launch_bounds__(DX8_T, NQ == 1 ? 3 : 2) block_scores_dx_i8_kernel(const float* __restrict__ pooled,
                                                                       const float* __restrict__ q_idx,
                                                                       const int32_t* __restrict__ steps,
                                                                       int64_t max_blocks,
                                                                       const int32_t* __restrict__ cand,
                                                                       int64_t cand_cap, float* __restrict__ out) {
    constexpr int ROWS = NQ * IDX_HEADS;                        // (query, head) pairs
    extern __shared__ __align__(16) float dx_smem[];
    int32_t* Q32 = reinterpret_cast<int32_t*>(dx_smem);         // [ROWS][DX8_QS] int8 queries
    float* Us = reinterpret_cast<float*>(Q32 + ROWS * DX8_QS);  // [IDX_DIM/8][ROWS] query scales, transposed
    float* Ds = reinterpret_cast<float*>(Us + (IDX_DIM / 8) * ROWS);  // [DX_NB][ROWS+1] head sums, block-major
    // cp.async double buffer: two stages of DX_NB 160-B rows (4 B-aligned float tail padded up to 16 B)
    int8_t* const stage = reinterpret_cast<int8_t*>(
        reinterpret_cast<intptr_t>(Ds + DX_NB * (ROWS + 1)) & ~intptr_t(15));
    __shared__ int64_t s_nbid[NQ];
    const int t = threadIdx.x;
    if (t < NQ) s_nbid[t] = steps[t * kStepCount + kStepNBid];
    __syncthreads();
    int64_t top;
    if (cand != nullptr) {
        top = cand_cap;                                  // two-stage scan: iterate the candidate slots, not all blocks
    } else {
        top = 0;
#pragma unroll
        for (int q = 0; q < NQ; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
        if (top > max_blocks) top = max_blocks;
    }
    if ((int64_t) blockIdx.x * DX_NB >= top) return;     // CTA-uniform
    const int64_t stride = (int64_t) gridDim.x * DX_NB;
    const int8_t* src8 = (const int8_t*) pooled;
    const size_t rowb = IDX_DIM + IDX_DIM / 16 + 24;         // 160 B: data + half scales + 24 B pad (32 B row alignment)
    for (int i = t; i < ROWS * (IDX_DIM / 8); i += DX8_T) {   // queries: per-8-group int8 at load (Track A's g8_i8)
        const int row = i / (IDX_DIM / 8), j = i % (IDX_DIM / 8);
        const float* q = q_idx + (size_t) row * IDX_DIM + j * 8;
        float a = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) a = fmaxf(a, fabsf(q[e]));
        float u = a / 127.0f;
        if (u == 0.f) u = 1.f;
        Us[row * (IDX_DIM / 8) + j] = u;   // row-major in r: the 8 jj lanes of a warp then hit distinct banks
        int32_t* dst = Q32 + row * DX8_QS + j * 2;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            int32_t w = 0;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float qq = rintf(q[hf * 4 + e] / u);
                qq = fminf(fmaxf(qq, -127.f), 127.f);
                // & 0xff: the sign-extended int32 would smear 1s into every HIGHER byte slot
                w |= (((int32_t) (int8_t) qq) & 0xff) << (8 * e);
            }
            dst[hf] = w;
        }
    }
    // v3 (mio_throttle 13.49, bank conflicts 7.4M, barrier 6.04 on v2c): the thread IS a (tile block b = t>>3,
    // key group jj = t&7) unit.  Q32 crosses shared ONCE (its slice is tile-invariant -> registers), the group
    // scales go straight from the row's 8B tail to registers (no Sf staging, no extra barrier), Us stays shared
    // (broadcast-ish), Ds only for the head sum.  Per-tile shared traffic is now Us reads + Ds write/read only.
    const int b = t >> 3, jj = t & 7;
    __syncthreads();                                            // Q32/Us fully written by the load loop
    int4 qv[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) qv[r] = *reinterpret_cast<const int4*>(Q32 + r * DX8_QS + jj * 4);
    // cp.async staging: one 16 B chunk per thread-round, 10 chunks (160 B) per row, DX_NB rows per tile.
    // Invalid slots copy src_size 0 -> the instruction zero-fills, matching the old valid-gated kv = 0.
    auto prefetch = [&](int64_t b0, int buf) {
        int8_t* stg = stage + (size_t) buf * (DX_NB * 160);
#pragma unroll
        for (int round = 0; round < (DX_NB * 10 + DX8_T - 1) / DX8_T; ++round) {
            const int c = t + round * DX8_T;
            if (c < DX_NB * 10) {
                const int s = c / 10, k = c % 10;
                const int64_t slot = b0 + s;
                int64_t row;
                int sz;
                if (cand != nullptr) { const bool ok = slot < cand_cap; row = ok ? (int64_t) cand[slot] / R : 0; sz = ok ? 16 : 0; }
                else { const bool ok = slot < top; row = ok ? slot : 0; sz = ok ? 16 : 0; }
                const int8_t* g = src8 + (size_t) row * rowb + k * 16;
                const uint32_t sptr = (uint32_t) __cvta_generic_to_shared(stg + c * 16);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sptr), "l"(g), "r"(sz));
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };
    float a[ROWS];
    int buf = 0;
    prefetch((int64_t) blockIdx.x * DX_NB, 0);
    for (int64_t b0 = (int64_t) blockIdx.x * DX_NB; b0 < top; b0 += stride) {
        const int64_t nb = b0 + stride;
        if (nb < top) { prefetch(nb, buf ^ 1); asm volatile("cp.async.wait_group 1;\n"); }
        else { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        const int8_t* stg = stage + (size_t) buf * (DX_NB * 160);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) a[r] = 0.f;   // per-tile: a[] must NOT carry across tiles
        {
            // the row's 160 B sit in shared: key segment ONE LDS.128, scales (8 B at +128) right behind it
            const int4 kv = *reinterpret_cast<const int4*>(stg + (b * 10 + jj) * 16);
            const __half2* hp = reinterpret_cast<const __half2*>(stg + b * 160 + IDX_DIM);
            const __half2 s01 = *hp, s23 = hp[1];
            float v[4] = {__low2float(s01), __high2float(s01), __low2float(s23), __high2float(s23)};
            const int j0 = jj * 2;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const int32_t d0 = __dp4a(kv.x, qv[r].x, __dp4a(kv.y, qv[r].y, 0));   // group 2*jj
                const int32_t d1 = __dp4a(kv.z, qv[r].z, __dp4a(kv.w, qv[r].w, 0));   // group 2*jj+1
                a[r] += Us[r * (IDX_DIM / 8) + j0] * v[j0 >> 2] * (float) d0;
                a[r] += Us[r * (IDX_DIM / 8) + j0 + 1] * v[(j0 + 1) >> 2] * (float) d1;
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {                          // the block's 8 jj threads: lanes ^1,^2,^4
            a[r] += __shfl_xor_sync(0xffffffffu, a[r], 1);
            a[r] += __shfl_xor_sync(0xffffffffu, a[r], 2);
            a[r] += __shfl_xor_sync(0xffffffffu, a[r], 4);
        }
        if ((t & 7) == 0) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) Ds[b * (ROWS + 1) + r] = a[r];
        }
        __syncthreads();
        for (int q = t >> 5; q < NQ; q += IDX_HEADS * 2) {          // 8 warps: q = warp, warp + 8
            const int64_t slot = b0 + (t & 31);
            int64_t bblk;
            if (cand != nullptr) { if (slot >= cand_cap) continue; bblk = (int64_t) cand[slot] / R; }
            else bblk = slot;
            if (bblk >= s_nbid[q]) continue;
            float score = 0.0f;
#pragma unroll
            for (int hh = 0; hh < IDX_HEADS; ++hh) {
                const float d = Ds[(t & 31) * (ROWS + 1) + q * IDX_HEADS + hh];
                score += d > 0.0f ? d : 0.0f;
            }
            out[q * max_blocks + bblk] = score;
        }
        buf ^= 1;
    }
}

// ---- INT8 MMA variant (STRATA_QSA_DXMMA).  NCU@512K on block_scores_dx_i8_kernel: l1tex 78%, mio_throttle
// 1.74, long_scoreboard 1.58, issue 42%, DRAM only 36% - the per-thread IDP.4A+FFMA stream is the ceiling.
// One m16n8k16 fp16 MMA (one instruction, warp-wide) replaces the 8-lane IDP+FFMA stream: queries quantize
// exactly like Q32 (per-8-group u = max|q|/127) and store as fp16 qq*u; keys dequantize to fp16 kk*v at
// staging; the MMA fp32 accumulator then reproduces the DX score (per-head relu, head sum in the epilogue).
// 8 warps: n8g = w&3 (8 blocks each), kh = w>>2 (half of k); partial C pairs reduce through Cred.
template <int NQ>
__global__ void __launch_bounds__(DX8_T, 2) block_scores_dx_mma_kernel(
    const float* __restrict__ pooled, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int64_t max_blocks,
    const int32_t* __restrict__ cand, int64_t cand_cap, float* __restrict__ out) {
    constexpr int ROWS = NQ * IDX_HEADS;                 // (query, head) pairs
    constexpr int MT = (ROWS + 15) / 16;                 // m16 tiles (1 at NQ=1, 2 at NQ>=2)
    constexpr int NT = DX_NB / 8;                        // n8 groups per tile
    extern __shared__ __align__(16) char mma_smem[];
    __half* K16 = reinterpret_cast<__half*>(mma_smem);                  // [2][DX_NB][IDX_DIM] dequantized keys
    __half* Q16 = K16 + 2 * DX_NB * IDX_DIM;                            // [MT*16][IDX_DIM] fp16 queries (zero pad)
    float* Cred = reinterpret_cast<float*>(Q16 + MT * 16 * IDX_DIM);    // [2][NT][MT*16][8] k-half partials
    int8_t* const RAW = reinterpret_cast<int8_t*>(Cred + 2 * NT * MT * 16 * 8);  // [2][DX_NB][160] cp.async raw rows

    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    __shared__ int64_t s_nbid[NQ];
    if (t < NQ) s_nbid[t] = steps[t * kStepCount + kStepNBid];
    __syncthreads();
    int64_t top;
    if (cand != nullptr) {
        top = cand_cap;
    } else {
        top = 0;
#pragma unroll
        for (int q = 0; q < NQ; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
        if (top > max_blocks) top = max_blocks;
    }
    if ((int64_t) blockIdx.x * DX_NB >= top) return;
    const int64_t stride = (int64_t) gridDim.x * DX_NB;
    const int8_t* src8 = (const int8_t*) pooled;
    const size_t rowb = IDX_DIM + IDX_DIM / 16 + 24;

    // queries -> fp16 Q16, exact Q32 quantization (u per 8-dim group, qq = rint(q/u) clamped +-127)
    for (int i = t; i < MT * 16 * (IDX_DIM / 8); i += DX8_T) {
        const int row = i / (IDX_DIM / 8), j = i % (IDX_DIM / 8);
        __half2* dst = reinterpret_cast<__half2*>(Q16 + (size_t) row * IDX_DIM + j * 8);
        if (row >= ROWS) { dst[0] = __half2half2(__float2half(0.f)); dst[1] = __half2half2(__float2half(0.f)); dst[2] = __half2half2(__float2half(0.f)); dst[3] = __half2half2(__float2half(0.f)); continue; }
        const float* q = q_idx + (size_t) row * IDX_DIM + j * 8;
        float a = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) a = fmaxf(a, fabsf(q[e]));
        float u = a / 127.0f;
        if (u == 0.f) u = 1.f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float qq0 = rintf(q[2 * e] / u), qq1 = rintf(q[2 * e + 1] / u);
            qq0 = fminf(fmaxf(qq0, -127.f), 127.f);
            qq1 = fminf(fmaxf(qq1, -127.f), 127.f);
            dst[e] = __floats2half2_rn(qq0 * u, qq1 * u);
        }
    }
    // A fragments (tile-invariant): a0/a1 = rows lane/4, lane/4+8 at k (lane&3)*2; a2/a3 same +8 in k
    unsigned A[MT][4][4];
    const int kh = w >> 2, n8g = w & 3;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kbase = kh * 64 + ks * 16 + (lane & 3) * 2;
            const __half* r0 = Q16 + (size_t) (mt * 16 + (lane >> 2)) * IDX_DIM + kbase;
            const __half* r1 = Q16 + (size_t) (mt * 16 + 8 + (lane >> 2)) * IDX_DIM + kbase;
            A[mt][ks][0] = *reinterpret_cast<const unsigned*>(r0);
            A[mt][ks][1] = *reinterpret_cast<const unsigned*>(r1);
            A[mt][ks][2] = *reinterpret_cast<const unsigned*>(r0 + 8);
            A[mt][ks][3] = *reinterpret_cast<const unsigned*>(r1 + 8);
        }
    __syncthreads();   // Q16 complete

    // cp.async raw staging: the dequant pass reads shared (LDS.128 + LDS.64), never global - the MMA kernel's
    // NCU showed long_scoreboard 4.85 (top stall) on the synchronous per-tile key loads; the next tile's rows
    // fly in while the current tile dequantizes + MMAs.  32 blocks x 10 16-B chunks = 320 chunks / 256 threads.
    auto prefetch = [&](int64_t b0, int buf) {
        int8_t* raw = RAW + (size_t) buf * (DX_NB * 160);
#pragma unroll
        for (int round = 0; round < 2; ++round) {
            const int c = t + round * DX8_T;
            if (c < DX_NB * 10) {
                const int blk = c / 10, k = c % 10;
                const int64_t slot = b0 + blk;
                int64_t row;
                int sz;
                if (cand != nullptr) { const bool ok = slot < cand_cap; row = ok ? (int64_t) cand[slot] / R : 0; sz = ok ? 16 : 0; }
                else { const bool ok = slot < top; row = ok ? slot : 0; sz = ok ? 16 : 0; }
                const int8_t* g = src8 + (size_t) row * rowb + k * 16;
                const uint32_t sptr = (uint32_t) __cvta_generic_to_shared(raw + c * 16);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sptr), "l"(g), "r"(sz));
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };
    float D[MT][4];
    int buf = 0;
    prefetch((int64_t) blockIdx.x * DX_NB, 0);
    for (int64_t b0 = (int64_t) blockIdx.x * DX_NB; b0 < top; b0 += stride) {
        const int64_t nb = b0 + stride;
        if (nb < top) { prefetch(nb, buf ^ 1); asm volatile("cp.async.wait_group 1;\n"); }
        else { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        // dequantize the tile from the raw stage: 256 jobs = 32 blocks x 8 groups of 16 dims
        __half* kbuf = K16 + (size_t) buf * DX_NB * IDX_DIM;
        const int8_t* raw = RAW + (size_t) buf * (DX_NB * 160);
        for (int i = t; i < DX_NB * (IDX_DIM / 16); i += DX8_T) {
            const int blk = i >> 3, g = i & 7;
            const int4 kv = *reinterpret_cast<const int4*>(raw + blk * 160 + g * 16);
            // scale half2 at +128 sits at byte offset 128+(g>>1)*2 - odd g makes it 2-mod-4 misaligned, so
            // take the two halves individually (2-byte loads, always aligned).
            const __half* hp = reinterpret_cast<const __half*>(raw + blk * 160 + IDX_DIM + (g & ~1) * 2);
            const float v = (g & 1) ? __half2float(hp[1]) : __half2float(hp[0]);
            const int8_t* kb = reinterpret_cast<const int8_t*>(&kv);
            __half2* dst = reinterpret_cast<__half2*>(kbuf + (size_t) blk * IDX_DIM + g * 16);
#pragma unroll
            for (int e = 0; e < 8; ++e)
                dst[e] = __floats2half2_rn((float) kb[2 * e] * v, (float) kb[2 * e + 1] * v);
        }
        __syncthreads();
        // 4 k16 steps per warp half; B fragment: b0 = K16[n8g*8 + lane/4][k (lane&3)*2], b1 = +8 in k
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int e = 0; e < 4; ++e) D[mt][e] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kbase = kh * 64 + ks * 16 + (lane & 3) * 2;
            const __half* bk = kbuf + (size_t) (n8g * 8 + (lane >> 2)) * IDX_DIM + kbase;
            const unsigned b0w = *reinterpret_cast<const unsigned*>(bk);
            const unsigned b1w = *reinterpret_cast<const unsigned*>(bk + 8);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                float* d = D[mt];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                    : "r"(A[mt][ks][0]), "r"(A[mt][ks][1]), "r"(A[mt][ks][2]), "r"(A[mt][ks][3]),
                      "r"(b0w), "r"(b1w));
            }
        }
        // k-half partials to Cred (C fragment: c0/c1 row lane/4 cols 2*(lane&3)+{0,1}, c2/c3 row +8)
        float* cr = Cred + ((size_t) kh * NT + n8g) * MT * 16 * 8;
        const int r0 = lane >> 2, c0 = (lane & 3) * 2;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            cr[(mt * 16 + r0) * 8 + c0] = D[mt][0];
            cr[(mt * 16 + r0) * 8 + c0 + 1] = D[mt][1];
            cr[(mt * 16 + r0 + 8) * 8 + c0] = D[mt][2];
            cr[(mt * 16 + r0 + 8) * 8 + c0 + 1] = D[mt][3];
        }
        __syncthreads();
        // epilogue: per query, relu per head then head sum (the DX kernel's Ds semantics); blocks past
        // s_nbid[q] stay -inf (the scores-row prefill), exactly like block_scores_dx_i8_kernel's epilogue.
        for (int i = t; i < NT * NQ * 8; i += DX8_T) {
            const int col = i & 7, q = (i >> 3) % NQ, g8 = (i >> 3) / NQ;
            const int64_t slot = b0 + g8 * 8 + col;
            int64_t bblk;
            if (cand != nullptr) { if (slot >= cand_cap) continue; bblk = (int64_t) cand[slot] / R; }
            else bblk = slot;
            if (bblk >= s_nbid[q]) continue;
            float score = 0.f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const int row = q * IDX_HEADS + h;
                const float* cr0 = Cred + ((size_t) 0 * NT + g8) * MT * 16 * 8 + (size_t) row * 8 + col;
                const float* cr1 = Cred + ((size_t) 1 * NT + g8) * MT * 16 * 8 + (size_t) row * 8 + col;
                const float d = cr0[0] + cr1[0];
                score += d > 0.0f ? d : 0.0f;
            }
            out[(size_t) q * max_blocks + bblk] = score;
        }
        buf ^= 1;
    }
}

// ---- INT8 MMA variant 2 (STRATA_QSA_DXMMA=2): the keys never leave int8.  m16n8k16 s8 MMA, k16 = exactly
// one key scale group, so each step's s32 partial scales by that group's half scale (2 LDS.U16 per step for
// the thread's two columns) and accumulates in fp32.  Kills the fp16 variant's per-tile dequant storm (256
// jobs x 8 STS.32) that left mio_throttle 2.15 on top at 512K.  8 warps: n8g = w&3, kh = w>>2 (k halves).
template <int NQ>
__global__ void __launch_bounds__(DX8_T, 2) block_scores_dx_mma_s8_kernel(
    const float* __restrict__ pooled, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int64_t max_blocks,
    const int32_t* __restrict__ cand, int64_t cand_cap, float* __restrict__ out) {
    constexpr int ROWS = NQ * IDX_HEADS;
    constexpr int MT = (ROWS + 15) / 16;
    constexpr int NT = DX_NB / 8;
    extern __shared__ __align__(16) char sm8_smem[];
    int8_t* const K8 = reinterpret_cast<int8_t*>(sm8_smem);                     // [3][DX_NB][160] raw rows (3-stage ring)
    int8_t* const Q8 = K8 + 2 * DX_NB * 160;                                    // [MT*16][128] int8 queries
    float* Cred = reinterpret_cast<float*>(Q8 + (size_t) MT * 16 * IDX_DIM);    // [2][NT][MT*16][8]

    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    __shared__ int64_t s_nbid[NQ];
    if (t < NQ) s_nbid[t] = steps[t * kStepCount + kStepNBid];
    __syncthreads();
    int64_t top;
    if (cand != nullptr) {
        top = cand_cap;
    } else {
        top = 0;
#pragma unroll
        for (int q = 0; q < NQ; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
        if (top > max_blocks) top = max_blocks;
    }
    if ((int64_t) blockIdx.x * DX_NB >= top) return;
    const int64_t stride = (int64_t) gridDim.x * DX_NB;
    const int8_t* src8 = (const int8_t*) pooled;
    const size_t rowb = IDX_DIM + IDX_DIM / 16 + 24;

    // queries -> int8 Q8, exact Q32 quantization (u per 8-dim group, qq = clamp(rint(q/u), -127, 127))
    for (int i = t; i < MT * 16 * (IDX_DIM / 8); i += DX8_T) {
        const int row = i / (IDX_DIM / 8), j = i % (IDX_DIM / 8);
        int8_t* dst = Q8 + (size_t) row * IDX_DIM + j * 8;
        if (row >= ROWS) {
#pragma unroll
            for (int e = 0; e < 8; ++e) dst[e] = 0;
            continue;
        }
        const float* q = q_idx + (size_t) row * IDX_DIM + j * 8;
        float a = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) a = fmaxf(a, fabsf(q[e]));
        float u = a / 127.0f;
        if (u == 0.f) u = 1.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float qq = rintf(q[e] / u);
            qq = fminf(fmaxf(qq, -127.f), 127.f);
            dst[e] = (int8_t) qq;
        }
    }
    // A fragments (tile-invariant): m16n8k16 s8 - a0 = A[row lane/4][k (lane&3)*4 + 0..3], a1 = row +8
    unsigned A[MT][4][2];
    const int kh = w >> 2, n8g = w & 3;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kbase = kh * 64 + ks * 16 + (lane & 3) * 4;
            const int8_t* r0 = Q8 + (size_t) (mt * 16 + (lane >> 2)) * IDX_DIM + kbase;
            const int8_t* r1 = Q8 + (size_t) (mt * 16 + 8 + (lane >> 2)) * IDX_DIM + kbase;
            A[mt][ks][0] = *reinterpret_cast<const unsigned*>(r0);
            A[mt][ks][1] = *reinterpret_cast<const unsigned*>(r1);
        }
    __syncthreads();   // Q8 complete

    // cp.async raw staging: next tile's rows fly in while the current tile MMAs.  320 chunks of 16 B.
    auto prefetch = [&](int64_t b0, int buf) {
        int8_t* raw = K8 + (size_t) buf * (DX_NB * 160);
#pragma unroll
        for (int round = 0; round < 2; ++round) {
            const int c = t + round * DX8_T;
            if (c < DX_NB * 10) {
                const int blk = c / 10, k = c % 10;
                const int64_t slot = b0 + blk;
                int64_t row;
                int sz;
                if (cand != nullptr) { const bool ok = slot < cand_cap; row = ok ? (int64_t) cand[slot] / R : 0; sz = ok ? 16 : 0; }
                else { const bool ok = slot < top; row = ok ? slot : 0; sz = ok ? 16 : 0; }
                const int8_t* g = src8 + (size_t) row * rowb + k * 16;
                const uint32_t sptr = (uint32_t) __cvta_generic_to_shared(raw + c * 16);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sptr), "l"(g), "r"(sz));
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };
    float acc[MT][4];
    // 3-stage ring: two tiles fly in while the current one MMAs (long_scoreboard was 10.27 on the 2-stage).
    const int64_t b_start = (int64_t) blockIdx.x * DX_NB;
    prefetch(b_start, 0);
    if (b_start + stride < top) prefetch(b_start + stride, 1);
    int buf = 0;
    for (int64_t b0 = b_start; b0 < top; b0 += stride, buf = (buf + 1) % 3) {
        const int64_t nb = b0 + 2 * stride;
        if (nb < top) { prefetch(nb, (buf + 2) % 3); asm volatile("cp.async.wait_group 2;\n"); }
        else { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        const int8_t* raw = K8 + (size_t) buf * (DX_NB * 160);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mt][e] = 0.f;
        // 8 k16 steps per warp half (kh splits the 128 dims); each k16 = one scale group g = kh*4 + ks
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int g = kh * 4 + ks;
            // B fragment: b0 = 4 int8 keys of column n = lane/4 at k (lane&3)*4 + 0..3 (one LDS.32)
            const int8_t* bk = raw + (size_t) (n8g * 8 + (lane >> 2)) * 160 + (lane & 3) * 4;
            const unsigned b0w = *reinterpret_cast<const unsigned*>(bk);
            // the thread's two C columns (2*(lane&3), +1) -> their blocks' scale halves for group g
            const int col0 = (lane & 3) * 2;
            const __half* sc0 = reinterpret_cast<const __half*>(raw + (size_t) (n8g * 8 + col0) * 160 + IDX_DIM + (g & ~1) * 2);
            const __half* sc1 = reinterpret_cast<const __half*>(raw + (size_t) (n8g * 8 + col0 + 1) * 160 + IDX_DIM + (g & ~1) * 2);
            const float v0 = (g & 1) ? __half2float(sc0[1]) : __half2float(sc0[0]);
            const float v1 = (g & 1) ? __half2float(sc1[1]) : __half2float(sc1[0]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                    : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                    : "r"(A[mt][ks][0]), "r"(A[mt][ks][1]), "r"(b0w));
                acc[mt][0] += v0 * (float) c0;
                acc[mt][1] += v1 * (float) c1;
                acc[mt][2] += v0 * (float) c2;
                acc[mt][3] += v1 * (float) c3;
            }
        }
        float* cr = Cred + ((size_t) kh * NT + n8g) * MT * 16 * 8;
        const int r0 = lane >> 2, c0 = (lane & 3) * 2;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            cr[(mt * 16 + r0) * 8 + c0] = acc[mt][0];
            cr[(mt * 16 + r0) * 8 + c0 + 1] = acc[mt][1];
            cr[(mt * 16 + r0 + 8) * 8 + c0] = acc[mt][2];
            cr[(mt * 16 + r0 + 8) * 8 + c0 + 1] = acc[mt][3];
        }
        __syncthreads();
        for (int i = t; i < NT * NQ * 8; i += DX8_T) {
            const int col = i & 7, q = (i >> 3) % NQ, g8 = (i >> 3) / NQ;
            const int64_t slot = b0 + g8 * 8 + col;
            int64_t bblk;
            if (cand != nullptr) { if (slot >= cand_cap) continue; bblk = (int64_t) cand[slot] / R; }
            else bblk = slot;
            if (bblk >= s_nbid[q]) continue;
            float score = 0.f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const int row = q * IDX_HEADS + h;
                const float* cr0 = Cred + ((size_t) 0 * NT + g8) * MT * 16 * 8 + (size_t) row * 8 + col;
                const float* cr1 = Cred + ((size_t) 1 * NT + g8) * MT * 16 * 8 + (size_t) row * 8 + col;
                const float d = cr0[0] + cr1[0];
                score += d > 0.0f ? d : 0.0f;
            }
            out[(size_t) q * max_blocks + bblk] = score;
        }
    }
}

// chunk-mean summary indexer_key_append wrote next to the int8 rows (QsaIndexerBuffers.bsum): one thread per
// block reads 16 B (8 __half chunk means) instead of the 160 B int8_g32 row, and dots 8 chunk-sums per head
// instead of 128 products.  bsum row b is 4 floats = 8 __half: half c is the mean of dims [16c, 16c+16), so
// the dot for head h is sum_c (sum of q_h over chunk c) * mean_c, summed linearly over heads - the same shape
// as block_scores_dx_i8_kernel's score, on the summary instead of the row.  Blocks past n_bid get -inf.
__global__ void block_scores_2s_stage1_kernel(const float* __restrict__ bsum, const float* __restrict__ q_idx,
                                              const int32_t* __restrict__ steps, float* __restrict__ s1,
                                              int64_t max_blocks) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= max_blocks) return;
    const int64_t n_bid = (int64_t) steps[kStepNBid];
    if (b >= n_bid) { s1[b] = -INFINITY; return; }
    const __half2* bh = reinterpret_cast<const __half2*>(bsum + b * 4);
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        float dot = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const __half2 mh = bh[c];
            const float m0 = __low2float(mh), m1 = __high2float(mh);
            const float* q = q_idx + (size_t) h * IDX_DIM + c * 32;
            float q0 = 0.0f, q1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) { q0 += q[i]; q1 += q[16 + i]; }
            dot += q0 * m0 + q1 * m1;
        }
        score += dot;   // linear, same shape as the exact DX score (sum over heads, no relu): the relu version
                        // demoted blocks whose needle signal spread across negative-mean heads (2S real-data A/B 0/2)
    }
    s1[b] = score;
}

// The two-stage scan's scores-row prefill: every block starts at -inf, so the stage-2 DX launch only has to
// overwrite the candidate blocks it was given (the tail block is block_scores_tail_kernel's).
__global__ void scores_prefill_kernel(float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = -INFINITY;
}

// The two-stage scan's stage-1 topk needs steps[kStepWidth] = the CANDIDATE budget, not the final selection's
// width.  steps lives in device memory and the decode window is graph-captured (a pageable D2H there kills the
// capture), so the save/patch/restore round-trips through a device int slot (the caller hands over s1's
// +1 tail float) with two one-thread kernels: mode 0 saves the old width and writes v, mode 1 restores.
__global__ void two_pass_width_kernel(int32_t* __restrict__ st, int32_t* __restrict__ slot, int mode, int32_t v) {
    if (mode == 0) { *slot = st[kStepWidth]; st[kStepWidth] = v; }
    else { st[kStepWidth] = *slot; }
}
#endif  // !__HIPCC__

// Audit W8c: compiled for every CUDA build (the W6b pattern).  Audit W9 deployment: default-ON for every CUDA card
// (unset = on; STRATA_SCORES_DX=0 off, =1 on) - the W9 window's evidence stood behind it: parity 172 cases x 5 arms
// (forced/auto/N=8/16/32) 0-differ bit-exact, the engine's 150K arm fired the note "DX scores engaged (nq 4,
// captured into a graph)" with 0 CUDA errors, and the A2 net gain at the production shape (ctx 131072, T=4) is
// scores 71.8 -> 33.0 us a layer (-54%; T=8 -64%, ctx 262144 T=4 -60%) against the GO gate's >=15%.  The one shape
// where DX loses is T=1 (28.1 vs 25.0 us, +12%) - qsa_block_scores_dx gates nq>=2 so single-query calls keep the
// plain kernel.  Local resource table (CUDA 13, sm_86, q4_lite, cuobjdump): NQ 1-8 = REG 80/86/108/102/101/127/139/
// 137, STACK:0 on every instance - the NQ=2 spill (REG:80 STACK:24, 20 stores + 20 loads) that upstream PR #8516
// reported on CUDA 13.2 does NOT occur on this toolchain; no spill-guard exemption is taken.
#if !defined(__HIPCC__)
// STRATA_SCORES_DX: 0 off, 1 or unset on for every CUDA card (block_scores_dx_kernel; audit W9 default-on).
// `sms`: the device's multiprocessors (the grid: as many CTAs as fit on each).
bool scores_dx_device(int& sms) {
    static const int env = [] {
        const char* v = std::getenv("STRATA_SCORES_DX");
        return v == nullptr || *v == '\0' ? -1 : std::atoi(v);
    }();
    if (env == 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    static thread_local int cached_device = -1, cached_sms = 0;
    if (dev != cached_device) {
        if (cudaDeviceGetAttribute(&cached_sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) cached_sms = 0;
        cudaGetLastError();
        cached_device = dev;
    }
    sms = cached_sms;
    return sms > 0;   // audit W9: default-on for every CUDA card (the cc6.x/sm70 pascal condition is gone)
}

template <int NQ>
void scores_dx_launch(const float* pooled, const float* q_idx, const int32_t* steps, int64_t max_blocks,
                             float* scores, int sms, cudaStream_t st, int key_f16, int key_i8,
                             const int32_t* cand, int64_t cand_cap) {
    if (key_i8 == 2) {
        // the dedicated int8 consumer (v3): Q32 36 words/row (16 B-aligned for the one-time LDS.128), queries
        // register-cached after one shared read, group scales straight from the row tail, transposed Us,
        // block-major Ds - block_scores_dx_i8_kernel's comment.  256 threads.
        constexpr int ROWS = NQ * IDX_HEADS;
        constexpr int MT = (ROWS + 15) / 16;
        const int mma = qsa_dxmma();
        const size_t smem = mma == 2
            ? (size_t) 3 * DX_NB * 160 + (size_t) MT * 16 * IDX_DIM +
                  (size_t) (2 * (DX_NB / 8) * MT * 16 * 8) * sizeof(float) + 16
            : mma == 1
            ? (size_t) (2 * DX_NB * IDX_DIM + MT * 16 * IDX_DIM) * sizeof(__half) +
                  (size_t) (2 * (DX_NB / 8) * MT * 16 * 8) * sizeof(float) + 2 * DX_NB * 160 + 16
            : (size_t) (ROWS * DX8_QS + (IDX_DIM / 8) * ROWS + DX_NB * (ROWS + 1)) * sizeof(float) +
                  2 * DX_NB * 160 + 16;   // cp.async stages + 16 B alignment pad
        static thread_local int per_sm8[64][9] = {};        // CTAs per multiprocessor, by device and NQ
        int dev = 0;
        cudaGetDevice(&dev);
        int& occ = per_sm8[dev & 63][NQ];
        const void* kfn = mma == 2 ? (const void*) block_scores_dx_mma_s8_kernel<NQ>
                        : mma == 1 ? (const void*) block_scores_dx_mma_kernel<NQ>
                                   : (const void*) block_scores_dx_i8_kernel<NQ>;
        if (occ == 0 && (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kfn, DX8_T, smem) != cudaSuccess ||
                         occ < 1)) {
            cudaGetLastError();
            occ = 2;
        }
        const int64_t span = cand != nullptr ? cand_cap : max_blocks;
        const int64_t tiles = (span + DX_NB - 1) / DX_NB, want = (int64_t) occ * sms;
        const unsigned grid = (unsigned) (want < tiles ? want : tiles);
        if (mma == 2)
            block_scores_dx_mma_s8_kernel<NQ><<<grid, DX8_T, smem, st>>>(pooled, q_idx, steps, max_blocks, cand,
                                                                         cand_cap, scores);
        else if (mma == 1)
            block_scores_dx_mma_kernel<NQ><<<grid, DX8_T, smem, st>>>(pooled, q_idx, steps, max_blocks, cand,
                                                                      cand_cap, scores);
        else
            block_scores_dx_i8_kernel<NQ><<<grid, DX8_T, smem, st>>>(pooled, q_idx, steps, max_blocks, cand,
                                                                     cand_cap, scores);
        return;
    }
    // STRATA_QSA_KEYI8's shared layout (qsa_select.cu's kernel comment): =1 fp16 keys + fp16 queries.  All
    // 4-byte multiples at IDX_DIM 128, as the fp32 layout is.
    size_t smem;
    if (key_i8 == 1)
        smem = (size_t) (DX_NB * IDX_DIM + DX_NB * (IDX_DIM / 32)) * sizeof(__half) +
               // Qs counts HALF2 elements (IDX_DIM/2 per head): sizeof(__half2), not sizeof(__half)
               (size_t) (NQ * IDX_HEADS * IDX_DIM / 2) * sizeof(__half2) +
               (size_t) (NQ * IDX_HEADS * DX_NB) * sizeof(float);
    else
        smem = (size_t) (DX_NB * DX_KS + NQ * IDX_HEADS * IDX_DIM + NQ * IDX_HEADS * DX_NB) * sizeof(float);
    static thread_local int per_sm[64][9] = {};          // CTAs per multiprocessor, by device and NQ
    int dev = 0;
    cudaGetDevice(&dev);
    int& occ = per_sm[dev & 63][NQ];
    if (occ == 0 && (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, block_scores_dx_kernel<NQ>, DX_T, smem) !=
                         cudaSuccess || occ < 1)) {
        cudaGetLastError();
        occ = 2;
    }
    const int64_t tiles = (max_blocks + DX_NB - 1) / DX_NB, want = (int64_t) occ * sms;
    const unsigned grid = (unsigned) (want < tiles ? want : tiles);
    block_scores_dx_kernel<NQ><<<grid, DX_T, smem, st>>>(pooled, q_idx, steps, max_blocks, scores, key_f16, key_i8);
}

bool qsa_block_scores_dx(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                                int64_t nq, int64_t max_blocks, float* scores, void* stream, int key_f16,
                                int key_i8, const float* bsum, float* s1, int32_t* cand) {
    int sms = 0;
    // Audit W9 deploy gate: T=1 is the one shape where DX loses to the register kernel (+12% at 131K, W9-A2), so
    // single-query calls keep the plain kernel; every production shape (the verifier's batched window, nq 4) is >=2.
    // STRATA_QSA_KEYI8=2: the perf ruling does not apply - the int8 pooled rows have NO plain/register reader
    // (qsa_keyi8_refuse), so block_scores_dx_i8_kernel is the only reader at any nq, 1 included (the NQ=1
    // instantiation below already exists).
    if ((nq < 2 && key_i8 == 0) || nq > MQ || !scores_dx_device(sms)) return false;
    const cudaStream_t st = (cudaStream_t) stream;
    if(singleq::enabled()){
        static const bool reported = [] {
            std::fprintf(stderr, "strata qsa: singleq DX engaged\n");
            return true;
        }();
        (void) reported;
        int groups=int(nq/8), tail=int(nq%8);
        int reach=0;
        if(groups)singleq::launch<8>(pooled,q_idx,steps,max_blocks,scores,(cudaStream_t)stream,reach,groups);
        int off=groups*8;
        switch(tail){
          case 1:singleq::launch<1>(pooled,q_idx+off*512,steps+off*4,max_blocks,scores+off*max_blocks,(cudaStream_t)stream,reach);break;
          case 2:singleq::launch<2>(pooled,q_idx+off*512,steps+off*4,max_blocks,scores+off*max_blocks,(cudaStream_t)stream,reach);break;
          case 3:singleq::launch<3>(pooled,q_idx+off*512,steps+off*4,max_blocks,scores+off*max_blocks,(cudaStream_t)stream,reach);break;
          case 4:singleq::launch<4>(pooled,q_idx+off*512,steps+off*4,max_blocks,scores+off*max_blocks,(cudaStream_t)stream,reach);break;
          case 5:singleq::launch<5>(pooled,q_idx+off*512,steps+off*4,max_blocks,scores+off*max_blocks,(cudaStream_t)stream,reach);break;
          case 6:singleq::launch<6>(pooled,q_idx+off*512,steps+off*4,max_blocks,scores+off*max_blocks,(cudaStream_t)stream,reach);break;
          case 7:singleq::launch<7>(pooled,q_idx+off*512,steps+off*4,max_blocks,scores+off*max_blocks,(cudaStream_t)stream,reach);break;
        }
        block_scores_tail_kernel<<<(unsigned)nq,32,0,(cudaStream_t)stream>>>(dead,q_idx,steps,max_blocks,scores);
        if(cudaGetLastError()!=cudaSuccess){std::fprintf(stderr,"singleq launch failed\n");std::abort();}
        return true;
    }
    // lever 2 (STRATA_QSA_2S): two-stage block scan.  Stage 1 scores every block from the 16-byte chunk-mean
    // summary (bsum), keeps the top kQsa2sCandCap blocks (emitted as cells by qsa_block_topk), and stage 2 runs the
    // exact int8 DX kernel on just those candidates.  Only for long contexts (max_blocks > 1024) where the full
    // int8 scan dominates; the tail block stays block_scores_tail_kernel's.
    if (key_i8 == 2 && qsa_2s() && bsum && s1 && cand && max_blocks > 1024) {
        constexpr int64_t kCandCells = kQsa2sCandCap * R;   // topk emits cell ids (b * R + c); stage 2 maps back by / R
        scores_prefill_kernel<<<(unsigned) ((nq * max_blocks + 255) / 256), 256, 0, st>>>(scores, nq * max_blocks);
        for (int64_t q = 0; q < nq; ++q) {
            const float* q_idx_q = q_idx + q * IDX_HEADS * IDX_DIM;
            const int32_t* steps_q = steps + q * kStepCount;
            block_scores_2s_stage1_kernel<<<(unsigned) ((max_blocks + 255) / 256), 256, 0, st>>>(bsum, q_idx_q, steps_q, s1, max_blocks);
            // topk emits steps[kStepWidth] cells (the selection width), not the cap argument: widen it to the
            // candidate budget for this call and restore it, so stage 2 sees kQsa2sCandCap blocks, not the
            // final selection's 513.  Device-side round-trip (graph-capture safe), slot = s1's +1 tail float.
            int32_t* wslot = reinterpret_cast<int32_t*>(s1 + max_blocks + 1);
            two_pass_width_kernel<<<1, 1, 0, st>>>(const_cast<int32_t*>(steps_q), wslot, 0, (int32_t) kCandCells);
            qsa_block_topk(s1, steps_q, 1, max_blocks, kCandCells, qsa_real_shapes(), cand, st, -1);
            two_pass_width_kernel<<<1, 1, 0, st>>>(const_cast<int32_t*>(steps_q), wslot, 1, 0);
            scores_dx_launch<1>(pooled, q_idx_q, steps_q, max_blocks, scores + q * max_blocks, sms, st, key_f16, 2,
                                cand, kCandCells);
        }
        const cudaError_t e2s = cudaGetLastError();
        if (e2s != cudaSuccess) { std::fprintf(stderr, "qsa: 2S scores: %s\n", cudaGetErrorString(e2s)); std::exit(1); }
        block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
        return true;
    }
    switch (nq) {
        case 1: scores_dx_launch<1>(pooled, q_idx, steps, max_blocks, scores, sms, st, key_f16, key_i8); break;
        case 2: scores_dx_launch<2>(pooled, q_idx, steps, max_blocks, scores, sms, st, key_f16, key_i8); break;
        case 3: scores_dx_launch<3>(pooled, q_idx, steps, max_blocks, scores, sms, st, key_f16, key_i8); break;
        case 4: scores_dx_launch<4>(pooled, q_idx, steps, max_blocks, scores, sms, st, key_f16, key_i8); break;
        case 5: scores_dx_launch<5>(pooled, q_idx, steps, max_blocks, scores, sms, st, key_f16, key_i8); break;
        case 6: scores_dx_launch<6>(pooled, q_idx, steps, max_blocks, scores, sms, st, key_f16, key_i8); break;
        case 7: scores_dx_launch<7>(pooled, q_idx, steps, max_blocks, scores, sms, st, key_f16, key_i8); break;
        default: scores_dx_launch<8>(pooled, q_idx, steps, max_blocks, scores, sms, st, key_f16, key_i8); break;
    }
    // Audit W9: the one-shot fired note - the independent "DX really ran" channel (same discipline as the multi-CTA
    // note below; W7 lesson 2): fires on the first host dispatch (the engine's graph capture for a long window, a
    // direct call for benches and tests); replays of a captured graph do not re-fire it.
    static std::atomic<bool> dx_noted{false};
    bool dx_expected = false;
    if (dx_noted.compare_exchange_strong(dx_expected, true)) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        (void) cudaStreamIsCapturing(st, &cs);
        std::fprintf(stderr, "strata qsa: DX scores engaged (nq %lld, %s)\n", (long long) nq,
                     cs == cudaStreamCaptureStatusActive ? "captured into a graph" : "not captured");
    }
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores (dx): %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}
#endif

// ---- the STRATA_QSA_KEYI8 refuse (qsa_select.cu's) ----


// STRATA_QSA_KEYI8: only block_scores_dx_kernel reads the int8_g32 pooled rows (qsa.hpp's gate doc); every other
// entry point refuses loudly rather than reading 136-byte rows as fp32.
void qsa_keyi8_refuse(const char* who) {
    if (qsa_key_i8() == 0) return;
    std::fprintf(stderr, "%s: STRATA_QSA_KEYI8 has no path here (the DX decode scorer only)\n", who);
    std::exit(1);
}

}  // namespace strata::kernels
