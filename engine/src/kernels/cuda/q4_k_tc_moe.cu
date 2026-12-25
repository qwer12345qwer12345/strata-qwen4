// ============================================================================
// q4_k_tc_moe.cu - SM86+ Q4_K (ggml type 12) grouped MoE kernels.
// Locked configuration: Q4K_MMA_MIN_M=1 (0 stack / 0 spill / 0 STL-LDL).
// ============================================================================
#include "strata/kernels/q4_k_tc_moe.hpp"

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && \
    !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)

#include "strata/quant/types.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#undef Q4K_MMA_MIN_M
#define Q4K_MMA_MIN_M 1

// ============================================================================
// q4_k_moe_sm86.cuh - SM86+ Q4_K (ggml type 12) grouped MoE kernels
//   - m <  Q4K_MMA_MIN_M : DP4A path (q4 & 0x0F, direct q8_1 order, 0 prmt)
//   - m >= Q4K_MMA_MIN_M : INT8 Tensor Core mma.sync.m16n8k32.s8 path
//
// Exact match to strata's vec_dot_q4_K_q8_1_impl_vmmq:
//   d * sum_ib(d8[ib] * sc[ib] * dot(q4[ib], q8[ib]))
// - dmin * sum_ib(d8[ib] * m[ib] * sum(q8[ib]))
// Note: uses exact quantized activation sum sum(q8[ib]) * d8[ib] (matching
// native_gu_fused_kernel<12> / native_down_lds_kernel<12>), NOT ds.y.
// Output quantization of GU writes #606-clamped ds=(d, sum) identically to
// iq4_xs_moe_sm86.cuh.
//
// Geometry (n_embd=2048, n_ff=512, block_q4_K=144 B):
//   GU_STRIDE = 8 * 144 = 1152 B (% 128 == 0)
//   DN_STRIDE = 2 * 144 =  288 B (%  32 == 0)
// Supports mixed layers (e.g. 23/12, 12/23, 11/12) via runtime up_off / down_off
// (caller guards % 16 == 0).  Hard SMEM bound: m <= 8 (caller guards).
// ============================================================================
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifndef Q4K_MMA_MIN_M
#define Q4K_MMA_MIN_M 3
#endif

#ifndef Q4K_BLOCK_TYPES_DEFINED
#define Q4K_BLOCK_TYPES_DEFINED
struct block_q4_K {
    __half2 dm;            // dm.x = d, dm.y = dmin
    uint8_t scales[12];    // 8 x 6-bit scales + 8 x 6-bit mins packed
    uint8_t qs[128];       // 4 pairs of 32 bytes (lo=even sub-block, hi=odd)
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");

struct block_q8_1 {
    __half2 ds;            // ds.x = d_x, ds.y = sum(x_32)
    int8_t  qs[32];
};
static_assert(sizeof(block_q8_1) == 36, "block_q8_1 must be 36 bytes");
#endif

namespace q4k_sm86_detail {

static constexpr int N_EMBD     = 2048;
static constexpr int N_FF       = 512;
static constexpr int Q8_PER_GU  = N_EMBD / 32;   // 64
static constexpr int Q8_PER_DN  = N_FF / 32;     // 16
static constexpr int GU_BLKS    = N_EMBD / 256;  // 8
static constexpr int DN_BLKS    = N_FF / 256;    // 2
static constexpr size_t Q4K_BYTES = 144u;
static constexpr size_t GU_STRIDE = GU_BLKS * Q4K_BYTES;  // 1152
static constexpr size_t DN_STRIDE = DN_BLKS * Q4K_BYTES;  //  288
static constexpr int CARVEOUT_PCT_64K = 64;

__device__ __forceinline__ uint32_t ldcs_u32(const void* p) {
    return __ldcs(reinterpret_cast<const uint32_t*>(p));
}
__device__ __forceinline__ uint4 ldcs_u4(const void* p) {
    return __ldcs(reinterpret_cast<const uint4*>(p));
}
__device__ __forceinline__ void stcs_f32(float* p, float v) {
    asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(p), "f"(v));
}

// Decode 6-bit (sc, m) pair for sub-block pair j in [0..3] from scales[0..11]
// packed as three uint32_t words: s0123=scales[0..3], s4567=scales[4..7], s89ab=scales[8..11].
__device__ __forceinline__ void decode_sm_pair(
    uint32_t w0, uint32_t w1, uint32_t w2, int j,
    float& sc0, float& sc1, float& m0, float& m1) {
    // Sub-blocks 2*j and 2*j+1
    uint32_t s_lo, s_hi, m_lo, m_hi;
    if (j == 0) {
        s_lo = w0 & 0x3Fu;          s_hi = (w0 >> 8) & 0x3Fu;
        m_lo = w1 & 0x3Fu;          m_hi = (w1 >> 8) & 0x3Fu;
    } else if (j == 1) {
        s_lo = (w0 >> 16) & 0x3Fu;  s_hi = (w0 >> 24) & 0x3Fu;
        m_lo = (w1 >> 16) & 0x3Fu;  m_hi = (w1 >> 24) & 0x3Fu;
    } else if (j == 2) {
        s_lo = (w2 & 0x0Fu)        | (((w0 >> 6)  & 0x03u) << 4);
        s_hi = ((w2 >> 8) & 0x0Fu) | (((w0 >> 14) & 0x03u) << 4);
        m_lo = ((w2 >> 4) & 0x0Fu) | (((w1 >> 6)  & 0x03u) << 4);
        m_hi = ((w2 >> 12) & 0x0Fu)| (((w1 >> 14) & 0x03u) << 4);
    } else {
        s_lo = ((w2 >> 16) & 0x0Fu)| (((w0 >> 22) & 0x03u) << 4);
        s_hi = ((w2 >> 24) & 0x0Fu)| (((w0 >> 30) & 0x03u) << 4);
        m_lo = ((w2 >> 20) & 0x0Fu)| (((w1 >> 22) & 0x03u) << 4);
        m_hi = ((w2 >> 28) & 0x0Fu)| (((w1 >> 30) & 0x03u) << 4);
    }
    sc0 = static_cast<float>(s_lo);
    sc1 = static_cast<float>(s_hi);
    m0  = static_cast<float>(m_lo);
    m1  = static_cast<float>(m_hi);
}

// Compute sum of signed int8 bytes in uint32_t using dp4a with 0x01010101
__device__ __forceinline__ int bytesum_s8(uint32_t x) {
    return __dp4a(0x01010101, static_cast<int>(x), 0);
}

__device__ __forceinline__ float warp_sum_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float silu_mul(float g, float u) {
    return ((g < -88.0f) ? 0.0f : __fdiv_rn(g, 1.0f + expf(-g))) * u;
}

__device__ __forceinline__ float q8_1_finite_clamp(float v) {
    return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}

__device__ __forceinline__ void quant_write_q8_1(
    float h_val, int lane, block_q8_1* __restrict__ out_blk) {
    const float amax = warp_max_xor(fabsf(h_val));
    const float sum  = warp_sum_xor(h_val);
    const float d    = q8_1_finite_clamp(__fdiv_rn(amax, 127.0f));
    int8_t q = 0;
    if (d > 0.0f) {
        int qi = static_cast<int>(::lrintf(__fdiv_rn(h_val, d)));
        if (qi < -127) qi = -127;
        if (qi >  127) qi =  127;
        q = static_cast<int8_t>(qi);
    }
    out_blk->qs[lane] = q;
    if (lane == 0) {
        out_blk->ds = __floats2half2_rn(d, q8_1_finite_clamp(sum));
    }
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
}

// ----------------------------------------------------------------------------
// Shared memory layouts (strictly 16B aligned, max m <= 8)
// ----------------------------------------------------------------------------
struct __align__(16) GuSmem {
    union {
        uint2 mma[32][32];           // 8192 B (XOR swizzled [ib_in_pass][g*4 + (t^(g&3))])
        uint32_t dp4a[4][64][8];     // 8192 B ([tok][ib][word 0..7], natural order)
        float partial[2][2][8][32];  // 4096 B ([is_up][k_half][tok][row])
    } b;
    float h_dp4a[4][32];             //  512 B (outside union)
    union {
        float mma[32][8];            // 1024 B (d8)
        float dp4a[4][64];           // 1024 B (d8)
    } d;
    union {
        float mma[32][8];            // 1024 B (d8 * sum(q8))
        float dp4a[4][64];           // 1024 B (d8 * sum(q8))
    } ds;
    int32_t tok_id[8];               //   32 B
};
static_assert(sizeof(GuSmem) == 10784, "GuSmem size mismatch");

struct __align__(16) DownSmem {
    union {
        uint2 mma[16][32];           // 4096 B
        uint32_t dp4a[4][16][8];     // 2048 B
        float out[4][8][16];         // 2048 B
    } b;
    union {
        float mma[16][8];            //  512 B
        float dp4a[4][16];           //  256 B
    } d;
    union {
        float mma[16][8];            //  512 B
        float dp4a[4][16];           //  256 B
    } ds;
    int32_t dst[8];                  //   32 B
};
static_assert(sizeof(DownSmem) == 5152, "DownSmem size mismatch");

// Load block_q8_1 into natural DP4A layout + compute d8 and d8 * sum(q8).
__device__ __forceinline__ void stage_q8_1_dp4a(
    const block_q8_1* __restrict__ src,
    uint32_t* __restrict__ dst_w, float& out_d, float& out_ds) {
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(src->qs);
    int s = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t w = q32[i];
        dst_w[i] = w;
        s += bytesum_s8(w);
    }
    const float xd = __half2float(__low2half(src->ds));
    out_d  = xd;
    out_ds = xd * static_cast<float>(s);
}

// Load block_q8_1 into XOR-swizzled MMA layout [ib][tok*4 + (t^(tok&3))] + d8 + d8*sum(q8).
// B fragment for m16n8k32 needs (cols t*4..t*4+3, cols t*4+16..t*4+19) = (q32[t], q32[t+4]).
__device__ __forceinline__ void stage_q8_1_mma(
    const block_q8_1* __restrict__ src,
    uint2* __restrict__ smem_b_ib,
    float* __restrict__ smem_d_ib,
    float* __restrict__ smem_ds_ib,
    int tok) {
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(src->qs);
    int s = 0;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t lo = q32[t];
        const uint32_t hi = q32[t + 4];
        s += bytesum_s8(lo) + bytesum_s8(hi);
        smem_b_ib[tok * 4 + (t ^ (tok & 3))] = make_uint2(lo, hi);
    }
    const float xd = __half2float(__low2half(src->ds));
    smem_d_ib[tok]  = xd;
    smem_ds_ib[tok] = xd * static_cast<float>(s);
}

__device__ __forceinline__ void zero_q8_1_mma(
    uint2* __restrict__ smem_b_ib,
    float* __restrict__ smem_d_ib,
    float* __restrict__ smem_ds_ib,
    int tok) {
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        smem_b_ib[tok * 4 + (t ^ (tok & 3))] = make_uint2(0u, 0u);
    }
    smem_d_ib[tok]  = 0.0f;
    smem_ds_ib[tok] = 0.0f;
}

// Helper: load one block_q4_K header (16B) across t=0..3 and broadcast to t=0..3
__device__ __forceinline__ void load_hdr_shfl(
    const uint8_t* __restrict__ blk_ptr, uint32_t lane, uint32_t t,
    float& d, float& dmin, uint32_t& w0, uint32_t& w1, uint32_t& w2) {
    const uint32_t val = ldcs_u32(blk_ptr + t * 4u);
    const uint32_t dm_u = __shfl_sync(0xFFFFFFFFu, val, lane & ~3u);
    w0 = __shfl_sync(0xFFFFFFFFu, val, (lane & ~3u) | 1u);
    w1 = __shfl_sync(0xFFFFFFFFu, val, (lane & ~3u) | 2u);
    w2 = __shfl_sync(0xFFFFFFFFu, val, (lane & ~3u) | 3u);
    const __half2 dm = *reinterpret_cast<const __half2*>(&dm_u);
    d    = __half2float(__low2half(dm));
    dmin = __half2float(__high2half(dm));
}

// MMA accumulate one 144B block_q4_K across 16 rows (row_lo = g, row_hi = g+8) and 8 tokens.
__device__ __forceinline__ void mma_blk_144b(
    const uint8_t* __restrict__ row_lo,
    const uint8_t* __restrict__ row_hi,
    uint32_t ib_tile_base, uint32_t lane, uint32_t t,
    const uint2* __restrict__ smem_b,
    const float* __restrict__ smem_d,
    const float* __restrict__ smem_ds,
    float& f0, float& f1, float& f2, float& f3) {
    float d_lo, dmin_lo, d_hi, dmin_hi;
    uint32_t w0_lo, w1_lo, w2_lo, w0_hi, w1_hi, w2_hi;
    load_hdr_shfl(row_lo, lane, t, d_lo, dmin_lo, w0_lo, w1_lo, w2_lo);
    load_hdr_shfl(row_hi, lane, t, d_hi, dmin_hi, w0_hi, w1_hi, w2_hi);

    float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
    float sm0 = 0.0f, sm1 = 0.0f, sm2 = 0.0f, sm3 = 0.0f;
    const uint32_t g = lane >> 2;
    const int tok0 = static_cast<int>(t * 2u);
    const int tok1 = tok0 + 1;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const size_t qoff = 16u + static_cast<size_t>(j) * 32u + t * 4u;
        const uint32_t ql0 = ldcs_u32(row_lo + qoff);
        const uint32_t ql1 = ldcs_u32(row_lo + qoff + 16u);
        const uint32_t qh0 = ldcs_u32(row_hi + qoff);
        const uint32_t qh1 = ldcs_u32(row_hi + qoff + 16u);

        float sc_lo_e, sc_lo_o, m_lo_e, m_lo_o;
        float sc_hi_e, sc_hi_o, m_hi_e, m_hi_o;
        decode_sm_pair(w0_lo, w1_lo, w2_lo, j, sc_lo_e, sc_lo_o, m_lo_e, m_lo_o);
        decode_sm_pair(w0_hi, w1_hi, w2_hi, j, sc_hi_e, sc_hi_o, m_hi_e, m_hi_o);

        // Even sub-block (2*j): low nibbles
        {
            const uint32_t ib = ib_tile_base + static_cast<uint32_t>(j * 2);
            const uint2 bv = smem_b[ib * 32u + g * 4u + (t ^ (g & 3u))];
            int32_t c0, c1, c2, c3;
            mma_m16n8k32_s8(c0, c1, c2, c3,
                            ql0 & 0x0F0F0F0Fu, qh0 & 0x0F0F0F0Fu,
                            ql1 & 0x0F0F0F0Fu, qh1 & 0x0F0F0F0Fu,
                            bv.x, bv.y);
            const float d8_0  = smem_d[ib * 8u + tok0];
            const float d8_1  = smem_d[ib * 8u + tok1];
            const float ds8_0 = smem_ds[ib * 8u + tok0];
            const float ds8_1 = smem_ds[ib * 8u + tok1];
            sd0 = fmaf(d8_0 * sc_lo_e, static_cast<float>(c0), sd0);
            sd1 = fmaf(d8_1 * sc_lo_e, static_cast<float>(c1), sd1);
            sd2 = fmaf(d8_0 * sc_hi_e, static_cast<float>(c2), sd2);
            sd3 = fmaf(d8_1 * sc_hi_e, static_cast<float>(c3), sd3);
            sm0 = fmaf(ds8_0, m_lo_e, sm0);
            sm1 = fmaf(ds8_1, m_lo_e, sm1);
            sm2 = fmaf(ds8_0, m_hi_e, sm2);
            sm3 = fmaf(ds8_1, m_hi_e, sm3);
        }
        // Odd sub-block (2*j+1): high nibbles
        {
            const uint32_t ib = ib_tile_base + static_cast<uint32_t>(j * 2 + 1);
            const uint2 bv = smem_b[ib * 32u + g * 4u + (t ^ (g & 3u))];
            int32_t c0, c1, c2, c3;
            mma_m16n8k32_s8(c0, c1, c2, c3,
                            (ql0 >> 4) & 0x0F0F0F0Fu, (qh0 >> 4) & 0x0F0F0F0Fu,
                            (ql1 >> 4) & 0x0F0F0F0Fu, (qh1 >> 4) & 0x0F0F0F0Fu,
                            bv.x, bv.y);
            const float d8_0  = smem_d[ib * 8u + tok0];
            const float d8_1  = smem_d[ib * 8u + tok1];
            const float ds8_0 = smem_ds[ib * 8u + tok0];
            const float ds8_1 = smem_ds[ib * 8u + tok1];
            sd0 = fmaf(d8_0 * sc_lo_o, static_cast<float>(c0), sd0);
            sd1 = fmaf(d8_1 * sc_lo_o, static_cast<float>(c1), sd1);
            sd2 = fmaf(d8_0 * sc_hi_o, static_cast<float>(c2), sd2);
            sd3 = fmaf(d8_1 * sc_hi_o, static_cast<float>(c3), sd3);
            sm0 = fmaf(ds8_0, m_lo_o, sm0);
            sm1 = fmaf(ds8_1, m_lo_o, sm1);
            sm2 = fmaf(ds8_0, m_hi_o, sm2);
            sm3 = fmaf(ds8_1, m_hi_o, sm3);
        }
    }
    f0 += d_lo * sd0 - dmin_lo * sm0;
    f1 += d_lo * sd1 - dmin_lo * sm1;
    f2 += d_hi * sd2 - dmin_hi * sm2;
    f3 += d_hi * sd3 - dmin_hi * sm3;
}

// DP4A helper: accumulate 1 super-block (144B) of 1 row across a full warp (32 lanes = 32 uint32 qs words).
template <int M>
__device__ __forceinline__ void dp4a_blk_144b(
    const uint8_t* __restrict__ blk_ptr, uint32_t lane,
    const uint32_t q8_all[M][2], // [tok][0=even, 1=odd]
    const float d8_all[M][2],
    const float ds8_all[M][2],
    float acc[M]) {
    const int j = static_cast<int>(lane >> 3);  // 0..3
    const int c = static_cast<int>(lane & 7u);  // 0..7
    const uint32_t q = ldcs_u32(blk_ptr + 16u + lane * 4u);
    const uint32_t vl = q & 0x0F0F0F0Fu;
    const uint32_t vh = (q >> 4) & 0x0F0F0F0Fu;

    uint32_t hdr = 0u;
    if (lane < 4u) hdr = ldcs_u32(blk_ptr + lane * 4u);
    const uint32_t dm_u = __shfl_sync(0xFFFFFFFFu, hdr, 0);
    const uint32_t w0   = __shfl_sync(0xFFFFFFFFu, hdr, 1);
    const uint32_t w1   = __shfl_sync(0xFFFFFFFFu, hdr, 2);
    const uint32_t w2   = __shfl_sync(0xFFFFFFFFu, hdr, 3);
    const __half2 dm = *reinterpret_cast<const __half2*>(&dm_u);
    const float d    = __half2float(__low2half(dm));
    const float dmin = __half2float(__high2half(dm));

    float sc_e, sc_o, m_e, m_o;
    decode_sm_pair(w0, w1, w2, j, sc_e, sc_o, m_e, m_o);

    #pragma unroll
    for (int t = 0; t < M; ++t) {
        const int dot_e = __dp4a(static_cast<int>(vl), static_cast<int>(q8_all[t][0]), 0);
        const int dot_o = __dp4a(static_cast<int>(vh), static_cast<int>(q8_all[t][1]), 0);
        const float sd = d8_all[t][0] * (sc_e * static_cast<float>(dot_e))
                       + d8_all[t][1] * (sc_o * static_cast<float>(dot_o));
        float sm = 0.0f;
        if (c == 0) {
            sm = ds8_all[t][0] * m_e + ds8_all[t][1] * m_o;
        }
        acc[t] += d * sd - dmin * sm;
    }
}

// ============================================================================
// GU fused bodies (grid = (16, cap_groups), block = 256 / 8 warps)
// ============================================================================
template <int M>
__device__ __forceinline__ void gu_dp4a_body(
    const uint8_t* __restrict__ exp_base, size_t up_off,
    const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ X,
    block_q8_1* __restrict__ hq,
    int c0, int b, int tid, int warp_id, uint32_t lane,
    GuSmem& smem) {
    for (int idx = tid; idx < M * Q8_PER_GU; idx += 256) {
        const int tok = idx >> 6;
        const int ib  = idx & 63;
        const int x_tok = ent_tok[c0 + tok];
        stage_q8_1_dp4a(X + static_cast<size_t>(x_tok) * Q8_PER_GU + ib,
                        &smem.b.dp4a[tok][ib][0], smem.d.dp4a[tok][ib], smem.ds.dp4a[tok][ib]);
    }
    __syncthreads();

    const int j = static_cast<int>(lane >> 3);
    const int c = static_cast<int>(lane & 7u);
    const int r_warp = b * 32 + warp_id * 4;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = r_warp + r;
        const uint8_t* wg = exp_base + static_cast<size_t>(row) * GU_STRIDE;
        const uint8_t* wu = exp_base + up_off + static_cast<size_t>(row) * GU_STRIDE;

        float ag[M], au[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

        #pragma unroll 1
        for (int blk = 0; blk < GU_BLKS; ++blk) {
            const int ib_e = blk * 8 + j * 2;
            const int ib_o = ib_e + 1;
            uint32_t q8_all[M][2];
            float d8_all[M][2], ds8_all[M][2];
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                q8_all[t][0]  = smem.b.dp4a[t][ib_e][c];
                q8_all[t][1]  = smem.b.dp4a[t][ib_o][c];
                d8_all[t][0]  = smem.d.dp4a[t][ib_e];
                d8_all[t][1]  = smem.d.dp4a[t][ib_o];
                ds8_all[t][0] = smem.ds.dp4a[t][ib_e];
                ds8_all[t][1] = smem.ds.dp4a[t][ib_o];
            }
            dp4a_blk_144b<M>(wg + blk * Q4K_BYTES, lane, q8_all, d8_all, ds8_all, ag);
            dp4a_blk_144b<M>(wu + blk * Q4K_BYTES, lane, q8_all, d8_all, ds8_all, au);
        }

        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const float gv = warp_sum_xor(ag[t]);
            const float uv = warp_sum_xor(au[t]);
            if (lane == 0u) {
                smem.h_dp4a[t][warp_id * 4 + r] = silu_mul(gv, uv);
            }
        }
    }
    __syncthreads();

    if (warp_id < M) {
        quant_write_q8_1(smem.h_dp4a[warp_id][lane], static_cast<int>(lane),
                         hq + static_cast<size_t>(c0 + warp_id) * Q8_PER_DN + b);
    }
}

__device__ __forceinline__ void gu_mma_body(
    const uint8_t* __restrict__ exp_base, size_t up_off,
    const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ X,
    block_q8_1* __restrict__ hq,
    int c0, int m, int b, int tid, int warp_id, uint32_t lane,
    GuSmem& smem) {
    const int is_up       = warp_id >> 2;
    const int row_hi_half = (warp_id >> 1) & 1;
    const int k_half      = warp_id & 1;
    const uint32_t g      = lane >> 2;
    const uint32_t t      = lane & 3u;

    const int row_off = row_hi_half * 16;
    const uint8_t* mat_base = exp_base + (is_up ? up_off : 0u);
    const uint8_t* row_lo_base = mat_base + static_cast<size_t>(b * 32 + row_off + static_cast<int>(g)) * GU_STRIDE;
    const uint8_t* row_hi_base = row_lo_base + 8u * GU_STRIDE;
    const uint32_t ib_tile_base = static_cast<uint32_t>(k_half) * 16u;

    const int st_tok = tid >> 5;
    const uint32_t st_ib = static_cast<uint32_t>(tid & 31);
    const int x_tok = (st_tok < m) ? ent_tok[c0 + st_tok] : 0;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        if (st_tok < m) {
            stage_q8_1_mma(
                X + static_cast<size_t>(x_tok) * Q8_PER_GU + (pass * 32 + static_cast<int>(st_ib)),
                &smem.b.mma[st_ib][0], &smem.d.mma[st_ib][0], &smem.ds.mma[st_ib][0], st_tok);
        } else {
            zero_q8_1_mma(&smem.b.mma[st_ib][0], &smem.d.mma[st_ib][0], &smem.ds.mma[st_ib][0], st_tok);
        }
        __syncthreads();

        const int blk_base = pass * 4 + k_half * 2;
        #pragma unroll 1
        for (int bi = 0; bi < 2; ++bi) {
            const size_t boff = static_cast<size_t>(blk_base + bi) * Q4K_BYTES;
            mma_blk_144b(row_lo_base + boff, row_hi_base + boff,
                         ib_tile_base + static_cast<uint32_t>(bi * 8), lane, t,
                         &smem.b.mma[0][0], &smem.d.mma[0][0], &smem.ds.mma[0][0],
                         f0, f1, f2, f3);
        }
        __syncthreads();
    }

    const int t0 = static_cast<int>(t * 2u);
    const int t1 = t0 + 1;
    const int r0 = row_off + static_cast<int>(g);
    const int r1 = r0 + 8;
    if (t0 < m) {
        smem.b.partial[is_up][k_half][t0][r0] = f0;
        smem.b.partial[is_up][k_half][t0][r1] = f2;
    }
    if (t1 < m) {
        smem.b.partial[is_up][k_half][t1][r0] = f1;
        smem.b.partial[is_up][k_half][t1][r1] = f3;
    }
    __syncthreads();

    if (warp_id < m) {
        const float gv = smem.b.partial[0][0][warp_id][lane] + smem.b.partial[0][1][warp_id][lane];
        const float uv = smem.b.partial[1][0][warp_id][lane] + smem.b.partial[1][1][warp_id][lane];
        quant_write_q8_1(silu_mul(gv, uv), static_cast<int>(lane),
                         hq + static_cast<size_t>(c0 + warp_id) * Q8_PER_DN + b);
    }
}

// ============================================================================
// Down bodies (grid = (32, cap_groups), block = 128 / 4 warps)
// ============================================================================
template <int M>
__device__ __forceinline__ void down_dp4a_body(
    const uint8_t* __restrict__ w_down,
    const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq,
    float* __restrict__ out,
    int c0, int r_cta, int tid, int warp_id, uint32_t lane,
    DownSmem& smem) {
    if (tid < M * Q8_PER_DN) {
        const int tok = tid >> 4;
        const int ib  = tid & 15;
        stage_q8_1_dp4a(hq + static_cast<size_t>(c0 + tok) * Q8_PER_DN + ib,
                        &smem.b.dp4a[tok][ib][0], smem.d.dp4a[tok][ib], smem.ds.dp4a[tok][ib]);
    }
    int dst[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) dst[t] = ent_dst[c0 + t];
    __syncthreads();

    const int j = static_cast<int>(lane >> 3);
    const int c = static_cast<int>(lane & 7u);
    const int r_warp = r_cta + warp_id * 16;

    // Pre-fetch q8_1 slices for both super-blocks into registers (reused across all 16 rows)
    uint32_t q8_b0[M][2], q8_b1[M][2];
    float d8_b0[M][2], d8_b1[M][2], ds8_b0[M][2], ds8_b1[M][2];
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        const int e0 = j * 2, o0 = e0 + 1;
        const int e1 = 8 + j * 2, o1 = e1 + 1;
        q8_b0[t][0]  = smem.b.dp4a[t][e0][c];  q8_b0[t][1]  = smem.b.dp4a[t][o0][c];
        d8_b0[t][0]  = smem.d.dp4a[t][e0];     d8_b0[t][1]  = smem.d.dp4a[t][o0];
        ds8_b0[t][0] = smem.ds.dp4a[t][e0];    ds8_b0[t][1] = smem.ds.dp4a[t][o0];
        q8_b1[t][0]  = smem.b.dp4a[t][e1][c];  q8_b1[t][1]  = smem.b.dp4a[t][o1][c];
        d8_b1[t][0]  = smem.d.dp4a[t][e1];     d8_b1[t][1]  = smem.d.dp4a[t][o1];
        ds8_b1[t][0] = smem.ds.dp4a[t][e1];    ds8_b1[t][1] = smem.ds.dp4a[t][o1];
    }

    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const uint8_t* wrow = w_down + static_cast<size_t>(r_warp + r) * DN_STRIDE;
        float acc[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) acc[t] = 0.0f;
        dp4a_blk_144b<M>(wrow, lane, q8_b0, d8_b0, ds8_b0, acc);
        dp4a_blk_144b<M>(wrow + Q4K_BYTES, lane, q8_b1, d8_b1, ds8_b1, acc);
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const float v = warp_sum_xor(acc[t]);
            if (lane == 0u) {
                stcs_f32(out + static_cast<size_t>(dst[t]) * N_EMBD + r_warp + r, v);
            }
        }
    }
}

__device__ __forceinline__ void down_mma_body(
    const uint8_t* __restrict__ w_down,
    const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq,
    float* __restrict__ out,
    int c0, int m, int r_cta, int tid, int warp_id, uint32_t lane,
    DownSmem& smem) {
    const int st_tok = tid >> 4;
    const uint32_t st_ib = static_cast<uint32_t>(tid & 15);
    if (st_tok < m) {
        stage_q8_1_mma(hq + static_cast<size_t>(c0 + st_tok) * Q8_PER_DN + static_cast<int>(st_ib),
                       &smem.b.mma[st_ib][0], &smem.d.mma[st_ib][0], &smem.ds.mma[st_ib][0], st_tok);
    } else {
        zero_q8_1_mma(&smem.b.mma[st_ib][0], &smem.d.mma[st_ib][0], &smem.ds.mma[st_ib][0], st_tok);
    }
    if (tid < m) smem.dst[tid] = ent_dst[c0 + tid];
    __syncthreads();

    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint8_t* row_lo = w_down + static_cast<size_t>(r_cta + warp_id * 16 + static_cast<int>(g)) * DN_STRIDE;
    const uint8_t* row_hi = row_lo + 8u * DN_STRIDE;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    mma_blk_144b(row_lo, row_hi, 0u, lane, t,
                 &smem.b.mma[0][0], &smem.d.mma[0][0], &smem.ds.mma[0][0],
                 f0, f1, f2, f3);
    mma_blk_144b(row_lo + Q4K_BYTES, row_hi + Q4K_BYTES, 8u, lane, t,
                 &smem.b.mma[0][0], &smem.d.mma[0][0], &smem.ds.mma[0][0],
                 f0, f1, f2, f3);
    __syncthreads();

    const int t0 = static_cast<int>(t * 2u);
    const int t1 = t0 + 1;
    if (t0 < m) {
        smem.b.out[warp_id][t0][g]      = f0;
        smem.b.out[warp_id][t0][g + 8u] = f2;
    }
    if (t1 < m) {
        smem.b.out[warp_id][t1][g]      = f1;
        smem.b.out[warp_id][t1][g + 8u] = f3;
    }
    __syncthreads();

    const int row_in_cta = tid & 63;
    const int tok_pass   = tid >> 6;
    for (int tok = tok_pass; tok < m; tok += 2) {
        const int dst = smem.dst[tok];
        stcs_f32(out + static_cast<size_t>(dst) * N_EMBD + r_cta + row_in_cta,
                 smem.b.out[row_in_cta >> 4][tok][row_in_cta & 15]);
    }
}

} // namespace q4k_sm86_detail

// ============================================================================
// __global__ kernel entries
// ============================================================================
__global__ __launch_bounds__(256, 3)
void q4_k_gu_fused_sm86_kernel(
    const uint64_t* __restrict__ grp_ptr,
    const int32_t*  __restrict__ grp_start,
    const int32_t*  __restrict__ d_n_groups,
    const int32_t*  __restrict__ ent_tok,
    const block_q8_1* __restrict__ X,
    block_q8_1* __restrict__ hq,
    size_t up_off) {
    using namespace q4k_sm86_detail;
    const int g = static_cast<int>(blockIdx.y);
    if (g >= *d_n_groups) return;
    const int c0 = grp_start[g];
    const int m  = grp_start[g + 1] - c0;
    if (m <= 0) return;

    __shared__ GuSmem smem;
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const int b       = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);

#if Q4K_MMA_MIN_M <= 1
    gu_mma_body(exp_base, up_off, ent_tok, X, hq, c0, m, b, tid, warp_id, lane, smem);
#else
    if (m == 1) {
        gu_dp4a_body<1>(exp_base, up_off, ent_tok, X, hq, c0, b, tid, warp_id, lane, smem);
#if Q4K_MMA_MIN_M > 2
    } else if (m == 2) {
        gu_dp4a_body<2>(exp_base, up_off, ent_tok, X, hq, c0, b, tid, warp_id, lane, smem);
#endif
#if Q4K_MMA_MIN_M > 3
    } else if (m == 3) {
        gu_dp4a_body<3>(exp_base, up_off, ent_tok, X, hq, c0, b, tid, warp_id, lane, smem);
#endif
    } else {
        gu_mma_body(exp_base, up_off, ent_tok, X, hq, c0, m, b, tid, warp_id, lane, smem);
    }
#endif
}

__global__ __launch_bounds__(128, 6)
void q4_k_down_sm86_kernel(
    const uint64_t* __restrict__ grp_ptr,
    const int32_t*  __restrict__ grp_start,
    const int32_t*  __restrict__ d_n_groups,
    const int32_t*  __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq,
    float* __restrict__ out,
    size_t down_off) {
    using namespace q4k_sm86_detail;
    const int g = static_cast<int>(blockIdx.y);
    if (g >= *d_n_groups) return;
    const int c0 = grp_start[g];
    const int m  = grp_start[g + 1] - c0;
    if (m <= 0) return;

    __shared__ DownSmem smem;
    const uint8_t* w_down = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;
    const int r_cta   = static_cast<int>(blockIdx.x) * 64;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);

#if Q4K_MMA_MIN_M <= 1
    down_mma_body(w_down, ent_dst, hq, out, c0, m, r_cta, tid, warp_id, lane, smem);
#else
    if (m == 1) {
        down_dp4a_body<1>(w_down, ent_dst, hq, out, c0, r_cta, tid, warp_id, lane, smem);
#if Q4K_MMA_MIN_M > 2
    } else if (m == 2) {
        down_dp4a_body<2>(w_down, ent_dst, hq, out, c0, r_cta, tid, warp_id, lane, smem);
#endif
#if Q4K_MMA_MIN_M > 3
    } else if (m == 3) {
        down_dp4a_body<3>(w_down, ent_dst, hq, out, c0, r_cta, tid, warp_id, lane, smem);
#endif
    } else {
        down_mma_body(w_down, ent_dst, hq, out, c0, m, r_cta, tid, warp_id, lane, smem);
    }
#endif
}

inline cudaError_t init_q4_k_moe_sm86(int dev = -1) {
    int cur_dev = 0;
    cudaError_t err = cudaGetDevice(&cur_dev);
    if (err != cudaSuccess) return err;
    const int target = (dev < 0) ? cur_dev : dev;
    if (target != cur_dev) {
        err = cudaSetDevice(target);
        if (err != cudaSuccess) return err;
    }
    cudaError_t e1 = cudaFuncSetAttribute(
        q4_k_gu_fused_sm86_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        q4k_sm86_detail::CARVEOUT_PCT_64K);
    cudaError_t e2 = cudaFuncSetAttribute(
        q4_k_down_sm86_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        q4k_sm86_detail::CARVEOUT_PCT_64K);
    if (target != cur_dev) {
        cudaError_t er = cudaSetDevice(cur_dev);
        if (e1 == cudaSuccess && e2 == cudaSuccess && er != cudaSuccess) return er;
    }
    return (e1 != cudaSuccess) ? e1 : e2;
}

inline void launch_q4_k_gu_fused_sm86(
    const uint64_t* grp_ptr, const int32_t* grp_start, const int32_t* d_n_groups,
    int cap_groups, const int32_t* ent_tok, const block_q8_1* X, block_q8_1* hq,
    size_t up_off, cudaStream_t stream = 0) {
    if (cap_groups <= 0) return;
    q4_k_gu_fused_sm86_kernel<<<dim3(16u, static_cast<unsigned>(cap_groups), 1u), 256u, 0, stream>>>(
        grp_ptr, grp_start, d_n_groups, ent_tok, X, hq, up_off);
}

inline void launch_q4_k_down_sm86(
    const uint64_t* grp_ptr, const int32_t* grp_start, const int32_t* d_n_groups,
    int cap_groups, const int32_t* ent_dst, const block_q8_1* hq, float* out,
    size_t down_off, cudaStream_t stream = 0) {
    if (cap_groups <= 0) return;
    q4_k_down_sm86_kernel<<<dim3(32u, static_cast<unsigned>(cap_groups), 1u), 128u, 0, stream>>>(
        grp_ptr, grp_start, d_n_groups, ent_dst, hq, out, down_off);
}


namespace strata {
namespace kernels {
namespace {

struct Q4kDeviceConfig {
    bool queried = false;
    int cc_major = 0;
};

Q4kDeviceConfig& get_q4k_device_config(int dev) {
    static Q4kDeviceConfig cfgs[16];
    static std::mutex mu;
    const int idx = (dev >= 0 && dev < 16) ? dev : 0;
    Q4kDeviceConfig& c = cfgs[idx];
    if (!c.queried) {
        std::lock_guard<std::mutex> lk(mu);
        if (!c.queried) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                c.cc_major = prop.major;
            }
            c.queried = true;
        }
    }
    return c;
}

bool q4k_env_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q4K_SM86_MOE");
        return v == nullptr || !(v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

bool q4k_gu_env_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q4K_SM86_GU");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

std::once_flag g_q4k_init_once;
std::once_flag g_q4k_log_gu_once;
std::once_flag g_q4k_log_dn_once;
bool g_q4k_init_ok = false;
std::atomic<bool> g_q4k_ready{false};

inline bool q4k_common_guards(int64_t n_embd, int64_t n_ff, int had_block, bool gu_nib,
                              size_t tail_off, int64_t cap_groups, int64_t cap_entries,
                              int max_group_m) {
    if (!q4_k_tc_moe_enabled()) return false;
    if (n_embd != 2048 || n_ff != 512) return false;
    if (had_block != 0 || gu_nib || tail_off != 0) return false;
    if (cap_groups <= 0 || cap_groups > 64) return false;
    if (cap_entries <= 0 || cap_entries > 64) return false;
    if (max_group_m <= 0 || max_group_m > 8) return false;
    if (!g_q4k_ready.load(std::memory_order_acquire)) return false;
    return true;
}

}  // namespace

bool q4_k_tc_moe_enabled() {
    if (!q4k_env_on()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    return get_q4k_device_config(dev).cc_major >= 8;
}

bool init_q4_k_tc_moe(int dev) {
    if (!q4k_env_on()) return false;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) return false;
    std::call_once(g_q4k_init_once, [dev]() {
        g_q4k_init_ok = (init_q4_k_moe_sm86(dev) == cudaSuccess);
    });
    const bool ready = g_q4k_init_ok && get_q4k_device_config(dev).cc_major >= 8;
    g_q4k_ready.store(ready, std::memory_order_release);
    return ready;
}

bool try_launch_q4_k_gu_sm86(
    int gu_type, int64_t n_embd, int64_t n_ff, int had_block, bool gu_nib,
    size_t tail_off, size_t up_off,
    const unsigned long long* grp_ptr, const int32_t* grp_start,
    const int32_t* n_groups, const int32_t* ent_tok,
    int64_t cap_groups, int64_t cap_entries, int max_group_m,
    const void* x_q8_1, void* hq, cudaStream_t stream) {
    if (!q4k_gu_env_on()) return false;
    if (gu_type != static_cast<int>(strata::quant::Type::Q4_K)) return false;
    if ((up_off & 15u) != 0u) return false;
    if (!grp_ptr || !grp_start || !n_groups || !ent_tok || !x_q8_1 || !hq) return false;
    if (!q4k_common_guards(n_embd, n_ff, had_block, gu_nib, tail_off,
                           cap_groups, cap_entries, max_group_m)) return false;
    launch_q4_k_gu_fused_sm86(
        reinterpret_cast<const uint64_t*>(grp_ptr), grp_start, n_groups,
        static_cast<int>(cap_groups), ent_tok,
        static_cast<const block_q8_1*>(x_q8_1),
        static_cast<block_q8_1*>(hq), up_off, stream);
    std::call_once(g_q4k_log_gu_once, []() {
        std::fprintf(stderr, "[q4_k_sm86_moe] active GU (type=12, mma_min_m=1, max_m<=8)\n");
        std::fflush(stderr);
    });
    return true;
}

bool try_launch_q4_k_down_sm86(
    int d_type, int64_t n_embd, int64_t n_ff, int had_block, bool gu_nib,
    size_t tail_off, size_t down_off,
    const unsigned long long* grp_ptr, const int32_t* grp_start,
    const int32_t* n_groups, const int32_t* ent_dst,
    int64_t cap_groups, int64_t cap_entries, int max_group_m,
    const void* hq, float* out, cudaStream_t stream) {
    if (d_type != static_cast<int>(strata::quant::Type::Q4_K)) return false;
    if ((down_off & 15u) != 0u) return false;
    if (!grp_ptr || !grp_start || !n_groups || !ent_dst || !hq || !out) return false;
    if (!q4k_common_guards(n_embd, n_ff, had_block, gu_nib, tail_off,
                           cap_groups, cap_entries, max_group_m)) return false;
    launch_q4_k_down_sm86(
        reinterpret_cast<const uint64_t*>(grp_ptr), grp_start, n_groups,
        static_cast<int>(cap_groups), ent_dst,
        static_cast<const block_q8_1*>(hq), out, down_off, stream);
    std::call_once(g_q4k_log_dn_once, []() {
        std::fprintf(stderr, "[q4_k_sm86_moe] active Down (type=12, mma_min_m=1, max_m<=8)\n");
        std::fflush(stderr);
    });
    return true;
}

}}  // namespace strata::kernels

#endif
