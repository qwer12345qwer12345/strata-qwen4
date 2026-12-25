// ============================================================================
// iq4_xs_tc_moe.cu - SM86+ IQ4_XS (ggml type 23) grouped MoE kernels
// (GU fused SwiGLU+q8_1 and Down).  Standalone single translation unit derived
// from Issue #19 Phase 1 verified kernel iq4_xs_moe_sm86.cuh.
// Locked configuration: IQ4XS_MMA_MIN_M=3, IQ4XS_USE_CACHE_HINT=0 (0 spill).
// ============================================================================
#include "strata/kernels/iq4_xs_tc_moe.hpp"

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && \
    !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)

#include "strata/quant/types.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>

// Lock Phase 1 selected knobs (0 stack / 0 spill / fastest across 6 scenarios).
#undef IQ4XS_MMA_MIN_M
#define IQ4XS_MMA_MIN_M 3
#undef IQ4XS_USE_CACHE_HINT
#define IQ4XS_USE_CACHE_HINT 0

// ============================================================================
// RTX 3080 12GB (GA102 / sm_86) 原地无损 IQ4_XS Grouped MoE 算子
//   - 零额外显存、零 workspace、原地直读 GGML block_iq4_xs (136 B)
//   - GU+SwiGLU -> Q8_1 融合核 (含精确 ds.y = sum) & Down 核 (纯赋值 __stcs)
//   - m < IQ4XS_MMA_MIN_M : 2-LUT 正负拆分 prmt.b32 + 未合并 __dp4a (100% 合并 uint2)
//   - m >= IQ4XS_MMA_MIN_M: 2-LUT 正负拆分 prmt.b32 + INT8 TC mma.m16n8k32
//   - 严格 CUDA Graph 捕获安全 (init_iq4_xs_moe_sm86 一次性设 Carveout)
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>
#include <cmath>

#ifndef IQ4XS_MMA_MIN_M
#define IQ4XS_MMA_MIN_M 3   // 默认 m<=2 DP4A, m>=3 INT8 TC; 可设 3/4/5 实测对比
#endif

#ifndef IQ4XS_USE_CACHE_HINT
#define IQ4XS_USE_CACHE_HINT 1  // 1: createpolicy L2::evict_first + L2::128B; 0: __ldcs
#endif

#ifndef IQ4_XS_BLOCK_TYPES_DEFINED
#define IQ4_XS_BLOCK_TYPES_DEFINED
#pragma pack(push, 1)
struct block_iq4_xs {
    __half   d;            // offset 0,  2 B: super-block FP16 scale
    uint16_t scales_h;     // offset 2,  2 B: high 2-bit x 8 sub-blocks
    uint8_t  scales_l[4];  // offset 4,  4 B: low 4-bit x 8 sub-blocks
    uint8_t  qs[128];      // offset 8, 128 B: 256 x 4-bit LUT indices
};
#pragma pack(pop)
static_assert(sizeof(block_iq4_xs) == 136, "block_iq4_xs must be 136 bytes");

struct block_q8_1 {
    __half2 ds;            // ds.x = FP16 scale d_x, ds.y = FP16 sum(x_32)
    int8_t  qs[32];        // 32 signed int8 quantized activations
};
static_assert(sizeof(block_q8_1) == 36, "block_q8_1 must be 36 bytes");
#endif // IQ4_XS_BLOCK_TYPES_DEFINED

namespace iq4xs_sm86_detail {

static constexpr int N_EMBD     = 2048;
static constexpr int N_FF       = 512;
static constexpr int Q8_PER_GU  = N_EMBD / 32;            // 64
static constexpr int Q8_PER_DN  = N_FF / 32;              // 16
static constexpr int GU_PAIRS   = N_EMBD / 512;           // 4 (8 super-blocks)
static constexpr int GU_STRIDE  = 8 * 136;                // 1088 B = 68 x 16 B
static constexpr int DN_STRIDE  = 2 * 136;                // 272 B  = 17 x 16 B
static constexpr int PAIR_BYTES = 2 * 136;                // 272 B  = 17 x 16 B

// sm_86 Carveout 离散档位: 50% -> 64 KiB SMEM / 64 KiB L1
static constexpr int CARVEOUT_PCT_64K = 50;

// ----------------------------------------------------------------------------
// PTX 流式访存与 L2::evict_first 策略 (保护 6 MiB L2 不被权重流冲刷)
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint64_t evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && IQ4XS_USE_CACHE_HINT
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint2 ld_stream_u2(const void* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && IQ4XS_USE_CACHE_HINT
    uint2 v;
    asm("ld.global.nc.L1::evict_first.L2::cache_hint.L2::128B.v2.u32 {%0, %1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr), "l"(policy));
    return v;
#else
    return __ldcs(reinterpret_cast<const uint2*>(ptr));
#endif
}

__device__ __forceinline__ uint4 ld_stream_u4(const void* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && IQ4XS_USE_CACHE_HINT
    uint4 v;
    asm("ld.global.nc.L1::evict_first.L2::cache_hint.L2::128B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(policy));
    return v;
#else
    return __ldcs(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ void stcs_f32(float* ptr, float v) {
    asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(ptr), "f"(v));
}

__device__ __forceinline__ void stcs_f4(float* ptr, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

// ----------------------------------------------------------------------------
// 2-LUT 正负拆分 prmt.b32 (所有常量字节 bit7 == 0，利用 bit3=1 符号扩展生成 0)
//   LP = -kvalues_iq4nl[0..7]  = {127, 104, 83, 65, 49, 35, 22, 10}
//   H  = +kvalues_iq4nl[8..15] = {  1,  13,  25,  38,  53,  69,  89, 113}
//   对任意 8 nibble 字 q: 精确 w = b - a, 且 a,b 均 ∈ [0, 127]
// ----------------------------------------------------------------------------
__device__ __forceinline__ void decode_pos_4x2(uint32_t q, uint32_t& b0, uint32_t& b1) {
    constexpr uint32_t H0 = 0x26190D01u;
    constexpr uint32_t H1 = 0x71594535u;
    const uint32_t qh  = q ^ 0x88888888u;
    const uint32_t s1h = qh >> 16;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(b0) : "r"(H0), "r"(H1), "r"(qh));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(b1) : "r"(H0), "r"(H1), "r"(s1h));
}

__device__ __forceinline__ void decode_neg_4x2(uint32_t q, uint32_t& a0, uint32_t& a1) {
    constexpr uint32_t LP0 = 0x4153687Fu;
    constexpr uint32_t LP1 = 0x0A162331u;
    const uint32_t s1 = q >> 16;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(a0) : "r"(LP0), "r"(LP1), "r"(q));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(a1) : "r"(LP0), "r"(LP1), "r"(s1));
}

__device__ __forceinline__ void decode_split_4x2(
    uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& b0, uint32_t& b1) {
    constexpr uint32_t LP0 = 0x4153687Fu;
    constexpr uint32_t LP1 = 0x0A162331u;
    constexpr uint32_t H0  = 0x26190D01u;
    constexpr uint32_t H1  = 0x71594535u;
    const uint32_t qh  = q ^ 0x88888888u;
    const uint32_t s1  = q >> 16;
    const uint32_t s1h = s1 ^ 0x8888u;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(a0) : "r"(LP0), "r"(LP1), "r"(q));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(b0) : "r"(H0),  "r"(H1),  "r"(qh));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(a1) : "r"(LP0), "r"(LP1), "r"(s1));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(b1) : "r"(H0),  "r"(H1),  "r"(s1h));
}

__device__ __forceinline__ int unpack_ls_m32(uint32_t hx, uint32_t hy, uint32_t ib) {
    const uint32_t lo4 = (hy >> (4u * ib)) & 0xFu;
    const uint32_t hi2 = (hx >> (16u + 2u * ib)) & 0x3u;
    return static_cast<int>(lo4 | (hi2 << 4)) - 32;
}

__device__ __forceinline__ float unpack_d(uint32_t hx) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(hx & 0xFFFFu)));
}

// ----------------------------------------------------------------------------
// 4x4 蝶形转置 (4-lane quad 内仅 4 条 __shfl_xor_sync)
// ----------------------------------------------------------------------------
__device__ __forceinline__ void transpose4x4_quad(
    uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3, uint32_t t) {
    const bool t1 = (t & 1u) != 0u;
    const bool t2 = (t & 2u) != 0u;

    const uint32_t s01 = t1 ? v0 : v1;
    const uint32_t s23 = t1 ? v2 : v3;
    const uint32_t r01 = __shfl_xor_sync(0xffffffffu, s01, 1);
    const uint32_t r23 = __shfl_xor_sync(0xffffffffu, s23, 1);
    const uint32_t a0  = t1 ? r01 : v0;
    const uint32_t a1  = t1 ? v1  : r01;
    const uint32_t a2  = t1 ? r23 : v2;
    const uint32_t a3  = t1 ? v3  : r23;

    const uint32_t p0 = t2 ? a0 : a2;
    const uint32_t p1 = t2 ? a1 : a3;
    const uint32_t q0 = __shfl_xor_sync(0xffffffffu, p0, 2);
    const uint32_t q1 = __shfl_xor_sync(0xffffffffu, p1, 2);
    v0 = t2 ? q0 : a0;
    v1 = t2 ? q1 : a1;
    v2 = t2 ? a2 : q0;
    v3 = t2 ? a3 : q1;
}

// ----------------------------------------------------------------------------
// INT8 Tensor Core mma.m16n8k32 (D = A * B, C = 0)
// ----------------------------------------------------------------------------
__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    const int32_t z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(z), "r"(z), "r"(z), "r"(z));
}

__device__ __forceinline__ void mma_sub1(
    uint32_t q_lo, uint32_t q_hi,
    uint32_t hlo_x, uint32_t hlo_y, uint32_t hhi_x, uint32_t hhi_y,
    uint32_t ib_blk, uint32_t ib_tile, uint32_t lane, uint32_t t,
    const uint2* __restrict__ smem_b, const float* __restrict__ smem_d,
    float& sb0, float& sb1, float& sb2, float& sb3) {
    const uint32_t swz = ((ib_tile & 7u) << 2) | ((ib_tile >> 3) & 3u);
    const uint2 xb = smem_b[ib_tile * 32u + (lane ^ swz)];

    int32_t dp0, dp1, dp2, dp3;
    {
        uint32_t b0, b1, b2, b3;
        decode_pos_4x2(q_lo, b0, b2);
        decode_pos_4x2(q_hi, b1, b3);
        mma_m16n8k32_s8(dp0, dp1, dp2, dp3, b0, b1, b2, b3, xb.x, xb.y);
    }
    int32_t dn0, dn1, dn2, dn3;
    {
        uint32_t a0, a1, a2, a3;
        decode_neg_4x2(q_lo, a0, a2);
        decode_neg_4x2(q_hi, a1, a3);
        mma_m16n8k32_s8(dn0, dn1, dn2, dn3, a0, a1, a2, a3, xb.x, xb.y);
    }

    const int32_t ls_lo = unpack_ls_m32(hlo_x, hlo_y, ib_blk);
    const int32_t ls_hi = unpack_ls_m32(hhi_x, hhi_y, ib_blk);
    const float xd0 = smem_d[ib_tile * 8u + (t * 2u)];
    const float xd1 = smem_d[ib_tile * 8u + (t * 2u + 1u)];

    // |dot32 * (ls - 32)| <= 16,646,144 < 2^24 -> FP32 精确无舍入
    sb0 = fmaf(static_cast<float>((dp0 - dn0) * ls_lo), xd0, sb0);
    sb1 = fmaf(static_cast<float>((dp1 - dn1) * ls_lo), xd1, sb1);
    sb2 = fmaf(static_cast<float>((dp2 - dn2) * ls_hi), xd0, sb2);
    sb3 = fmaf(static_cast<float>((dp3 - dn3) * ls_hi), xd1, sb3);
}

// ----------------------------------------------------------------------------
// 16 行 × 2 超块 (272 B = 17 x 16 B, 100% 16B 对齐 64B 扇区合并读取)
// ----------------------------------------------------------------------------
__device__ __forceinline__ void mma_pair_272b(
    const uint8_t* __restrict__ row_lo_pair,
    const uint8_t* __restrict__ row_hi_pair,
    uint32_t ib_tile_base, uint32_t lane, uint32_t t, uint64_t policy,
    const uint2* __restrict__ smem_b, const float* __restrict__ smem_d,
    float& f0, float& f1, float& f2, float& f3) {
    const uint4* p_lo = reinterpret_cast<const uint4*>(row_lo_pair);
    const uint4* p_hi = reinterpret_cast<const uint4*>(row_hi_pair);
    const uint32_t g_base = lane & ~3u;
    const uint32_t next_t = g_base | ((t + 1u) & 3u);
    const bool     is_t0  = (t == 0u);

    // 首波 4 x 16B x 2 行 = 2,048 B/warp 同时在途
    uint4 lo_a = ld_stream_u4(p_lo + t, policy);
    uint4 hi_a = ld_stream_u4(p_hi + t, policy);
    uint4 lo_b = ld_stream_u4(p_lo + 4u + t, policy);
    uint4 hi_b = ld_stream_u4(p_hi + 4u + t, policy);

    // blk0 (偶数超块, qs 偏移 +8B): 广播 hdr0
    const uint32_t h0_lo_x = __shfl_sync(0xffffffffu, lo_a.x, g_base);
    const uint32_t h0_lo_y = __shfl_sync(0xffffffffu, lo_a.y, g_base);
    const uint32_t h0_hi_x = __shfl_sync(0xffffffffu, hi_a.x, g_base);
    const uint32_t h0_hi_y = __shfl_sync(0xffffffffu, hi_a.y, g_base);

    // 预取 u[8] (仅 t==0, 含 qs0[120..127] + hdr1)，隐藏于 ib=0..3 计算
    uint4 lo_8 = make_uint4(0, 0, 0, 0);
    uint4 hi_8 = make_uint4(0, 0, 0, 0);
    if (is_t0) {
        lo_8 = ld_stream_u4(p_lo + 8u, policy);
        hi_8 = ld_stream_u4(p_hi + 8u, policy);
    }

    // blk0 ib=0..3 左移 2 字并 4x4 转置
    uint32_t qa0 = lo_a.z, qa1 = lo_a.w;
    uint32_t qa2 = __shfl_sync(0xffffffffu, is_t0 ? lo_b.x : lo_a.x, next_t);
    uint32_t qa3 = __shfl_sync(0xffffffffu, is_t0 ? lo_b.y : lo_a.y, next_t);
    transpose4x4_quad(qa0, qa1, qa2, qa3, t);

    uint32_t qb0 = hi_a.z, qb1 = hi_a.w;
    uint32_t qb2 = __shfl_sync(0xffffffffu, is_t0 ? hi_b.x : hi_a.x, next_t);
    uint32_t qb3 = __shfl_sync(0xffffffffu, is_t0 ? hi_b.y : hi_a.y, next_t);
    transpose4x4_quad(qb0, qb1, qb2, qb3, t);

    float sb0 = 0.0f, sb1 = 0.0f, sb2 = 0.0f, sb3 = 0.0f;
    mma_sub1(qa0, qb0, h0_lo_x, h0_lo_y, h0_hi_x, h0_hi_y, 0u, ib_tile_base + 0u, lane, t, smem_b, smem_d, sb0, sb1, sb2, sb3);
    mma_sub1(qa1, qb1, h0_lo_x, h0_lo_y, h0_hi_x, h0_hi_y, 1u, ib_tile_base + 1u, lane, t, smem_b, smem_d, sb0, sb1, sb2, sb3);
    mma_sub1(qa2, qb2, h0_lo_x, h0_lo_y, h0_hi_x, h0_hi_y, 2u, ib_tile_base + 2u, lane, t, smem_b, smem_d, sb0, sb1, sb2, sb3);
    mma_sub1(qa3, qb3, h0_lo_x, h0_lo_y, h0_hi_x, h0_hi_y, 3u, ib_tile_base + 3u, lane, t, smem_b, smem_d, sb0, sb1, sb2, sb3);

    // 广播 hdr1 (位于 u[8].zw, t==0 持有)
    const uint32_t h1_lo_x = __shfl_sync(0xffffffffu, lo_8.z, g_base);
    const uint32_t h1_lo_y = __shfl_sync(0xffffffffu, lo_8.w, g_base);
    const uint32_t h1_hi_x = __shfl_sync(0xffffffffu, hi_8.z, g_base);
    const uint32_t h1_hi_y = __shfl_sync(0xffffffffu, hi_8.w, g_base);

    // blk0 ib=4..7 左移 2 字
    qa0 = lo_b.z; qa1 = lo_b.w;
    qa2 = __shfl_sync(0xffffffffu, is_t0 ? lo_8.x : lo_b.x, next_t);
    qa3 = __shfl_sync(0xffffffffu, is_t0 ? lo_8.y : lo_b.y, next_t);
    qb0 = hi_b.z; qb1 = hi_b.w;
    qb2 = __shfl_sync(0xffffffffu, is_t0 ? hi_8.x : hi_b.x, next_t);
    qb3 = __shfl_sync(0xffffffffu, is_t0 ? hi_8.y : hi_b.y, next_t);

    // 预取 blk1 前半 (u[9..12], qs1[0..63], 严格 16B 对齐)
    uint4 lo_c = ld_stream_u4(p_lo + 9u + t, policy);
    uint4 hi_c = ld_stream_u4(p_hi + 9u + t, policy);

    transpose4x4_quad(qa0, qa1, qa2, qa3, t);
    transpose4x4_quad(qb0, qb1, qb2, qb3, t);

    mma_sub1(qa0, qb0, h0_lo_x, h0_lo_y, h0_hi_x, h0_hi_y, 4u, ib_tile_base + 4u, lane, t, smem_b, smem_d, sb0, sb1, sb2, sb3);
    mma_sub1(qa1, qb1, h0_lo_x, h0_lo_y, h0_hi_x, h0_hi_y, 5u, ib_tile_base + 5u, lane, t, smem_b, smem_d, sb0, sb1, sb2, sb3);
    mma_sub1(qa2, qb2, h0_lo_x, h0_lo_y, h0_hi_x, h0_hi_y, 6u, ib_tile_base + 6u, lane, t, smem_b, smem_d, sb0, sb1, sb2, sb3);
    mma_sub1(qa3, qb3, h0_lo_x, h0_lo_y, h0_hi_x, h0_hi_y, 7u, ib_tile_base + 7u, lane, t, smem_b, smem_d, sb0, sb1, sb2, sb3);

    const float d0_lo = unpack_d(h0_lo_x);
    const float d0_hi = unpack_d(h0_hi_x);
    f0 = fmaf(d0_lo, sb0, f0);
    f1 = fmaf(d0_lo, sb1, f1);
    f2 = fmaf(d0_hi, sb2, f2);
    f3 = fmaf(d0_hi, sb3, f3);

    // 预取 blk1 后半 (u[13..16], qs1[64..127], 严格 16B 对齐)
    uint4 lo_d = ld_stream_u4(p_lo + 13u + t, policy);
    uint4 hi_d = ld_stream_u4(p_hi + 13u + t, policy);

    // blk1 ib=0..3 (零移位, 直接 4x4 转置)
    transpose4x4_quad(lo_c.x, lo_c.y, lo_c.z, lo_c.w, t);
    transpose4x4_quad(hi_c.x, hi_c.y, hi_c.z, hi_c.w, t);

    sb0 = 0.0f; sb1 = 0.0f; sb2 = 0.0f; sb3 = 0.0f;
    mma_sub1(lo_c.x, hi_c.x, h1_lo_x, h1_lo_y, h1_hi_x, h1_hi_y, 0u, ib_tile_base +  8u, lane, t, smem_b, smem_d, sb0, sb1, sb2, sb3);
    mma_sub1(lo_c.y, hi_c.y, h1_lo_x, h1_lo_y, h1_hi_x, h1_hi_y, 1u, ib_tile_base +  9u, lane, t, smem_b, smem_d, sb0, sb1, sb2, sb3);
    mma_sub1(lo_c.z, hi_c.z, h1_lo_x, h1_lo_y, h1_hi_x, h1_hi_y, 2u, ib_tile_base + 10u, lane, t, smem_b, smem_d, sb0, sb1, sb2, sb3);
    mma_sub1(lo_c.w, hi_c.w, h1_lo_x, h1_lo_y, h1_hi_x, h1_hi_y, 3u, ib_tile_base + 11u, lane, t, smem_b, smem_d, sb0, sb1, sb2, sb3);

    // blk1 ib=4..7
    transpose4x4_quad(lo_d.x, lo_d.y, lo_d.z, lo_d.w, t);
    transpose4x4_quad(hi_d.x, hi_d.y, hi_d.z, hi_d.w, t);

    mma_sub1(lo_d.x, hi_d.x, h1_lo_x, h1_lo_y, h1_hi_x, h1_hi_y, 4u, ib_tile_base + 12u, lane, t, smem_b, smem_d, sb0, sb1, sb2, sb3);
    mma_sub1(lo_d.y, hi_d.y, h1_lo_x, h1_lo_y, h1_hi_x, h1_hi_y, 5u, ib_tile_base + 13u, lane, t, smem_b, smem_d, sb0, sb1, sb2, sb3);
    mma_sub1(lo_d.z, hi_d.z, h1_lo_x, h1_lo_y, h1_hi_x, h1_hi_y, 6u, ib_tile_base + 14u, lane, t, smem_b, smem_d, sb0, sb1, sb2, sb3);
    mma_sub1(lo_d.w, hi_d.w, h1_lo_x, h1_lo_y, h1_hi_x, h1_hi_y, 7u, ib_tile_base + 15u, lane, t, smem_b, smem_d, sb0, sb1, sb2, sb3);

    const float d1_lo = unpack_d(h1_lo_x);
    const float d1_hi = unpack_d(h1_hi_x);
    f0 = fmaf(d1_lo, sb0, f0);
    f1 = fmaf(d1_lo, sb1, f1);
    f2 = fmaf(d1_hi, sb2, f2);
    f3 = fmaf(d1_hi, sb3, f3);
}

// ----------------------------------------------------------------------------
// 归约、SwiGLU 与 Q8_1 量化 (严格填写 ds.y = sum, 免疫 --use_fast_math)
// ----------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum_down(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_sum_xor(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max_xor(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float silu_mul(float g, float u) {
    // 防止极端负值在 --use_fast_math 下产生 (-inf)*0 = NaN
    const float s = (g < -88.0f) ? 0.0f : __fdiv_rn(g, 1.0f + expf(-g));
    return s * u;
}

// 与生产 q8_1 块契约一致 (#606 / strata-quant q8_1_finite)：scale 或 sum 越过最大有限 half
// (65504) 时钳到该值，而不是存成 inf。下游点积读到 inf * 0 会得到 NaN，残差里的 NaN 会让
// 解码塌缩成同一个 token 反复输出；钳位后该块给出近似乘积而不是 NaN。
__device__ __forceinline__ float q8_1_finite_clamp(float v) {
    return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}

__device__ __forceinline__ void quant_write_q8_1(
    float h_val, int lane, block_q8_1* __restrict__ out_blk) {
    const float amax  = warp_max_xor(fabsf(h_val));
    const float sum   = warp_sum_xor(h_val);
    const float d     = q8_1_finite_clamp(__fdiv_rn(amax, 127.0f));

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

// ----------------------------------------------------------------------------
// block_q8_1 预置换载入 (仅用 4B 对齐 uint32_t，避免 odd 块 8B/16B 非对齐故障)
// ----------------------------------------------------------------------------
__device__ __forceinline__ void load_q8_1_dp4a(
    const block_q8_1* __restrict__ src, uint4& u0, uint4& u1, float& xd) {
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(src->qs);
    const uint32_t l0 = q32[0], l1 = q32[1], l2 = q32[2], l3 = q32[3];
    const uint32_t h0 = q32[4], h1 = q32[5], h2 = q32[6], h3 = q32[7];
    u0 = make_uint4(
        __byte_perm(l0, h0, 0x5140u), __byte_perm(l0, h0, 0x7362u),
        __byte_perm(l1, h1, 0x5140u), __byte_perm(l1, h1, 0x7362u));
    u1 = make_uint4(
        __byte_perm(l2, h2, 0x5140u), __byte_perm(l2, h2, 0x7362u),
        __byte_perm(l3, h3, 0x5140u), __byte_perm(l3, h3, 0x7362u));
    xd = __half2float(__low2half(src->ds));
}

__device__ __forceinline__ void stage_q8_1_mma(
    const block_q8_1* __restrict__ src,
    uint2* __restrict__ smem_b_ib,
    float* __restrict__ smem_d_ib,
    int tok, uint32_t ib_tile) {
    const uint32_t swz = ((ib_tile & 7u) << 2) | ((ib_tile >> 3) & 3u);
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(src->qs);
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t lo = q32[t];
        const uint32_t hi = q32[t + 4];
        const uint32_t idx = ((static_cast<uint32_t>(tok) << 2) | static_cast<uint32_t>(t)) ^ swz;
        smem_b_ib[idx] = make_uint2(
            __byte_perm(lo, hi, 0x5140u),
            __byte_perm(lo, hi, 0x7362u));
    }
    smem_d_ib[tok] = __half2float(__low2half(src->ds));
}

__device__ __forceinline__ void zero_q8_1_mma(
    uint2* __restrict__ smem_b_ib,
    float* __restrict__ smem_d_ib,
    int tok, uint32_t ib_tile) {
    const uint32_t swz = ((ib_tile & 7u) << 2) | ((ib_tile >> 3) & 3u);
    const uint2 z = make_uint2(0u, 0u);
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t idx = ((static_cast<uint32_t>(tok) << 2) | static_cast<uint32_t>(t)) ^ swz;
        smem_b_ib[idx] = z;
    }
    smem_d_ib[tok] = 0.0f;
}

// ----------------------------------------------------------------------------
// DP4A 未合并单行累加 (M 为编译期常量，全标量寄存器、0 stack/STL/LDL)
// ----------------------------------------------------------------------------
template <int M>
__device__ __forceinline__ void dp4a_accum_1row(
    uint2 q, uint2 hdr, uint32_t ib_in_blk,
    const uint4 (&xv)[M], const float (&xd)[M],
    float (&acc)[M]) {
    const int32_t ls = unpack_ls_m32(hdr.x, hdr.y, ib_in_blk);
    const float d_f  = unpack_d(hdr.x);

    int32_t dp[M], dn[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) { dp[t] = 0; dn[t] = 0; }

    {
        uint32_t a0, a1, b0, b1;
        decode_split_4x2(q.x, a0, a1, b0, b1);
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            dp[t] = __dp4a(static_cast<int32_t>(b0), static_cast<int32_t>(xv[t].x), dp[t]);
            dn[t] = __dp4a(static_cast<int32_t>(a0), static_cast<int32_t>(xv[t].x), dn[t]);
            dp[t] = __dp4a(static_cast<int32_t>(b1), static_cast<int32_t>(xv[t].y), dp[t]);
            dn[t] = __dp4a(static_cast<int32_t>(a1), static_cast<int32_t>(xv[t].y), dn[t]);
        }
    }
    {
        uint32_t a0, a1, b0, b1;
        decode_split_4x2(q.y, a0, a1, b0, b1);
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            dp[t] = __dp4a(static_cast<int32_t>(b0), static_cast<int32_t>(xv[t].z), dp[t]);
            dn[t] = __dp4a(static_cast<int32_t>(a0), static_cast<int32_t>(xv[t].z), dn[t]);
            dp[t] = __dp4a(static_cast<int32_t>(b1), static_cast<int32_t>(xv[t].w), dp[t]);
            dn[t] = __dp4a(static_cast<int32_t>(a1), static_cast<int32_t>(xv[t].w), dn[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        acc[t] = fmaf(static_cast<float>((dp[t] - dn[t]) * ls), d_f * xd[t], acc[t]);
    }
}

// ----------------------------------------------------------------------------
// 共享内存布局 (严格 16B 对齐，复用联合体避免多余 SMEM 占用)
// ----------------------------------------------------------------------------
struct __align__(16) GuSmem {
    union {
        uint2 mma[32][32];          // 8,192 B (XOR swizzled)
        uint4 dp4a[4][64][2];       // 8,192 B (full K=2048 for m<=4)
        float partial[2][2][8][32]; // 4,096 B ([is_up][k_half][tok][row])
    } b;
    // RED-TEAM FIX: h_dp4a moved OUT of the ::b union into a dedicated member.
    // While it lived inside the union, the r_pair==0 write to the h_dp4a rows
    // clobbered the still-live staged-X dp4a rows (union aliasing), corrupting
    // the r_pair==1 iteration.  Independent storage removes the race.
    float h_dp4a[4][32];            //   512 B ([tok][row])
    union {
        float mma[32][8];           // 1,024 B
        float dp4a[4][64];          // 1,024 B
    } d;
    int32_t tok_id[8];              //    32 B
};
static_assert(sizeof(GuSmem) == 9760, "GuSmem size mismatch");

struct __align__(16) DownSmem {
    union {
        uint2 mma[16][32];          // 4,096 B (XOR swizzled)
        uint4 dp4a[4][16][2];       // 2,048 B
        float out[4][8][16];        // 2,048 B ([warp][tok][row])
    } b;
    union {
        float mma[16][8];           //   512 B
        float dp4a[4][16];          //   256 B
    } d;
    int32_t dst[8];                 //    32 B
};
static_assert(sizeof(DownSmem) == 4640, "DownSmem size mismatch");

// ============================================================================
// GU 融合核体实现 (grid = (16, cap_groups), block = 256 / 8 warps)
// ============================================================================
template <int M>
__device__ __forceinline__ void gu_dp4a_body(
    const uint8_t* __restrict__ exp_base, size_t up_off,
    const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ X,
    block_q8_1* __restrict__ hq,
    int c0, int b, int tid, int warp_id, uint32_t lane, uint64_t policy,
    GuSmem& smem) {
    for (int idx = tid; idx < M * Q8_PER_GU; idx += 256) {
        const int tok = idx >> 6;
        const int ib  = idx & 63;
        const int x_tok = ent_tok[c0 + tok];
        uint4 u0, u1;
        float xd;
        load_q8_1_dp4a(X + static_cast<size_t>(x_tok) * Q8_PER_GU + ib, u0, u1, xd);
        smem.b.dp4a[tok][ib][0] = u0;
        smem.b.dp4a[tok][ib][1] = u1;
        smem.d.dp4a[tok][ib]    = xd;
    }
    __syncthreads();

    const uint32_t blk_in_pair = lane >> 4;
    const uint32_t in_blk      = lane & 15u;
    const uint32_t hdr_off     = blk_in_pair * 136u;
    const uint32_t qs_off      = hdr_off + 8u + in_blk * 8u;
    const uint32_t ib_in_blk   = (lane >> 1) & 7u;
    const uint32_t half        = lane & 1u;
    const int      r_warp      = b * 32 + warp_id * 4;

    #pragma unroll
    for (int r_pair = 0; r_pair < 2; ++r_pair) {
        const int r0 = r_warp + r_pair * 2;
        const uint8_t* wg0 = exp_base + static_cast<size_t>(r0) * GU_STRIDE;
        const uint8_t* wg1 = wg0 + GU_STRIDE;
        const uint8_t* wu0 = exp_base + up_off + static_cast<size_t>(r0) * GU_STRIDE;
        const uint8_t* wu1 = wu0 + GU_STRIDE;

        float ag0[M], ag1[M], au0[M], au1[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            ag0[t] = 0.0f; ag1[t] = 0.0f; au0[t] = 0.0f; au1[t] = 0.0f;
        }

        #pragma unroll
        for (int p = 0; p < GU_PAIRS; ++p) {
            const size_t p_off = static_cast<size_t>(p) * PAIR_BYTES;
            // 4 行同时发射 (1,088 B/warp 在途)
            const uint2 qg0 = ld_stream_u2(wg0 + p_off + qs_off, policy);
            const uint2 qg1 = ld_stream_u2(wg1 + p_off + qs_off, policy);
            const uint2 qu0 = ld_stream_u2(wu0 + p_off + qs_off, policy);
            const uint2 qu1 = ld_stream_u2(wu1 + p_off + qs_off, policy);

            uint2 hg0 = make_uint2(0, 0), hg1 = make_uint2(0, 0);
            uint2 hu0 = make_uint2(0, 0), hu1 = make_uint2(0, 0);
            if (in_blk == 0u) {
                hg0 = ld_stream_u2(wg0 + p_off + hdr_off, policy);
                hg1 = ld_stream_u2(wg1 + p_off + hdr_off, policy);
                hu0 = ld_stream_u2(wu0 + p_off + hdr_off, policy);
                hu1 = ld_stream_u2(wu1 + p_off + hdr_off, policy);
            }

            const uint32_t ib_global = static_cast<uint32_t>(p) * 16u + (lane >> 1);
            uint4 xv[M];
            float xd[M];
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                xv[t] = smem.b.dp4a[t][ib_global][half];
                xd[t] = smem.d.dp4a[t][ib_global];
            }

            const int src_lane = static_cast<int>(lane & 16u);
            hg0.x = __shfl_sync(0xffffffffu, hg0.x, src_lane);
            hg0.y = __shfl_sync(0xffffffffu, hg0.y, src_lane);
            hg1.x = __shfl_sync(0xffffffffu, hg1.x, src_lane);
            hg1.y = __shfl_sync(0xffffffffu, hg1.y, src_lane);
            hu0.x = __shfl_sync(0xffffffffu, hu0.x, src_lane);
            hu0.y = __shfl_sync(0xffffffffu, hu0.y, src_lane);
            hu1.x = __shfl_sync(0xffffffffu, hu1.x, src_lane);
            hu1.y = __shfl_sync(0xffffffffu, hu1.y, src_lane);

            dp4a_accum_1row<M>(qg0, hg0, ib_in_blk, xv, xd, ag0);
            dp4a_accum_1row<M>(qg1, hg1, ib_in_blk, xv, xd, ag1);
            dp4a_accum_1row<M>(qu0, hu0, ib_in_blk, xv, xd, au0);
            dp4a_accum_1row<M>(qu1, hu1, ib_in_blk, xv, xd, au1);
        }

        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const float g0 = warp_sum_down(ag0[t]);
            const float g1 = warp_sum_down(ag1[t]);
            const float u0 = warp_sum_down(au0[t]);
            const float u1 = warp_sum_down(au1[t]);
            if (lane == 0u) {
                smem.h_dp4a[t][warp_id * 4 + r_pair * 2 + 0] = silu_mul(g0, u0);
                smem.h_dp4a[t][warp_id * 4 + r_pair * 2 + 1] = silu_mul(g1, u1);
            }
        }
    }

    __syncthreads();
    if (warp_id < M) {
        const float h_val = smem.h_dp4a[warp_id][lane];
        quant_write_q8_1(h_val, static_cast<int>(lane),
                         hq + static_cast<size_t>(c0 + warp_id) * Q8_PER_DN + b);
    }
}

__device__ __forceinline__ void gu_mma_body(
    const uint8_t* __restrict__ exp_base, size_t up_off,
    const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ X,
    block_q8_1* __restrict__ hq,
    int c0, int m, int b, int tid, int warp_id, uint32_t lane, uint64_t policy,
    GuSmem& smem) {
    const int is_up       = warp_id >> 2;          // 0=gate, 1=up
    const int row_hi_half = (warp_id >> 1) & 1;    // 0=rows 0..15, 1=rows 16..31
    const int k_half      = warp_id & 1;           // split-K = 2
    const uint32_t g      = lane >> 2;             // 0..7
    const uint32_t t      = lane & 3u;             // 0..3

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
                &smem.b.mma[st_ib][0], &smem.d.mma[st_ib][0], st_tok, st_ib);
        } else {
            zero_q8_1_mma(&smem.b.mma[st_ib][0], &smem.d.mma[st_ib][0], st_tok, st_ib);
        }
        __syncthreads();

        const size_t pair_off = static_cast<size_t>(pass * 2 + k_half) * PAIR_BYTES;
        mma_pair_272b(
            row_lo_base + pair_off, row_hi_base + pair_off,
            ib_tile_base, lane, t, policy,
            &smem.b.mma[0][0], &smem.d.mma[0][0],
            f0, f1, f2, f3);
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
// Down 核体实现 (grid = (32, cap_groups), block = 128 / 4 warps)
// ============================================================================
template <int M>
__device__ __forceinline__ void down_dp4a_body(
    const uint8_t* __restrict__ w_down,
    const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq,
    float* __restrict__ out,
    int c0, int r_cta, int tid, int warp_id, uint32_t lane, uint64_t policy,
    DownSmem& smem) {
    if (tid < M * Q8_PER_DN) {
        const int tok = tid >> 4;
        const int ib  = tid & 15;
        uint4 u0, u1;
        float xd;
        load_q8_1_dp4a(hq + static_cast<size_t>(c0 + tok) * Q8_PER_DN + ib, u0, u1, xd);
        smem.b.dp4a[tok][ib][0] = u0;
        smem.b.dp4a[tok][ib][1] = u1;
        smem.d.dp4a[tok][ib]    = xd;
    }
    int dst[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) dst[t] = ent_dst[c0 + t];
    __syncthreads();

    const uint32_t blk_in_pair = lane >> 4;
    const uint32_t in_blk      = lane & 15u;
    const uint32_t hdr_off     = blk_in_pair * 136u;
    const uint32_t qs_off      = hdr_off + 8u + in_blk * 8u;
    const uint32_t ib_global   = lane >> 1;
    const uint32_t ib_in_blk   = ib_global & 7u;
    const uint32_t half        = lane & 1u;
    const int      src_lane    = static_cast<int>(lane & 16u);
    const int      r_warp      = r_cta + warp_id * 16;

    uint4 xv[M];
    float xd[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        xv[t] = smem.b.dp4a[t][ib_global][half];
        xd[t] = smem.d.dp4a[t][ib_global];
    }

    #pragma unroll
    for (int batch = 0; batch < 4; ++batch) {
        const int r0 = r_warp + batch * 4;
        const uint8_t* p0 = w_down + static_cast<size_t>(r0) * DN_STRIDE;
        const uint8_t* p1 = p0 + DN_STRIDE;
        const uint8_t* p2 = p1 + DN_STRIDE;
        const uint8_t* p3 = p2 + DN_STRIDE;

        const uint2 q0 = ld_stream_u2(p0 + qs_off, policy);
        const uint2 q1 = ld_stream_u2(p1 + qs_off, policy);
        const uint2 q2 = ld_stream_u2(p2 + qs_off, policy);
        const uint2 q3 = ld_stream_u2(p3 + qs_off, policy);

        uint2 h0 = make_uint2(0, 0), h1 = make_uint2(0, 0);
        uint2 h2 = make_uint2(0, 0), h3 = make_uint2(0, 0);
        if (in_blk == 0u) {
            h0 = ld_stream_u2(p0 + hdr_off, policy);
            h1 = ld_stream_u2(p1 + hdr_off, policy);
            h2 = ld_stream_u2(p2 + hdr_off, policy);
            h3 = ld_stream_u2(p3 + hdr_off, policy);
        }
        h0.x = __shfl_sync(0xffffffffu, h0.x, src_lane);
        h0.y = __shfl_sync(0xffffffffu, h0.y, src_lane);
        h1.x = __shfl_sync(0xffffffffu, h1.x, src_lane);
        h1.y = __shfl_sync(0xffffffffu, h1.y, src_lane);
        h2.x = __shfl_sync(0xffffffffu, h2.x, src_lane);
        h2.y = __shfl_sync(0xffffffffu, h2.y, src_lane);
        h3.x = __shfl_sync(0xffffffffu, h3.x, src_lane);
        h3.y = __shfl_sync(0xffffffffu, h3.y, src_lane);

        float a0[M], a1[M], a2[M], a3[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            a0[t] = 0.0f; a1[t] = 0.0f; a2[t] = 0.0f; a3[t] = 0.0f;
        }
        dp4a_accum_1row<M>(q0, h0, ib_in_blk, xv, xd, a0);
        dp4a_accum_1row<M>(q1, h1, ib_in_blk, xv, xd, a1);
        dp4a_accum_1row<M>(q2, h2, ib_in_blk, xv, xd, a2);
        dp4a_accum_1row<M>(q3, h3, ib_in_blk, xv, xd, a3);

        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const float y0 = warp_sum_down(a0[t]);
            const float y1 = warp_sum_down(a1[t]);
            const float y2 = warp_sum_down(a2[t]);
            const float y3 = warp_sum_down(a3[t]);
            if (lane == 0u) {
                stcs_f4(out + static_cast<size_t>(dst[t]) * N_EMBD + r0,
                        make_float4(y0, y1, y2, y3));
            }
        }
    }
}

__device__ __forceinline__ void down_mma_body(
    const uint8_t* __restrict__ w_down,
    const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq,
    float* __restrict__ out,
    int c0, int m, int r_cta, int tid, int warp_id, uint32_t lane, uint64_t policy,
    DownSmem& smem) {
    const int st_tok = tid >> 4;
    const uint32_t st_ib = static_cast<uint32_t>(tid & 15);
    if (st_tok < m) {
        stage_q8_1_mma(
            hq + static_cast<size_t>(c0 + st_tok) * Q8_PER_DN + static_cast<int>(st_ib),
            &smem.b.mma[st_ib][0], &smem.d.mma[st_ib][0], st_tok, st_ib);
    } else {
        zero_q8_1_mma(&smem.b.mma[st_ib][0], &smem.d.mma[st_ib][0], st_tok, st_ib);
    }
    if (tid < m) smem.dst[tid] = ent_dst[c0 + tid];
    __syncthreads();

    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint8_t* row_lo = w_down + static_cast<size_t>(r_cta + warp_id * 16 + static_cast<int>(g)) * DN_STRIDE;
    const uint8_t* row_hi = row_lo + 8u * DN_STRIDE;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    mma_pair_272b(row_lo, row_hi, 0u, lane, t, policy,
                  &smem.b.mma[0][0], &smem.d.mma[0][0],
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

} // namespace iq4xs_sm86_detail

// ============================================================================
// __global__ 核入口
// ============================================================================
__global__ __launch_bounds__(256, 3)
void iq4_xs_gu_fused_sm86_kernel(
    const uint64_t* __restrict__ grp_ptr,
    const int32_t*  __restrict__ grp_start,
    const int32_t*  __restrict__ d_n_groups,
    const int32_t*  __restrict__ ent_tok,
    const block_q8_1* __restrict__ X,
    block_q8_1* __restrict__ hq,
    size_t up_off) {
    using namespace iq4xs_sm86_detail;
    const int g = static_cast<int>(blockIdx.y);
    const int n_total = *d_n_groups;
    if (g >= n_total) return;
    const int c0 = grp_start[g];
    const int c1 = grp_start[g + 1];
    const int m  = c1 - c0;
    if (m <= 0) return;

    __shared__ GuSmem smem;
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const int b       = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const uint64_t policy = evict_first_policy();

    if (m == 1) {
        gu_dp4a_body<1>(exp_base, up_off, ent_tok, X, hq, c0, b, tid, warp_id, lane, policy, smem);
#if IQ4XS_MMA_MIN_M > 2
    } else if (m == 2) {
        gu_dp4a_body<2>(exp_base, up_off, ent_tok, X, hq, c0, b, tid, warp_id, lane, policy, smem);
#endif
#if IQ4XS_MMA_MIN_M > 3
    } else if (m == 3) {
        gu_dp4a_body<3>(exp_base, up_off, ent_tok, X, hq, c0, b, tid, warp_id, lane, policy, smem);
#endif
#if IQ4XS_MMA_MIN_M > 4
    } else if (m == 4) {
        gu_dp4a_body<4>(exp_base, up_off, ent_tok, X, hq, c0, b, tid, warp_id, lane, policy, smem);
#endif
    } else {
        gu_mma_body(exp_base, up_off, ent_tok, X, hq, c0, m, b, tid, warp_id, lane, policy, smem);
    }
}

__global__ __launch_bounds__(128, 6)
void iq4_xs_down_sm86_kernel(
    const uint64_t* __restrict__ grp_ptr,
    const int32_t*  __restrict__ grp_start,
    const int32_t*  __restrict__ d_n_groups,
    const int32_t*  __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq,
    float* __restrict__ out,
    size_t down_off) {
    using namespace iq4xs_sm86_detail;
    const int g = static_cast<int>(blockIdx.y);
    const int n_total = *d_n_groups;
    if (g >= n_total) return;
    const int c0 = grp_start[g];
    const int c1 = grp_start[g + 1];
    const int m  = c1 - c0;
    if (m <= 0) return;

    __shared__ DownSmem smem;
    const uint8_t* w_down = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;
    const int r_cta   = static_cast<int>(blockIdx.x) * 64;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const uint64_t policy = evict_first_policy();

    if (m == 1) {
        down_dp4a_body<1>(w_down, ent_dst, hq, out, c0, r_cta, tid, warp_id, lane, policy, smem);
#if IQ4XS_MMA_MIN_M > 2
    } else if (m == 2) {
        down_dp4a_body<2>(w_down, ent_dst, hq, out, c0, r_cta, tid, warp_id, lane, policy, smem);
#endif
#if IQ4XS_MMA_MIN_M > 3
    } else if (m == 3) {
        down_dp4a_body<3>(w_down, ent_dst, hq, out, c0, r_cta, tid, warp_id, lane, policy, smem);
#endif
#if IQ4XS_MMA_MIN_M > 4
    } else if (m == 4) {
        down_dp4a_body<4>(w_down, ent_dst, hq, out, c0, r_cta, tid, warp_id, lane, policy, smem);
#endif
    } else {
        down_mma_body(w_down, ent_dst, hq, out, c0, m, r_cta, tid, warp_id, lane, policy, smem);
    }
}

// ============================================================================
// 公共宿主接口 (热路径零 cudaFuncSetAttribute / 零 cudaMalloc / CUDA Graph 安全)
// ============================================================================

// ============================================================================
// Wave 2 GU v2 (Issue #19): single-path signed INT8 LUT (8x prmt.b32),
// zero X SMEM staging, 1024 B SMEM total (MaxL1 carveout = 100 KiB L1),
// block=512 (16 warps -> 32 warps/SM even on T=1!), __ldcs streaming,
// paired gate+up M=1 fast path, scalar M=2 / M=3..4 single-pass,
// 2x4 L1-reused M=5..8.  Exact parity with native_gu_fused_kernel<23>
// including q8_1_finite (#606) clamping.
// ============================================================================
__device__ __forceinline__ int2 v2_lut_iq4nl_8(uint32_t q4) {
    const uint32_t low_high = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t l0 = __byte_perm(0xBFAD9881u, 0xF6EADDCFu, q4);
    const uint32_t h0 = __byte_perm(0x26190D01u, 0x71594535u, q4);
    const uint32_t t0 = __byte_perm(l0, h0, low_high);
    const uint32_t q4h = q4 >> 16;
    const uint32_t l1 = __byte_perm(0xBFAD9881u, 0xF6EADDCFu, q4h);
    const uint32_t h1 = __byte_perm(0x26190D01u, 0x71594535u, q4h);
    const uint32_t t1 = __byte_perm(l1, h1, low_high >> 16);
    return make_int2(static_cast<int>(__byte_perm(t0, t1, 0x6420u)),
                     static_cast<int>(__byte_perm(t0, t1, 0x7531u)));
}

__device__ __forceinline__ int v2_dp4a(int a, int b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ uint2 v2_ld_cs_u2(const void* ptr) {
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 v2_ld_cs_u4(const void* ptr) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(ptr);
    const uint2 a = v2_ld_cs_u2(p);
    const uint2 b = v2_ld_cs_u2(p + 8);
    return make_uint4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float v2_silu_mul(float g, float u) {
    return __fmul_rn(g / (1.0f + __expf(-g)), u);
}

__device__ __forceinline__ float v2_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float v2_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float v2_unpack_scale(uint32_t hx, uint32_t hy, int sb) {
    const float dw = __half2float(__ushort_as_half(static_cast<uint16_t>(hx & 0xffffu)));
    const uint32_t sh_bits = hx >> 16;
    const uint32_t sl_byte = (hy >> ((sb >> 1) * 8)) & 0xffu;
    const int ls = static_cast<int>(((sl_byte >> ((sb & 1) * 4)) & 0x0fu) |
                                    (((sh_bits >> (sb * 2)) & 0x03u) << 4)) - 32;
    return dw * static_cast<float>(ls);
}

__device__ __forceinline__ void v2_dot_m1_paired(
    const uint8_t* __restrict__ wg_row,
    const uint8_t* __restrict__ wu_row,
    const block_q8_1* __restrict__ Xt,
    int lane, float& ag, float& au) {
    const int blk0 = lane >> 3;
    const int sb   = lane & 7;
    const int src_lane = lane & ~7;
    ag = 0.0f; au = 0.0f;
    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const int kb = blk0 + pass * 4;
        const int q8_ib = kb * 8 + sb;
        const uint8_t* bg = wg_row + kb * 136;
        const uint8_t* bu = wu_row + kb * 136;
        const uint4 qg = v2_ld_cs_u4(bg + 8 + sb * 16);
        const uint4 qu = v2_ld_cs_u4(bu + 8 + sb * 16);
        const uint2 hg = (sb == 0) ? v2_ld_cs_u2(bg) : make_uint2(0u, 0u);
        const uint2 hu = (sb == 0) ? v2_ld_cs_u2(bu) : make_uint2(0u, 0u);
        const block_q8_1* xp = Xt + q8_ib;
        const int* xq = reinterpret_cast<const int*>(xp->qs);
        const float xd = __low2float(__ldg(&xp->ds));
        const int x0 = __ldg(xq+0), x1 = __ldg(xq+1), x2 = __ldg(xq+2), x3 = __ldg(xq+3);
        const int x4 = __ldg(xq+4), x5 = __ldg(xq+5), x6 = __ldg(xq+6), x7 = __ldg(xq+7);
        int sg = 0, su = 0;
        { int2 v = v2_lut_iq4nl_8(qg.x); sg = v2_dp4a(v.x, x0, sg); sg = v2_dp4a(v.y, x4, sg); }
        { int2 v = v2_lut_iq4nl_8(qg.y); sg = v2_dp4a(v.x, x1, sg); sg = v2_dp4a(v.y, x5, sg); }
        { int2 v = v2_lut_iq4nl_8(qg.z); sg = v2_dp4a(v.x, x2, sg); sg = v2_dp4a(v.y, x6, sg); }
        { int2 v = v2_lut_iq4nl_8(qg.w); sg = v2_dp4a(v.x, x3, sg); sg = v2_dp4a(v.y, x7, sg); }
        { int2 v = v2_lut_iq4nl_8(qu.x); su = v2_dp4a(v.x, x0, su); su = v2_dp4a(v.y, x4, su); }
        { int2 v = v2_lut_iq4nl_8(qu.y); su = v2_dp4a(v.x, x1, su); su = v2_dp4a(v.y, x5, su); }
        { int2 v = v2_lut_iq4nl_8(qu.z); su = v2_dp4a(v.x, x2, su); su = v2_dp4a(v.y, x6, su); }
        { int2 v = v2_lut_iq4nl_8(qu.w); su = v2_dp4a(v.x, x3, su); su = v2_dp4a(v.y, x7, su); }
        const float wgs = v2_unpack_scale(__shfl_sync(0xffffffffu, hg.x, src_lane),
                                          __shfl_sync(0xffffffffu, hg.y, src_lane), sb);
        const float wus = v2_unpack_scale(__shfl_sync(0xffffffffu, hu.x, src_lane),
                                          __shfl_sync(0xffffffffu, hu.y, src_lane), sb);
        ag += (wgs * xd) * static_cast<float>(sg);
        au += (wus * xd) * static_cast<float>(su);
    }
}

__device__ __forceinline__ void v2_dot_m2_seq(
    const uint8_t* __restrict__ w_row,
    const block_q8_1* __restrict__ X0,
    const block_q8_1* __restrict__ X1,
    int lane, float& a0, float& a1) {
    const int blk0 = lane >> 3;
    const int sb   = lane & 7;
    const int src_lane = lane & ~7;
    a0 = 0.0f; a1 = 0.0f;
    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const int kb = blk0 + pass * 4;
        const int q8_ib = kb * 8 + sb;
        const uint8_t* bp = w_row + kb * 136;
        const uint4 q = v2_ld_cs_u4(bp + 8 + sb * 16);
        const uint2 hdr = (sb == 0) ? v2_ld_cs_u2(bp) : make_uint2(0u, 0u);
        const int* xq0 = reinterpret_cast<const int*>(X0[q8_ib].qs);
        const int* xq1 = reinterpret_cast<const int*>(X1[q8_ib].qs);
        int s0 = 0, s1 = 0;
        { int2 v = v2_lut_iq4nl_8(q.x); s0 = v2_dp4a(v.x, __ldg(xq0+0), s0); s0 = v2_dp4a(v.y, __ldg(xq0+4), s0);
                                        s1 = v2_dp4a(v.x, __ldg(xq1+0), s1); s1 = v2_dp4a(v.y, __ldg(xq1+4), s1); }
        { int2 v = v2_lut_iq4nl_8(q.y); s0 = v2_dp4a(v.x, __ldg(xq0+1), s0); s0 = v2_dp4a(v.y, __ldg(xq0+5), s0);
                                        s1 = v2_dp4a(v.x, __ldg(xq1+1), s1); s1 = v2_dp4a(v.y, __ldg(xq1+5), s1); }
        { int2 v = v2_lut_iq4nl_8(q.z); s0 = v2_dp4a(v.x, __ldg(xq0+2), s0); s0 = v2_dp4a(v.y, __ldg(xq0+6), s0);
                                        s1 = v2_dp4a(v.x, __ldg(xq1+2), s1); s1 = v2_dp4a(v.y, __ldg(xq1+6), s1); }
        { int2 v = v2_lut_iq4nl_8(q.w); s0 = v2_dp4a(v.x, __ldg(xq0+3), s0); s0 = v2_dp4a(v.y, __ldg(xq0+7), s0);
                                        s1 = v2_dp4a(v.x, __ldg(xq1+3), s1); s1 = v2_dp4a(v.y, __ldg(xq1+7), s1); }
        const float ws = v2_unpack_scale(__shfl_sync(0xffffffffu, hdr.x, src_lane),
                                         __shfl_sync(0xffffffffu, hdr.y, src_lane), sb);
        a0 += (ws * __low2float(__ldg(&X0[q8_ib].ds))) * static_cast<float>(s0);
        a1 += (ws * __low2float(__ldg(&X1[q8_ib].ds))) * static_cast<float>(s1);
    }
}

__device__ __forceinline__ void v2_dot_m4_seq(
    const uint8_t* __restrict__ w_row,
    const int32_t* __restrict__ ent_tok, int c0, int mm,
    const block_q8_1* __restrict__ X,
    int lane, float& a0, float& a1, float& a2, float& a3) {
    const int blk0 = lane >> 3;
    const int sb   = lane & 7;
    const int src_lane = lane & ~7;
    a0 = a1 = a2 = a3 = 0.0f;
    const block_q8_1* X0 = X + static_cast<size_t>(ent_tok[c0 + 0]) * iq4xs_sm86_detail::Q8_PER_GU;
    const block_q8_1* X1 = X + static_cast<size_t>(ent_tok[c0 + (mm > 1 ? 1 : 0)]) * iq4xs_sm86_detail::Q8_PER_GU;
    const block_q8_1* X2 = X + static_cast<size_t>(ent_tok[c0 + (mm > 2 ? 2 : 0)]) * iq4xs_sm86_detail::Q8_PER_GU;
    const block_q8_1* X3 = X + static_cast<size_t>(ent_tok[c0 + (mm > 3 ? 3 : 0)]) * iq4xs_sm86_detail::Q8_PER_GU;
    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const int kb = blk0 + pass * 4;
        const int q8_ib = kb * 8 + sb;
        const uint8_t* bp = w_row + kb * 136;
        const uint4 q = v2_ld_cs_u4(bp + 8 + sb * 16);
        const uint2 hdr = (sb == 0) ? v2_ld_cs_u2(bp) : make_uint2(0u, 0u);
        int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        const int* p0 = reinterpret_cast<const int*>(X0[q8_ib].qs);
        const int* p1 = reinterpret_cast<const int*>(X1[q8_ib].qs);
        const int* p2 = reinterpret_cast<const int*>(X2[q8_ib].qs);
        const int* p3 = reinterpret_cast<const int*>(X3[q8_ib].qs);
        #define V2_STEP(qw, j) { \
            const int2 v = v2_lut_iq4nl_8(qw); \
            s0 = v2_dp4a(v.x, __ldg(p0+(j)), s0); s0 = v2_dp4a(v.y, __ldg(p0+(j)+4), s0); \
            s1 = v2_dp4a(v.x, __ldg(p1+(j)), s1); s1 = v2_dp4a(v.y, __ldg(p1+(j)+4), s1); \
            s2 = v2_dp4a(v.x, __ldg(p2+(j)), s2); s2 = v2_dp4a(v.y, __ldg(p2+(j)+4), s2); \
            s3 = v2_dp4a(v.x, __ldg(p3+(j)), s3); s3 = v2_dp4a(v.y, __ldg(p3+(j)+4), s3); \
        }
        V2_STEP(q.x, 0); V2_STEP(q.y, 1); V2_STEP(q.z, 2); V2_STEP(q.w, 3);
        #undef V2_STEP
        const float ws = v2_unpack_scale(__shfl_sync(0xffffffffu, hdr.x, src_lane),
                                         __shfl_sync(0xffffffffu, hdr.y, src_lane), sb);
        a0 += (ws * __low2float(__ldg(&X0[q8_ib].ds))) * static_cast<float>(s0);
        a1 += (ws * __low2float(__ldg(&X1[q8_ib].ds))) * static_cast<float>(s1);
        a2 += (ws * __low2float(__ldg(&X2[q8_ib].ds))) * static_cast<float>(s2);
        a3 += (ws * __low2float(__ldg(&X3[q8_ib].ds))) * static_cast<float>(s3);
    }
}

__device__ __forceinline__ void v2_dot_m5to8_2x4(
    const uint8_t* __restrict__ w_row,
    const int32_t* __restrict__ ent_tok, int c0, int m,
    const block_q8_1* __restrict__ X,
    int lane, float s_out[8][32], int row, bool is_up) {
    for (int off = 0; off < m; off += 4) {
        const int mm = min(4, m - off);
        float a0, a1, a2, a3;
        v2_dot_m4_seq(w_row, ent_tok, c0 + off, mm, X, lane, a0, a1, a2, a3);
        float r0 = v2_warp_sum(a0), r1 = v2_warp_sum(a1), r2 = v2_warp_sum(a2), r3 = v2_warp_sum(a3);
        if (lane == 0) {
            if (!is_up) {
                s_out[off+0][row] = r0;
                if (mm > 1) s_out[off+1][row] = r1;
                if (mm > 2) s_out[off+2][row] = r2;
                if (mm > 3) s_out[off+3][row] = r3;
            } else {
                s_out[off+0][row] = v2_silu_mul(s_out[off+0][row], r0);
                if (mm > 1) s_out[off+1][row] = v2_silu_mul(s_out[off+1][row], r1);
                if (mm > 2) s_out[off+2][row] = v2_silu_mul(s_out[off+2][row], r2);
                if (mm > 3) s_out[off+3][row] = v2_silu_mul(s_out[off+3][row], r3);
            }
        }
    }
}

__global__ __launch_bounds__(512, 2)
void iq4xs_gu_v2_sm86_kernel(
    const uint64_t* __restrict__ grp_ptr,
    const int32_t*  __restrict__ grp_start,
    const int32_t*  __restrict__ d_n_groups,
    const int32_t*  __restrict__ ent_tok,
    const block_q8_1* __restrict__ X,
    block_q8_1* __restrict__ hq,
    size_t up_off) {
    const int g = static_cast<int>(blockIdx.y);
    if (g >= *d_n_groups) return;
    const int c0 = grp_start[g];
    const int m  = grp_start[g + 1] - c0;
    if (m <= 0 || m > 8) return;

    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_h[8][32];

    if (m == 1) {
        const block_q8_1* Xt = X + static_cast<size_t>(ent_tok[c0]) * iq4xs_sm86_detail::Q8_PER_GU;
        #pragma unroll 1
        for (int row = warp; row < 32; row += 16) {
            const uint8_t* wg = exp_base + static_cast<size_t>(b * 32 + row) * iq4xs_sm86_detail::GU_STRIDE;
            const uint8_t* wu = wg + up_off;
            float ag, au;
            v2_dot_m1_paired(wg, wu, Xt, lane, ag, au);
            const float gv = v2_warp_sum(ag);
            const float uv = v2_warp_sum(au);
            if (lane == 0) s_h[0][row] = v2_silu_mul(gv, uv);
        }
    } else if (m == 2) {
        const block_q8_1* X0 = X + static_cast<size_t>(ent_tok[c0 + 0]) * iq4xs_sm86_detail::Q8_PER_GU;
        const block_q8_1* X1 = X + static_cast<size_t>(ent_tok[c0 + 1]) * iq4xs_sm86_detail::Q8_PER_GU;
        #pragma unroll 1
        for (int row = warp; row < 32; row += 16) {
            const uint8_t* wg = exp_base + static_cast<size_t>(b * 32 + row) * iq4xs_sm86_detail::GU_STRIDE;
            const uint8_t* wu = wg + up_off;
            float g0, g1, u0, u1;
            v2_dot_m2_seq(wg, X0, X1, lane, g0, g1);
            v2_dot_m2_seq(wu, X0, X1, lane, u0, u1);
            const float rg0 = v2_warp_sum(g0), rg1 = v2_warp_sum(g1);
            const float ru0 = v2_warp_sum(u0), ru1 = v2_warp_sum(u1);
            if (lane == 0) {
                s_h[0][row] = v2_silu_mul(rg0, ru0);
                s_h[1][row] = v2_silu_mul(rg1, ru1);
            }
        }
    } else if (m <= 4) {
        #pragma unroll 1
        for (int row = warp; row < 32; row += 16) {
            const uint8_t* wg = exp_base + static_cast<size_t>(b * 32 + row) * iq4xs_sm86_detail::GU_STRIDE;
            const uint8_t* wu = wg + up_off;
            float a0, a1, a2, a3;
            v2_dot_m4_seq(wg, ent_tok, c0, m, X, lane, a0, a1, a2, a3);
            float g0=v2_warp_sum(a0), g1=v2_warp_sum(a1), g2=v2_warp_sum(a2), g3=v2_warp_sum(a3);
            if (lane == 0) {
                s_h[0][row]=g0; s_h[1][row]=g1; s_h[2][row]=g2; if (m>3) s_h[3][row]=g3;
            }
            v2_dot_m4_seq(wu, ent_tok, c0, m, X, lane, a0, a1, a2, a3);
            float u0=v2_warp_sum(a0), u1=v2_warp_sum(a1), u2=v2_warp_sum(a2), u3=v2_warp_sum(a3);
            if (lane == 0) {
                s_h[0][row]=v2_silu_mul(s_h[0][row],u0);
                s_h[1][row]=v2_silu_mul(s_h[1][row],u1);
                s_h[2][row]=v2_silu_mul(s_h[2][row],u2);
                if (m>3) s_h[3][row]=v2_silu_mul(s_h[3][row],u3);
            }
        }
    } else {
        #pragma unroll 1
        for (int row = warp; row < 32; row += 16) {
            const uint8_t* wg = exp_base + static_cast<size_t>(b * 32 + row) * iq4xs_sm86_detail::GU_STRIDE;
            const uint8_t* wu = wg + up_off;
            v2_dot_m5to8_2x4(wg, ent_tok, c0, m, X, lane, s_h, row, false);
            v2_dot_m5to8_2x4(wu, ent_tok, c0, m, X, lane, s_h, row, true);
        }
    }

    __syncthreads();
    for (int t = warp; t < m; t += 16) {
        const float xi = s_h[t][lane];
        const float amax = v2_warp_max(fabsf(xi));
        const float sum  = v2_warp_sum(xi);
        const float d = strata::kernels::q8_1_finite(amax / 127.0f);
        const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
        block_q8_1* dst = hq + static_cast<size_t>(c0 + t) * iq4xs_sm86_detail::Q8_PER_DN + b;
        dst->qs[lane] = q;
        if (lane == 0) dst->ds = strata::kernels::q8_1_ds(d, sum);
    }
}

inline cudaError_t init_iq4_xs_moe_sm86(int dev = -1) {
    int cur_dev = 0;
    cudaError_t err = cudaGetDevice(&cur_dev);
    if (err != cudaSuccess) return err;
    const int target = (dev < 0) ? cur_dev : dev;
    if (target != cur_dev) {
        err = cudaSetDevice(target);
        if (err != cudaSuccess) return err;
    }

    cudaError_t e1 = cudaFuncSetAttribute(
        iq4_xs_gu_fused_sm86_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        iq4xs_sm86_detail::CARVEOUT_PCT_64K);
    cudaError_t e2 = cudaFuncSetAttribute(
        iq4_xs_down_sm86_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        iq4xs_sm86_detail::CARVEOUT_PCT_64K);

    if (target != cur_dev) {
        cudaError_t er = cudaSetDevice(cur_dev);
        if (e1 == cudaSuccess && e2 == cudaSuccess && er != cudaSuccess) return er;
    }
    cudaError_t e3 = cudaFuncSetAttribute(
        iq4xs_gu_v2_sm86_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    return (e1 != cudaSuccess) ? e1 : (e2 != cudaSuccess) ? e2 : e3;
}

inline void launch_iq4_xs_gu_fused_sm86(
    const uint64_t* grp_ptr,
    const int32_t*  grp_start,
    const int32_t*  d_n_groups,
    int             cap_groups,
    const int32_t*  ent_tok,
    const block_q8_1* X,
    block_q8_1*     hq,
    size_t          up_off,
    cudaStream_t    stream = 0) {
    if (cap_groups <= 0) return;
    const dim3 grid(16u, static_cast<unsigned>(cap_groups), 1u);
    const dim3 block(256u, 1u, 1u);
    iq4_xs_gu_fused_sm86_kernel<<<grid, block, 0, stream>>>(
        grp_ptr, grp_start, d_n_groups, ent_tok, X, hq, up_off);
}

inline void launch_iq4xs_gu_v2_sm86(
    const uint64_t* grp_ptr,
    const int32_t*  grp_start,
    const int32_t*  d_n_groups,
    int             cap_groups,
    const int32_t*  ent_tok,
    const block_q8_1* X,
    block_q8_1*     hq,
    size_t          up_off,
    cudaStream_t    stream = 0) {
    if (cap_groups <= 0) return;
    const dim3 grid(16u, static_cast<unsigned>(cap_groups), 1u);
    const dim3 block(512u, 1u, 1u);
    iq4xs_gu_v2_sm86_kernel<<<grid, block, 0, stream>>>(
        grp_ptr, grp_start, d_n_groups, ent_tok, X, hq, up_off);
}

inline void launch_iq4_xs_down_sm86(
    const uint64_t* grp_ptr,
    const int32_t*  grp_start,
    const int32_t*  d_n_groups,
    int             cap_groups,
    const int32_t*  ent_dst,
    const block_q8_1* hq,
    float*          out,
    size_t          down_off,
    cudaStream_t    stream = 0) {
    if (cap_groups <= 0) return;
    const dim3 grid(32u, static_cast<unsigned>(cap_groups), 1u);
    const dim3 block(128u, 1u, 1u);
    iq4_xs_down_sm86_kernel<<<grid, block, 0, stream>>>(
        grp_ptr, grp_start, d_n_groups, ent_dst, hq, out, down_off);
}

namespace strata {
namespace kernels {
namespace {

struct Iq4xsDeviceConfig {
    bool queried = false;
    int cc_major = 0;
    int cc_minor = 0;
};

Iq4xsDeviceConfig& get_iq4xs_device_config(int dev) {
    static Iq4xsDeviceConfig cfgs[16];
    static std::mutex mu;
    const int idx = (dev >= 0 && dev < 16) ? dev : 0;
    Iq4xsDeviceConfig& c = cfgs[idx];
    if (!c.queried) {
        std::lock_guard<std::mutex> lk(mu);
        if (!c.queried) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                c.cc_major = prop.major;
                c.cc_minor = prop.minor;
            }
            c.queried = true;
        }
    }
    return c;
}

bool iq4xs_env_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_IQ4XS_SM86_MOE");
        return v == nullptr || !(v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

bool iq4xs_gu_env_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_IQ4XS_SM86_GU");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

bool iq4xs_gu_v2_env_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_IQ4XS_SM86_GU_V2");
        return v == nullptr || !(v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

std::once_flag g_iq4xs_init_once;
std::once_flag g_iq4xs_log_gu_once;
std::once_flag g_iq4xs_log_gu_v2_once;
std::once_flag g_iq4xs_log_dn_once;
bool g_iq4xs_init_ok = false;
std::atomic<bool> g_iq4xs_ready{false};

inline bool iq4xs_common_guards(int64_t n_embd, int64_t n_ff, int had_block, bool gu_nib,
                                size_t tail_off, int64_t cap_groups, int64_t cap_entries,
                                int max_group_m) {
    if (!iq4_xs_tc_moe_enabled()) return false;
    if (n_embd != 2048 || n_ff != 512) return false;
    if (had_block != 0 || gu_nib || tail_off != 0) return false;
    if (cap_groups <= 0 || cap_groups > 64) return false;
    if (cap_entries <= 0 || cap_entries > 64) return false;
    if (max_group_m <= 0 || max_group_m > 8) return false;
    if (!g_iq4xs_ready.load(std::memory_order_acquire)) return false;
    return true;
}

}  // namespace

bool iq4_xs_tc_moe_enabled() {
    if (!iq4xs_env_on()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    const Iq4xsDeviceConfig& cfg = get_iq4xs_device_config(dev);
    return cfg.cc_major >= 8;
}

bool init_iq4_xs_tc_moe(int dev) {
    if (!iq4xs_env_on() && !iq4xs_gu_v2_env_on()) return false;  // kill-switch: zero CUDA side effects
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) return false;
    std::call_once(g_iq4xs_init_once, [dev]() {
        g_iq4xs_init_ok = (init_iq4_xs_moe_sm86(dev) == cudaSuccess);
    });
    const Iq4xsDeviceConfig& cfg = get_iq4xs_device_config(dev);
    const bool ready = g_iq4xs_init_ok && cfg.cc_major >= 8;
    g_iq4xs_ready.store(ready, std::memory_order_release);
    return ready;
}

bool try_launch_iq4_xs_gu_sm86(
    int gu_type, int64_t n_embd, int64_t n_ff, int had_block, bool gu_nib,
    size_t tail_off, size_t up_off,
    const unsigned long long* grp_ptr, const int32_t* grp_start,
    const int32_t* n_groups, const int32_t* ent_tok,
    int64_t cap_groups, int64_t cap_entries, int max_group_m,
    const void* x_q8_1, void* hq, cudaStream_t stream) {
    if (gu_type != static_cast<int>(strata::quant::Type::IQ4_XS)) return false;
    if ((up_off & 15u) != 0u) return false;
    if (!grp_ptr || !grp_start || !n_groups || !ent_tok || !x_q8_1 || !hq) return false;
    if (iq4xs_gu_v2_env_on()) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && get_iq4xs_device_config(dev).cc_major >= 8 &&
            g_iq4xs_ready.load(std::memory_order_acquire) &&
            n_embd == 2048 && n_ff == 512 && had_block == 0 && !gu_nib && tail_off == 0 &&
            cap_groups > 0 && cap_groups <= 64 &&
            cap_entries > 0 && cap_entries <= 64 &&
            max_group_m > 0 && max_group_m <= 8) {
            launch_iq4xs_gu_v2_sm86(
                reinterpret_cast<const uint64_t*>(grp_ptr), grp_start, n_groups,
                static_cast<int>(cap_groups), ent_tok,
                static_cast<const block_q8_1*>(x_q8_1),
                static_cast<block_q8_1*>(hq), up_off, stream);
            std::call_once(g_iq4xs_log_gu_v2_once, []() {
                std::fprintf(stderr, "[iq4_xs_sm86_moe] active GU v2 (type=23, W16, cs, paired-m1, max_m<=8)\n");
                std::fflush(stderr);
            });
            return true;
        }
    }
    if (!iq4xs_gu_env_on()) return false;
    if (!iq4xs_common_guards(n_embd, n_ff, had_block, gu_nib, tail_off,
                             cap_groups, cap_entries, max_group_m)) return false;
    launch_iq4_xs_gu_fused_sm86(
        reinterpret_cast<const uint64_t*>(grp_ptr), grp_start, n_groups,
        static_cast<int>(cap_groups), ent_tok,
        static_cast<const block_q8_1*>(x_q8_1),
        static_cast<block_q8_1*>(hq), up_off, stream);
    std::call_once(g_iq4xs_log_gu_once, []() {
        std::fprintf(stderr, "[iq4_xs_sm86_moe] active GU (type=23, m=3, h=0, max_m<=8)\n");
        std::fflush(stderr);
    });
    return true;
}

bool try_launch_iq4_xs_down_sm86(
    int d_type, int64_t n_embd, int64_t n_ff, int had_block, bool gu_nib,
    size_t tail_off, size_t down_off,
    const unsigned long long* grp_ptr, const int32_t* grp_start,
    const int32_t* n_groups, const int32_t* ent_dst,
    int64_t cap_groups, int64_t cap_entries, int max_group_m,
    const void* hq, float* out, cudaStream_t stream) {
    if (d_type != static_cast<int>(strata::quant::Type::IQ4_XS)) return false;
    if ((down_off & 15u) != 0u) return false;
    if (!grp_ptr || !grp_start || !n_groups || !ent_dst || !hq || !out) return false;
    if (!iq4xs_common_guards(n_embd, n_ff, had_block, gu_nib, tail_off,
                             cap_groups, cap_entries, max_group_m)) return false;
    launch_iq4_xs_down_sm86(
        reinterpret_cast<const uint64_t*>(grp_ptr), grp_start, n_groups,
        static_cast<int>(cap_groups), ent_dst,
        static_cast<const block_q8_1*>(hq), out, down_off, stream);
    std::call_once(g_iq4xs_log_dn_once, []() {
        std::fprintf(stderr, "[iq4_xs_sm86_moe] active Down (type=23, m=3, h=0, max_m<=8)\n");
        std::fflush(stderr);
    });
    return true;
}

}}  // namespace strata::kernels

#endif  // CUDA sm_80+ guard
