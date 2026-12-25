// ============================================================================
// q6_k_tc_head.cu - in-place GGML block_q6_K x block_q8_1 LM head for sm_80+
// cards: INT8 tensor cores (mma.sync.m16n8k32.s8), a 3-stage cp.async weight
// pipeline with the L2 evict-first cache hint on the streamed weight window,
// and streaming FP32 logit stores.  Single translation unit: the device code
// lives only here; the host wrappers implement strata/kernels/q6_k_tc_head.hpp.
//
// The head weights are read straight from their packed block_q6_K storage
// (zero extra VRAM, zero workspace); the activation is the window's native
// block_q8_1 image; the FP32 logits are written row-major [T, n_vocab] with
// streaming stores.  Every guard returns false without writing any output, so
// the caller falls back to the native_mmvq / native_mmvq_il path unchanged.
// ============================================================================
#include "strata/kernels/q6_k_tc_head.hpp"
#include "strata/quant/types.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Part 1 (block layouts) only: this TU reads block_q6_K / block_q8_1 but no
// codebook, so part 2 is not included (the object carries 0 B of module gmem).
#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace q6k_sm86 {

static constexpr int BM          = 16;
static constexpr int WARPS       = 8;
static constexpr int THREADS     = WARPS * 32;            // 256
static constexpr int BLK_BYTES   = 210;
static constexpr int ROW_BLKS_2K = 8;                     // K = 2048 -> 8 blocks/row
static constexpr int ROW_BYTES   = ROW_BLKS_2K * BLK_BYTES; // 1680 B = 105 * 16 B
static constexpr int ROW_U4      = ROW_BYTES / 16;        // 105 uint4/row
static constexpr int TILE_BYTES  = BM * ROW_BYTES;        // 26880 B = 210 * 128 B
static constexpr int TILE_U4     = BM * ROW_U4;           // 1680 uint4/tile
static constexpr int STAGES      = 3;

static constexpr int SMEM_W_BYTES  = STAGES * TILE_BYTES; // 80640 B (128B aligned)
static constexpr int SMEM_T8_BYTES = SMEM_W_BYTES + 2 * WARPS * 128 * int(sizeof(float)); // 88832 B
static constexpr int SMEM_T4_BYTES = SMEM_W_BYTES + 2 * WARPS *  64 * int(sizeof(float)); // 84736 B

// -----------------------------------------------------------------------------
// Inline PTX primitives (sm_80 / sm_86)
// -----------------------------------------------------------------------------
namespace ptx {

__device__ __forceinline__ uint32_t to_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// NOTE: the PTX wrappers below are defined unconditionally.  nvcc's host pass
// name-resolves __device__ bodies (the kernels/helpers call them), so they
// must exist in the host pass too; the asm itself is only emitted in the
// device pass.  Guarding the whole block with `#if __CUDA_ARCH__ >= 800`
// instead breaks host-side name resolution.

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 11040)
__device__ __forceinline__ uint64_t make_evict_first_policy() {
#ifndef Q6K_SM86_NO_EVICT_FIRST
    // Default ON: L2 evict-first for the streamed W window (single-use data).
    // Define Q6K_SM86_NO_EVICT_FIRST to fall back to the L2 default policy.
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n"
                 : "=l"(policy));
    return policy;
#else
    return 0ULL;  // no createpolicy, L2 default eviction
#endif
}

__device__ __forceinline__ void cp_async_16(uint32_t smem_addr, const void* gmem_ptr, uint64_t policy) {
#ifndef Q6K_SM86_NO_EVICT_FIRST
    asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "l"(policy) : "memory");
#else
    (void)policy;
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_16_zfill(uint32_t smem_addr, const void* gmem_ptr, int src_bytes) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}
#else
__device__ __forceinline__ uint64_t make_evict_first_policy() { return 0; }

__device__ __forceinline__ void cp_async_16(uint32_t smem_addr, const void* gmem_ptr, uint64_t) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_16_zfill(uint32_t smem_addr, const void* gmem_ptr, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}
#endif

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// 1-instruction LOP3.LUT: returns a | (b & c)
// Truth table: a=0xF0, b=0xCC, c=0xAA -> 0xF0 | (0xCC & 0xAA) = 0xF8
__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xf8;\n"
        : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

template <int BIT_OFF>
__device__ __forceinline__ int extract_s8(uint32_t w) {
    int r;
    asm("bfe.s32 %0, %1, %2, 8;\n" : "=r"(r) : "r"(w), "n"(BIT_OFF));
    return r;
}

// mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
// Fragment A (16x32 row-major, 4x .b32):
//   groupID = lane >> 2, tid = lane & 3
//   a0: row=groupID,   k=tid*4+{0..3}
//   a1: row=groupID+8, k=tid*4+{0..3}
//   a2: row=groupID,   k=tid*4+16+{0..3}
//   a3: row=groupID+8, k=tid*4+16+{0..3}
// Fragment B (32x8 col-major, 2x .b32):
//   b0: col=groupID,   k=tid*4+{0..3}
//   b1: col=groupID,   k=tid*4+16+{0..3}
// Fragment C/D (16x8 row-major, 4x .s32):
//   d0: (groupID,   tid*2+0)   d1: (groupID,   tid*2+1)
//   d2: (groupID+8, tid*2+0)   d3: (groupID+8, tid*2+1)
__device__ __forceinline__ void mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int c0, int c1, int c2, int c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

} // namespace ptx

// -----------------------------------------------------------------------------
// Activation X preload helpers (into per-thread registers, done once per CTA)
// -----------------------------------------------------------------------------
// NOTE: kernel/helper definitions are intentionally NOT guarded by
// `#if __CUDA_ARCH__ >= 800`.  We only ever build for the target architecture,
// and guarding a __global__ template kernel with an empty `#else` stub makes
// the CUDA host-side launch-stub generator emit a non-template wrapper that
// then fails to instantiate with <T>.  Device-only intrinsics live inside
// __device__ bodies, which the host pass never compiles, so unconditional
// definition is safe for a single-arch build.

__device__ __forceinline__ int sum16_s8_neg32(const int8_t* qs) {
    const uint32_t* qw = reinterpret_cast<const uint32_t*>(qs);
    int s = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s = __dp4a(static_cast<int>(__ldg(&qw[i])), 0x01010101, s);
    }
    return -32 * s;
}

template <int T_MAX>
__device__ __forceinline__ void preload_x_block(
    const block_q8_1* __restrict__ X,
    int nb_q8,
    int q8_base,
    int T,
    int lane,
    uint32_t b0[8],
    uint32_t b1[8],
    float    dx0[8],
    float    dx1[8],
    int      xs0_e[8],
    int      xs1_e[8],
    int      xs0_o[8],
    int      xs1_o[8])
{
    const int group = lane >> 2;
    const int tid   = lane & 3;
    const int t4    = tid << 2;

    if constexpr (T_MAX == 8) {
        const int t_b = group; // 0..7
        const int t0  = (tid << 1);
        const int t1  = t0 + 1;
        const bool vb = (t_b < T);
        const bool v0 = (t0 < T);
        const bool v1 = (t1 < T);

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (vb) {
                const block_q8_1* xb = X + static_cast<size_t>(t_b) * nb_q8 + q8_base + j;
                b0[j] = __ldg(reinterpret_cast<const uint32_t*>(&xb->qs[t4]));
                b1[j] = __ldg(reinterpret_cast<const uint32_t*>(&xb->qs[t4 + 16]));
            } else {
                b0[j] = 0u;
                b1[j] = 0u;
            }
            if (v0) {
                const block_q8_1* x0 = X + static_cast<size_t>(t0) * nb_q8 + q8_base + j;
                dx0[j]   = __half2float(__low2half(__ldg(&x0->ds)));
                xs0_e[j] = sum16_s8_neg32(&x0->qs[0]);
                xs0_o[j] = sum16_s8_neg32(&x0->qs[16]);
            } else {
                dx0[j] = 0.0f; xs0_e[j] = 0; xs0_o[j] = 0;
            }
            if (v1) {
                const block_q8_1* x1 = X + static_cast<size_t>(t1) * nb_q8 + q8_base + j;
                dx1[j]   = __half2float(__low2half(__ldg(&x1->ds)));
                xs1_e[j] = sum16_s8_neg32(&x1->qs[0]);
                xs1_o[j] = sum16_s8_neg32(&x1->qs[16]);
            } else {
                dx1[j] = 0.0f; xs1_e[j] = 0; xs1_o[j] = 0;
            }
        }
    } else {
        // T_MAX == 4:
        // Columns 0..3 hold sub-block 2j   (k=0..15 active, k=16..31 zero)
        // Columns 4..7 hold sub-block 2j+1 (k=0..15 zero,   k=16..31 active)
        const int  t_b      = group & 3;
        const bool is_odd_b = (group >> 2) != 0;
        const int  t_pair   = (tid & 1) << 1;
        const int  t0       = t_pair;
        const int  t1       = t_pair + 1;
        const bool is_odd_c = (tid >= 2);
        const bool vb       = (t_b < T);
        const bool v0       = (t0 < T);
        const bool v1       = (t1 < T);
        const int  sub_off  = is_odd_c ? 16 : 0;

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (vb) {
                const block_q8_1* xb = X + static_cast<size_t>(t_b) * nb_q8 + q8_base + j;
                if (!is_odd_b) {
                    b0[j] = __ldg(reinterpret_cast<const uint32_t*>(&xb->qs[t4]));
                    b1[j] = 0u;
                } else {
                    b0[j] = 0u;
                    b1[j] = __ldg(reinterpret_cast<const uint32_t*>(&xb->qs[t4 + 16]));
                }
            } else {
                b0[j] = 0u;
                b1[j] = 0u;
            }
            if (v0) {
                const block_q8_1* x0 = X + static_cast<size_t>(t0) * nb_q8 + q8_base + j;
                dx0[j]   = !is_odd_c ? __half2float(__low2half(__ldg(&x0->ds))) : 0.0f;
                xs0_e[j] = sum16_s8_neg32(&x0->qs[sub_off]);
            } else {
                dx0[j] = 0.0f; xs0_e[j] = 0;
            }
            if (v1) {
                const block_q8_1* x1 = X + static_cast<size_t>(t1) * nb_q8 + q8_base + j;
                dx1[j]   = !is_odd_c ? __half2float(__low2half(__ldg(&x1->ds))) : 0.0f;
                xs1_e[j] = sum16_s8_neg32(&x1->qs[sub_off]);
            } else {
                dx1[j] = 0.0f; xs1_e[j] = 0;
            }
            (void)xs0_o; (void)xs1_o;
        }
    }
}

// -----------------------------------------------------------------------------
// Core sub-block dot step (executes j = 0..3 for one 128-element half h)
// -----------------------------------------------------------------------------
template <int T_MAX, int J_BASE, int S_SHIFT>
__device__ __forceinline__ void mma_one_j(
    uint32_t a0e, uint32_t a1e, uint32_t a0o, uint32_t a1o,
    int s0e, int s0o, int s1e, int s1o,
    int j, int tid,
    const uint32_t b0[8], const uint32_t b1[8],
    const float dx0[8], const float dx1[8],
    const int xs0_e[8], const int xs1_e[8],
    const int xs0_o[8], const int xs1_o[8],
    float& sum0, float& sum1, float& sum2, float& sum3)
{
    (void)J_BASE; (void)S_SHIFT;
    if constexpr (T_MAX == 8) {
        int de0, de1, de2, de3;
        int do0, do1, do2, do3;
        ptx::mma_m16n8k32_s8(de0, de1, de2, de3,
                             a0e, a1e, 0u, 0u,
                             b0[j], b1[j],
                             xs0_e[j], xs1_e[j], xs0_e[j], xs1_e[j]);
        ptx::mma_m16n8k32_s8(do0, do1, do2, do3,
                             0u, 0u, a0o, a1o,
                             b0[j], b1[j],
                             xs0_o[j], xs1_o[j], xs0_o[j], xs1_o[j]);
        // Exact int32 value in [-2^24, 2^24] -> exact in IEEE-754 float32
        const int acc0 = de0 * s0e + do0 * s0o;
        const int acc1 = de1 * s0e + do1 * s0o;
        const int acc2 = de2 * s1e + do2 * s1o;
        const int acc3 = de3 * s1e + do3 * s1o;
        sum0 = fmaf(__int2float_rn(acc0), dx0[j], sum0);
        sum1 = fmaf(__int2float_rn(acc1), dx1[j], sum1);
        sum2 = fmaf(__int2float_rn(acc2), dx0[j], sum2);
        sum3 = fmaf(__int2float_rn(acc3), dx1[j], sum3);
    } else {
        int d0, d1, d2, d3;
        ptx::mma_m16n8k32_s8(d0, d1, d2, d3,
                             a0e, a1e, a0o, a1o,
                             b0[j], b1[j],
                             xs0_e[j], xs1_e[j], xs0_e[j], xs1_e[j]);
        const int sr0 = (tid < 2) ? s0e : s0o;
        const int sr1 = (tid < 2) ? s1e : s1o;
        const int p0  = d0 * sr0;
        const int p1  = d1 * sr0;
        const int p2  = d2 * sr1;
        const int p3  = d3 * sr1;
        const int acc0 = p0 + __shfl_xor_sync(0xffffffffu, p0, 2);
        const int acc1 = p1 + __shfl_xor_sync(0xffffffffu, p1, 2);
        const int acc2 = p2 + __shfl_xor_sync(0xffffffffu, p2, 2);
        const int acc3 = p3 + __shfl_xor_sync(0xffffffffu, p3, 2);
        if (tid < 2) {
            sum0 = fmaf(__int2float_rn(acc0), dx0[j], sum0);
            sum1 = fmaf(__int2float_rn(acc1), dx1[j], sum1);
            sum2 = fmaf(__int2float_rn(acc2), dx0[j], sum2);
            sum3 = fmaf(__int2float_rn(acc3), dx1[j], sum3);
        }
        (void)xs0_o; (void)xs1_o;
    }
}

template <int T_MAX, int H>
__device__ __forceinline__ void compute_half_q6k(
    uint32_t ql0_0, uint32_t ql0_1, uint32_t ql0_2, uint32_t ql0_3,
    uint32_t qh0_0, uint32_t qh0_1, uint32_t s0_lo, uint32_t s0_hi,
    uint32_t ql1_0, uint32_t ql1_1, uint32_t ql1_2, uint32_t ql1_3,
    uint32_t qh1_0, uint32_t qh1_1, uint32_t s1_lo, uint32_t s1_hi,
    int tid,
    const uint32_t b0[8], const uint32_t b1[8],
    const float dx0[8], const float dx1[8],
    const int xs0_e[8], const int xs1_e[8],
    const int xs0_o[8], const int xs1_o[8],
    float& sum0, float& sum1, float& sum2, float& sum3)
{
    constexpr uint32_t M0F = 0x0F0F0F0Fu;
    constexpr uint32_t M30 = 0x30303030u;
    constexpr int JB = 4 * H;

    // j = 0: q1 -> scales[8h + 0], scales[8h + 1]
    {
        uint32_t a0e = ptx::lop3_or_and(ql0_0 & M0F, qh0_0 << 4, M30);
        uint32_t a1e = ptx::lop3_or_and(ql1_0 & M0F, qh1_0 << 4, M30);
        uint32_t a0o = ptx::lop3_or_and(ql0_1 & M0F, qh0_1 << 4, M30);
        uint32_t a1o = ptx::lop3_or_and(ql1_1 & M0F, qh1_1 << 4, M30);
        mma_one_j<T_MAX, JB, 0>(
            a0e, a1e, a0o, a1o,
            ptx::extract_s8<0>(s0_lo), ptx::extract_s8<8>(s0_lo),
            ptx::extract_s8<0>(s1_lo), ptx::extract_s8<8>(s1_lo),
            JB + 0, tid, b0, b1, dx0, dx1, xs0_e, xs1_e, xs0_o, xs1_o,
            sum0, sum1, sum2, sum3);
    }
    // j = 1: q2 -> scales[8h + 2], scales[8h + 3]
    {
        uint32_t a0e = ptx::lop3_or_and(ql0_2 & M0F, qh0_0 << 2, M30);
        uint32_t a1e = ptx::lop3_or_and(ql1_2 & M0F, qh1_0 << 2, M30);
        uint32_t a0o = ptx::lop3_or_and(ql0_3 & M0F, qh0_1 << 2, M30);
        uint32_t a1o = ptx::lop3_or_and(ql1_3 & M0F, qh1_1 << 2, M30);
        mma_one_j<T_MAX, JB, 1>(
            a0e, a1e, a0o, a1o,
            ptx::extract_s8<16>(s0_lo), ptx::extract_s8<24>(s0_lo),
            ptx::extract_s8<16>(s1_lo), ptx::extract_s8<24>(s1_lo),
            JB + 1, tid, b0, b1, dx0, dx1, xs0_e, xs1_e, xs0_o, xs1_o,
            sum0, sum1, sum2, sum3);
    }
    // j = 2: q3 -> scales[8h + 4], scales[8h + 5]
    {
        uint32_t a0e = ptx::lop3_or_and((ql0_0 >> 4) & M0F, qh0_0, M30);
        uint32_t a1e = ptx::lop3_or_and((ql1_0 >> 4) & M0F, qh1_0, M30);
        uint32_t a0o = ptx::lop3_or_and((ql0_1 >> 4) & M0F, qh0_1, M30);
        uint32_t a1o = ptx::lop3_or_and((ql1_1 >> 4) & M0F, qh1_1, M30);
        mma_one_j<T_MAX, JB, 2>(
            a0e, a1e, a0o, a1o,
            ptx::extract_s8<0>(s0_hi), ptx::extract_s8<8>(s0_hi),
            ptx::extract_s8<0>(s1_hi), ptx::extract_s8<8>(s1_hi),
            JB + 2, tid, b0, b1, dx0, dx1, xs0_e, xs1_e, xs0_o, xs1_o,
            sum0, sum1, sum2, sum3);
    }
    // j = 3: q4 -> scales[8h + 6], scales[8h + 7]
    {
        uint32_t a0e = ptx::lop3_or_and((ql0_2 >> 4) & M0F, qh0_0 >> 2, M30);
        uint32_t a1e = ptx::lop3_or_and((ql1_2 >> 4) & M0F, qh1_0 >> 2, M30);
        uint32_t a0o = ptx::lop3_or_and((ql0_3 >> 4) & M0F, qh0_1 >> 2, M30);
        uint32_t a1o = ptx::lop3_or_and((ql1_3 >> 4) & M0F, qh1_1 >> 2, M30);
        mma_one_j<T_MAX, JB, 3>(
            a0e, a1e, a0o, a1o,
            ptx::extract_s8<16>(s0_hi), ptx::extract_s8<24>(s0_hi),
            ptx::extract_s8<16>(s1_hi), ptx::extract_s8<24>(s1_hi),
            JB + 3, tid, b0, b1, dx0, dx1, xs0_e, xs1_e, xs0_o, xs1_o,
            sum0, sum1, sum2, sum3);
    }
}

// Compute 1 block_q6_K column (warp_id = B_local in 0..7) for 16 rows in sW_stage
template <int T_MAX>
__device__ __forceinline__ void compute_block_from_smem(
    const uint8_t* sW_stage,
    int warp_id,
    int lane,
    const uint32_t b0[8], const uint32_t b1[8],
    const float dx0[8], const float dx1[8],
    const int xs0_e[8], const int xs1_e[8],
    const int xs0_o[8], const int xs1_o[8],
    float& out0, float& out1, float& out2, float& out3)
{
    const int group = lane >> 2;
    const int tid   = lane & 3;
    const int r0    = group;
    const int r1    = group + 8;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    float d0, d1;

    if ((warp_id & 1) == 0) {
        // Even B (0, 2, 4, 6): byte offset B*210 is strictly 4-byte aligned.
        // Note: B=2,6 have scales at offset 612, 1452 (4 mod 8), so use two uint32_t loads.
        const uint8_t* blk0 = sW_stage + r0 * ROW_BYTES + warp_id * BLK_BYTES;
        const uint8_t* blk1 = sW_stage + r1 * ROW_BYTES + warp_id * BLK_BYTES;
        const uint32_t* p0  = reinterpret_cast<const uint32_t*>(blk0);
        const uint32_t* p1  = reinterpret_cast<const uint32_t*>(blk1);

        // Preload half 0
        uint32_t ql0_0 = p0[0 + tid],  ql0_1 = p0[4 + tid];
        uint32_t ql0_2 = p0[8 + tid],  ql0_3 = p0[12 + tid];
        uint32_t qh0_0 = p0[32 + tid], qh0_1 = p0[36 + tid];
        uint32_t s0_lo = p0[48],       s0_hi = p0[49];

        uint32_t ql1_0 = p1[0 + tid],  ql1_1 = p1[4 + tid];
        uint32_t ql1_2 = p1[8 + tid],  ql1_3 = p1[12 + tid];
        uint32_t qh1_0 = p1[32 + tid], qh1_1 = p1[36 + tid];
        uint32_t s1_lo = p1[48],       s1_hi = p1[49];

        d0 = __half2float(*reinterpret_cast<const __half*>(blk0 + 208));
        d1 = __half2float(*reinterpret_cast<const __half*>(blk1 + 208));

        compute_half_q6k<T_MAX, 0>(
            ql0_0, ql0_1, ql0_2, ql0_3, qh0_0, qh0_1, s0_lo, s0_hi,
            ql1_0, ql1_1, ql1_2, ql1_3, qh1_0, qh1_1, s1_lo, s1_hi,
            tid, b0, b1, dx0, dx1, xs0_e, xs1_e, xs0_o, xs1_o,
            sum0, sum1, sum2, sum3);

        // Half 1
        ql0_0 = p0[16 + tid]; ql0_1 = p0[20 + tid];
        ql0_2 = p0[24 + tid]; ql0_3 = p0[28 + tid];
        qh0_0 = p0[40 + tid]; qh0_1 = p0[44 + tid];
        s0_lo = p0[50];       s0_hi = p0[51];

        ql1_0 = p1[16 + tid]; ql1_1 = p1[20 + tid];
        ql1_2 = p1[24 + tid]; ql1_3 = p1[28 + tid];
        qh1_0 = p1[40 + tid]; qh1_1 = p1[44 + tid];
        s1_lo = p1[50];       s1_hi = p1[51];

        compute_half_q6k<T_MAX, 1>(
            ql0_0, ql0_1, ql0_2, ql0_3, qh0_0, qh0_1, s0_lo, s0_hi,
            ql1_0, ql1_1, ql1_2, ql1_3, qh1_0, qh1_1, s1_lo, s1_hi,
            tid, b0, b1, dx0, dx1, xs0_e, xs1_e, xs0_o, xs1_o,
            sum0, sum1, sum2, sum3);
    } else {
        // Odd B (1, 3, 5, 7): byte offset B*210 is 2 mod 4.
        // Anchor p at blk - 2 (strictly 4B aligned; p[52] ends exactly at blk + 210).
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(sW_stage + r0 * ROW_BYTES + warp_id * BLK_BYTES - 2);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(sW_stage + r1 * ROW_BYTES + warp_id * BLK_BYTES - 2);

        const uint32_t w0_48 = p0[48], w0_49 = p0[49], w0_50 = p0[50], w0_51 = p0[51], w0_52 = p0[52];
        const uint32_t w1_48 = p1[48], w1_49 = p1[49], w1_50 = p1[50], w1_51 = p1[51], w1_52 = p1[52];

        d0 = __half2float(__ushort_as_half(static_cast<uint16_t>(w0_52 >> 16)));
        d1 = __half2float(__ushort_as_half(static_cast<uint16_t>(w1_52 >> 16)));

        // Half 0
        uint32_t ql0_0 = __funnelshift_r(p0[0 + tid],  p0[1 + tid],  16);
        uint32_t ql0_1 = __funnelshift_r(p0[4 + tid],  p0[5 + tid],  16);
        uint32_t ql0_2 = __funnelshift_r(p0[8 + tid],  p0[9 + tid],  16);
        uint32_t ql0_3 = __funnelshift_r(p0[12 + tid], p0[13 + tid], 16);
        uint32_t qh0_0 = __funnelshift_r(p0[32 + tid], p0[33 + tid], 16);
        uint32_t qh0_1 = __funnelshift_r(p0[36 + tid], p0[37 + tid], 16);
        uint32_t s0_lo = __funnelshift_r(w0_48, w0_49, 16);
        uint32_t s0_hi = __funnelshift_r(w0_49, w0_50, 16);

        uint32_t ql1_0 = __funnelshift_r(p1[0 + tid],  p1[1 + tid],  16);
        uint32_t ql1_1 = __funnelshift_r(p1[4 + tid],  p1[5 + tid],  16);
        uint32_t ql1_2 = __funnelshift_r(p1[8 + tid],  p1[9 + tid],  16);
        uint32_t ql1_3 = __funnelshift_r(p1[12 + tid], p1[13 + tid], 16);
        uint32_t qh1_0 = __funnelshift_r(p1[32 + tid], p1[33 + tid], 16);
        uint32_t qh1_1 = __funnelshift_r(p1[36 + tid], p1[37 + tid], 16);
        uint32_t s1_lo = __funnelshift_r(w1_48, w1_49, 16);
        uint32_t s1_hi = __funnelshift_r(w1_49, w1_50, 16);

        compute_half_q6k<T_MAX, 0>(
            ql0_0, ql0_1, ql0_2, ql0_3, qh0_0, qh0_1, s0_lo, s0_hi,
            ql1_0, ql1_1, ql1_2, ql1_3, qh1_0, qh1_1, s1_lo, s1_hi,
            tid, b0, b1, dx0, dx1, xs0_e, xs1_e, xs0_o, xs1_o,
            sum0, sum1, sum2, sum3);

        // Half 1
        ql0_0 = __funnelshift_r(p0[16 + tid], p0[17 + tid], 16);
        ql0_1 = __funnelshift_r(p0[20 + tid], p0[21 + tid], 16);
        ql0_2 = __funnelshift_r(p0[24 + tid], p0[25 + tid], 16);
        ql0_3 = __funnelshift_r(p0[28 + tid], p0[29 + tid], 16);
        qh0_0 = __funnelshift_r(p0[40 + tid], p0[41 + tid], 16);
        qh0_1 = __funnelshift_r(p0[44 + tid], p0[45 + tid], 16);
        s0_lo = __funnelshift_r(w0_50, w0_51, 16);
        s0_hi = __funnelshift_r(w0_51, w0_52, 16);

        ql1_0 = __funnelshift_r(p1[16 + tid], p1[17 + tid], 16);
        ql1_1 = __funnelshift_r(p1[20 + tid], p1[21 + tid], 16);
        ql1_2 = __funnelshift_r(p1[24 + tid], p1[25 + tid], 16);
        ql1_3 = __funnelshift_r(p1[28 + tid], p1[29 + tid], 16);
        qh1_0 = __funnelshift_r(p1[40 + tid], p1[41 + tid], 16);
        qh1_1 = __funnelshift_r(p1[44 + tid], p1[45 + tid], 16);
        s1_lo = __funnelshift_r(w1_50, w1_51, 16);
        s1_hi = __funnelshift_r(w1_51, w1_52, 16);

        compute_half_q6k<T_MAX, 1>(
            ql0_0, ql0_1, ql0_2, ql0_3, qh0_0, qh0_1, s0_lo, s0_hi,
            ql1_0, ql1_1, ql1_2, ql1_3, qh1_0, qh1_1, s1_lo, s1_hi,
            tid, b0, b1, dx0, dx1, xs0_e, xs1_e, xs0_o, xs1_o,
            sum0, sum1, sum2, sum3);
    }

    out0 = sum0 * d0;
    out1 = sum1 * d0;
    out2 = sum2 * d1;
    out3 = sum3 * d1;
}

// -----------------------------------------------------------------------------
// Bank-conflict-free sRed write & cross-warp reduce + coalesced __stcs write
// -----------------------------------------------------------------------------
template <int T_MAX>
__device__ __forceinline__ void store_sred(
    float* sRed,
    int r_buf,
    int warp_id,
    int lane,
    float v0, float v1, float v2, float v3)
{
    if constexpr (T_MAX == 8) {
        // sRed[buf][w][p * 32 + (lane ^ (p >> 1) ^ ((w >> 2) << 1))]
        float* base = sRed + ((r_buf * WARPS + warp_id) << 7);
        const int kw = (warp_id >> 2) << 1;
        base[  0 + (lane ^ 0 ^ kw)] = v0;
        base[ 32 + (lane ^ 0 ^ kw)] = v1;
        base[ 64 + (lane ^ 1 ^ kw)] = v2;
        base[ 96 + (lane ^ 1 ^ kw)] = v3;
    } else {
        // sRed[buf][w][((p << 4) | slot) ^ (p >> 1) ^ ((w >> 2) << 4)]
        const int tid = lane & 3;
        if (tid < 2) {
            const int group = lane >> 2;
            const int slot  = (group << 1) | tid;
            const int kw    = (warp_id >> 2) << 4;
            float* base = sRed + ((r_buf * WARPS + warp_id) << 6);
            base[((0 << 4) | slot) ^ 0 ^ kw] = v0;
            base[((1 << 4) | slot) ^ 0 ^ kw] = v1;
            base[((2 << 4) | slot) ^ 1 ^ kw] = v2;
            base[((3 << 4) | slot) ^ 1 ^ kw] = v3;
        }
    }
}

template <int T_MAX>
__device__ __forceinline__ void reduce_and_store_y(
    const float* sRed,
    int r_buf,
    int warp_id,
    int lane,
    int tile_idx,
    int N,
    int T,
    float* __restrict__ Y)
{
    // Warp t owns token t (0..T-1); lanes 0..15 write 16 contiguous floats (64 B = 2x 32B sectors)
    const int t = warp_id;
    if (t >= T) return;

    const int row      = lane & 15;
    const int k_half   = lane >> 4;
    const int part     = ((row >> 3) << 1) | (t & 1);
    const int row_base = tile_idx * BM;
    float acc = 0.0f;

    if constexpr (T_MAX == 8) {
        const int src_lane = ((row & 7) << 2) | (t >> 1);
        const int swiz     = (part << 5) | (src_lane ^ (part >> 1) ^ (k_half << 1));
        const float* base  = sRed + ((r_buf * WARPS + (k_half << 2)) << 7) + swiz;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc += base[i << 7];
        }
    } else {
        const int src_slot = ((row & 7) << 1) | (t >> 1);
        const int swiz     = ((part << 4) | src_slot) ^ (part >> 1) ^ (k_half << 4);
        const float* base  = sRed + ((r_buf * WARPS + (k_half << 2)) << 6) + swiz;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc += base[i << 6];
        }
    }

    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    if (lane < 16) {
        const int n = row_base + lane;
        if (n < N) {
            __stcs(Y + static_cast<size_t>(t) * N + n, acc);
        }
    }
}

// -----------------------------------------------------------------------------
// Contiguous 16B cp.async issue for one 16-row K=2048 tile (1680 uint4 = 26880 B)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void issue_tile_k2048(
    const uint4* __restrict__ W_u4,
    uint32_t s_dst_u32,
    int tile_idx,
    int N,
    int tid,
    uint64_t policy)
{
    const int row_base = tile_idx * BM;
    if (row_base + BM <= N) {
        // Fast path: strictly linear, zero div/mod, 100% coalesced
        const uint4* g_base = W_u4 + static_cast<size_t>(tile_idx) * TILE_U4;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int idx = tid + k * THREADS;
            ptx::cp_async_16(s_dst_u32 + static_cast<uint32_t>(idx * 16), g_base + idx, policy);
        }
        if (tid < (TILE_U4 - 6 * THREADS)) { // tid < 144
            const int idx = tid + 6 * THREADS;
            ptx::cp_async_16(s_dst_u32 + static_cast<uint32_t>(idx * 16), g_base + idx, policy);
        }
    } else {
        // Safe tail path for N % 16 != 0: zero-fill OOB rows without issuing reads
        const int valid_rows = N - row_base;
        #pragma unroll
        for (int k = 0; k < 7; ++k) {
            const int idx = tid + k * THREADS;
            if (idx < TILE_U4) {
                const int row       = idx / ROW_U4;
                const int col       = idx - row * ROW_U4;
                const int src_bytes = (row < valid_rows) ? 16 : 0;
                const int safe_row  = (row < valid_rows) ? row : (valid_rows - 1);
                const uint4* g_ptr  = W_u4 + static_cast<size_t>(row_base + safe_row) * ROW_U4 + col;
                ptx::cp_async_16_zfill(s_dst_u32 + static_cast<uint32_t>(idx * 16), g_ptr, src_bytes);
            }
        }
    }
}

// =============================================================================
// Hot-path persistent kernel: K == 2048, W 16B-aligned, 3-stage cp.async
// =============================================================================
template <int T_MAX>
__global__ __launch_bounds__(THREADS, 1)
void q6_k_lmhead_k2048_kernel(
    const block_q6_K* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int T)
{
    extern __shared__ uint4 smem_raw[];
    uint8_t* smem_bytes = reinterpret_cast<uint8_t*>(smem_raw);

    // Scalar shared-window bases: no runtime-indexed local array, so ptxas
    // keeps these in registers (0 B stack / 0 spill).  to_smem_u32 is a linear
    // cvta, hence base + off stays in a register.
    const uint8_t*  sW_base     = smem_bytes;
    const uint32_t  sW_base_u32 = ptx::to_smem_u32(smem_bytes);
    float* sRed = reinterpret_cast<float*>(smem_bytes + SMEM_W_BYTES);

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int num_tiles  = (N + BM - 1) / BM;
    const int grid       = gridDim.x;
    const int bid        = blockIdx.x;
    const int tile_start = static_cast<int>(static_cast<int64_t>(bid) * num_tiles / grid);
    const int tile_end   = static_cast<int>(static_cast<int64_t>(bid + 1) * num_tiles / grid);
    const int n_tiles    = tile_end - tile_start;
    if (n_tiles <= 0) return;

    const uint4*   W_u4   = reinterpret_cast<const uint4*>(W);
    const uint64_t policy = ptx::make_evict_first_policy();

    // Load X slice owned by this warp (1 block_q6_K = 8 block_q8_1) into registers ONCE
    uint32_t b0[8], b1[8];
    float    dx0[8], dx1[8];
    int      xs0_e[8], xs1_e[8];
    int      xs0_o[(T_MAX == 8) ? 8 : 1];
    int      xs1_o[(T_MAX == 8) ? 8 : 1];

    preload_x_block<T_MAX>(X, 64, warp_id * 8, T, lane,
                           b0, b1, dx0, dx1, xs0_e, xs1_e, xs0_o, xs1_o);

    // Prologue: prime stages 0 and 1
    issue_tile_k2048(W_u4, sW_base_u32, tile_start, N, tid, policy);
    ptx::cp_async_commit();
    if (n_tiles > 1) {
        issue_tile_k2048(W_u4, sW_base_u32 + TILE_BYTES, tile_start + 1, N, tid, policy);
        ptx::cp_async_commit();
        ptx::cp_async_wait_group<1>();
    } else {
        ptx::cp_async_wait_group<0>();
    }
    __syncthreads();

    int s_read = 0;
    int s_pref = 2;
    const int steady_iters = (n_tiles > 2) ? (n_tiles - 2) : 0;

    // Steady-state loop (always keeps 2 full tiles in flight, 1 barrier/tile)
    for (int i = 0; i < steady_iters; ++i) {
        issue_tile_k2048(W_u4, sW_base_u32 + s_pref * TILE_BYTES, tile_start + i + 2, N, tid, policy);
        ptx::cp_async_commit();

        if (i > 0) {
            reduce_and_store_y<T_MAX>(sRed, (i - 1) & 1, warp_id, lane,
                                      tile_start + i - 1, N, T, Y);
        }

        float v0, v1, v2, v3;
        compute_block_from_smem<T_MAX>(sW_base + s_read * TILE_BYTES, warp_id, lane,
                                       b0, b1, dx0, dx1, xs0_e, xs1_e, xs0_o, xs1_o,
                                       v0, v1, v2, v3);
        store_sred<T_MAX>(sRed, i & 1, warp_id, lane, v0, v1, v2, v3);

        ptx::cp_async_wait_group<1>();
        __syncthreads();

        if (++s_read == STAGES) s_read = 0;
        if (++s_pref == STAGES) s_pref = 0;
    }

    // Drain final 1..2 tiles
    for (int i = steady_iters; i < n_tiles; ++i) {
        if (i > 0) {
            reduce_and_store_y<T_MAX>(sRed, (i - 1) & 1, warp_id, lane,
                                      tile_start + i - 1, N, T, Y);
        }

        float v0, v1, v2, v3;
        compute_block_from_smem<T_MAX>(sW_base + s_read * TILE_BYTES, warp_id, lane,
                                       b0, b1, dx0, dx1, xs0_e, xs1_e, xs0_o, xs1_o,
                                       v0, v1, v2, v3);
        store_sred<T_MAX>(sRed, i & 1, warp_id, lane, v0, v1, v2, v3);

        if (i + 1 < n_tiles) {
            ptx::cp_async_wait_group<0>();
        }
        __syncthreads();

        if (++s_read == STAGES) s_read = 0;
    }

    // Final writeback
    reduce_and_store_y<T_MAX>(sRed, (n_tiles - 1) & 1, warp_id, lane,
                              tile_start + n_tiles - 1, N, T, Y);
}

// =============================================================================
// Generic fallback kernel: arbitrary K % 256 == 0, arbitrary N, any W alignment
// =============================================================================
template <int T_MAX>
__global__ __launch_bounds__(THREADS, 1)
void q6_k_lmhead_generic_kernel(
    const block_q6_K* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K,
    int T)
{
    extern __shared__ uint4 smem_raw[];
    uint8_t* sW   = reinterpret_cast<uint8_t*>(smem_raw);
    float*   sRed = reinterpret_cast<float*>(sW + TILE_BYTES);

    const int tid       = threadIdx.x;
    const int warp_id   = tid >> 5;
    const int lane      = tid & 31;
    const int nb        = K / 256;
    const int nb_q8     = K / 32;
    const int num_tiles = (N + BM - 1) / BM;

    for (int tile_idx = blockIdx.x; tile_idx < num_tiles; tile_idx += gridDim.x) {
        const int row_base = tile_idx * BM;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (int b0_idx = 0; b0_idx < nb; b0_idx += ROW_BLKS_2K) {
            const int nblk       = (nb - b0_idx < ROW_BLKS_2K) ? (nb - b0_idx) : ROW_BLKS_2K;
            const int copy_bytes = nblk * BLK_BYTES;

            // Alignment-safe cooperative load of 16 rows x nblk blocks into sW
            for (int r_step = 0; r_step < 2; ++r_step) {
                const int r = warp_id + r_step * WARPS;
                uint8_t* s_row = sW + r * ROW_BYTES;
                if (row_base + r < N) {
                    const uint8_t* g_row = reinterpret_cast<const uint8_t*>(
                        W + static_cast<size_t>(row_base + r) * nb + b0_idx);
                    for (int i = lane; i < copy_bytes; i += 32) {
                        s_row[i] = g_row[i];
                    }
                } else {
                    // Zero-fill the SMEM tail for out-of-range rows so the
                    // compute below never reads uninitialized shared memory.
                    for (int i = lane; i < copy_bytes; i += 32) {
                        s_row[i] = 0;
                    }
                }
            }
            __syncthreads();

            if (b0_idx + warp_id < nb) {
                uint32_t b0[8], b1[8];
                float    dx0[8], dx1[8];
                int      xs0_e[8], xs1_e[8];
                int      xs0_o[(T_MAX == 8) ? 8 : 1];
                int      xs1_o[(T_MAX == 8) ? 8 : 1];

                preload_x_block<T_MAX>(X, nb_q8, (b0_idx + warp_id) * 8, T, lane,
                                       b0, b1, dx0, dx1, xs0_e, xs1_e, xs0_o, xs1_o);

                float v0, v1, v2, v3;
                compute_block_from_smem<T_MAX>(sW, warp_id, lane,
                                               b0, b1, dx0, dx1, xs0_e, xs1_e, xs0_o, xs1_o,
                                               v0, v1, v2, v3);
                acc0 += v0; acc1 += v1; acc2 += v2; acc3 += v3;
            }
            __syncthreads();
        }

        store_sred<T_MAX>(sRed, 0, warp_id, lane, acc0, acc1, acc2, acc3);
        __syncthreads();
        reduce_and_store_y<T_MAX>(sRed, 0, warp_id, lane, tile_idx, N, T, Y);
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// Host-side per-device attribute & carveout cache (lock-free, CUDA Graph safe)
// -----------------------------------------------------------------------------
struct DeviceConfig {
    std::atomic<int> ready{0};
    int num_sms        = 0;
    int max_optin_smem = 0;
    int cc_major       = 0;
};

// Device-attribute reads only: this never calls cudaFuncSetAttribute, so it is
// safe to call (and its result is cached) while a stream is capturing.
inline DeviceConfig& get_device_config(int dev) {
    static DeviceConfig configs[64];
    DeviceConfig& cfg = configs[dev & 63];
    if (cfg.ready.load(std::memory_order_acquire) == 0) {
        int sms = 0, optin = 0, major = 0;
        cudaDeviceGetAttribute(&sms,   cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cfg.num_sms        = sms;
        cfg.max_optin_smem = optin;
        cfg.cc_major       = major;
        cfg.ready.store(1, std::memory_order_release);
    }
    return cfg;
}

// The one-time kernel-attribute setup, isolated here so it runs ONLY from the
// explicit pre-capture init path and never from inside a CUDA Graph capture.
inline cudaError_t set_q6_k_kernel_attrs(int dev) {
    const DeviceConfig& cfg = get_device_config(dev);
    cudaError_t e = cudaSuccess;
    if (cfg.cc_major >= 8 && cfg.max_optin_smem >= SMEM_T8_BYTES) {
        e = cudaFuncSetAttribute(q6_k_lmhead_k2048_kernel<8>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_T8_BYTES);
        if (e == cudaSuccess)
            e = cudaFuncSetAttribute(q6_k_lmhead_k2048_kernel<8>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
        if (e == cudaSuccess)
            e = cudaFuncSetAttribute(q6_k_lmhead_k2048_kernel<4>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_T4_BYTES);
        if (e == cudaSuccess)
            e = cudaFuncSetAttribute(q6_k_lmhead_k2048_kernel<4>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
    }
    return e;
}

// Explicit pre-warm before CUDA Graph capture: caches the device attributes
// (capture-safe) and sets the kernel shared-memory attributes + carveout,
// checking every return code and surfacing it to the caller.
inline cudaError_t init_q6_k_lmhead_sm86(int dev = -1) {
    if (dev < 0) {
        cudaError_t err = cudaGetDevice(&dev);
        if (err != cudaSuccess) return err;
    }
    get_device_config(dev);
    cudaError_t e = set_q6_k_kernel_attrs(dev);
    if (e != cudaSuccess) return e;
    return cudaGetLastError();
}

} // namespace q6k_sm86

// =============================================================================
// Device entry: W [N, K/256] block_q6_K (read-only, in-place, zero extra VRAM),
// X [T, K/32] block_q8_1 (row-major), Y [T, N] float (row-major, __stcs).
// =============================================================================
inline cudaError_t launch_q6_k_x_q8_1_sm86(
    const block_q6_K* W,
    const block_q8_1* X,
    float*            Y,
    int               N,
    int               K,
    int               T,
    cudaStream_t      stream = 0)
{
    if (N <= 0 || K <= 0 || T <= 0) return cudaSuccess;
    if ((K & 255) != 0 || !W || !X || !Y) return cudaErrorInvalidValue;

    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return err;

    const q6k_sm86::DeviceConfig& cfg = q6k_sm86::get_device_config(dev);
    const int num_tiles = (N + q6k_sm86::BM - 1) / q6k_sm86::BM;
    const int grid      = (num_tiles < cfg.num_sms) ? num_tiles : cfg.num_sms;
    const int nb_q8     = K / 32;

    const bool w_aligned16 = (reinterpret_cast<uintptr_t>(W) & 15u) == 0u;
    const bool use_fast_2k = (K == 2048) && w_aligned16 &&
                             (cfg.cc_major >= 8) &&
                             (cfg.max_optin_smem >= q6k_sm86::SMEM_T8_BYTES);

    for (int t_off = 0; t_off < T; t_off += 8) {
        const int t_cur = std::min(8, T - t_off);
        const block_q8_1* X_sub = X + static_cast<size_t>(t_off) * nb_q8;
        float*            Y_sub = Y + static_cast<size_t>(t_off) * N;

        if (use_fast_2k) {
            if (t_cur <= 4) {
                q6k_sm86::q6_k_lmhead_k2048_kernel<4>
                    <<<grid, q6k_sm86::THREADS, q6k_sm86::SMEM_T4_BYTES, stream>>>(
                        W, X_sub, Y_sub, N, t_cur);
            } else {
                q6k_sm86::q6_k_lmhead_k2048_kernel<8>
                    <<<grid, q6k_sm86::THREADS, q6k_sm86::SMEM_T8_BYTES, stream>>>(
                        W, X_sub, Y_sub, N, t_cur);
            }
        } else {
            const int smem_gen = q6k_sm86::TILE_BYTES +
                                 q6k_sm86::WARPS * 128 * static_cast<int>(sizeof(float)); // 30976 B
            q6k_sm86::q6_k_lmhead_generic_kernel<8>
                <<<grid, q6k_sm86::THREADS, smem_gen, stream>>>(
                    W, X_sub, Y_sub, N, K, t_cur);
        }
    }
    return cudaPeekAtLastError();
}

// ============================================================================
// Host wrappers (strata/kernels/q6_k_tc_head.hpp)
// ============================================================================
namespace strata {
namespace kernels {

namespace {

std::once_flag g_q6k_head_init_once;
std::once_flag g_q6k_head_log_once;
std::atomic<bool> g_q6k_head_ready{false};
bool g_q6k_head_init_ok = false;   // written under g_q6k_head_init_once, before ready is published

// Process-level env cache (the environment is fixed before serving):
// STRATA_Q6_TC_HEAD=0 is the only explicit off; unset or any other value
// keeps the feature on, subject to the device gates below.
bool q6k_tc_head_env_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q6_TC_HEAD");
        return v == nullptr || !(v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

}  // namespace

bool q6_k_tc_head_enabled() {
    if (!q6k_tc_head_env_on()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    const q6k_sm86::DeviceConfig& cfg = q6k_sm86::get_device_config(dev);
    return cfg.cc_major >= 8 && cfg.max_optin_smem >= q6k_sm86::SMEM_T8_BYTES;
}

bool init_q6_k_tc_head(int dev) {
    if (!q6k_tc_head_env_on()) return false;   // kill-switch: STRATA_Q6_TC_HEAD=0 -> zero CUDA side effects
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) return false;
    std::call_once(g_q6k_head_init_once, [dev]() {
        g_q6k_head_init_ok = q6k_sm86::init_q6_k_lmhead_sm86(dev) == cudaSuccess;
    });
    // The attribute setup is process-wide (single-GPU serving processes); the
    // capability gate mirrors the launch guards, so `ready` means exactly
    // "the kernels may run on this device".
    const q6k_sm86::DeviceConfig& cfg = q6k_sm86::get_device_config(dev);
    const bool ready = g_q6k_head_init_ok && cfg.cc_major >= 8 &&
                       cfg.max_optin_smem >= q6k_sm86::SMEM_T8_BYTES;
    g_q6k_head_ready.store(ready, std::memory_order_release);
    return ready;
}

bool try_launch_q6_k_tc_head(int head_type, const void* weights, const void* x_q8_1,
                             float* logits_out, int n_vocab, int n_embd, int n_tok,
                             cudaStream_t stream) {
    if (!q6_k_tc_head_enabled()) return false;                                  // kill-switch + device gates
    if (head_type != static_cast<int>(strata::quant::Type::Q6_K)) return false;  // Q6_K heads only
    if (n_embd != 2048) return false;                                           // the K=2048 fast path
    if (n_vocab <= 0 || n_tok <= 0) return false;
    if (weights == nullptr || x_q8_1 == nullptr || logits_out == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(weights) & 15u) != 0u) return false;        // 16 B packed rows
    if (!g_q6k_head_ready.load(std::memory_order_acquire)) return false;         // init ran pre-capture
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    const q6k_sm86::DeviceConfig& cfg = q6k_sm86::get_device_config(dev);
    if (cfg.cc_major < 8 || cfg.max_optin_smem < q6k_sm86::SMEM_T8_BYTES) return false;
    // Kernel parameter order: (N_out = n_vocab, K_in = n_embd, T = n_tok).
    if (launch_q6_k_x_q8_1_sm86(static_cast<const block_q6_K*>(weights),
                                static_cast<const block_q8_1*>(x_q8_1),
                                logits_out, n_vocab, n_embd, n_tok, stream) != cudaSuccess)
        return false;
    std::call_once(g_q6k_head_log_once, []() {
        std::fprintf(stderr, "[q6_k_tc_head] active (sm80+ in-place Q6_K x Q8_1, evict_first)\n");
        std::fflush(stderr);
    });
    return true;
}

}  // namespace kernels
}  // namespace strata