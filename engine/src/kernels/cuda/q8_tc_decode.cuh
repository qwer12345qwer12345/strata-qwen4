#pragma once
// ============================================================================
// q8_tc_decode.cuh - Ampere (sm_80)+ PRODUCTION single-header Q8_0 x Q8_1 multi-proj GEMM
// for decode (T=1..8). Generalized across SM count: every launch grid is derived
// from the runtime cudaDevAttrMultiProcessorCount (cached once in init), with
// per-projection Bresenham CTA allocation and per-kernel row-count guards so
// small-SM cards never overflow SMEM. At sm==70 the grids degrade exactly to the
// tuned reference values.
//
// Kernels:
//   q8_tc_k2048_bm16_multi_kernel   K=2048 fused multi-proj (BM=16, whole-tile W)
//   q8_tc_k2048_bm8_multi_kernel    K=2048 fused multi-proj (BM=8, per-row W)
//   q8_tc_k4096_bm16_kernel         K=4096 single-proj (BM=16)
//   q8_tc_k512_w8_kernel            K=512  single-proj (w8)
//   q8_tc_shexp_gu_swiglu_fp16_kernel  shared-expert gate+up+SwiGLU -> FP16 H[T,N]
//   q8_tc_shexp_down_hmma_kernel    shared-expert down (HMMA) from FP16 H
//   q8_tc_k4096_bm8_kernel / q8_tc_axbw_nosk_* / q8_tc_fallback_kernel  fallbacks
//
// Hard contract: 0 workspace, no atomics, no runtime configuration inside launch,
// CUDA-graph safe, bitwise deterministic, Y regions disjoint. Call
// init_q8_tc_decode() once per device BEFORE any graph capture.
// ============================================================================
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>
#include <climits>

struct Q8MultiProjDesc {
    int num_proj;        // 1, 2, or 3
    const void* W[3];    // each 16B-aligned block_q8_0[N[i], K/32]
    float* Y[3];         // each independent float[T, N[i]]
    int N[3];
};



namespace q8_tc_decode {

using u8  = unsigned char;
using u32 = unsigned int;

struct alignas(2) Q8_0 { __half d; int8_t qs[32]; };
struct alignas(4) Q8_1 { __half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q8_0) == 34 && offsetof(Q8_0, qs) == 2, "Q8_0 ABI");
static_assert(sizeof(Q8_1) == 36 && offsetof(Q8_1, qs) == 4, "Q8_1 ABI");

static constexpr int NUM_SMS         = 70;
static constexpr int BLOCK_THREADS   = 256;
static constexpr int BK_BLOCKS       = 16;
static constexpr int SLICE_BYTES     = 544;   // 16 blocks * 34 B
static constexpr int SLICE_U4        = 34;    // 544 / 16
static constexpr int SMEM_STRIDE     = 560;   // 544 + 16 B padding (bank spread)
static constexpr int STAGE_BYTES_BM8 = 8 * SMEM_STRIDE;        // 4480
static constexpr int SRED_BYTES_BM8  = 7 * 32 * 8;             // 1792
static constexpr int SMEM_TOTAL_BM8  = 3 * STAGE_BYTES_BM8 + SRED_BYTES_BM8; // 15232
static constexpr int ROW_BYTES_K2048  = 64 * 34;   // 2176
static constexpr int ROW_BYTES_K4096  = 128 * 34;  // 4352
static constexpr int X_ROW_BYTES_K2048 = 64 * 36;  // 2304
static constexpr int X_ROW_BYTES_K4096 = 128 * 36; // 4608
static constexpr uint32_t MAGIC_U = 0x4B400000u;   // 1.5 * 2^23

// ---------------------------------------------------------------------------
// Low-level helpers.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void cp_async_cg16_l2_128(uint32_t smem_addr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
    );
#else
    (void)smem_addr; (void)gmem_ptr;
#endif
}

// 4 B cp.async (ca): X blocks are 36 B (not 16 B aligned), so per-slice X
// staging uses 4 B chunks (X is only guaranteed 4 B aligned). Merged across
// the warp (consecutive global addresses within a token-slice).
__device__ __forceinline__ void cp_async_ca4_u(uint32_t smem_addr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    (void)smem_addr; (void)glob_ptr;
#endif
}

__device__ __forceinline__ void cp_async_commit_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ uint32_t lds_u32(uint32_t smem_addr) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(smem_addr));
    return v;
}

// X reads with the L1::evict_last hint: keeps the shared X working set
// L1-resident against streaming traffic.
__device__ __forceinline__ uint32_t ldg_u32_evict_last(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.nc.L1::evict_last.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint16_t ldg_u16_evict_last(const uint16_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint16_t v;
    asm volatile("ld.global.nc.L1::evict_last.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

// Exact biased int -> float: input in [0x4B400000-524288, 0x4B400000+524288].
__device__ __forceinline__ float magic_i2f(int biased) {
    float r;
    asm("add.rn.f32 %0, %1, 0fCB400000;\n"
        : "=f"(r)
        : "f"(__int_as_float(biased)));
    return r;
}

// Core MMA pair: two m8n8k16 pieces of the SAME q8_0 block. The first MMA
// folds the magic bias straight into its C operand (=&r prevents aliasing
// with the input); the second accumulates onto {d0, d1}. Result = exact
// int32 dot32 + 0x4B400000, bit-identical to the m16n8k32 c0/c1 outputs
// (integer sums are exact and order-independent), minus two dead registers.
__device__ __forceinline__ void mma8x2_s8_magic(
    uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi,
    int& d0, int& d1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%4, %4};\n"
        : "=&r"(d0), "=&r"(d1)
        : "r"(a_lo), "r"(b_lo), "r"(MAGIC_U));
    asm(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a_hi), "r"(b_hi));
#else
    d0 = d1 = static_cast<int>(MAGIC_U);
    (void)a_lo; (void)a_hi; (void)b_lo; (void)b_hi;
#endif
}

// Single m16n8k32 form with duplicated A rows 8..15; c2/c3 dead.
__device__ __forceinline__ void mma_m16n8k32_s8_magic(
    int& c0, int& c1, int& c2, int& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
        : "=&r"(c0), "=&r"(c1), "=&r"(c2), "=&r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(MAGIC_U)
    );
#else
    c0 = c1 = c2 = c3 = static_cast<int>(MAGIC_U);
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// BM=8 pair compute: one SMEM-resident W row pair (two 34 B blocks) against
// two X blocks held in registers. d0/d1 (token cols 2t / 2t+1) accumulate
// into acc0/acc1 scaled by the W/X half scales. M8=1 -> 2x m8n8k16,
// M8=0 -> the single m16n8k32 form.
template <int M8>
__device__ __forceinline__ void compute_pair_bm8(
    uint32_t p_addr, int t, int lane_base,
    uint32_t b0_ev, uint32_t b1_ev,
    uint32_t b0_od, uint32_t b1_od,
    uint32_t dx_pair,
    float& acc0, float& acc1)
{
    const uint32_t lo0 = lds_u32(p_addr + 0u);
    const uint32_t lo1 = lds_u32(p_addr + 4u);
    const uint32_t hi0 = lds_u32(p_addr + 16u);
    const uint32_t hi1 = lds_u32(p_addr + 20u);

    const uint32_t d0_src = __shfl_sync(0xffffffffu, lo0, lane_base);
    const uint32_t d1_src = __shfl_sync(0xffffffffu, hi1, lane_base + 3);
    const uint32_t a0_ev  = __funnelshift_r(lo0, lo1, 16);
    const uint32_t a2_ev  = __funnelshift_r(hi0, hi1, 16);

    const uint16_t my_dw_h = (t & 1) ? static_cast<uint16_t>(d1_src >> 16)
                                     : static_cast<uint16_t>(d0_src & 0xFFFFu);
    const float    my_dw_f = __half2float(__ushort_as_half(my_dw_h));

    const uint16_t my_dx_h = (t & 1) ? static_cast<uint16_t>(dx_pair >> 16)
                                     : static_cast<uint16_t>(dx_pair & 0xFFFFu);
    const float    my_dx_f = __half2float(__ushort_as_half(my_dx_h));

#if M8
    int d0, d1;
    mma8x2_s8_magic(a0_ev, a2_ev, b0_ev, b1_ev, d0, d1);
    {
        const float dw  = __shfl_sync(0xffffffffu, my_dw_f, lane_base);
        const float dx0 = __shfl_sync(0xffffffffu, my_dx_f, 8 * t);
        const float dx1 = __shfl_sync(0xffffffffu, my_dx_f, 8 * t + 4);
        acc0 = __fmaf_rn(magic_i2f(d0), dw * dx0, acc0);
        acc1 = __fmaf_rn(magic_i2f(d1), dw * dx1, acc1);
    }

    const uint32_t a0_od = lds_u32(p_addr + 36u);
    const uint32_t a2_od = lds_u32(p_addr + 52u);
    mma8x2_s8_magic(a0_od, a2_od, b0_od, b1_od, d0, d1);
    {
        const float dw  = __shfl_sync(0xffffffffu, my_dw_f, lane_base + 1);
        const float dx0 = __shfl_sync(0xffffffffu, my_dx_f, 8 * t + 1);
        const float dx1 = __shfl_sync(0xffffffffu, my_dx_f, 8 * t + 5);
        acc0 = __fmaf_rn(magic_i2f(d0), dw * dx0, acc0);
        acc1 = __fmaf_rn(magic_i2f(d1), dw * dx1, acc1);
    }
#else
    int c0, c1, c2, c3;
    mma_m16n8k32_s8_magic(c0, c1, c2, c3, a0_ev, a0_ev, a2_ev, a2_ev, b0_ev, b1_ev);
    {
        const float dw  = __shfl_sync(0xffffffffu, my_dw_f, lane_base);
        const float dx0 = __shfl_sync(0xffffffffu, my_dx_f, 8 * t);
        const float dx1 = __shfl_sync(0xffffffffu, my_dx_f, 8 * t + 4);
        acc0 = __fmaf_rn(magic_i2f(c0), dw * dx0, acc0);
        acc1 = __fmaf_rn(magic_i2f(c1), dw * dx1, acc1);
    }

    const uint32_t a0_od = lds_u32(p_addr + 36u);
    const uint32_t a2_od = lds_u32(p_addr + 52u);
    mma_m16n8k32_s8_magic(c0, c1, c2, c3, a0_od, a0_od, a2_od, a2_od, b0_od, b1_od);
    {
        const float dw  = __shfl_sync(0xffffffffu, my_dw_f, lane_base + 1);
        const float dx0 = __shfl_sync(0xffffffffu, my_dx_f, 8 * t + 1);
        const float dx1 = __shfl_sync(0xffffffffu, my_dx_f, 8 * t + 5);
        acc0 = __fmaf_rn(magic_i2f(c0), dw * dx0, acc0);
        acc1 = __fmaf_rn(magic_i2f(c1), dw * dx1, acc1);
    }
    (void)c2; (void)c3;
#endif
}

__device__ __forceinline__ void reduce_and_store_bm8(
    float2* s_red, float acc0, float acc1,
    float* Y, int N, int T, int out_row, int col0, int col1, int lane)
{
    float r0 = acc0, r1 = acc1;
    #pragma unroll
    for (int w = 0; w < 7; ++w) {
        const float2 v = s_red[w * 32 + lane];
        r0 += v.x;
        r1 += v.y;
    }
    if (col0 < T) Y[static_cast<size_t>(col0) * N + out_row] = r0;
    if (col1 < T) Y[static_cast<size_t>(col1) * N + out_row] = r1;
}

// Unconditional slice issue (full 8-row tile; slices 0..2 of tile 0).
__device__ __forceinline__ void issue_slice_k2048_full(
    uint32_t s_dst, const uint8_t* g_w_base, int g_slice, int tid)
{
    const int tile = g_slice >> 2;
    const int s    = g_slice & 3;
    const uint8_t* g_base = g_w_base + static_cast<uint32_t>(tile * (8 * ROW_BYTES_K2048) + s * SLICE_BYTES);
    const int cp0_row = tid / SLICE_U4;
    const int cp0_col = tid - cp0_row * SLICE_U4;
    cp_async_cg16_l2_128(s_dst + static_cast<uint32_t>(cp0_row * SMEM_STRIDE + cp0_col * 16),
                         g_base + static_cast<uint32_t>(cp0_row * ROW_BYTES_K2048 + cp0_col * 16));
    if (tid < 16) {
        const uint32_t off_s = 7u * SMEM_STRIDE + static_cast<uint32_t>(18 + tid) * 16u;
        const uint32_t off_g = 7u * ROW_BYTES_K2048 + static_cast<uint32_t>(18 + tid) * 16u;
        cp_async_cg16_l2_128(s_dst + off_s, g_base + off_g);
    }
    cp_async_commit_group();
}

// Guarded slice issue with a runtime tile count (no <2>/<4> template split).
// pf_rows = valid rows of the referenced tile (8 unless last tile).
// cp0 offsets are recomputed from tid inside (constant division, few ALU) so
// they do not occupy registers across the whole pipeline loop.
__device__ __forceinline__ void issue_slice_k2048_rt(
    uint32_t s_dst, const uint8_t* g_w_base, int g_slice, int row_cnt, int n_tiles, int tid)
{
    const int tile = g_slice >> 2;
    const int s    = g_slice & 3;
    const int pf_rows = (tile < n_tiles - 1) ? 8 : (row_cnt - (n_tiles - 1) * 8);
    const uint8_t* g_base = g_w_base + static_cast<uint32_t>(tile * (8 * ROW_BYTES_K2048) + s * SLICE_BYTES);
    const int cp0_row = tid / SLICE_U4;
    if (cp0_row < pf_rows) {
        const int cp0_col = tid - cp0_row * SLICE_U4;
        cp_async_cg16_l2_128(s_dst + static_cast<uint32_t>(cp0_row * SMEM_STRIDE + cp0_col * 16),
                             g_base + static_cast<uint32_t>(cp0_row * ROW_BYTES_K2048 + cp0_col * 16));
    }
    if (tid < 16 && pf_rows == 8) {
        const uint32_t off_s = 7u * SMEM_STRIDE + static_cast<uint32_t>(18 + tid) * 16u;
        const uint32_t off_g = 7u * ROW_BYTES_K2048 + static_cast<uint32_t>(18 + tid) * 16u;
        cp_async_cg16_l2_128(s_dst + off_s, g_base + off_g);
    }
    cp_async_commit_group();
}

// K=4096 slice issue: single tile, 8 rows, row_cnt in {7, 8} guard, no
// 84-thread tail branch. cp0 offsets recomputed from tid.
__device__ __forceinline__ void issue_slice_k4096_rt(
    uint32_t s_dst, const uint8_t* g_w_base, int s, int row_cnt, int tid)
{
    const uint8_t* g_base = g_w_base + static_cast<uint32_t>(s * SLICE_BYTES);
    const int cp0_row = tid / SLICE_U4;
    if (cp0_row < row_cnt) {
        const int cp0_col = tid - cp0_row * SLICE_U4;
        cp_async_cg16_l2_128(s_dst + static_cast<uint32_t>(cp0_row * SMEM_STRIDE + cp0_col * 16),
                             g_base + static_cast<uint32_t>(cp0_row * ROW_BYTES_K4096 + cp0_col * 16));
    }
    if (tid < 16 && row_cnt == 8) {
        const uint32_t off_s = 7u * SMEM_STRIDE + static_cast<uint32_t>(18 + tid) * 16u;
        const uint32_t off_g = 7u * ROW_BYTES_K4096 + static_cast<uint32_t>(18 + tid) * 16u;
        cp_async_cg16_l2_128(s_dst + off_s, g_base + off_g);
    }
    cp_async_commit_group();
}

// ---------------------------------------------------------------------------
// BM=8 fused K=2048 multi-projection kernel.
// grid = 280 CTAs; CTA p-range [c_start[p], c_start[p]+cp[p]) belongs wholly
// to projection p. Local bijection: row_begin = floor(lc*Np/cp),
// row_end = floor((lc+1)*Np/cp); n_tiles = ceil(row_cnt/8) >= 2.
// ---------------------------------------------------------------------------

struct FusedPlan {           // 28 B, passed by value
    int c_start[3];
    int cp[3];
    int num_proj;
};

template <int M8>
__global__ __launch_bounds__(BLOCK_THREADS, 4)
void q8_tc_k2048_bm8_multi_kernel(
    const Q8MultiProjDesc d,
    const FusedPlan plan,
    const void* __restrict__ X,
    int T)
{
    __align__(16) __shared__ uint8_t s_mem[SMEM_TOTAL_BM8];
    const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(s_mem));
    float2* s_red = reinterpret_cast<float2*>(s_mem + 3 * STAGE_BYTES_BM8);

    const int cta = static_cast<int>(blockIdx.x);
    // Zero-overhead per-projection partition: one uniform branch chain, no
    // per-tile projection logic, no SMEM rows[] indirection. All struct
    // fields are read with CONSTANT indices inside the branches (runtime
    // struct indexing would force nvcc to materialize the parameters into a
    // local-memory depot and break the 0-byte-stack-frame contract).
    int p = 0;
    if (plan.num_proj > 1 && cta >= plan.c_start[1]) p = 1;
    if (plan.num_proj > 2 && cta >= plan.c_start[2]) p = 2;
    const uint8_t* w_proj;
    float* __restrict__ Y;
    int Np, cp, lc;
    if (p == 0) {
        w_proj = static_cast<const uint8_t*>(d.W[0]);
        Y = d.Y[0]; Np = d.N[0]; cp = plan.cp[0]; lc = cta - plan.c_start[0];
    } else if (p == 1) {
        w_proj = static_cast<const uint8_t*>(d.W[1]);
        Y = d.Y[1]; Np = d.N[1]; cp = plan.cp[1]; lc = cta - plan.c_start[1];
    } else {
        w_proj = static_cast<const uint8_t*>(d.W[2]);
        Y = d.Y[2]; Np = d.N[2]; cp = plan.cp[2]; lc = cta - plan.c_start[2];
    }
    // int32 is exact here: routed shapes have lc <= 279 and Np <= 8192,
    // so lc*Np <= 2.3M << 2^31. Avoids the int64-division stack frame.
    const int row_begin = (lc * Np) / cp;
    const int row_end   = ((lc + 1) * Np) / cp;
    const int row_cnt   = row_end - row_begin;
    const int n_tiles   = (row_cnt + 7) >> 3;

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp_id   = tid >> 5;
    const int lane      = tid & 31;
    const int g         = lane >> 2;
    const int t         = lane & 3;
    const int lane_base = lane & ~3;
    const uint32_t row_off = static_cast<uint32_t>(g * SMEM_STRIDE + warp_id * 68 + t * 4);

    const uint8_t* g_w_base = w_proj + static_cast<size_t>(row_begin) * ROW_BYTES_K2048;

    uint32_t s_cur = s_base;
    uint32_t s_nxt = s_base + STAGE_BYTES_BM8;
    uint32_t s_pre = s_base + 2 * STAGE_BYTES_BM8;

    issue_slice_k2048_full(s_cur, g_w_base, 0, tid);
    issue_slice_k2048_full(s_nxt, g_w_base, 1, tid);

    // REG_X: preload the whole X row pair set for this warp.
    const int g_safe = (g < T) ? g : 0;
    const uint8_t* x_row = static_cast<const uint8_t*>(X)
                         + static_cast<size_t>(g_safe) * X_ROW_BYTES_K2048;
    uint32_t bx_b0[8], bx_b1[8], bx_dx[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint8_t* xp0 = x_row + (s * BK_BLOCKS + warp_id * 2) * 36;
        const uint8_t* xp1 = xp0 + 36;
        bx_b0[2 * s + 0] = __ldg(reinterpret_cast<const uint32_t*>(xp0 + 4  + t * 4));
        bx_b1[2 * s + 0] = __ldg(reinterpret_cast<const uint32_t*>(xp0 + 20 + t * 4));
        bx_b0[2 * s + 1] = __ldg(reinterpret_cast<const uint32_t*>(xp1 + 4  + t * 4));
        bx_b1[2 * s + 1] = __ldg(reinterpret_cast<const uint32_t*>(xp1 + 20 + t * 4));
        const uint16_t d0 = __ldg(reinterpret_cast<const uint16_t*>(xp0));
        const uint16_t d1 = __ldg(reinterpret_cast<const uint16_t*>(xp1));
        bx_dx[s] = static_cast<uint32_t>(d0) | (static_cast<uint32_t>(d1) << 16);
    }

    cp_async_wait_group<1>();
    __syncthreads();
    issue_slice_k2048_full(s_pre, g_w_base, 2, tid);

    float acc0 = 0.0f, acc1 = 0.0f;

    auto run_slice = [&](int s_idx) {
        compute_pair_bm8<M8>(
            s_cur + row_off, t, lane_base,
            bx_b0[2 * s_idx + 0], bx_b1[2 * s_idx + 0],
            bx_b0[2 * s_idx + 1], bx_b1[2 * s_idx + 1],
            bx_dx[s_idx], acc0, acc1
        );
    };

    // Tiles 0 .. n_tiles-2 with continuous cross-tile prefetch (single
    // barrier section at each tile boundary).
    #pragma unroll 1
    for (int tile = 0; tile < n_tiles - 1; ++tile) {
        const int g_base_s = tile * 4;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            run_slice(s);
            if (s < 3) {
                cp_async_wait_group<1>();
                __syncthreads();
                issue_slice_k2048_rt(
                    s_cur, g_w_base, g_base_s + s + 3, row_cnt, n_tiles, tid
                );
            } else {
                if (warp_id != 0) {
                    s_red[(warp_id - 1) * 32 + lane] = make_float2(acc0, acc1);
                }
                cp_async_wait_group<1>();
                __syncthreads();
                issue_slice_k2048_rt(
                    s_cur, g_w_base, g_base_s + 6, row_cnt, n_tiles, tid
                );
                if (warp_id == 0) {
                    reduce_and_store_bm8(
                        s_red, acc0, acc1, Y, Np, T,
                        row_begin + g_base_s * 2 + g, 2 * t, 2 * t + 1, lane
                    );
                }
                acc0 = 0.0f;
                acc1 = 0.0f;
            }
            const uint32_t tmp = s_cur; s_cur = s_nxt; s_nxt = s_pre; s_pre = tmp;
        }
    }

    // Drain the last (possibly partial) tile.
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        run_slice(s);
        if (s == 0) {
            cp_async_wait_group<1>();
            __syncthreads();
            issue_slice_k2048_rt(
                s_cur, g_w_base, n_tiles * 4 - 1, row_cnt, n_tiles, tid
            );
            const uint32_t tmp = s_cur; s_cur = s_nxt; s_nxt = s_pre; s_pre = tmp;
        } else if (s == 1) {
            cp_async_wait_group<1>();
            __syncthreads();
            const uint32_t tmp = s_cur; s_cur = s_nxt; s_nxt = s_pre; s_pre = tmp;
        } else if (s == 2) {
            cp_async_wait_group<0>();
            __syncthreads();
            const uint32_t tmp = s_cur; s_cur = s_nxt; s_nxt = s_pre; s_pre = tmp;
        }
    }

    if (warp_id != 0) {
        s_red[(warp_id - 1) * 32 + lane] = make_float2(acc0, acc1);
    }
    __syncthreads();
    if (warp_id == 0) {
        const int last_rows = row_cnt - (n_tiles - 1) * 8;
        if (g < last_rows) {
            reduce_and_store_bm8(
                s_red, acc0, acc1, Y, Np, T,
                row_begin + (n_tiles - 1) * 8 + g, 2 * t, 2 * t + 1, lane
            );
        }
    }
}

// Force both MMA flavors to codegen so ptxas -v reports register use for both.
template __global__ void q8_tc_k2048_bm8_multi_kernel<0>(
    const Q8MultiProjDesc, const FusedPlan, const void*, int);
template __global__ void q8_tc_k2048_bm8_multi_kernel<1>(
    const Q8MultiProjDesc, const FusedPlan, const void*, int);

// ---------------------------------------------------------------------------
// (N=2048, K=4096). BM=8, grid=280, single tile of 8 slices,
// X read straight from L1 (no REG_X), 2x m8n8k16, SMEM 15232 B.
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(BLOCK_THREADS, 4)
void q8_tc_k4096_bm8_kernel(
    const void* __restrict__ W,
    const void* __restrict__ X,
    float* __restrict__ Y,
    int T)
{
    constexpr int N = 2048;
    const int grid_n = static_cast<int>(gridDim.x);   // dynamic grid (routing = max(4*sm, ceil(N/8)))

    __align__(16) __shared__ uint8_t s_mem[SMEM_TOTAL_BM8];
    const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(s_mem));
    float2* s_red = reinterpret_cast<float2*>(s_mem + 3 * STAGE_BYTES_BM8);

    const int cta = static_cast<int>(blockIdx.x);
    // int32 exact: cta <= 279, N = 2048.
    const int row_begin = (cta * N) / grid_n;
    const int row_end   = ((cta + 1) * N) / grid_n;
    const int row_cnt   = row_end - row_begin;   // <= 8 (guaranteed by the grid guard)

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp_id   = tid >> 5;
    const int lane      = tid & 31;
    const int g         = lane >> 2;
    const int t         = lane & 3;
    const int lane_base = lane & ~3;
    const uint32_t row_off = static_cast<uint32_t>(g * SMEM_STRIDE + warp_id * 68 + t * 4);

    const uint8_t* g_w_base = static_cast<const uint8_t*>(W)
                            + static_cast<size_t>(row_begin) * ROW_BYTES_K4096;

    uint32_t s_cur = s_base;
    uint32_t s_nxt = s_base + STAGE_BYTES_BM8;
    uint32_t s_pre = s_base + 2 * STAGE_BYTES_BM8;

    issue_slice_k4096_rt(s_cur, g_w_base, 0, row_cnt, tid);
    issue_slice_k4096_rt(s_nxt, g_w_base, 1, row_cnt, tid);

    const int g_safe = (g < T) ? g : 0;
    const uint8_t* x_row = static_cast<const uint8_t*>(X)
                         + static_cast<size_t>(g_safe) * X_ROW_BYTES_K4096
                         + warp_id * 2 * 36;

    cp_async_wait_group<1>();
    __syncthreads();
    issue_slice_k4096_rt(s_pre, g_w_base, 2, row_cnt, tid);

    float acc0 = 0.0f, acc1 = 0.0f;

    // Single tile: 8 slices, not unrolled (v2 k4096 skeleton).
    #pragma unroll 1
    for (int s = 0; s < 8; ++s) {
        const uint8_t* xp0 = x_row + s * (BK_BLOCKS * 36);
        const uint8_t* xp1 = xp0 + 36;
        const uint32_t b0_ev = __ldg(reinterpret_cast<const uint32_t*>(xp0 + 4  + t * 4));
        const uint32_t b1_ev = __ldg(reinterpret_cast<const uint32_t*>(xp0 + 20 + t * 4));
        const uint32_t b0_od = __ldg(reinterpret_cast<const uint32_t*>(xp1 + 4  + t * 4));
        const uint32_t b1_od = __ldg(reinterpret_cast<const uint32_t*>(xp1 + 20 + t * 4));
        const uint16_t d0 = __ldg(reinterpret_cast<const uint16_t*>(xp0));
        const uint16_t d1 = __ldg(reinterpret_cast<const uint16_t*>(xp1));
        const uint32_t dx_pair = static_cast<uint32_t>(d0) | (static_cast<uint32_t>(d1) << 16);

        compute_pair_bm8<1>(
            s_cur + row_off, t, lane_base,
            b0_ev, b1_ev, b0_od, b1_od, dx_pair, acc0, acc1
        );

        if (s < 5) {
            cp_async_wait_group<1>();
            __syncthreads();
            issue_slice_k4096_rt(
                s_cur, g_w_base, s + 3, row_cnt, tid
            );
            const uint32_t tmp = s_cur; s_cur = s_nxt; s_nxt = s_pre; s_pre = tmp;
        } else if (s == 5) {
            cp_async_wait_group<1>();
            __syncthreads();
            const uint32_t tmp = s_cur; s_cur = s_nxt; s_nxt = s_pre; s_pre = tmp;
        } else if (s == 6) {
            cp_async_wait_group<0>();
            __syncthreads();
            const uint32_t tmp = s_cur; s_cur = s_nxt; s_nxt = s_pre; s_pre = tmp;
        }
    }

    if (warp_id != 0) {
        s_red[(warp_id - 1) * 32 + lane] = make_float2(acc0, acc1);
    }
    __syncthreads();
    if (warp_id == 0) {
        if (g < row_cnt) {
            reduce_and_store_bm8(
                s_red, acc0, acc1, Y, N, T, row_begin + g, 2 * t, 2 * t + 1, lane
            );
        }
    }
}

// ---------------------------------------------------------------------------
// (N=2048, K=4096) BM=16 / grid=140 symmetric 3W+3X kernel.
//
// Rationale: BM=16 / grid=140 runs 2048/140 = 14..15 rows/CTA, which fills the
// m16n8k32 to 91.4% useful rows, halves the X L2 traffic vs BM=8, and grid=140
// = 2 CTAs/SM (+0.83% ideal imbalance, the 70-SM optimum). X is switched from
// the 8-way divergent __ldg to cp.async.ca into SMEM, merged with W's
// cp.async.cg into a single commit_group: zero LDG, zero STS, zero transpose
// ALU, 9 barriers.
//
// SMEM 39,408 B = 3W(3*8400) + 3X(3*4736); s_red (3584 B) reuses s_w[0] once
// slice 6 is consumed. carveout=100, launch_bounds(256,2) -> 2 CTAs/SM.
// ---------------------------------------------------------------------------

static constexpr int W_STAGE_BYTES_BM16  = 15 * SMEM_STRIDE;       // 8400
static constexpr int X_TOK_STRIDE_B      = 592;                    // 576 + 16 B pad (148 u32)
static constexpr int X_STAGE_BYTES_BM16  = 8 * X_TOK_STRIDE_B;     // 4736
static constexpr int SMEM_TOTAL_BM16     = 3 * W_STAGE_BYTES_BM16 + 3 * X_STAGE_BYTES_BM16; // 39408
static constexpr int SRED_STRIDE_BM16    = 64;                     // float2 per warp (32+32)

// W slice issue (no commit; caller commits W+X together). Flat row-major index
// across the row_cnt rows: idx0=tid covers rows 0..7, idx1=tid+256 the tail.
__device__ __forceinline__ void issue_w_k4096_bm16(
    uint32_t s_dst, const uint8_t* g_w_base, int s, int row_cnt, int tid)
{
    const uint8_t* g_base = g_w_base + static_cast<uint32_t>(s * SLICE_BYTES);
    const int r0 = tid / SLICE_U4;
    if (r0 < row_cnt) {
        const int c0 = tid - r0 * SLICE_U4;
        cp_async_cg16_l2_128(s_dst + r0 * SMEM_STRIDE + c0 * 16,
                             g_base + r0 * ROW_BYTES_K4096 + c0 * 16);
    }
    const int idx1 = tid + 256;
    const int r1 = idx1 / SLICE_U4;
    if (r1 < row_cnt) {
        const int c1 = idx1 - r1 * SLICE_U4;
        cp_async_cg16_l2_128(s_dst + r1 * SMEM_STRIDE + c1 * 16,
                             g_base + r1 * ROW_BYTES_K4096 + c1 * 16);
    }
}

// X slice issue (no commit). warp_id == token (0..7). 16 B cp.async.ca chunks:
// lanes 0..31 pull bytes 0..511, lanes 0..3 pull 512..575. src_size=0 zero-fills
// tokens >= T in hardware (no global read, no STS, no race); source pointer is
// the valid base X so the zero-fill path never faults.
__device__ __forceinline__ void issue_x_k4096_bm16(
    uint32_t s_x_dst, const uint8_t* X, int s, int T, int warp_id, int lane)
{
    const bool valid = (warp_id < T);
    const uint32_t src_size = valid ? 16u : 0u;
    const uint8_t* row = X + static_cast<uint32_t>(warp_id) * X_ROW_BYTES_K4096
                        + static_cast<uint32_t>(s) * (BK_BLOCKS * 36);
    const uint8_t* src = valid ? row : X;
    const uint32_t tok_base = s_x_dst + static_cast<uint32_t>(warp_id) * X_TOK_STRIDE_B;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(tok_base + lane * 16u), "l"(src + lane * 16), "r"(src_size));
    if (lane < 4) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(tok_base + (32u + lane) * 16u),
                        "l"(src + (32u + lane) * 16), "r"(src_size));
    }
}

// BM=16 pair compute: W row pair (r_lo=g, r_hi) from SMEM, X block pair from
// SMEM. Adapted from v2 compute_pair_bm10_l1x with X __ldg -> lds_u32; math
// (magic I2F, ds/dx half-scale FMA) is bit-identical.
__device__ __forceinline__ void compute_pair_bm16_smemx(
    uint32_t p_lo, uint32_t p_hi, uint32_t x_blk0,
    int t, int lane_base,
    float& acc0, float& acc1, float& acc2, float& acc3)
{
    const uint32_t x_my = (t & 1) ? (x_blk0 + 36u) : x_blk0;
    uint16_t my_dx_h = 0;
    if (t < 2) my_dx_h = static_cast<uint16_t>(lds_u32(x_my) & 0xFFFFu);
    const float my_dx_f = __half2float(__ushort_as_half(my_dx_h));

    uint32_t lo0 = lds_u32(p_lo + 0u);
    uint32_t lo1 = lds_u32(p_lo + 4u);
    uint32_t hi0 = lds_u32(p_lo + 16u);
    uint32_t hi1 = lds_u32(p_lo + 20u);
    const uint32_t a0_ev = __funnelshift_r(lo0, lo1, 16);
    const uint32_t a2_ev = __funnelshift_r(hi0, hi1, 16);
    const uint32_t d_lo_pack = __byte_perm(lo0, hi1, 0x7610u);

    lo0 = lds_u32(p_hi + 0u);
    lo1 = lds_u32(p_hi + 4u);
    hi0 = lds_u32(p_hi + 16u);
    hi1 = lds_u32(p_hi + 20u);
    const uint32_t a1_ev = __funnelshift_r(lo0, lo1, 16);
    const uint32_t a3_ev = __funnelshift_r(hi0, hi1, 16);
    const uint32_t d_hi_pack = __byte_perm(lo0, hi1, 0x7610u);

    const uint32_t p_d0 = __byte_perm(d_lo_pack, d_hi_pack, 0x5410u);
    const uint32_t p_d1 = __byte_perm(d_lo_pack, d_hi_pack, 0x7632u);
    const uint32_t d0_b = __shfl_sync(0xffffffffu, p_d0, lane_base);
    const uint32_t d1_b = __shfl_sync(0xffffffffu, p_d1, lane_base + 3);
    const uint32_t d_sel = (t & 2) ? d1_b : d0_b;
    const uint16_t my_dw_h = (t & 1) ? static_cast<uint16_t>(d_sel >> 16)
                                     : static_cast<uint16_t>(d_sel & 0xFFFFu);
    const float    my_dw_f = __half2float(__ushort_as_half(my_dw_h));

    const uint32_t b0_ev = lds_u32(x_blk0 + 4u + t * 4u);
    const uint32_t b1_ev = lds_u32(x_blk0 + 20u + t * 4u);
    int c0, c1, c2, c3;
    mma_m16n8k32_s8_magic(c0, c1, c2, c3, a0_ev, a1_ev, a2_ev, a3_ev, b0_ev, b1_ev);
    {
        const float dw_lo = __shfl_sync(0xffffffffu, my_dw_f, lane_base + 0);
        const float dw_hi = __shfl_sync(0xffffffffu, my_dw_f, lane_base + 1);
        const float dx0 = __shfl_sync(0xffffffffu, my_dx_f, 8 * t);
        const float dx1 = __shfl_sync(0xffffffffu, my_dx_f, 8 * t + 4);
        acc0 = __fmaf_rn(magic_i2f(c0), dw_lo * dx0, acc0);
        acc1 = __fmaf_rn(magic_i2f(c1), dw_lo * dx1, acc1);
        acc2 = __fmaf_rn(magic_i2f(c2), dw_hi * dx0, acc2);
        acc3 = __fmaf_rn(magic_i2f(c3), dw_hi * dx1, acc3);
    }

    const uint32_t a0_od = lds_u32(p_lo + 36u);
    const uint32_t a2_od = lds_u32(p_lo + 52u);
    const uint32_t a1_od = lds_u32(p_hi + 36u);
    const uint32_t a3_od = lds_u32(p_hi + 52u);
    const uint32_t b0_od = lds_u32(x_blk0 + 40u + t * 4u);
    const uint32_t b1_od = lds_u32(x_blk0 + 56u + t * 4u);
    mma_m16n8k32_s8_magic(c0, c1, c2, c3, a0_od, a1_od, a2_od, a3_od, b0_od, b1_od);
    {
        const float dw_lo = __shfl_sync(0xffffffffu, my_dw_f, lane_base + 2);
        const float dw_hi = __shfl_sync(0xffffffffu, my_dw_f, lane_base + 3);
        const float dx0 = __shfl_sync(0xffffffffu, my_dx_f, 8 * t + 1);
        const float dx1 = __shfl_sync(0xffffffffu, my_dx_f, 8 * t + 5);
        acc0 = __fmaf_rn(magic_i2f(c0), dw_lo * dx0, acc0);
        acc1 = __fmaf_rn(magic_i2f(c1), dw_lo * dx1, acc1);
        acc2 = __fmaf_rn(magic_i2f(c2), dw_hi * dx0, acc2);
        acc3 = __fmaf_rn(magic_i2f(c3), dw_hi * dx1, acc3);
    }
    (void)c2; (void)c3;
}

__global__ __launch_bounds__(BLOCK_THREADS, 2)
void q8_tc_k4096_bm16_kernel(
    const void* __restrict__ W,
    const void* __restrict__ X,
    float* __restrict__ Y,
    int T)
{
    constexpr int N = 2048;
    const int grid_n = static_cast<int>(gridDim.x);   // dynamic grid (routing = max(2*sm, ceil(N/15)))

    __align__(16) __shared__ uint8_t s_mem[SMEM_TOTAL_BM16];
    const uint32_t s_base    = static_cast<uint32_t>(__cvta_generic_to_shared(s_mem));
    const uint32_t s_x_base  = s_base + 3 * W_STAGE_BYTES_BM16;
    float2* s_red = reinterpret_cast<float2*>(s_mem);    // reuses s_w[0] (generic ptr; s_base stays for asm)

    const int cta = static_cast<int>(blockIdx.x);
    const int row_begin = (cta * N) / grid_n;
    const int row_end   = ((cta + 1) * N) / grid_n;
    const int row_cnt   = row_end - row_begin;   // <= 15 (guaranteed by the grid guard)

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp_id   = tid >> 5;
    const int lane      = tid & 31;
    const int g         = lane >> 2;
    const int t         = lane & 3;
    const int lane_base = lane & ~3;

    const uint8_t* g_w_base = static_cast<const uint8_t*>(W)
                            + static_cast<size_t>(row_begin) * ROW_BYTES_K4096;
    const uint8_t* x_g = static_cast<const uint8_t*>(X);

    // r_hi fold: 140 mod 32 == 12, 12*8 == 96 == 0 (mod 32) -> bank preserved.
    const int r_hi = (g + 8 < row_cnt) ? (g + 8) : g;
    const uint32_t r_lo_off = static_cast<uint32_t>(g * SMEM_STRIDE + warp_id * 68 + t * 4);
    const uint32_t r_hi_off = static_cast<uint32_t>(r_hi * SMEM_STRIDE + warp_id * 68 + t * 4);
    const uint32_t x_tok_off = static_cast<uint32_t>(g * X_TOK_STRIDE_B + warp_id * 72);

    int cur = 0;
    const uint8_t* Xp = x_g;

    // Prologue: slice 0 -> slot 0, slice 1 -> slot 1 (single commit_group each).
    issue_w_k4096_bm16(s_base + 0 * W_STAGE_BYTES_BM16, g_w_base, 0, row_cnt, tid);
    issue_x_k4096_bm16(s_x_base + 0 * X_STAGE_BYTES_BM16, Xp, 0, T, warp_id, lane);
    cp_async_commit_group();
    issue_w_k4096_bm16(s_base + 1 * W_STAGE_BYTES_BM16, g_w_base, 1, row_cnt, tid);
    issue_x_k4096_bm16(s_x_base + 1 * X_STAGE_BYTES_BM16, Xp, 1, T, warp_id, lane);
    cp_async_commit_group();

    cp_async_wait_group<1>();
    __syncthreads();
    issue_w_k4096_bm16(s_base + 2 * W_STAGE_BYTES_BM16, g_w_base, 2, row_cnt, tid);
    issue_x_k4096_bm16(s_x_base + 2 * X_STAGE_BYTES_BM16, Xp, 2, T, warp_id, lane);
    cp_async_commit_group();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    #pragma unroll 1
    for (int s = 0; s < 8; ++s) {
        compute_pair_bm16_smemx(
            s_base + cur * W_STAGE_BYTES_BM16 + r_lo_off,
            s_base + cur * W_STAGE_BYTES_BM16 + r_hi_off,
            s_x_base + cur * X_STAGE_BYTES_BM16 + x_tok_off,
            t, lane_base, acc0, acc1, acc2, acc3);

        if (s < 6) {
            cp_async_wait_group<1>();
            __syncthreads();
            if (s < 5) {
                issue_w_k4096_bm16(s_base + cur * W_STAGE_BYTES_BM16, g_w_base, s + 3, row_cnt, tid);
                issue_x_k4096_bm16(s_x_base + cur * X_STAGE_BYTES_BM16, Xp, s + 3, T, warp_id, lane);
                cp_async_commit_group();
            }
            cur = (cur + 1) % 3;
        } else if (s == 6) {
            cp_async_wait_group<0>();
            __syncthreads();
            cur = (cur + 1) % 3;
        }
        // s == 7: compute only; s_w[0] now fully free for s_red.
    }

    if (warp_id != 0) {
        float2* sr = s_red + (warp_id - 1) * SRED_STRIDE_BM16;
        sr[lane]       = make_float2(acc0, acc1);   // row g,    cols 2t / 2t+1
        sr[32 + lane]  = make_float2(acc2, acc3);   // row g+8,  cols 2t / 2t+1
    }
    __syncthreads();
    if (warp_id == 0) {
        const int col0 = 2 * t, col1 = 2 * t + 1;
        float r0 = acc0, r1 = acc1, r2 = acc2, r3 = acc3;
        #pragma unroll
        for (int w = 0; w < 7; ++w) {
            const float2* sr = s_red + w * SRED_STRIDE_BM16;
            r0 += sr[lane].x;       r1 += sr[lane].y;
            r2 += sr[32 + lane].x;  r3 += sr[32 + lane].y;
        }
        const int out_lo = row_begin + g;
        const int out_hi = row_begin + g + 8;
        if (col0 < T) Y[static_cast<size_t>(col0) * N + out_lo] = r0;
        if (col1 < T) Y[static_cast<size_t>(col1) * N + out_lo] = r1;
        if (g + 8 < row_cnt) {
            if (col0 < T) Y[static_cast<size_t>(col0) * N + out_hi] = r2;
            if (col1 < T) Y[static_cast<size_t>(col1) * N + out_hi] = r3;
        }
    }
}

// ---------------------------------------------------------------------------
// (K=2048) BM=16 / grid=140 full-resident-X kernel for the np2 {8192,4096} and
// np3 {8192,512,512} shapes (and single {8192}/{4096}).
//
// The +~1.7us T=1->T=8 gap traces to the prologue's 24 8-way divergent REG_X
// __ldg (T=1 coalesced on token 0, T=8 spans eight 2304B-apart token rows).
// This kernel loads the WHOLE X (8 tokens x 64 blocks x 36B) into
// SMEM ONCE in the prologue via merged cp.async.ca (5 per warp, src_size=(w<T)
// ?16:0 hardware zero-fill), solidifies it behind one wait+__syncthreads, then
// the whole 4-6 tile lifetime reads X from SMEM only (zero global X reads).
// BM=16 halves the m8n8k16 half-MMA waste / barrier count / epilogue count and
// frees the 64-reg REG_X pressure.
//
// SMEM 49,024 B = 3W(3*8960) + X(8*2320) + s_red(3584) <= 48 KiB static cap;
// 2 CTAs/SM = 98,048 B <= 100 KiB carveout. launch_bounds(256,2).
// X token stride 2320 B = 580 u32, 580%32==4 -> 8-token LDS bank-spread is
// conflict-free. W row stride 560 B (140 u32), 140%32==12, 12*8==96==0 (mod 32)
// -> r_hi fold preserves bank.
// ---------------------------------------------------------------------------

static constexpr int X_TOK_STRIDE_K2048 = 2320;                  // 2304 + 16 B pad (580 u32)
static constexpr int X_RES_BYTES_K2048  = 8 * X_TOK_STRIDE_K2048; // 18560
static constexpr int W_STAGE_BM16X      = 16 * SMEM_STRIDE;       // 8960
static constexpr int W_RES_BM16X        = 3 * W_STAGE_BM16X;      // 26880
static constexpr int SRED_BM16X_BYTES   = 7 * 64 * 8;             // 3584
static constexpr int SMEM_TOTAL_BM16X   = W_RES_BM16X + X_RES_BYTES_K2048 + SRED_BM16X_BYTES; // 49024

// W slice issue for one (tile,slice): 16 rows x 34 u32 = 544 u32, 3 passes.
// Invalid rows (r >= row_cnt_tile, partial last tile) fold to row 0 (never OOB,
// never uninitialised); the epilogue guards them out.
__device__ __forceinline__ void issue_w_bm16x(
    uint32_t s_dst, const uint8_t* slice_base, int row_cnt_tile, int tid)
{
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int idx = tid + k * 256;
        if (idx < 16 * SLICE_U4) {                 // 544
            const int r = idx / SLICE_U4;
            const int c = idx - r * SLICE_U4;
            const int r_src = (r < row_cnt_tile) ? r : 0;
            cp_async_cg16_l2_128(s_dst + r * SMEM_STRIDE + c * 16,
                                 slice_base + r_src * ROW_BYTES_K2048 + c * 16);
        }
    }
}

// Full-resident X issue: warp_id == token (0..7). 2304 B = 144 u32 via 5
// cp.async.ca (16 B each): u4 = i*32+lane, i<5, guard u4<144. src_size=0
// zero-fills tokens >= T in hardware (valid base X, no fault, no race).
__device__ __forceinline__ void issue_x_full_bm16x(
    uint32_t s_x_base, const uint8_t* X, int T, int warp_id, int lane)
{
    const bool valid = (warp_id < T);
    const uint32_t src_size = valid ? 16u : 0u;
    const uint8_t* row = X + static_cast<uint32_t>(warp_id) * X_ROW_BYTES_K2048;
    const uint8_t* src = valid ? row : X;
    const uint32_t dst_base = s_x_base + static_cast<uint32_t>(warp_id) * X_TOK_STRIDE_K2048;
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        const int u4 = i * 32 + lane;
        if (u4 < 144) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(dst_base + u4 * 16u), "l"(src + u4 * 16), "r"(src_size));
        }
    }
}

// Whole-tile bm16x variant (Np % 16 == 0): reuses every bm16x helper, only the
// tile split changes: Tp = Np >> 4 whole tiles, no tail tile / r_hi fold /
// epilogue guard.
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void q8_tc_k2048_bm16_multi_kernel(const Q8MultiProjDesc d, const FusedPlan plan, const void* __restrict__ X, int T){
    __align__(16) __shared__ uint8_t s_mem[SMEM_TOTAL_BM16X];
    const uint32_t s_base=static_cast<uint32_t>(__cvta_generic_to_shared(s_mem));
    const uint32_t s_x_base=s_base+W_RES_BM16X;
    float2* s_red=reinterpret_cast<float2*>(s_mem+W_RES_BM16X+X_RES_BYTES_K2048);
    int p=0;
    if(plan.num_proj>1&&static_cast<int>(blockIdx.x)>=plan.c_start[1])p=1;
    if(plan.num_proj>2&&static_cast<int>(blockIdx.x)>=plan.c_start[2])p=2;
    const uint8_t* w_proj; float* __restrict__ Y; int Np,cp,lc;
    if(p==0){w_proj=static_cast<const uint8_t*>(d.W[0]);Y=d.Y[0];Np=d.N[0];cp=plan.cp[0];lc=static_cast<int>(blockIdx.x)-plan.c_start[0];}
    else if(p==1){w_proj=static_cast<const uint8_t*>(d.W[1]);Y=d.Y[1];Np=d.N[1];cp=plan.cp[1];lc=static_cast<int>(blockIdx.x)-plan.c_start[1];}
    else{w_proj=static_cast<const uint8_t*>(d.W[2]);Y=d.Y[2];Np=d.N[2];cp=plan.cp[2];lc=static_cast<int>(blockIdx.x)-plan.c_start[2];}
    const int Tp=Np>>4;
    const int tile_begin=(lc*Tp)/cp;
    const int tile_end=((lc+1)*Tp)/cp;
    const int row_begin=tile_begin*16;
    const int row_cnt=(tile_end-tile_begin)*16;
    const int n_tiles=tile_end-tile_begin;
    const int total_slices=n_tiles*4;
    const int tid=static_cast<int>(threadIdx.x),warp_id=tid>>5,lane=tid&31,g=lane>>2,t=lane&3,lane_base=lane&~3;
    const uint8_t* g_w_base=w_proj+static_cast<size_t>(row_begin)*ROW_BYTES_K2048;
    const uint8_t* x_g=static_cast<const uint8_t*>(X);
    issue_x_full_bm16x(s_x_base,x_g,T,warp_id,lane);cp_async_commit_group();
    issue_w_bm16x(s_base,g_w_base,16,tid);cp_async_commit_group();
    issue_w_bm16x(s_base+W_STAGE_BM16X,g_w_base+1*SLICE_BYTES,16,tid);cp_async_commit_group();
    cp_async_wait_group<1>();__syncthreads();
    issue_w_bm16x(s_base+2*W_STAGE_BM16X,g_w_base+2*SLICE_BYTES,16,tid);cp_async_commit_group();
    float acc0=0,acc1=0,acc2=0,acc3=0;
    #pragma unroll 1
    for(int gg=0;gg<total_slices;++gg){
        const int slot=gg%3,tile=gg>>2,s=gg&3;
        const int r_hi=g+8;
        const bool tile_end=(s==3),last=(gg==total_slices-1);
        if(last){cp_async_wait_group<0>();__syncthreads();}
        const uint32_t s_w_cur=s_base+slot*W_STAGE_BM16X;
        const uint32_t p_lo=s_w_cur+g*SMEM_STRIDE+warp_id*68+t*4;
        const uint32_t p_hi=s_w_cur+r_hi*SMEM_STRIDE+warp_id*68+t*4;
        const uint32_t x_blk0=s_x_base+g*X_TOK_STRIDE_K2048+(s*16+warp_id*2)*36;
        compute_pair_bm16_smemx(p_lo,p_hi,x_blk0,t,lane_base,acc0,acc1,acc2,acc3);
        if(tile_end&&warp_id!=0){float2* sr=s_red+(warp_id-1)*64;sr[lane]=make_float2(acc0,acc1);sr[32+lane]=make_float2(acc2,acc3);}
        if(!last)cp_async_wait_group<1>();
        __syncthreads();
        if(tile_end&&warp_id==0){
            const int col0=2*t,col1=2*t+1;
            float r0=acc0,r1=acc1,r2=acc2,r3=acc3;
            #pragma unroll
            for(int w=0;w<7;++w){const float2* sr=s_red+w*64;r0+=sr[lane].x;r1+=sr[lane].y;r2+=sr[32+lane].x;r3+=sr[32+lane].y;}
            const int base_row=row_begin+tile*16,out_lo=base_row+g,out_hi=base_row+g+8;
            if(col0<T)Y[static_cast<size_t>(col0)*Np+out_lo]=r0;
            if(col1<T)Y[static_cast<size_t>(col1)*Np+out_lo]=r1;
            if(col0<T)Y[static_cast<size_t>(col0)*Np+out_hi]=r2;
            if(col1<T)Y[static_cast<size_t>(col1)*Np+out_hi]=r3;
        }
        if(tile_end){acc0=0;acc1=0;acc2=0;acc3=0;}
        if(gg+3<total_slices){
            const int nt=(gg+3)>>2,ss=(gg+3)&3;
            const uint8_t* sl_base=g_w_base+nt*(16*ROW_BYTES_K2048)+ss*SLICE_BYTES;
            issue_w_bm16x(s_base+slot*W_STAGE_BM16X,sl_base,16,tid);cp_async_commit_group();
        }
    }
}

// ---------------------------------------------------------------------------
// (N=2048, K=512) 256-thr / 8-warp single-shot.
// grid=128 -> exactly 16 rows/CTA (0 dead compute, 0 row guard). 8 warps each
// own one even/odd block pair (warp_id*2, +1) = 16 blocks (K=512) in one shot.
// W cp.async.cg.L2::128B + X cp.async.ca (src_size zero-fill) share ONE
// commit_group -> single wait_group<0> + __syncthreads(). Coalesced X (warp=tok,
// 2 cp.async.ca) kills the 8-way divergent REG_X read. Epilogue: separate s_red
// + warp0 fixed-order reduce + plain store. 2 __syncthreads() total.
// ---------------------------------------------------------------------------

constexpr int ROW_BYTES_K512     = 16 * 34;               // 544
constexpr int X_ROW_BYTES_K512   = 16 * 36;               // 576
constexpr int X_TOK_STRIDE_K512  = 16 * 36 + 16;          // 592 (576 + 16 pad)
constexpr int W_RES_K512         = 16 * SMEM_STRIDE;      // 8960
constexpr int X_RES_K512         = 8 * X_TOK_STRIDE_K512; // 4736
constexpr int SRED_K512          = 7 * 64 * (int)sizeof(float2); // 3584
constexpr int SMEM_TOTAL_K512    = W_RES_K512 + X_RES_K512 + SRED_K512; // 17280

__global__ __launch_bounds__(BLOCK_THREADS, 2)
void q8_tc_k512_w8_kernel(
    const uint8_t* __restrict__ W,
    const Q8_1* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int T,
    const float* gate_logit = nullptr)   // optional inline sigmoid(gate_logit[tok]) scale; nullptr = pure fp32 out
{
    __align__(16) __shared__ uint8_t s_mem[SMEM_TOTAL_K512];
    const uint32_t s_base   = static_cast<uint32_t>(__cvta_generic_to_shared(s_mem));
    const uint32_t s_x_base = s_base + W_RES_K512;
    float2* s_red = reinterpret_cast<float2*>(s_mem + W_RES_K512 + X_RES_K512);

    const int row_begin = static_cast<int>(blockIdx.x) * 16;   // N=2048, grid=128

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp_id   = tid >> 5;
    const int lane      = tid & 31;
    const int g         = lane >> 2;
    const int t         = lane & 3;
    const int lane_base = lane & ~3;

    const uint8_t* g_w_base = W + static_cast<size_t>(row_begin) * ROW_BYTES_K512;

    // Prologue: W (cp.async.cg, 16 rows x 34 u4 = 544) + X (cp.async.ca,
    // warp=tok, 576 B via 2 cp.async.ca), ONE commit_group.
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int idx = tid + k * 256;
        if (idx < 16 * 34) {
            const int r = idx / 34;
            const int c = idx - r * 34;
            cp_async_cg16_l2_128(s_base + r * SMEM_STRIDE + c * 16,
                                 g_w_base + r * ROW_BYTES_K512 + c * 16);
        }
    }
    {
        const bool valid = (warp_id < T);
        const uint32_t src_size = valid ? 16u : 0u;
        const uint8_t* row = reinterpret_cast<const uint8_t*>(X)
                           + static_cast<uint32_t>(warp_id) * X_ROW_BYTES_K512;
        const uint8_t* src = valid ? row : reinterpret_cast<const uint8_t*>(X);
        const uint32_t dst_base = s_x_base
                            + static_cast<uint32_t>(warp_id) * X_TOK_STRIDE_K512;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(dst_base + lane * 16u), "l"(src + lane * 16), "r"(src_size));
        if (lane < 4) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(dst_base + 512u + lane * 16u),
                            "l"(src + 512 + lane * 16), "r"(src_size));
        }
    }
    cp_async_commit_group();
    cp_async_wait_group<0>();
    __syncthreads();

    // MMA: each warp owns block pair (warp_id*2, +1); W rows g (lo) / g+8 (hi).
    const int r_hi = (g + 8 < 16) ? (g + 8) : g;
    const uint32_t p_lo = s_base + g * SMEM_STRIDE + warp_id * 68 + t * 4;
    const uint32_t p_hi = s_base + r_hi * SMEM_STRIDE + warp_id * 68 + t * 4;
    const uint32_t x_blk0 = s_x_base + g * X_TOK_STRIDE_K512 + warp_id * 72;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    compute_pair_bm16_smemx(p_lo, p_hi, x_blk0, t, lane_base,
                            acc0, acc1, acc2, acc3);

    // Epilogue: s_red (separate region), warp0 fixed-order reduce + plain store.
    if (warp_id != 0) {
        float2* sr = s_red + (warp_id - 1) * 64;
        sr[lane]      = make_float2(acc0, acc1);
        sr[32 + lane] = make_float2(acc2, acc3);
    }
    __syncthreads();
    if (warp_id == 0) {
        float r0 = acc0, r1 = acc1, r2 = acc2, r3 = acc3;
        #pragma unroll
        for (int w = 0; w < 7; ++w) {
            const float2* sr = s_red + w * 64;
            r0 += sr[lane].x;       r1 += sr[lane].y;
            r2 += sr[32 + lane].x;  r3 += sr[32 + lane].y;
        }
        const int col0 = 2 * t, col1 = 2 * t + 1;
        const int out_lo = row_begin + g;
        const int out_hi = row_begin + g + 8;
        float gs0 = 1.0f, gs1 = 1.0f;
        if (gate_logit != nullptr) {   // launch_sigmoid_scale_rows exact formula (kernel B verified);
            if (col0 < T) gs0 = __fdividef(1.0f, 1.0f + __expf(-gate_logit[col0]));   // r*1.0f==r bitwise for finite
            if (col1 < T) gs1 = __fdividef(1.0f, 1.0f + __expf(-gate_logit[col1]));
        }
        if (col0 < T) Y[static_cast<size_t>(col0) * N + out_lo] = r0 * gs0;
        if (col1 < T) Y[static_cast<size_t>(col1) * N + out_lo] = r1 * gs1;
        if (col0 < T) Y[static_cast<size_t>(col0) * N + out_hi] = r2 * gs0;
        if (col1 < T) Y[static_cast<size_t>(col1) * N + out_hi] = r3 * gs1;
    }
}

// ===========================================================================
// Kernel A -- Shared Expert gate/up + SwiGLU fusion (T<=8).
//   W_gate(512,2048) . x  +  W_up(512,2048) . x  --SwiGLU-->  fp32 H[T,512].
//   Replaces the axbw_nosk_k2048 + native_swiglu(_quantize) front chain.
//   grid=128 (4 out rows/CTA, r0 = cta*4), block=256 (8 warps).
//   3-stage W (s_w[3][8][SMEM_STRIDE]) + 3-stage X (s_x[3][8][X_TOK_STRIDE_B],
//   per-slice, warp_id==tok cp.async.ca with src_size=0 zero-fill for tok>=T).
//   K=2048 -> 4 slices; hot loop = 2x m8n8k16 (compute_pair_bm8<1>);
//   exactly 5 __syncthreads(); last slice uses wait_group<0> (drain-race free).
//   s_red[8][8][8] (2048 B): all 8 warps STS.64, warp0 reduces gate/up in
//   registers + SwiGLU epilogue (zero extra barrier). SMEM 29696 B -> 2 CTA/SM.
// ===========================================================================
static constexpr int W_STAGE_SH     = 8 * SMEM_STRIDE;        // 4480
static constexpr int X_STAGE_SH     = 8 * X_TOK_STRIDE_B;     // 4736
static constexpr int SRED_SH_FLOATS = 8 * 8 * 8;              // 512
static constexpr int SMEM_TOTAL_SH  = 3 * W_STAGE_SH + 3 * X_STAGE_SH
                                      + SRED_SH_FLOATS * 4;   // 29696

// W slice issue: SMEM rows 0..3 = W_gate[r0..r0+3], rows 4..7 = W_up[r0..r0+3].
// 8 rows * 34 u4 = 272 u4; contiguous 16 B chunks -> identical SMEM W layout as
// the fused kernel's issue_slice, so compute_pair_bm8's fragment reads stay valid.
__device__ __forceinline__ void issue_w_shexp_gu(
    uint32_t s_dst, const uint8_t* Wg, const uint8_t* Wu, int r0, int s, int tid)
{
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 256;
        if (idx < 8 * SLICE_U4) {
            const int r = idx / SLICE_U4;            // 0..7
            const int c = idx - r * SLICE_U4;        // 0..33
            const uint8_t* src = (r < 4)
                ? (Wg + static_cast<uint32_t>(r0 + r) * ROW_BYTES_K2048)
                : (Wu + static_cast<uint32_t>(r0 + r - 4) * ROW_BYTES_K2048);
            cp_async_cg16_l2_128(s_dst + static_cast<uint32_t>(r * SMEM_STRIDE + c * 16),
                                 src + static_cast<uint32_t>(s * SLICE_BYTES + c * 16));
        }
    }
}

// X slice issue (no commit). warp_id == token (0..7). 576 B = 36 x 16 B chunks:
// lanes 0..31 pull bytes 0..511, lanes 0..3 pull 512..575. src_size=0 zero-fills
// tokens >= T in hardware (valid base X, no fault, no race).
__device__ __forceinline__ void issue_x_shexp_gu(
    uint32_t s_x_dst, const uint8_t* X, int s, int T, int warp_id, int lane)
{
    const bool valid = (warp_id < T);
    const uint32_t src_size = valid ? 16u : 0u;
    const uint8_t* row = X + static_cast<uint32_t>(warp_id) * X_ROW_BYTES_K2048
                        + static_cast<uint32_t>(s) * (BK_BLOCKS * 36);
    const uint8_t* src = valid ? row : X;
    const uint32_t tok_base = s_x_dst + static_cast<uint32_t>(warp_id) * X_TOK_STRIDE_B;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(tok_base + lane * 16u), "l"(src + lane * 16), "r"(src_size));
    if (lane < 4) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(tok_base + (32u + lane) * 16u),
                        "l"(src + (32u + lane) * 16), "r"(src_size));
    }
}

// ---------------------------------------------------------------------------
// (512,2048) small-N kernels: the axbw_nosk_k2048 essence, wrapped in a
// guarded 8-row tile loop with per-projection CTA partition (and an optional
// reversed local index). 0 workspace, 0-SMEM-X, evict_last X.
// ---------------------------------------------------------------------------

struct SmallPlan {           // 44 B, passed by value
    int cta_start[3];
    int cp[3];
    int num_proj;
    unsigned reverse_mask;   // bit p: lc = cp[p]-1 - (cta - cta_start[p])
};

// Small-kernel helpers (shared by the nosk kernels).
__device__ __forceinline__ float unpack_half_lo(uint32_t v) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(v & 0xFFFFu)));
}
__device__ __forceinline__ float unpack_half_hi(uint32_t v) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(v >> 16)));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(glob_ptr));
#else
    (void)smem_ptr; (void)glob_ptr;
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s8_small(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(MAGIC_U));
#endif
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
}

__device__ __forceinline__ void load_x_4blks(
    uint32_t x_b0[4], uint32_t x_b1[4], float x_dx[4],
    const Q8_1* x_row, int x_tok_ok, int t)
{
    if (x_tok_ok) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t* xq = reinterpret_cast<const uint32_t*>(x_row[b].qs);
            x_b0[b] = ldg_u32_evict_last(xq + t);
            x_b1[b] = ldg_u32_evict_last(xq + 4 + t);
        }
        if (t == 0) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint16_t hbits = ldg_u16_evict_last(
                    reinterpret_cast<const uint16_t*>(&x_row[b].ds.x));
                x_dx[b] = __half2float(__ushort_as_half(hbits));
            }
        } else {
            #pragma unroll
            for (int b = 0; b < 4; ++b) x_dx[b] = 0.0f;
        }
    } else {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            x_b0[b] = 0u;
            x_b1[b] = 0u;
            x_dx[b] = 0.0f;
        }
    }
}

// A-operand = X (rows = tokens), B-operand = W (cols = W rows within tile).
// Only f0/f1 (W rows 2t, 2t+1 for token groupID) are consumed.
__device__ __forceinline__ void mma_4blks_axbw(
    float& f0, float& f1,
    const uint32_t* pb, const uint32_t* pd0, const uint32_t* pd1,
    const uint32_t xa0[4], const uint32_t xa2[4], const float xdx[4],
    int lane, int t)
{
    const int src_dx = lane & ~3;

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        uint32_t b0, b1;
        float dw0, dw1;
        if (b == 0) {
            b0  = __funnelshift_r(pb[t],     pb[t + 1], 16);
            b1  = __funnelshift_r(pb[4 + t], pb[5 + t], 16);
            dw0 = unpack_half_lo(pd0[0]);
            dw1 = unpack_half_lo(pd1[0]);
        } else if (b == 1) {
            b0  = pb[9 + t];
            b1  = pb[13 + t];
            dw0 = unpack_half_hi(pd0[8]);
            dw1 = unpack_half_hi(pd1[8]);
        } else if (b == 2) {
            b0  = __funnelshift_r(pb[17 + t], pb[18 + t], 16);
            b1  = __funnelshift_r(pb[21 + t], pb[22 + t], 16);
            dw0 = unpack_half_lo(pd0[17]);
            dw1 = unpack_half_lo(pd1[17]);
        } else {
            b0  = pb[26 + t];
            b1  = pb[30 + t];
            dw0 = unpack_half_hi(pd0[25]);
            dw1 = unpack_half_hi(pd1[25]);
        }

        const float dx = __shfl_sync(0xffffffffu, xdx[b], src_dx);
        const float s0 = dx * dw0;
        const float s1 = dx * dw1;

        int32_t d0, d1, d2, d3;
        mma_m16n8k32_s8_small(d0, d1, d2, d3, xa0[b], 0u, xa2[b], 0u, b0, b1);

        f0 = __fmaf_rn(magic_i2f(d0), s0, f0);
        f1 = __fmaf_rn(magic_i2f(d1), s1, f1);
        (void)d2; (void)d3;
    }
}

__global__ __launch_bounds__(256, 2)
void q8_tc_axbw_nosk_k2048_kernel(
    const Q8MultiProjDesc d,
    const SmallPlan plan,
    const Q8_1* __restrict__ X,
    int T)
{
    constexpr int NB = 64;
    constexpr int ROW_BYTES = 64 * 34;

    __shared__ __align__(16) uint8_t smem_w[8][8 * 272];
    __shared__ __align__(16) float   smem_acc[8][64];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int t       = lane & 3;

    // Constant-index branch resolution (see fused kernel comment: runtime
    // struct indexing would materialize parameters into a local depot).
    int p = 0;
    if (plan.num_proj > 1 && static_cast<int>(blockIdx.x) >= plan.cta_start[1]) p = 1;
    const uint8_t* w_proj;
    float* y_proj;
    int Np, cp, lc;
    if (p == 0) {
        w_proj = static_cast<const uint8_t*>(d.W[0]);
        y_proj = d.Y[0]; Np = d.N[0]; cp = plan.cp[0];
        lc = static_cast<int>(blockIdx.x) - plan.cta_start[0];
        if (plan.reverse_mask & 1u) lc = cp - 1 - lc;
    } else {
        w_proj = static_cast<const uint8_t*>(d.W[1]);
        y_proj = d.Y[1]; Np = d.N[1]; cp = plan.cp[1];
        lc = static_cast<int>(blockIdx.x) - plan.cta_start[1];
        if (plan.reverse_mask & 2u) lc = cp - 1 - lc;
    }
    // int32 exact: lc <= 139, Np <= 512 for all routed shapes.
    const int row_begin = (lc * Np) / cp;
    const int row_end   = ((lc + 1) * Np) / cp;
    const int row_cnt   = row_end - row_begin;

    const int kp       = (warp_id + static_cast<int>(blockIdx.x)) & 7;
    const int kb_start = kp * 8;

    const int x_tok_ok = (groupID < T);
    const Q8_1* x_row = X + static_cast<size_t>(groupID) * NB + kb_start;

    for (int tile_row = row_begin; tile_row < row_begin + row_cnt; tile_row += 8) {
        const int rows_here = (row_begin + row_cnt - tile_row < 8)
                            ? (row_begin + row_cnt - tile_row) : 8;
        const uint8_t* w_base = w_proj
                              + static_cast<size_t>(tile_row) * ROW_BYTES
                              + kp * 272;

        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            const unsigned idx = static_cast<unsigned>(lane + s * 32);
            if (s < 2 || idx < 72u) {
                const unsigned r   = idx / 9u;
                const unsigned c16 = idx - r * 9u;
                if (static_cast<int>(r) < rows_here) {
                    cp_async_cg_16(smem_w[warp_id] + r * 272u + c16 * 16u,
                                   w_base + static_cast<size_t>(r) * ROW_BYTES + c16 * 16u);
                }
            }
        }
        cp_async_commit_group();

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const unsigned r   = static_cast<unsigned>(s * 4 + (lane >> 3));
            const unsigned c16 = static_cast<unsigned>(9 + (lane & 7));
            if (static_cast<int>(r) < rows_here) {
                cp_async_cg_16(smem_w[warp_id] + r * 272u + c16 * 16u,
                               w_base + static_cast<size_t>(r) * ROW_BYTES + c16 * 16u);
            }
        }
        cp_async_commit_group();

        uint32_t xa0_lo[4], xa2_lo[4];
        float xdx_lo[4];
        load_x_4blks(xa0_lo, xa2_lo, xdx_lo, x_row, x_tok_ok, t);

        cp_async_wait_group<1>();
        __syncwarp();

        uint32_t xa0_hi[4], xa2_hi[4];
        float xdx_hi[4];
        load_x_4blks(xa0_hi, xa2_hi, xdx_hi, x_row + 4, x_tok_ok, t);

        const uint32_t* pb0  = reinterpret_cast<const uint32_t*>(smem_w[warp_id] + groupID * 272);
        const uint32_t* pd00 = reinterpret_cast<const uint32_t*>(smem_w[warp_id] + (t * 2) * 272);
        const uint32_t* pd01 = reinterpret_cast<const uint32_t*>(smem_w[warp_id] + (t * 2 + 1) * 272);

        float acc0 = 0.0f, acc1 = 0.0f;
        mma_4blks_axbw(acc0, acc1, pb0, pd00, pd01, xa0_lo, xa2_lo, xdx_lo, lane, t);

        cp_async_wait_group<0>();
        __syncwarp();

        mma_4blks_axbw(acc0, acc1, pb0 + 34, pd00 + 34, pd01 + 34, xa0_hi, xa2_hi, xdx_hi, lane, t);

        reinterpret_cast<float2*>(smem_acc[kp])[lane] = make_float2(acc0, acc1);
        __syncthreads();

        if (tid < 64) {
            const float s0 = smem_acc[0][tid] + smem_acc[1][tid];
            const float s1 = smem_acc[2][tid] + smem_acc[3][tid];
            const float s2 = smem_acc[4][tid] + smem_acc[5][tid];
            const float s3 = smem_acc[6][tid] + smem_acc[7][tid];
            const float sum = (s0 + s1) + (s2 + s3);
            const int tok = tid >> 3;
            const int row = tid & 7;
            if (tok < T && row < rows_here) {
                y_proj[static_cast<size_t>(tok) * Np + tile_row + row] = sum;
            }
        }
        // Barrier: no thread may issue the next tile's cp.async (or overwrite
        // smem_acc) until every warp finished this tile's smem reads.
        __syncthreads();
    }
}

// (2048, 512): awbx_nosk<512> with grid 140, r < row_cnt guards on cp.async
// and on the output store.
__global__ __launch_bounds__(128, 2)
void q8_tc_awbx_nosk_k512_kernel(
    const uint8_t* __restrict__ W,
    const Q8_1* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int T)
{
    constexpr int NB = 16;
    constexpr int ROW_BYTES = NB * 34;
    constexpr int WARPS = 4;

    __shared__ __align__(16) uint8_t smem_w[WARPS][16 * 144];
    __shared__ __align__(16) float   smem_acc[WARPS][128];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int t       = lane & 3;

    // int32 exact: blockIdx <= 139, N <= 2048 for routed shapes.
    const int row_begin = (static_cast<int>(blockIdx.x) * N) / static_cast<int>(gridDim.x);
    const int row_end   = ((static_cast<int>(blockIdx.x) + 1) * N) / static_cast<int>(gridDim.x);
    const int row_cnt   = row_end - row_begin;   // 14 or 15 for N=2048, grid=140

    const int kp       = (warp_id + static_cast<int>(blockIdx.x)) & (WARPS - 1);
    const int kb_start = kp * 4;
    const int kb_group = kb_start >> 2;
    const int is_odd_grp = kb_group & 1;
    const int load_byte_off = (kb_group >> 1) * 272 + (is_odd_grp ? 128 : 0);
    const int shift_u32 = is_odd_grp ? 2 : 0;

    const uint8_t* w_base = W + static_cast<size_t>(row_begin) * ROW_BYTES + load_byte_off;
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        const unsigned idx = static_cast<unsigned>(lane + s * 32);
        if (s < 4 || idx < 144u) {
            const unsigned r   = idx / 9u;
            const unsigned c16 = idx - r * 9u;
            if (static_cast<int>(r) < row_cnt) {
                cp_async_cg_16(smem_w[warp_id] + r * 144u + c16 * 16u,
                               w_base + static_cast<size_t>(r) * ROW_BYTES + c16 * 16u);
            }
        }
    }
    cp_async_commit_group();

    uint32_t x_b0[4], x_b1[4];
    float x_dx[4];
    load_x_4blks(x_b0, x_b1, x_dx, X + static_cast<size_t>(groupID) * NB + kb_start,
                 groupID < T, t);

    cp_async_wait_group<0>();
    __syncwarp();

    // A-operand = W rows (groupID, groupID+8), B-operand = X token.
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(smem_w[warp_id] + groupID * 144) + shift_u32;
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(smem_w[warp_id] + (groupID + 8) * 144) + shift_u32;

    const int src_dx0 = t << 3;
    const int src_dx1 = src_dx0 | 4;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        uint32_t a0, a1, a2, a3;
        float dw0, dw1;
        if (b == 0) {
            a0  = __funnelshift_r(p0[t],     p0[t + 1], 16);
            a1  = __funnelshift_r(p1[t],     p1[t + 1], 16);
            a2  = __funnelshift_r(p0[4 + t], p0[5 + t], 16);
            a3  = __funnelshift_r(p1[4 + t], p1[5 + t], 16);
            dw0 = unpack_half_lo(p0[0]);
            dw1 = unpack_half_lo(p1[0]);
        } else if (b == 1) {
            a0  = p0[9 + t];
            a1  = p1[9 + t];
            a2  = p0[13 + t];
            a3  = p1[13 + t];
            dw0 = unpack_half_hi(p0[8]);
            dw1 = unpack_half_hi(p1[8]);
        } else if (b == 2) {
            a0  = __funnelshift_r(p0[17 + t], p0[18 + t], 16);
            a1  = __funnelshift_r(p1[17 + t], p1[18 + t], 16);
            a2  = __funnelshift_r(p0[21 + t], p0[22 + t], 16);
            a3  = __funnelshift_r(p1[21 + t], p1[22 + t], 16);
            dw0 = unpack_half_lo(p0[17]);
            dw1 = unpack_half_lo(p1[17]);
        } else {
            a0  = p0[26 + t];
            a1  = p1[26 + t];
            a2  = p0[30 + t];
            a3  = p1[30 + t];
            dw0 = unpack_half_hi(p0[25]);
            dw1 = unpack_half_hi(p1[25]);
        }

        const float dx0 = __shfl_sync(0xffffffffu, x_dx[b], src_dx0);
        const float dx1 = __shfl_sync(0xffffffffu, x_dx[b], src_dx1);
        const float s00 = dw0 * dx0;
        const float s01 = dw0 * dx1;
        const float s10 = dw1 * dx0;
        const float s11 = dw1 * dx1;

        int32_t d0, d1, d2, d3;
        mma_m16n8k32_s8_small(d0, d1, d2, d3, a0, a1, a2, a3, x_b0[b], x_b1[b]);

        f0 = __fmaf_rn(magic_i2f(d0), s00, f0);
        f1 = __fmaf_rn(magic_i2f(d1), s01, f1);
        f2 = __fmaf_rn(magic_i2f(d2), s10, f2);
        f3 = __fmaf_rn(magic_i2f(d3), s11, f3);
    }

    float* acc_w = smem_acc[kp];
    acc_w[(t * 2)     * 16 + groupID]     = f0;
    acc_w[(t * 2 + 1) * 16 + groupID]     = f1;
    acc_w[(t * 2)     * 16 + groupID + 8] = f2;
    acc_w[(t * 2 + 1) * 16 + groupID + 8] = f3;

    __syncthreads();

    if (tid < 128) {
        // v2 reduce_awbx_f1<4> exact association order.
        const float sum = (smem_acc[0][tid] + smem_acc[1][tid])
                        + (smem_acc[2][tid] + smem_acc[3][tid]);
        const int tok = tid >> 4;
        const int row = tid & 15;
        if (tok < T && row < row_cnt) {
            Y[static_cast<size_t>(tok) * N + row_begin + row] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// Generic deterministic per-row map_row DP4A fallback.
// Handles any descriptor: cross-projection boundaries, odd N, K%256!=0, T>8.
// ---------------------------------------------------------------------------

// 32-int8 dot of one block. W qs sits at +2 (mod-4 unaligned for odd blocks):
// aligned u32 window + funnel shift; the only possible over-read past W_end
// is the final block's tail word, rebuilt byte-wise (never OOB).
__device__ __forceinline__ int fb_block_dot(const u8* wblk, const u8* xblk, const u8* w_end) {
    const u8* q = wblk + 2;
    const uintptr_t a = reinterpret_cast<uintptr_t>(q);
    const u32* xq = reinterpret_cast<const u32*>(xblk);
    int acc = 0;
    if ((a & 3) == 0) {
        const u32* p = reinterpret_cast<const u32*>(q);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc = __dp4a(static_cast<int>(p[i]), static_cast<int>(xq[i]), acc);
        }
    } else {
        const u32* p = reinterpret_cast<const u32*>(a & ~uintptr_t(3));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            u32 lo = p[i];
            u32 hi;
            if (i < 7) {
                hi = p[i + 1];
            } else {
                const u8* hp = wblk + 32;   // q+30: 4-aligned on this branch (q itself is misaligned here)
                if (wblk + 36 <= w_end) {
                    hi = *reinterpret_cast<const u32*>(hp);
                } else {
                    hi = 0u;
                    const int rem = static_cast<int>(w_end - hp);   // 0..3
                    for (int k = 0; k < rem; ++k) hi |= static_cast<u32>(hp[k]) << (8 * k);
                }
            }
            acc = __dp4a(static_cast<int>(__funnelshift_r(lo, hi, 16)),
                         static_cast<int>(xq[i]), acc);
        }
    }
    return acc;
}

__global__ void q8_tc_fallback_kernel(
    const Q8MultiProjDesc d,
    const void* __restrict__ X,
    int nb, int T, int n_total)
{
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    for (int row = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < n_total; row += stride)
    {
        // map_row: resolve projection, local row pointer, output stride and
        // the projection's W end (bounds the fallback tail-read special case).
        const u8* w;
        float* y;
        int Nrow;
        const u8* w_end;
        if (row < d.N[0]) {
            w = static_cast<const u8*>(d.W[0]) + static_cast<size_t>(row) * nb * 34;
            y = d.Y[0] + row;
            Nrow = d.N[0];
            w_end = static_cast<const u8*>(d.W[0]) + static_cast<size_t>(d.N[0]) * nb * 34;
        } else {
            int r2 = row - d.N[0];
            if (d.num_proj >= 2 && r2 < d.N[1]) {
                w = static_cast<const u8*>(d.W[1]) + static_cast<size_t>(r2) * nb * 34;
                y = d.Y[1] + r2;
                Nrow = d.N[1];
                w_end = static_cast<const u8*>(d.W[1]) + static_cast<size_t>(d.N[1]) * nb * 34;
            } else {
                r2 -= d.N[1];
                w = static_cast<const u8*>(d.W[2]) + static_cast<size_t>(r2) * nb * 34;
                y = d.Y[2] + r2;
                Nrow = d.N[2];
                w_end = static_cast<const u8*>(d.W[2]) + static_cast<size_t>(d.N[2]) * nb * 34;
            }
        }

        const u8* x_base = static_cast<const u8*>(X);
        for (int tt = 0; tt < T; ++tt) {
            const u8* xp = x_base + static_cast<size_t>(tt) * nb * 36;
            float sum = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const u8* wblk = w + static_cast<size_t>(b) * 34;
                const u8* xblk = xp + static_cast<size_t>(b) * 36 + 4;
                const int dot = fb_block_dot(wblk, xblk, w_end);
                const float dw = __half2float(*reinterpret_cast<const __half*>(wblk));
                const float dx = __half2float(*reinterpret_cast<const __half*>(xblk - 4));
                sum = __fmaf_rn(static_cast<float>(dot), dw * dx, sum);
            }
            y[static_cast<size_t>(tt) * Nrow] = sum;
        }
    }
}


// ==================== Shared-expert FP16 chain (2 kernels) ====================
// q8_tc_shexp_gu_swiglu_fp16_kernel (fused gate+up+SwiGLU -> FP16 H) followed by
// q8_tc_shexp_down_hmma_kernel (HMMA down, reading the FP16 H directly): the
// FP16 H folds the quantization step into kernel A, dropping the separate
// quant kernel of the earlier 3-kernel chain.
__device__ __forceinline__ __half2 nh2_lo(uint32_t u4){uint32_t lo;asm("prmt.b32 %0,%1,%2,%3;":"=r"(lo):"r"(u4),"n"(0x64006400u),"n"(0x5150));uint32_t c=0xE480E480u,r;asm("add.f16x2 %0,%1,%2;":"=r"(r):"r"(lo),"r"(c));return *reinterpret_cast<__half2*>(&r);}
__device__ __forceinline__ __half2 nh2_hi(uint32_t u4){uint32_t hi;asm("prmt.b32 %0,%1,%2,%3;":"=r"(hi):"r"(u4),"n"(0x64006400u),"n"(0x5352));uint32_t c=0xE480E480u,r;asm("add.f16x2 %0,%1,%2;":"=r"(r):"r"(hi),"r"(c));return *reinterpret_cast<__half2*>(&r);}
__device__ __forceinline__ void hmma16(float&c0,float&c1,float&c2,float&c3,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3)
        :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}

// Kernel A: fused gate+up+SwiGLU -> FP16 H (grid = n_ff/4, block 256).
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void q8_tc_shexp_gu_swiglu_fp16_kernel(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                          const void* __restrict__ X, __half* __restrict__ H, int T){
    __align__(16) __shared__ uint8_t s_mem[SMEM_TOTAL_SH];
    const uint32_t s_base=static_cast<uint32_t>(__cvta_generic_to_shared(s_mem));
    const uint32_t s_x_base=s_base+3*W_STAGE_SH;
    float* s_red=reinterpret_cast<float*>(s_mem+3*W_STAGE_SH+3*X_STAGE_SH);
    const int cta=blockIdx.x,r0=cta*4,tid=threadIdx.x;
    const int warp_id=tid>>5,lane=tid&31,g=lane>>2,t=lane&3,lane_base=lane&~3;
    const uint8_t* x_g=static_cast<const uint8_t*>(X);
    const uint32_t row_off=static_cast<uint32_t>(g*SMEM_STRIDE+warp_id*68+t*4);
    issue_w_shexp_gu(s_base+0*W_STAGE_SH,Wg,Wu,r0,0,tid);issue_x_shexp_gu(s_x_base+0*X_STAGE_SH,x_g,0,T,warp_id,lane);cp_async_commit_group();
    issue_w_shexp_gu(s_base+1*W_STAGE_SH,Wg,Wu,r0,1,tid);issue_x_shexp_gu(s_x_base+1*X_STAGE_SH,x_g,1,T,warp_id,lane);cp_async_commit_group();
    cp_async_wait_group<1>();__syncthreads();
    issue_w_shexp_gu(s_base+2*W_STAGE_SH,Wg,Wu,r0,2,tid);issue_x_shexp_gu(s_x_base+2*X_STAGE_SH,x_g,2,T,warp_id,lane);cp_async_commit_group();
    float acc0=0,acc1=0;
    #pragma unroll 1
    for(int s=0;s<4;++s){const int cur=s%3;
        const uint32_t x_row=s_x_base+cur*X_STAGE_SH+static_cast<uint32_t>(g)*X_TOK_STRIDE_B;
        const uint32_t xp0=x_row+static_cast<uint32_t>(warp_id*2)*36u,xp1=xp0+36u;
        const uint32_t b0_ev=lds_u32(xp0+4u+static_cast<uint32_t>(t)*4u),b1_ev=lds_u32(xp0+20u+static_cast<uint32_t>(t)*4u);
        const uint32_t b0_od=lds_u32(xp1+4u+static_cast<uint32_t>(t)*4u),b1_od=lds_u32(xp1+20u+static_cast<uint32_t>(t)*4u);
        const uint32_t dx_pair=(lds_u32(xp0)&0xFFFFu)|((lds_u32(xp1)&0xFFFFu)<<16);
        compute_pair_bm8<1>(s_base+cur*W_STAGE_SH+row_off,t,lane_base,b0_ev,b1_ev,b0_od,b1_od,dx_pair,acc0,acc1);
        if(s==0){cp_async_wait_group<1>();__syncthreads();issue_w_shexp_gu(s_base+0*W_STAGE_SH,Wg,Wu,r0,3,tid);issue_x_shexp_gu(s_x_base+0*X_STAGE_SH,x_g,3,T,warp_id,lane);cp_async_commit_group();}
        else if(s==1){cp_async_wait_group<1>();__syncthreads();}
        else if(s==2){cp_async_wait_group<0>();__syncthreads();}}
    float2* s_red2=reinterpret_cast<float2*>(s_red);s_red2[warp_id*32+g*4+t]=make_float2(acc0,acc1);__syncthreads();
    if(warp_id==0){const int r_local=lane>>3,tok=lane&7;float gate=0,up=0;
        #pragma unroll
        for(int w=0;w<8;++w){gate+=s_red[w*64+lane];up+=s_red[w*64+32+lane];}
        if(tok<T){const float h=__fmul_rn(__fdividef(gate,__fadd_rn(1.0f,__expf(-gate))),up);
            H[static_cast<size_t>(tok)*512+r0+r_local]=__float2half_rn(fminf(fmaxf(h,-65504.0f),65504.0f));}}}

// q8_tc_shexp_down_hmma_kernel: mirrors the W unpacking of compute_pair_bm16_smemx.
constexpr int S_H_U32=264, S_H_BYTES=8*S_H_U32*4, SMEM_TOTAL_H=W_RES_K512+S_H_BYTES+SRED_K512;
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void q8_tc_shexp_down_hmma_kernel(const uint8_t* __restrict__ W, const __half* __restrict__ H,
                  float* __restrict__ Y, int N, int T, const float* __restrict__ gate_logit){
    __align__(16) __shared__ uint8_t s_mem[SMEM_TOTAL_H];
    const uint32_t s_base=static_cast<uint32_t>(__cvta_generic_to_shared(s_mem));
    const uint32_t s_h_base=s_base+W_RES_K512;
    float2* s_red=reinterpret_cast<float2*>(s_mem+W_RES_K512+S_H_BYTES);
    const int row_begin=static_cast<int>(blockIdx.x)*16;
    const int tid=threadIdx.x,warp_id=tid>>5,lane=tid&31,g=lane>>2,t=lane&3;
    const uint8_t* g_w_base=W+static_cast<size_t>(row_begin)*ROW_BYTES_K512;
    #pragma unroll
    for(int k=0;k<3;++k){const int idx=tid+k*256;if(idx<16*34){const int r=idx/34,c=idx-r*34;
        cp_async_cg16_l2_128(s_base+r*SMEM_STRIDE+c*16,g_w_base+r*ROW_BYTES_K512+c*16);}}
    {const bool valid=(warp_id<T);const uint32_t sz=valid?16u:0u;
     const __half* row=H+static_cast<uint32_t>(warp_id)*512;const uint8_t* src=reinterpret_cast<const uint8_t*>(valid?row:H);
     const uint32_t dst=s_h_base+static_cast<uint32_t>(warp_id)*S_H_U32*4;
     asm volatile("cp.async.ca.shared.global [%0],[%1],16,%2;\n"::"r"(dst+lane*16u),"l"(src+lane*16),"r"(sz));
     asm volatile("cp.async.ca.shared.global [%0],[%1],16,%2;\n"::"r"(dst+512u+lane*16u),"l"(src+512+lane*16),"r"(sz));}
    cp_async_commit_group();cp_async_wait_group<0>();__syncthreads();
    // Mirrors compute_pair_bm16_smemx: p_lo (row g) / p_hi (row g+8), block pair warp_id*68
    const int r_hi=(g+8<16)?(g+8):g;
    const uint32_t p_lo=s_base+g*SMEM_STRIDE+warp_id*68+t*4;
    const uint32_t p_hi=s_base+r_hi*SMEM_STRIDE+warp_id*68+t*4;
    const uint32_t h_row_g=s_h_base+static_cast<uint32_t>(g)*S_H_U32*4;
    // Block start (no t*4): even block's d/qs base, odd block +34
    const uint32_t bs_g=s_base+g*SMEM_STRIDE+warp_id*68;
    const uint32_t bs_h=s_base+r_hi*SMEM_STRIDE+warp_id*68;

    float tot0=0,tot1=0,tot2=0,tot3=0;
    #pragma unroll
    for(int blk=0;blk<2;++blk){
        // d_w: even block's d at bs+0 (u32 low 16 bits); odd block's d at bs+34 -> read the aligned u32[bs+32] and take its high 16 bits
        const uint32_t dwg_bits = blk ? (lds_u32(bs_g+32u)>>16) : (lds_u32(bs_g)&0xFFFFu);
        const uint32_t dwh_bits = blk ? (lds_u32(bs_h+32u)>>16) : (lds_u32(bs_h)&0xFFFFu);
        const float dwg=__half2float(__ushort_as_half((uint16_t)dwg_bits));
        const float dwh=__half2float(__ushort_as_half((uint16_t)dwh_bits));
        // W unpacking for row g / row g+8 (mirrors compute_pair_bm16_smemx)
        uint32_t q_g0,q_g1,q_h0,q_h1;  // row g half-blocks 0/1, row g+8 half-blocks 0/1 (this block's 32 qs bytes)
        if(blk==0){
            // Even block: qs at bs+2 (unaligned) -> funnelshift; half-block 0 = qs[4t..4t+3], half-block 1 = qs[16+4t..19+4t]
            uint32_t lo0=lds_u32(p_lo+0u),lo1=lds_u32(p_lo+4u),hi0=lds_u32(p_lo+16u),hi1=lds_u32(p_lo+20u);
            q_g0=__funnelshift_r(lo0,lo1,16); q_g1=__funnelshift_r(hi0,hi1,16);
            uint32_t l0=lds_u32(p_hi+0u),l1=lds_u32(p_hi+4u),h0=lds_u32(p_hi+16u),h1=lds_u32(p_hi+20u);
            q_h0=__funnelshift_r(l0,l1,16); q_h1=__funnelshift_r(h0,h1,16);
        } else {
            // Odd block: qs at bs+36 (aligned) -> direct load; half-block 0 = qs[4t..4t+3] @ bs+36+4t, half-block 1 = qs[16+4t..] @ bs+52+4t
            q_g0=lds_u32(bs_g+36u+t*4u); q_g1=lds_u32(bs_g+52u+t*4u);
            q_h0=lds_u32(bs_h+36u+t*4u); q_h1=lds_u32(bs_h+52u+t*4u);
        }
        // Each half-block feeds one HMMA; scaling per half-block is equivalent to scaling once after the block's two MMAs, since dw is shared by both half-blocks.
        #pragma unroll
        for(int hk=0;hk<2;++hk){
            uint32_t qg=hk?q_g1:q_g0, qh=hk?q_h1:q_h0;
            __half2 alo=nh2_lo(qg^0x80808080u),ahi=nh2_hi(qg^0x80808080u);
            __half2 blo=nh2_lo(qh^0x80808080u),bhi=nh2_hi(qh^0x80808080u);
            const uint32_t hb=h_row_g+((warp_id*2+blk)*16+hk*8+2*t)*4u;
            uint32_t b0,b1;asm volatile("ld.shared.v2.u32 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(hb));
            float c0=0,c1=0,c2=0,c3=0;
            hmma16(c0,c1,c2,c3,*reinterpret_cast<uint32_t*>(&alo),*reinterpret_cast<uint32_t*>(&blo),
                   *reinterpret_cast<uint32_t*>(&ahi),*reinterpret_cast<uint32_t*>(&bhi),b0,b1);
            tot0=__fmaf_rn(c0,dwg,tot0);tot1=__fmaf_rn(c1,dwg,tot1);
            tot2=__fmaf_rn(c2,dwh,tot2);tot3=__fmaf_rn(c3,dwh,tot3);
        }
    }
    if(warp_id!=0){float2* sr=s_red+(warp_id-1)*64;sr[lane]=make_float2(tot0,tot1);sr[32+lane]=make_float2(tot2,tot3);}
    __syncthreads();
    if(warp_id==0){
        float r0=tot0,r1=tot1,r2=tot2,r3=tot3;
        #pragma unroll
        for(int w=0;w<7;++w){const float2* sr=s_red+w*64;r0+=sr[lane].x;r1+=sr[lane].y;r2+=sr[32+lane].x;r3+=sr[32+lane].y;}
        const int col0=2*t,col1=2*t+1,out_lo=row_begin+g,out_hi=row_begin+g+8;
        float gs0=1,gs1=1;
        if(gate_logit!=nullptr){if(col0<T)gs0=__fdividef(1.0f,1.0f+__expf(-gate_logit[col0]));if(col1<T)gs1=__fdividef(1.0f,1.0f+__expf(-gate_logit[col1]));}
        if(col0<T)Y[static_cast<size_t>(col0)*N+out_lo]=r0*gs0;
        if(col1<T)Y[static_cast<size_t>(col1)*N+out_lo]=r1*gs1;
        if(col0<T)Y[static_cast<size_t>(col0)*N+out_hi]=r2*gs0;
        if(col1<T)Y[static_cast<size_t>(col1)*N+out_hi]=r3*gs1;
    }
}

// ===========================================================================
// Runtime generalization: dynamic sm_count adaptation + Bresenham multi-projection CTA allocation.
// g_sm_count: the MultiProcessorCount cached by init (0 = not initialized; routing falls back to the fixed reference grids).
// ===========================================================================
inline int g_sm_count = 0;

// Bresenham-allocate the grid's CTAs to the num_proj projections in proportion to W[].
// c_start[p] = projection p's first CTA, cp[p] = its CTA count. Each projection gets >= 1,
// the last absorbs the remainder, sum(cp) == grid.
// Weights W[]: bm16-multi uses whole-tile counts T_p = N_p >> 4; the bm8 kernels use row counts N_p.
inline void q8_tc_alloc_proj(int grid, const int* W, int num_proj, int* c_start, int* cp) {
    int64_t total = 0;
    for (int i = 0; i < num_proj; ++i) total += W[i];
    int used = 0;
    c_start[0] = 0;
    for (int p = 0; p < num_proj - 1; ++p) {
        int64_t cum = 0;
        for (int i = 0; i <= p; ++i) cum += W[i];
        int b = static_cast<int>((static_cast<int64_t>(grid) * cum) / total);
        int c = b - used;
        if (c < 1) c = 1;                 // each projection >= 1
        cp[p] = c;
        used += c;
        c_start[p + 1] = used;
    }
    cp[num_proj - 1] = grid - used;       // the last projection absorbs the remainder
    if (cp[num_proj - 1] < 1) cp[num_proj - 1] = 1;
}

// Dynamic grid (sm_count > 0 -> 2/4 * sm_count, else the fixed reference grid).
// bm16 / bm8(k4096) carry an s_w row-count guard: grid >= ceil(N / row cap) prevents small-SM overflow.
inline int q8_tc_grid_bm16_multi()          { return g_sm_count > 0 ? 2 * g_sm_count : 140; }
inline int q8_tc_grid_bm8()            { return g_sm_count > 0 ? 4 * g_sm_count : 280; }
inline int q8_tc_grid_bm16(int N)      { int base = g_sm_count > 0 ? 2*g_sm_count : 140; int guard = (N + 14) / 15; return base > guard ? base : guard; }
inline int q8_tc_grid_bm8_k4096(int N) { int base = g_sm_count > 0 ? 4*g_sm_count : 280; int guard = (N + 7)  / 8;  return base > guard ? base : guard; }

// Build a FusedPlan: Bresenham-allocate the grid's CTAs to the num_proj projections by weight.
// by_tile = true -> weight T_p = N_p >> 4 (bm16-multi); false -> weight N_p (bm8).
inline FusedPlan q8_tc_make_plan(int grid, const int* Np, int num_proj, bool by_tile) {
    FusedPlan pl{};
    pl.num_proj = num_proj;
    int W[3];
    for (int p = 0; p < num_proj; ++p) W[p] = by_tile ? (Np[p] >> 4) : Np[p];
    q8_tc_alloc_proj(grid, W, num_proj, pl.c_start, pl.cp);
    return pl;
}

}  // namespace q8_tc_decode

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

inline cudaError_t init_q8_tc_decode() {
    using namespace q8_tc_decode;
    cudaError_t e;
    // Cache sm_count: routing computes the grid dynamically as 2/4 * sm_count, strictly preventing small-SM overflow.
    int dev = 0;
    e = cudaGetDevice(&dev);
    if (e != cudaSuccess) return e;
    e = cudaDeviceGetAttribute(&g_sm_count, cudaDevAttrMultiProcessorCount, dev);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(q8_tc_k2048_bm8_multi_kernel<1>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 60);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(q8_tc_k2048_bm8_multi_kernel<0>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 60);
    if (e != cudaSuccess) return e;
    // NOTE: carveout 50 vs 60 for k4096 was A/B'd on-device (T=1/4/8):
    // identical medians within noise, so the literal spec value 60 is kept.
    e = cudaFuncSetAttribute(q8_tc_k4096_bm8_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout, 60);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(q8_tc_k4096_bm16_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(q8_tc_k2048_bm16_multi_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(q8_tc_axbw_nosk_k2048_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout, 50);
    if (e != cudaSuccess) return e;
    constexpr int kS5Carveout = 25;   // the k512 fallback launches grid 140
    e = cudaFuncSetAttribute(q8_tc_awbx_nosk_k512_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout, kS5Carveout);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(q8_tc_k512_w8_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout, 50);
    if (e != cudaSuccess) return e;
    return cudaSuccess;
}

inline cudaError_t launch_q8_tc_decode(
    const Q8MultiProjDesc& desc,
    const void* X,
    int K,
    int T,
    cudaStream_t stream = nullptr)
{
    using namespace q8_tc_decode;

    if (desc.num_proj < 1 || desc.num_proj > 3 || K <= 0 || (K & 31) || T < 1 || !X)
        return cudaErrorInvalidValue;
    if ((reinterpret_cast<uintptr_t>(X) & 3) != 0) return cudaErrorInvalidValue;
    int64_t total = 0;
    for (int i = 0; i < desc.num_proj; ++i) {
        if (desc.N[i] <= 0 || !desc.W[i] || !desc.Y[i]) return cudaErrorInvalidValue;
        if ((reinterpret_cast<uintptr_t>(desc.W[i]) & 15) != 0) return cudaErrorInvalidValue;
        if ((reinterpret_cast<uintptr_t>(desc.Y[i]) & 3) != 0) return cudaErrorInvalidValue;
        total += desc.N[i];
    }
    if (total > INT_MAX) return cudaErrorInvalidValue;

    const int nb = K >> 5;

    if (T <= 8) {
        if (K == 2048) {
            if (desc.num_proj == 1) {
                if (desc.N[0] == 8192 || desc.N[0] == 4096) {
                    const int gb = q8_tc_grid_bm8();
                    int Np1[1] = {desc.N[0]};
                    FusedPlan plan = q8_tc_make_plan(gb, Np1, 1, false);
                    q8_tc_k2048_bm8_multi_kernel<1><<<gb, BLOCK_THREADS, 0, stream>>>(desc, plan, X, T);
                    return cudaGetLastError();
                }
                if (desc.N[0] == 512) {
                    SmallPlan plan{{0, 0, 0}, {70, 0, 0}, 1, 0u};
                    q8_tc_axbw_nosk_k2048_kernel<<<70, 256, 0, stream>>>(desc, plan,
                        static_cast<const Q8_1*>(X), T);
                    return cudaGetLastError();
                }
            } else if (desc.num_proj == 2) {
                if (desc.N[0] == 8192 && desc.N[1] == 4096) {
                    // bm16-multi wins for all T; grid = 2*sm, weights T_p = N_p >> 4 (whole-tile Bresenham).
                    if ((reinterpret_cast<uintptr_t>(X) & 15) == 0) {
                        const int gt = q8_tc_grid_bm16_multi();
                        int Np2[2] = {desc.N[0], desc.N[1]};
                        FusedPlan plan = q8_tc_make_plan(gt, Np2, 2, true);
                        q8_tc_k2048_bm16_multi_kernel<<<gt, BLOCK_THREADS, 0, stream>>>(desc, plan, X, T);
                        return cudaGetLastError();
                    }
                    const int gb = q8_tc_grid_bm8();
                    int Np2[2] = {desc.N[0], desc.N[1]};
                    FusedPlan plan = q8_tc_make_plan(gb, Np2, 2, false);
                    q8_tc_k2048_bm8_multi_kernel<1><<<gb, BLOCK_THREADS, 0, stream>>>(desc, plan, X, T);
                    return cudaGetLastError();
                }
                if (desc.N[0] == 512 && desc.N[1] == 512) {
                    // grid 140, reversed local index on W[1].
                    SmallPlan plan{{0, 70, 0}, {70, 70, 0}, 2, 2u};
                    q8_tc_axbw_nosk_k2048_kernel<<<140, 256, 0, stream>>>(desc, plan,
                        static_cast<const Q8_1*>(X), T);
                    return cudaGetLastError();
                }
            } else {  // num_proj == 3
                if (desc.N[0] == 8192 && desc.N[1] == 512 && desc.N[2] == 512) {
                    // bm16-multi eliminates the starving tail tile; crossover at T >= 3 (T=1/2 favor the fused bm8).
                    if (T >= 3 && (reinterpret_cast<uintptr_t>(X) & 15) == 0) {
                        const int gt = q8_tc_grid_bm16_multi();
                        int Np3[3] = {desc.N[0], desc.N[1], desc.N[2]};
                        FusedPlan plan = q8_tc_make_plan(gt, Np3, 3, true);
                        q8_tc_k2048_bm16_multi_kernel<<<gt, BLOCK_THREADS, 0, stream>>>(desc, plan, X, T);
                        return cudaGetLastError();
                    }
                    const int gb = q8_tc_grid_bm8();
                    int Np3[3] = {desc.N[0], desc.N[1], desc.N[2]};
                    FusedPlan plan = q8_tc_make_plan(gb, Np3, 3, false);
                    q8_tc_k2048_bm8_multi_kernel<1><<<gb, BLOCK_THREADS, 0, stream>>>(desc, plan, X, T);
                    return cudaGetLastError();
                }
            }
        } else if (K == 4096 && desc.num_proj == 1 && desc.N[0] == 2048) {
            // bm16 guard grid = max(2*sm, ceil(N/15)): s_w is <= 15 rows per CTA, preventing small-SM overflow
            // (on a 68-SM card 2*68 = 136 -> 2048/136 = 15.06 -> 16 rows would overflow! The guard ceil(2048/15) = 137).
            if ((reinterpret_cast<uintptr_t>(X) & 15) == 0) {
                const int g16 = q8_tc_grid_bm16(desc.N[0]);
                q8_tc_k4096_bm16_kernel<<<g16, BLOCK_THREADS, 0, stream>>>(
                    desc.W[0], X, desc.Y[0], T);
                return cudaGetLastError();
            }
            const int g8 = q8_tc_grid_bm8_k4096(desc.N[0]);
            q8_tc_k4096_bm8_kernel<<<g8, BLOCK_THREADS, 0, stream>>>(
                desc.W[0], X, desc.Y[0], T);
            return cudaGetLastError();
        } else if (K == 512 && desc.num_proj == 1 && desc.N[0] == 2048) {
            // k512_w8: grid = N/16 (the entry validates N % 16 == 0 + 16B alignment, otherwise it safely falls back to awbx_nosk_k512).
            if ((desc.N[0] % 16) == 0 && (reinterpret_cast<uintptr_t>(X) & 15) == 0) {
                const int g = desc.N[0] / 16;
                q8_tc_k512_w8_kernel<<<g, BLOCK_THREADS, 0, stream>>>(
                    static_cast<const uint8_t*>(desc.W[0]),
                    static_cast<const Q8_1*>(X), desc.Y[0], desc.N[0], T);
                return cudaGetLastError();
            }
            q8_tc_awbx_nosk_k512_kernel<<<140, 128, 0, stream>>>(
                static_cast<const uint8_t*>(desc.W[0]),
                static_cast<const Q8_1*>(X), desc.Y[0], desc.N[0], T);
            return cudaGetLastError();
        }
    }

    // Deterministic generic fallback (any shape, T>8, K%256!=0).
    {
        const int rows = static_cast<int>(total);
        int grid = (rows + 255) / 256;
        if (grid > 280) grid = 280;
        q8_tc_fallback_kernel<<<grid, 256, 0, stream>>>(desc, X, nb, T, rows);
        return cudaGetLastError();
    }
}
