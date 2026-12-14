// include/strata/kernels/qsa_keyi8.hpp - the STRATA_QSA_KEYI8 int8 pooled-key module: the env gates, the
// pooled-row readers, the TF32/FP16 MMA helpers shared with qsa_select.cu's two-pass kernels, and the
// declarations of the module's kernels and entry points (definitions in qsa_keyi8.cu).  Split out of
// qsa_select.cu; qsa_select.cu's qsa_block_scores{,_tc,_long} and qsa.cu's producer call into here.
#pragma once

#include "strata/kernels/qsa.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#if !defined(__CUDACC__)
// Host TU (the parity/bench tests pull this header in through qsa.hpp): the module's device code is never
// called here; give the intrinsics the inline bodies use host definitions so they parse.
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
template <class T> inline T __ldg(const T* p) { return *p; }
inline unsigned __brev(unsigned x) {
    x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
    x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
    x = ((x >> 4) & 0x0F0F0F0Fu) | ((x & 0x0F0F0F0Fu) << 4);
    x = ((x >> 8) & 0x00FF00FFu) | ((x & 0x00FF00FFu) << 8);
    return (x >> 16) | (x << 16);
}
inline uint32_t __float_as_uint(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return u; }
inline void __trap() { __builtin_trap(); }
#endif

namespace strata::kernels {

/// STRATA_QSA_KEYI8 (int, read once, static getenv): 0 off; 1 the int8-key hybrid - the pooled rows hold
/// 32-dim-group int8 (128 x int8 + 4 x __half per-group scales = 136 B/row at idx_dim 128; the scales are
/// __half because their 2^-11 relative error is two orders below the int8 step's 1/127, and fp16 halves the
/// overhead vs fp32), the queries stay fp32 and the DX scorer dequantizes to fp16 at load and dots in fp16;
/// 2 the same storage with the DX scorer's __dp4a consumer (per-8-group int8 queries quantized at load).
/// Quantization mirrors qsa_keyreal's int8_g32: scale = absmax(group)/127, round-half-even, clamp [-127, 127].
/// Only the DX decode-scorer path and indexer_key_append's producer implement it; every other pooled-key
/// reader/writer refuses under this gate (qsa_index, the native indexer, the snapshot/capture hooks included).
/// Always 0 on HIP.
int qsa_key_i8();

/// STRATA_QSA_2S=1: two-stage block scan (read once, static getenv, the STRATA_QSA_ROWS pattern). Stage 1
/// scores every pooled block from its per-block chunk-mean summary (QsaIndexerBuffers.bsum, written by
/// indexer_key_append alongside the pooled rows); the top-2051 candidate blocks are then scored exactly by
/// the DX int8 stage-2 kernel. Requires qsa_key_i8()==2. Always 0 on HIP.
int qsa_2s();

/// STRATA_QSA_DXMMA=1: the fp16 m16n8k16 MMA int8 scorer (block_scores_dx_mma_kernel) replaces the per-thread
/// IDP.4A DX kernel under KEYI8=2 - same scores (per-head relu, head sum), fp16-rounded operands.
int qsa_dxmma();

// ---- indexer geometry (the module's copies; qsa_select.cu keeps its own anonymous-namespace ones) ----
constexpr int kQsaKeyDim = 128, kQsaKeyHeads = 4, kQsaKeyR = 4;

// ---- the max queries per DX launch (block_scores_multi's tiling; qsa_select.cu's multi body uses it too) ----
constexpr int MQ = 8;

// ---- the pooled-row readers (qsa_select.cu's, verbatim) ----

// STRATA_QSA_KEYF16 (qsa.hpp): the pooled rows hold __half (2 B/elem); `off` is the ELEMENT index (a multiple
// of 4).  The load converts to fp32 here, so every dot expression below is unchanged - only the load width
// halves.  `key_f16` is the gate the host entry resolved once per call.
// STRATA_QSA_KEYI8=2: the pooled rows are 136-byte int8_g32 rows - 128 int8 elements then 4 half group scales
// (32 elements each, the DX decode scorer's layout).  `off` stays the fp32-row element index (row*IDX_DIM + c*4);
// the dequantized fp32 quad feeds the same TF32/FP16 tensor-core paths as the fp32 rows.
__device__ __forceinline__ float4 qsa_key4(const float* __restrict__ pooled, int64_t off, int key_f16, int key_i8) {
    if (key_i8) {
        const int64_t row = off / kQsaKeyDim;
        const int64_t c4 = (off % kQsaKeyDim) >> 2;
        const char* prow = reinterpret_cast<const char*>(pooled) + row * 160;
        const int32_t kv = __ldg(reinterpret_cast<const int32_t*>(prow + c4 * 4));
        const float sc = __half2float(__ldg(reinterpret_cast<const __half*>(prow + 128) + (c4 >> 3)));
        return make_float4((float) (int8_t) ((kv >> 0) & 0xff) * sc, (float) (int8_t) ((kv >> 8) & 0xff) * sc,
                           (float) (int8_t) ((kv >> 16) & 0xff) * sc, (float) (int8_t) ((kv >> 24) & 0xff) * sc);
    }
    if (!key_f16) return __ldg(reinterpret_cast<const float4*>(pooled + off));
    const __half* h = reinterpret_cast<const __half*>(pooled) + off;
    const float2 lo = __half22float2(__ldg(reinterpret_cast<const __half2*>(h)));
    const float2 hi = __half22float2(__ldg(reinterpret_cast<const __half2*>(h + 2)));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ float4 qsa_key4(const float* __restrict__ pooled, int64_t off, int key_f16) {
    return qsa_key4(pooled, off, key_f16, 0);
}

// the scalar form of qsa_key4 (tp_rescore_kernel's per-element reads)
__device__ __forceinline__ float qsa_key1(const float* __restrict__ pooled, int64_t off, int key_f16, int key_i8) {
    if (key_i8) {
        const int64_t row = off / kQsaKeyDim;
        const int64_t e = off % kQsaKeyDim;
        const char* p = reinterpret_cast<const char*>(pooled) + row * 160;
        const float sc = __half2float(__ldg(reinterpret_cast<const __half*>(p + 128) + (e >> 5)));
        return (float) (int8_t) __ldg(reinterpret_cast<const signed char*>(p + e)) * sc;
    }
    if (!key_f16) return __ldg(pooled + off);
    return __half2float(__ldg(reinterpret_cast<const __half*>(pooled) + off));
}

// ---- TC geometry (qsa_select.cu's TC region; qsa_select.cu's two-pass kernels use these too) ----

constexpr int TC_QT = 16;                 // queries per CTA (one m16 tile per indexer head)
constexpr int TC_NB = 32;                 // blocks per tile (4 warps x n8)
constexpr int TC_ITER = 4;                // tiles per CTA (the query tile is loaded once)
constexpr int TC_QS = kQsaKeyHeads * kQsaKeyDim + 4;   // query row stride in floats
constexpr int TC_KS = kQsaKeyDim + 4;               // key row stride

// TF32 conversion and MMA need sm_80: below it they compile to a trap and qsa_block_scores_tc refuses the device
#if defined(__HIPCC__)          // AMD: no mma.sync / cp.async; the host keeps the warp kernel (below)
#define STRATA_SEL_SM80 0
#elif !defined(__CUDACC__)      // host TU: no device asm to emit; the helpers are never called here
#define STRATA_SEL_SM80 0
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_SEL_SM80 1
#else
#define STRATA_SEL_SM80 0
#endif
__device__ __forceinline__ uint32_t tf32_hi(float x) {
#if STRATA_SEL_SM80
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    return __float_as_uint(x);
#endif
}
__device__ __forceinline__ void mma_tf32(float* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_SEL_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

constexpr int TC2_ITER = 8;               // 32-block tiles per CTA for v2 (256 blocks per CTA; q_idx loaded once)

constexpr int TCF_QT = 32;                // 2 m16 tiles per warp -> halves pooled global memory bandwidth
constexpr int TCF_NB = 32;                // 4 n8 tiles per warp
constexpr int TCF_ITER = 8;               // 256 blocks per CTA

// ---- DX decode geometry (qsa_select.cu's DX region) ----

__device__ __forceinline__ int dx_lane(int j) { return (int) (__brev((unsigned) j) >> 27); }   // 5-bit reversal
constexpr int DX_NB = 32;                   // blocks per tile: one per lane
constexpr int DX_T = 32 * kQsaKeyHeads;        // warp h: indexer head h
constexpr int DX_KS = kQsaKeyDim + 4;          // a key row in shared memory (a quarter warp's 16-byte reads: 32 banks)
constexpr int DX8_T = 256;
constexpr int DX8_SS = 5, DX8_QS = 36;   // padded word strides: Sf rows, Q8 rows (36 = 16 B-aligned for LDS.128)

// ---- the module's kernels and entry points (definitions in qsa_keyi8.cu) ----

// qsa_select.cu's block_scores_tail_kernel, declared for the module's launches
__global__ void __launch_bounds__(32) block_scores_tail_kernel(const float* __restrict__ dead,
                                                               const float* __restrict__ q_idx,
                                                               const int32_t* __restrict__ steps,
                                                               int64_t max_blocks, float* __restrict__ out);

// the int8-capable TC block scorers (qsa_select.cu's qsa_block_scores_tc launches them)
__global__ void block_scores_tc_v2_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                                          const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                                          float* __restrict__ out, int key_f16, int key_i8);

template <bool USE_BF16>
__global__ void block_scores_tc_v2_f16_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                                              const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                                              float* __restrict__ out, int key_f16, int key_i8);

// qsa_select.cu's qsa_block_scores_tc f16/bf16 launch: the template kernel's device stubs live in
// qsa_keyi8.cu, so the launch (carveout + grid + kernel + tail + error check) goes through this wrapper;
// returns false when the grid would not fit the 65535 limit.
bool block_scores_tc_v2_f16_run(int f16_sel, int adev, const float* pooled, const float* dead,
                                const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                                int64_t reach, float* scores, int kf, int ki8, cudaStream_t stream);

__global__ void block_scores_tc_v2_fp16x3_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                                                 const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                                                 float* __restrict__ out, int key_f16, int key_i8);

__global__ void block_scores_tc_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                                       const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                                       float* __restrict__ out, int key_f16, int key_i8);

// the DX decode scorers (qsa_keyi8.cu's scores_dx_launch launches them)
template <int NQ>
__global__ void block_scores_dx_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                                       const int32_t* __restrict__ steps, int64_t max_blocks,
                                       float* __restrict__ out, int key_f16, int key_i8);

template <int NQ>
__global__ void block_scores_dx_i8_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                                          const int32_t* __restrict__ steps, int64_t max_blocks,
                                          const int32_t* __restrict__ cand, int64_t cand_cap, float* __restrict__ out);

template <int NQ>
__global__ void block_scores_dx_mma_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                                           const int32_t* __restrict__ steps, int64_t max_blocks,
                                           const int32_t* __restrict__ cand, int64_t cand_cap, float* __restrict__ out);

template <int NQ>
__global__ void block_scores_dx_mma_s8_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                                              const int32_t* __restrict__ steps, int64_t max_blocks,
                                              const int32_t* __restrict__ cand, int64_t cand_cap, float* __restrict__ out);

// the two-stage scan's stage-1 kernels and the width save/patch/restore round-trip
__global__ void block_scores_2s_stage1_kernel(const float* __restrict__ bsum, const float* __restrict__ q_idx,
                                              const int32_t* __restrict__ steps, float* __restrict__ s1,
                                              int64_t max_blocks);
__global__ void scores_prefill_kernel(float* __restrict__ out, int64_t n);
__global__ void two_pass_width_kernel(int32_t* __restrict__ st, int32_t* __restrict__ slot, int mode, int32_t v);

// the module's entry points (qsa_select.cu's qsa_block_scores/_tc/_long call them)
void qsa_keyi8_refuse(const char* who);
bool scores_dx_device(int& sms);

template <int NQ>
void scores_dx_launch(const float* pooled, const float* q_idx, const int32_t* steps, int64_t max_blocks,
                      float* scores, int sms, cudaStream_t st, int key_f16, int key_i8,
                      const int32_t* cand = nullptr, int64_t cand_cap = 0);

bool qsa_block_scores_dx(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                         int64_t nq, int64_t max_blocks, float* scores, void* stream, int key_f16,
                         int key_i8, const float* bsum, float* s1, int32_t* cand);

}  // namespace strata::kernels
