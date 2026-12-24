#pragma once
// ============================================================================
// q8_tc_decode.hpp - host API for the q8_tc_decode dense multi-projection
// decode kernels (Q8_0 weight x Q8_1 activation, T = 1..8 tokens, sm_80+).
// Device header: src/kernels/cuda/q8_tc_decode.cuh (single TU: q8_tc_decode.cu).
// All functions are no-ops (return false) when the kill-switch
// STRATA_Q8_TC_DECODE=0 is set, or when the hardware/shape is ineligible;
// callers MUST then fall back to the original v0.2.41 path.
// ============================================================================
#include <cuda_runtime.h>
#include <cstdint>

namespace strata {
namespace kernels {

// One-time per-device init (shared-memory carveout + SM-count cache).
// Idempotent (std::call_once). Must run OUTSIDE CUDA Graph capture.
void q8_tc_decode_init();

// Eligibility gate for the T=1..8 dense multi-projection path.
// true  => q8_tc_decode_multi may handle this shape.
// false => kill-switch off, exact_v2 opt-in active (yield), sm<80, T outside
//          [1,8], K<=0 or K%32!=0, or a W/Y/X alignment violation.
bool q8_tc_decode_eligible(int K, int T, const void* X,
                           const void* const* W, float* const* Y, int num_proj);

// Multi-projection dense GEMM (T=1..8). Builds the internal descriptor and
// routes over the bm16/bm8 multi kernels. Records a strata::dispatch note on
// success. Returns true iff handled (and the note was recorded).
bool q8_tc_decode_multi(const void* const* W, float* const* Y, const int* N,
                        int num_proj, const void* X, int K, int T,
                        cudaStream_t stream, const char* note);

// Shared-expert NEW2-FP16 chain: fused gate+up+SwiGLU -> FP16 H16 [T, n_ff],
// then down-proj H16 -> Y [T, n_embd]. H16 must be an FP16 scratch of at least
// T*n_ff*2 bytes (may alias the FP32 sh_gate_ buffer; the NEW2-FP16 stream does
// not write gate/up FP32). gate_logit optional (nullptr = no inline sigmoid
// scaling; the scalar gate is applied once later in combine). Records dispatch
// note "q8_tc_dec_shexp_fp16" on success.
bool q8_tc_decode_shexp(const void* Wg, const void* Wu, const void* Wd,
                        const void* Xq81, void* H16, float* Y, int T,
                        int n_embd, int n_ff, cudaStream_t stream,
                        const float* gate_logit);

}}  // namespace strata::kernels
