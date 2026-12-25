#pragma once
// ============================================================================
// q6_k_tc_head.hpp - host API for the in-place GGML block_q6_K x block_q8_1
// LM head decode kernel (INT8 tensor cores, T = 1..8 tokens, sm_80+).
// Implementation: src/kernels/cuda/q6_k_tc_head.cu (single translation unit).
// The kernel reads the head weights straight from their packed block_q6_K
// storage (zero extra VRAM, zero workspace) and writes the full [n_tok,
// n_vocab] FP32 logit matrix with streaming stores.  All functions are no-ops
// (return false) when the kill-switch STRATA_Q6_TC_HEAD=0 is set, when the
// head is not Q6_K (ggml type 14) with n_embd == 2048, or when the
// hardware/shape is ineligible; callers MUST then fall back to the original
// native_mmvq / native_mmvq_il path, which runs unchanged.
// ============================================================================
#include <cuda_runtime.h>

namespace strata {
namespace kernels {

// Process-level eligibility, cached once (the environment is fixed before
// serving): true unless STRATA_Q6_TC_HEAD=0 (the only explicit off; unset or
// any other value keeps the default), and false whenever the current device
// is below sm_80 or lacks the 88832 B of opt-in shared memory the T=8 kernel
// needs.  Safe to call while a stream is capturing (attribute reads only).
bool q6_k_tc_head_enabled();

// One-time per-device init: sets the kernels' maximum dynamic shared memory
// and shared-memory carveout, checking every CUDA return code.  Idempotent.
// Must run OUTSIDE CUDA Graph capture (it calls cudaFuncSetAttribute); after
// it, the launch path never touches kernel attributes again.  Returns false
// when any CUDA call fails or the device is ineligible (the kernels then stay
// disabled and callers fall back).  Single-GPU processes (the serving
// configuration); the init is process-wide.
bool init_q6_k_tc_head(int dev = -1);

// In-place Q6_K x Q8_1 LM head: logits_out[t, n] = sum_k weights[n, k] *
// x_q8_1[t, k] for the packed block_q6_K matrix weights [n_vocab, n_embd/256]
// and the block_q8_1 activation x_q8_1 [n_tok, n_embd/32]; FP32 rows of
// n_vocab are written with streaming stores.  The kernel's parameter order is
// (N_out = n_vocab, K_in = n_embd, T = n_tok).  Returns true iff every guard
// passes and the launch succeeded (the logits are then complete); returns
// false WITHOUT writing any output when a guard fails, so the caller falls
// back seamlessly.  Guards: q6_k_tc_head_enabled(); head_type == 14 (Q6_K);
// n_embd == 2048; n_vocab > 0; n_tok > 0; all three pointers non-null;
// weights 16 B aligned; the device is sm_80+ with the opt-in shared memory
// available; and init_q6_k_tc_head() has run (attributes are never set
// inside a capture).
bool try_launch_q6_k_tc_head(int head_type, const void* weights, const void* x_q8_1,
                             float* logits_out, int n_vocab, int n_embd, int n_tok,
                             cudaStream_t stream);

}}  // namespace strata::kernels