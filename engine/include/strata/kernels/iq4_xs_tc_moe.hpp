#pragma once
// ============================================================================
// iq4_xs_tc_moe.hpp - host API for SM86+ IQ4_XS (ggml type 23) grouped MoE
// kernels (GU fused SwiGLU+q8_1 and Down), zero extra VRAM, zero workspace.
// Implementation: src/kernels/cuda/iq4_xs_tc_moe.cu (single TU).
//
// Selected knobs from Issue #19 Phase 1 sweep:
//   IQ4XS_MMA_MIN_M = 3, IQ4XS_USE_CACHE_HINT = 0 (0 stack / 0 spill).
// Kill-switch: STRATA_IQ4XS_SM86_MOE=0 disables init (zero CUDA side effects).
// Note: in real-engine nsys (s1-iq4xs-nsys), Down wins every T=1..8 (-2.16 to
// -14.95 us/call, 0.60x-0.80x), while GU loses at T=1..5 (+1.8 to +3.5 us/call)
// and only ties at T=6..8.  GU is therefore gated behind opt-in
// STRATA_IQ4XS_SM86_GU=1 (default off); Down follows STRATA_IQ4XS_SM86_MOE.
// and forces every launch guard to return false, falling back cleanly to the
// stock native_gu_fused_kernel<23> / native_down_lds_kernel<23> paths.
// GU and Down are hooked independently so mixed layers (e.g. 23/12, 12/23,
// 11/23, 10/23) get acceleration on every IQ4_XS side.
// ============================================================================
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace strata {
namespace kernels {

// Process-level eligibility (cached env var + device cc >= 8.0).
bool iq4_xs_tc_moe_enabled();

// One-time per-device shared-memory carveout setup, MUST run outside CUDA
// Graph capture (e.g. at the end of Verifier::init()).  Returns false with
// zero CUDA calls when STRATA_IQ4XS_SM86_MOE=0.
bool init_iq4_xs_tc_moe(int dev = -1);

// Independent GU fused launch (IQ4_XS gate+up -> SwiGLU -> block_q8_1 hq).
// Enforces hard m <= 8 safety bound: requires cap_groups in [1, 64],
// cap_entries in [1, 64], and max_group_m in [1, 8].
// Returns true iff every guard passed and the kernel was launched.
bool try_launch_iq4_xs_gu_sm86(
    int gu_type, int64_t n_embd, int64_t n_ff, int had_block, bool gu_nib,
    size_t tail_off, size_t up_off,
    const unsigned long long* grp_ptr, const int32_t* grp_start,
    const int32_t* n_groups, const int32_t* ent_tok,
    int64_t cap_groups, int64_t cap_entries, int max_group_m,
    const void* x_q8_1, void* hq, cudaStream_t stream);

// Independent Down launch (block_q8_1 hq -> IQ4_XS down -> float out).
// Enforces hard m <= 8 safety bound: requires cap_groups in [1, 64],
// cap_entries in [1, 64], and max_group_m in [1, 8].
// Returns true iff every guard passed and the kernel was launched.
bool try_launch_iq4_xs_down_sm86(
    int d_type, int64_t n_embd, int64_t n_ff, int had_block, bool gu_nib,
    size_t tail_off, size_t down_off,
    const unsigned long long* grp_ptr, const int32_t* grp_start,
    const int32_t* n_groups, const int32_t* ent_dst,
    int64_t cap_groups, int64_t cap_entries, int max_group_m,
    const void* hq, float* out, cudaStream_t stream);

}}  // namespace strata::kernels
