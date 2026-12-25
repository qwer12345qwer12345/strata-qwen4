#pragma once
// ============================================================================
// q4_k_tc_moe.hpp - host API for SM86+ Q4_K (ggml type 12) grouped MoE
// kernels (Q4K_MMA_MIN_M=1 INT8 Tensor Core mma.sync.m16n8k32.s8).
// Implementation: src/kernels/cuda/q4_k_tc_moe.cu (single TU), zero extra VRAM.
//
// In cold-DRAM 6-scenario bench vs v0.2.41 prod (q4k-moe-bench):
//   Down (13/40 layers) wins every scenario T=1..m=8 & skew (Graph):
//     1.09x (T=1), 1.13x (m=1), 1.99x (m=4), 3.69x (m=8), 1.54x (skew Graph).
//   GU (3/40 layers) loses at m=1/skew, so gated behind opt-in
//     STRATA_Q4K_SM86_GU=1 (default off).
// Kill-switch: STRATA_Q4K_SM86_MOE=0 disables init (zero CUDA side effects)
// and falls back cleanly to stock native_down_lds_kernel<12>.
// ============================================================================
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace strata {
namespace kernels {

bool q4_k_tc_moe_enabled();
bool init_q4_k_tc_moe(int dev = -1);

bool try_launch_q4_k_gu_sm86(
    int gu_type, int64_t n_embd, int64_t n_ff, int had_block, bool gu_nib,
    size_t tail_off, size_t up_off,
    const unsigned long long* grp_ptr, const int32_t* grp_start,
    const int32_t* n_groups, const int32_t* ent_tok,
    int64_t cap_groups, int64_t cap_entries, int max_group_m,
    const void* x_q8_1, void* hq, cudaStream_t stream);

bool try_launch_q4_k_down_sm86(
    int d_type, int64_t n_embd, int64_t n_ff, int had_block, bool gu_nib,
    size_t tail_off, size_t down_off,
    const unsigned long long* grp_ptr, const int32_t* grp_start,
    const int32_t* n_groups, const int32_t* ent_dst,
    int64_t cap_groups, int64_t cap_entries, int max_group_m,
    const void* hq, float* out, cudaStream_t stream);

}}  // namespace strata::kernels
