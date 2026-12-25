#pragma once

#include <cstdint>

namespace strata::kernels {

// Pre-graph-capture initialization (sets MaxL1 carveout on sm_86).
// No-op returning false when STRATA_ROUTER_5IN1_SM86=0 or device is ineligible.
bool init_router_5in1_tc(int device = -1);

// Fused 3-in-1 (BF16 router GEMV + top-8 softmax + X->m_x_ / m_ids_ / m_seq_ doorbell)
// for non-all-resident sm_86 decode (NT=1..8, N_embd=2048, N_expert=256, K=8,
// DO_PLAN=false, HAS_GATE=false, +0 B VRAM).
// Kill-switch: STRATA_ROUTER_5IN1_SM86=0 reverts with zero side effects.
bool try_launch_router_5in1_sm86(
    const float* x,
    const uint16_t* w_router,
    float* logits,
    int32_t* ids,
    float* weights,
    uint32_t* ctr,
    float* m_x,
    int32_t* m_ids,
    uint32_t* m_seq,
    int n_tok,
    void* stream);

}  // namespace strata::kernels
