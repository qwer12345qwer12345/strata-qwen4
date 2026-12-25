#include "strata/kernels/router_5in1_tc.hpp"
#include "router_5in1_sm86_np.cuh"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace strata::kernels {
namespace {

bool router_5in1_env_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ROUTER_5IN1_SM86");
        return v == nullptr || !(v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

std::atomic<int> g_r5_ready[64]{};   // 0=uninit, -1=ineligible, 1=ready
std::atomic<bool> g_r5_logged{false};

bool ensure_device_ready(int dev) {
    if (!router_5in1_env_enabled()) return false;
    if (dev < 0 || dev >= 64) return false;
    const int st = g_r5_ready[dev].load(std::memory_order_acquire);
    return st > 0;
}

}  // namespace

bool init_router_5in1_tc(int device) {
    if (!router_5in1_env_enabled()) return false;
    int dev = device;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (dev < 0 || dev >= 64) return false;
    const int prev = g_r5_ready[dev].load(std::memory_order_acquire);
    if (prev != 0) return prev > 0;

    int maj = 0, mnr = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        g_r5_ready[dev].store(-1, std::memory_order_release);
        return false;
    }
    if (!(maj == 8 && mnr == 6)) {
        g_r5_ready[dev].store(-1, std::memory_order_release);
        return false;
    }

    int cur_dev = 0;
    const bool need_swap = (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev != dev);
    if (need_swap && cudaSetDevice(dev) != cudaSuccess) {
        (void) cudaGetLastError();
        g_r5_ready[dev].store(-1, std::memory_order_release);
        return false;
    }
    cudaError_t err = cudaSuccess;
    auto check_e = [&](cudaError_t e) {
        if (err == cudaSuccess && e != cudaSuccess) err = e;
    };
    using namespace router_5in1_sm86_np;
    check_e(r5_ensure_carveout<1, 4, true, false, false>());
    check_e(r5_ensure_carveout<2, 4, true, false, false>());
    check_e(r5_ensure_carveout<3, 4, true, false, false>());
    check_e(r5_ensure_carveout<4, 4, true, false, false>());
    check_e(r5_ensure_carveout<5, 4, true, false, false>());
    check_e(r5_ensure_carveout<6, 4, true, false, false>());
    check_e(r5_ensure_carveout<7, 4, true, false, false>());
    check_e(r5_ensure_carveout<8, 4, true, false, false>());
    if (need_swap) (void) cudaSetDevice(cur_dev);

    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        g_r5_ready[dev].store(-1, std::memory_order_release);
        return false;
    }
    g_r5_ready[dev].store(1, std::memory_order_release);
    return true;
}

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
    void* stream) {
    if (!router_5in1_env_enabled()) return false;
    if (n_tok < 1 || n_tok > 8) return false;
    if (!x || !w_router || !logits || !ids || !weights || !ctr || !m_x || !m_ids || !m_seq) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(m_x) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(w_router) & 3u) != 0) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (!ensure_device_ready(dev)) return false;

    router_5in1_sm86_np::R5Args a{};
    a.W_router = reinterpret_cast<const __nv_bfloat16*>(w_router);
    a.X        = x;
    a.logits   = logits;
    a.ids      = ids;
    a.weights  = weights;
    a.ctr      = ctr;
    a.m_x      = m_x;
    a.m_ids    = m_ids;
    a.m_seq    = m_seq;
    a.fence_after = 0;

    const cudaError_t err = router_5in1_sm86_np::r5_dispatch<true, false, false>(
        n_tok, false, a, static_cast<cudaStream_t>(stream));
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (!g_r5_logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "[router_5in1_sm86] active (DO_PLAN=false, HAS_GATE=false, NT=1..8, +0 B VRAM)\n");
    }
    return true;
}

}  // namespace strata::kernels
