// ============================================================================
// q8_tc_decode.cu - single translation unit that compiles the q8_tc_decode
// device header and provides the non-inline host wrappers declared in
// strata/kernels/q8_tc_decode.hpp. The .cuh is included ONLY here (its
// __global__ kernels must not be duplicated across TUs).
// ============================================================================
#include "q8_tc_decode.cuh"
#include "strata/kernels/q8_tc_decode.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/kqp_cuda.hpp"
#include "strata/core/kqp_parallel.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata {
namespace kernels {

namespace {

std::once_flag g_q8tc_init_once;

inline bool q8tc_env_on(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr) return false;                // opt-in
    if (v[0] == '\0') return false;                // empty = off
    return !(v[0] == '0' && v[1] == '\0');         // "0" = off
}

// The two opt-in env reads below are cached once per process (the environment
// is fixed before serving); every projection dispatch then reads a static bool
// instead of calling std::getenv again.
inline bool q8tc_sm86_default_on() {
    int dev = 0, maj = 0, mnr = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> cache[64]{};
    int v = cache[dev].load(std::memory_order_acquire);
    if (v == 0) {
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            v = (maj == 8 && mnr == 6) ? 2 : 1;
        } else {
            (void) cudaGetLastError();
            v = 1;
        }
        cache[dev].store(v, std::memory_order_release);
    }
    return v == 2;
}

inline bool q8tc_decode_optin() {
    // #18: Default ON on sm_86 (T=2..8 multi-proj + FP16 shared expert: GPU-r -0.255 ms/w,
    // tps +22.2/+8.97%, VRAM -8 MiB, rel_rms ~1e-5). Kill-switch STRATA_Q8_TC_DECODE=0 reverts
    // cleanly to 0-ULP STRATA_Q8_TC_EXACT_V2=1; explicit STRATA_Q8_TC_EXACT_V2=1|2|3 or strict
    // exact modes always take precedence.
    static const int env_mode = [] {
        const char* v = std::getenv("STRATA_Q8_TC_DECODE");
        if (v == nullptr || v[0] == '\0') return -1;
        return (v[0] == '0' && v[1] == '\0') ? 0 : 1;
    }();
    if (env_mode >= 0) return env_mode == 1;
    return q8tc_sm86_default_on();
}

inline bool q8tc_strict_exact() {
    return strata::core::kqp_cuda_exact() || strata::core::kqp_parallel_exact();
}

inline bool q8tc_exact_v2_optin() {
    // exact_v2 0-ULP path is opt-in via STRATA_Q8_TC_EXACT_V2=1|2|3.
    // When opted-in we MUST yield (never override explicit exact mode).
    // NB: unlike q8tc_env_on, an empty value counts as opted-in here.
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q8_TC_EXACT_V2");
        if (v == nullptr) return false;
        return !(v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

// Architecture capability is distinct from the number of SMs used for grids.
inline bool q8tc_arch_supported() {
    int dev = 0, major = 0, minor = 0;
    return cudaGetDevice(&dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
           major * 10 + minor >= 80;
}

inline bool q8tc_aligned(const void* p, size_t a) {
    return (reinterpret_cast<uintptr_t>(p) % a) == 0;
}

}  // namespace

void q8_tc_decode_init() {
    std::call_once(g_q8tc_init_once, [] {
        (void)init_q8_tc_decode();
    });
}

bool q8_tc_decode_eligible(int K, int T, const void* X,
                           const void* const* W, float* const* Y, int num_proj) {
    if (!q8tc_decode_optin()) return false;   // kill-switch
    if (q8tc_strict_exact() || q8tc_exact_v2_optin()) return false;                 // yield to exact_v2
    if (T < 1 || T > 8) return false;
    if (K <= 0 || (K & 31) != 0) return false;
    if (num_proj < 1 || num_proj > 3) return false;
    if (!q8tc_arch_supported()) return false;
    if (X != nullptr && !q8tc_aligned(X, 4)) return false;
    for (int i = 0; i < num_proj; ++i) {
        if (!q8tc_aligned(W[i], 16)) return false;
        if (!q8tc_aligned(Y[i], 4)) return false;
    }
    return true;
}

bool q8_tc_decode_multi(const void* const* W, float* const* Y, const int* N,
                        int num_proj, const void* X, int K, int T,
                        cudaStream_t stream, const char* note) {
    if (!q8_tc_decode_eligible(K, T, X, W, Y, num_proj)) return false;
    q8_tc_decode_init();
    Q8MultiProjDesc d;
    d.num_proj = num_proj;
    for (int i = 0; i < num_proj; ++i) { d.W[i] = W[i]; d.Y[i] = Y[i]; d.N[i] = N[i]; }
    for (int i = num_proj; i < 3; ++i) { d.W[i] = nullptr; d.Y[i] = nullptr; d.N[i] = 0; }
    if (launch_q8_tc_decode(d, X, K, T, stream) != cudaSuccess) return false;
    if (note != nullptr) strata::dispatch::Stats::get().note(note);
    return true;
}

bool q8_tc_decode_shexp_eligible(int T, int n_embd, int n_ff) {
    if (!q8tc_decode_optin()) return false;   // kill-switch
    if (T < 1 || T > 8) return false;
    if (n_ff != 512) return false;                 // gu kernel hardcodes n_ff=512
    if (n_embd <= 0 || (n_embd & 15) != 0) return false;   // down grid = n_embd/16
    if (q8tc_strict_exact() || q8tc_exact_v2_optin()) return false;                // yield to exact_v2 0-ULP opt-in
    if (!q8tc_arch_supported()) return false;
    return true;
}

bool q8_tc_decode_shexp(const void* Wg, const void* Wu, const void* Wd,
                        const void* Xq81, void* H16, float* Y, int T,
                        int n_embd, int n_ff, cudaStream_t stream,
                        const float* gate_logit) {
    if (!q8_tc_decode_shexp_eligible(T, n_embd, n_ff)) return false;
    if (!q8tc_aligned(Wg, 16) || !q8tc_aligned(Wu, 16) || !q8tc_aligned(Wd, 16)) return false;
    if (!q8tc_aligned(Xq81, 4) || !q8tc_aligned(Y, 4) || !q8tc_aligned(H16, 16)) return false;
    q8_tc_decode_init();
    // Kernel A: fused gate+up+SwiGLU -> FP16 H16. grid = n_ff/4, block 256.
    q8_tc_decode::q8_tc_shexp_gu_swiglu_fp16_kernel<<<n_ff / 4, 256, 0, stream>>>(
        static_cast<const uint8_t*>(Wg), static_cast<const uint8_t*>(Wu),
        Xq81, static_cast<__half*>(H16), T);
    // Kernel B: down HMMA from FP16 H. grid = n_embd/16, block 256.
    q8_tc_decode::q8_tc_shexp_down_hmma_kernel<<<n_embd / 16, 256, 0, stream>>>(
        static_cast<const uint8_t*>(Wd), static_cast<const __half*>(H16),
        Y, n_embd, T, gate_logit);
    if (cudaGetLastError() != cudaSuccess) return false;
    strata::dispatch::Stats::get().note("q8_tc_dec_shexp_fp16");
    return true;
}

}  // namespace kernels
}  // namespace strata
