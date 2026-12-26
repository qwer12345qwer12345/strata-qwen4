// tests/cuda/zero_copy_combine_t1_test.cpp - STRATA_ZERO_COPY_COMBINE_T1 (#28 tail): at n_tok = 1 the
// zero-copy combine (combine_k10_vec4_hits reading the miss rows in place) must produce bitwise what the
// legacy single-token sequence produced: copy_rows_from_mapped - which zero-fills the plan's hit rows
// with +0.0 ("the pool writes +0.0 into those, so this writes +0.0 too") - then moe_hit_add (parts += hit,
// so a hit row holds exactly 0.0 + hit), then native_moe_combine (k = KU with a shared row and aligned
// spans -> the vec4 kernel: first product rounded, one FMA per expert in order, shared added once).
// The hits kernel reads a hit rank only from `hits` and a miss rank only from `parts`, so every hit row
// of the zero-copy input is poisoned with NaN here: if the mask ever read one, the output would be NaN
// and the comparison would fail.  Shapes are the production ones (KU = the compiled geometry's
// n_expert_used - 8 for q4_lite, 256 experts top-8; N = 2048);  no model needed.  The n_tok = 2 case
// is the multi-token regression: that path must not change.
#include "strata/core/geometry.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::kernels;

constexpr int64_t N = 2048;   // production n_embd (q4_lite)
// KU is the compiled geometry's expert count - the same constant native_moe.cu builds the kernel
// strides and vec4_combine_supported's `k == KU` check from.  Hardcoding 10 (the Flash-Next comment)
// made the first parity run throw invalid_argument on this q4_lite build; derive it instead.
constexpr int64_t KU = strata::core::kCompiledGeometry.n_expert_used;

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void expect(bool ok, const std::string& what) {
    std::printf("  %-88s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

template <typename T>
T* up(const std::vector<T>& h) {
    void* p = nullptr;
    ck(cudaMalloc(&p, h.size() * sizeof(T) + 64), "cudaMalloc");
    ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    return static_cast<T*>(p);
}

template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    return h;
}

// One case: n_tok tokens, the first `hits_per_tok` ranks of every token VRAM-resident (a token-major
// plan).  Runs the legacy sequence and the zero-copy kernel on identical miss rows / hits / weights /
// shared rows and compares bitwise plus with the task's 1e-5 tolerance.
void run_case(const char* name, int n_tok, int hits_per_tok, cudaStream_t st) {
    const int64_t rows = static_cast<int64_t>(n_tok) * KU;
    std::mt19937 rng(28);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<float> miss(static_cast<size_t>(rows) * N), hit(static_cast<size_t>(rows) * N),
        weights(static_cast<size_t>(n_tok) * KU), shared(static_cast<int64_t>(n_tok) * N);
    for (float& v : miss) v = gauss(rng);
    for (float& v : hit) v = gauss(rng);
    for (float& v : weights) v = std::fabs(gauss(rng)) + 0.01f;   // router weights: positive, never exactly 0
    for (float& v : shared) v = gauss(rng);

    std::vector<int32_t> dst;
    for (int t = 0; t < n_tok; ++t)
        for (int j = 0; j < hits_per_tok; ++j) dst.push_back(static_cast<int32_t>(t * KU + j));
    std::vector<int32_t> count = {static_cast<int32_t>(dst.size())};

    std::vector<char> hit_row(static_cast<size_t>(rows), 0);
    for (int32_t d : dst) hit_row[static_cast<size_t>(d)] = 1;

    // legacy input: miss rows as the copy kernel writes them, hit rows +0.0 as it zero-fills them
    std::vector<float> parts_legacy(static_cast<size_t>(rows) * N, 0.0f);
    for (int64_t r = 0; r < rows; ++r)
        if (!hit_row[static_cast<size_t>(r)])
            for (int64_t c = 0; c < N; ++c)
                parts_legacy[static_cast<size_t>(r) * N + c] = miss[static_cast<size_t>(r) * N + c];
    // zero-copy input: the same miss rows, every hit row poisoned with NaN (never read - the mask says so)
    std::vector<float> parts_zc = parts_legacy;
    for (int64_t r = 0; r < rows; ++r)
        if (hit_row[static_cast<size_t>(r)])
            for (int64_t c = 0; c < N; ++c)
                parts_zc[static_cast<size_t>(r) * N + c] = std::numeric_limits<float>::quiet_NaN();

    float* d_parts_legacy = up(parts_legacy);
    float* d_parts_zc = up(parts_zc);
    float* d_hit = up(hit);
    float* d_w = up(weights);
    float* d_shared = up(shared);
    int32_t* d_dst = up(dst);
    int32_t* d_count = up(count);
    float* d_out_legacy = nullptr;
    float* d_out_zc = nullptr;
    ck(cudaMalloc(&d_out_legacy, static_cast<size_t>(n_tok) * N * sizeof(float)), "malloc out_legacy");
    ck(cudaMalloc(&d_out_zc, static_cast<size_t>(n_tok) * N * sizeof(float)), "malloc out_zc");

    // legacy: moe_hit_add (parts += hit in place), then the per-token kind-0 native_moe_combine
    // loop (layer.cpp's moe_combine_parts path): one call per token with token-major offsets.  The
    // single call this replaced read only token 0's KU rows and left later tokens' outputs
    // uninitialized - which is what the first T=2 run's diffs=2048 / max 7.47 were (garbage
    // memory, not a kernel difference; the T=1 cases passed bitwise with the same call).
    moe_hit_add(d_parts_legacy, d_hit, d_dst, d_count, rows, N, st);
    for (int t = 0; t < n_tok; ++t)
        native_moe_combine(d_parts_legacy + static_cast<int64_t>(t) * KU * N, d_w + static_cast<int64_t>(t) * KU,
                           d_shared + static_cast<int64_t>(t) * N, d_out_legacy + static_cast<int64_t>(t) * N, N, KU, st);

    // zero-copy: one launch; misses read in place, hits by mask
    expect(!native_moe_combine_hits_supported(d_parts_zc, d_shared, d_out_zc, N, KU, 0),
           std::string(name) + ": hits_supported(n_tok=0) is false (contract floor)");
    expect(native_moe_combine_hits_supported(d_parts_zc, d_shared, d_out_zc, N, KU, n_tok),
           std::string(name) + ": hits_supported(n_tok=" + std::to_string(n_tok) + ")");
    native_moe_combine_multi_hits_added(d_parts_zc, d_hit, d_dst, d_count, d_w, d_shared, d_out_zc, N, KU,
                                        n_tok, st);

    ck(cudaStreamSynchronize(st), "sync");
    const auto a = down(d_out_legacy, static_cast<size_t>(n_tok) * N);
    const auto b = down(d_out_zc, static_cast<size_t>(n_tok) * N);
    size_t bit_diff = 0;
    double max_abs = 0.0;
    bool any_nan = false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i])) any_nan = true;
        if (a[i] != b[i]) ++bit_diff;
        max_abs = std::fmax(max_abs, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    expect(bit_diff == 0 && !any_nan,
           std::string(name) + ": bitwise-equal to the legacy sequence (diffs=" + std::to_string(bit_diff) +
               ", NaN=" + std::to_string(any_nan ? 1 : 0) + ")");
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%.3g", max_abs);
    expect(max_abs <= 1e-5, std::string(name) + ": max|legacy - zero-copy| = " + buf + " <= 1e-5");

    cudaFree(d_parts_legacy);
    cudaFree(d_parts_zc);
    cudaFree(d_hit);
    cudaFree(d_w);
    cudaFree(d_shared);
    cudaFree(d_dst);
    cudaFree(d_count);
    cudaFree(d_out_legacy);
    cudaFree(d_out_zc);
}

}  // namespace

int main() {
    std::printf("zero_copy_combine_t1_test: KU=%lld N=%lld (production shapes)\n", (long long)KU, (long long)N);
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    // the T=1 cases the switch opens, then the multi-token regression (the n > 1 path must not change)
    run_case("T=1, 0 hits", 1, 0, st);
    run_case("T=1, 3 hits (mixed)", 1, 3, st);
    run_case("T=1, KU-2 hits", 1, KU - 2, st);
    run_case("T=1, KU hits (all)", 1, KU, st);
    run_case("T=2, 5 hits each (multi-token regression)", 2, 5, st);
    cudaStreamDestroy(st);
    std::printf("zero_copy_combine_t1_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
