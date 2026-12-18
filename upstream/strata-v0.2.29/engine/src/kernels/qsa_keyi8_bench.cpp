// src/kernels/qsa_keyi8_bench.cpp - STRATA_QSA_KEYI8's scores latency, four pooled-key encodings side by side on
// the DX scorer (block_scores_dx_kernel, the decode caller's path), at one context: fp32 (today), fp16 storage
// (STRATA_QSA_KEYF16), int8_g32 dequant->fp16 dot (STRATA_QSA_KEYI8=1), and int8_g32 __dp4a (STRATA_QSA_KEYI8=2).
// Synthetic keys at the compiled geometry, no model; each arm reads its OWN encoding (fp32 rows / __half rows /
// the 160-byte int8_g32 rows), so the memory traffic each arm really moves is what is timed.  qsa_rows_bench cannot
// stand in for this: its native-indexer append and plain qsa_block_scores calls refuse under the int8 gate.
//
//   qsa_keyi8_bench [--device N] [--iters 100] [--ctx 131072] [--nq 4] [--arm fp32|fp16|i8f16|i8dp4a]
//   exit 0 (77: no GPU; 2: bad argument).  --arm times only that one encoding (the NCU script profiles per arm;
//   without it all four run and one process's launches interleave the arms).
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {
cudaStream_t st = nullptr;
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_keyi8_bench: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, n * sizeof(T) + 64), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "cudaMemset");
    return p;
}
template <typename T> T* upload(const std::vector<T>& h) {
    T* d = dalloc<T>(h.size());
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
struct Timer {
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    Timer() { ck(cudaEventCreate(&e0), "event"); ck(cudaEventCreate(&e1), "event"); }
    ~Timer() { cudaEventDestroy(e0); cudaEventDestroy(e1); }
    template <typename F> double us(F&& f, int iters) {   // median of three warmed runs (qsa_rows_bench's)
        double r[3];
        for (int a = 0; a < 3; ++a) {
            for (int i = 0; i < 4; ++i) f();
            ck(cudaDeviceSynchronize(), "warm");
            ck(cudaEventRecord(e0, st), "record");
            for (int i = 0; i < iters; ++i) f();
            ck(cudaEventRecord(e1, st), "record");
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            r[a] = 1000.0 * ms / iters;
        }
        std::sort(r, r + 3);
        return r[1];
    }
};
constexpr int64_t kDim = 128;
constexpr int64_t kRowBytes = kDim + kDim / 16 + 24;   // int8_g32 row: 128 i8 + 4 fp16 scales + 24 B pad = 160 B

// one fp32 row -> the int8_g32 encoding the producer writes (qsa_keyi8_parity's quant_row_i8)
void quant_row_i8(const float* row, int8_t* out, __half* scales) {
    for (int g = 0; g < 4; ++g) {
        float a = 0.0f;
        for (int e = 0; e < 32; ++e) a = fmaxf(a, fabsf(row[g * 32 + e]));
        float s = a / 127.0f;
        if (s == 0.0f) s = 1.0f;
        scales[g] = __float2half_rn(s);
        for (int e = 0; e < 32; ++e) {
            float q = rintf(row[g * 32 + e] / s);
            out[g * 32 + e] = (int8_t) fminf(fmaxf(q, -127.0f), 127.0f);
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    int device = 0, iters = 100, nq = 4;
    int64_t ctx = 131072;
    const char* arm = nullptr;   // null: all four arms
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) device = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx = std::atoll(argv[++i]);
        else if (std::strcmp(argv[i], "--nq") == 0 && i + 1 < argc) nq = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--arm") == 0 && i + 1 < argc) arm = argv[++i];
        else {
            std::fprintf(stderr,
                         "usage: qsa_keyi8_bench [--device N] [--iters 100] [--ctx 131072] [--nq 4] "
                         "[--arm fp32|fp16|i8f16|i8dp4a]\n");
            return 2;
        }
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP: no GPU");
        return 77;
    }
    ck(cudaSetDevice(device), "cudaSetDevice");
    ck(cudaStreamCreate(&st), "stream");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, device), "props");
    const k::QsaShapes s = k::qsa_real_shapes();
    if (s.idx_dim != kDim || nq < 1 || nq > 8) {
        std::fprintf(stderr, "qsa_keyi8_bench: needs idx_dim 128 and nq 1..8 (got %lld, %d)\n", (long long) s.idx_dim, nq);
        return 2;
    }
    const int64_t max_blocks = ctx / s.idx_block + 2;
    std::printf("qsa_keyi8_bench device %d (%s %d.%d), ctx %lld cells (max_blocks %lld), nq %d, %d iters\n", device,
                prop.name, prop.major, prop.minor, (long long) ctx, (long long) max_blocks, nq, iters);

    std::mt19937 rng(20261213u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // the same synthetic keys in all four encodings
    std::vector<float> hp((size_t) (max_blocks * kDim));
    for (auto& x : hp) x = nd(rng) * 0.09f;
    std::vector<__half> h16((size_t) (max_blocks * kDim));
    for (int64_t i = 0; i < max_blocks * kDim; ++i) h16[i] = __float2half_rn(hp[i]);
    std::vector<int8_t> hi8((size_t) (max_blocks * kRowBytes));
    for (int64_t b = 0; b < max_blocks; ++b)
        quant_row_i8(hp.data() + b * kDim, hi8.data() + b * kRowBytes,
                     reinterpret_cast<__half*>(hi8.data() + b * kRowBytes + kDim));
    float* p32 = upload(hp);
    __half* p16 = upload(h16);   // the kernel reads these as __half under key_f16=1
    void* pi8 = upload(hi8);
    hp.clear(); hp.shrink_to_fit(); h16.clear(); h16.shrink_to_fit(); hi8.clear(); hi8.shrink_to_fit();

    std::vector<float> hd((size_t) kDim);
    for (auto& x : hd) x = nd(rng) * 0.09f;
    float* dead = upload(hd);
    std::vector<float> hq((size_t) (nq * s.idx_n_head * kDim));
    for (auto& x : hq) x = nd(rng);
    float* q_idx = upload(hq);
    std::vector<int32_t> hst((size_t) nq * k::kStepCount);
    for (int t = 0; t < nq; ++t) {
        const int64_t pos = ctx + t, n_kv = pos + 1;
        hst[(size_t) t * k::kStepCount + k::kStepPos] = (int32_t) pos;
        hst[(size_t) t * k::kStepCount + k::kStepNKv] = (int32_t) n_kv;
        hst[(size_t) t * k::kStepCount + k::kStepNBid] = (int32_t) (n_kv / s.idx_block);
        hst[(size_t) t * k::kStepCount + k::kStepWidth] = (int32_t) k::qsa_selection_width(n_kv, s);
    }
    int32_t* steps = upload(hst);
    float* scores = dalloc<float>((size_t) (nq * max_blocks));

    if (arm && std::strcmp(arm, "fp32") && std::strcmp(arm, "fp16") && std::strcmp(arm, "i8f16") &&
        std::strcmp(arm, "i8dp4a")) {
        std::fprintf(stderr, "qsa_keyi8_bench: --arm must be fp32|fp16|i8f16|i8dp4a\n");
        return 2;
    }
    Timer tm;
    struct Row { const char* name; double us; };
    std::vector<Row> rows;
    auto time_arm = [&](const char* id, const char* name, void* pooled, int kf, int ki8) {
        if (arm != nullptr && std::strcmp(id, arm) != 0) return;
        const double u = tm.us(
            [&] { k::qsa_block_scores_long((float*) pooled, dead, q_idx, steps, nq, max_blocks, s, scores, st, -1, kf, ki8); },
            iters);
        rows.push_back({name, u});
    };
    time_arm("fp32", "fp32  (today)", p32, 0, 0);
    time_arm("fp16", "fp16  storage (KEYF16)", p16, 1, 0);
    time_arm("i8f16", "int8_g32 dequant->fp16 dot (KEYI8=1)", pi8, 0, 1);
    time_arm("i8dp4a", "int8_g32 __dp4a (KEYI8=2)", pi8, 0, 2);
    ck(cudaDeviceSynchronize(), "sync");
    const double base = rows.empty() ? 1.0 : rows[0].us;
    for (const auto& r : rows)
        std::printf("  %-40s %9.1f us   %5.2fx fp32\n", r.name, r.us, r.us / base);

    for (void* p : {(void*) p32, (void*) p16, pi8, (void*) dead, (void*) q_idx, (void*) steps, (void*) scores})
        ck(cudaFree(p), "free");
    return 0;
}