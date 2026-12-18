// src/kernels/qsa_keyf16_parity.cpp - PR-2 kernel gate: does STRATA_QSA_KEYF16's fp16 pooled-key STORAGE change
// the decode selection?  The gate runs the REAL selection path - qsa_block_scores_long + qsa_block_topk_long, the
// decode caller's (core/verify.cpp's STRATA_SELECT_LONG branch) - twice on the SAME synthetic keys/queries: once
// with the pooled rows uploaded fp32 (key_f16 forced 0, today's storage) and once with them uploaded as __half
// (key_f16 forced 1, the storage the gate switches to), and REQUIRES the selected cell-id sets to be IDENTICAL -
// an exact match, not a Jaccard: fp16 storage must leave the selection untouched.  The algorithm question (do
// fp16 keys select the same cells as fp32 ones) is qsa_keyq_parity's; this one proves the PLUMBING: every
// pooled-key reader of the path converts the __half rows to fp32 exactly, and the writers round once.
// The case matrix is qsa_keyq_parity's (nq in {1, 4} x n_blocks in {512, 2048, 8192}, seed 20261213).
// The `dead` key stays fp32 in both arms - only the pooled rows change dtype.
//
//   qsa_keyf16_parity [--device N]     exit 0: identical; 1: a window differs; 77: no GPU; 2: bad argument
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_keyf16_parity: %s: %s\n", what, cudaGetErrorString(e));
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

// steps of a decode window: query i at position pos0 + i
std::vector<int32_t> make_steps(int nq, int64_t pos0, const k::QsaShapes& s) {
    std::vector<int32_t> st((size_t) nq * k::kStepCount, 0);
    for (int i = 0; i < nq; ++i) {
        int32_t* p = st.data() + (size_t) i * k::kStepCount;
        const int64_t pos = pos0 + i;
        p[k::kStepPos] = (int32_t) pos;
        p[k::kStepNKv] = (int32_t) (pos + 1);
        p[k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        p[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
    }
    return st;
}

// one select run (scores + top-k) of `nq` queries over the given keys; `kf` forces the pooled rows' dtype
// (0: fp32, 1: __half - the STRATA_QSA_KEYF16 storage); ids [nq, cap] filled on the host side
void run_path(const k::QsaShapes& s, int nq, int64_t max_blocks, int64_t cap, const std::vector<int32_t>& steps,
              const std::vector<float>& pooled, const std::vector<float>& dead, const std::vector<float>& q, int kf,
              std::vector<int32_t>& ids) {
    float* dp = nullptr;
    if (kf) {
        std::vector<__half> h(pooled.size());
        for (size_t i = 0; i < pooled.size(); ++i) h[i] = __float2half_rn(pooled[i]);
        dp = (float*) upload(h);   // the kernel reads the rows as __half under key_f16=1
    } else {
        dp = upload(pooled);
    }
    float* dd = upload(dead);
    float* dq = upload(q);
    int32_t* dst = upload(steps);
    float* sc = dalloc<float>((size_t) (nq * max_blocks));
    ck(cudaMemset(sc, 0xFF, (size_t) (nq * max_blocks) * 4), "fill scores");
    int32_t* id = dalloc<int32_t>((size_t) (nq * cap));
    ck(cudaMemset(id, 0xFF, (size_t) (nq * cap) * 4), "fill ids");
    const int64_t scratch_ints = k::qsa_topk_multi_scratch_ints(nq);
    int32_t* scratch = nullptr;
    if (scratch_ints > 0) {
        scratch = dalloc<int32_t>((size_t) scratch_ints);
        ck(cudaMemset(scratch, 0xFF, (size_t) scratch_ints * 4), "scratch junk");
    }
    k::qsa_block_scores_long(dp, dd, dq, dst, nq, max_blocks, s, sc, nullptr, -1, kf);
    k::qsa_block_topk_long(sc, dst, nq, max_blocks, cap, s, id, nullptr, -1, scratch);
    ck(cudaDeviceSynchronize(), "select");
    ids.assign((size_t) (nq * cap), -1);
    ck(cudaMemcpy(ids.data(), id, ids.size() * 4, cudaMemcpyDeviceToHost), "read ids");
    for (void* p : {(void*) dp, (void*) dd, (void*) dq, (void*) dst, (void*) sc, (void*) id, (void*) scratch})
        cudaFree(p);
}

struct Stat {
    long long windows = 0, differ = 0;
};

// one case: the same keys/queries through fp32 storage and fp16 storage; the id sets must be IDENTICAL
void run_case(const k::QsaShapes& s, int nq, int64_t n_blocks, std::mt19937& rng, Stat& st) {
    const int64_t D = s.idx_dim, H = s.idx_n_head;
    const int64_t max_blocks = n_blocks + nq + 8;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> pooled((size_t) (max_blocks * D)), dead((size_t) D), q((size_t) (nq * H * D));
    for (auto& x : pooled) x = nd(rng);
    for (auto& x : dead) x = nd(rng);
    for (auto& x : q) x = nd(rng);
    // the window's last query has n_blocks blocks; the others one position earlier each (their tails differ)
    const std::vector<int32_t> steps =
        make_steps(nq, n_blocks * s.idx_block - 1 + (int64_t) (rng() % 4u) - (nq - 1), s);

    std::vector<int32_t> ids_a, ids_b;
    run_path(s, nq, max_blocks, cap, steps, pooled, dead, q, 0, ids_a);   // fp32 storage
    run_path(s, nq, max_blocks, cap, steps, pooled, dead, q, 1, ids_b);   // fp16 storage

    long long differ = 0;
    int first_q = -1;
    int64_t first_pos = -1;
    for (int i = 0; i < nq; ++i) {
        if (std::memcmp(ids_a.data() + (size_t) i * cap, ids_b.data() + (size_t) i * cap, (size_t) cap * 4) != 0) {
            ++differ;
            if (first_q < 0) {
                first_q = i;
                for (int64_t j = 0; j < cap; ++j)
                    if (ids_a[(size_t) i * cap + j] != ids_b[(size_t) i * cap + j]) { first_pos = j; break; }
            }
        }
    }
    st.windows += nq;
    st.differ += differ;
    const std::string where = first_q >= 0 ? ", first at query " + std::to_string(first_q) + " position " +
                                           std::to_string(first_pos)
                                           : "";
    std::printf("case nq %d n_blocks %lld: %lld/%d windows differ%s\n", nq, (long long) n_blocks, differ, nq,
                where.c_str());
    if (differ && first_q >= 0) {
        const int64_t w = steps[(size_t) first_q * k::kStepCount + k::kStepWidth];
        std::printf("  fp32:");
        for (int64_t j = 0; j < std::min<int64_t>(w, 8); ++j) std::printf(" %d", ids_a[(size_t) first_q * cap + j]);
        std::printf("\n  fp16:");
        for (int64_t j = 0; j < std::min<int64_t>(w, 8); ++j) std::printf(" %d", ids_b[(size_t) first_q * cap + j]);
        std::printf("\n");
    }
}
}  // namespace

int main(int argc, char** argv) {
    int device = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) device = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: qsa_keyf16_parity [--device N]\n");
            return 2;
        }
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP: no GPU");
        return 77;
    }
    ck(cudaSetDevice(device), "cudaSetDevice");
    const k::QsaShapes s = k::qsa_real_shapes();
    std::mt19937 rng(20261213u);
    Stat st;
    for (int nq : {1, 4})
        for (int64_t nb : {(int64_t) 512, (int64_t) 2048, (int64_t) 8192}) run_case(s, nq, nb, rng, st);
    std::printf("qsa_keyf16: %lld windows, %lld differ\n", st.windows, st.differ);
    if (st.differ) {
        std::fprintf(stderr, "qsa_keyf16_parity: fp16 storage changed %lld of %lld selections\n", st.differ,
                     st.windows);
        return 1;
    }
    std::puts("qsa_keyf16_parity: fp16 storage selects the IDENTICAL cells");
    return 0;
}