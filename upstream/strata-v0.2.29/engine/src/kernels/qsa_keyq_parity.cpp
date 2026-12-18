// src/kernels/qsa_keyq_parity.cpp - PR-2 quality gate: does quantizing the QSA indexer's pooled keys change the
// decode selection?  Synthetic keys/queries (no model), NO kernel change: the gate applies a quantize->dequantize
// round-trip to the host key buffers (the pooled rows and the dead key, the fp32 state indexer_key_append
// maintains), then runs the SAME select path - qsa_block_scores_long + qsa_block_topk_long, the decode caller's
// (core/verify.cpp's STRATA_SELECT_LONG branch) - on the fp32 keys and on the round-tripped keys, and diffs the
// selected cell-id sets per query window.  Informational: prints the ids-diff rate and the Jaccard of the id
// sets; exit 0 when it ran.  The kernels' pooled rows are read as fp32 here (key_f16 forced 0) whatever
// STRATA_QSA_KEYF16 says - the STORAGE question is qsa_keyf16_parity's.
//
//   STRATA_QSA_KEYQ=fp16: round every key value to nearest fp16 (no scale - the keys are RMS-normed);
//                     =int8: per-row (per 128-dim pooled row, and the dead row) symmetric int8, scale =
//                     max_abs/127, round to nearest, clamp to [-127, 127], dequantize; unset: both modes.
//                     (Per-block IS per-row here: one pooled row = one 128-dim block.)
//
//   qsa_keyq_parity [--device N]     exit 0: ran (metrics printed); 77: no GPU; 2: bad argument or env value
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
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_keyq_parity: %s: %s\n", what, cudaGetErrorString(e));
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

enum KeyQ { KQ_FP16 = 0, KQ_INT8 = 1 };
const char* keyq_name(KeyQ m) { return m == KQ_FP16 ? "fp16" : "int8"; }

// one fp32 value -> nearest fp16 -> back to fp32
float rt_fp16(float x) { return __half2float(__float2half_rn(x)); }

// per-row symmetric int8 round-trip: scale = max_abs / 127, q = clamp(round(x / scale)), out = q * scale
void rt_int8_row(const float* in, float* out, int64_t D) {
    float max_abs = 0.0f;
    for (int64_t i = 0; i < D; ++i) max_abs = std::max(max_abs, std::fabs(in[i]));
    if (max_abs == 0.0f) {
        for (int64_t i = 0; i < D; ++i) out[i] = 0.0f;
        return;
    }
    const float scale = max_abs / 127.0f;
    for (int64_t i = 0; i < D; ++i) {
        float q = std::nearbyintf(in[i] / scale);   // round to nearest (the process's mode, RNE by default)
        q = std::min(127.0f, std::max(-127.0f, q));
        out[i] = q * scale;
    }
}

// Jaccard of two ascending, duplicate-free id sets (the top-k emits cells ascending)
double jaccard(const int32_t* a, int64_t na, const int32_t* b, int64_t nb) {
    int64_t i = 0, j = 0, inter = 0;
    while (i < na && j < nb) {
        if (a[i] == b[j]) { ++inter; ++i; ++j; }
        else if (a[i] < b[j]) ++i;
        else ++j;
    }
    const int64_t uni = na + nb - inter;
    return uni == 0 ? 1.0 : (double) inter / (double) uni;
}

// one select run (scores + top-k) of `nq` queries over the given keys; ids [nq, cap] filled on the host side
void run_path(const k::QsaShapes& s, int nq, int64_t max_blocks, int64_t cap, const std::vector<int32_t>& steps,
              const std::vector<float>& pooled, const std::vector<float>& dead, const std::vector<float>& q,
              std::vector<int32_t>& ids) {
    float* dp = upload(pooled);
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
    k::qsa_block_scores_long(dp, dd, dq, dst, nq, max_blocks, s, sc, nullptr, -1, 0);   // key_f16=0: this gate tests the quantization, not the fp16 STORAGE (qsa_keyf16_parity does)
    k::qsa_block_topk_long(sc, dst, nq, max_blocks, cap, s, id, nullptr, -1, scratch);
    ck(cudaDeviceSynchronize(), "select");
    ids.assign((size_t) (nq * cap), -1);
    ck(cudaMemcpy(ids.data(), id, ids.size() * 4, cudaMemcpyDeviceToHost), "read ids");
    for (void* p : {(void*) dp, (void*) dd, (void*) dq, (void*) dst, (void*) sc, (void*) id, (void*) scratch}) cudaFree(p);
}

struct ModeStat {
    long long windows = 0, differ = 0;
    double jac_sum = 0.0, jac_min = 1.0;
};

void run_case(const k::QsaShapes& s, int nq, int64_t n_blocks, KeyQ mode, std::mt19937& rng, ModeStat& st) {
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

    // the gate's whole perturbation: quantize->dequantize the host keys; the kernels' arithmetic is untouched
    std::vector<float> pooled_q((size_t) (max_blocks * D)), dead_q((size_t) D);
    if (mode == KQ_FP16) {
        for (size_t i = 0; i < pooled.size(); ++i) pooled_q[i] = rt_fp16(pooled[i]);
        for (size_t i = 0; i < dead.size(); ++i) dead_q[i] = rt_fp16(dead[i]);
    } else {
        for (int64_t b = 0; b < max_blocks; ++b) rt_int8_row(&pooled[(size_t) b * D], &pooled_q[(size_t) b * D], D);
        rt_int8_row(dead.data(), dead_q.data(), D);
    }

    std::vector<int32_t> ids_a, ids_b;
    run_path(s, nq, max_blocks, cap, steps, pooled, dead, q, ids_a);
    run_path(s, nq, max_blocks, cap, steps, pooled_q, dead_q, q, ids_b);

    long long differ = 0;
    double jac = 0.0, jac_min = 1.0;
    for (int i = 0; i < nq; ++i) {
        const int64_t w = steps[(size_t) i * k::kStepCount + k::kStepWidth];
        const double j = jaccard(ids_a.data() + (size_t) i * cap, w, ids_b.data() + (size_t) i * cap, w);
        if (j < 1.0) ++differ;
        jac += j;
        jac_min = std::min(jac_min, j);
    }
    st.windows += nq;
    st.differ += differ;
    st.jac_sum += jac;
    st.jac_min = std::min(st.jac_min, jac_min);
    std::printf("case nq %d n_blocks %lld mode %s: %lld/%d windows differ, Jaccard mean %.4f min %.4f\n", nq,
                (long long) n_blocks, keyq_name(mode), differ, nq, jac / nq, jac_min);
}
}  // namespace

int main(int argc, char** argv) {
    int device = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) device = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: qsa_keyq_parity [--device N]\n");
            return 2;
        }
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP: no GPU");
        return 77;
    }
    ck(cudaSetDevice(device), "cudaSetDevice");
    // STRATA_QSA_KEYQ read once, like the STRATA_QSA_ROWS gate in qsa_select.cu
    static const int mode_env = []() -> int {
        const char* v = std::getenv("STRATA_QSA_KEYQ");
        if (v == nullptr || v[0] == '\0') return 2;          // unset: both modes
        if (std::strcmp(v, "fp16") == 0) return (int) KQ_FP16;
        if (std::strcmp(v, "int8") == 0) return (int) KQ_INT8;
        return -1;
    }();
    if (mode_env == -1) {
        std::fprintf(stderr, "qsa_keyq_parity: STRATA_QSA_KEYQ must be fp16 or int8\n");
        return 2;
    }
    const k::QsaShapes s = k::qsa_real_shapes();
    std::mt19937 rng(20261213u);
    for (KeyQ mode : {KQ_FP16, KQ_INT8}) {
        if (mode_env != 2 && mode != (KeyQ) mode_env) continue;
        ModeStat st;
        for (int nq : {1, 4})
            for (int64_t nb : {(int64_t) 512, (int64_t) 2048, (int64_t) 8192})
                run_case(s, nq, nb, mode, rng, st);
        std::printf("qsa_keyq mode %s: %lld windows, %lld differ (%.2f%%), Jaccard mean %.4f min %.4f\n",
                    keyq_name(mode), st.windows, st.differ, 100.0 * (double) st.differ / (double) st.windows,
                    st.jac_sum / (double) st.windows, st.jac_min);
    }
    return 0;
}