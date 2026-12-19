// src/kernels/qsa_keyi8_parity.cpp - kernel gate: does STRATA_QSA_KEYI8's int8_g32 pooled-key STORAGE change the
// decode selection beyond boundary noise?  Like qsa_keyf16_parity it runs the REAL selection path - the DX scorer
// (qsa_block_scores_long -> block_scores_dx_kernel, the decode caller's STRATA_SELECT_LONG/STRATA_SCORES_DX branch)
// - twice on the SAME synthetic keys/queries: once with the pooled rows uploaded fp32 (key_i8=0, the baseline) and
// once with them quantized to the int8_g32 layout the producer writes (key_i8=1: dequant->fp16 dot; key_i8=2: the
// __dp4a consumer).  The selected cell-id sets need NOT match - int8 keys are a lossy storage, so this gate is a
// Jaccard, not an exact match: median Jaccard >= 0.98 AND every swapped-out member (a cell the two arms disagree
// on) sits within 1% of the baseline selection's cut score, i.e. the flips are boundary ties, not mid-list errors.
// The case matrix is qsa_keyf16_parity's (nq in {2, 4} x n_blocks in {512, 2048, 8192}, seed 20261213); nq starts
// at 2 because the DX scorer - the only reader of the int8 rows - gates nq >= 2.  The `dead` key stays fp32 in
// both arms (block_scores_tail_kernel's); only the pooled rows change encoding.
//
//   qsa_keyi8_parity [--mode 1|2] [--device N]   exit 0: within gate; 1: a window differs; 77: no GPU; 2: bad argument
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
constexpr int64_t kDim = 128;          // the compiled indexer key dim (qsa_select's IDX_DIM)
constexpr int64_t kRowBytes = kDim + kDim / 16 + 24;   // 128 i8 + 4 fp16 scales + 24 padding = 160 B

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_keyi8_parity: %s: %s\n", what, cudaGetErrorString(e));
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

// steps of a decode window: query i at position pos0 + i (qsa_keyf16_parity's)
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

// one fp32 row -> the int8_g32 encoding the producer's i8q_store_row writes: per 32-dim group, scale =
// absmax/127 (fp32, 0 -> 1), round-half-even clamp [-127, 127] int8, the scale stored as __half.  The consumer
// dequantizes with that fp16 scale, so the host encodes exactly what the device would have stored.
void quant_row_i8(const float* row, int8_t* out, __half* scales) {
    for (int g = 0; g < 4; ++g) {
        float a = 0.0f;
        for (int e = 0; e < 32; ++e) a = fmaxf(a, fabsf(row[g * 32 + e]));
        float s = a / 127.0f;
        if (s == 0.0f) s = 1.0f;
        scales[g] = __float2half_rn(s);
        for (int e = 0; e < 32; ++e) {
            float q = rintf(row[g * 32 + e] / s);
            q = fminf(fmaxf(q, -127.0f), 127.0f);
            out[g * 32 + e] = (int8_t) q;
        }
    }
}

struct Arm {
    std::vector<int32_t> ids;
    std::vector<float> scores;
};

// one select run of `nq` queries; `int8` picks the pooled encoding (fp32 baseline vs the int8_g32 layout) and
// `mode` the DX consumer (1: dequant->fp16 dot, 2: __dp4a).  Returns the selected ids and the scores row.
void run_path(const k::QsaShapes& s, int nq, int64_t max_blocks, int64_t cap, const std::vector<int32_t>& steps,
              const std::vector<float>& pooled, const std::vector<float>& dead, const std::vector<float>& q,
              bool int8, int mode, Arm& out) {
    void* dp = nullptr;
    if (int8) {
        // the int8_g32 layout: per row, 128 int8 then 4 __half scales (offset kDim), kRowBytes = 160 apart
        std::vector<int8_t> row((size_t) max_blocks * kRowBytes);
        for (int64_t b = 0; b < max_blocks; ++b) {
            int8_t* r = row.data() + (size_t) b * kRowBytes;
            quant_row_i8(pooled.data() + (size_t) b * kDim, r, reinterpret_cast<__half*>(r + kDim));
        }
        dp = upload(row);
    } else {
        dp = upload(pooled);
    }
    float* dd = upload(dead);
    float* dq = upload(q);
    int32_t* dst = upload(steps);
    float* sco = dalloc<float>((size_t) (nq * max_blocks));
    ck(cudaMemset(sco, 0xFF, (size_t) (nq * max_blocks) * 4), "fill scores");
    int32_t* id = dalloc<int32_t>((size_t) (nq * cap));
    ck(cudaMemset(id, 0xFF, (size_t) (nq * cap) * 4), "fill ids");
    const int64_t scratch_ints = k::qsa_topk_multi_scratch_ints(nq);
    int32_t* scratch = nullptr;
    if (scratch_ints > 0) {
        scratch = dalloc<int32_t>((size_t) scratch_ints);
        ck(cudaMemset(scratch, 0xFF, (size_t) scratch_ints * 4), "scratch junk");
    }
    k::qsa_block_scores_long((float*) dp, dd, dq, dst, nq, max_blocks, s, sco, nullptr, -1, 0, int8 ? mode : 0);
    k::qsa_block_topk_long(sco, dst, nq, max_blocks, cap, s, id, nullptr, -1, scratch);
    ck(cudaDeviceSynchronize(), "select");
    out.ids.assign((size_t) (nq * cap), -1);
    ck(cudaMemcpy(out.ids.data(), id, out.ids.size() * 4, cudaMemcpyDeviceToHost), "read ids");
    out.scores.assign((size_t) (nq * max_blocks), 0.0f);
    ck(cudaMemcpy(out.scores.data(), sco, (size_t) (nq * max_blocks) * 4, cudaMemcpyDeviceToHost), "read scores");
    for (void* p : {dp, (void*) dd, (void*) dq, (void*) dst, (void*) sco, (void*) id, (void*) scratch})
        cudaFree(p);
}
}  // namespace

int main(int argc, char** argv) {
    int device = 0, mode = 1;
    bool debug = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) device = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--debug") == 0) debug = true;
        else {
            std::fprintf(stderr, "usage: qsa_keyi8_parity [--mode 1|2] [--device N] [--debug]\n");
            return 2;
        }
    }
    if (mode != 1 && mode != 2) {
        std::fprintf(stderr, "qsa_keyi8_parity: --mode must be 1 (fp16 dot) or 2 (dp4a)\n");
        return 2;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP: no GPU");
        return 77;
    }
    ck(cudaSetDevice(device), "cudaSetDevice");
    const k::QsaShapes s = k::qsa_real_shapes();
    std::mt19937 rng(20261213u);
    std::vector<double> jacs;
    long long windows = 0, worst_viol = 0;
    double worst_dev = 0.0;
    for (int nq : {2, 4})
        for (int64_t nb : {(int64_t) 512, (int64_t) 2048, (int64_t) 8192}) {
            const int64_t D = s.idx_dim, H = s.idx_n_head;
            const int64_t max_blocks = nb + nq + 8;
            const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> pooled((size_t) (max_blocks * D)), dead((size_t) D), q((size_t) (nq * H * D));
            for (auto& x : pooled) x = nd(rng);
            for (auto& x : dead) x = nd(rng);
            for (auto& x : q) x = nd(rng);
            const std::vector<int32_t> steps =
                make_steps(nq, nb * s.idx_block - 1 + (int64_t) (rng() % 4u) - (nq - 1), s);
            Arm base, arm;
            run_path(s, nq, max_blocks, cap, steps, pooled, dead, q, false, 0, base);
            run_path(s, nq, max_blocks, cap, steps, pooled, dead, q, true, mode, arm);
            if (debug && nq == 2 && nb == 512) {   // the diagnosis dump: what the tested arm actually computed
                const int ref = mode == 1 ? 2 : 1;
                Arm other;
                run_path(s, nq, max_blocks, cap, steps, pooled, dead, q, true, ref, other);
                std::printf("[debug] q0 blocks 0..15: baseline | mode%d tested | mode%d ref | host fp32-dequant\n", mode,
                            ref);
                std::vector<int8_t> row((size_t) kDim);
                std::vector<__half> sc4(4);
                for (int64_t b = 0; b < 16; ++b) {
                    quant_row_i8(pooled.data() + (size_t) b * kDim, row.data(), sc4.data());
                    float host = 0.0f;
                    for (int h = 0; h < 4; ++h) {
                        float d = 0.0f;
                        for (int e = 0; e < 128; ++e)
                            d += (float) row[e] * __half2float(sc4[e / 32]) * q[(size_t) h * kDim + e];
                        host += d > 0.0f ? d : 0.0f;
                    }
                    std::printf("  b%02lld  base %11.5f   m%d %11.5f   m%d %11.5f   host %11.5f\n", (long long) b,
                                base.scores[(size_t) b], mode, arm.scores[(size_t) b], ref,
                                other.scores[(size_t) b], host);
                }
                long long bad = 0;
                for (int i = 0; i < nq; ++i)
                    for (int64_t b = 0; b < max_blocks; ++b)
                        if (!std::isfinite(arm.scores[(size_t) i * max_blocks + b])) ++bad;
                std::printf("[debug] non-finite tested-arm scores: %lld\n", bad);
            }
            for (int i = 0; i < nq; ++i) {
                const int64_t w = steps[(size_t) i * k::kStepCount + k::kStepWidth];
                const int32_t* a = base.ids.data() + (size_t) i * cap;
                const int32_t* b = arm.ids.data() + (size_t) i * cap;
                const float* sc = base.scores.data() + (size_t) i * max_blocks;
                std::vector<int32_t> sa(a, a + w), sb(b, b + w);
                std::sort(sa.begin(), sa.end());
                std::sort(sb.begin(), sb.end());
                // Jaccard
                size_t inter = 0, ia = 0, ib = 0;
                while (ia < sa.size() && ib < sb.size()) {
                    if (sa[ia] == sb[ib]) { ++inter; ++ia; ++ib; }
                    else if (sa[ia] < sb[ib]) ++ia;
                    else ++ib;
                }
                const size_t uni = sa.size() + sb.size() - inter;
                const double jac = uni ? (double) inter / (double) uni : 1.0;
                jacs.push_back(jac);
                ++windows;
                const int64_t n_kv = steps[(size_t) i * k::kStepCount + k::kStepNKv];
                if (n_kv > w) {   // a real top-k (not the all-selected identity): there is a cut to check against
                    // cut = the lowest baseline score among the baseline-selected cells (the boundary)
                    float cut = sc[sa.front() / s.idx_block];
                    for (int32_t c : sa) cut = fminf(cut, sc[c / s.idx_block]);
                    std::vector<int32_t> sym;
                    {
                        size_t x = 0, y = 0;
                        while (x < sa.size() && y < sb.size()) {
                            if (sa[x] == sb[y]) { ++x; ++y; }
                            else if (sa[x] < sb[y]) { sym.push_back(sa[x++]); }
                            else { sym.push_back(sb[y++]); }
                        }
                        while (x < sa.size()) sym.push_back(sa[x++]);
                        while (y < sb.size()) sym.push_back(sb[y++]);
                    }
                    for (int32_t c : sym) {
                        const double dev = fabs((double) sc[c / s.idx_block] - (double) cut);
                        const double tol = 0.01 * (double) cut + 1e-4;
                        if (dev > tol) ++worst_viol;
                        if (cut != 0.0f) worst_dev = fmax(worst_dev, dev / (double) fabs(cut));
                    }
                }
            }
        }
    std::sort(jacs.begin(), jacs.end());
    const double med = jacs.empty() ? 1.0 : jacs[jacs.size() / 2];
    std::printf("qsa_keyi8 mode %d: %lld windows, median Jaccard %.4f, out-of-gate swaps %lld (worst %.4f of cut)\n",
                mode, windows, med, worst_viol, worst_dev);
    if (med < 0.98 || worst_viol > 0) {
        std::fprintf(stderr, "qsa_keyi8_parity: median Jaccard %.4f < 0.98 or %lld swaps beyond 1%% of cut\n", med,
                     worst_viol);
        return 1;
    }
    std::puts("qsa_keyi8_parity: int8 storage selects within the boundary gate");
    return 0;
}