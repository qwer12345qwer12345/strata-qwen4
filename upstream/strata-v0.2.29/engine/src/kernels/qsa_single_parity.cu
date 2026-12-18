// src/kernels/qsa_single_parity.cu — kernel gate: does the Single MMA path change the decode
// selection beyond boundary noise?
//
// Single MMA (STRATA_SINGLE_MMA=1, singleq::score8) changes four things at once relative to the
// dp4a path it replaces — the key scale (absmax becomes a least-squares refit), the query encoding
// (±127 becomes ±32639 split across two int8 bytes), the consumption (IDP.4A SIMT becomes an
// m16n8k32 tensor-core instruction) and the tile layout (132 B per key in MMA fragment order).
// So a parity number inherited from qsa_keyi8_parity says nothing about it: this program measures
// it directly.
//
// Two selection paths run on the SAME synthetic keys and queries:
//
//   baseline — the fp32 DX scorer, launched directly through scores_dx_launch with key_f16=0 and
//              key_i8=0, then block_scores_tail_kernel.  It does NOT go through
//              qsa_block_scores_dx, because that function routes to singleq whenever
//              STRATA_SINGLE_MMA is set and singleq::enabled() is a process-wide static: the
//              baseline arm would otherwise be scored by the path under test, on a buffer whose
//              layout it does not expect.
//
//   tested   — the pooled rows stored as Single MMA tiles by singleq::store, then scored by
//              singleq::launch, which is exactly what the engine does when enabled.
//
// The gate is qsa_keyi8_parity's: median Jaccard >= 0.98 AND every swapped-out member sits within
// 1% of the baseline selection's cut score.  The case matrix is the same (nq in {2, 4} × n_blocks
// in {512, 2048, 8192}, seed 20261213) so the two gates' numbers are comparable.
//
// The `dead` key stays fp32 in both arms (block_scores_tail_kernel's); only the pooled rows change.
//
//   qsa_single_parity [--device N] [--debug]
//   exit 0: within gate; 1: a window differs; 77: no GPU; 2: bad argument
//
// This file is .cu rather than .cpp because the tested arm needs singleq::store, a __device__
// function, and singleq::launch launches a __global__ template.  Everything it calls from the
// library — scores_dx_launch, block_scores_tail_kernel, qsa_block_topk_long — is declared in a
// header, so no library change is required.

#include "strata/kernels/single.cuh"
#include "strata/kernels/single_layout.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qsa_keyi8.hpp"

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

constexpr int64_t kDim = 128;   // the compiled indexer key dim (qsa_select's IDX_DIM)

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_single_parity: %s: %s\n", what, cudaGetErrorString(e));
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

// steps of a decode window: query i at position pos0 + i (qsa_keyi8_parity's)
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

// One block per pooled row, 128 threads: singleq::store writes one element per thread and needs
// the whole block at bar.sync 1, 128.
__global__ void store_single_rows(singleq::Tile* dst, const float* __restrict__ pooled, int64_t rows) {
    const int64_t row = blockIdx.x;
    if (row < rows) singleq::store(dst, (int) row, threadIdx.x, pooled[(size_t) row * kDim + threadIdx.x]);
}

struct Arm {
    std::vector<int32_t> ids;
    std::vector<float> scores;
};

// Read back the selected ids and the score row, then release the scratch.
void collect(const k::QsaShapes& s, int nq, int64_t max_blocks, int64_t cap,
             int32_t* id, float* sco, std::vector<int32_t>* scratch_ids, Arm& out) {
    out.ids.assign((size_t) (nq * cap), -1);
    ck(cudaMemcpy(out.ids.data(), id, out.ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "read ids");
    out.scores.assign((size_t) (nq * max_blocks), 0.0f);
    ck(cudaMemcpy(out.scores.data(), sco, out.scores.size() * sizeof(float), cudaMemcpyDeviceToHost),
       "read scores");
    (void) scratch_ids;
}

void topk_and_collect(int nq, int64_t max_blocks, int64_t cap, const k::QsaShapes& s,
                      float* sco, const int32_t* steps, int32_t* id, int32_t* scratch, Arm& out) {
    k::qsa_block_topk_long(sco, steps, nq, max_blocks, cap, s, id, nullptr, -1, scratch);
    ck(cudaDeviceSynchronize(), "select");
    collect(s, nq, max_blocks, cap, id, sco, nullptr, out);
}

}  // namespace

int main(int argc, char** argv) {
    int device = 0;
    bool debug = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) device = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--debug") == 0) debug = true;
        else {
            std::fprintf(stderr, "usage: qsa_single_parity [--device N] [--debug]\n");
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
    int sms = 0;
    if (!k::scores_dx_device(sms)) {
        std::fprintf(stderr, "qsa_single_parity: the fp32 DX scorer is unavailable on this device\n");
        return 2;
    }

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

            float* dp = upload(pooled);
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

            // ---- baseline: the fp32 DX scorer, launched directly ----
            Arm base;
            {
                switch (nq) {
                    case 1: k::scores_dx_launch<1>(dp, dq, dst, max_blocks, sco, sms, (cudaStream_t) 0, 0, 0); break;
                    case 2: k::scores_dx_launch<2>(dp, dq, dst, max_blocks, sco, sms, (cudaStream_t) 0, 0, 0); break;
                    case 3: k::scores_dx_launch<3>(dp, dq, dst, max_blocks, sco, sms, (cudaStream_t) 0, 0, 0); break;
                    case 4: k::scores_dx_launch<4>(dp, dq, dst, max_blocks, sco, sms, (cudaStream_t) 0, 0, 0); break;
                    case 5: k::scores_dx_launch<5>(dp, dq, dst, max_blocks, sco, sms, (cudaStream_t) 0, 0, 0); break;
                    case 6: k::scores_dx_launch<6>(dp, dq, dst, max_blocks, sco, sms, (cudaStream_t) 0, 0, 0); break;
                    case 7: k::scores_dx_launch<7>(dp, dq, dst, max_blocks, sco, sms, (cudaStream_t) 0, 0, 0); break;
                    default: k::scores_dx_launch<8>(dp, dq, dst, max_blocks, sco, sms, (cudaStream_t) 0, 0, 0); break;
                }
                k::block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) 0>>>(dd, dq, dst, max_blocks, sco);
                ck(cudaGetLastError(), "baseline scores");
                topk_and_collect(nq, max_blocks, cap, s, sco, dst, id, scratch, base);
            }

            // ---- tested: the same rows stored as Single MMA tiles, then scored by singleq ----
            Arm arm;
            {
                const int64_t tile_rows = singleq::rows((uint64_t) max_blocks);
                singleq::Tile* tiles = dalloc<singleq::Tile>((size_t) tile_rows);
                store_single_rows<<<(unsigned) max_blocks, (unsigned) kDim>>>(tiles, dp, max_blocks);
                ck(cudaGetLastError(), "store tiles");
                ck(cudaDeviceSynchronize(), "store tiles sync");

                switch (nq) {
                    case 1: singleq::launch<1>(tiles, dq, dst, (int) max_blocks, sco, (cudaStream_t) 0); break;
                    case 2: singleq::launch<2>(tiles, dq, dst, (int) max_blocks, sco, (cudaStream_t) 0); break;
                    case 3: singleq::launch<3>(tiles, dq, dst, (int) max_blocks, sco, (cudaStream_t) 0); break;
                    case 4: singleq::launch<4>(tiles, dq, dst, (int) max_blocks, sco, (cudaStream_t) 0); break;
                    case 5: singleq::launch<5>(tiles, dq, dst, (int) max_blocks, sco, (cudaStream_t) 0); break;
                    case 6: singleq::launch<6>(tiles, dq, dst, (int) max_blocks, sco, (cudaStream_t) 0); break;
                    case 7: singleq::launch<7>(tiles, dq, dst, (int) max_blocks, sco, (cudaStream_t) 0); break;
                    default: singleq::launch<8>(tiles, dq, dst, (int) max_blocks, sco, (cudaStream_t) 0); break;
                }
                k::block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) 0>>>(dd, dq, dst, max_blocks, sco);
                ck(cudaGetLastError(), "singleq scores");
                topk_and_collect(nq, max_blocks, cap, s, sco, dst, id, scratch, arm);
                cudaFree(tiles);
            }

            if (debug && nq == 2 && nb == 512) {
                std::printf("[debug] q0 blocks 0..15: fp32 baseline | singleq\n");
                for (int64_t b = 0; b < 16; ++b)
                    std::printf("  b%02lld  base %11.5f   singleq %11.5f\n", (long long) b,
                                base.scores[(size_t) b], arm.scores[(size_t) b]);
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
                size_t inter = 0, ia = 0, ib = 0;
                while (ia < sa.size() && ib < sb.size()) {
                    if (sa[ia] == sb[ib]) { ++inter; ++ia; ++ib; }
                    else if (sa[ia] < sb[ib]) ++ia;
                    else ++ib;
                }
                const size_t uni = sa.size() + sb.size() - inter;
                jacs.push_back(uni ? (double) inter / (double) uni : 1.0);
                ++windows;
                const int64_t n_kv = steps[(size_t) i * k::kStepCount + k::kStepNKv];
                if (n_kv > w) {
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

            for (void* p : {(void*) dp, (void*) dd, (void*) dq, (void*) dst, (void*) sco, (void*) id,
                            (void*) scratch})
                cudaFree(p);
        }

    std::sort(jacs.begin(), jacs.end());
    const double med = jacs.empty() ? 1.0 : jacs[jacs.size() / 2];
    std::printf("qsa_single: %lld windows, median Jaccard %.4f, out-of-gate swaps %lld (worst %.4f of cut)\n",
                windows, med, worst_viol, worst_dev);
    if (med < 0.98 || worst_viol > 0) {
        std::fprintf(stderr,
                     "qsa_single_parity: median Jaccard %.4f < 0.98 or %lld swaps beyond 1%% of cut\n",
                     med, worst_viol);
        return 1;
    }
    std::puts("qsa_single_parity: Single MMA selects within the boundary gate");
    return 0;
}