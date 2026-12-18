// src/kernels/cuda/qsa_capture.cu - the QSA indexer's real-tensor capture kernel (Phase 0 of the low-precision
// research; the record format and the staging layout are include/strata/kernels/qsa_capture.hpp).  One launch
// per QSA layer per decode window, recorded into the window graph right after the decode select's scores and
// top-k (core/verify.cpp's idx_select, both select variants): it reads the window's tensors and writes the record's payload into
// the per-layer pinned staging buffer - ONLY when the capture gate (STRATA_QSA_CAPTURE_EVERY-th qualifying
// window) says so, a no-op launch otherwise.  Read-only over the selection's buffers: the selection results
// are untouched (the copy-out happens after scores+topk on the same stream).
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_capture.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {

namespace {

__global__ void qsa_capture_dump_kernel(const float* __restrict__ pooled, const float* __restrict__ dead,
                                        const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                                        const float* __restrict__ scores, const int32_t* __restrict__ sel,
                                        float* dst, const int32_t* gate, int64_t nq, int64_t max_blocks, int64_t cap,
                                        int key_f16) {
    if (*gate == 0) return;
    // the window's geometry, from the steps every block re-reads (nq <= 8: a few cached loads)
    int64_t n_active = 1, sum_w = 0;
    for (int64_t t = 0; t < nq; ++t) {
        const int32_t* st = steps + t * kStepCount;
        if ((int64_t) st[kStepNBid] + 1 > n_active) n_active = (int64_t) st[kStepNBid] + 1;   // (no std::max: the constexpr __host__ rule)
        sum_w += st[kStepWidth];
    }
    if (n_active > max_blocks) n_active = max_blocks;
    // the staging buffer's fixed regions - the same arithmetic as qsa_capture::layout (inlined: a constexpr
    // host function is not callable from device code); each region's valid item count follows above
    const size_t off_q = (size_t) max_blocks * qsa_capture::kDim;
    const size_t off_steps = off_q + (size_t) nq * qsa_capture::kHeads * qsa_capture::kDim;
    const size_t off_dead = off_steps + (size_t) nq * kStepCount;
    const size_t off_ids = off_dead + qsa_capture::kDim;
    const size_t off_scores = off_ids + (size_t) nq * cap;
    const int64_t n0 = n_active * qsa_capture::kDim;                       // pooled rows [0, n_active)
    const int64_t n1 = n0 + nq * qsa_capture::kHeads * qsa_capture::kDim;  // + q_idx
    const int64_t n2 = n1 + nq * kStepCount;                                // + steps
    const int64_t n3 = n2 + qsa_capture::kDim;                              // + dead
    const int64_t n4 = n3 + sum_w;                                          // + ids (packed per-row widths)
    const int64_t n5 = n4 + nq * max_blocks;                                // + scores (full arena width)
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n5; i += (int64_t) gridDim.x * blockDim.x) {
        if (i < n0) {   // pooled: row b = i / kDim, dim d = i % kDim; fp16 storage converted to fp32
            const int64_t b = i / qsa_capture::kDim, d = i % qsa_capture::kDim;
            dst[i] = key_f16 ? __half2float(((const __half*) pooled)[b * qsa_capture::kDim + d])
                             : pooled[b * qsa_capture::kDim + d];
        } else if (i < n1) {
            dst[off_q + (i - n0)] = q_idx[i - n0];
        } else if (i < n2) {
            ((int32_t*) dst)[off_steps + (i - n1)] = steps[i - n1];
        } else if (i < n3) {
            dst[off_dead + (i - n2)] = dead[i - n2];
        } else if (i < n4) {
            // ids: packed per row - find the row whose width prefix holds i, then the top-k output's cell
            int64_t acc = 0, t = 0;
            for (; t < nq; ++t) {
                const int64_t w = steps[t * kStepCount + kStepWidth];
                if (i - n3 < acc + w) break;
                acc += w;
            }
            ((int32_t*) dst)[off_ids + (i - n3)] = sel[t * cap + (i - n3 - acc)];
        } else {
            dst[off_scores + (i - n4)] = scores[i - n4];
        }
    }
}

}  // namespace

void qsa_capture_dump(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                      const float* scores, const int32_t* sel, float* dst_dev, const int32_t* gate_dev, int64_t nq,
                      int64_t max_blocks, int64_t cap, int key_f16, void* stream) {
    // STRATA_QSA_KEYI8: the dump stores fp32 pooled rows (dequantizing fp16 under STRATA_QSA_KEYF16); the
    // int8_g32 layout is not decodable here, so the gate refuses rather than dumping the raw bytes as fp32.
    if (qsa_key_i8() != 0) {
        std::fprintf(stderr, "qsa_capture_dump: STRATA_QSA_KEYI8 has no capture path\n");
        std::exit(1);
    }
    // the grid follows the worst-case item count (n_active <= max_blocks, sum_w <= nq * cap); the kernel's own
    // counts gate the work, so a short window just runs fewer iterations
    const int64_t worst = max_blocks * qsa_capture::kDim + nq * qsa_capture::kHeads * qsa_capture::kDim +
                          nq * kStepCount + qsa_capture::kDim + nq * cap + nq * max_blocks;
    const int blocks = (int) std::min<int64_t>((worst + 255) / 256, 2048);
    qsa_capture_dump_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(pooled, dead, q_idx, steps, scores, sel,
                                                                       dst_dev, gate_dev, nq, max_blocks, cap,
                                                                       key_f16);
}

}  // namespace strata::kernels