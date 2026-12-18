// src/kernels/qsa_tc_i8_parity.cpp - prefill selection under STRATA_QSA_KEYI8=2 on the REAL scorer paths:
// TC (qsa_block_scores_tc + qsa_block_topk, the prompt-path call site1 uses) and DX (qsa_block_scores_long ->
// the plain/DX tiles, the v3b prefill path).  One arm per process (qsa_key_i8() caches the env once):
//
//   qsa_tc_i8_parity --arm fp32|tc-i8|dx-i8|dx-2s --dist gauss|heavy|sparse|rms --dump <file> [--device N]
//
// Geometry: prefill tile - nq=256 queries at the end of a 128K prompt (pos0 = max_blocks*R - nq),
// max_blocks = 131072/4 + 2.  Keys: fp32 arm uploads the fp32 pool; the i8 arms upload the int8_g32
// encoding (qsa.cu's i8q_store_row: per-32 group scale absmax/127 as __half, rint clamp [-127,127]).
// Dump: ids [nq*cap] int32 then scores [nq*max_blocks] fp32, raw.  The driver compares Jaccard + cut margin.
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
constexpr int64_t kDim = 128;
constexpr int64_t kRowBytes = kDim + kDim / 16 + 24;   // 160: int8 data + half scales + 24 B pad (32 B row aligned)
constexpr int64_t kNQ = 256;                      // site1's sel_batch tile
constexpr int64_t kMaxBlocks = 131072 / 4 + 2;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_tc_i8_parity: %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr; ck(cudaMalloc((void**) &p, n * sizeof(T) + 64), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "cudaMemset"); return p;
}
template <typename T> T* upload(const std::vector<T>& h) {
    T* d = dalloc<T>(h.size());
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload"); return d;
}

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

std::vector<float> gen(const std::string& dist, int64_t n, std::mt19937& rng, int64_t rows, int64_t dim) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> v((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        float x;
        if (dist == "heavy") { const float a = nd(rng), b = nd(rng); x = a / (0.25f + fabsf(b)); }
        else if (dist == "sparse") { x = (rng() % 100u < 5u) ? nd(rng) * 10.0f : nd(rng) * 0.3f; }
        else x = nd(rng);
        v[(size_t) i] = x;
    }
    if (dist == "rms")
        for (int64_t r = 0; r < rows; ++r) {
            float ss = 0.0f;
            for (int64_t e = 0; e < dim; ++e) ss += v[(size_t) r * dim + e] * v[(size_t) r * dim + e];
            const float inv = 1.0f / sqrtf(ss / dim + 1e-12f);
            for (int64_t e = 0; e < dim; ++e) v[(size_t) r * dim + e] *= inv;
        }
    return v;
}
}  // namespace

int main(int argc, char** argv) {
    std::string arm = "tc-i8", dist = "gauss", dump;
    int device = 0;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--arm") && i + 1 < argc) arm = argv[++i];
        else if (!std::strcmp(argv[i], "--dist") && i + 1 < argc) dist = argv[++i];
        else if (!std::strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
        else if (!std::strcmp(argv[i], "--device") && i + 1 < argc) device = std::atoi(argv[++i]);
        else { std::fprintf(stderr, "usage: qsa_tc_i8_parity --arm fp32|tc-i8|dx-i8|dx-2s --dist gauss|heavy|sparse|rms --dump <file>\n"); return 2; }
    }
    setenv("STRATA_QSA_KEYI8", arm == "fp32" ? "0" : "2", 1);
    setenv("STRATA_QSA_2S", arm == "dx-2s" ? "1" : "0", 1);
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { std::puts("SKIP: no GPU"); return 77; }
    ck(cudaSetDevice(device), "cudaSetDevice");

    const k::QsaShapes s = k::qsa_real_shapes();
    std::mt19937 rng(20261213u);
    const int64_t H = s.idx_n_head, D = s.idx_dim;
    std::vector<float> pooled = gen(dist, kMaxBlocks * D, rng, kMaxBlocks, D);
    std::vector<float> dead = gen(dist, D, rng, 1, D);
    std::vector<float> q = gen(dist, kNQ * H * D, rng, kNQ * H, D);
    std::vector<int32_t> steps((size_t) kNQ * k::kStepCount, 0);
    for (int64_t i = 0; i < kNQ; ++i) {
        int32_t* p = steps.data() + (size_t) i * k::kStepCount;
        const int64_t pos = kMaxBlocks * 4 - kNQ + i;
        p[k::kStepPos] = (int32_t) pos;
        p[k::kStepNKv] = (int32_t) (pos + 1);
        p[k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        p[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
    }

    void* dp = nullptr;
    if (arm == "fp32") dp = upload(pooled);
    else {
        std::vector<int8_t> row((size_t) kMaxBlocks * kRowBytes);
        for (int64_t b = 0; b < kMaxBlocks; ++b)
            quant_row_i8(pooled.data() + (size_t) b * D, row.data() + (size_t) b * kRowBytes,
                         reinterpret_cast<__half*>(row.data() + (size_t) b * kRowBytes + D));
        dp = upload(row);
    }
    float* dd = upload(dead);
    float* dq = upload(q);
    int32_t* dst = upload(steps);
    float* sco = dalloc<float>((size_t) kNQ * kMaxBlocks);
    ck(cudaMemset(sco, 0xFF, (size_t) kNQ * kMaxBlocks * 4), "fill scores");
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    int32_t* id = dalloc<int32_t>((size_t) kNQ * cap);
    ck(cudaMemset(id, 0xFF, (size_t) kNQ * cap * 4), "fill ids");
    const int64_t scratch_ints = k::qsa_topk_multi_scratch_ints(kNQ);
    int32_t* scratch = nullptr;
    if (scratch_ints > 0) { scratch = dalloc<int32_t>(scratch_ints); ck(cudaMemset(scratch, 0xFF, scratch_ints * 4), "scratch"); }

    if (arm == "fp32" || arm == "tc-i8") {
        const bool ok = k::qsa_block_scores_tc((float*) dp, dd, dq, dst, kNQ, kMaxBlocks, s, sco, nullptr, -1);
        if (!ok) { std::fprintf(stderr, "qsa_tc_i8_parity: tc did not run (geometry)\n"); return 1; }
        k::qsa_block_topk(sco, dst, kNQ, kMaxBlocks, cap, s, id, nullptr, -1);
    } else if (arm == "dx-2s") {
        // Two-stage scan: stage 1 ranks blocks by a chunk-mean summary (bsum), stage 2 scores only the
        // stage-1 top-k with the exact DX int8 tiles.  bsum mirrors what the append kernel writes: per block,
        // 8 chunks of 16 dims, fp32 mean rounded to __half once, packed as 4 __half2 (= 4 float words).  The
        // harness has no rope rotation, so the fp32 pooled row IS the pre-quantization row the summary is of.
        std::vector<float> bsum((size_t) kMaxBlocks * 4);
        for (int64_t b = 0; b < kMaxBlocks; ++b) {
            const float* row = pooled.data() + (size_t) b * D;
            for (int c = 0; c < 4; ++c) {
                float m0 = 0.0f, m1 = 0.0f;
                for (int e = 0; e < 16; ++e) { m0 += row[c * 32 + e]; m1 += row[c * 32 + 16 + e]; }
                __half2 h = __floats2half2_rn(m0 * (1.0f / 16.0f), m1 * (1.0f / 16.0f));
                float fw; std::memcpy(&fw, &h, 4);
                bsum[(size_t) b * 4 + c] = fw;
            }
        }
        float* db = upload(bsum);
        float* s1 = dalloc<float>((size_t) kMaxBlocks + 2);
        int32_t* cand = dalloc<int32_t>((size_t) k::kQsa2sCandCap * s.idx_block);
        k::qsa_block_scores((float*) dp, dd, dq, dst, kNQ, kMaxBlocks, s, sco, nullptr, -1, -1, db, s1, cand);
        k::qsa_block_topk(sco, dst, kNQ, kMaxBlocks, cap, s, id, nullptr, -1);
        // debug: dump the last tile's stage-1 scores and candidate cells
        {
            std::vector<float> hs1((size_t) kMaxBlocks + 2);
            std::vector<int32_t> hcand((size_t) k::kQsa2sCandCap * s.idx_block);
            cudaMemcpy(hs1.data(), s1, hs1.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hcand.data(), cand, hcand.size() * 4, cudaMemcpyDeviceToHost);
            FILE* fs1 = std::fopen("/tmp/parity2_dx-2s.s1", "wb");
            if (fs1) { std::fwrite(hs1.data(), 4, hs1.size(), fs1); std::fclose(fs1); }
            FILE* fcd = std::fopen("/tmp/parity2_dx-2s.cand", "wb");
            if (fcd) { std::fwrite(hcand.data(), 4, hcand.size(), fcd); std::fclose(fcd); }
            std::fprintf(stderr, "parity: dumped s1/cand (last tile)\n");
        }
    } else {
        k::qsa_block_scores((float*) dp, dd, dq, dst, kNQ, kMaxBlocks, s, sco, nullptr, -1);
        k::qsa_block_topk(sco, dst, kNQ, kMaxBlocks, cap, s, id, nullptr, -1);
    }
    ck(cudaDeviceSynchronize(), "select");

    if (dump.empty()) dump = "/tmp/qsa_tc_i8_" + arm + "_" + dist + ".bin";
    FILE* f = std::fopen(dump.c_str(), "wb");
    if (!f) { std::perror(dump.c_str()); return 2; }
    {
        std::vector<int32_t> h((size_t) kNQ * cap);
        ck(cudaMemcpy(h.data(), id, h.size() * 4, cudaMemcpyDeviceToHost), "read ids");
        std::fwrite(h.data(), 4, h.size(), f);
        std::vector<float> sc((size_t) kNQ * kMaxBlocks);
        ck(cudaMemcpy(sc.data(), sco, sc.size() * 4, cudaMemcpyDeviceToHost), "read scores");
        std::fwrite(sc.data(), 4, sc.size(), f);
    }
    std::fclose(f);
    if (arm != "fp32") {
        std::FILE* pf = std::fopen((dump + ".pool").c_str(), "wb");
        std::vector<int8_t> qrow((size_t) kMaxBlocks * kRowBytes);
        for (int64_t b = 0; b < kMaxBlocks; ++b)
            quant_row_i8(pooled.data() + (size_t) b * D, qrow.data() + (size_t) b * kRowBytes,
                         reinterpret_cast<__half*>(qrow.data() + (size_t) b * kRowBytes + D));
        std::fwrite(qrow.data(), 1, qrow.size(), pf); std::fclose(pf);
        std::FILE* qf = std::fopen((dump + ".q").c_str(), "wb");
        std::fwrite(q.data(), 4, q.size(), qf); std::fclose(qf);
    }
    std::printf("qsa_tc_i8_parity: arm=%s dist=%s cap=%lld dumped %s\n", arm.c_str(), dist.c_str(), (long long) cap, dump.c_str());
    return 0;
}