// src/kernels/qsa_keyreal.cpp - Phase 0 of the indexer low-precision research, offline half: the REPLAY gate.
// It runs quantization schemes on the REAL keys/queries captured from decode (STRATA_QSA_CAPTURE's cap-l*.rec
// files; kernels/qsa_capture.hpp's record format), algorithm-level: a host-side quantize->dequantize round-trip
// over the record's pooled keys and dead key (the values land back in fp32 buffers - the kernels are untouched;
// integer-domain kernels are a later phase), then the SAME select path the decode caller runs -
// qsa_block_scores_long + qsa_block_topk_long - on the fp32 keys (baseline) and on the round-tripped keys, and
// the selected cell-id sets are compared per query window.  Also reports the baseline's cut margin (the cell
// score at rank k vs k+1) and the swapped-out/swapped-in members' baseline rank + original score.
//
// Schemes (--scheme; "all" runs every one): fp16 (round to nearest fp16, no scale - the keys are RMS-normed);
// int8 symmetric absmax (scale = max_abs/127, round to nearest, clamp +-127) per-tensor / per-row (one 128-dim
// pooled row) / per-group(32) / per-group(64) within a row; int8_mse (per row, the scale minimizing the
// round-trip squared error, golden-section over log scale); nf4_g16 / nf4_g32 (the NF4 codebook of the standard
// normal, per-group absmax scale, nearest codebook entry); hadamard_int8 (FWHT-128 of each row, int8 per-tensor
// over the transformed matrix, inverse transform on dequant).  The dead key takes the same scheme as the pooled
// rows (the per-tensor scales cover it too).
//
//   qsa_keyreal --dir <capture dir> [--scheme <name>|all] [--max-windows N] [--device N]
//
// Metrics: per window per scheme a line; a summary table (Jaccard min/p25/median/p75/max, mean cut margin,
// fraction of windows with any swap).  exit 0: ran and every scheme's median Jaccard >= 0.90; 1: a scheme's
// median Jaccard < 0.90 (regression guard); 77: no GPU or no capture files; 2: bad argument.
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_capture.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_keyreal: %s: %s\n", what, cudaGetErrorString(e));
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

// ---- the select path, as the decode caller runs it (core/verify.cpp's STRATA_SELECT_LONG branch)

void run_path(const k::QsaShapes& s, int64_t nq, int64_t max_blocks, int64_t cap, const std::vector<int32_t>& steps,
              const std::vector<float>& pooled, const std::vector<float>& dead, const std::vector<float>& q,
              std::vector<int32_t>& ids, std::vector<float>& scores) {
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
    scores.assign((size_t) (nq * max_blocks), 0.0f);
    ck(cudaMemcpy(scores.data(), sc, scores.size() * 4, cudaMemcpyDeviceToHost), "read scores");
    for (void* p : {(void*) dp, (void*) dd, (void*) dq, (void*) dst, (void*) sc, (void*) id, (void*) scratch}) cudaFree(p);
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

// ---- the baseline's cut margin and the cell ranks the swapped members' report needs
//
// The cell score of cell j is its block's entry of the scores row: cs[j] = scores[min(j / r, n_bid)] - the tail
// block n_bid's entry already carries the +1e9 the scores kernel adds when the tail has cells (qsa_select.cu's
// block_scores_kernel).  Ranks run over ALL n_kv cells, descending (ties: the first of the equal run - the
// ranks of equal scores are interchangeable).

struct RowCut {
    double margin = 0.0;            // cs_sorted[w-1] - cs_sorted[w]; +inf when every cell is selected
    std::vector<float> cs_sorted;   // the cells' scores, descending
    std::vector<int32_t> rank_of;   // cell -> its rank
};
void row_cut(const float* scores_row, int64_t n_kv, int64_t n_bid, int64_t r, int64_t w, RowCut& out) {
    out.cs_sorted.resize((size_t) n_kv);
    for (int64_t j = 0; j < n_kv; ++j) out.cs_sorted[j] = scores_row[std::min(j / r, n_bid)];
    std::sort(out.cs_sorted.begin(), out.cs_sorted.end(), std::greater<float>());
    out.rank_of.assign((size_t) n_kv, 0);
    for (int64_t j = 0; j < n_kv; ++j) {
        const float v = scores_row[std::min(j / r, n_bid)];
        out.rank_of[j] = (int32_t) (std::lower_bound(out.cs_sorted.begin(), out.cs_sorted.end(), v, std::greater<float>()) -
                                    out.cs_sorted.begin());
    }
    // w == 0 (a tree row the depth clamped to nothing): no selection, no cut
    out.margin = (w > 0 && w < n_kv) ? (double) (out.cs_sorted[w - 1] - out.cs_sorted[w]) : INFINITY;
}

// ---- the schemes (host-side round-trips; every one writes fp32 back into the record's buffers)

enum Scheme {
    SC_FP16 = 0, SC_I8_TENSOR, SC_I8_ROW, SC_I8_G32, SC_I8_G64, SC_I8_MSE, SC_NF4_G16, SC_NF4_G32, SC_HADAMARD,
    SC_COUNT
};
const char* scheme_name(Scheme sc) {
    switch (sc) {
        case SC_FP16: return "fp16";
        case SC_I8_TENSOR: return "int8_tensor";
        case SC_I8_ROW: return "int8_row";
        case SC_I8_G32: return "int8_g32";
        case SC_I8_G64: return "int8_g64";
        case SC_I8_MSE: return "int8_mse";
        case SC_NF4_G16: return "nf4_g16";
        case SC_NF4_G32: return "nf4_g32";
        default: return "hadamard_int8";
    }
}
int scheme_parse(const char* v) {
    if (std::strcmp(v, "fp16") == 0) return SC_FP16;
    if (std::strcmp(v, "int8_tensor") == 0) return SC_I8_TENSOR;
    if (std::strcmp(v, "int8_row") == 0) return SC_I8_ROW;
    if (std::strcmp(v, "int8_g32") == 0) return SC_I8_G32;
    if (std::strcmp(v, "int8_g64") == 0) return SC_I8_G64;
    if (std::strcmp(v, "int8_mse") == 0) return SC_I8_MSE;
    if (std::strcmp(v, "nf4_g16") == 0) return SC_NF4_G16;
    if (std::strcmp(v, "nf4_g32") == 0) return SC_NF4_G32;
    if (std::strcmp(v, "hadamard_int8") == 0) return SC_HADAMARD;
    return -1;
}

float rt_fp16(float x) { return __half2float(__float2half_rn(x)); }

// symmetric int8: scale = max_abs / 127, q = clamp(round(x / scale)), out = q * scale
inline float i8_rt(float x, float scale) {
    if (scale == 0.0f) return 0.0f;
    float q = std::nearbyintf(x / scale);
    q = std::min(127.0f, std::max(-127.0f, q));
    return q * scale;
}
float absmax_of(const float* v, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(v[i]));
    return m;
}
// the per-row MSE-optimal symmetric int8 scale: golden-section over log scale in [max_abs/1024, max_abs]
float i8_mse_scale(const float* x, int64_t D) {
    const float max_abs = absmax_of(x, (size_t) D);
    if (max_abs == 0.0f) return 0.0f;
    const auto err = [&](float s) {
        double e = 0.0;
        for (int64_t i = 0; i < D; ++i) {
            const double d = (double) x[i] - (double) i8_rt(x[i], s);
            e += d * d;
        }
        return e;
    };
    double lo = std::log((double) max_abs / 1024.0), hi = std::log((double) max_abs);
    const double gr = 0.6180339887498949;
    for (int it = 0; it < 50; ++it) {
        const double m1 = hi - (hi - lo) * gr, m2 = lo + (hi - lo) * gr;
        if (err((float) std::exp(m1)) < err((float) std::exp(m2))) hi = m2;
        else lo = m1;
    }
    return (float) std::exp(0.5 * (lo + hi));
}

// the NF4 codebook of the standard normal (QLoRA's 16 entries), absmax-scaled per group
const float kNf4[16] = {-1.0f,        -0.6961928f,        -0.52500623f,        -0.394914f,
                        -0.28443524f, -0.18909364f,       -0.1033588f,         -0.022939575f,
                        0.0f,         0.079579576f,       0.16085852f,         0.25048178f,
                        0.35214852f,  0.47195642f,        0.6264569f,          1.0f};
float nf4_rt(float x, float scale) {
    if (scale == 0.0f) return 0.0f;
    const float v = x / scale;
    int best = 0;
    float bd = std::fabs(v - kNf4[0]);
    for (int i = 1; i < 16; ++i) {
        const float d = std::fabs(v - kNf4[i]);
        if (d < bd) { bd = d; best = i; }
    }
    return kNf4[best] * scale;
}

// FWHT-128 (the standard in-place butterfly, Walsh order; self-inverse up to the factor 128)
void fwht128(float* x) {
    for (int64_t len = 1; len < 128; len <<= 1)
        for (int64_t i = 0; i < 128; i += len << 1)
            for (int64_t j = i; j < i + len; ++j) {
                const float a = x[j], b = x[j + len];
                x[j] = a + b;
                x[j + len] = a - b;
            }
}

// one window's round-trip: pooled's n_blocks rows and the dead key, per the scheme; the outputs land in `buf`
// and `dead_buf`.  The dead key takes the same scheme (a per-tensor scale covers it as one more row).
void scheme_roundtrip(Scheme sc, const std::vector<float>& pooled, int64_t n_blocks, int64_t D,
                      const std::vector<float>& dead, std::vector<float>& buf, std::vector<float>& dead_buf) {
    buf = pooled;
    dead_buf = dead;
    switch (sc) {
        case SC_FP16:
            for (auto& x : buf) x = rt_fp16(x);
            for (auto& x : dead_buf) x = rt_fp16(x);
            break;
        case SC_I8_TENSOR: {
            std::vector<float> all = pooled;
            all.insert(all.end(), dead.begin(), dead.end());
            const float scale = absmax_of(all.data(), all.size()) / 127.0f;
            for (auto& x : buf) x = i8_rt(x, scale);
            for (auto& x : dead_buf) x = i8_rt(x, scale);
            break;
        }
        case SC_I8_ROW: {   // one 128-dim pooled row each; the dead key is one row
            for (int64_t b = 0; b < n_blocks; ++b) {
                const float scale = absmax_of(&pooled[(size_t) b * D], (size_t) D) / 127.0f;
                for (int64_t d = 0; d < D; ++d) buf[(size_t) b * D + d] = i8_rt(pooled[(size_t) b * D + d], scale);
            }
            const float scale = absmax_of(dead.data(), dead.size()) / 127.0f;
            for (auto& x : dead_buf) x = i8_rt(x, scale);
            break;
        }
        case SC_I8_G32:
        case SC_I8_G64: {
            const int64_t G = sc == SC_I8_G32 ? 32 : 64;
            for (int64_t b = 0; b < n_blocks; ++b)
                for (int64_t g0 = 0; g0 < D; g0 += G) {
                    const float scale = absmax_of(&pooled[(size_t) b * D + g0], (size_t) G) / 127.0f;
                    for (int64_t d = g0; d < std::min<int64_t>(D, g0 + G); ++d)
                        buf[(size_t) b * D + d] = i8_rt(pooled[(size_t) b * D + d], scale);
                }
            for (int64_t g0 = 0; g0 < (int64_t) dead.size(); g0 += G) {
                const float scale = absmax_of(dead.data() + g0, (size_t) G) / 127.0f;
                for (int64_t d = g0; d < std::min<int64_t>((int64_t) dead.size(), g0 + G); ++d)
                    dead_buf[d] = i8_rt(dead[d], scale);
            }
            break;
        }
        case SC_I8_MSE:
            for (int64_t b = 0; b < n_blocks; ++b) {
                const float scale = i8_mse_scale(&pooled[(size_t) b * D], D);
                for (int64_t d = 0; d < D; ++d) buf[(size_t) b * D + d] = i8_rt(pooled[(size_t) b * D + d], scale);
            }
            {
                const float scale = i8_mse_scale(dead.data(), (int64_t) dead.size());
                for (auto& x : dead_buf) x = i8_rt(x, scale);
            }
            break;
        case SC_NF4_G16:
        case SC_NF4_G32: {
            const int64_t G = sc == SC_NF4_G16 ? 16 : 32;
            for (int64_t b = 0; b < n_blocks; ++b)
                for (int64_t g0 = 0; g0 < D; g0 += G) {
                    const float scale = absmax_of(&pooled[(size_t) b * D + g0], (size_t) G);
                    for (int64_t d = g0; d < std::min<int64_t>(D, g0 + G); ++d)
                        buf[(size_t) b * D + d] = nf4_rt(pooled[(size_t) b * D + d], scale);
                }
            for (int64_t g0 = 0; g0 < (int64_t) dead.size(); g0 += G) {
                const float scale = absmax_of(dead.data() + g0, (size_t) G);
                for (int64_t d = g0; d < std::min<int64_t>((int64_t) dead.size(), g0 + G); ++d)
                    dead_buf[d] = nf4_rt(dead[d], scale);
            }
            break;
        }
        case SC_HADAMARD: {   // FWHT-128 of every row, int8 per-tensor over the transformed matrix, inverse back
            const float inv = 1.0f / std::sqrt(128.0f);
            std::vector<float> all = pooled;
            all.insert(all.end(), dead.begin(), dead.end());
            for (int64_t b = 0; b <= n_blocks; ++b) {
                fwht128(&all[(size_t) b * D]);
                for (int64_t d = 0; d < D; ++d) all[(size_t) b * D + d] *= inv;
            }
            const float scale = absmax_of(all.data(), all.size()) / 127.0f;
            for (auto& x : all) x = i8_rt(x, scale);
            for (int64_t b = 0; b <= n_blocks; ++b) {
                for (int64_t d = 0; d < D; ++d) all[(size_t) b * D + d] /= inv;
                fwht128(&all[(size_t) b * D]);
                for (int64_t d = 0; d < D; ++d) all[(size_t) b * D + d] /= 128.0f;
            }
            buf.assign(all.begin(), all.begin() + (size_t) n_blocks * D);
            dead_buf.assign(all.begin() + (size_t) n_blocks * D, all.end());
            break;
        }
        default: break;   // SC_COUNT: unreachable (the callers pass real schemes only)
    }
}

// ---- per-scheme aggregates

struct SchemeStat {
    long long windows = 0, rows = 0, swap_windows = 0, swap_out = 0, swap_in = 0;
    double margin_sum = 0.0;
    long long margin_n = 0;
    std::vector<double> jac;
};
double percentile(const std::vector<double>& v, double frac) {
    if (v.empty()) return 0.0;
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    return s[(size_t) ((double) (s.size() - 1) * frac)];
}
}  // namespace

int main(int argc, char** argv) {
    std::string dir;
    std::vector<int> schemes;
    long long max_windows = -1;
    int device = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "qsa_keyreal: %s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--dir") dir = next("--dir");
        else if (a == "--device") device = std::atoi(next("--device"));
        else if (a == "--max-windows") max_windows = std::atoll(next("--max-windows"));
        else if (a == "--scheme") {
            const std::string v = next("--scheme");
            if (v == "all") {
                for (int s = 0; s < SC_COUNT; ++s) schemes.push_back(s);
            } else {
                const int s = scheme_parse(v.c_str());
                if (s < 0) {
                    std::fprintf(stderr, "qsa_keyreal: unknown scheme %s\n", v.c_str());
                    return 2;
                }
                schemes.push_back(s);
            }
        } else {
            std::fprintf(stderr, "usage: qsa_keyreal --dir <capture dir> [--scheme <name>|all] [--max-windows N] [--device N]\n");
            return 2;
        }
    }
    if (dir.empty() || schemes.empty()) {
        std::fprintf(stderr, "qsa_keyreal: --dir and --scheme are required\n");
        return 2;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP: no GPU");
        return 77;
    }
    ck(cudaSetDevice(device), "cudaSetDevice");

    // the capture files: <dir>/cap-l<layer>.rec, sorted by name; one layer's records per file
    std::vector<std::filesystem::path> files;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec))
        if (e.is_regular_file() && e.path().filename().string().rfind("cap-l", 0) == 0 && e.path().extension() == ".rec")
            files.push_back(e.path());
    std::sort(files.begin(), files.end());
    if (ec || files.empty()) {
        std::printf("SKIP: no capture files in %s%s\n", dir.c_str(), ec ? " (unreadable)" : "");
        return 77;
    }

    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t D = s.idx_dim, R = s.idx_block;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::vector<SchemeStat> stats(SC_COUNT);
    std::vector<int32_t> steps;
    std::vector<float> pooled, dead, q, pooled_q, dead_q;
    std::vector<int32_t> ids_bv, ids_qv;
    std::vector<float> sc_bv, sc_qv;
    std::vector<double> row_jac;
    RowCut cut;
    long long captured_rows = 0, captured_same = 0;

    for (const auto& path : files) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) {
            std::fprintf(stderr, "qsa_keyreal: cannot read %s\n", path.c_str());
            return 2;
        }
        k::qsa_capture::Record r;
        long long layer_windows = 0;
        while (max_windows < 0 || layer_windows < max_windows) {
            if (!k::qsa_capture::read_record(f, r)) break;
            ++layer_windows;
            const int64_t nq = r.h.nq, max_blocks = r.h.max_blocks, n_blocks = r.h.n_blocks;
            steps.assign(r.steps.begin(), r.steps.end());   // the u32 bits are the int32 bits
            pooled.assign(r.pooled.begin(), r.pooled.end());
            dead.assign(r.dead, r.dead + k::qsa_capture::kDim);
            q.assign(r.q_idx.begin(), r.q_idx.end());

            // the baseline: the real select path on the record's fp32 keys
            run_path(s, nq, max_blocks, cap, steps, pooled, dead, q, ids_bv, sc_bv);
            // the harness's baseline against the engine's captured ids (the same selection on the same keys)
            {
                int64_t off = 0;
                for (int64_t t = 0; t < nq; ++t) {
                    const int64_t w = steps[(size_t) t * k::kStepCount + k::kStepWidth];
                    for (int64_t j = 0; j < w; ++j) {
                        ++captured_rows;
                        captured_same += ids_bv[(size_t) t * cap + j] == r.ids[(size_t) (off + j)];
                    }
                    off += w;
                }
            }

            for (int scheme : schemes) {
                scheme_roundtrip((Scheme) scheme, pooled, n_blocks, D, dead, pooled_q, dead_q);
                run_path(s, nq, max_blocks, cap, steps, pooled_q, dead_q, q, ids_qv, sc_qv);

                SchemeStat& st = stats[scheme];
                ++st.windows;
                row_jac.assign((size_t) nq, 0.0);
                long long win_swaps = 0, win_out = 0, win_in = 0;
                double win_margin = 0.0;
                for (int64_t t = 0; t < nq; ++t) {
                    const int32_t* sp = steps.data() + (size_t) t * k::kStepCount;
                    const int64_t n_kv = sp[k::kStepNKv], n_bid = sp[k::kStepNBid], w = sp[k::kStepWidth];
                    ++st.rows;
                    const double j = jaccard(ids_bv.data() + (size_t) t * cap, w, ids_qv.data() + (size_t) t * cap, w);
                    row_jac[(size_t) t] = j;
                    st.jac.push_back(j);
                    row_cut(sc_bv.data() + (size_t) t * max_blocks, n_kv, n_bid, R, w, cut);
                    win_margin += cut.margin;
                    st.margin_sum += cut.margin;
                    ++st.margin_n;
                    // the swapped members: baseline cells the scheme dropped, and cells it added - each row's
                    // selection searched within its own width (cell ids repeat across the window's rows)
                    const int32_t* qb = ids_qv.data() + (size_t) t * cap;
                    const int32_t* vb = ids_bv.data() + (size_t) t * cap;
                    for (int64_t j = 0; j < w; ++j) {
                        const int32_t c = vb[j];
                        if (std::binary_search(qb, qb + w, c)) continue;
                        ++st.swap_out;
                        ++win_out;
                        ++win_swaps;
                        if (st.swap_out <= 3)
                            std::printf("  l%llu step %llu %s: row %lld dropped cell %d (baseline rank %d, score %.6g)\n",
                                        (unsigned long long) r.h.layer, (unsigned long long) r.h.step,
                                        scheme_name((Scheme) scheme), (long long) t, c, (int) cut.rank_of[c],
                                        cut.cs_sorted[cut.rank_of[c]]);
                    }
                    for (int64_t j = 0; j < w; ++j) {
                        const int32_t c = qb[j];
                        if (std::binary_search(vb, vb + w, c)) continue;
                        ++st.swap_in;
                        ++win_in;
                        ++win_swaps;
                        if (st.swap_in <= 3)
                            std::printf("  l%llu step %llu %s: row %lld added cell %d (baseline rank %d, score %.6g)\n",
                                        (unsigned long long) r.h.layer, (unsigned long long) r.h.step,
                                        scheme_name((Scheme) scheme), (long long) t, c, (int) cut.rank_of[c],
                                        cut.cs_sorted[cut.rank_of[c]]);
                    }
                }
                if (win_swaps) ++st.swap_windows;
                double wmin = 1.0, wmean = 0.0;
                for (double v : row_jac) {
                    wmin = std::min(wmin, v);
                    wmean += v;
                }
                wmean /= (double) nq;
                std::printf("qsa_keyreal l%llu step %llu %s: rows %lld, jac min %.4f mean %.4f, margin mean %.6g, swaps out %lld in %lld\n",
                            (unsigned long long) r.h.layer, (unsigned long long) r.h.step, scheme_name((Scheme) scheme),
                            (long long) nq, wmin, wmean, win_margin / (double) nq, win_out, win_in);
            }
        }
        std::fclose(f);
        std::printf("qsa_keyreal: %s: %lld windows\n", path.filename().c_str(), layer_windows);
    }

    // the summary table
    std::printf("\nscheme            windows  rows   jac_min  jac_p25  jac_med  jac_p75  jac_max  margin_mean  swap_win%%\n");
    bool guard = true;
    for (int scheme : schemes) {
        const SchemeStat& st = stats[scheme];
        if (st.jac.empty()) continue;
        const double med = percentile(st.jac, 0.5);
        if (med < 0.90) guard = false;
        std::printf("%-16s %8lld %7lld   %.4f   %.4f   %.4f   %.4f   %.4f   %.6g       %.1f%%\n",
                    scheme_name((Scheme) scheme), st.windows, st.rows, percentile(st.jac, 0.0), percentile(st.jac, 0.25), med,
                    percentile(st.jac, 0.75), percentile(st.jac, 1.0), st.margin_sum / (double) st.margin_n,
                    100.0 * (double) st.swap_windows / (double) st.windows);
    }
    if (captured_rows)
        std::printf("baseline ids vs the engine's captured ids: %lld/%lld rows identical\n", captured_same, captured_rows);
    return guard ? 0 : 1;
}