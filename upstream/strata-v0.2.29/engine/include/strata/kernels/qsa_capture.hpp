// include/strata/kernels/qsa_capture.hpp - the QSA indexer's real-tensor capture (Phase 0 of the low-precision
// research): the record format shared by the engine's capture facility (core/verify.cpp, STRATA_QSA_CAPTURE) and
// the offline replay harness (src/kernels/qsa_keyreal.cpp).  Backend-free: no CUDA here (the capture kernel lives
// in kernels/cuda/qsa_capture.cu and is declared at the bottom of this file).
//
// CAPTURE (engine side, off when STRATA_QSA_CAPTURE is unset - zero perturbation then):
//   STRATA_QSA_CAPTURE=<directory>          on; per-QSA-layer files <directory>/cap-l<layer>.rec
//   STRATA_QSA_CAPTURE_EVERY=K              capture every K-th qualifying decode step (default 16)
//   STRATA_QSA_CAPTURE_MAX_MB=N             cap the total bytes written (default 2048); writing stops past it
// A qualifying step is a non-batch decode window's select in core/verify.cpp's idx_select - the sel_long_
// variant or the plain qsa_block_scores/qsa_block_topk call, whichever the window runs: the window's pooled
// keys, indexer queries, steps, dead key, selected ids and block scores are copied out AFTER scores+topk (a
// gated in-graph dump kernel writes them into a per-layer pinned buffer; run() appends the records once the
// window is synchronised - the STRATA_TAP_FILE pattern, because decode runs in CUDA graphs and a host-side
// copy at capture time would record stale tensors).
//
// RECORD FORMAT (one file per QSA layer, a sequence of records; little-endian throughout, no padding):
//   u32 magic        'QRC1' (0x31435251)
//   u32 layer        the QSA layer's index (0-based, qsa_idx order)
//   u64 step         the window's first row's sequence position (pos0)
//   u32 n_kv         the largest kStepNKv over the window's rows (last row's position + 1)
//   u32 n_blocks     pooled rows captured: the largest kStepNBid over rows, + 1 (clamped to max_blocks)
//   u32 nq           the window's rows
//   u32 max_blocks   the arena capacity the engine's select call ran with (qsa_block_scores_long's max_blocks)
//   u32 kStepCount   4 (u32s per step record; the steps payload is nq * kStepCount u32s)
//   f32 pooled       [n_blocks * 128]            the pooled keys, fp32 (fp16 storage converted at capture)
//   f32 q_idx        [nq * 4 * 128]              the indexer queries, fp32, already normed and rotated
//   u32 steps        [nq * kStepCount]           per row: pos, n_kv, n_bid, width (QsaStep order)
//   i32 ids          [sum of the rows' kStepWidth]  each row's selected cells, ascending (the top-k output's
//                                                first kStepWidth entries; rows in order, widths from steps)
//   f32 scores       [nq * max_blocks]           the engine's block-score rows, full arena width
//   f32 dead         [128]                       the dead key, fp32
#pragma once
#include "strata/kernels/qsa.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::kernels::qsa_capture {

constexpr int kDim = 128;      ///< the indexer key width the format is written for (idx_dim)
constexpr int kHeads = 4;      ///< the indexer query heads (idx_n_head)
constexpr uint32_t kMagic = 0x31435251u;   ///< 'QRC1'
constexpr uint32_t kHeaderBytes = 4 + 4 + 8 + 4 + 4 + 4 + 4 + 4;

/// The pinned staging buffer's regions, in ELEMENTS (floats; steps/ids are int32 - same element count), for a
/// window of `nq` rows at capacity `max_blocks` / `cap`.  The dump kernel writes the valid part of each region
/// (pooled: the first n_blocks rows; ids: the summed per-row widths); the rest is padding the reader skips by
/// the record's own sizes.  The capture side and the kernel derive the offsets from this one function.
struct Layout {
    size_t pooled = 0;   ///< [max_blocks * kDim]
    size_t q_idx = 0;    ///< [nq * kHeads * kDim]
    size_t steps = 0;    ///< [nq * kStepCount] int32
    size_t dead = 0;     ///< [kDim]
    size_t ids = 0;      ///< [nq * cap] int32
    size_t scores = 0;   ///< [nq * max_blocks]
};
inline Layout layout(int64_t nq, int64_t max_blocks, int64_t cap) {
    Layout l;
    l.pooled = 0;
    l.q_idx = (size_t) max_blocks * kDim;
    l.steps = l.q_idx + (size_t) nq * kHeads * kDim;
    l.dead = l.steps + (size_t) nq * kStepCount;
    l.ids = l.dead + kDim;
    l.scores = l.ids + (size_t) nq * cap;
    return l;
}
inline size_t layout_bytes(int64_t nq, int64_t max_blocks, int64_t cap) {
    const Layout l = layout(nq, max_blocks, cap);
    return (l.scores + (size_t) nq * max_blocks) * sizeof(float);
}

/// The engine's env gate, read once (the STRATA_QSA_ROWS pattern).  valid=false when unset (capture off) or
/// when a value is unusable (msg names the problem; the caller disables and warns - the engine never exits).
struct Config {
    bool valid = false;
    std::string dir;
    int every = 16;
    uint64_t max_bytes = 2048ull << 20;
    std::string msg;
};
inline Config config_from_env() {
    Config c;
    const char* dir = std::getenv("STRATA_QSA_CAPTURE");
    if (dir == nullptr || dir[0] == '\0') return c;   // off
    c.valid = true;
    c.dir = dir;
    if (const char* e = std::getenv("STRATA_QSA_CAPTURE_EVERY")) {
        c.every = std::atoi(e);
        if (c.every < 1) {
            c.valid = false;
            c.msg = "STRATA_QSA_CAPTURE_EVERY must be >= 1";
            return c;
        }
    }
    if (const char* m = std::getenv("STRATA_QSA_CAPTURE_MAX_MB")) {
        const long long mb = std::atoll(m);
        if (mb < 1) {
            c.valid = false;
            c.msg = "STRATA_QSA_CAPTURE_MAX_MB must be >= 1";
            return c;
        }
        c.max_bytes = (uint64_t) mb << 20;
    }
    return c;
}

// ---- little-endian byte IO (the format is defined in bytes, not in the host's endianness)

inline void put_u32(std::FILE* f, uint32_t v) {
    const uint8_t b[4] = {(uint8_t) v, (uint8_t) (v >> 8), (uint8_t) (v >> 16), (uint8_t) (v >> 24)};
    std::fwrite(b, 1, 4, f);
}
inline void put_u64(std::FILE* f, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        const uint8_t b = (uint8_t) (v >> (8 * i));
        std::fwrite(&b, 1, 1, f);
    }
}
inline bool get_u32(std::FILE* f, uint32_t& v) {
    uint8_t b[4];
    if (std::fread(b, 1, 4, f) != 4) return false;
    v = (uint32_t) b[0] | ((uint32_t) b[1] << 8) | ((uint32_t) b[2] << 16) | ((uint32_t) b[3] << 24);
    return true;
}
inline bool get_u64(std::FILE* f, uint64_t& v) {
    uint8_t b[8];
    if (std::fread(b, 1, 8, f) != 8) return false;
    v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t) b[i] << (8 * i);
    return true;
}
/// A little-endian float payload: the file's bytes are reinterpreted (x86-64/aarch64 are LE; the replay harness
/// runs where the capture did).
inline bool get_f32s(std::FILE* f, float* dst, size_t n) { return std::fread(dst, sizeof(float), n, f) == n; }
inline bool get_i32s(std::FILE* f, int32_t* dst, size_t n) { return std::fread(dst, sizeof(int32_t), n, f) == n; }
inline bool put_f32s(std::FILE* f, const float* src, size_t n) { return std::fwrite(src, sizeof(float), n, f) == n; }
inline bool put_i32s(std::FILE* f, const int32_t* src, size_t n) { return std::fwrite(src, sizeof(int32_t), n, f) == n; }
inline bool put_u32s(std::FILE* f, const uint32_t* src, size_t n) { return std::fwrite(src, sizeof(uint32_t), n, f) == n; }

/// One record's header (the u32/u64 block above the payload).
struct Header {
    uint32_t layer = 0;
    uint64_t step = 0;
    uint32_t n_kv = 0;
    uint32_t n_blocks = 0;
    uint32_t nq = 0;
    uint32_t max_blocks = 0;
    uint32_t kStepCount = (uint32_t) strata::kernels::kStepCount;   // (qualified: the member shadows the enum)
};
/// One record's total bytes: the header + pooled + q_idx + steps + ids (`n_ids` = the summed per-row widths,
/// derived from steps) + scores + dead.
inline uint64_t record_bytes(const Header& h, uint64_t n_ids) {
    return kHeaderBytes + ((uint64_t) h.n_blocks * kDim + (uint64_t) h.nq * kHeads * kDim) * 4 +
           (uint64_t) h.nq * h.kStepCount * 4 + n_ids * 4 + (uint64_t) h.nq * h.max_blocks * 4 +
           (uint64_t) kDim * 4;
}

/// Writes one record: the header, then pooled, q_idx, steps, ids (n_ids of them), scores, dead - all payload
/// buffers host-side, exactly as the layout above.  false on a write error.
inline bool write_record(std::FILE* f, const Header& h, const float* pooled, const float* q_idx,
                         const uint32_t* steps, const int32_t* ids, uint64_t n_ids, const float* scores,
                         const float* dead) {
    put_u32(f, kMagic);
    put_u32(f, h.layer);
    put_u64(f, h.step);
    put_u32(f, h.n_kv);
    put_u32(f, h.n_blocks);
    put_u32(f, h.nq);
    put_u32(f, h.max_blocks);
    put_u32(f, h.kStepCount);
    if (!put_f32s(f, pooled, (size_t) h.n_blocks * kDim)) return false;
    if (!put_f32s(f, q_idx, (size_t) h.nq * kHeads * kDim)) return false;
    if (!put_u32s(f, steps, (size_t) h.nq * h.kStepCount)) return false;
    if (n_ids && !put_i32s(f, ids, (size_t) n_ids)) return false;
    if (!put_f32s(f, scores, (size_t) h.nq * h.max_blocks)) return false;
    if (!put_f32s(f, dead, kDim)) return false;
    return true;
}

/// One parsed record (the replay side).  steps holds nq * kStepCount u32s; ids the summed per-row widths.
struct Record {
    Header h;
    std::vector<float> pooled;
    std::vector<float> q_idx;
    std::vector<uint32_t> steps;
    std::vector<int32_t> ids;
    std::vector<float> scores;
    float dead[kDim] = {};
};
/// Reads one record from `f` (a capture file's position); false at clean EOF or on a malformed record.
inline bool read_record(std::FILE* f, Record& r) {
    uint32_t magic = 0;
    if (!get_u32(f, magic) || magic != kMagic) return false;
    if (!get_u32(f, r.h.layer) || !get_u64(f, r.h.step)) return false;
    if (!get_u32(f, r.h.n_kv) || !get_u32(f, r.h.n_blocks)) return false;
    if (!get_u32(f, r.h.nq) || !get_u32(f, r.h.max_blocks) || !get_u32(f, r.h.kStepCount)) return false;
    if (r.h.kStepCount != kStepCount || r.h.nq == 0 || r.h.max_blocks == 0) return false;
    r.pooled.resize((size_t) r.h.n_blocks * kDim);
    r.q_idx.resize((size_t) r.h.nq * kHeads * kDim);
    r.steps.resize((size_t) r.h.nq * r.h.kStepCount);
    r.scores.resize((size_t) r.h.nq * r.h.max_blocks);
    if (!get_f32s(f, r.pooled.data(), r.pooled.size())) return false;
    if (!get_f32s(f, r.q_idx.data(), r.q_idx.size())) return false;
    {   // steps: u32s into a u32 vector
        std::vector<uint8_t> raw(r.steps.size() * 4);
        if (std::fread(raw.data(), 1, raw.size(), f) != raw.size()) return false;
        std::memcpy(r.steps.data(), raw.data(), raw.size());
    }
    {   // ids: the summed widths from steps (kStepWidth is entry 3 of each row's kStepCount)
        uint64_t n_ids = 0;
        for (uint32_t i = 0; i < r.h.nq; ++i) n_ids += r.steps[(size_t) i * r.h.kStepCount + kStepWidth];
        r.ids.resize((size_t) n_ids);
        if (n_ids && !get_i32s(f, r.ids.data(), (size_t) n_ids)) return false;
    }
    if (!get_f32s(f, r.scores.data(), r.scores.size())) return false;
    if (!get_f32s(f, r.dead, kDim)) return false;
    return true;
}

}  // namespace strata::kernels::qsa_capture

// The capture kernel (defined in kernels/cuda/qsa_capture.cu; CUDA builds only - the engine's hook is guarded
// the same way).  Copies this window's tensors into `dst` (the per-layer pinned staging buffer's DEVICE alias,
// laid out by qsa_capture::layout) when *gate is nonzero; a no-op launch otherwise.  Read-only over the
// selection's buffers: the selection results are untouched.
namespace strata::kernels {
void qsa_capture_dump(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                      const float* scores, const int32_t* sel, float* dst_dev, const int32_t* gate_dev, int64_t nq,
                      int64_t max_blocks, int64_t cap, int key_f16, void* stream);
}