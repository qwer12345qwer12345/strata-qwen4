// src/kernels/q6k_down_clean_parity.cpp - Audit W7 (2026-12-11): STRATA_SM86_Q6K_DOWN_CLEAN's Q6_K down clean
// kernel against the production path it replaces, bit for bit (GPU, synthetic data, no model).
//
// native_expert_grouped on the production geometry (gu Q6_K 14 or Q4_K 12 / down Q6_K 14, n_embd 2048, n_ff 512) runs, with
// the clean kernel off, native_down_multi_kernel<14, true, false>'s generic no-staging path (row_dot_multi<14, 4,
// false>, the NC=4 static structure with the runtime c < n guard).  With the clean kernel on (iq_set_q6k_down_clean
// 1 = staged / 2 = direct), sm86_down_q6k_clean_kernel walks the entries one at a time with Split<14>'s exact
// operation graph.  Every cell below runs the original first, then each clean variant, and memsets the output with
// the 0xFFFFFFFF sentinel before every run so an unwritten element cannot pass a memcmp against another unwritten
// element.  The launch counter (iq_q6k_clean_launch_count) is the anti-false-pass check: a cell whose clean launch
// never fired is INVALID, not a pass.  On a non-cc-8.6 card the guard refuses every clean run and the harness skips
// with 77 (it tests the production card).
//
// Cells: fills {random, edge} x seeds {0, 1, 17} x (NT, group distribution) covering n = 1..8 entries a group,
// all-single-entry groups, one-group-whole and mixed tails.  For every cell: mode 1 and 2 x swar {off, on} against
// the original, plus two guard checks (iq_set_old_kernels(true) must suppress the clean kernel; an out-of-range
// setter value must be ignored).  The SWAR formula's domain proof (E05: q6_sub32_exact == __vsubss4(v, 0x20202020)
// for every byte in 0..63, exhaustively over all 4-byte combinations) runs on the host first; the device-side SWAR
// equivalence is covered by the swar cells' memcmp against the original.
//
//   q6k_down_clean_parity [--device N] [--quick] [--q4-gu]   exit 0: all cases identical; 77: no GPU, or not a cc 8.6
//   --quick: seed 0 x random fill x no swar arm (the compute-sanitizer pass; both modes still covered)
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int64_t H = 2048, FF = 512;   // the production q4_lite geometry
constexpr int D = 14;

// block_q6_K (210 bytes): ql[128] qh[64] scales[16] d(2 bytes) - the edge fill's offsets, by hand
constexpr size_t Q6K_ROW = 420, Q6K_BLK = 210;

int failures = 0, cells = 0, invalid = 0;

void cuda_ok(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "q6k_down_clean_parity: %s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
    const cudaError_t s = cudaDeviceSynchronize();
    if (s != cudaSuccess) { std::fprintf(stderr, "q6k_down_clean_parity: %s (sync): %s\n", what, cudaGetErrorString(s)); std::exit(1); }
}

// ---------------------------------------------------------------- E05: the SWAR formula's domain proof (host side)
// q6_sub32_exact mirrors iq_kernels.cu's device helper text for text; __vsubss4(a, b) is the per-byte signed
// saturating subtract, emulated here exactly.  The domain: the Q6_K unpack's vil|vih has every byte in 0..63
// (low nibble 0..15 | high bits 0..0x30), so the exhaustive check below covers every input the kernel can form.
uint32_t swar_ref(uint32_t v) { return ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u; }
int8_t sat8(int x) { return x < -128 ? int8_t(-128) : x > 127 ? int8_t(127) : int8_t(x); }
uint32_t vsubss4_ref(uint32_t v) {
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) r |= (uint32_t)(uint8_t) sat8((int) ((v >> (8 * i)) & 0xFF) - 0x20) << (8 * i);
    return r;
}
bool swar_domain_proof() {
    uint64_t bad = 0;
    for (uint32_t b0 = 0; b0 < 64; ++b0)
        for (uint32_t b1 = 0; b1 < 64; ++b1)
            for (uint32_t b2 = 0; b2 < 64; ++b2)
                for (uint32_t b3 = 0; b3 < 64; ++b3) {
                    const uint32_t v = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                    if (swar_ref(v) != vsubss4_ref(v)) ++bad;
                }
    if (bad != 0) { std::printf("E05 swar domain proof: %llu of 16777216 combinations differ - FAIL\n", (unsigned long long) bad); return false; }
    std::printf("E05 swar domain proof: q6_sub32_exact == __vsubss4(v, 0x20202020) on all 16777216 byte combinations in 0..63\n");
    return true;
}

// ---------------------------------------------------------------- the cells
struct Cell { int nt; std::vector<int> dists; };
const Cell kCells[] = {
    {1, {1}},
    {2, {2}},     {2, {1, 1}},
    {3, {3}},     {3, {1, 2}},
    {4, {4}},     {4, {2, 2}},     {4, {1, 1, 1, 1}},
    {5, {5}},
    {6, {3, 3}},
    {7, {2, 2, 3}},
    {8, {8}},     {8, {4, 4}},     {8, {5, 3}},     {8, {1, 1, 1, 1, 1, 1, 1, 1}},
};

std::string dists_str(const Cell& c) {
    std::string s;
    for (size_t i = 0; i < c.dists.size(); ++i) { char b[16]; std::snprintf(b, sizeof(b), i ? ",%d" : "%d", c.dists[i]); s += b; }
    return s;
}

// the edge fill's byte sets: 6-bit boundary codes, extreme scales, finite-extreme fp16 d patterns
const uint8_t kEdgeQ[] = {0x00, 0x01, 0x0F, 0x10, 0x11, 0x1F, 0x20, 0x21, 0x2F, 0x30, 0x31, 0x3E, 0x3F, 0x80, 0xFF};
const int8_t kEdgeS[] = {0, 1, -1, 2, -2, 127, -127, 63, -64, 3, -3};
const uint16_t kEdgeD[] = {0x0000, 0x8000, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF, 0x0001, 0x0400, 0x7C00, 0xFC00};

std::vector<uint8_t> make_blob(const strata::kernels::NativeExpertLayout& L, int seed, bool edge) {
    std::vector<uint8_t> blob(L.bytes);
    std::mt19937 rng((unsigned) (seed * 31 + (edge ? 7 : 0)));
    std::uniform_int_distribution<int> uq(0, 255);
    for (auto& b : blob) b = (uint8_t) uq(rng);
    // Random scale bits can generate NaNs and make a parity pass meaningless.
    // Q6_K ends in d. Q4_K starts with d and dmin.
    const uint16_t scale = 0x0800;  // 2^-13
    for (size_t row = 0; row < 2 * FF; ++row) {
        for (int k = 0; k < H / 256; ++k) {
            auto* b = blob.data() + row * L.gu_row + k * (L.gu_row / (H / 256));
            if (L.gu_type == 14) std::memcpy(b + 208, &scale, 2);
            else {
                std::memcpy(b, &scale, 2);
                std::memcpy(b + 2, &scale, 2);
            }
        }
    }
    if (!edge) {
        for (size_t off = L.down_off; off < L.down_off + H * L.d_row; off += Q6K_BLK)
            std::memcpy(blob.data() + off + 208, &scale, 2);
        return blob;
    }
    // the down region gets the boundary structured fill (the kernel under test); the gu region stays random but
    // deterministic, so the hq feeding the down kernel is the same for the original and every clean run
    for (int64_t r = 0; r < L.n_embd; ++r) {
        uint8_t* row = blob.data() + L.down_off + (size_t) r * L.d_row;
        for (int blk = 0; blk < 2; ++blk) {
            uint8_t* bq = row + blk * Q6K_BLK;
            for (int i = 0; i < 128; ++i) bq[i] = kEdgeQ[(unsigned) ((r * 7 + blk * 13 + i * 3) % (int) sizeof(kEdgeQ))];
            for (int i = 0; i < 64; ++i) bq[128 + i] = kEdgeQ[(unsigned) ((r * 5 + blk * 11 + i * 7 + 2) % (int) sizeof(kEdgeQ))];
            for (int i = 0; i < 16; ++i) bq[192 + i] = (uint8_t) kEdgeS[(unsigned) ((r + blk * 3 + i * 5) % (int) (sizeof(kEdgeS) / sizeof(kEdgeS[0])))];
            const uint16_t d = kEdgeD[(unsigned) ((r * 3 + blk) % (int) (sizeof(kEdgeD) / sizeof(kEdgeD[0])))];
            std::memcpy(bq + 208, &d, 2);
        }
    }
    return blob;
}

std::vector<float> make_x(int nt, int seed) {
    std::vector<float> x((size_t) nt * H);
    std::mt19937 rng((unsigned) (seed * 101 + 5));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : x) v = nd(rng);
    for (size_t i = 0; i < x.size(); i += 4096) x[i] = 0.0f;   // exact zeros in the mix
    return x;
}

struct Setup {
    void* dblob = nullptr; void* dxq = nullptr; void* dscr = nullptr; float* dout = nullptr;
    unsigned long long* dptr = nullptr; int32_t* dstart = nullptr; int32_t* dn = nullptr;
    int32_t* ddst = nullptr; int32_t* dtok = nullptr; cudaStream_t s = nullptr;
    strata::kernels::NativeExpertLayout L{};
};

struct RunResult { std::vector<float> out; long long launched = 0; size_t sentinel = 0; };

// one native_expert_grouped run under the given switches; the output is sentinel-filled before the run, so the
// returned sentinel count finds every element the down kernel did not write
RunResult run_cell(Setup& S, const Cell& c, int nt, int mode, bool swar, bool old_kernels, int grid = 0) {
    strata::kernels::iq_set_q6k_down_swar(swar);
    strata::kernels::iq_set_old_kernels(old_kernels);
    strata::kernels::iq_set_q6k_down_clean(mode);
    const long long before = strata::kernels::iq_q6k_clean_launch_count();
    cudaMemset(S.dout, 0xFF, (size_t) nt * H * 4);
    strata::kernels::native_expert_grouped(S.L, S.dptr, S.dstart, S.dn, S.ddst, S.dtok, (int64_t) c.dists.size(),
                                           nt, S.dxq, S.dscr, S.dout, S.s, grid);
    cuda_ok("grouped");
    RunResult rr;
    rr.launched = strata::kernels::iq_q6k_clean_launch_count() - before;
    rr.out.assign((size_t) nt * H, 0.0f);
    cudaMemcpy(rr.out.data(), S.dout, rr.out.size() * 4, cudaMemcpyDeviceToHost);
    cuda_ok("copyback");
    for (float v : rr.out) { uint32_t bits; std::memcpy(&bits, &v, 4); rr.sentinel += bits == 0xFFFFFFFFu; }
    strata::kernels::iq_set_old_kernels(false);
    return rr;
}

// n_groups is a POINTER TO THE GROUP COUNT (the kernels read `const int ng = *n_groups`); the group
// boundaries live in grp_start alone.  The first cut of this harness passed the per-group sizes as dn, so
// every cell ran with ng = sizes[0] - the sentinel checks caught it (the original kernel "left" the same
// unwritten rows: a wrong plan, not a wrong kernel).  dn now carries the count; starts is zero-filled and
// copied in full so no cell ever reads a stale or uninitialized plan word.
void set_group_arrays(Setup& S, const Cell& c) {
    int32_t starts[16] = {};
    int e = 0;
    for (size_t g = 0; g < c.dists.size(); ++g) { starts[g] = e; e += c.dists[g]; }
    starts[c.dists.size()] = e;
    cudaMemcpy(S.dstart, starts, 16 * 4, cudaMemcpyHostToDevice);
    const int32_t ng = (int32_t) c.dists.size();
    cudaMemcpy(S.dn, &ng, 4, cudaMemcpyHostToDevice);
}

}  // namespace

int main(int argc, char** argv) {
    int dev = 0;
    bool quick = false;
    int GU = 14;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--device") && i + 1 < argc) dev = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--q4-gu")) GU = 12;
        else if (!std::strcmp(argv[i], "--quick")) quick = true;   // the sanitizer run: seed 0, random fill, no swar arm
        else { std::printf("usage: q6k_down_clean_parity [--device N] [--quick] [--q4-gu]\n"); return 2; }
    }
    if (!swar_domain_proof()) return 1;
    if (cudaSetDevice(dev) != cudaSuccess) { std::printf("skip 77: no device %d (%s)\n", dev, cudaGetErrorString(cudaGetLastError())); return 77; }
    int maj = 0, mnr = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev);
    if (maj != 8 || mnr == -1 || mnr < 0) { std::printf("skip 77: compute capability query failed (%s)\n", cudaGetErrorString(cudaGetLastError())); return 77; }
    if (maj != 8 || mnr != 6) {
        std::printf("skip 77: compute capability %d.%d - the clean kernel's guard is cc 8.6 only (the harness tests the production card)\n", maj, mnr);
        return 77;
    }
    // Compare multi and clean explicitly even when the service exports EXP_MODE=8.
    strata::kernels::native_expert_set_mode(0, 0);
    const auto L = strata::kernels::native_expert_layout(GU, D, H, FF);
    if (!strata::kernels::native_expert_supported(GU, D, H, FF)) { std::printf("FAIL: (%d,%d,%lld,%lld) unsupported\n", GU, D, (long long) H, (long long) FF); return 1; }
    std::printf("# gu %d / down %d, n_embd %lld, n_ff %lld: gu_row %zu d_row %zu down_off %zu bytes %zu\n", GU, D,
                (long long) L.n_embd, (long long) L.n_ff, L.gu_row, L.d_row, L.down_off, L.bytes);
    if (L.d_row != Q6K_ROW) { std::printf("FAIL: d_row %zu != %zu (the guard's 420)\n", L.d_row, Q6K_ROW); return 1; }

    for (bool edge : {false, true}) {
        if (quick && edge) continue;
        for (int seed : {0, 1, 17}) {
            if (quick && seed != 0) continue;
            const std::vector<uint8_t> blob = make_blob(L, seed, edge);
            Setup S;
            S.L = L;
            cudaStreamCreate(&S.s);
            cudaMalloc(&S.dblob, blob.size());
            cudaMemcpy(S.dblob, blob.data(), blob.size(), cudaMemcpyHostToDevice);
            constexpr int max_nt = 8, max_g = 8;
            const std::vector<float> x = make_x(max_nt, seed);
            cudaMalloc(&S.dxq, (size_t) max_nt * H / 32 * 36);
            float* device_x = nullptr;
            cudaMalloc(&device_x, x.size() * sizeof(float));
            cudaMemcpy(device_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
            strata::kernels::quantize_q8_1_rows(device_x, max_nt, H, S.dxq, S.s);
            cuda_ok("quantize");
            cudaFree(device_x);
            cudaMalloc(&S.dscr, strata::kernels::native_expert_scratch_bytes(max_nt, FF));
            cudaMalloc((void**) &S.dout, (size_t) max_nt * H * 4);
            cudaMalloc((void**) &S.dptr, max_g * 8);
            cudaMalloc((void**) &S.dstart, 16 * 4);   // set_group_arrays zero-fills and copies all 16 words
            cudaMalloc((void**) &S.dn, max_g * 4);
            cudaMalloc((void**) &S.ddst, max_nt * 4);
            cudaMalloc((void**) &S.dtok, max_nt * 4);
            unsigned long long ptrs[max_g];
            int32_t dsts[max_nt], toks[max_nt];
            for (int i = 0; i < max_g; ++i) ptrs[i] = (unsigned long long) S.dblob;
            for (int i = 0; i < max_nt; ++i) { dsts[i] = i; toks[i] = i; }
            cudaMemcpy(S.dptr, ptrs, max_g * 8, cudaMemcpyHostToDevice);
            cudaMemcpy(S.ddst, dsts, max_nt * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(S.dtok, toks, max_nt * 4, cudaMemcpyHostToDevice);

            // the guard checks (once per fill/seed): old kernels must suppress the clean kernel; the setter ignores
            // out-of-range values.  The cell arrays are set first so the guard run reads a valid plan.
            {
                const Cell c{1, {1}};
                set_group_arrays(S, c);
                const RunResult g = run_cell(S, c, c.nt, 1, false, true);
                if (g.launched != 0) { std::printf("guard old-kernels: FAIL (clean launched %lld time(s) under iq_set_old_kernels(true))\n", g.launched); ++failures; }
                else std::printf("guard old-kernels: ok (clean suppressed, original path ran)\n");
#ifdef STRATA_Q6K_EXPERTS
                // The same mode-8 plan must produce the same output with the
                // legacy production setting and with the clean fallback disabled.
                strata::kernels::native_expert_set_mode(8, 0);
                const auto lds = run_cell(S, c, c.nt, 0, false, false);
                const auto legacy = run_cell(S, c, c.nt, 1, false, false);
                if (legacy.launched || lds.launched || legacy.sentinel || lds.sentinel ||
                    std::memcmp(legacy.out.data(), lds.out.data(), legacy.out.size() * sizeof(float))) {
                    std::puts("guard mode 8: FAIL");
                    ++failures;
                }
                strata::kernels::native_expert_set_mode(0, 0);
#endif
                const int m0 = strata::kernels::iq_q6k_down_clean_mode();
                strata::kernels::iq_set_q6k_down_clean(7);
                if (strata::kernels::iq_q6k_down_clean_mode() != m0) { std::printf("guard setter-range: FAIL (7 was accepted)\n"); ++failures; }
                else std::printf("guard setter-range: ok (7 ignored, mode %d kept)\n", m0);
                strata::kernels::iq_set_q6k_down_clean(0);
                strata::kernels::iq_set_q6k_down_swar(false);
            }

            for (const Cell& c : kCells) {
                if (c.nt > max_nt || (int) c.dists.size() > max_g) continue;
                set_group_arrays(S, c);
                const char* fill = edge ? "edge" : "random";
                if (GU == 14 && c.dists.size() > 1 && !edge) {
                    strata::kernels::native_expert_set_mode(8, 0);
                    const auto full = run_cell(S, c, c.nt, 1, false, false);
                    for (int grid = 1; grid < (int) c.dists.size(); ++grid) {
                        const auto compact = run_cell(S, c, c.nt, 1, false, false, grid);
                        if (compact.launched || full.launched || compact.sentinel || full.sentinel ||
                            std::memcmp(full.out.data(), compact.out.data(), full.out.size() * sizeof(float))) {
                            std::printf("FAIL mode 8 grid=%d groups=%zu\n", grid, c.dists.size());
                            ++failures;
                        }
                    }
                    strata::kernels::native_expert_set_mode(0, 0);
                }
                const RunResult orig = run_cell(S, c, c.nt, 0, false, false);
                if (!edge) {
                    bool nonzero = false;
                    for (float value : orig.out) {
                        if (!std::isfinite(value)) { ++failures; std::puts("FAIL: nonfinite reference"); break; }
                        nonzero |= value != 0;
                    }
                    if (!nonzero) { ++failures; std::puts("FAIL: degenerate reference"); }
                }
                if (orig.launched != 0) { std::printf("FAIL nt%d {%s} fill%s mode0: clean launched under mode 0\n", c.nt, dists_str(c).c_str(), fill); ++failures; }
                if (orig.sentinel != 0) { std::printf("FAIL nt%d {%s} fill%s: original left %zu sentinel elements unwritten\n", c.nt, dists_str(c).c_str(), fill, orig.sentinel); ++failures; }
                for (bool swar : {false, true}) {
                    if (quick && swar) continue;
                    for (int mode : {1, 2}) {
                        const RunResult got = run_cell(S, c, c.nt, mode, swar, false);
                        ++cells;
                        if (got.launched < 1) {
                            std::printf("INVALID nt%d {%s} fill%s mode%d swar%d: clean launch count %lld (expected >= 1; NCU replay may inflate)\n",
                                        c.nt, dists_str(c).c_str(), fill, mode, (int) swar, got.launched);
                            ++invalid;
                            continue;
                        }
                        if (got.sentinel != 0) {
                            std::printf("FAIL nt%d {%s} fill%s mode%d swar%d: %zu sentinel elements unwritten\n",
                                        c.nt, dists_str(c).c_str(), fill, mode, (int) swar, got.sentinel);
                            ++failures;
                            continue;
                        }
                        const bool same = got.out.size() == orig.out.size() &&
                                          std::memcmp(got.out.data(), orig.out.data(), got.out.size() * 4) == 0;
                        if (!same) {
                            std::printf("FAIL nt%d {%s} fill%s mode%d swar%d: output differs from the original\n",
                                        c.nt, dists_str(c).c_str(), fill, mode, (int) swar);
                            ++failures;
                            continue;
                        }
                        std::printf("ok   nt%d {%s} fill%s mode%d swar%d: bitwise equal\n",
                                    c.nt, dists_str(c).c_str(), fill, mode, (int) swar);
                    }
                }
                strata::kernels::iq_set_q6k_down_swar(false);
                strata::kernels::iq_set_q6k_down_clean(0);
            }
            cudaFree(S.dblob); cudaFree(S.dxq); cudaFree(S.dscr); cudaFree(S.dout);
            cudaFree(S.dptr); cudaFree(S.dstart); cudaFree(S.dn); cudaFree(S.ddst); cudaFree(S.dtok);
            cudaStreamDestroy(S.s);
        }
    }
    std::printf("\nq6k_down_clean_parity: %s (%d cells, %d failures, %d invalid)\n",
                (failures || invalid) ? "FAILED" : "ok", cells, failures, invalid);
    return (failures || invalid) ? 1 : 0;
}
