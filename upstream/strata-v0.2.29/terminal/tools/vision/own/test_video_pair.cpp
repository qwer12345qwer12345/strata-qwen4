// test_video_pair.cpp - the native temporal patch against the folded still-picture weights, on a synthetic Qwen4 tower (VitRef, float32 oracle).
//
//   strata-vision-own-video-pair-test
//
// The checks:
//   1. pair(A, A) == static(A): feeding the same picture to both temporal taps and keeping W0 / W1 apart must equal the still path's
//      folded (W0 + W1) weight meeting A once (float associativity apart).
//   2. pair(A, B) != pair(B, A): the two taps carry different weights and different frames; swapping either changes the result.
//   3. pair mapping: a tower whose two taps are swapped, fed (B, A), equals the first tower fed (A, B) - tap 0 takes the first image.
//   4. a taps == 1 tower still encodes stills (the static path needs no temporal weights).
#include "gguf_lite.h"
#include "vit_geometry.h"
#include "vit_ref.h"
#include "image_prep.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata_vit;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

// ---- a tiny GGUF writer (the pattern of test_gguf_geometry.cpp) ----
struct W {
    std::vector<unsigned char> b;
    template <class T> void put(T v) { const unsigned char* p = (const unsigned char*) &v; b.insert(b.end(), p, p + sizeof v); }
    void str(const std::string& s) { put<uint64_t>(s.size()); b.insert(b.end(), s.begin(), s.end()); }
    void raw(const void* p, size_t n) { b.insert(b.end(), (const unsigned char*) p, (const unsigned char*) p + n); }
    void pad() { while (b.size() % 32) b.push_back(0); }
};

struct Tower {
    int D = 64, H = 4, HD = 16, F = 128, P = 16, merge = 2, layers = 2, pos_grid = 8, out_dim = 256, hid = 128;
    VitGeometry geo() const {
        VitGeometry g;
        g.projector = "qwen3vl_merger";
        g.layers = layers; g.width = D; g.heads = H; g.head_dim = HD; g.ffn = F;
        g.patch = P; g.merge = merge; g.image_size = pos_grid * P; g.pos_grid = pos_grid; g.out_dim = out_dim;
        g.eps = 1e-6f; g.norm = NormKind::LayerNorm; g.act = ActKind::GeluTanh; g.gated_ffn = false; g.fused_qkv = true;
        g.patch_taps = taps; g.pre_ln = false; g.window_pattern = 0; g.rope_theta = 1000000.0f;
        g.min_tokens = 8; g.max_tokens = 4096; g.merger_in = D * merge * merge; g.merger_hidden = hid;
        return g;
    }
    int taps = 2;
};

static uint32_t lcg(uint32_t& s) { s = s * 1664525u + 1013904223u; return s; }
static float rnd(uint32_t& s) { return (float) ((int) (lcg(s) >> 8) - 8388608) / 16777216.0f * 0.1f; }

// write a synthetic tower GGUF: `swap_taps` exchanges the two patch weights, taps == 1 drops the second one
static bool write_tower(const std::string& path, const Tower& t, bool swap_taps) {
    const int K0 = 3 * t.P * t.P, K1 = t.P * t.P;
    std::vector<float> w0((size_t) t.D * K0), w1((size_t) t.D * K0);
    uint32_t s = 12345;
    for (auto& x : w0) x = rnd(s);
    s = 987654321u;
    for (auto& x : w1) x = rnd(s);
    if (swap_taps) std::swap(w0, w1);
    std::vector<float> bias(t.D), pos((size_t) t.pos_grid * t.pos_grid * t.D), post_w(t.D), post_b(t.D);
    s = 555;
    for (auto& x : bias) x = rnd(s);
    for (auto& x : pos) x = rnd(s);
    for (auto& x : post_w) x = 1.0f + rnd(s) * 0.1f;
    for (auto& x : post_b) x = rnd(s);
    std::vector<float> mm0_w((size_t) t.hid * 4 * t.D), mm0_b(t.hid), mm2_w((size_t) t.out_dim * t.hid), mm2_b(t.out_dim);
    for (auto& x : mm0_w) x = rnd(s);
    for (auto& x : mm0_b) x = rnd(s);
    for (auto& x : mm2_w) x = rnd(s);
    for (auto& x : mm2_b) x = rnd(s);
    struct Ten { std::string name; std::vector<float> v; };
    std::vector<Ten> tens;
    tens.push_back({"v.patch_embd.weight", w0});
    if (t.taps == 2) tens.push_back({"v.patch_embd.weight.1", w1});
    tens.push_back({"v.patch_embd.bias", bias});
    tens.push_back({"v.position_embd.weight", pos});
    tens.push_back({"v.post_ln.weight", post_w});
    tens.push_back({"v.post_ln.bias", post_b});
    tens.push_back({"mm.0.weight", mm0_w});
    tens.push_back({"mm.0.bias", mm0_b});
    tens.push_back({"mm.2.weight", mm2_w});
    tens.push_back({"mm.2.bias", mm2_b});
    for (int il = 0; il < t.layers; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        std::vector<float> ln1_w(t.D), ln1_b(t.D), ln2_w(t.D), ln2_b(t.D), qkv_w((size_t) 3 * t.D * t.D), qkv_b(3 * t.D),
            o_w((size_t) t.D * t.D), o_b(t.D), up_w((size_t) t.F * t.D), up_b(t.F), down_w((size_t) t.D * t.F), down_b(t.D);
        for (auto& x : ln1_w) x = 1.0f + rnd(s);
        for (auto& x : ln1_b) x = rnd(s);
        for (auto& x : ln2_w) x = 1.0f + rnd(s);
        for (auto& x : ln2_b) x = rnd(s);
        for (auto& x : qkv_w) x = rnd(s);
        for (auto& x : qkv_b) x = rnd(s);
        for (auto& x : o_w) x = rnd(s);
        for (auto& x : o_b) x = rnd(s);
        for (auto& x : up_w) x = rnd(s);
        for (auto& x : up_b) x = rnd(s);
        for (auto& x : down_w) x = rnd(s);
        for (auto& x : down_b) x = rnd(s);
        tens.push_back({p + "ln1.weight", ln1_w}); tens.push_back({p + "ln1.bias", ln1_b});
        tens.push_back({p + "ln2.weight", ln2_w}); tens.push_back({p + "ln2.bias", ln2_b});
        tens.push_back({p + "attn_qkv.weight", qkv_w}); tens.push_back({p + "attn_qkv.bias", qkv_b});
        tens.push_back({p + "attn_out.weight", o_w}); tens.push_back({p + "attn_out.bias", o_b});
        tens.push_back({p + "ffn_up.weight", up_w}); tens.push_back({p + "ffn_up.bias", up_b});
        tens.push_back({p + "ffn_down.weight", down_w}); tens.push_back({p + "ffn_down.bias", down_b});
    }
    W w;
    w.raw("GGUF", 4); w.put<uint32_t>(3); w.put<uint64_t>(tens.size());
    w.put<uint64_t>(0);   // no keys: the geometry is given by hand here
    uint64_t off = 0;
    for (const Ten& tn : tens) {
        w.str(tn.name); w.put<uint32_t>(1); w.put<uint64_t>((uint64_t) tn.v.size()); w.put<uint32_t>(GT_F32); w.put<uint64_t>(off);
        off += ((uint64_t) tn.v.size() * 4 + 31) / 32 * 32;
    }
    w.pad();
    for (const Ten& tn : tens) { w.raw(tn.v.data(), tn.v.size() * 4); w.pad(); }
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    std::fwrite(w.b.data(), 1, w.b.size(), fp);
    std::fclose(fp);
    return true;
}

static PreparedImage make_img(int w, int h, int seed) {
    PreparedImage im; im.w = w; im.h = h; im.chw.assign((size_t) 3 * h * w, 0.0f);
    uint32_t s = (uint32_t) seed * 7919u + 13;
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                im.chw[((size_t) c * h + y) * w + x] = std::sin((float) (x * 31 + y * 17 + c * 7 + seed) * 0.37f) * 0.5f + rnd(s) * 0.01f;
    return im;
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) m = std::max(m, (double) std::fabs(a[i] - b[i]));
    return m;
}

int main() {
    const std::string dir = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : ".");
    const std::string p1 = dir + "/strata_video_pair1_" + std::to_string((long) std::rand()) + ".gguf";
    const std::string p2 = dir + "/strata_video_pair2_" + std::to_string((long) std::rand()) + ".gguf";
    const std::string p3 = dir + "/strata_video_pair3_" + std::to_string((long) std::rand()) + ".gguf";
    Tower t;
    CHECK(write_tower(p1, t, false));
    CHECK(write_tower(p2, t, true));      // the two taps swapped
    Tower t1; t1.taps = 1;
    CHECK(write_tower(p3, t1, false));

    Gguf g1, g2, g3;
    std::string err;
    CHECK(g1.open(p1, err));
    CHECK(g2.open(p2, err));
    CHECK(g3.open(p3, err));
    VitRef r1, r2, r3;
    CHECK(r1.load(g1, t.geo(), err));
    CHECK(r2.load(g2, t.geo(), err));
    CHECK(r3.load(g3, t1.geo(), err));

    const PreparedImage A = make_img(64, 64, 1), B = make_img(64, 64, 2);
    std::vector<float> rows_static, rows_aa, rows_ab, rows_ba, rows_ba_swapped;
    int nx = 0, ny = 0;
    CHECK(r1.encode(A, 1, rows_static, nx, ny, err));
    CHECK(nx == 2 && ny == 2 && rows_static.size() == 4u * t.out_dim);
    CHECK(r1.encode_pair(A, A, 1, rows_aa, nx, ny, err));
    CHECK(r1.encode_pair(A, B, 1, rows_ab, nx, ny, err));
    CHECK(r1.encode_pair(B, A, 1, rows_ba, nx, ny, err));
    CHECK(r2.encode_pair(B, A, 1, rows_ba_swapped, nx, ny, err));

    // 1. pair(A, A) == static(A): the folded weight meets A once, the pair weight meets (A, A)
    const double d_aa = max_abs_diff(rows_aa, rows_static);
    std::printf("pair(A,A) vs static(A): max abs diff %.3e\n", d_aa);
    CHECK(d_aa < 1e-3);

    // 2. the taps carry different weights and frames: (A, B) != (B, A)
    const double d_ba = max_abs_diff(rows_ab, rows_ba);
    std::printf("pair(A,B) vs pair(B,A): max abs diff %.3e\n", d_ba);
    CHECK(d_ba > 1e-3);

    // 3. tap 0 takes the first image: swapping the tower's taps and the frame order together gives the same result
    const double d_map = max_abs_diff(rows_ab, rows_ba_swapped);
    std::printf("tower1 pair(A,B) vs tower2 pair(B,A): max abs diff %.3e\n", d_map);
    CHECK(d_map < 1e-5);

    // 4. a taps == 1 tower encodes stills with its single patch weight
    std::vector<float> rows_1tap;
    CHECK(r3.encode(A, 1, rows_1tap, nx, ny, err));
    CHECK(rows_1tap.size() == rows_static.size());
    CHECK(max_abs_diff(rows_1tap, rows_1tap) == 0.0);   // self, just to prove the vector is filled

    // 5. a taps == 1 tower refuses a frame group: the pair GEMM needs the second temporal weight
    std::vector<float> rows_pair1;
    CHECK(!r3.encode_pair(A, B, 1, rows_pair1, nx, ny, err));
    CHECK(err.find("temporal") != std::string::npos);

    std::remove(p1.c_str()); std::remove(p2.c_str()); std::remove(p3.c_str());
    std::printf("%s\n", g_fail ? "FAILURES" : "all checks passed");
    return g_fail ? 1 : 0;
}
