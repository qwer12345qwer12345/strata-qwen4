// test_video_plan.cpp - the properties of plan_video that the golden fixtures cannot express.
//
// plan_fixture.txt pins what the official processor produced for eight videos.  Three things stay outside it:
//
//   - Rotation.  The official reference has no rotation at all: transformers v5.27.1's VideoMetadata carries no
//     rotation field and Qwen3VLVideoProcessor never sees one, because the decoder applies the display matrix
//     before the frames reach the processor.  strata's probe.rotation and rotate_rgb8 exist for when it does not,
//     so there is no official value to compare against.  What can be pinned is the symmetry the mechanism claims:
//     asking for a 90 or 270 degree rotation of (w, h) must plan exactly as an unrotated (h, w), and 180 must plan
//     as the unrotated video.  A plan that breaks that symmetry resizes frames the tower never saw rotated.
//   - The min_pixels bound.  Under the official defaults it cannot fire: min_frames 4 forces t_bar >= 4 and the
//     sub-factor upscale forces both sides to the factor, so t_bar * target_h * target_w bottoms out at exactly
//     min_pixels (4096) and never below.  The branch is asserted unreachable rather than left to rot: if a default
//     moves, this test says the bound became live and needs a real fixture.
//   - The identities every plan must satisfy regardless of input: the target is a multiple of the alignment,
//     frame_seqlen is the merged grid, and the token total is the groups times the seqlen.
#include "video_prep.h"
#include "vit_geometry.h"

#include <cstdio>
#include <string>

using namespace strata_vit;

namespace {

// The official sampling and bound defaults: Qwen3VLVideoProcessor's fps/min_frames/max_frames, the checkpoint's
// video_preprocessor_config.json size (shortest_edge 4096 = min_pixels, longest_edge 25165824 = max_pixels) and
// the processor's default timestamp anchor.
constexpr double kFps = 2.0;
constexpr int kMinFrames = 4, kMaxFrames = 768;
constexpr long long kMinPixels = 4096, kMaxPixels = 25165824;

VitGeometry geometry() {
    VitGeometry geo;
    geo.patch = 16;
    geo.merge = 2;
    geo.patch_taps = 2;
    return geo;
}

}  // namespace

int main() {
    const VitGeometry geo = geometry();
    int fails = 0, checked = 0;
    auto check = [&](const std::string& what, bool ok) {
        ++checked;
        if (!ok) { std::printf("FAIL %s\n", what.c_str()); ++fails; }
    };
    auto probe = [](int total, double fps, int w, int h, int rot) {
        VideoProbe p;
        p.total_frames = total;
        p.src_fps = fps;
        p.width = w;
        p.height = h;
        p.rotation = rot;
        return p;
    };
    auto plan = [&](const VideoProbe& p, std::string& err) {
        return plan_video(p, geo, kFps, kMinFrames, kMaxFrames, "midpoint", kMinPixels, kMaxPixels, err);
    };
    // everything a plan says about the geometry and the token layout: what rotation must not change, and what
    // resizing must keep consistent
    auto same_shape = [](const VideoPlan& a, const VideoPlan& b) {
        return a.nf == b.nf && a.nf_padded == b.nf_padded && a.grid_t == b.grid_t && a.grid_h == b.grid_h
            && a.grid_w == b.grid_w && a.frame_seqlen == b.frame_seqlen && a.n_groups == b.n_groups
            && a.target_h == b.target_h && a.target_w == b.target_w && a.total_video_tokens == b.total_video_tokens
            && a.indices == b.indices && a.group_seconds == b.group_seconds;
    };

    {   // rotation is a change of axis, not of plan: 90/270 of (w, h) == unrotated (h, w); 180 == unrotated
        const int sizes[][2] = {{256, 256}, {640, 360}, {360, 640}, {1920, 1080}, {1080, 1920}, {16, 16}, {24, 32}, {2560, 1440}};
        const int totals[] = {8, 30, 120};
        const double fpses[] = {8.0, 25.0, 30.0};
        int compared = 0;
        for (auto& s : sizes)
            for (int total : totals)
                for (double fps : fpses) {
                    std::string e0, e1, e2, e3, ew;
                    VideoPlan flat = plan(probe(total, fps, s[0], s[1], 0), e0);
                    if (!e0.empty()) continue;                       // an impossible video (aspect, frames) plans nothing
                    VideoPlan swapped = plan(probe(total, fps, s[1], s[0], 0), ew);
                    VideoPlan r90 = plan(probe(total, fps, s[0], s[1], 90), e1);
                    VideoPlan r180 = plan(probe(total, fps, s[0], s[1], 180), e2);
                    VideoPlan r270 = plan(probe(total, fps, s[0], s[1], 270), e3);
                    const std::string what = std::to_string(s[0]) + "x" + std::to_string(s[1]);
                    check("90 degrees of " + what + " plans as the unrotated " + std::to_string(s[1]) + "x" + std::to_string(s[0]),
                          e1.empty() && same_shape(r90, swapped));
                    check("180 degrees of " + what + " plans as unrotated", e2.empty() && same_shape(r180, flat));
                    check("270 degrees of " + what + " plans as the unrotated " + std::to_string(s[1]) + "x" + std::to_string(s[0]),
                          e3.empty() && same_shape(r270, swapped));
                    check("rotation does not change the sampled frame indices",
                          r90.indices == flat.indices && r270.indices == flat.indices && r180.indices == flat.indices);
                    ++compared;
                }
        check("the rotation symmetry was actually exercised", compared > 0);
    }

    {   // the min_pixels bound is unreachable under the official defaults: the plan never lands below it
        const int widths[] = {8, 16, 24, 32, 48, 64, 128, 256, 640, 1920};
        int under = 0, at_floor = 0, n = 0;
        long long smallest = -1;
        for (int w : widths)
            for (int h : widths)
                for (int total : {4, 8, 60, 768}) {
                    std::string err;
                    VideoPlan p = plan(probe(total, 30.0, w, h, 0), err);
                    if (!err.empty()) continue;
                    ++n;
                    const int t_bar = ((p.nf + 1) / 2) * 2;
                    const long long t_pix = (long long) t_bar * p.target_h * p.target_w;
                    if (t_pix < kMinPixels) ++under;
                    if (t_pix == kMinPixels) ++at_floor;
                    if (smallest < 0 || t_pix < smallest) smallest = t_pix;
                }
        check("no plan lands under min_pixels (the bound's upscale branch is dead under the official defaults)", under == 0);
        check("the floor is reached exactly, so the bound is one default away from being live", at_floor > 0);
        std::printf("     min_pixels bound: %d plans, smallest t_pix %lld, %d at the floor, %d under it\n",
                    n, smallest, at_floor, under);
    }

    {   // the identities every plan must satisfy, over a sweep of shapes and frame counts
        const int dims[][2] = {{256, 256}, {640, 360}, {32, 32}, {1792, 1792}, {2560, 2560}, {64, 512}, {512, 64}};
        int n = 0, clamped = 0;
        for (auto& d : dims)
            for (int total : {4, 5, 8, 16, 30, 120, 800})
                for (double fps : {1.0, 8.0, 25.0, 60.0}) {
                    std::string err;
                    VideoPlan p = plan(probe(total, fps, d[0], d[1], 0), err);
                    if (!err.empty()) continue;
                    ++n;
                    check("target_h is a multiple of the alignment", p.target_h % geo.align() == 0);
                    check("target_w is a multiple of the alignment", p.target_w % geo.align() == 0);
                    check("frame_seqlen is the merged grid",
                          p.frame_seqlen == (p.grid_h * p.grid_w) / (geo.merge * geo.merge));
                    check("total_video_tokens is the groups times the seqlen",
                          p.total_video_tokens == p.n_groups * p.frame_seqlen);
                    check("n_groups is grid_t", p.n_groups == p.grid_t);
                    check("the target stayed inside the pixel bounds",
                          (long long) p.nf_padded * p.target_h * p.target_w <= kMaxPixels);
                    if ((long long) ((p.nf_padded / 2) * 2) * d[0] * d[1] > kMaxPixels) ++clamped;
                }
        check("the sweep covered real plans", n > 0);
        check("the sweep reached the max_pixels clamp", clamped > 0);
        std::printf("     bounds sweep: %d plans, %d over max_pixels before the clamp\n", n, clamped);
    }

    std::printf("%d checks, %d failures\n", checked, fails);
    return fails ? 1 : 0;
}