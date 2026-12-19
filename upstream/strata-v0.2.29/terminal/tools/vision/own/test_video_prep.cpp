// test_video_prep.cpp - the native video planning against the pinned official processor's golden fixtures (refs/qwen4-official/golden).
//
// Each fixture line names a video with its probed numbers, the official plan (sampled frame count, video_grid_thw, frame_seqlen),
// then the sampled indices and the per-frame-group timestamps.  plan_video must reproduce them exactly: the sampling maths,
// the half-to-even rounding of numpy and Python, the smart_resize bounds and the timestamp anchor are all pinned here.
#include "video_prep.h"
#include "vit_geometry.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace strata_vit;

static std::vector<std::string> split_ws(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream iss(s);
    std::string t;
    while (iss >> t) out.push_back(t);
    return out;
}

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "plan_fixture.txt";
    std::ifstream f(path);
    if (!f) { std::printf("cannot open %s\n", path); return 2; }
    VitGeometry geo;
    geo.patch = 16;
    geo.merge = 2;
    geo.patch_taps = 2;
    int fails = 0, checked = 0;
    std::string line;
    auto check = [&](const std::string& name, bool ok, const std::string& what) {
        ++checked;
        if (!ok) { std::printf("FAIL %s: %s\n", name.c_str(), what.c_str()); ++fails; }
    };
    // each video is three fixture lines: its header (name total fps w h nf grid_t grid_h grid_w frame_seqlen), then its sampled
    // indices (IDX), then its per-group timestamps (TS).  The header is checked once the video's IDX and TS lines are in.
    std::string name;
    VideoProbe probe;
    std::vector<int> want_idx;
    std::vector<double> want_ts;
    int want_nf = 0, want_gt = 0, want_gh = 0, want_gw = 0, want_fsl = 0;
    bool have_header = false, have_idx = false, have_ts = false;
    auto run_checks = [&]() {
        std::string err;
        const VideoPlan plan = plan_video(probe, geo, 2.0, 4, 768, "midpoint", 4096, 25165824, err);
        check(name, err.empty(), std::string("plan failed: ") + err);
        if (!err.empty()) return;
        check(name, plan.nf == want_nf, "nf " + std::to_string(plan.nf) + " != " + std::to_string(want_nf));
        check(name, plan.grid_t == want_gt && plan.grid_h == want_gh && plan.grid_w == want_gw,
              "grid " + std::to_string(plan.grid_t) + "," + std::to_string(plan.grid_h) + "," + std::to_string(plan.grid_w) + " != " + std::to_string(want_gt) + "," + std::to_string(want_gh) + "," + std::to_string(want_gw));
        check(name, plan.frame_seqlen == want_fsl, "frame_seqlen " + std::to_string(plan.frame_seqlen) + " != " + std::to_string(want_fsl));
        check(name, plan.n_groups == want_gt, "n_groups != grid_t");
        check(name, plan.total_video_tokens == want_gt * want_fsl, "total_video_tokens");
        check(name, (int) want_idx.size() == plan.nf && std::equal(want_idx.begin(), want_idx.end(), plan.indices.begin()), "sampled indices differ");
        check(name, plan.nf_padded == plan.nf + (2 - plan.nf % 2) % 2, "nf_padded");
        check(name, (int) want_ts.size() == plan.group_seconds.size(), "timestamp count");
        for (size_t i = 0; i < std::min(want_ts.size(), plan.group_seconds.size()); ++i)
            check(name, std::fabs(want_ts[i] - plan.group_seconds[i]) < 1e-9, "timestamp " + std::to_string(i) + " differs");
        check(name, plan.target_h % geo.align() == 0 && plan.target_w % geo.align() == 0, "target not aligned");
        have_header = have_idx = have_ts = false;
    };
    while (std::getline(f, line)) {
        const auto w = split_ws(line);
        if (w.empty()) continue;
        if (w[0] == "IDX") {
            want_idx.clear();
            for (size_t i = 1; i < w.size(); ++i) want_idx.push_back(std::atoi(w[i].c_str()));
            have_idx = true;
        } else if (w[0] == "TS") {
            want_ts.clear();
            for (size_t i = 1; i < w.size(); ++i) want_ts.push_back(std::atof(w[i].c_str()));
            have_ts = true;
        } else {
            if (have_header) run_checks();
            // a video's header line: name total fps w h nf grid_t grid_h grid_w frame_seqlen
            if (w.size() < 10) { std::printf("bad fixture line: %s\n", line.c_str()); return 2; }
            name = w[0];
            probe = VideoProbe{};
            probe.total_frames = std::atoi(w[1].c_str());
            probe.src_fps = std::atof(w[2].c_str());
            probe.width = std::atoi(w[3].c_str());
            probe.height = std::atoi(w[4].c_str());
            want_nf = std::atoi(w[5].c_str());
            want_gt = std::atoi(w[6].c_str());
            want_gh = std::atoi(w[7].c_str());
            want_gw = std::atoi(w[8].c_str());
            want_fsl = std::atoi(w[9].c_str());
            have_header = true;
            continue;
        }
        if (have_header && have_idx && have_ts) run_checks();
    }
    if (have_header && have_idx && have_ts) run_checks();
    std::printf("%d checks, %d failures\n", checked, fails);
    return fails ? 1 : 0;
}