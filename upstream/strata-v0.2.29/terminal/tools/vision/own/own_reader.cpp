// tools/vision/own/own_reader.cpp - see own_reader.h
#include "own_reader.h"

#include "cpu_caps.h"
#include "vit_cpu.h"
#include "vit_ref.h"
#include "video_prep.h"
#ifdef STRATA_VIT_GPU
#include "vit_gpu.h"
#endif

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <thread>

namespace strata_vit {

namespace {

// "ENC <image> <out>": the image path ends at the last space before the output path (a path of the image may hold spaces)
bool parse_enc(const std::string& line, std::string& img, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    img = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return !img.empty() && !out.empty();
}

// "VID <video> <out>": the same rule as ENC, for a native video request
bool parse_vid(const std::string& line, std::string& vid, std::string& out) {
    if (line.rfind("VID ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    vid = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return !vid.empty() && !out.empty();
}

// "PLAN <video>": the global video plan without encoding (the server checks the context budget before the vision session)
bool parse_plan(const std::string& line, std::string& vid) {
    if (line.rfind("PLAN ", 0) != 0) return false;
    vid = line.substr(5);
    while (!vid.empty() && (vid.back() == ' ' || vid.back() == '\r')) vid.pop_back();
    return !vid.empty();
}

}  // namespace

bool own_reader_inject_failure(const char* point) {
    const char* v = std::getenv("STRATA_VIT_TEST_FAIL");
    return v && point && std::string(v) == point;
}

int own_reader_run(const OwnReaderOptions& o) {
    using clock = std::chrono::steady_clock;
    const auto load_t0 = clock::now();
    // every return before READY goes through here: an "ERR ..." line (the server then starts the CPU reader where this was the GPU one)
    auto fail = [](const std::string& msg, int code) {
        std::printf("ERR %s\n", msg.c_str());
        std::fflush(stdout);
        return code;
    };
    const std::string injected = " (injected for a test: STRATA_VIT_TEST_FAIL)";
#ifndef STRATA_VIT_GPU
    if (o.gpu) return fail("this build has no GPU backend for the own tower", 3);
#endif
    Gguf gg;
    VitGeometry geo;
    std::string err;
    if (!gg.open(o.mmproj, err) || !vit_geometry_from_gguf(gg, geo, err) || !vit_geometry_supported(geo, err))
        return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
    int threads = o.threads;
    std::unique_ptr<VitRef> cpu;
    std::unique_ptr<VitCpu> fast;
#ifdef STRATA_VIT_GPU
    std::unique_ptr<VitGpu> gpu;
    if (o.gpu) {
        std::string why;
        if (geo.head_dim > kVitGpuMaxHeadDim)
            return fail("this picture reader file has attention heads of size " + std::to_string(geo.head_dim) + "; the GPU picture reader handles up to " +
                            std::to_string(kVitGpuMaxHeadDim) + " (the CPU picture reader reads it)", 1);
        if (own_reader_inject_failure("gpu")) return fail("this picture reader found no GPU" + injected, 3);
        if (!VitGpu::available(why)) return fail("this picture reader found no GPU (" + why + ")", 3);
        gpu.reset(new VitGpu());
        // buffers for the warm-up picture below (2048 x 2048: 4,096 tokens at most, fewer under a lower limit): claimed now, before READY.  A larger limit
        // (the app allows up to 16,384 image tokens) grows them when such a picture comes: slower for that picture, never an error.
        const int tokens = std::min(o.max_tokens > 0 ? o.max_tokens : geo.max_tokens, 4096);
        if (!gpu->load(gg, geo, 0, tokens * 4, err)) return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
        if (own_reader_inject_failure("load")) return fail("cannot load the vision encoder " + o.mmproj + injected, 1);   // after the load: its memory is freed on return
    }
#endif
    if (!o.gpu) {
        // the CPU path of the own tower is the fast tower (VitCpu); STRATA_VIT_CPU=ref selects the float32 reference (VitRef: the oracle, for tests)
        const char* sel = std::getenv("STRATA_VIT_CPU");
        if (!(sel && std::string(sel) == "ref")) {
            fast.reset(new VitCpu());
            if (!fast->load(gg, geo, err)) return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
        } else {
            cpu.reset(new VitRef());
            if (!cpu->load(gg, geo, err)) return fail("cannot load the vision encoder " + o.mmproj + " (" + err + ")", 1);
        }
        if (own_reader_inject_failure("load")) return fail("cannot load the vision encoder " + o.mmproj + injected, 1);
        if (threads <= 0) threads = (int) std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
    }
    std::fprintf(stderr, "strata-vision: own tower (%s, %d layers, width %d) loaded in %.1f s, %s\n", geo.projector.c_str(), geo.layers, geo.width,
                 std::chrono::duration<double>(clock::now() - load_t0).count(), o.gpu ? "on the GPU" : ("on the CPU, " + std::to_string(threads) + " threads").c_str());
    auto encode = [&](const PreparedImage& prep, std::vector<float>& rows, int& nx, int& ny, std::string& e) {
#ifdef STRATA_VIT_GPU
        if (gpu) return gpu->encode(prep, rows, nx, ny, e);
#endif
        if (fast) return fast->encode(prep, threads, rows, nx, ny, e);
        return cpu->encode(prep, threads, rows, nx, ny, e);
    };
    // one native video frame group: the two temporal taps, jointly encoded
    auto encode_pair = [&](const PreparedImage& a, const PreparedImage& b, std::vector<float>& rows, int& nx, int& ny, std::string& e) {
#ifdef STRATA_VIT_GPU
        if (gpu) return gpu->encode_pair(a, b, rows, nx, ny, e);
#endif
        if (fast) return fast->encode_pair(a, b, threads, rows, nx, ny, e);
        return cpu->encode_pair(a, b, threads, rows, nx, ny, e);
    };
#ifdef STRATA_VIT_GPU
    if (gpu) {   // warm up at the largest picture before READY: the work buffers are taken now, not at the first real picture
        const auto w0 = clock::now();
        ImageU8 gray;
        gray.w = gray.h = 2048;
        gray.rgb.assign((size_t) 2048 * 2048 * 3, 128);
        PreparedImage wp;
        std::vector<float> rows;
        int nx = 0, ny = 0;
        err.clear();
        if (own_reader_inject_failure("warmup")) err = "out of GPU memory" + injected;
        if (err.empty() && prepare_image(gray, geo, o.min_tokens, o.max_tokens, wp, err) && encode(wp, rows, nx, ny, err))
            std::fprintf(stderr, "strata-vision: warmed up at %d image tokens in %.1f s, %.0f MiB of GPU memory\n", nx * ny,
                         std::chrono::duration<double>(clock::now() - w0).count(), (double) gpu->device_bytes() / 1048576.0);
        else
            return fail("the vision encoder failed its warm-up (" + err + ")", 1);
    }
#endif
#ifdef STRATA_VIT_OWN_FFMPEG
    // A fourth word "vid" says the reader can read video (a server reads only the start: "READY").  Video needs the
    // model's two temporal patch weights: a single-tap tower cannot form a native frame group (encode_pair refuses it).
    if (geo.patch_taps == 2)
        std::printf("READY %d own vid\n", geo.out_dim);
    else
        std::printf("READY %d own\n", geo.out_dim);
#else
    std::printf("READY %d own\n", geo.out_dim);
#endif
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        std::string img, out, vid_path;
        if (!parse_enc(line, img, out)) {
            std::string plan_vid;
            if (parse_plan(line, plan_vid)) {
                // ---- the global video plan without encoding: probe, plan, the frame-group timestamps ----
                err.clear();
                VideoProbe probe;
                if (!video_probe(plan_vid, probe, err)) { std::printf("ERR cannot read the video %s (%s)\n", plan_vid.c_str(), err.c_str()); std::fflush(stdout); continue; }
                const VideoPlan plan = plan_video(probe, geo, o.video_fps, o.video_min_frames, o.video_max_frames, o.video_anchor, o.video_min_pixels, o.video_max_pixels, err);
                if (!err.empty()) { std::printf("ERR the video could not be planned (%s)\n", err.c_str()); std::fflush(stdout); continue; }
                if (o.max_tokens > 0 && plan.frame_seqlen > o.max_tokens + o.max_tokens / 8) {
                    std::printf("ERR a video frame group became %d tokens, over the limit of %d (vision.max_tokens); sample fewer frames or raise the limit\n", plan.frame_seqlen, o.max_tokens);
                    std::fflush(stdout);
                    continue;
                }
                std::string ts;
                for (double s : plan.group_seconds) {
                    char buf[32];
                    std::snprintf(buf, sizeof buf, "%.6f", s);
                    if (!ts.empty()) ts += ",";
                    ts += buf;
                }
                std::printf("PLANOK %d %d %d %d %d %.6f %.6f %s\n", plan.nf_padded, plan.grid_t, plan.grid_h, plan.grid_w,
                            plan.frame_seqlen, probe.src_fps, o.video_fps, ts.c_str());
                std::fflush(stdout);
                continue;
            }
            if (!parse_vid(line, vid_path, out)) { std::printf("ERR expected: ENC <image> <output>, VID <video> <output> or PLAN <video>\n"); std::fflush(stdout); continue; }
            // ---- a native video request: probe, plan, decode the sampled frames, encode every temporal-patch frame group ----
            const auto t0v = clock::now();
            err.clear();
            VideoProbe probe;
            if (!video_probe(vid_path, probe, err)) { std::printf("ERR cannot read the video %s (%s)\n", vid_path.c_str(), err.c_str()); std::fflush(stdout); continue; }
            const VideoPlan plan = plan_video(probe, geo, o.video_fps, o.video_min_frames, o.video_max_frames, o.video_anchor, o.video_min_pixels, o.video_max_pixels, err);
            if (!err.empty()) { std::printf("ERR the video could not be planned (%s)\n", err.c_str()); std::fflush(stdout); continue; }
            // never silently produce many times the budget (I7, #3690): a frame group over the limit (a rounding margin of an eighth) is refused
            if (o.max_tokens > 0 && plan.frame_seqlen > o.max_tokens + o.max_tokens / 8) {
                std::printf("ERR a video frame group became %d tokens, over the limit of %d (vision.max_tokens); sample fewer frames or raise the limit\n", plan.frame_seqlen, o.max_tokens);
                std::fflush(stdout);
                continue;
            }
            // A video-level encoding session, streamed (native video phase 5): a producer thread decodes, resizes and
            // normalises while this thread encodes each frame group as its pair arrives.  The queue holds at most
            // kPipeGroups frame groups, so RAM keeps a few groups (not the whole video), CPU prep overlaps GPU encoding,
            // and the encoder's buffers are reused across groups.  One session per request: the weights stay loaded.
            constexpr int kPipeGroups = 2;
            struct PairMsg { PreparedImage a, b; std::string err; };
            std::deque<PairMsg> queue;
            std::mutex mq;
            std::condition_variable cv_fill, cv_drain;
            bool consumer_gone = false, producer_done = false;
            std::thread producer([&] {
                PreparedImage even;
                bool have_even = false;
                std::string perr;
                video_decode_streamed(vid_path, probe, geo, plan, [&](const PreparedImage& img, int idx) {
                    if (idx % 2 == 0) { even = img; have_even = true; return true; }
                    PreparedImage a = std::move(even);
                    have_even = false;
                    std::unique_lock<std::mutex> lk(mq);
                    cv_fill.wait(lk, [&] { return consumer_gone || (int) queue.size() < kPipeGroups; });
                    if (consumer_gone) return false;
                    queue.push_back({std::move(a), img, {}});
                    cv_drain.notify_one();
                    return true;
                }, perr);
                std::unique_lock<std::mutex> lk(mq);
                if (!perr.empty()) queue.push_back({{}, {}, perr});
                producer_done = true;
                cv_drain.notify_all();
            });
            const int gnx = plan.grid_w / geo.merge, gny = plan.grid_h / geo.merge;
            FILE* f = std::fopen(out.c_str(), "wb");
            if (!f) { std::printf("ERR cannot write %s\n", out.c_str()); std::fflush(stdout); { std::unique_lock<std::mutex> lk(mq); consumer_gone = true; } cv_fill.notify_all(); cv_drain.notify_all(); producer.join(); continue; }
            bool ok = true;
            std::vector<float> rows;
            int produced = 0;
            while (produced < plan.n_groups) {
                PairMsg msg;
                {
                    std::unique_lock<std::mutex> lk(mq);
                    cv_drain.wait(lk, [&] { return !queue.empty() || producer_done; });
                    if (queue.empty()) { ok = false; err = "the video stream ended after " + std::to_string(produced) + " of " + std::to_string(plan.n_groups) + " frame groups"; break; }
                    msg = std::move(queue.front());
                    queue.pop_front();
                    cv_fill.notify_one();
                }
                if (!msg.err.empty()) { ok = false; err = msg.err; break; }
                int nx = 0, ny = 0;
                err.clear();
                if (!encode_pair(msg.a, msg.b, rows, nx, ny, err)) { ok = false; break; }
                if (nx != gnx || ny != gny) { ok = false; err = "the encoder's grid (" + std::to_string(nx) + "x" + std::to_string(ny) + ") is not the plan's (" + std::to_string(gnx) + "x" + std::to_string(gny) + ")"; break; }
                const int32_t hdr[5] = {0x31455653, plan.frame_seqlen, gnx, gny, geo.out_dim};
                if (std::fwrite(hdr, sizeof hdr, 1, f) != 1 || std::fwrite(rows.data(), sizeof(float) * (size_t) geo.out_dim, (size_t) plan.frame_seqlen, f) != (size_t) plan.frame_seqlen) { ok = false; break; }
                ++produced;
            }
            std::fclose(f);
            { std::unique_lock<std::mutex> lk(mq); consumer_gone = true; }
            cv_fill.notify_all();
            cv_drain.notify_all();
            producer.join();
            if (produced < plan.n_groups && ok) { ok = false; err = "the video stream ended after " + std::to_string(produced) + " of " + std::to_string(plan.n_groups) + " frame groups"; }
            if (!ok) { std::remove(out.c_str()); std::printf("ERR the video encoding failed (%s)\n", err.empty() ? "short write" : err.c_str()); std::fflush(stdout); continue; }
            // the sidecar the server reads to build the prompt: the plan's numbers, then one timestamp per frame group (seconds)
            {
                FILE* mf = std::fopen((out + ".meta").c_str(), "wb");
                if (!mf) { std::remove(out.c_str()); std::printf("ERR cannot write %s.meta\n", out.c_str()); std::fflush(stdout); continue; }
                std::fprintf(mf, "VIDMETA %d %d %d %d %.6f %.6f\n", plan.nf_padded, plan.grid_t, plan.grid_h, plan.grid_w, probe.src_fps, o.video_fps);
                for (double s : plan.group_seconds) std::fprintf(mf, "%.6f\n", s);
                std::fclose(mf);
            }
            const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0v).count();
            std::printf("OK %d %d %d %.0f\n", plan.n_groups, plan.grid_h, plan.grid_w, ms);
            std::fflush(stdout);
            continue;
        }
        const auto t0 = clock::now();
        ImageU8 src;
        PreparedImage prep;
        if (!image_load_file(img, src, err)) { std::printf("ERR cannot read the image %s\n", img.c_str()); std::fflush(stdout); continue; }
        if (!prepare_image(src, geo, o.min_tokens, o.max_tokens, prep, err)) { std::printf("ERR the image could not be preprocessed (%s)\n", err.c_str()); std::fflush(stdout); continue; }
        const int n_expect = (prep.w / geo.align()) * (prep.h / geo.align());
        // never silently produce many times the budget (I7, #3690): over the limit (a rounding margin of an eighth) the picture is refused
        if (o.max_tokens > 0 && n_expect > o.max_tokens + o.max_tokens / 8) {
            std::printf("ERR the picture became %d image tokens, over the limit of %d (vision.max_tokens); send a smaller picture or raise the limit\n", n_expect,
                        o.max_tokens);
            std::fflush(stdout);
            continue;
        }
        std::vector<float> rows;
        int nx = 0, ny = 0;
        if (std::getenv("STRATA_VIT_PROF"))
            std::fprintf(stderr, "vit-prof: read + decode + prepare %.2f ms\n", std::chrono::duration<double, std::milli>(clock::now() - t0).count());
        if (!encode(prep, rows, nx, ny, err)) { std::printf("ERR the vision encoder failed (%s)\n", err.c_str()); std::fflush(stdout); continue; }
        const int n = nx * ny;
        FILE* f = std::fopen(out.c_str(), "wb");
        if (!f) { std::printf("ERR cannot write %s\n", out.c_str()); std::fflush(stdout); continue; }
        const int32_t hdr[5] = {0x31455653, n, nx, ny, geo.out_dim};
        const bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 && std::fwrite(rows.data(), sizeof(float) * (size_t) geo.out_dim, (size_t) n, f) == (size_t) n;
        std::fclose(f);
        if (!ok) { std::printf("ERR short write to %s\n", out.c_str()); std::fflush(stdout); continue; }
        const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
        std::printf("OK %d %d %d %.0f\n", n, nx, ny, ms);
        std::fflush(stdout);
    }
    return 0;
}

}  // namespace strata_vit
