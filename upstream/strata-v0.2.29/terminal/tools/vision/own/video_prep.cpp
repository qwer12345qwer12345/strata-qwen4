// tools/vision/own/video_prep.cpp - see video_prep.h
#include "video_prep.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#ifdef STRATA_VIT_OWN_FFMPEG
extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/opt.h>
#include <libavutil/display.h>
#include <libavutil/rational.h>
#include <libswscale/swscale.h>
}
#endif

namespace strata_vit {

int py_round(double x) {
    const double fl = std::floor(x);
    if (x - fl == 0.5) {   // exactly halfway: half to even (Python round / numpy .round)
        const long long lo = (long long) fl;
        return (int) (lo % 2 == 0 ? lo : lo + 1);
    }
    return (int) std::llround(x);
}

namespace {

// numpy linspace(0, stop, n) rounded half-to-even: step computed once, last point exact (as numpy sets it)
std::vector<int> linspace_indices(int total, int nf) {
    std::vector<int> idx(nf);
    if (nf == 1) {
        idx[0] = 0;
        return idx;
    }
    const double step = (double) (total - 1) / (double) (nf - 1);
    for (int i = 0; i < nf; ++i) idx[i] = py_round((double) i * step);
    idx[nf - 1] = total - 1;
    return idx;
}

}  // namespace

VideoPlan plan_video(const VideoProbe& probe, const VitGeometry& g, double fps, int min_frames, int max_frames, const std::string& anchor,
                     long long min_pixels, long long max_pixels, std::string& err) {
    VideoPlan plan;
    const int total = probe.total_frames;
    if (total <= 0) {
        err = "the video has no frames";
        return plan;
    }
    const int tp = g.patch_taps > 0 ? g.patch_taps : 2;   // temporal_patch_size (the tower's temporal taps)
    const double src_fps = probe.src_fps > 0 ? probe.src_fps : 24.0;

    // Qwen3VLVideoProcessor.sample_frames
    int nf = (int) ((double) total / src_fps * fps);   // int() truncates toward zero
    nf = std::min(std::max(nf, min_frames), max_frames);
    nf = std::min(nf, total);
    if (nf < tp) {
        err = "the video sampled to " + std::to_string(nf) + " frames, under the temporal patch size " + std::to_string(tp);
        return plan;
    }
    plan.indices = linspace_indices(total, nf);
    plan.nf = nf;
    plan.nf_padded = nf + (tp - nf % tp) % tp;
    plan.frame_indices = plan.indices;
    while ((int) plan.frame_indices.size() % tp != 0) plan.frame_indices.push_back(plan.indices.back());

    // smart_resize (video form): factor = patch * merge, t_bar over the sampled frame count
    const int factor = g.align();
    int h = probe.height, w = probe.width;
    if (probe.rotation == 90 || probe.rotation == 270) std::swap(h, w);
    if (h < factor || w < factor) {
        const double scale = std::max((double) factor / h, (double) factor / w);
        h = (int) (h * scale);
        w = (int) (w * scale);
    }
    if (h <= 0 || w <= 0 || (double) std::max(h, w) / (double) std::min(h, w) > 200) {
        err = "the video's aspect ratio is over 200 (" + std::to_string(w) + "x" + std::to_string(h) + ")";
        return plan;
    }
    const int t_bar = ((nf + tp - 1) / tp) * tp;
    int h_bar = py_round((double) h / factor) * factor;
    int w_bar = py_round((double) w / factor) * factor;
    const long long t_pix = (long long) t_bar * h_bar * w_bar;
    if (max_pixels > 0 && t_pix > max_pixels) {
        const double beta = std::sqrt((double) ((long long) t_bar * h * w) / (double) max_pixels);
        h_bar = std::max(factor, (int) std::floor((double) h / beta / factor) * factor);
        w_bar = std::max(factor, (int) std::floor((double) w / beta / factor) * factor);
    } else if (min_pixels > 0 && t_pix < min_pixels) {
        const double beta = std::sqrt((double) min_pixels / (double) ((long long) t_bar * h * w));
        h_bar = (int) std::ceil((double) h * beta / factor) * factor;
        w_bar = (int) std::ceil((double) w * beta / factor) * factor;
    }
    plan.target_h = h_bar;
    plan.target_w = w_bar;

    plan.grid_t = plan.nf_padded / tp;
    plan.grid_h = h_bar / g.patch;
    plan.grid_w = w_bar / g.patch;
    plan.frame_seqlen = (plan.grid_h * plan.grid_w) / (g.merge * g.merge);
    plan.n_groups = plan.grid_t;
    plan.total_video_tokens = plan.n_groups * plan.frame_seqlen;

    // processing_qwen4 _calculate_timestamps: per pair, anchor midpoint (default) or start
    const bool start_anchor = anchor == "start";
    plan.group_seconds.reserve(plan.n_groups);
    for (int k = 0; k < plan.n_groups; ++k) {
        const double t0 = (double) plan.frame_indices[k * tp] / src_fps;
        if (start_anchor) {
            plan.group_seconds.push_back(t0);
        } else {
            double t_last = t0;
            for (int j = 1; j < tp; ++j) t_last = (double) plan.frame_indices[k * tp + j] / src_fps;
            plan.group_seconds.push_back((t0 + t_last) / 2);
        }
    }
    return plan;
}

#ifdef STRATA_VIT_OWN_FFMPEG
namespace {

struct Ffmpeg {
    AVFormatContext* fmt = nullptr;
    AVCodecContext* dec = nullptr;
    AVFrame* frame = nullptr;
    AVPacket* pkt = nullptr;
    int vstream = -1;

    ~Ffmpeg() {
        if (frame) av_frame_free(&frame);
        if (pkt) av_packet_free(&pkt);
        if (dec) avcodec_free_context(&dec);
        if (fmt) avformat_close_input(&fmt);
    }
    bool open(const std::string& path, std::string& err) {
        if (avformat_open_input(&fmt, path.c_str(), nullptr, nullptr) < 0) {
            err = "FFmpeg could not open " + path;
            return false;
        }
        if (avformat_find_stream_info(fmt, nullptr) < 0) {
            err = "FFmpeg could not read the streams of " + path;
            return false;
        }
        vstream = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
        if (vstream < 0) {
            err = path + " holds no video stream";
            return false;
        }
        const AVCodec* codec = avcodec_find_decoder(fmt->streams[vstream]->codecpar->codec_id);
        if (!codec) {
            err = "no decoder for the video codec of " + path;
            return false;
        }
        dec = avcodec_alloc_context3(codec);
        avcodec_parameters_to_context(dec, fmt->streams[vstream]->codecpar);
        if (avcodec_open2(dec, codec, nullptr) < 0) {
            err = "the decoder of " + path + " could not open";
            return false;
        }
        frame = av_frame_alloc();
        pkt = av_packet_alloc();
        return true;
    }
};

// the rotation a stream asks for, in clockwise degrees (0, 90, 180, 270), from the display matrix
int stream_rotation(AVStream* s) {
#if LIBAVCODEC_VERSION_MAJOR >= 62   // FFmpeg 8 removed av_stream_get_side_data: the codec parameters carry the side data
    const uint8_t* m = nullptr;
    for (int i = 0; i < s->codecpar->nb_coded_side_data; ++i)
        if (s->codecpar->coded_side_data[i].type == AV_PKT_DATA_DISPLAYMATRIX) { m = s->codecpar->coded_side_data[i].data; break; }
#else
    uint8_t* m = av_stream_get_side_data(s, AV_PKT_DATA_DISPLAYMATRIX, nullptr);
#endif
    if (!m) return 0;
    const double rot = -av_display_rotation_get((const int32_t*) m);   // av_display_rotation_get is counter-clockwise
    int deg = (int) std::llround(rot);
    deg = ((deg % 360) + 360) % 360;
    return deg / 90 * 90;
}

double stream_fps(AVStream* s, bool& estimated) {
    estimated = false;
    AVRational r = s->avg_frame_rate;
    if (r.den <= 0 || r.num <= 0) r = s->r_frame_rate;
    if (r.den <= 0 || r.num <= 0) {
        estimated = true;
        return 24.0;
    }
    return av_q2d(r);
}

// clockwise rotation of an RGB24 buffer; dst gets the rotated copy
void rotate_rgb8(const uint8_t* src, int sw, int sh, int rot, std::vector<uint8_t>& dst, int& dw, int& dh) {
    if (rot == 90) {
        dw = sh;
        dh = sw;
        dst.resize((size_t) dw * dh * 3);
        for (int y = 0; y < sh; ++y)
            for (int x = 0; x < sw; ++x) {   // clockwise: new_x = sh-1-y, new_y = x
                const uint8_t* p = src + ((size_t) y * sw + x) * 3;
                uint8_t* q = dst.data() + ((size_t) (sh - 1 - y) * dw + x) * 3;
                q[0] = p[0];
                q[1] = p[1];
                q[2] = p[2];
            }
    } else if (rot == 180) {
        dw = sw;
        dh = sh;
        dst.resize((size_t) dw * dh * 3);
        for (int y = 0; y < sh; ++y)
            for (int x = 0; x < sw; ++x) {
                const uint8_t* p = src + ((size_t) y * sw + x) * 3;
                uint8_t* q = dst.data() + ((size_t) (sh - 1 - y) * dw + (sw - 1 - x)) * 3;
                q[0] = p[0];
                q[1] = p[1];
                q[2] = p[2];
            }
    } else {   // 270 clockwise: new_x = y, new_y = sw-1-x
        dw = sh;
        dh = sw;
        dst.resize((size_t) dw * dh * 3);
        for (int y = 0; y < sh; ++y)
            for (int x = 0; x < sw; ++x) {
                const uint8_t* p = src + ((size_t) y * sw + x) * 3;
                uint8_t* q = dst.data() + ((size_t) x * dw + (sw - 1 - y)) * 3;
                q[0] = p[0];
                q[1] = p[1];
                q[2] = p[2];
            }
    }
}

}  // namespace

bool video_probe(const std::string& path, VideoProbe& out, std::string& err) {
    Ffmpeg f;
    if (!f.open(path, err)) return false;
    AVStream* s = f.fmt->streams[f.vstream];
    out.width = s->codecpar->width;
    out.height = s->codecpar->height;
    out.rotation = stream_rotation(s);
    out.src_fps = stream_fps(s, out.fps_estimated);
    out.total_frames = s->nb_frames > 0 ? (int) s->nb_frames : 0;
    if (out.total_frames <= 0) {
        // count by decoding: the truth for containers that do not say
        int n = 0;
        while (av_read_frame(f.fmt, f.pkt) >= 0) {
            if (f.pkt->stream_index == f.vstream) {
                if (avcodec_send_packet(f.dec, f.pkt) >= 0)
                    while (avcodec_receive_frame(f.dec, f.frame) == 0) ++n;
            }
            av_packet_unref(f.pkt);
        }
        avcodec_send_packet(f.dec, nullptr);
        while (avcodec_receive_frame(f.dec, f.frame) == 0) ++n;
        out.total_frames = n;
        out.frames_counted = true;
    }
    if (out.total_frames <= 0) {
        err = path + " decoded to no frames";
        return false;
    }
    return true;
}

bool video_decode_sampled(const std::string& path, const VideoProbe& probe, const VitGeometry& geo, const VideoPlan& plan,
                          std::vector<PreparedImage>& out, std::string& err, std::vector<ImageU8>* raw) {
    Ffmpeg f;
    if (!f.open(path, err)) return false;
    const int total = probe.total_frames;
    std::vector<uint8_t> want((size_t) total + 1, 0);
    for (int i : plan.indices) want[i] = 1;
    int sw_w = f.dec->width, sw_h = f.dec->height;
    AVPixelFormat sw_fmt = f.dec->pix_fmt;
    SwsContext* sws = sws_getContext(sw_w, sw_h, sw_fmt, sw_w, sw_h, AV_PIX_FMT_RGB24, SWS_BICUBIC, nullptr, nullptr, nullptr);
    if (!sws) {
        err = "sws could not start for " + path;
        return false;
    }
    std::vector<uint8_t> rgb((size_t) sw_w * sw_h * 3);
    std::vector<ImageU8> frames;
    frames.reserve(plan.nf);
    int got = 0;
    auto take = [&]() {
        if (got >= plan.nf) return;
        ImageU8 img;
        img.w = f.dec->width;
        img.h = f.dec->height;
        img.rgb.assign(rgb.begin(), rgb.end());
        if (probe.rotation) {
            std::vector<uint8_t> rot;
            int dw = 0, dh = 0;
            rotate_rgb8(img.rgb.data(), img.w, img.h, probe.rotation, rot, dw, dh);
            img.rgb.swap(rot);
            img.w = dw;
            img.h = dh;
        }
        frames.push_back(std::move(img));
        ++got;
    };
    int frame_no = 0;
    auto receive_all = [&]() {
        while (got < plan.nf && avcodec_receive_frame(f.dec, f.frame) == 0) {
            const int fi = frame_no++;   // presentation order: the index is the position
            if (fi < total && want[fi]) {
                if (f.dec->width != sw_w || f.dec->height != sw_h || f.dec->pix_fmt != sw_fmt) {   // a stream that changes size or pixel format mid-way (VFR, concatenated segments)
                    sws_freeContext(sws);
                    sw_w = f.dec->width; sw_h = f.dec->height; sw_fmt = f.dec->pix_fmt;
                    sws = sws_getContext(sw_w, sw_h, sw_fmt, sw_w, sw_h, AV_PIX_FMT_RGB24, SWS_BICUBIC, nullptr, nullptr, nullptr);
                    rgb.assign((size_t) sw_w * sw_h * 3, 0);
                    if (!sws) { err = "sws could not restart for " + path + " (the video changed format mid-way)"; got = plan.nf; break; }
                }
                uint8_t* out_ptrs[4] = {rgb.data(), nullptr, nullptr, nullptr};
                int out_linesize[4] = {f.dec->width * 3, 0, 0, 0};
                sws_scale(sws, f.frame->data, f.frame->linesize, 0, f.dec->height, out_ptrs, out_linesize);
                take();
            }
        }
    };
    while (got < plan.nf && av_read_frame(f.fmt, f.pkt) >= 0) {
        if (f.pkt->stream_index == f.vstream) {
            if (avcodec_send_packet(f.dec, f.pkt) >= 0) receive_all();
        }
        av_packet_unref(f.pkt);
    }
    avcodec_send_packet(f.dec, nullptr);
    receive_all();
    sws_freeContext(sws);
    if ((int) frames.size() != plan.nf) {
        err = "decoded " + std::to_string(frames.size()) + " of " + std::to_string(plan.nf) + " planned frames from " + path;
        return false;
    }
    // resize each sampled frame (the temporal pad repeats the last one), then normalise to planar CHW float32
    out.clear();
    out.resize(plan.nf_padded);
    if (raw) raw->clear();
    ImageU8 resized;
    for (int i = 0; i < plan.nf_padded; ++i) {
        const ImageU8& src = frames[(size_t) std::min(i, (int) frames.size() - 1)];
        resize_bicubic(src, resized, plan.target_w, plan.target_h);
        if (raw) raw->push_back(resized);
        PreparedImage& p = out[i];
        p.w = plan.target_w;
        p.h = plan.target_h;
        p.chw.assign((size_t) 3 * p.h * p.w, 0.f);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < p.h; ++y)
                for (int x = 0; x < p.w; ++x) {
                    const float v = (float) resized.rgb[((size_t) y * p.w + x) * 3 + c];
                    p.chw[((size_t) c * p.h + y) * p.w + x] = (v / 255.f - geo.mean[c]) / geo.stdv[c];
                }
    }
    return true;
}

bool video_decode_streamed(const std::string& path, const VideoProbe& probe, const VitGeometry& geo, const VideoPlan& plan,
                           const std::function<bool(const PreparedImage&, int)>& on_frame, std::string& err) {
    Ffmpeg f;
    if (!f.open(path, err)) return false;
    const int total = probe.total_frames;
    std::vector<uint8_t> want((size_t) total + 1, 0);
    for (int i : plan.indices) want[i] = 1;
    int sw_w = f.dec->width, sw_h = f.dec->height;
    AVPixelFormat sw_fmt = f.dec->pix_fmt;
    SwsContext* sws = sws_getContext(sw_w, sw_h, sw_fmt, sw_w, sw_h, AV_PIX_FMT_RGB24, SWS_BICUBIC, nullptr, nullptr, nullptr);
    if (!sws) {
        err = "sws could not start for " + path;
        return false;
    }
    std::vector<uint8_t> rgb((size_t) sw_w * sw_h * 3);
    ImageU8 frames;                       // only the last sampled frame matters here: the temporal pad repeats it
    PreparedImage prep;
    int got = 0;
    auto emit = [&](const ImageU8& src, int idx) {
        ImageU8 resized;
        resize_bicubic(src, resized, plan.target_w, plan.target_h);
        prep.w = plan.target_w;
        prep.h = plan.target_h;
        prep.chw.assign((size_t) 3 * prep.h * prep.w, 0.f);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < prep.h; ++y)
                for (int x = 0; x < prep.w; ++x) {
                    const float v = (float) resized.rgb[((size_t) y * prep.w + x) * 3 + c];
                    prep.chw[((size_t) c * prep.h + y) * prep.w + x] = (v / 255.f - geo.mean[c]) / geo.stdv[c];
                }
        return on_frame(prep, idx);
    };
    int frame_no = 0;
    auto receive_all = [&]() {
        while (got < plan.nf && avcodec_receive_frame(f.dec, f.frame) == 0) {
            const int fi = frame_no++;   // presentation order: the index is the position
            if (fi < total && want[fi]) {
                if (f.dec->width != sw_w || f.dec->height != sw_h || f.dec->pix_fmt != sw_fmt) {   // a stream that changes size or pixel format mid-way (VFR, concatenated segments)
                    sws_freeContext(sws);
                    sw_w = f.dec->width; sw_h = f.dec->height; sw_fmt = f.dec->pix_fmt;
                    sws = sws_getContext(sw_w, sw_h, sw_fmt, sw_w, sw_h, AV_PIX_FMT_RGB24, SWS_BICUBIC, nullptr, nullptr, nullptr);
                    rgb.assign((size_t) sw_w * sw_h * 3, 0);
                    if (!sws) { err = "sws could not restart for " + path + " (the video changed format mid-way)"; got = plan.nf; break; }
                }
                uint8_t* out_ptrs[4] = {rgb.data(), nullptr, nullptr, nullptr};
                int out_linesize[4] = {f.dec->width * 3, 0, 0, 0};
                sws_scale(sws, f.frame->data, f.frame->linesize, 0, f.dec->height, out_ptrs, out_linesize);
                ImageU8 img;
                img.w = f.dec->width;
                img.h = f.dec->height;
                img.rgb.assign(rgb.begin(), rgb.end());
                if (probe.rotation) {
                    std::vector<uint8_t> rot;
                    int dw = 0, dh = 0;
                    rotate_rgb8(img.rgb.data(), img.w, img.h, probe.rotation, rot, dw, dh);
                    img.rgb.swap(rot);
                    img.w = dw;
                    img.h = dh;
                }
                frames = std::move(img);
                if (!emit(frames, got)) { got = plan.nf; break; }
                ++got;
            }
        }
    };
    while (got < plan.nf && av_read_frame(f.fmt, f.pkt) >= 0) {
        if (f.pkt->stream_index == f.vstream) {
            if (avcodec_send_packet(f.dec, f.pkt) >= 0) receive_all();
        }
        av_packet_unref(f.pkt);
    }
    avcodec_send_packet(f.dec, nullptr);
    receive_all();
    sws_freeContext(sws);
    if (got < plan.nf) {
        err = "decoded " + std::to_string(got) + " of " + std::to_string(plan.nf) + " planned frames from " + path;
        return false;
    }
    for (int i = got; i < plan.nf_padded && frames.w > 0; ++i)   // the temporal pad repeats the last frame
        if (!emit(frames, i)) break;
    return true;
}
#else
bool video_probe(const std::string&, VideoProbe&, std::string& err) {
    err = "this build has no FFmpeg; video input needs a build with STRATA_VIT_OWN_FFMPEG";
    return false;
}
bool video_decode_sampled(const std::string&, const VideoProbe&, const VitGeometry&, const VideoPlan&, std::vector<PreparedImage>&, std::string& err, std::vector<ImageU8>*) {
    err = "this build has no FFmpeg; video input needs a build with STRATA_VIT_OWN_FFMPEG";
    return false;
}
bool video_decode_streamed(const std::string&, const VideoProbe&, const VitGeometry&, const VideoPlan&, const std::function<bool(const PreparedImage&, int)>&, std::string& err) {
    err = "this build has no FFmpeg; video input needs a build with STRATA_VIT_OWN_FFMPEG";
    return false;
}
#endif

}  // namespace strata_vit
