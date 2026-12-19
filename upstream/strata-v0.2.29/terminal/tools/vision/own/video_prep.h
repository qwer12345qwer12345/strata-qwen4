// tools/vision/own/video_prep.h - native video to the tower's input: probe, sample, size, normalise, frame-group pairs (native video phase 2).
//
// The maths follows the pinned official references exactly (see refs/qwen4-official/BASELINE.md):
//   - transformers v5.27.1 Qwen3VLVideoProcessor.sample_frames: num_frames = int(total / src_fps * fps), clamped to
//     [min_frames, max_frames] and total; indices = linspace(0, total - 1, num_frames) rounded half-to-even (numpy .round()).
//   - smart_resize with factor = patch * merge and t_bar = ceil(nf / temporal_patch_size) * temporal_patch_size, bounded by
//     max_pixels / min_pixels (the checkpoint's video_preprocessor_config.json: 25165824 / 4096); Python round() is half-to-even.
//   - processing_qwen4.py _calculate_timestamps: indices padded to a multiple of temporal_patch_size by repeating the last index;
//     timestamps = idx / src_fps; anchor "midpoint" (default) averages the pair, "start" takes the first.
//   - patchify: frame count padded to a multiple of temporal_patch_size by repeating the last frame; each frame-group token's
//     feature vector is channel-outermost [c][t][ky][kx], length 3 * temporal_patch_size * patch^2.
//
// Decoding uses FFmpeg (libavformat / libavcodec / libswscale) when the build has it (STRATA_VIT_OWN_FFMPEG); the planning maths
// below is pure C++ and testable without it.
#pragma once

#include "image_prep.h"   // ImageU8, PreparedImage
#include "vit_geometry.h"

#include <functional>
#include <string>
#include <vector>

namespace strata_vit {

struct VideoProbe {
    int total_frames = 0;       // frames in the stream (container count, or the decoded count when the container says nothing)
    double src_fps = 24.0;      // the stream's frame rate; 24 when the container has none (the official default, fps_estimated)
    int width = 0, height = 0;  // coded size, before rotation
    int rotation = 0;           // degrees clockwise to apply after decode (0, 90, 180, 270)
    bool fps_estimated = false;
    bool frames_counted = false;   // total_frames came from an actual decode count, not the container
};

struct VideoPlan {
    std::vector<int> indices;          // sampled source frame indices, length nf, ascending
    int nf = 0;                        // sampled frames before temporal padding
    int nf_padded = 0;                 // after repeating the last index/frame to a multiple of temporal_patch_size
    std::vector<int> frame_indices;    // frame indices of the padded sequence (length nf_padded)
    int target_h = 0, target_w = 0;    // resize target, multiples of geo.align()
    int grid_t = 0, grid_h = 0, grid_w = 0;   // video_grid_thw
    int frame_seqlen = 0;              // tokens per frame group after the merger: grid_h * grid_w / merge^2
    int n_groups = 0;                  // == grid_t
    std::vector<double> group_seconds; // one timestamp per frame group, in seconds
    int total_video_tokens = 0;        // n_groups * frame_seqlen
};

// Probe a video file.  False with `err` when it is not a video FFmpeg can open.
bool video_probe(const std::string& path, VideoProbe& out, std::string& err);

// The whole sampling / sizing / timestamp plan for a probed video.  fps: the sampling rate (the official default is 2);
// min_frames / max_frames the official defaults (4 / 768); anchor "midpoint" (default) or "start".
// min_pixels / max_pixels the checkpoint's video size bounds (0 = no bound).  False with `err` on an impossible video
// (aspect over 200, too few frames, ...), as the official processor would.
VideoPlan plan_video(const VideoProbe& probe, const VitGeometry& g, double fps, int min_frames, int max_frames, const std::string& anchor,
                     long long min_pixels, long long max_pixels, std::string& err);

// Decode, pick the sampled frames, resize each to the plan's target (the Pillow-exact bicubic), normalise to planar CHW
// float32 and repeat the last frame for the temporal pad.  out has nf_padded PreparedImages in frame order.
// `raw` (when not null) receives the resized 8-bit RGB frames before normalisation (for tests and the pair builder).
bool video_decode_sampled(const std::string& path, const VideoProbe& probe, const VitGeometry& geo, const VideoPlan& plan,
                          std::vector<PreparedImage>& out, std::string& err, std::vector<ImageU8>* raw = nullptr);

// The same decode as a stream (native video phase 5): for every padded frame in order, on_frame receives the
// fully prepared planar CHW image and its index (0..nf_padded-1) as soon as it is produced, so a producer thread can
// feed a bounded queue while the encoder consumes.  Returns false with `err` on a decode failure; on_frame returning
// false stops the stream (the consumer gave up).  The last frame is repeated for the temporal pad, as above.
bool video_decode_streamed(const std::string& path, const VideoProbe& probe, const VitGeometry& geo, const VideoPlan& plan,
                           const std::function<bool(const PreparedImage&, int)>& on_frame, std::string& err);

// Python/numpy half-to-even rounding of a double (the official round() and np.round() semantics).
int py_round(double x);

}  // namespace strata_vit
