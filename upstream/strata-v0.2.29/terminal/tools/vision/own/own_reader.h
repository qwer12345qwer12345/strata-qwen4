// tools/vision/own/own_reader.h - strata-vision's reader loop on our own tower (`--tower own`): the same protocol as the mtmd one.
//
//   prints "READY <out_dim> own", then per stdin line  ENC <image> <output>  ->  "OK <n_tokens> <nx> <ny> <ms>"  or  "ERR <message>";  QUIT ends.
//   The output file is int32 {0x31455653 'SVE1', n_tokens, nx, ny, n_embd} then float32 [n_tokens][n_embd] (row i at x = i % nx, y = i / nx).
//
//   VID <video> <output> -> "OK <n_groups> <grid_h> <grid_w> <ms>" or "ERR <message>": a native video request.  The output file holds
//   one SVE1 record per temporal-patch frame group, in frame-group order (each with its own grid_h * grid_w / merge^2 tokens and the
//   group's 2D grid as nx, ny); the sidecar <output>.meta holds "VIDMETA <nf_padded> <grid_t> <grid_h> <grid_w> <src_fps> <sample_fps>"
//   then one timestamp per frame group (seconds, as the official processor computes them), so the server can build the prompt.
#pragma once

#include "cpu_caps.h"
#include "vit_geometry.h"

#include <string>

namespace strata_vit {

struct OwnReaderOptions {
    std::string mmproj;
    bool gpu = false;
    int threads = 0;          // CPU threads (<= 0: half the hardware threads, at most 16, as the mtmd reader)
    int max_tokens = 0;       // the helper's --max-tokens (0: the tower's own limit); a picture over it by more than an eighth is refused
    int min_tokens = 0;
    // Native video planning (the official Qwen3VLVideoProcessor defaults unless the server overrides them)
    double video_fps = 2.0;             // the sampling reference frame rate
    int video_min_frames = 4;           // the official minimum sampled frames
    int video_max_frames = 768;         // the official maximum sampled frames
    std::string video_anchor = "midpoint";   // the timestamp anchor: "midpoint" (average of the pair) or "start" (the pair's first frame)
    long long video_min_pixels = 4096;       // the checkpoint's video size.shortest_edge
    long long video_max_pixels = 25165824;   // the checkpoint's video size.longest_edge
};

// Test hook (STRATA_VIT_TEST_FAIL=gpu|load|warmup): our tower fails at that point before READY, as if there were no GPU, the load had failed, or the warm-up had
// run out of memory, so the server's GPU-to-CPU reader fallback can be checked on a box where ours would start.  True when `point` is the one named.
bool own_reader_inject_failure(const char* point);

// Runs the reader on stdin/stdout; returns the process exit code (0 after QUIT or end of input).  A failure before READY (no GPU, the load, the warm-up) is an
// "ERR ..." line on stdout and a non-zero exit code.
int own_reader_run(const OwnReaderOptions& o);

}  // namespace strata_vit
