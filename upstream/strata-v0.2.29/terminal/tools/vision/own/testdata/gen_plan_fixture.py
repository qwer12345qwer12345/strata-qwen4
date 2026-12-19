#!/usr/bin/env python3
"""plan_fixture.txt from golden.json: both pin the native video plan to the official Qwen4 reference.

golden.json is what the pinned official processor produced (refs/qwen4-official/gen_golden.py, at HF
Qwen/Qwen4-35B-A3B c93e56b8 and transformers v5.27.1); this script only reshapes it into the three lines per
video that test_video_prep.cpp reads.  It reads and writes next to itself and takes no arguments, so it runs on
any machine that has the two files - the refs checkout it was generated from is not needed and never hardcoded.

    python3 testdata/gen_plan_fixture.py

A fixture's provenance (the source video's absolute path and sha256) stays in golden.json, where the C++ test does
not read it; this file carries only the numbers plan_video must reproduce.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def fixture_lines(golden):
    out = []
    for name, v in golden.items():
        p, g = v["probe"], v["video_grid_thw"]
        # name total fps w h nf grid_t grid_h grid_w frame_seqlen
        out.append(" ".join([name, str(p["n"]), repr(float(p["fps"])), str(p["w"]), str(p["h"]),
                             str(v["num_frames_sampled"]), str(g[0]), str(g[1]), str(g[2]),
                             str(v["frame_seqlen"])]))
        out.append("IDX " + " ".join(str(int(i)) for i in v["sampled_indices"]))
        # float(): a numpy timestamp reprs as np.float64(...), which std::atof reads as 0
        out.append("TS " + " ".join(repr(float(t)) for t in v["timestamps"]))
    return out


def main():
    golden = json.loads((HERE / "golden.json").read_text())
    (HERE / "plan_fixture.txt").write_text("\n".join(fixture_lines(golden)) + "\n")
    print(f"plan_fixture.txt: {len(golden)} videos, {len(fixture_lines(golden))} lines")


if __name__ == "__main__":
    main()