"""The video prompt's marker structure, pinned to the official processor's own output.

`terminal/tools/vision/own/testdata/golden.json` is what the pinned official reference produced (refs/qwen4-official:
HF Qwen/Qwen4-35B-A3B at c93e56b8 with transformers v5.27.1's Qwen3VLVideoProcessor).  Its token sequence carries the
contract `prepare()` has to meet, and nothing read it before:

    processing_qwen4.py's _expand_pad_ids replaces *each single* <|video_pad|> id and passes every other token
    through, while chat_template.jinja writes the whole <|vision_start|><|video_pad|><|vision_end|> triple.  So a
    video of n frame groups ends up with n+1 vision_start and n+1 vision_end - the template's own outer pair, kept -
    and n * frame_seqlen video_pad tokens.

Both halves are checked here: that the fixture still carries that structure, and that prepare() emits it for every
fixture's own group count and frame_seqlen.  Counts rather than ids, because the tests' ByteTokenizer numbers its
specials from 256 and only the shape is comparable across the two tokenizers.
"""
import json
import tempfile
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, Service
from serve.test_video_input import ROOT, VideoVision, sve_records
from serve.test_vram import VramEngine

GOLDEN = ROOT / "tools" / "vision" / "own" / "testdata" / "golden.json"
OFFICIAL_VISION_START, OFFICIAL_VISION_END, OFFICIAL_VIDEO_PAD = 248053, 248054, 248057


def fixture():
    return json.loads(GOLDEN.read_text())


class TheOfficialFixtureCarriesTheStructure(unittest.TestCase):
    """The fixture is the ground truth; if its own counts stop matching n+1, the reference moved and the contract moved."""

    def setUp(self):
        self.golden = fixture()

    def test_every_fixture_has_one_more_marker_pair_than_frame_groups(self):
        self.assertTrue(self.golden, "the golden fixture is empty")
        for name, e in self.golden.items():
            groups, fsl = e["video_grid_thw"][0], e["frame_seqlen"]
            if e.get("input_ids") is None:
                # vid_big: 12211 official tokens, committed as counts only (see its input_ids_note)
                counts = e["marker_counts"]
                self.assertEqual(counts["vision_start"], groups + 1, name)
                self.assertEqual(counts["vision_end"], groups + 1, name)
                self.assertEqual(counts["video_pad"], groups * fsl, name)
                continue
            ids = e["input_ids"]
            self.assertEqual(ids.count(OFFICIAL_VISION_START), groups + 1,
                             f"{name}: the official prompt kept the template's outer pair")
            self.assertEqual(ids.count(OFFICIAL_VISION_END), groups + 1, name)
            self.assertEqual(ids.count(OFFICIAL_VIDEO_PAD), groups * fsl, name)
            self.assertEqual(len(e["timestamps"]), groups, f"{name}: one timestamp per frame group")


class PrepareEmitsTheOfficialStructure(unittest.TestCase):
    """prepare(), driven by each fixture's own plan numbers, must produce that fixture's marker counts."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)

    def build(self, entry):
        groups, fsl = entry["video_grid_thw"][0], entry["frame_seqlen"]
        stamps = [float(t) for t in entry["timestamps"]]

        class FixtureVision(VideoVision):
            """VideoVision reporting one fixture's plan and encoding, so the official numbers drive prepare()."""

            def plan_video(self, source):
                self.plans.append(source)
                return {"nf_padded": groups * 2, "grid_t": groups, "grid_h": 16, "grid_w": 16,
                        "frame_seqlen": fsl, "src_fps": 30.0, "sample_fps": 2.0, "n_groups": groups,
                        "timestamps": stamps}

            def encode_video_all(self, sources, cancel=None, plans=None):
                out = []
                for i, s in enumerate(sources):
                    p = self.dir / f"vid{i}.vidsve"
                    p.write_bytes(sve_records(groups, fsl, 8))
                    out.append((p, groups, fsl, stamps, f"vkey{i}"))
                    self.encoded_videos.append(s)
                return out

        tok = ByteTokenizer()
        engine = VramEngine(tok)
        engine.loaded = True
        engine.max_context = 1 << 20                 # the budget is not what this test is about
        vision = FixtureVision(self.d)
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vision)
        svc.free_vram_mib = lambda: None
        self.addCleanup(getattr(svc, "close", lambda: None))
        ids, _t, _m = svc.prepare([{"role": "user", "content": [
            {"type": "text", "text": "what happens"}, {"type": "video", "source": "clip.mp4"}]}], None, {}, max_new=8)
        return ids, tok

    def test_prepare_matches_every_fixture(self):
        start, ipad, vpad, vend = (ByteTokenizer().encode(s, parse_special=True)[0] for s in
                                   ("<|vision_start|>", "<|image_pad|>", "<|video_pad|>", "<|vision_end|>"))
        checked = 0
        for name, e in fixture().items():
            ids, _tok = self.build(e)
            groups, fsl = e["video_grid_thw"][0], e["frame_seqlen"]
            with self.subTest(fixture=name):
                self.assertEqual(ids.count(start), groups + 1,
                                 f"{name}: the template's outer <|vision_start|> must survive the expansion")
                self.assertEqual(ids.count(vend), groups + 1, f"{name}: ditto <|vision_end|>")
                self.assertEqual(ids.count(vpad), groups * fsl, f"{name}: one run of frame_seqlen per group")
                self.assertNotIn(ipad, ids, f"{name}: a video prompt carries no image pad")
            checked += 1
        self.assertEqual(checked, len(fixture()))


if __name__ == "__main__":
    unittest.main()