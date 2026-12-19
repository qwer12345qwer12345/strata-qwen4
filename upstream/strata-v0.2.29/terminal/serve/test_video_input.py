"""Native video input: the frontend's video parts, prepare()'s frame-group prompt expansion (one timestamped run per
native frame group), the combined SVE1 embeddings file in media order, the context budget checked against the
reader's plan before any encoding, the refusals (a reader without video, a plan that does not fit), and the plan
line the reader answers a PLAN with."""
import contextlib
import hashlib
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate, media_of, openai_to_messages, videos_of
from serve.server import ByteTokenizer, ContextOverflow, Service, Vision
from serve.test_vram import VramEngine

ROOT = Path(__file__).resolve().parents[1]


def sve_records(n_groups, n_per_group, n_embd):
    """One SVE1 record per group: the reader's output layout (magic, n, nx, ny, n_embd, fp32 rows)."""
    out = b""
    for g in range(n_groups):
        out += struct.pack("<IIIII", 0x31455653, n_per_group, 2, 2, n_embd)
        out += bytes((g * 31 + i) % 251 for i in range(n_per_group * n_embd * 4))
    return out


class VideoVision:
    """A strata-vision stand-in that speaks the video protocol: PLAN -> two frame groups of 64 tokens."""
    def __init__(self, d):
        self.dir = Path(d)
        self.video = True
        self.elastic = False
        self.plans, self.encoded_videos, self.images = [], [], []
        self.grid_h, self.grid_w = 16, 16

    batch = staticmethod(contextlib.nullcontext)

    def alive(self):
        return True

    def restart(self):
        pass

    def unload(self):
        pass

    def plan_video(self, source):
        self.plans.append(source)
        fsl = self.grid_h * self.grid_w // 4
        return {"nf_padded": 4, "grid_t": 2, "grid_h": self.grid_h, "grid_w": self.grid_w, "frame_seqlen": fsl,
                "src_fps": 30.0, "sample_fps": 2.0, "n_groups": 2, "timestamps": [0.2833333333, 1.4166666667]}

    def encode_all(self, sources, cancel=None):
        out = []
        for i, s in enumerate(sources):
            p = self.dir / f"img{i}.sve"
            p.write_bytes(sve_records(1, 4, 8))
            out.append((p, 4))
            self.images.append(s)
        return out

    def encode_video_all(self, sources, cancel=None, plans=None):
        out = []
        for i, s in enumerate(sources):
            p = self.dir / f"vid{i}.vidsve"
            p.write_bytes(sve_records(2, 64, 8))        # the real reader writes frame_seqlen rows per record
            out.append((p, 2, self.grid_h * self.grid_w // 4, [0.2833333333, 1.4166666667], f"vkey{i}"))
            self.encoded_videos.append(s)
        return out


class VideoPrompt(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.tok = ByteTokenizer()
        self.engine = VramEngine(self.tok)
        self.engine.loaded = True
        self.vision = VideoVision(self.d)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"),
                           vision=self.vision)
        self.svc.free_vram_mib = lambda: None
        self.addCleanup(self.drop_embeddings)

    def drop_embeddings(self):
        path = getattr(getattr(self.svc, "embeddings", None), "path", None)
        if path is not None:
            path.unlink(missing_ok=True)

    def prepare(self, content, max_new=8):
        return self.svc.prepare([{"role": "user", "content": content}], None, {}, max_new=max_new)

    def markers(self):
        tok = self.tok
        return (tok.encode("<|vision_start|>", parse_special=True)[0],
                tok.encode("<|image_pad|>", parse_special=True)[0],
                tok.encode("<|video_pad|>", parse_special=True)[0],
                tok.encode("<|vision_end|>", parse_special=True)[0])

    def runs_of(self, ids, vpad):
        """The positions of <|video_pad|> runs of length >= 2 (an expanded frame group is one)."""
        out, i = [], 0
        while i < len(ids):
            if ids[i] == vpad:
                j = i
                while j < len(ids) and ids[j] == vpad:
                    j += 1
                if j - i >= 2:
                    out.append((i, j - i))
                i = j
            else:
                i += 1
        return out

    def test_video_prompt_expands_to_timestamped_frame_groups(self):
        ids, _thinking, _max_new = self.prepare(
            [{"type": "text", "text": "what happens"}, {"type": "video", "source": "clip.mp4"}])
        start, _ipad, vpad, vend = self.markers()
        runs = self.runs_of(ids, vpad)
        self.assertEqual([n for _at, n in runs], [64, 64])          # two frame groups of 16*16/4 tokens
        for at, n in runs:
            self.assertEqual(ids[at - 1], start)                    # vision_start right before the run
            self.assertEqual(ids[at + n], vend)                     # vision_end right after it
        # each run is preceded by its timestamp tokens: "<0.3 seconds>" then "<1.4 seconds>"
        first = self.tok.encode("<0.3 seconds>", parse_special=False)
        second = self.tok.encode("<1.4 seconds>", parse_special=False)
        at0 = runs[0][0] - 1 - len(first)                 # the timestamp sits before vision_start
        self.assertEqual(ids[at0:at0 + len(first)], first)
        at1 = runs[1][0] - 1 - len(second)
        self.assertEqual(ids[at1:at1 + len(second)], second)
        # the outer boundaries of the video's expansion: the template's own pair stays around the groups.  The
        # official processor replaces each single <|video_pad|> id and passes every other token through, so a video of
        # n frame groups carries n+1 of each marker - see test_video_golden.py, which checks that against golden.json.
        self.assertEqual(ids.count(start), 3)                    # the template's outer one, plus the two groups'
        self.assertEqual(ids.count(vend), 3)                     # ditto for vision_end
        self.assertEqual(ids[at0 - 1], start)                    # the outer vision_start sits just before the first timestamp
        self.assertGreater(ids.index(vend, runs[1][0]), runs[1][0])   # the last group's vision_end follows its run
        self.assertEqual(self.vision.plans, ["clip.mp4"])           # planned before any encoding
        self.assertEqual(self.vision.encoded_videos, ["clip.mp4"])

    def test_combined_embeddings_file_is_in_media_order(self):
        _ids, _t, _m = self.prepare([{"type": "video", "source": "clip.mp4"},
                                    {"type": "text", "text": " and "},
                                    {"type": "image", "source": "x.png"}])
        combined = Path(self.svc.embeddings.path)
        self.assertTrue(combined.exists())
        want = (self.d / "vid0.vidsve").read_bytes() + (self.d / "img0.sve").read_bytes()
        self.assertEqual(combined.read_bytes(), want)               # the video's two records, then the image
        keys = self.svc.embeddings.keys
        self.assertEqual(len(keys), 3)
        self.assertEqual(keys[0], hashlib.sha256(b"vkey0:g0").hexdigest()[:16])
        self.assertEqual(keys[1], hashlib.sha256(b"vkey0:g1").hexdigest()[:16])
        self.assertEqual(keys[2], "img0")

    def test_the_context_budget_is_checked_against_the_plan_before_encoding(self):
        self.engine.max_context = 1024
        self.vision.grid_h = self.vision.grid_w = 64                # 64*64/4 = 1024 tokens per frame group
        with self.assertRaises(ContextOverflow):
            self.prepare([{"type": "video", "source": "long.mp4"}])
        self.assertEqual(self.vision.plans, ["long.mp4"])           # the plan was made...
        self.assertEqual(self.vision.encoded_videos, [])            # ...and the vision compute never started

    def test_a_reader_without_video_is_refused_with_a_clear_error(self):
        self.vision.video = False
        with self.assertRaises(ValueError) as cm:
            self.prepare([{"type": "video", "source": "clip.mp4"}])
        self.assertIn("FFmpeg", str(cm.exception))

    def test_a_literal_video_pad_in_text_stays_text(self):
        ids, _t, _m = self.prepare([{"type": "text", "text": "say <|video_pad|> and "},
                                    {"type": "video", "source": "clip.mp4"}])
        _start, _ipad, vpad, _vend = self.markers()
        runs = self.runs_of(ids, vpad)
        self.assertEqual([n for _at, n in runs], [64, 64])          # both frame groups of the media item expanded
        literal = self.tok.encode("<|video_pad|>", parse_special=False)
        found = any(ids[i:i + len(literal)] == literal for i in range(len(ids) - len(literal) + 1))
        self.assertTrue(found)                                      # the text's one stayed byte tokens

    def test_a_mixed_turn_borrows_the_vram_for_the_pictures_too(self):
        engine = VramEngine(self.tok, elastic=True)
        engine.loaded = True
        vision = VideoVision(self.d)
        vision.elastic, vision.elastic_mib = True, 2048
        calls_at_image_encode = []
        base_encode_all = vision.encode_all
        def encode_all(sources, cancel=None):
            calls_at_image_encode.append(list(engine.calls))
            return base_encode_all(sources, cancel)
        vision.encode_all = encode_all
        svc = Service(engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vision)
        svc.free_vram_mib = lambda: None
        _ids, _t, _m = svc.prepare([{"role": "user", "content": [
            {"type": "text", "text": "what happens"},
            {"type": "image", "source": "pic.png"},
            {"type": "video", "source": "clip.mp4"}]}], None, {}, max_new=8)
        self.assertTrue(calls_at_image_encode and calls_at_image_encode[0],
                        "the mixed turn encoded its pictures before borrowing any VRAM")
        self.assertEqual(vision.images, ["pic.png"])
        self.assertEqual(vision.encoded_videos, ["clip.mp4"])


class VideoFrontend(unittest.TestCase):
    def setUp(self):
        self.template = ChatTemplate(ROOT / "serve/chat_template.jinja")

    def test_openai_video_url_becomes_a_video_part(self):
        messages, _tools, _kwargs = openai_to_messages({"messages": [
            {"role": "user", "content": [{"type": "text", "text": "look"},
                                         {"type": "video_url", "video_url": {"url": "clip.mp4"}}]}]})
        self.assertEqual(messages[0]["content"][1], {"type": "video", "source": "clip.mp4"})
        self.assertEqual(videos_of(messages), ["clip.mp4"])
        self.assertEqual(media_of(messages), [("video", "clip.mp4")])

    def test_media_order_follows_the_messages(self):
        messages, _tools, _kwargs = openai_to_messages({"messages": [
            {"role": "user", "content": [{"type": "video_url", "video_url": "a.mp4"},
                                         {"type": "image_url", "image_url": "b.png"},
                                         {"type": "video_url", "video_url": "c.mp4"}]}]})
        self.assertEqual(media_of(messages), [("video", "a.mp4"), ("image", "b.png"), ("video", "c.mp4")])

    def test_a_video_only_assistant_turn_is_kept(self):
        messages, tools, kwargs = openai_to_messages({"messages": [
            {"role": "user", "content": "describe it"},
            {"role": "assistant", "content": [{"type": "video_url", "video_url": "clip.mp4"}]},
            {"role": "user", "content": "thanks"},
        ]})
        prompt = self.template.render(messages, tools=tools, **kwargs)
        self.assertIn("<|vision_start|><|video_pad|><|vision_end|>", prompt)


#: A stand-in reader answering a PLAN with the line own_reader.cpp prints:
#: "PLANOK <nf_padded> <grid_t> <grid_h> <grid_w> <frame_seqlen> <src_fps> <sample_fps> <ts,ts>".  The geometry is
#: plan_fixture.txt's vid_640x360 (grid 22x40) except frame_seqlen, which is 22 * 40 / 16 - what a tower with
#: merge 4 reports.  A server that recomputed grid_h * grid_w // 4 would answer 220, so the two are told apart.
PLAN_READER = """
import sys
print("READY 2560 own vid", flush=True)
for line in sys.stdin:
    if line.startswith("PLAN "):
        print("PLANOK 4 2 22 40 55 25.000000 2.000000 0.18,0.9", flush=True)
"""


class TheReaderPlanLine(unittest.TestCase):
    """plan_video takes the reader's numbers.  It must not recompute frame_seqlen from the grid: that expression is
    (grid_h * grid_w) / merge^2 with merge assumed to be 2, and merge is the tower's, not this file's to guess."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        script = self.dir / "plan_reader.py"
        script.write_text(PLAN_READER, encoding="utf-8")

        def plain(what, args, **kw):                 # the real process, without the lifeline's anchor and watcher
            kw.pop("role", None)
            return subprocess.Popen(args, **kw)

        v = Vision.__new__(Vision)
        v.spawn = ([sys.executable, "-u", str(script)], None, None)
        v.dir, v.cache, v.lock = self.dir, {}, threading.Lock()
        v.stopped, v.proc = True, None
        with mock.patch("serve.server.popen", plain):
            v._start_reader()
        self.addCleanup(self.stop_reader, v)
        self.vision = v

    @staticmethod
    def stop_reader(v):
        if v.proc is not None:
            if v.proc.poll() is None:
                v.proc.kill()
            v.proc.wait(timeout=10)

    def test_every_field_is_the_readers_own(self):
        plan = self.vision.plan_video(b"a video")
        self.assertEqual(plan["nf_padded"], 4)
        self.assertEqual(plan["grid_t"], 2)
        self.assertEqual(plan["grid_h"], 22)
        self.assertEqual(plan["grid_w"], 40)
        self.assertEqual(plan["frame_seqlen"], 55, "the reader's frame_seqlen, not grid_h * grid_w // 4 (220)")
        self.assertEqual(plan["src_fps"], 25.0)
        self.assertEqual(plan["sample_fps"], 2.0)
        self.assertEqual(plan["n_groups"], 2)
        self.assertEqual(plan["timestamps"], [0.18, 0.9])


if __name__ == "__main__":
    unittest.main()
