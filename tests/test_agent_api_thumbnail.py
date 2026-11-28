"""The Thumbnail dialog over the Agent API: settings, pictures, jobs and the stitch's intro, with real ffmpeg."""

import asyncio
import base64
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

pkg_name = ROOT.name
errors = importlib.import_module(f"{pkg_name}.agent_api.errors")
jobs_models = importlib.import_module(f"{pkg_name}.agent_api.jobs.models")
service = importlib.import_module(f"{pkg_name}.agent_api.thumbnail")
jobs = importlib.import_module(f"{pkg_name}.agent_api.orchestrator.thumbnail_orchestrator")
video_orch = importlib.import_module(f"{pkg_name}.agent_api.orchestrator.video_orchestrator")
comfy = importlib.import_module(f"{pkg_name}.agent_api.orchestrator.comfy_client")
mutations = importlib.import_module(f"{pkg_name}.agent_api.mutations")
state = importlib.import_module(f"{pkg_name}.builder.thumbnail_state")

PROJECT = "ThumbProject"
FFMPEG = shutil.which("ffmpeg")


def _ffmpeg(*args):
    subprocess.run([FFMPEG, "-y", *args], check=True, capture_output=True)


def _frames(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                          "stream=nb_read_packets", "-of", "csv=p=0", path], check=True, capture_output=True, text=True).stdout
    return int(out.strip().strip(","))


@unittest.skipUnless(FFMPEG and shutil.which("ffprobe"), "ffmpeg and ffprobe are needed")
class ThumbnailApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.media = tempfile.mkdtemp(prefix="vrgdg_thumb_media_")
        cls.clip = os.path.join(cls.media, "clip.mp4")
        _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", cls.clip)
        cls.intro = os.path.join(cls.media, "intro.mp4")
        _ffmpeg("-f", "lavfi", "-i", "color=c=red:s=160x90:r=24:d=0.5", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", cls.intro)
        cls.picture = os.path.join(cls.media, "mine.png")
        Image.new("RGB", (320, 180), (10, 200, 30)).save(cls.picture)
        cls.song = os.path.join(cls.media, "song.wav")
        with wave.open(cls.song, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(48000)
            handle.writeframes(b"\x00\x00" * 48000 * 4)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.media, ignore_errors=True)

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="vrgdg_thumb_api_")
        self.folder = os.path.join(self.root, PROJECT)
        videos = os.path.join(self.folder, "rendered_scene_videos")
        os.makedirs(videos)
        segments = []
        for number in (1, 2):
            clip = os.path.join(videos, f"video_{number:04d}-audio.mp4")
            shutil.copyfile(self.clip, clip)
            segments.append({"id": f"seg_{number}", "start": number - 1, "end": number, "video_path": clip})
        segments.append({"id": "seg_3", "start": 2, "end": 3, "approved_image_path": self.picture})
        self.write({"project_name": PROJECT, "audio_path": self.song, "video_engine": "minimax_h3",
                    "minimax_h3_settings": {"audio_mode": "input_audio"}, "revision": 1, "segments": segments})
        self.orig_env = os.environ.get("VRGDG_PROJECT_ROOTS")
        os.environ["VRGDG_PROJECT_ROOTS"] = self.root
        self.orig_client = comfy.get_comfy_client()
        self.client = comfy.FakeComfyClient()
        comfy.set_comfy_client(self.client)

    def tearDown(self):
        comfy.set_comfy_client(self.orig_client)
        if self.orig_env is None:
            os.environ.pop("VRGDG_PROJECT_ROOTS", None)
        else:
            os.environ["VRGDG_PROJECT_ROOTS"] = self.orig_env
        shutil.rmtree(self.root, ignore_errors=True)

    def write(self, session):
        with open(os.path.join(self.folder, "vrgdg_builder_session.json"), "w", encoding="utf-8") as handle:
            json.dump(session, handle)

    def saved(self):
        with open(os.path.join(self.folder, "vrgdg_builder_session.json"), encoding="utf-8") as handle:
            return json.load(handle)

    def run_job(self, handler, params):
        job = jobs_models.Job(id="job_thumb", type="thumbnail", project_id=PROJECT, params=params)
        return asyncio.run(handler(job, MagicMock()))

    # -- settings ---------------------------------------------------------------------------------------------------

    def test_a_new_project_reads_as_the_defaults_with_every_engine(self):
        view = service.get_thumbnail(PROJECT)
        self.assertFalse(view["thumbnail"]["enabled"])
        self.assertEqual([engine["id"] for engine in view["engines"]], list(state.ENGINE_KINDS))
        self.assertEqual(view["files"], [])

    def test_settings_are_saved_and_bad_ones_are_refused(self):
        result = service.patch_thumbnail(PROJECT, {"title": "My Song", "engine": "overlay", "overlay": {"color": "cyan"}})
        self.assertEqual(self.saved()["thumbnail_intro"], result["thumbnail"])
        self.assertEqual(result["thumbnail"]["overlay"], {"color": "cyan", "position": "auto", "strength": 60})
        for bad in ({"nope": 1}, {"engine": "x"}, {"enabled": "yes"}, {"overlay": {"color": "pink"}},
                    {"overlay": {"strength": 101}}, {"image_path": self.picture}, {"video_intro_path": self.picture},
                    {"title": "x" * 121}):
            with self.assertRaises(errors.ValidationError, msg=str(bad)):
                service.patch_thumbnail(PROJECT, bad)

    def test_choosing_an_intro_video_switches_it_on_and_clearing_it_off(self):
        on = service.patch_thumbnail(PROJECT, {"video_intro_path": self.intro})["thumbnail"]
        self.assertTrue(on["video_intro_enabled"])
        off = service.patch_thumbnail(PROJECT, {"video_intro_path": ""})["thumbnail"]
        self.assertFalse(off["video_intro_enabled"])

    def test_a_stale_revision_is_refused(self):
        with self.assertRaises(errors.RevisionConflictError):
            service.patch_thumbnail(PROJECT, {"title": "x"}, if_match_revision=99)

    def test_the_settings_route_checks_thumbnail_intro_the_same_way(self):
        mutations.patch_project_settings(PROJECT, {"thumbnail_intro": {"title": "Hi"}})
        self.assertEqual(self.saved()["thumbnail_intro"]["title"], "Hi")
        self.assertEqual(self.saved()["thumbnail_intro"]["engine"], "nano_banana")
        with self.assertRaises(errors.ValidationError):
            mutations.patch_project_settings(PROJECT, {"thumbnail_intro": {"engine": "x"}})

    # -- pictures ---------------------------------------------------------------------------------------------------

    def test_your_own_picture_is_copied_in_selected_and_switched_on(self):
        result = service.set_thumbnail_picture(PROJECT, {"source_path": self.picture})["thumbnail"]
        self.assertTrue(result["enabled"])
        self.assertEqual(os.path.dirname(result["image_path"]), os.path.join(self.folder, "thumbnail"))
        self.assertEqual(result["history"][-1]["engine"], "own")
        with open(self.picture, "rb") as handle:
            data = "data:image/png;base64," + base64.b64encode(handle.read()).decode()
        second = service.set_thumbnail_picture(PROJECT, {"image_data": data})["thumbnail"]
        self.assertNotEqual(second["image_path"], result["image_path"])
        for bad in ({}, {"source_path": self.picture, "image_data": data}, {"image_data": "not base64!"}):
            with self.assertRaises(errors.ValidationError):
                service.set_thumbnail_picture(PROJECT, bad)

    def test_a_frame_comes_from_the_scene_video_or_else_its_image(self):
        by_scene = service.take_thumbnail_frame(PROJECT, {"scene_id": "2", "seconds": 0.5})["thumbnail"]
        self.assertEqual((by_scene["source_kind"], by_scene["scene_id"], by_scene["source_frame"]), ("frame", "seg_2", 36))
        self.assertTrue(os.path.isfile(by_scene["source_path"]))
        by_time = service.take_thumbnail_frame(PROJECT, {"time": 2.5})["thumbnail"]
        self.assertEqual((by_time["source_kind"], by_time["source_path"]), ("image", self.picture))
        with self.assertRaises(errors.SceneNotFoundError):
            service.take_thumbnail_frame(PROJECT, {"scene_id": "9"})
        with self.assertRaises(errors.ValidationError):
            service.take_thumbnail_frame(PROJECT, {"scene_id": "1", "time": 1})

    # -- jobs -------------------------------------------------------------------------------------------------------

    def test_the_overlay_engine_makes_and_selects_a_picture(self):
        with self.assertRaises(errors.ValidationError):
            jobs.check_generate_request(PROJECT, {"engine": "overlay"})  # no frame yet
        service.take_thumbnail_frame(PROJECT, {"scene_id": "1"})
        result = self.run_job(jobs.run_thumbnail_generate_job, {"engine": "overlay", "title": "Run"})
        intro = self.saved()["thumbnail_intro"]
        self.assertEqual(intro["image_path"], result["image_path"])
        self.assertEqual((intro["engine"], intro["title"], intro["enabled"]), ("overlay", "Run", False))
        self.assertEqual(intro["history"][-1]["engine"], "overlay")
        with self.assertRaises(errors.ValidationError):
            jobs.check_prompt_request(PROJECT, {"engine": "overlay"})

    def test_a_workflow_engine_queues_its_graph_and_keeps_the_picture(self):
        service.take_thumbnail_frame(PROJECT, {"scene_id": "1"})
        with self.assertRaises(errors.ValidationError):
            jobs.check_generate_request(PROJECT, {"engine": "qwen_image_edit"})  # no prompt
        with self.assertRaises(errors.ValidationError):
            jobs.check_generate_request(PROJECT, {"engine": "nano_banana", "prompt": "x"})  # no key
        graph = MagicMock(return_value={"prompt": {"1": {}}})
        made = {"image_path": self.picture, "width": 320, "height": 180}
        with patch.object(jobs, "_build_qwen_image_edit_api_prompt", graph), \
                patch.object(jobs, "_save_thumbnail_image", return_value=made):
            result = self.run_job(jobs.run_thumbnail_generate_job,
                                  {"engine": "qwen_image_edit", "prompt": "Make it pop.", "title": "Run"})
        self.assertEqual(result["image_path"], self.picture)
        sent = graph.call_args[0][0]
        self.assertIn('"Run"', sent["prompt"])
        self.assertEqual(self.client.submitted_prompts[0]["prompt"], {"1": {}})
        self.assertEqual(self.saved()["thumbnail_intro"]["prompt"], sent["prompt"])

    def test_a_browser_engine_asks_only_its_own_site(self):
        service.take_thumbnail_frame(PROJECT, {"scene_id": "1"})
        graph = MagicMock(return_value={"prompt": {"1": {}}})
        with patch.object(jobs, "_build_browser_image_prompt", graph), \
                patch.object(jobs, "_save_thumbnail_image", return_value={"image_path": self.picture}):
            self.run_job(jobs.run_thumbnail_generate_job, {"engine": "browser_meta", "prompt": "x", "timeout_seconds": 300})
        sent = graph.call_args[0][0]
        self.assertEqual((sent["provider"], sent["reuse_open_project"]), ("meta_ai", False))
        self.assertIn(sent["timeout_seconds"], (300, 301))

    def test_the_llm_prompt_is_saved_with_the_title_in_it(self):
        service.take_thumbnail_frame(PROJECT, {"scene_id": "1"})
        with patch.object(jobs, "prepare_llm_payload", side_effect=lambda payload: payload), \
                patch.object(jobs, "_generate_thumbnail_prompt", return_value={"prompt": "Brighten it."}) as writer:
            result = self.run_job(jobs.run_thumbnail_prompt_job, {"engine": "nano_banana", "title": "Run"})
        self.assertIn('"Run"', result["prompt"])
        self.assertEqual(self.saved()["thumbnail_intro"]["prompt"], result["prompt"])
        self.assertFalse(writer.call_args[0][0]["unload_after"])

    # -- stitch -----------------------------------------------------------------------------------------------------

    def stitch(self, **params):
        return self.run_job(video_orch.run_video_stitch_job, {"scene_ids": None, **params})

    def switch_both_on(self):
        service.set_thumbnail_picture(PROJECT, {"source_path": self.picture})
        service.patch_thumbnail(PROJECT, {"video_intro_path": self.intro})

    def two_scenes(self):
        session = self.saved()
        session["segments"] = session["segments"][:2]
        self.write(session)

    def test_a_full_stitch_starts_with_the_thumbnail_then_the_intro(self):
        self.two_scenes()
        plain = _frames(self.stitch()["final_video_path"])
        self.switch_both_on()
        result = self.stitch()
        self.assertEqual(result["video_intro"]["intro_frames"], 12)
        self.assertEqual(result["thumbnail_intro"]["intro_frames"], 1)
        self.assertNotIn("warnings", result)
        self.assertEqual(_frames(result["final_video_path"]), plain + 13)

    def test_a_preview_of_some_scenes_and_intro_false_leave_the_video_plain(self):
        self.two_scenes()
        self.switch_both_on()
        for params in ({"scene_ids": ["1", "2"]}, {"intro": False}):
            result = self.stitch(**params)
            self.assertNotIn("thumbnail_intro", result, params)
            self.assertEqual(_frames(result["final_video_path"]), 48, params)
        with self.assertRaises(errors.ValidationError):
            video_orch.validate_stitch_request(PROJECT, {"intro": "no"})

    def test_a_missing_intro_video_is_a_warning_and_keeps_the_stitch(self):
        self.two_scenes()
        moved = os.path.join(self.root, "gone.mp4")
        shutil.copyfile(self.intro, moved)
        service.patch_thumbnail(PROJECT, {"video_intro_path": moved})
        os.remove(moved)
        result = self.stitch()
        self.assertIn("could not be added", result["warnings"][0])
        self.assertTrue(os.path.isfile(result["final_video_path"]))


@unittest.skipUnless(shutil.which("node"), "node is needed")
class ThumbnailStateTwinTests(unittest.TestCase):
    """``builder/thumbnail_state.py`` answers like ``web/music_video_builder/thumbnail_state.mjs``."""

    SCRIPT = """
const vm = require('node:vm');
const { readBuilderModule } = require('./builder_source.cjs');
const c = vm.createContext({});
vm.runInContext(readBuilderModule('thumbnail_state.mjs'), c);
const input = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify({
  intros: input.intros.map((value) => c.normalizeThumbnailIntro(value)),
  prompts: input.prompts.map((args) => c.ensureThumbnailTitle(...args)),
}));
"""

    def test_the_saved_shape_and_the_title_sentence_match_the_dialog(self):
        history = [{"path": f" p{number}.png ", "engine": "browser_ai", "prompt": "q"} for number in range(14)]
        intros = [
            None, {}, "x",
            {"enabled": True, "engine": "browser_ai", "browser_ai": {"provider": "gpt_image"}, "history": history},
            {"engine": "unknown", "source_path": " a.png ", "source_frame": 3.7, "source_seconds": -1,
             "overlay": {"color": "red", "strength": "250"}, "api_image": {"model": " m "}},
            {"overlay": {"strength": ""}, "source_kind": "frame", "enabled": "true", "title": "t" * 200},
        ]
        prompts = [
            ["Make it bright.", "My Song", "edit", ""],
            ['Add "my   song" on top.', "My Song", "edit", ""],
            ["Warm colors.", 'The "Big" One', "qwen_edit", "graffiti, drips. "],
            ["Warm colors.", "Hi", "qwen_edit", ""],
            ["", "Hi", "edit", ""],
            ["Keep it.", "", "edit", ""],
            ["Say ‘A+B (live)’ here", "a+b (LIVE)", "edit", ""],
        ]
        out = subprocess.run(
            ["node", "-e", self.SCRIPT], input=json.dumps({"intros": intros, "prompts": prompts}), cwd=str(ROOT / "tests"),
            check=True, capture_output=True, text=True, encoding="utf-8",
        ).stdout
        expected = json.loads(out)
        self.assertEqual([state.normalize_thumbnail_intro(value) for value in intros], expected["intros"])
        self.assertEqual([state.ensure_title(*args) for args in prompts], expected["prompts"])


if __name__ == "__main__":
    unittest.main()
