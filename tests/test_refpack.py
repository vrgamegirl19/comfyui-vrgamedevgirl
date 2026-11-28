import importlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = ROOT.parents[1]
SIBLING = ROOT.parent / "ComfyUI-MiniMaxH3Mod"
BEXPLAINS = ROOT.parent / "ComfyUI-RefPacks"
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))


def _package(name, path):
    package = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None, is_package=True))
    package.__path__ = [str(path)]
    sys.modules[name] = package


for _name, _path in (("vrgdg_pack_test", ROOT), ("vrgdg_pack_test.core", ROOT / "core"),
                     ("vrgdg_pack_test.minimax", ROOT / "minimax")):
    _package(_name, _path)

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

fmt = importlib.import_module("vrgdg_pack_test.minimax.refpack_format")
build = importlib.import_module("vrgdg_pack_test.minimax.refpack_build")
library = importlib.import_module("vrgdg_pack_test.minimax.refpack_library")
picker = importlib.import_module("vrgdg_pack_test.minimax.refmod_picker")
refmod_library = importlib.import_module("vrgdg_pack_test.minimax.refmod_library")
pack_nodes = importlib.import_module("vrgdg_pack_test.minimax.refpack_nodes")
bexplains = importlib.import_module("vrgdg_pack_test.minimax.refpack_bexplains")


def meta(name, kind, shape, **extra):
    base = {"name": name, "kind": kind, "latent_t": shape[-1] if kind == "audio" else shape[2],
            "latent_h": 0 if kind == "audio" else shape[3], "latent_w": 0 if kind == "audio" else shape[4],
            "mode": "encode", "source": "image", "tags": [], "description": "", "concept_type": "generic",
            "_format_version": 4, "sample_rate": 32000}
    base.update(extra)
    return base


class PackTestCase(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name) / "refmods"
        self.root.mkdir()
        for target in (picker, library, refmod_library):
            patcher = mock.patch.object(target, "_refmod_dirs", lambda: [str(self.root)])
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.folder.cleanup)
        self.tensors = {}
        self.save("identity/hero", "image", (1, 24, 1, 4, 6), concept_type="identity")
        self.save("clothing_men/coat", "video", (1, 24, 3, 4, 6), source="stack", tags=["3 img, 0 vid"],
                  concept_type="clothing_men")
        self.save("pose_motion/dance", "video", (1, 24, 7, 4, 6), source="video", tags=["0 img, 1 vid"],
                  concept_type="pose_motion")
        self.save("voice/hero", "audio", (1, 32, 2, 10), source="audio", concept_type="singing")
        preview = self.root / "identity" / "hero.preview.png"
        preview.write_bytes(b"png-bytes")

    def save(self, name, kind, shape, **extra):
        path = self.root / (name + ".safetensors")
        path.parent.mkdir(parents=True, exist_ok=True)
        tensor = torch.randn(*shape, dtype=torch.float16)
        self.tensors[name] = tensor
        save_file({"latent": tensor}, str(path),
                  metadata={"refmod_meta": json.dumps(meta(name.split("/")[-1], kind, shape, **extra))})

    def request(self, **changes):
        payload = {
            "name": "Hero", "type": "character", "description": "The singer.",
            "parts": [
                {"role": "identity", "label": "Face", "sources": [{"refmod": "identity/hero"}]},
                {"role": "outfit", "label": "Coat", "sources": [{"refmod": "clothing_men/coat"}]},
                {"role": "voice", "label": "Voice", "default": False, "sources": [{"refmod": "voice/hero"}]},
            ],
        }
        payload.update(changes)
        return payload


class BuildTests(PackTestCase):
    def test_combines_refmods_without_encoding_and_splits_picture_stacks(self):
        entry = build.build_pack(self.request())
        self.assertEqual(entry["name"], "packs/character/Hero")
        self.assertEqual([(p["id"], p["kind"], p["count"], p["default"]) for p in entry["parts"]],
                         [("face", "image", 1, True), ("coat", "image", 3, True), ("voice", "audio", 1, False)])
        self.assertEqual(entry["tokens"], 6 + 3 * 6)
        self.assertEqual(entry["all_tokens"], 6 + 3 * 6 + 20)
        self.assertEqual(entry["features"], ["face and body", "outfits", "voice"])
        self.assertTrue(entry["has_preview"])
        with safe_open(entry["path"], framework="pt") as handle:
            self.assertTrue(torch.equal(handle.get_tensor("ref_0"), self.tensors["identity/hero"]))
            for index in range(3):
                self.assertTrue(torch.equal(handle.get_tensor(f"ref_{index + 1}"),
                                            self.tensors["clothing_men/coat"][:, :, index:index + 1]))
            self.assertTrue(torch.equal(handle.get_tensor("ref_4"), self.tensors["voice/hero"]))
            header = handle.metadata()
        bundle = json.loads(header["refmod_meta"])
        self.assertEqual((bundle["_format_version"], bundle["kind"]), (5, "bundle"))
        self.assertEqual([m["concept_type"] for m in bundle["members"]],
                         ["identity", "clothing_men", "clothing_men", "clothing_men", "singing"])
        self.assertNotIn(str(self.root), header["vrgdg_refpack"])

    def test_true_video_stays_one_video_member(self):
        entry = build.build_pack(self.request(name="Mover", type="motion", parts=[
            {"role": "motion", "label": "Dance", "sources": [{"refmod": "pose_motion/dance"}]}]))
        self.assertEqual([(p["kind"], p["count"], p["tokens"]) for p in entry["parts"]], [("video", 1, 7 * 6)])

    def test_packs_stay_out_of_the_refmod_library(self):
        build.build_pack(self.request())
        self.assertNotIn("packs/character/Hero", [item["name"] for item in refmod_library.list_refmods()])
        self.assertIsNone(refmod_library.find_refmod("packs/character/Hero"))
        self.assertEqual([item["name"] for item in library.list_packs()], ["packs/character/Hero"])
        self.assertEqual(library.list_packs("location"), [])

    def test_replacing_needs_overwrite_and_an_edit_can_reuse_its_own_parts(self):
        build.build_pack(self.request())
        with self.assertRaises(build.PackExistsError):
            build.build_pack(self.request())
        edited = build.build_pack(self.request(overwrite=True, parts=[
            {"id": "face", "role": "identity", "label": "Face",
             "sources": [{"pack": "packs/character/Hero", "part": "face"}]},
            {"id": "coat", "role": "outfit", "label": "Coat",
             "sources": [{"pack": "packs/character/Hero", "part": "coat"}]},
        ]))
        self.assertEqual([p["count"] for p in edited["parts"]], [1, 3])
        self.assertTrue(edited["has_preview"])

    def test_bad_requests_say_why(self):
        def parts(*items):
            return self.request(parts=list(items))

        face = {"role": "identity", "label": "Face", "sources": [{"refmod": "identity/hero"}]}
        cases = {
            "needs at least one 'identity'": parts({"role": "voice", "sources": [{"refmod": "voice/hero"}]}),
            "cannot hold audio": parts({"role": "identity", "sources": [{"refmod": "voice/hero"}]}),
            "mixes image, video": parts({"role": "identity", "sources": [
                {"refmod": "identity/hero"}, {"refmod": "pose_motion/dance"}]}),
            "cannot use audio files": parts(face, {"role": "outfit", "sources": [{"audio": "a.wav"}]}),
            "needs at least one source": parts(face, {"role": "outfit", "sources": []}),
            "Pack type must be": self.request(type="thing"),
            "Enter a name": self.request(name="  "),
        }
        for message, payload in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                build.build_pack(payload)
        with self.assertRaises(FileNotFoundError):
            build.build_pack(parts({"role": "identity", "sources": [{"refmod": "identity/nobody"}]}))
        self.assertEqual(library.list_packs(), [])

    def test_a_bundle_is_not_copied_whole(self):
        build.build_pack(self.request())
        with self.assertRaisesRegex(ValueError, "Copy one of its parts"):
            build.build_pack(self.request(name="Two", parts=[
                {"role": "identity", "sources": [{"refmod": "packs/character/Hero"}]}]))

    def test_new_media_goes_through_the_encoder(self):
        calls = []

        class Media:
            def encode(inner, source, role, label):
                calls.append((role, label, source))
                return [build.Member(meta(label, "image", (1, 24, 1, 4, 4)), torch.zeros(1, 24, 1, 4, 4))], None

        entry = build.build_pack(self.request(name="New", parts=[
            {"role": "identity", "label": "Face", "sources": [{"image": "a.png"}, {"image": "b.png"}]}]), media=Media())
        self.assertEqual([c[0] for c in calls], ["identity", "identity"])
        self.assertEqual((entry["parts"][0]["count"], entry["has_preview"]), (2, False))

    def test_a_motion_clip_saved_as_a_pose_stays_marked(self):
        class Media:
            def encode(inner, source, role, label):
                tensor = torch.zeros(1, 24, 7, 4, 4)
                return [build.Member(meta(label, "video", (1, 24, 7, 4, 4)), tensor, bool(source.get("pose")))], None

        mover = {"name": "Mover", "type": "motion",
                 "parts": [{"role": "motion", "label": "Dance", "sources": [{"video": "d.mp4", "pose": True}]}]}
        self.assertEqual(fmt.normalize_spec(mover)["parts"][0]["sources"], [{"video": "d.mp4", "pose": True}])
        entry = build.build_pack(mover, media=Media())
        self.assertTrue(entry["parts"][0]["pose"])
        self.assertEqual(entry["parts"][0]["frames"], 22, "a latent of 7 steps is 22 frames")
        self.assertIn(fmt.POSE_ADVICE, fmt.prompt_guide(entry))
        copied = build.build_pack({"name": "Copy", "type": "motion", "parts": [
            {"role": "motion", "sources": [{"pack": entry["name"], "part": "dance"}]}]})
        self.assertTrue(copied["parts"][0]["pose"], "a copied part is still a pose")
        plain = build.build_pack({"name": "Plain", "type": "motion", "parts": [
            {"role": "motion", "sources": [{"video": "d.mp4", "pose": "false"}]}]}, media=Media())
        self.assertNotIn("pose", plain["parts"][0])
        with self.assertRaisesRegex(ValueError, "only a motion part"):
            fmt.normalize_spec(self.request(parts=[
                {"role": "identity", "label": "Face", "sources": [{"video": "d.mp4", "pose": True}]}]))

    def test_a_voice_and_a_motion_start_off_unless_they_are_the_pack(self):
        mover = {"role": "motion", "sources": [{"refmod": "pose_motion/dance"}]}
        voice = {"role": "voice", "sources": [{"refmod": "voice/hero"}]}
        face = {"role": "identity", "sources": [{"refmod": "identity/hero"}]}
        character = fmt.normalize_spec({"name": "A", "type": "character", "parts": [face, mover, voice]})
        self.assertEqual([p["default"] for p in character["parts"]], [True, False, False])
        motion = fmt.normalize_spec({"name": "B", "type": "motion", "parts": [mover, dict(mover), voice]})
        self.assertEqual([p["default"] for p in motion["parts"]], [True, False, False])
        asked = fmt.normalize_spec({"name": "C", "type": "character", "parts": [face, {**mover, "default": True}]})
        self.assertEqual([p["default"] for p in asked["parts"]], [True, True])
        self.assertEqual([fmt.video_frames(t) for t in (1, 2, 7, 32, 37)], [1, 5, 22, 107, 124])

    def test_media_is_encoded_without_gradients(self):
        media = importlib.import_module("vrgdg_pack_test.minimax.refpack_media")
        seen = []
        with mock.patch.object(media.MediaEncoder, "_video", lambda *args: seen.append(torch.is_grad_enabled())):
            with torch.enable_grad():
                media.MediaEncoder().encode({"video": "d.mp4"}, "motion", "Dance")
        self.assertEqual(seen, [False], "the Studio's route runs outside the queue, where gradients are on")

    def test_only_the_first_outfit_is_on_unless_the_request_says(self):
        outfit = {"role": "outfit", "label": "Coat", "sources": [{"refmod": "clothing_men/coat"}]}
        spec = fmt.normalize_spec(self.request(parts=[
            {"role": "identity", "sources": [{"refmod": "identity/hero"}]}, outfit, dict(outfit),
            {**outfit, "default": True}]))
        self.assertEqual([p["default"] for p in spec["parts"]], [True, True, False, True])
        self.assertEqual([p["id"] for p in spec["parts"]], ["face-and-body", "coat", "coat-2", "coat-3"])


class LibraryTests(PackTestCase):
    def test_a_plain_bundle_is_listed_with_one_part_per_member(self):
        path = self.root / "mine" / "plain.safetensors"
        path.parent.mkdir()
        members = [meta("face", "image", (1, 24, 1, 4, 4), concept_type="identity"),
                   meta("speech", "audio", (1, 32, 2, 5), concept_type="voice")]
        save_file({"ref_0": torch.zeros(1, 24, 1, 4, 4), "ref_1": torch.zeros(1, 32, 2, 5)}, str(path),
                  metadata={"refmod_meta": json.dumps(
                      {"_format_version": 5, "kind": "bundle", "name": "plain", "members": members})})
        entry = library.find_pack("mine/plain")
        self.assertEqual((entry["labelled"], entry["pack_type"]), (False, "character"))
        self.assertEqual([(p["role"], p["kind"]) for p in entry["parts"]], [("identity", "image"), ("voice", "audio")])
        with self.assertRaisesRegex(ValueError, "not in the packs folder"):
            library.delete_pack("mine/plain")

    def test_a_pack_header_pointing_outside_the_bundle_is_refused(self):
        entry = build.build_pack(self.request())
        header = picker._read_safetensors_header(entry["path"])
        pack = json.loads(header["__metadata__"]["vrgdg_refpack"])
        pack["parts"][0]["members"] = [99]
        header["__metadata__"]["vrgdg_refpack"] = json.dumps(pack)
        self.assertIsNone(fmt.pack_entry("x", header))
        pack["parts"][0]["members"] = [0]
        pack["version"] = 99
        header["__metadata__"]["vrgdg_refpack"] = json.dumps(pack)
        self.assertIsNone(fmt.pack_entry("x", header))

    def test_names_cannot_leave_the_folders_and_delete_removes_the_preview(self):
        build.build_pack(self.request())
        for name in ("../x", "/etc/x", "C:/x", ""):
            self.assertIsNone(library.find_pack(name))
        library.delete_pack("packs/character/Hero")
        self.assertEqual(list((self.root / "packs").rglob("*.*")), [])

    def test_selected_parts_and_prompt_guide(self):
        entry = build.build_pack(self.request(prompt_notes="Keep the beard."))
        self.assertEqual([p["id"] for p in fmt.selected_parts(entry)], ["face", "coat"])
        self.assertEqual([p["id"] for p in fmt.selected_parts(entry, ["voice", "face"])], ["face", "voice"])
        with self.assertRaisesRegex(ValueError, "no part named hat"):
            fmt.selected_parts(entry, ["hat"])
        guide = fmt.prompt_guide(entry)
        self.assertIn('Hero is a character RefPack.', guide)
        self.assertIn('part id "voice", voice): 1 audio clip, off by default.', guide)
        self.assertIn("Author's notes: Keep the beard.", guide)
        labelled = fmt.prompt_guide(entry, {"face": ["<Picture 1>"], "coat": ["<Picture 2>", "<Picture 3>"]})
        self.assertIn("<Picture 2> and <Picture 3>", labelled)
        self.assertNotIn('"voice"', labelled)


@unittest.skipUnless(BEXPLAINS.is_dir(), "ComfyUI-RefPacks is not installed")
class BExplainsExchangeTests(PackTestCase):
    """A pack exported to BExplains loads with their own code, and imports back with the same latents."""

    def setUp(self):
        super().setUp()
        _package("bexplains_refpacks", BEXPLAINS)
        self.storage = importlib.import_module("bexplains_refpacks.storage")
        self.models = Path(self.folder.name) / "refpacks"
        patcher = mock.patch.object(bexplains, "bexplains_root", lambda: str(self.models))
        patcher.start()
        self.addCleanup(patcher.stop)

    class Vae:
        def decode(self, latent):
            frames = 1 if latent.shape[2] == 1 else ((latent.shape[2] - 2) // 5) * 17 + 5
            return torch.full((1, frames, latent.shape[3] * 16, latent.shape[4] * 16, 3), 0.25)

    def test_round_trip(self):
        build.build_pack(self.request(parts=self.request()["parts"] + [
            {"role": "motion", "label": "Dance", "sources": [{"refmod": "pose_motion/dance"}]}]))
        result = bexplains.export_bundle("packs/character/Hero", vae=self.Vae())
        self.assertEqual(result, {"file": "references/Hero.references.safetensors", "parts": 4})
        loaded = self.storage.load_references(str(self.models / result["file"]))
        self.assertEqual([(g["role"], g["name"], len(g["entries"])) for g in loaded["groups"]],
                         [("subject", "Face", 1), ("outfit", "Coat", 3), ("audio", "Voice", 1), ("motion", "Dance", 1)])
        self.assertEqual(loaded["groups"][3]["entries"][0]["frame_count"], 22)
        with self.assertRaisesRegex(ValueError, "already exists"):
            bexplains.export_bundle("packs/character/Hero", vae=self.Vae())

        (listed,) = bexplains.list_bexplains()
        self.assertEqual([(g["role"], g["kind"], g["count"]) for g in listed["groups"]],
                         [("identity", "image", 1), ("outfit", "image", 3), ("voice", "audio", 1), ("motion", "video", 1)])
        entry = build.build_pack({"name": "Back", "type": "character", "parts": [
            {"role": group["role"], "label": group["name"], "sources": [{"bexplains": listed["file"], "group": group["index"]}]}
            for group in listed["groups"]]})
        self.assertEqual([p["count"] for p in entry["parts"]], [1, 3, 1, 1])
        with safe_open(entry["path"], framework="pt") as handle:
            self.assertTrue(torch.equal(handle.get_tensor("ref_0"), self.tensors["identity/hero"].float()))
            self.assertTrue(torch.equal(handle.get_tensor("ref_5"), self.tensors["pose_motion/dance"].float()))

    def test_files_outside_the_folder_and_other_files_are_refused(self):
        for name in ("../x.safetensors", "C:/x.safetensors", ""):
            with self.assertRaises(ValueError):
                bexplains.bexplains_members(name)
        self.models.mkdir(parents=True)
        save_file({"latent": torch.zeros(1, 24, 1, 4, 4)}, str(self.models / "other.safetensors"))
        self.assertEqual(bexplains.list_bexplains(), [])
        with self.assertRaisesRegex(ValueError, "not a BExplains"):
            bexplains.bexplains_members("other.safetensors")


@unittest.skipUnless(SIBLING.is_dir(), "ComfyUI-MiniMaxH3Mod is not installed")
class RefModPackCompatibilityTests(PackTestCase):
    """The file has to open in the RefMod pack's own code, which the render uses."""

    @classmethod
    def setUpClass(cls):
        _package("vrgdg_sibling_test", SIBLING)
        cls.core = importlib.import_module("vrgdg_sibling_test.core")
        cls.bundle = importlib.import_module("vrgdg_sibling_test.bundle")

    def test_the_refmod_pack_loads_every_member_and_splits_audio_from_visual(self):
        entry = build.build_pack(self.request())
        stem = entry["path"][: -len(".safetensors")]
        loaded = self.bundle.load_bundle(stem)
        self.assertEqual([mod.kind for mod, _ in loaded], ["image", "image", "image", "image", "audio"])
        self.assertEqual(len(self.bundle.load_bundle(stem, "Visual")), 4)
        self.assertEqual(len(self.bundle.load_bundle(stem, "Audio")), 1)

    def test_the_scene_loader_returns_chosen_members_in_order(self):
        build.build_pack(self.request())
        rows = json.dumps([
            {"name": "packs/character/Hero", "members": [3, 0, 4], "strength": 0.5},
            {"name": "identity/hero", "members": None, "strength": 1.0},
            {"name": "pose_motion/dance", "strength": 0.0},
        ])
        with mock.patch.object(pack_nodes, "_mod_module", lambda: (self.core, self.bundle)):
            visual, audio, _report = pack_nodes.VRGDG_RefPackSceneLoader().load(rows)
            with self.assertRaisesRegex(ValueError, "has no member"):
                pack_nodes.VRGDG_RefPackSceneLoader().load(json.dumps(
                    [{"name": "packs/character/Hero", "members": [40]}]))
        self.assertTrue(torch.equal(visual[0][0].latent, self.tensors["clothing_men/coat"][:, :, 2:3]))
        self.assertTrue(torch.equal(visual[1][0].latent, self.tensors["identity/hero"]))
        self.assertEqual([strength for _, strength in visual], [0.5, 0.5, 1.0])
        self.assertEqual([mod.kind for mod, _ in audio], ["audio"])


if __name__ == "__main__":
    unittest.main()
