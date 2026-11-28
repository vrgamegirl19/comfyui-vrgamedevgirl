"""RefPacks through the Agent API: list them, bind one to a card, choose a scene's parts and build a new one."""

import importlib
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

mutations = importlib.import_module(f"{ROOT.name}.agent_api.mutations")
errors = importlib.import_module(f"{ROOT.name}.agent_api.errors")
refpacks = importlib.import_module(f"{ROOT.name}.agent_api.refpacks")
refmods = importlib.import_module(f"{ROOT.name}.minimax.refmod_library")
library = importlib.import_module(f"{ROOT.name}.minimax.refpack_library")
from test_agent_api_references_llm import Base  # noqa: E402

NAME = "packs/character/Gabriel"


def _part(pid, role, kind="image", count=1, tokens=576, default=True, members=(0,)):
    return {"id": pid, "role": role, "label": pid.title(), "description": "", "default": default, "kind": kind,
            "count": count, "tokens": tokens, "members": list(members)}


PACK = {
    "name": NAME, "stem": "Gabriel", "title": "Gabriel", "pack_type": "character", "labelled": True,
    "description": "The singer.", "prompt_notes": "Keep the beanie on.", "features": ["face and body", "outfits", "voice"],
    "members": 4, "tokens": 1408, "all_tokens": 2164, "path": "x", "directory": "x",
    "parts": [
        _part("face", "identity"), _part("coat", "outfit", count=2, tokens=832, members=(1, 2)),
        _part("voice", "voice", kind="audio", tokens=756, default=False, members=(3,)),
    ],
}


class RefpackAgentTests(Base):
    def setUp(self):
        super().setUp()
        session = self.read_session()
        session["minimax_h3_settings"] = {"pipeline": "refmod", "video_mode": "reference_to_video", "audio_mode": "input_audio"}
        session["flux_reference_builder"] = {
            "use_subject_reference": True, "use_location_references": True, "subject_count": 1,
            "subjects": [], "locations": [], "subject_scene_map": {}, "scene_map": {},
        }
        self.write_session(session)
        for target, name, value in (
            (refmods, "find_refmod", lambda _name: None),
            (refmods, "list_refmods", lambda _folder="": []),
            (library, "find_pack", lambda name: dict(PACK) if name == NAME else None),
            (library, "list_packs", lambda pack_type="": [dict(PACK)] if pack_type in ("", "character") else []),
        ):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def bind(self, **refmod):
        card = mutations.upsert_reference_subject(
            "Song", "gabriel", {"name": "Gabriel", "source": "refmod", "refmod": {"name": NAME, **refmod}})["subject"]
        session = self.read_session()
        session["flux_reference_builder"]["subject_scene_map"] = {"seg_0": "gabriel"}
        self.write_session(session)
        return card

    def test_listing_gives_each_pack_a_prompt_guide(self):
        result = refpacks.describe_refpacks()
        (pack,) = result["refpacks"]
        self.assertNotIn("path", pack)
        self.assertIn("Gabriel is a character RefPack.", pack["prompt_guide"])
        self.assertIn("Keep the beanie on.", pack["prompt_guide"])
        self.assertEqual(result["roles"]["voice"], ["audio"])
        self.assertEqual(refpacks.describe_refpacks("location")["refpacks"], [])
        with self.assertRaises(errors.ValidationError):
            refpacks.describe_refpacks(name="packs/character/Nobody")
        with self.assertRaises(errors.ValidationError):
            refpacks.describe_refpacks(pack_type="planet")

    def test_a_bound_card_looks_like_the_builder_saved_it(self):
        card = self.bind(strength=0.8)
        self.assertEqual((card["source"], card["reference_type"]), ("refmod", "character"))
        refmod = card["refmod"]
        self.assertEqual((refmod["kind"], refmod["folder"], refmod["type"], refmod["tokens"], refmod["strength"]),
                         ("pack", "packs", "character", 1408, 0.8))
        self.assertEqual([p["id"] for p in refmod["pack"]["parts"]], ["face", "coat", "voice"])
        self.assertNotIn("members", refmod["pack"]["parts"][0])
        self.assertNotIn("on", refmod["pack"])
        card = self.bind(parts=["voice", "face"])
        self.assertEqual(card["refmod"]["pack"]["on"], ["face", "voice"])
        self.assertEqual((card["refmod"]["tokens"], card["refmod"]["strength"]), (1332, 0.8))
        self.assertEqual(self.bind()["refmod"]["pack"]["on"], ["face", "voice"])
        with self.assertRaises(errors.ValidationError):
            self.bind(parts=["hat"])

    def test_the_scene_view_lists_parts_labels_and_how_to_prompt(self):
        self.bind()
        view = mutations.get_scene_minimax_references("Song", "1")
        self.assertEqual([(i["card_id"], i["label"], i.get("labels")) for i in view["items"]], [
            ("gabriel", "<Picture 1>", ["<Picture 1>"]),
            ("gabriel#coat", "<Picture 2>", ["<Picture 2>", "<Picture 3>"]),
            ("", "<Audio 1>", None),
        ])
        self.assertEqual(view["items"][0]["source"]["type"], "refpack")
        (pack,) = view["refpacks"]
        self.assertEqual((pack["card_id"], pack["parts_on"], pack["found"]), ("gabriel", ["face", "coat"], True))
        self.assertIn("<Picture 2> and <Picture 3>", pack["prompt_guide"])
        self.assertEqual(view["warnings"], [])

    def test_a_scene_chooses_its_parts_and_hands_them_back(self):
        self.bind()
        view = mutations.set_scene_minimax_references("Song", "1", pack_parts={"gabriel": ["voice", "face"]})
        self.assertEqual(view["labels"], ["<Picture 1>", "<Audio 2>", "<Audio 1>"])
        self.assertEqual(self.read_session()["segments"][0]["scene_pack_parts"], {"gabriel": ["face", "voice"]})
        view = mutations.set_scene_minimax_references("Song", "1", pack_parts={"gabriel": []})
        self.assertEqual(view["refpacks"][0]["parts_on"], [])
        self.assertEqual(view["labels"], ["<Audio 1>"])
        view = mutations.set_scene_minimax_references("Song", "1", pack_parts={"gabriel": None})
        self.assertNotIn("scene_pack_parts", self.read_session()["segments"][0])
        self.assertEqual(view["refpacks"][0]["parts_on"], ["face", "coat"])
        for bad in ({"nobody": ["face"]}, {"gabriel": ["hat"]}, {}, {"gabriel": "face"}):
            with self.subTest(bad), self.assertRaises(errors.ValidationError):
                mutations.set_scene_minimax_references("Song", "1", pack_parts=bad)
        with self.assertRaises(errors.NotSupportedForModeError):
            mutations.set_scene_minimax_references("Song", "1", keys=["subject:gabriel"])

    def test_a_standard_project_has_no_pack_parts(self):
        self.bind()
        session = self.read_session()
        session["minimax_h3_settings"]["pipeline"] = "standard"
        self.write_session(session)
        with self.assertRaises(errors.ValidationError):
            mutations.set_scene_minimax_references("Song", "1", pack_parts={"gabriel": ["face"]})

    def test_a_bad_create_request_stops_before_a_job(self):
        good = {"name": "A", "type": "character", "extra": 1, "overwrite": None,
                "parts": [{"role": "identity", "sources": [{"refmod": "identity/a"}]}]}
        self.assertEqual(sorted(refpacks.refpack_request(good)), ["name", "parts", "type"])
        for payload in ({}, {**good, "type": "thing"}, {**good, "parts": []}):
            with self.subTest(payload), self.assertRaises(errors.ValidationError):
                refpacks.refpack_request(payload)


if __name__ == "__main__":
    unittest.main()
