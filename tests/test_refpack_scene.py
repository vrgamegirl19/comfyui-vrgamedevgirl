import copy
import importlib
import importlib.util
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = ROOT.parents[1]
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))
TEMPLATES = ROOT / "Workflows" / "UsedForUIDoNotTouch"
CASES = json.loads((ROOT / "tests" / "refpack_scene_cases.json").read_text(encoding="utf-8"))

for _name, _path in (("vrgdg_packscene_test", ROOT), ("vrgdg_packscene_test.runner", ROOT / "runner"),
                     ("vrgdg_packscene_test.minimax", ROOT / "minimax")):
    _package = importlib.util.module_from_spec(importlib.util.spec_from_loader(_name, loader=None, is_package=True))
    _package.__path__ = [str(_path)]
    sys.modules[_name] = _package

scene = importlib.import_module("vrgdg_packscene_test.minimax.refmod_scene")
runner = importlib.import_module("vrgdg_packscene_test.runner.minimax_refmod")


def labelled_for(case):
    items = scene.compose_items(case["subjects"], [], case["location"], case["subjects"],
                                part_choices=case["part_choices"])
    return scene.assign_labels(items, include_audio=case["include_audio"], scene_audio=case["scene_audio"])


class PackSceneTests(unittest.TestCase):
    def test_shared_cases(self):
        for case in CASES:
            with self.subTest(case["name"]):
                labelled = labelled_for(case)
                actual = [{
                    "card_id": i["card_id"], "category": i["category"], "label": i["label"], "mod_name": i["mod_name"],
                    **({"labels": i["labels"]} if "labels" in i else {}), "wears": i["wears"],
                } for i in labelled]
                self.assertEqual(actual, case["expected"])
                items = [i for i in labelled if i["mod_name"]]
                self.assertEqual(scene.total_tokens(items), case["expected_tokens"])
                written = scene.attach_refmod_labels(case["prompt"], items)
                self.assertEqual(written, case["expected_prompt"])
                self.assertEqual(scene.attach_refmod_labels(written, items), written)

    def test_a_scene_reads_its_own_part_choice(self):
        session = {"flux_reference_builder": {
            "subjects": [CASES[0]["subjects"][0]], "locations": [], "subject_scene_map": {"a": ["s1"]},
        }}
        items = scene.refmod_items_for_scene(session, {"id": "a", "scene_pack_parts": {"s1": ["suit"]}}, 0)
        self.assertEqual([i["card_id"] for i in items], ["s1#suit"])
        self.assertEqual([i["card_id"] for i in scene.refmod_items_for_scene(session, {"id": "a"}, 0)],
                         ["s1", "s1#coat"])

    def test_the_prompt_writer_gets_refmods_in_the_refmod_pipeline_only(self):
        session = {"minimax_h3_settings": {"pipeline": "refmod"}, "flux_reference_builder": {
            "subjects": [CASES[0]["subjects"][0]], "locations": [CASES[0]["location"]],
            "subject_scene_map": {"a": ["s1"]}, "scene_map": {"a": "l1"},
        }}
        segment = {"id": "a", "scene_pack_parts": {"s1": ["face", "coat", "voice"]}}
        given = scene.prompt_reference_items(session, segment, "reference_to_video", 0)
        self.assertEqual([(i["kind"], i["name"]) for i in given["items"]],
                         [("subject", "Gabriel"), ("subject", "Gabriel's Warm coat"), ("location", "Stoop")])
        self.assertEqual(given["items"][1]["image"]["path"], "refmod://packs/character/Gabriel#coat")
        self.assertEqual(given["refmod_items"][-1]["label"], "<Audio 2>")
        built_in = scene.prompt_reference_items(session, segment, "reference_to_video", 0, "built_in_audio")
        self.assertEqual(built_in["refmod_items"][-1]["label"], "<Audio 1>")
        session["minimax_h3_settings"]["pipeline"] = "standard"
        self.assertEqual(scene.prompt_reference_items(session, segment, "reference_to_video", 0)["refmod_items"], [])

    @unittest.skipUnless(shutil.which("node"), "Node is not installed")
    def test_cast_repair_matches_the_browser(self):
        people = [{"label": "<Subject 1>", "name": "Darrel"}, {"label": "<Subject 3>", "name": "The man"}]
        garments = [{"label": "<Subject 2>", "name": "Warm Clothing"}]
        shots = [
            'Darrel (Darrel) turns while Darrel sings "Darrel is here". Warm Clothing remains still beside him. The man waits.',
            "<Subject 1> walks. <Subject 2> hovers nearby. Darrel stops, wearing Warm Clothing and Warm Clothing again.",
            "The man looks at Darrell.",
        ]
        script = ('import { enforceCastLabels } from "./web/music_video_builder/refmod_labels.mjs";'
                  f"const [shots, people, garments] = {json.dumps([shots, people, garments])};"
                  "console.log(JSON.stringify(shots.map((s) => enforceCastLabels(s, people, garments))));")
        result = subprocess.run(["node", "--input-type=module", "-e", script], cwd=str(ROOT), capture_output=True,
                                text=True, encoding="utf-8", timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([scene.enforce_cast_labels(shot, people, garments) for shot in shots],
                         json.loads(result.stdout))

    @unittest.skipUnless(shutil.which("node"), "Node is not installed")
    def test_the_browser_twin(self):
        result = subprocess.run(["node", "--test", str(ROOT / "tests" / "refpack_scene_cases.mjs")],
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


PACK = {
    "name": "packs/character/Gabriel", "parts": [
        {"id": "face", "role": "identity", "kind": "image", "count": 1, "tokens": 576, "default": True, "members": [0]},
        {"id": "coat", "role": "outfit", "kind": "image", "count": 2, "tokens": 832, "default": True, "members": [1, 2]},
        {"id": "voice", "role": "voice", "kind": "audio", "count": 1, "tokens": 756, "default": False, "members": [3]},
    ],
}
STOOP = {"name": "background/stoop", "kind": "image", "tokens": 576}


class TalkAndDanceTests(unittest.TestCase):
    def items(self):
        def item(card, name, category, label, **extra):
            return {"card_id": card, "name": name, "category": category, "label": label, "strength": 1.0,
                    "wears": "" if card == "c1" else "c1", **extra}
        return [item("c1", "Gabriel", "character", "<Picture 1>"),
                item("c1#a", "Mustard", "clothing", "<Picture 2>"),
                item("c1#b", "Teal", "clothing", "<Picture 3>"),
                item("c1#dance", "Dance", "motion", "<Video 1>", frames=107, pose=True)]

    def test_a_second_outfit_the_writer_missed_is_a_change_not_a_second_layer(self):
        prompt = ("detailed_description:\n[Shot 1] <Subject 1> wearing <Subject 2> waves.\n\n[Shot 2] At 00:03.000, "
                  "<Subject 1> smiles and performs <Video 1>.\n\noverall_soundscape:\nRoom tone.")
        text = scene.attach_refmod_labels(prompt, self.items())
        change = "Later in the scene, <Picture 1> (Gabriel) wears <Picture 3> (Teal) instead."
        self.assertIn(f"performs <Video 1>. {change}\n\noverall_soundscape:", text)
        self.assertNotIn("wearing <Picture 3>", text)
        self.assertEqual(scene.attach_refmod_labels(text, self.items()), text)

    def test_a_scene_that_is_not_as_long_as_its_dance_is_mentioned(self):
        self.assertEqual(scene.motion_length_warnings(self.items(), 4.458), [])
        self.assertEqual(scene.motion_length_warnings(self.items(), 4.6), [])
        self.assertEqual(scene.motion_length_warnings(self.items(), 9.0), [
            "Dance: the movement clip is 4.46 s and the scene is 9.00 s. A movement is copied best when the scene is as "
            "long as its clip."])
        silent = [{**item, "strength": 0} for item in self.items()]
        self.assertEqual(scene.motion_length_warnings(silent, 9.0), [])

    def test_the_pose_mark_and_length_reach_the_scene(self):
        card = {"id": "c1", "name": "Gabriel", "source": "refmod", "reference_type": "character", "refmod": {
            "name": "packs/character/Gabriel", "kind": "pack", "pack": {"type": "character", "parts": [
                {"id": "face", "role": "identity", "kind": "image", "count": 1},
                {"id": "dance", "role": "motion", "kind": "video", "count": 1, "pose": True, "frames": 107}]}}}
        face, dance = scene.compose_items([card], [], None, [card])
        self.assertNotIn("pose", face)
        self.assertEqual((dance["category"], dance["pose"], dance["frames"]), ("motion", True, 107))


class PackRenderTests(unittest.TestCase):
    def apply(self, references, prompt="", **extra):
        graph = copy.deepcopy(json.loads((TEMPLATES / "minimax_audio_driven_builder_api.json").read_text(encoding="utf-8")))
        payload = {"pipeline": "refmod", "prompt": prompt, "refmod_references": references, **extra}
        with mock.patch.object(runner, "find_refmod", lambda name: STOOP if name == STOOP["name"] else None), \
                mock.patch.object(runner, "find_pack", lambda name: PACK if name == PACK["name"] else None):
            summary = runner.apply_refmod_pipeline(graph, payload)
        return graph, summary

    def node(self, graph, class_type):
        return [(key, node) for key, node in graph.items() if node["class_type"] == class_type]

    def scene_references(self):
        return [
            {"name": PACK["name"], "pack": True, "parts": ["face"], "strength": 1.0, "labels": ["<Picture 1>"]},
            {"name": PACK["name"], "pack": True, "parts": ["coat"], "strength": 0.8,
             "labels": ["<Picture 2>", "<Picture 3>"]},
            {"name": STOOP["name"], "strength": 1.0, "label": "<Picture 4>"},
            {"name": PACK["name"], "pack": True, "parts": ["voice"], "strength": 1.0, "labels": ["<Audio 2>"]},
        ]

    def test_a_pack_scene_loads_in_order_with_the_scene_audio_before_the_voice(self):
        graph, summary = self.apply(self.scene_references(), "<Picture 1> <Picture 2> <Picture 4> <Audio 2>")
        (loader_id, loader), = self.node(graph, "VRGDG_RefPackSceneLoader")
        self.assertEqual(self.node(graph, "MiniMaxH3RefModsLoader"), [])
        self.assertEqual(json.loads(loader["inputs"]["references"]), [
            {"name": PACK["name"], "members": [0], "strength": 1.0},
            {"name": PACK["name"], "members": [1, 2], "strength": 0.8},
            {"name": STOOP["name"], "members": None, "strength": 1.0},
            {"name": PACK["name"], "members": [3], "strength": 1.0},
        ])
        (extract_id, _), = self.node(graph, "MiniMaxH3RefModAudioExtract")
        (_, combine), = self.node(graph, "VRGDG_RefModCombine")
        self.assertEqual(combine["inputs"], {
            "mods_1": [loader_id, 0], "mods_2": [extract_id, 0], "mods_3": [loader_id, 1]})
        self.assertEqual(summary["labels"], ["<Picture 1>", "<Picture 2>", "<Picture 3>", "<Picture 4>", "<Audio 2>",
                                             "<Audio 1>"])
        self.assertEqual(summary["labels_missing_from_prompt"], [])
        self.assertEqual(summary["tokens"], 576 + 832 + 576 + 756)

    def test_a_missing_voice_label_is_reported(self):
        _graph, summary = self.apply(self.scene_references(), "<Picture 1> <Picture 2> <Picture 4>")
        self.assertEqual(summary["labels_missing_from_prompt"], ["<Audio 2>"])

    def test_a_bare_pack_name_sends_its_default_parts(self):
        graph, summary = self.apply([{"name": PACK["name"]}])
        (_, loader), = self.node(graph, "VRGDG_RefPackSceneLoader")
        self.assertEqual([row["members"] for row in json.loads(loader["inputs"]["references"])], [[0], [1, 2]])
        self.assertEqual([row["parts"] for row in summary["references"]], [["face"], ["coat"]])
        (_, combine), = self.node(graph, "VRGDG_RefModCombine")
        self.assertEqual(len(combine["inputs"]), 2)

    def test_plain_refmods_build_the_graph_they_always_have(self):
        graph, summary = self.apply([{"name": STOOP["name"]}])
        self.assertEqual(self.node(graph, "VRGDG_RefPackSceneLoader"), [])
        self.assertEqual(len(self.node(graph, "MiniMaxH3RefModsLoader")), 1)
        self.assertEqual(summary["labels"], ["<Picture 1>", "<Audio 1>"])

    def test_prompt_labels_follow_a_pack_whose_pictures_moved(self):
        references = [{"name": PACK["name"], "pack": True, "parts": ["coat"], "labels": ["<Picture 3>", "<Picture 4>"]}]
        graph, summary = self.apply(references, "<Picture 3> and <Picture 4>", audio_mode="built_in_audio")
        self.assertEqual(summary["labels_relabelled"], {"<Picture 3>": "<Picture 1>", "<Picture 4>": "<Picture 2>"})

    def test_bad_pack_requests_say_why(self):
        for references, message in (
            ([{"name": PACK["name"], "pack": True, "parts": ["hat"]}], "no part named hat"),
            ([{"name": PACK["name"], "pack": True, "parts": []}], "no part switched on"),
            ([{"name": PACK["name"], "pack": True, "parts": ["face", "voice"]}], "cannot mix"),
            ([{"name": PACK["name"]}] * 5, "at most"),
        ):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.apply(references)


if __name__ == "__main__":
    unittest.main()
