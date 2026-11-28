"""What the prompt writer is told about each reference, in Python and (through the shared cases) in the Builder."""

import importlib
import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _package(name, path):
    package = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None, is_package=True))
    package.__path__ = [str(path)]
    sys.modules[name] = package


for _name, _path in (("vrgdg_prompting_test", ROOT), ("vrgdg_prompting_test.minimax", ROOT / "minimax")):
    _package(_name, _path)

prompting = importlib.import_module("vrgdg_prompting_test.minimax.reference_prompting")
shots = importlib.import_module("vrgdg_prompting_test.minimax.shot_prompt")
CASES = json.loads((ROOT / "tests" / "reference_prompting_cases.json").read_text(encoding="utf-8"))


def _items(entries):
    """Scene items as the orchestrator passes them to ``reference_labels``."""
    return [{"kind": "location" if c == "background" else "subject", "label": n, "name": n, "refmod": {"category": c}}
            for n, c in entries]


class WriterRuleTests(unittest.TestCase):
    def test_shared_writer_rule_cases(self):
        for case in CASES:
            self.assertEqual(prompting.writer_blocks(case["items"], case["scene_audio"]), case["expected"], case["name"])

    def test_clothing_things_and_style_are_not_people(self):
        labels = shots.reference_labels(_items(
            [("Mara", "character"), ("Coat", "clothing"), ("Keys", "object"), ("Noir", "style"), ("Roof", "background")]))
        self.assertEqual([label["kind"] for label in labels], ["subject", "clothing", "object", "style", "location"])
        # Reference images of the standard pipeline are unchanged.
        plain = shots.reference_labels([{"kind": "subject", "name": "Mara"}, {"kind": "location", "name": "Roof"}])
        self.assertEqual([label["kind"] for label in plain], ["subject", "location"])

    def _task(self, blocks):
        labels = shots.reference_labels(_items([("Mara", "character"), ("Coat", "clothing")]))
        return shots.build_shot_task(
            mode_label="Reference to Video", duration=5.0, aspect_ratio="16:9", audio_mode="input_audio",
            cut_plan={"cut_times_seconds": [], "exact_duration_seconds": 5.0, "continuous": True}, style="cinematic",
            labels=labels, camera_speed=4, character_speed=4, lyric_text="hold the line", reference_blocks=blocks)

    def test_a_speaking_task_says_its_lines_and_never_syncs_to_a_voice_sample(self):
        labels = shots.reference_labels(_items([("Mara", "character")]))
        task = shots.build_shot_task(
            mode_label="Reference to Video", duration=5.0, aspect_ratio="16:9", audio_mode="built_in_audio",
            cut_plan={"cut_times_seconds": [], "exact_duration_seconds": 5.0, "continuous": True}, style="cinematic",
            labels=labels, camera_speed=4, character_speed=4, lyric_text="What's better?", performance_mode="speaking",
            dialogue=[{"speaker_name": "Mara", "text": "What's better?"}])
        self.assertIn("Vocal performance: speaking with exact dialogue lip sync.", task)
        self.assertIn("SPEAKS only its own assigned lines", task)
        self.assertIn("1. <Subject 1> says exactly: \u201cWhat's better?\u201d", task)
        for wrong in ("MANDATORY VOCAL PERFORMANCE", "in sync with <Audio 1>", "SINGS"):
            self.assertNotIn(wrong, task)
        said = shots.speaking_wording("Mara sings <d>[English, singing] Hi.</d> in sync with <Audio 1>.", True)
        self.assertEqual(said, "Mara says <d>[English, speaking] Hi.</d>.")

    def test_a_refmod_task_casts_only_people_and_gives_only_subject_labels(self):
        task = self._task(["WARDROBE rules here"])
        cast = task.split("CAST FOR THIS SCENE")[1].split("ONLY THESE PEOPLE APPEAR")[0]
        self.assertIn("<Subject 1> (Mara): SINGS", cast)
        self.assertNotIn("<Subject 2>", cast)
        self.assertIn("WARDROBE rules here", task)
        self.assertIn("Available reference labels: <Subject 1>, <Subject 2>. Never write <Picture n>", task)
        self.assertNotIn("Renderer picture assignments", task)

    def test_a_standard_task_still_lists_its_pictures(self):
        task = self._task(None)
        self.assertIn("Renderer picture assignments for planning only", task)


if __name__ == "__main__":
    unittest.main()
