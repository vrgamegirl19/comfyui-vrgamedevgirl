"""H3 Image graph integration without importing ComfyUI or starting a GPU job."""
import ast
import json
import re
import os
import random
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]


def helpers():
    namespace = {"os": os, "random": random, "_MAX_LORA_SLOTS": 20, "_NONE_LORA": "[none]", "json": json,
                 "__file__": str(ROOT / "runner/image_workflows.py")}
    names = {"_minimax_h3_image_api_template_path", "_minimax_h3_image_defaults", "_build_minimax_h3_image_api_prompt", "_build_flux_klein_api_prompt"}
    for filename, selected in (("runner/h3_image_settings.py", names), ("runner/image_workflows.py", names), ("runner/paths.py", {"_int_payload", "_float_payload", "_bool_payload"})):
        tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in selected]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, "exec"), namespace)
    def load(path):
        return str(path), json.loads(Path(path).read_text(encoding="utf-8"))
    namespace.update(_fall_back_from_unavailable_rtx_vsr=Mock(), _load_api_template=load, _clean_lora_name=lambda value: str(value or "[none]"),
                     _installed_model_choice=lambda category, value, label: value, _image_paths_from_payload_ingredients=Mock(return_value=[]))
    return namespace


class H3ImageEditTests(unittest.TestCase):
    def setUp(self):
        self.ns = helpers()

    def build(self, **payload):
        return self.ns["_build_minimax_h3_image_api_prompt"]({"prompt": "Place the singer in the location.", **payload})["prompt"]

    def test_preserves_workflow_sampling_and_delivery_settings(self):
        graph = self.build()
        sample = graph["38"]["inputs"]
        self.assertEqual((sample["steps"], sample["cfg"], sample["sampler_name"], sample["scheduler"], sample["denoise"]), (8, 1, "euler", "beta", 1))
        self.assertEqual((graph["64"]["inputs"]["value"], graph["65"]["inputs"]["value"]), (5472, 3072))
        resize = graph["66"]["inputs"]
        self.assertEqual((resize["width"], resize["height"], resize["upscale_method"]), (1920, 1080, "nvidia_rtx_vsr"))
        self.assertFalse(graph["80"]["inputs"]["ltx_two_pass_mode"])
        self.assertEqual(sample["model"], ["80", 0])
        self.assertEqual(graph["30"]["inputs"]["type"], "minimax")

    def test_eight_references_keep_order_and_individual_inputs(self):
        paths = [f"reference_{i}.png" for i in range(1, 9)]
        self.ns["_image_paths_from_payload_ingredients"].return_value = paths
        graph = self.build()
        refs = graph["32"]["inputs"]
        self.assertEqual(len([k for k in refs if k.startswith("images.")]), 8)
        for i, path in enumerate(paths, 1):
            link = refs[f"images.image_{i}"]
            self.assertEqual(json.loads(graph[link[0]]["inputs"]["image_paths"]), [path])
        self.assertEqual(refs["prompt"], "Place the singer in the location.")

    def test_rejects_more_than_eight_references(self):
        self.ns["_image_paths_from_payload_ingredients"].return_value = ["example.png"] * 9
        with self.assertRaisesRegex(ValueError, "up to 8"):
            self.build()

    def test_optional_loras_default_to_off_without_any_preselected_files(self):
        defaults = self.ns["_minimax_h3_image_defaults"]()
        self.assertFalse(defaults["use_loras"])
        self.assertEqual(defaults["lora_count"], 0)
        self.assertEqual(defaults["seed"], 1218000)
        self.assertTrue(all(entry["name"] == "[none]" for entry in defaults["loras"]))
        self.assertEqual([entry["strength"] for entry in defaults["loras"]], [0.3, 1.0, 1.0, 1.0])
        raw = json.loads(Path(self.ns["_minimax_h3_image_api_template_path"]()).read_text())["80"]["inputs"]
        self.assertTrue(all(raw[f"lora_{i}"] == "[none]" for i in range(1, 21)))
        lookup = Mock(side_effect=lambda category, name, label: name)
        self.ns["_installed_model_choice"] = lookup
        for overrides in ({}, {"use_loras": False, "lora_count": 2, "lora_1": "previous.safetensors"},
                          {"use_loras": True, "lora_count": 0}, {"use_loras": True, "lora_count": 2}):
            graph = self.build(**overrides)
            self.assertTrue(all(graph["80"]["inputs"][f"lora_{i}"] == "[none]" for i in range(1, 21)))
        self.assertFalse(any(call.args[0] == "loras" for call in lookup.call_args_list))

    def test_loras_are_selectable_and_zero_strength_is_preserved(self):
        graph = self.build(use_custom_loras=True, lora_count=3, lora_1="one.safetensors", strength_1=0,
                           lora_2="two.safetensors", strength_2=-0.5, lora_3="three.safetensors", strength_3=0.7)
        loras = graph["80"]["inputs"]
        self.assertEqual(loras["lora_count"], 3)
        self.assertEqual(loras["strength_1"], 0)
        self.assertEqual(loras["strength_2"], -0.5)
        self.assertEqual(loras["lora_3"], "three.safetensors")
        self.assertEqual(loras["lora_4"], "[none]")

    def test_disable_and_empty_count_remove_all_loras(self):
        for payload in ({"use_custom_loras": False}, {"lora_count": 0}):
            loras = self.build(**payload)["80"]["inputs"]
            self.assertEqual(loras["lora_count"], 0)
            self.assertTrue(all(loras[f"lora_{i}"] == "[none]" for i in range(1, 21)))

    def test_saved_array_settings_work_without_slot_fields(self):
        loras = self.build(use_loras=True, lora_count=1, loras=[{"name": "custom.safetensors", "strength": 0.35}])["80"]["inputs"]
        self.assertEqual((loras["lora_1"], loras["strength_1"]), ("custom.safetensors", 0.35))

    def test_flux_backend_routes_to_h3_and_keeps_explicit_zero_seed(self):
        built = self.ns["_build_flux_klein_api_prompt"]({"image_edit_model": "minimax_h3_image", "prompt": "An edit", "seed": 0})
        self.assertEqual(built["used_seed"], 0)
        self.assertEqual(built["prompt"]["32"]["inputs"]["prompt"], "An edit")

    def test_output_size_does_not_change_the_16mp_generation_canvas(self):
        graph = self.build(output_width=1280, output_height=720)
        self.assertEqual(graph["64"]["inputs"]["value"], 5472)
        self.assertEqual(graph["65"]["inputs"]["value"], 3072)
        self.assertEqual((graph["66"]["inputs"]["width"], graph["66"]["inputs"]["height"]), (1280, 720))

    def test_h3_prompt_generation_sends_eight_separate_images(self):
        tree = ast.parse((ROOT / "llm/image_prompt_generation.py").read_text(encoding="utf-8"))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_generate_flux_klein_prompt")
        function.body = [n for n in function.body if not isinstance(n, ast.ImportFrom)]
        complete_prompt = "subject_definitions:\n<Subject 1>: A singer.\n\nsummary:\nCreate a portrait.\n\nretention_analysis:\nKeep the identity.\n\ndetailed_description:\nA close-up in soft coastal light."
        remote = Mock(return_value=(complete_prompt, {}))
        combine = Mock(side_effect=AssertionError("H3 references must stay separate"))
        namespace = {
            "json": json, "_llm_runner_from_payload": lambda p: "llm_api", "_EXTERNAL_LLM_RUNNERS": {"llm_api"},
            "_image_from_prompt_payload": lambda path, data, label: path,
            "_combine_flux_ingredient_images": combine,
            "_MINIMAX_H3_IMAGE_INSTRUCTIONS": "Eight references in order", "_FLUX_KLEIN_T2I_INSTRUCTIONS": "Flux",
            "_effective_builder_instruction": lambda p, key, default: default,
            "_builder_local_model_file": lambda p, m, **kw: m, "_builder_local_mmproj_file": lambda p, m: m,
            "_runner_output_token_limit": lambda p, limit: limit, "_try_run_remote_vision": remote,
            "_repair_and_validate_builder_gemma_prompt": lambda p, t, label: t,
            "re": re,
        }
        cleaner_tree = ast.parse((ROOT / "llm/text_cleaning.py").read_text(encoding="utf-8"))
        cleaner = next(n for n in cleaner_tree.body if isinstance(n, ast.FunctionDef) and n.name == "_clean_visual_gemma_text")
        exec(compile(ast.Module(body=[cleaner, function], type_ignores=[]), "image_prompt_generation.py", "exec"), namespace)
        images = [f"picture_{i}.png" for i in range(1, 9)]
        result = namespace["_generate_flux_klein_prompt"]({"image_edit_model": "minimax_h3_image", "image_ingredients": images, "user_notes": "An edit"})
        self.assertEqual(remote.call_args.args[2], images)
        combine.assert_not_called()
        self.assertIn("Eight references in order", remote.call_args.args[1])
        self.assertEqual(result["prompt"], complete_prompt)
        self.assertEqual(remote.call_args.kwargs["max_new_tokens"], 1600)
        self.assertEqual(namespace["_clean_visual_gemma_text"](complete_prompt), complete_prompt.split("\n\n")[0])
        decorated = "<think>internal reasoning</think>\nAssistant: " + complete_prompt
        self.assertEqual(namespace["_clean_visual_gemma_text"](decorated, preserve_paragraphs=True), complete_prompt)

    def test_storyboard_batch_prompt_uses_h3_instructions_and_preserves_sections(self):
        tree = ast.parse((ROOT / "storyboard/scene_prompts.py").read_text(encoding="utf-8"))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_build_storyboard_image_prompt")
        class RemoveImports(ast.NodeTransformer):
            def visit_ImportFrom(self, node):
                return None
        function = RemoveImports().visit(function)
        complete = "subject_definitions:\n<Subject 1>: A singer.\n\nsummary:\nCreate a portrait.\n\nretention_analysis:\nKeep identity.\n\ndetailed_description:\nStormy coastal light."
        run = Mock(return_value=(complete, {}))
        effective = Mock(side_effect=lambda payload, key, default: default)
        opening = Mock(return_value="Flux opening")
        namespace = {
            "json": json, "fresh_prompt_scene_context": lambda scenes: scenes,
            "_STORYBOARD_T2I_GEMMA_INSTRUCTIONS": "Storyboard default",
            "_STANDARD_IMAGE_T2I_INSTRUCTIONS": "Standard default",
            "_MINIMAX_H3_IMAGE_INSTRUCTIONS": "H3 four-section instructions",
            "_effective_builder_instruction": effective,
            "_selected_storyboard_scene": lambda bundle: bundle["scenes"][0],
            "_STORYBOARD_SCENE_CARD_CONTEXT_INSTRUCTIONS": "Read scene card",
            "_storyboard_image_world_style_contract": lambda *args: "",
            "_clean_scene_text": lambda text, limit=12000: str(text)[:limit],
            "_fix_single_subject_prompt_pronouns": lambda text, bundle: text,
            "_run_builder_text_llm": run,
            "extract_prompt_text_from_gemma_output": lambda text, number=None: text,
            "_storyboard_image_mode_uses_reference_opening": lambda bundle: True,
            "_ensure_storyboard_reference_opening": opening,
        }
        exec(compile(ast.Module(body=[function], type_ignores=[]), "scene_prompts.py", "exec"), namespace)
        payload = {"builder_instruction_key": "minimax_h3_image_t2i", "storyboard_payload": {"image_model_mode": "flux_klein", "scenes": [{"id": "one"}]}}
        result = namespace["_build_storyboard_image_prompt"](payload)
        self.assertEqual(effective.call_args.args[1], "minimax_h3_image_t2i")
        self.assertIn("H3 four-section instructions", run.call_args.args[1])
        self.assertTrue(run.call_args.kwargs["preserve_paragraphs"])
        self.assertEqual(result["prompt"], complete)
        opening.assert_not_called()
        inferred = {"storyboard_payload": {"image_model_mode": "minimax_h3_image", "scenes": [{"id": "one"}]}}
        self.assertEqual(namespace["_build_storyboard_image_prompt"](inferred)["prompt"], complete)
        self.assertEqual(effective.call_args.args[1], "minimax_h3_image_t2i")
        opening.assert_not_called()
        namespace["_build_storyboard_image_prompt"]({**payload, "builder_instruction_key": "flux_klein_t2i"})
        opening.assert_called_once()

    def test_h3_prompt_editor_preserves_model_instructions_and_four_sections(self):
        namespace = {"re": re}
        definitions = []
        for filename, name in (("llm/prompts/image.py", "_image_prompt_edit_instructions"),
                               ("llm/text_cleaning.py", "_clean_visual_gemma_text"),
                               ("llm/image_prompt_generation.py", "_edit_builder_image_prompt")):
            tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
            function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
            function.body = [n for n in function.body if not isinstance(n, ast.ImportFrom)]
            definitions.append(function)
        complete = "subject_definitions:\nA singer.\n\nsummary:\nA portrait.\n\nretention_analysis:\nPreserve identity.\n\ndetailed_description:\nWarm light."
        run = Mock(return_value=(complete, {}))
        namespace.update({
            "_llm_runner_from_payload": lambda p: "llm_api", "_EXTERNAL_LLM_RUNNERS": {"llm_api"},
            "_MINIMAX_H3_IMAGE_INSTRUCTIONS": "H3 saved instructions",
            "_effective_builder_instruction": lambda p, key, default: default,
            "_runner_output_token_limit": lambda p, limit: limit, "_run_builder_text_llm": run,
            "extract_prompt_text_from_gemma_output": lambda text, number=None: text,
            "_repair_and_validate_builder_gemma_prompt": lambda p, text, label: text,
            "_ensure_reference_opening_for_image_edit": lambda text, p: text,
        })
        exec(compile(ast.Module(body=definitions, type_ignores=[]), "image_prompt_edit", "exec"), namespace)
        result = namespace["_edit_builder_image_prompt"]({"current_prompt": complete, "edit_request": "Warmer light",
            "image_edit_model": "minimax_h3_image", "mode_label": "H3 Image"})
        self.assertEqual(result["prompt"], complete)
        self.assertTrue(run.call_args.kwargs["preserve_paragraphs"])
        instructions = run.call_args.args[1]
        self.assertIn("H3 saved instructions", instructions)
        self.assertIn("subject_definitions:", instructions)
        self.assertNotIn("Return only one clean revised image prompt paragraph.", instructions)
        self.assertNotIn("This is a Flux/Klein", instructions)

    def test_h3_subject_and_location_prompt_writers_use_h3_instructions(self):
        tree = ast.parse((ROOT / "llm/image_prompt_generation.py").read_text(encoding="utf-8"))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_generate_reference_image_prompt")
        complete = "subject_definitions:\nNew subject.\n\nsummary:\nA reference image.\n\nretention_analysis:\nCreate from text.\n\ndetailed_description:\nDetailed reference."
        run = Mock(return_value=(complete, {}))
        namespace = {"_llm_runner_from_payload": lambda p: "llm_api", "_EXTERNAL_LLM_RUNNERS": {"llm_api"},
            "_effective_builder_instruction": lambda p, key, default: default,
            "_MINIMAX_H3_IMAGE_INSTRUCTIONS": "H3 model instructions", "_runner_output_token_limit": lambda p, limit: limit,
            "_run_builder_text_llm": run, "_clean_visual_gemma_text": lambda text, **kw: text,
            "_validate_builder_gemma_prompt": lambda *args: None}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "reference_prompt", "exec"), namespace)
        for kind in ("subject", "location"):
            result = namespace["_generate_reference_image_prompt"]({"reference_type": kind,
                "source_text": "A new reusable reference.", "image_edit_model": "minimax_h3_image"})
            self.assertEqual(result["prompt"], complete)
            self.assertIn("H3 model instructions", run.call_args.args[1])
            self.assertIn("four H3 Image sections", run.call_args.args[1])
            self.assertTrue(run.call_args.kwargs["preserve_paragraphs"])
            self.assertEqual(run.call_args.kwargs["max_new_tokens"], 1600)

    def test_template_is_clean_and_empty_prompt_is_rejected(self):
        text = (ROOT / "Workflows/UsedForUIDoNotTouch/minimax_h3_image_edit_API.json").read_text()
        self.assertNotIn("api_key", text)
        self.assertNotIn("VRGDG_LLM_Multi", text)
        self.assertNotIn("maya_sheet.png", text)
        with self.assertRaises(ValueError):
            self.build(prompt=" ")


if __name__ == "__main__":
    unittest.main()
