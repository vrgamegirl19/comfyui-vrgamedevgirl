"""H3 Image MCP/API parity. All GPU/LLM/network calls are mocked."""
import asyncio
import copy
import importlib
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
for entry in (str(ROOT), str(ROOT.parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)


def module(name):
    return importlib.import_module(f"{ROOT.name}.{name}")

refs = module("agent_api.orchestrator.reference_orchestrator")
images = module("agent_api.orchestrator.image_orchestrator")
workflows = module("runner.image_workflows")
settings = module("runner.h3_image_settings")
inputs = module("agent_api.image_prompt_inputs")
jobs = module("agent_api.jobs.llm_jobs")
mutations = module("agent_api.mutations")
schemas = module("agent_api.schemas")
modes = module("agent_api.modes")
client_module = module("agent_api.orchestrator.comfy_client")
runner = module("llm.builder_runner")
api = module("llm.api")
from mcp_server.tools import ALL_TOOLS


class H3ImageApiTests(unittest.TestCase):
    def setUp(self):
        self.session = {
            "image_model_mode": "flux_klein", "flux_klein_settings": {"image_edit_model": "minimax_h3_image"},
            "segments": [{"id": "s1", "start": 0, "end": 2, "notes": "A portrait", "t2i_prompt": "A singer"},
                         {"id": "s2", "start": 2, "end": 4, "notes": "The coast", "t2i_prompt": "A shore"}],
            "use_flux_global_image_ingredients": True,
            "flux_global_image_ingredients": [{"path": f"global-{i}.png"} for i in range(5)],
            "flux_reference_builder": {
                "use_subject_reference": True, "use_location_references": True,
                "subjects": [{"id": "singer", "name": "Singer", "description": "A singer", "image": {"path": "singer.png"}},
                             {"id": "extra", "extra_reference_for": "singer", "image": {"path": "extra.png"}}],
                "locations": [{"id": "coast", "name": "Coast", "description": "A stormy coastline", "image": {"path": "coast.png"}}],
                "scene_map": {"s1": "coast", "s2": "coast"},
            },
        }
        self.client = client_module.FakeComfyClient()
        for i in range(1, 5):
            self.client.set_mock_output(f"fake_prompt_{i}", images=[{"filename": f"render-{i}.png", "type": "output", "subfolder": ""}])
        for target in (refs, images, mutations, jobs):
            self.patch(target, "_get_active_session_and_folder", lambda pid: ("project", self.session))
        self.patch(refs, "get_comfy_client", lambda: self.client)
        self.patch(images, "get_comfy_client", lambda: self.client)
        self.patch(workflows, "_installed_model_choice", lambda category, value, label: value)
        self.patch(workflows, "_image_paths_from_payload_ingredients", lambda payload, *args: [item["path"] for item in payload.get("image_ingredients") or []])
        self.patch(refs, "_persist_session", lambda *args: {"revision": 2})
        self.patch(images, "_persist_session", lambda *args: {"revision": 2})
        self.patch(refs, "_save_flux_reference_image", lambda *args: {"saved_path": "saved-reference.png"})
        self.patch(images.builder_media, "_archive_scene_image", lambda *args: {"saved_path": "saved-scene.png"})

    def patch(self, target, name, value):
        patcher = patch.object(target, name, value)
        result = patcher.start()
        self.addCleanup(patcher.stop)
        return result

    def job(self, params, cancelled=False):
        return SimpleNamespace(id="test_h3", project_id="project", params=params, cancel_requested=cancelled)

    def test_mode_and_settings_discovery(self):
        mode = modes.get_modes_catalog()["image_modes"]["minimax_h3_image"]
        self.assertEqual(mode["supports"]["max_reference_images"], 8)
        self.assertEqual(mode["defaults"]["width"], 5472)
        result = schemas.extract_effective_settings(self.session)["minimax_h3_image"]
        self.assertEqual((result["width"], result["height"], result["output_width"]), (5472, 3072, 1920))

    def test_no_loras_or_nvidia_library_needed_for_start_frame_or_reference(self):
        with patch.object(module("runner.api_graph"), "nvidia_vsr_available", return_value=False):
            asyncio.run(images.generate_scene_image_async("project", "s1", {"mode": "minimax_h3_image"}))
            for kind, rid in (("subjects", "singer"), ("locations", "coast")):
                asyncio.run(refs.run_reference_image_job(self.job({
                    "kind": kind, "ref_id": rid, "mode": "minimax_h3_image"}), MagicMock()))
        self.assertEqual(len(self.client.submitted_prompts), 3)
        for entry in self.client.submitted_prompts:
            graph = entry["prompt"]
            sample = graph["38"]["inputs"]
            self.assertEqual((sample["steps"], sample["sampler_name"], sample["scheduler"]), (8, "euler", "beta"))
            self.assertEqual((sample["cfg"], sample["denoise"]), (1, 1))
            self.assertEqual(graph["66"]["inputs"]["upscale_method"], "lanczos")
            self.assertEqual(graph["80"]["inputs"]["lora_count"], 0)
            self.assertFalse(graph["80"]["inputs"]["use_custom_loras"])

    def test_explicit_h3_uses_h3_defaults_when_flux_is_selected(self):
        self.session["flux_klein_settings"] = {"image_edit_model": "flux_klein", "unet_name": "flux-model"}
        payload = settings.effective_h3_image_settings(self.session)
        self.assertIn("h3_image", payload["unet_name"])
        result = asyncio.run(images.generate_scene_image_async("project", "s1", {"mode": "minimax_h3_image", "output_width": 1280, "seed": 0}))
        graph = self.client.submitted_prompts[-1]["prompt"]
        self.assertIn("h3_image", graph["29"]["inputs"]["unet_name"])
        self.assertEqual(graph["38"]["inputs"]["seed"], 0)
        self.assertEqual(graph["66"]["inputs"]["width"], 1280)
        self.assertEqual(result["saved_path"], "saved-scene.png")

    def test_saved_h3_mode_works_without_explicit_mode(self):
        self.session["segments"][0].pop("t2i_prompt")
        self.session["segments"][0]["flux_prompt"] = "The studio at midnight"
        asyncio.run(images.generate_scene_image_async("project", "s1", {}))
        graph = self.client.submitted_prompts[-1]["prompt"]
        self.assertEqual(graph["32"]["inputs"]["prompt"], "The studio at midnight")
        self.assertEqual(graph["64"]["inputs"]["value"], 5472)

    def test_render_auto_maps_eight_ordered_references_and_explicit_empty_overrides(self):
        asyncio.run(images.generate_scene_image_async("project", "s1", {"mode": "minimax_h3_image"}))
        graph = self.client.submitted_prompts[-1]["prompt"]
        ordered = [graph["32"]["inputs"][f"images.image_{i}"][0] for i in range(1, 9)]
        import json
        self.assertEqual([json.loads(graph[n]["inputs"]["image_paths"])[0] for n in ordered],
                         ["singer.png", "extra.png", "coast.png"] + [f"global-{i}.png" for i in range(5)])
        asyncio.run(images.generate_scene_image_async("project", "s1", {"mode": "minimax_h3_image", "image_ingredients": []}))
        self.assertFalse(any(key.startswith("images.") for key in self.client.submitted_prompts[-1]["prompt"]["32"]["inputs"]))

    def test_h3_settings_patch_round_trips_to_builder_and_keeps_flux_preset(self):
        self.session["flux_klein_settings"] = {"image_edit_model": "flux_klein", "unet_name": "my-flux-model", "width": 1024}
        self.patch(mutations, "_persist_session", lambda folder, session: {"revision": 2, "session": session})
        result = mutations.patch_project_settings("project", {"minimax_h3_image": {"output_width": 1280, "loras": [{"name": "my-lora", "strength": 0}], "lora_count": 1}})
        current = self.session["flux_klein_settings"]
        self.assertEqual(current["image_edit_model"], "minimax_h3_image")
        self.assertEqual(current["image_edit_presets"]["flux_klein"]["unet_name"], "my-flux-model")
        self.assertEqual(result["settings"]["minimax_h3_image"]["loras"][0]["strength"], 0)
        self.assertEqual(self.session["image_model_mode"], "flux_klein")

    def test_switch_back_to_flux_does_not_lose_h3_or_mix_model_files(self):
        self.session["flux_klein_settings"] = {"unet_name": "original-flux"}
        self.patch(mutations, "_persist_session", lambda folder, session: {"revision": 2, "session": session})
        mutations.patch_project_settings("project", {"minimax_h3_image": {"unet_name": "my-h3"}})
        mutations.patch_project_settings("project", {"project": {"image_model_mode": "flux_klein"}})
        self.assertEqual(self.session["flux_klein_settings"]["unet_name"], "original-flux")
        self.assertEqual(settings.effective_h3_image_settings(self.session)["unet_name"], "my-h3")

    def test_project_mode_selects_h3_and_api_reports_h3_without_breaking_ui(self):
        self.session["flux_klein_settings"] = {"image_edit_model": "flux_klein", "unet_name": "old-flux"}
        self.patch(mutations, "_persist_session", lambda folder, session: {"revision": 2, "session": session})
        result = mutations.patch_project_settings("project", {"project": {"image_model_mode": "minimax_h3_image"}})
        self.assertEqual(result["settings"]["project"]["image_model_mode"], "minimax_h3_image")
        self.assertEqual(self.session["image_model_mode"], "flux_klein")
        self.assertEqual(self.session["flux_klein_settings"]["image_edit_model"], "minimax_h3_image")

    def test_subject_and_location_reference_jobs_use_h3_with_custom_loras(self):
        for kind, rid in (("subjects", "singer"), ("locations", "coast")):
            result = asyncio.run(refs.run_reference_image_job(self.job({"kind": kind, "ref_id": rid, "mode": "minimax_h3_image",
                "settings": {"output_width": 1280, "use_loras": True, "lora_count": 1, "loras": [{"name": "custom", "strength": 0.4}]}}), MagicMock()))
            graph = self.client.submitted_prompts[-1]["prompt"]
            self.assertEqual(graph["80"]["inputs"]["lora_1"], "custom")
            self.assertEqual(graph["80"]["inputs"]["strength_1"], 0.4)
            self.assertEqual(result["mode"], "minimax_h3_image")
            self.assertEqual(result["saved_path"], "saved-reference.png")

    def test_reference_batch_missing_filter_and_cancellation(self):
        self.session["flux_reference_builder"]["subjects"][0]["image"] = {}
        self.session["flux_reference_builder"]["subjects"][1]["description"] = "An extra view"
        result = asyncio.run(refs.run_reference_images_job(self.job({"mode": "minimax_h3_image", "kind": "subjects"}), MagicMock()))
        self.assertEqual(result["processed"], 1)
        before = len(self.client.submitted_prompts)
        with self.assertRaises(refs.JobCancelledError):
            asyncio.run(refs.run_reference_images_job(self.job({"mode": "minimax_h3_image", "kind": "subjects", "only_missing": False}, True), MagicMock()))
        self.assertEqual(len(self.client.submitted_prompts), before)

    def test_reference_batch_preflights_all_cards_before_any_queue(self):
        with self.assertRaises(refs.ValidationError):
            refs.prepare_reference_image_batch_request("project", "subjects", {"mode": "minimax_h3_image", "ref_ids": ["singer", "missing"], "only_missing": False})
        self.assertEqual(self.client.submitted_prompts, [])

    def test_optional_reference_prompt_creation_uses_h3_instructions(self):
        generate = self.patch(refs.img_gen, "_generate_reference_image_prompt", MagicMock(return_value={"prompt": "subject_definitions: test\nsummary: test\nretention_analysis: test\ndetailed_description: test"}))
        self.patch(refs, "prepare_llm_payload", lambda payload: payload)
        self.patch(refs, "llm_payload_from_session", lambda session: {})
        result = asyncio.run(refs.run_reference_image_job(self.job({"ref_id": "singer", "mode": "minimax_h3_image", "generate_prompt": True}), MagicMock()))
        self.assertEqual(generate.call_args.args[0]["image_edit_model"], "minimax_h3_image")
        self.assertTrue(result["prompt"].startswith("subject_definitions:"))

    def test_mcp_single_batch_and_scene_tools_forward_h3_parameters(self):
        client = MagicMock()
        client.post.return_value = {"ok": True, "data": {"job_id": "job", "status": "queued"}}
        ALL_TOOLS["reference_image_generate"].handler(client, {"project_id": "p", "ref_id": "singer", "mode": "minimax_h3_image", "settings": {"seed": 0}})
        self.assertEqual(client.post.call_args.args[0], "/projects/p/references/subjects/singer/image/generate")
        self.assertEqual(client.post.call_args.kwargs["json_data"]["mode"], "minimax_h3_image")
        ALL_TOOLS["reference_images_generate"].handler(client, {"project_id": "p", "kind": "locations", "mode": "minimax_h3_image", "only_missing": True})
        self.assertEqual(client.post.call_args.args[0], "/projects/p/references/locations/images/generate")
        ALL_TOOLS["image_generate"].handler(client, {"project_id": "p", "scene_id": "s1", "params": {"mode": "minimax_h3_image", "loras": [{"name": "custom", "strength": 0.2}]}})
        self.assertEqual(client.post.call_args.kwargs["json_data"]["loras"][0]["name"], "custom")

    def test_single_and_batch_h3_prompt_jobs_use_ordered_references_and_h3_writer(self):
        card = {"scene_number": 1, "subject_refs": [{"name": "Singer", "description": "A singer"}], "location_ref": {"name": "Coast", "description": "Stormy coast"}}
        self.patch(inputs, "scene_card_for", lambda *args: card)
        self.patch(jobs, "resolve_project_folder", lambda pid: "project")
        self.patch(jobs, "_prepare_llm_payload", lambda job, folder, extra=None: {**job.params, **(extra or {})})
        generate = self.patch(jobs.img_gen, "_generate_flux_klein_prompt", MagicMock(return_value={"prompt": "subject_definitions: H3\nsummary: scene\nretention_analysis: retain\ndetailed_description: view"}))
        save = self.patch(jobs, "set_scene_prompt_field_endpoint", MagicMock())
        jobs.run_scene_image_prompt_job(self.job({"mode": "minimax_h3_image", "scene_id": "s1"}), MagicMock())
        payload = generate.call_args.args[0]
        self.assertEqual(payload["builder_instruction_key"], "minimax_h3_image_t2i")
        self.assertEqual(len(payload["image_ingredients"]), 8)
        jobs.run_batch_prompts_job(self.job({"mode": "minimax_h3_image", "kind": "image"}), MagicMock())
        self.assertEqual(generate.call_count, 3)
        self.assertEqual(save.call_count, 3)

    def test_scene_batch_and_cancellation_use_h3_graph(self):
        job = self.job({"mode": "minimax_h3_image", "run_mode": "redo_all"})
        result = asyncio.run(images.run_batch_image_generation_job(job, MagicMock()))
        self.assertEqual(result["processed"], 2)
        self.assertTrue(all("32" in item["prompt"] for item in self.client.submitted_prompts))
        with self.assertRaises(images.JobCancelledError):
            asyncio.run(images.run_batch_image_generation_job(self.job({"mode": "minimax_h3_image"}, True), MagicMock()))

    def test_llm_api_forwards_all_eight_images(self):
        fake = MagicMock()
        fake.generate_text.return_value = ("complete", "openai", "test", "OK", None)
        fake._pil_to_tensor.side_effect = lambda image: image
        image = SimpleNamespace(convert=lambda mode: "image")
        with patch.object(api, "VRGDG_LLM_Multi", return_value=fake):
            text, info = runner._run_llm_api_vision({"llm_api_key": "test-key", "llm_api_model": "test", "image_edit_model": "minimax_h3_image"}, "Prompt", [image] * 8)
        self.assertEqual(text, "complete")
        self.assertTrue(all(f"image{i}" in fake.generate_text.call_args.kwargs for i in range(1, 9)))


if __name__ == "__main__":
    unittest.main()
