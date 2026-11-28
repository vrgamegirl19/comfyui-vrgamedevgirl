"""Thumbnail jobs: the LLM writes the prompt from the chosen frame, and the chosen engine makes the picture.

Each engine runs the way the Builder's Thumbnail dialog runs it: Overlay and API image make the picture themselves, the others
are ComfyUI workflows that take the frame as a reference.
"""

import asyncio
import itertools
import os
import random
from typing import Any, Dict, Optional

from ...builder.thumbnail import _save_thumbnail_image
from ...builder.thumbnail_api_image import _make_thumbnail_api_image
from ...builder.thumbnail_overlay import _make_thumbnail_overlay
from ...builder.thumbnail_state import (
    BROWSER_ENGINE_PROVIDERS,
    engine_kind,
    ensure_title,
    history_with,
    normalize_thumbnail_intro,
)
from ...llm.api_image import api_image_provider
from ...llm.thumbnail_prompt import _generate_thumbnail_prompt
from ...runner.image_workflows import _build_nb_image_api_prompt, _build_qwen_image_edit_api_prompt
from ..errors import ComfyExecutionError, ValidationError
from ..jobs.manager import JobManager, get_job_manager
from ..jobs.models import Job
from ..llm_runtime import llm_payload_from_session, prepare_llm_payload
from ..mutations import _get_active_session_and_folder
from ..thumbnail import SESSION_KEY, apply_settings_patch, update_thumbnail
from .comfy_client import extract_images_from_history, get_comfy_client

PROMPT_FIELDS = ("engine", "title", "style_notes", "temperature")
GENERATE_FIELDS = ("engine", "title", "style_notes", "prompt", "overlay", "api_image", "timeout_seconds")
_BROWSER_TIMEOUTS = {
    "flow_nano_banana": ("flow_timeout_seconds", 420),
    "gpt_image": ("gpt_timeout_seconds", 600),
    "meta_ai": ("meta_timeout_seconds", 600),
}
# The Browser AI nodes have no seed and ComfyUI skips a graph it already ran, so each try moves the timeout by one second.
_browser_tries = itertools.count(1)


def _request(project_id: str, params: Dict[str, Any], allowed: tuple) -> tuple:
    """The project folder, its session and the settings this request runs with (saved settings plus the request's own)."""
    if not isinstance(params, dict):
        raise ValidationError("The body must be a JSON object.")
    unknown = sorted(str(key) for key in params if key not in allowed)
    if unknown:
        raise ValidationError(
            f"Unknown thumbnail field(s): {', '.join(unknown)}. Supported: {', '.join(allowed)}.",
            details={"unknown": unknown, "supported": list(allowed)},
        )
    folder, session = _get_active_session_and_folder(project_id)
    changes = {key: value for key, value in params.items() if key not in ("timeout_seconds", "temperature")}
    intro = apply_settings_patch(folder, session.get(SESSION_KEY), changes)
    if not intro["source_path"] or not os.path.isfile(intro["source_path"]):
        raise ValidationError("Choose the frame first: POST .../thumbnail/frame with a scene_id or a timeline time.")
    return folder, session, intro, changes


def _build_browser_image_prompt(payload: Dict[str, Any]) -> Dict[str, Any]:
    # browser/nodes.py registers its routes when it is imported, so it is loaded when first used.
    from ...browser.nodes import _build_browser_image_prompt as build

    return build(payload)


def _browser_request(session: Dict[str, Any], intro: Dict[str, Any], prompt: str, timeout: Any) -> Dict[str, Any]:
    """The Image panel's Browser AI settings with the engine's own site, which is the only one that runs."""
    saved = session.get("flow_gpt_browser_settings")
    saved = saved if isinstance(saved, dict) else {}
    provider = BROWSER_ENGINE_PROVIDERS[intro["engine"]]
    key, default = _BROWSER_TIMEOUTS[provider]
    try:
        seconds = int(float(timeout or saved.get(key) or saved.get("timeout_seconds") or default))
    except (TypeError, ValueError):
        raise ValidationError("timeout_seconds must be a number.") from None
    seconds = max(60, min(2400, seconds))
    nudge = next(_browser_tries) % 2
    return {
        "provider": provider, "prompt": prompt, "aspect_ratio": "16:9", "image_ingredients": [{"path": intro["source_path"]}],
        "timeout_seconds": seconds - nudge if seconds >= 2400 else seconds + nudge, "reuse_open_project": False,
    }


def _engine_inputs(session: Dict[str, Any], intro: Dict[str, Any], params: Dict[str, Any]) -> tuple:
    """``(prompt, how, payload)`` for the engine, checking everything it needs. ``how`` is ``direct`` or a graph builder."""
    engine = intro["engine"]
    if engine == "overlay":
        look = intro["overlay"]
        return "", _make_thumbnail_overlay, {"source_path": intro["source_path"], "title": intro["title"], **look}
    if not intro["prompt"].strip():
        raise ValidationError("This engine needs a prompt. Write one with POST .../thumbnail/prompt or send prompt.")
    prompt = ensure_title(intro["prompt"], intro["title"], engine_kind(engine), intro["style_notes"])
    picture = [{"path": intro["source_path"]}]
    if engine == "api_image":
        llm = llm_payload_from_session(session)
        try:
            provider = api_image_provider(llm.get("llm_api_provider"))
        except ValueError as exc:
            raise ValidationError(str(exc)) from None
        if not str(llm.get("llm_api_key") or "").strip():
            raise ValidationError("Save the LLM Runner's API key first: the API image engine uses it.")
        return prompt, _make_thumbnail_api_image, {
            "source_path": intro["source_path"], "prompt": prompt, "provider": provider, "api_key": llm["llm_api_key"],
            "model": intro["api_image"]["model"],
        }
    if engine == "nano_banana":
        saved = session.get("nb_image_settings")
        saved = saved if isinstance(saved, dict) else {}
        api_key = str(saved.get("api_key") or "").strip()
        if not api_key:
            raise ValidationError("The NanoBanana API key is missing from the project's NanoBanana image settings.")
        return prompt, _build_nb_image_api_prompt, {
            "api_key": api_key, "model": saved.get("model") or "", "prompt": prompt, "image_ingredients": picture,
        }
    if engine == "qwen_image_edit":
        return prompt, _build_qwen_image_edit_api_prompt, {
            "prompt": prompt, "image_ingredients": picture, "seed": random.randrange(2 ** 31), "seed_mode": "fixed",
        }
    return prompt, _build_browser_image_prompt, _browser_request(session, intro, prompt, params.get("timeout_seconds"))


def check_prompt_request(project_id: str, params: Dict[str, Any]) -> None:
    """Refuse a bad prompt request before its job starts."""
    _folder, _session, intro, _changes = _request(project_id, params, PROMPT_FIELDS)
    if intro["engine"] == "overlay":
        raise ValidationError("The Overlay engine needs no prompt: call POST .../thumbnail/generate.")


def check_generate_request(project_id: str, params: Dict[str, Any]) -> str:
    """Refuse a bad generate request before its job starts. Returns the engine."""
    _folder, session, intro, _changes = _request(project_id, params, GENERATE_FIELDS)
    _engine_inputs(session, intro, params)
    return intro["engine"]


async def run_thumbnail_prompt_job(job: Job, manager: JobManager) -> Dict[str, Any]:
    """Have the project's LLM look at the frame and write the thumbnail prompt, then save it."""
    params = dict(job.params or {})
    folder, session, intro, changes = _request(job.project_id, params, PROMPT_FIELDS)
    scene = next((s for s in session.get("segments") or [] if isinstance(s, dict) and str(s.get("id")) == intro["scene_id"]), {})
    request = {
        **llm_payload_from_session(session),
        "image_path": intro["source_path"],
        "engine_kind": engine_kind(intro["engine"]),
        "title": intro["title"],
        "style_notes": intro["style_notes"],
        "project_name": os.path.basename(folder),
        "scene_lyrics": str(scene.get("lyric_text") or scene.get("lyrics") or ""),
        # Local-model options. They do nothing for LM Studio, and nothing here may unload a model.
        "unload_after": False,
        "clear_before_load": False,
    }
    if params.get("temperature") is not None:
        request["temperature"] = params["temperature"]
    manager.update_progress(job.id, 10.0, "writing", message="The LLM is writing the thumbnail prompt...")
    reply = await asyncio.to_thread(lambda: _generate_thumbnail_prompt(prepare_llm_payload(request)))
    prompt = ensure_title(reply["prompt"], intro["title"], engine_kind(intro["engine"]), intro["style_notes"])
    saved = await asyncio.to_thread(
        update_thumbnail, job.project_id,
        lambda path, _session, current: apply_settings_patch(path, current, {**changes, "prompt": prompt[:4000]}),
    )
    manager.update_progress(job.id, 100.0, "completed", message="Thumbnail prompt written.")
    return {"prompt": saved["thumbnail"]["prompt"], "used_model": reply.get("used_model", ""), "revision": saved["revision"]}


async def _run_graph(job: Job, manager: JobManager, folder: str, graph: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    client = get_comfy_client()
    queued = await asyncio.to_thread(client.queue_prompt, graph)
    prompt_id = queued["prompt_id"]
    manager.set_current_comfy_prompt(job.id, prompt_id, project_folder=folder)
    manager.update_progress(job.id, 30.0, "generating", message="Waiting for ComfyUI to make the picture...")
    history = await client.wait_for_prompt(prompt_id, timeout_seconds=timeout, check_cancel=lambda: job.cancel_requested)
    images = extract_images_from_history(history, prompt_id)
    if not images:
        raise ComfyExecutionError("The image workflow finished without an image.", prompt_id=prompt_id)
    return images[-1]


async def run_thumbnail_generate_job(job: Job, manager: JobManager) -> Dict[str, Any]:
    """Make the thumbnail with the chosen engine, keep it in the project and select it."""
    params = dict(job.params or {})
    folder, session, intro, changes = _request(job.project_id, params, GENERATE_FIELDS)
    prompt, how, payload = _engine_inputs(session, intro, params)
    engine = intro["engine"]
    manager.update_progress(job.id, 10.0, "generating", message="Making the thumbnail...")
    if engine in ("overlay", "api_image"):
        made = await asyncio.to_thread(how, {"project_folder": folder, **payload})
    else:
        built = await asyncio.to_thread(how, payload)
        # A browser site gets the wait it was given plus time for ComfyUI around it; the other workflows may load a model first.
        timeout = float(payload["timeout_seconds"]) + 180 if engine in BROWSER_ENGINE_PROVIDERS else float(params.get("timeout_seconds") or 1800)
        image = await _run_graph(job, manager, folder, built["prompt"], timeout)
        made = await asyncio.to_thread(_save_thumbnail_image, {"project_folder": folder, "image": image})
    path = made["image_path"]

    def change(project: str, _session: Dict[str, Any], current: Dict[str, Any]) -> Dict[str, Any]:
        updated = apply_settings_patch(project, current, {**changes, **({"prompt": prompt[:4000]} if prompt else {})})
        entry = {"path": path, "prompt": prompt, "engine": engine, "scene_id": intro["scene_id"]}
        return normalize_thumbnail_intro({**updated, "image_path": path, "history": history_with(updated["history"], entry)})

    saved = await asyncio.to_thread(update_thumbnail, job.project_id, change)
    manager.update_progress(job.id, 100.0, "completed", message="Thumbnail ready.")
    return {
        "image_path": path, "width": made.get("width"), "height": made.get("height"), "engine": engine,
        "enabled": saved["thumbnail"]["enabled"], "revision": saved["revision"],
    }


def register_thumbnail_orchestrator_handlers(manager: Optional[JobManager] = None) -> None:
    manager = manager or get_job_manager()
    manager.register_handler("thumbnail.prompt", run_thumbnail_prompt_job)
    manager.register_handler("thumbnail.generate", run_thumbnail_generate_job)
