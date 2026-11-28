"""The Thumbnail dialog over the Agent API: its settings, its pictures and its place in front of a final video.

Everything is saved in the session key ``thumbnail_intro``, the one the Video Builder's dialog reads and writes, so a thumbnail
made here shows in the dialog and the other way round. The LLM prompt and the picture itself are jobs
(``orchestrator/thumbnail_orchestrator.py``).
"""

import base64
import binascii
import io
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional

from PIL import Image

from ..builder.thumbnail import (
    _VIDEO_SUFFIXES,
    THUMBNAIL_FOLDER,
    _clean_path,
    _extract_thumbnail_frame,
    _next_thumbnail_path,
    _prepend_thumbnail_intro,
    _save_thumbnail_image,
)
from ..builder.thumbnail_overlay import OVERLAY_COLORS, OVERLAY_POSITIONS
from ..builder.thumbnail_state import (
    ENGINE_KINDS,
    OWN_PICTURE,
    PROMPT_LIMIT,
    STYLE_NOTES_LIMIT,
    TIMELINE_FPS,
    TITLE_LIMIT,
    history_with,
    normalize_thumbnail_intro,
)
from ..builder.video_intro import _prepend_video_intro
from .errors import RevisionConflictError, SceneNotFoundError, ValidationError
from .mutations import _BUILDER_SAVE_LOCK, _get_active_session_and_folder, _persist_session
from .scene_audio import find_scene

logger = logging.getLogger("vrgdg.agent_api.thumbnail")

SESSION_KEY = "thumbnail_intro"
ENGINE_NEEDS = {
    "overlay": "Nothing else: it keeps the frame and adds the grade and the title. No prompt, no LLM, no ComfyUI.",
    "qwen_image_edit": "A Qwen Image Edit model, its text encoder and VAE installed in ComfyUI.",
    "nano_banana": "The NanoBanana API key saved in the project's NanoBanana image settings.",
    "api_image": "The LLM Runner's API provider set to google, grok or openai, with that provider's key saved.",
    "browser_flow": "Google Flow signed in in the Browser AI window.",
    "browser_gpt": "ChatGPT signed in in the Browser AI window.",
    "browser_meta": "meta.ai signed in in the Browser AI window.",
}
SETTING_FIELDS = (
    "enabled", "image_path", "video_intro_enabled", "video_intro_path", "engine", "overlay", "api_image", "title", "style_notes", "prompt",
)
_TEXT_LIMITS = {"title": TITLE_LIMIT, "style_notes": STYLE_NOTES_LIMIT, "prompt": PROMPT_LIMIT}
_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
_MODEL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:\-]{0,119}$")


def _reject_unknown(body: Dict[str, Any], allowed: tuple, what: str) -> None:
    unknown = sorted(str(key) for key in body if key not in allowed)
    if unknown:
        raise ValidationError(
            f"Unknown {what} field(s): {', '.join(unknown)}. Supported: {', '.join(allowed)}.",
            details={"unknown": unknown, "supported": list(allowed)},
        )


def _inside(folder: str, path: str) -> bool:
    root = os.path.normcase(os.path.abspath(folder))
    target = os.path.normcase(os.path.abspath(path))
    return target.startswith(root.rstrip(os.sep) + os.sep)


def _overlay_patch(current: Dict[str, Any], value: Any) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ValidationError("overlay must be an object with color, position and strength.")
    _reject_unknown(value, ("color", "position", "strength"), "overlay")
    if "color" in value and value["color"] not in OVERLAY_COLORS:
        raise ValidationError(f"overlay.color must be one of {', '.join(OVERLAY_COLORS)}.")
    if "position" in value and value["position"] not in OVERLAY_POSITIONS:
        raise ValidationError(f"overlay.position must be one of {', '.join(OVERLAY_POSITIONS)}.")
    if "strength" in value:
        strength = value["strength"]
        if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not 0 <= strength <= 100:
            raise ValidationError("overlay.strength must be a number from 0 to 100.")
    return {**current, **value}


def apply_settings_patch(folder: str, current: Any, patch: Any) -> Dict[str, Any]:
    """The saved ``thumbnail_intro`` with ``patch`` applied. Raises ``ValidationError`` for anything that is not allowed.

    Choosing an intro video switches it on and clearing it switches it off, as in the dialog.
    """
    if not isinstance(patch, dict):
        raise ValidationError("The thumbnail settings must be a JSON object.")
    _reject_unknown(patch, SETTING_FIELDS, "thumbnail")
    intro = normalize_thumbnail_intro(current)
    for key, value in patch.items():
        if key in ("enabled", "video_intro_enabled"):
            if not isinstance(value, bool):
                raise ValidationError(f"{key} must be true or false.")
        elif key in _TEXT_LIMITS:
            if not isinstance(value, str) or len(value) > _TEXT_LIMITS[key]:
                raise ValidationError(f"{key} must be text of at most {_TEXT_LIMITS[key]} characters.")
        elif key == "engine":
            if value not in ENGINE_KINDS:
                raise ValidationError(f"engine must be one of {', '.join(ENGINE_KINDS)}.", details={"allowed": list(ENGINE_KINDS)})
        elif key == "overlay":
            value = _overlay_patch(intro["overlay"], value)
        elif key == "api_image":
            if not isinstance(value, dict):
                raise ValidationError("api_image must be an object with model.")
            _reject_unknown(value, ("model",), "api_image")
            model = value.get("model", "")
            if not isinstance(model, str) or (model.strip() and not _MODEL_PATTERN.match(model.strip())):
                raise ValidationError("api_image.model must be an image model name, or empty for the provider's first one.")
        elif key == "image_path":
            if not isinstance(value, str):
                raise ValidationError("image_path must be text.")
            if value.strip():
                value = _clean_path(value)
                suffix = os.path.splitext(value)[1].lower()
                if not os.path.isfile(value) or suffix not in _IMAGE_SUFFIXES or not _inside(os.path.join(folder, THUMBNAIL_FOLDER), value):
                    raise ValidationError(
                        "image_path must be a picture in the project's thumbnail folder (see GET .../thumbnail). To use another "
                        "picture, send it to POST .../thumbnail/picture, which copies it into the project."
                    )
        elif key == "video_intro_path":
            if not isinstance(value, str):
                raise ValidationError("video_intro_path must be text.")
            if value.strip():
                value = _clean_path(value)
                if not os.path.isfile(value) or os.path.splitext(value)[1].lower() not in _VIDEO_SUFFIXES:
                    raise ValidationError(f"The intro video was not found or is not a video file: {value}")
            if "video_intro_enabled" not in patch:
                intro["video_intro_enabled"] = bool(value.strip())
        intro[key] = value
    return normalize_thumbnail_intro(intro)


def update_thumbnail(
    project_id: str,
    change: Callable[[str, Dict[str, Any], Dict[str, Any]], Dict[str, Any]],
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Read the project, let ``change(folder, session, settings)`` return the new settings and save them, as one step."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)
        session[SESSION_KEY] = change(folder, session, normalize_thumbnail_intro(session.get(SESSION_KEY)))
        saved = _persist_session(folder, session)
        return {"thumbnail": session[SESSION_KEY], "revision": saved.get("revision", current_rev + 1)}


def thumbnail_files(folder: str) -> List[Dict[str, str]]:
    """The pictures in the project's thumbnail folder: finished thumbnails and the frames they were made from."""
    directory = os.path.join(folder, THUMBNAIL_FOLDER)
    if not os.path.isdir(directory):
        return []
    return [
        {"path": os.path.join(directory, name), "kind": "source" if name.startswith("source_") else "thumbnail"}
        for name in sorted(os.listdir(directory))
        if os.path.splitext(name)[1].lower() in _IMAGE_SUFFIXES
    ]


def get_thumbnail(project_id: str) -> Dict[str, Any]:
    """The settings, the engines and the pictures of a project."""
    folder, session = _get_active_session_and_folder(project_id)
    return {
        "thumbnail": normalize_thumbnail_intro(session.get(SESSION_KEY)),
        "engines": [{"id": engine, "kind": kind, "needs": ENGINE_NEEDS[engine]} for engine, kind in ENGINE_KINDS.items()],
        "overlay_colors": list(OVERLAY_COLORS),
        "overlay_positions": list(OVERLAY_POSITIONS),
        "files": thumbnail_files(folder),
        "revision": int(session.get("revision") or session.get("builder_save_revision") or 0),
    }


def patch_thumbnail(project_id: str, patch: Any, if_match_revision: Optional[int] = None) -> Dict[str, Any]:
    return update_thumbnail(
        project_id, lambda folder, _session, intro: apply_settings_patch(folder, intro, patch), if_match_revision,
    )


def _save_picture_data(folder: str, data: str) -> str:
    directory = os.path.join(folder, THUMBNAIL_FOLDER)
    try:
        raw = base64.b64decode(data.split(",", 1)[-1] if data.startswith("data:") else data, validate=True)
        with Image.open(io.BytesIO(raw)) as opened:
            picture = opened.convert("RGB")
    except (binascii.Error, ValueError, OSError) as exc:
        raise ValidationError(f"image_data is not a picture in base64: {exc}") from None
    os.makedirs(directory, exist_ok=True)
    target = _next_thumbnail_path(directory)
    picture.save(target, format="PNG")
    return target


def set_thumbnail_picture(project_id: str, body: Any, if_match_revision: Optional[int] = None) -> Dict[str, Any]:
    """Use the caller's own picture: copy it into the project, make it the thumbnail and switch the thumbnail on."""
    if not isinstance(body, dict):
        raise ValidationError("The body must be a JSON object.")
    _reject_unknown(body, ("source_path", "image_data"), "picture")
    source = str(body.get("source_path") or "").strip()
    data = str(body.get("image_data") or "").strip()
    if bool(source) == bool(data):
        raise ValidationError("Send source_path (a picture file) or image_data (base64), one of the two.")

    def change(folder: str, _session: Dict[str, Any], intro: Dict[str, Any]) -> Dict[str, Any]:
        if data:
            target = _save_picture_data(folder, data)
        else:
            try:
                target = _save_thumbnail_image({"project_folder": folder, "source_path": source})["image_path"]
            except (ValueError, OSError) as exc:
                raise ValidationError(str(exc)) from None
        entry = {"path": target, "prompt": "", "engine": OWN_PICTURE, "scene_id": ""}
        return {**intro, "enabled": True, "image_path": target, "history": history_with(intro["history"], entry)}

    return update_thumbnail(project_id, change, if_match_revision)


def _selected(segment: Dict[str, Any], history_key: str, index_key: str) -> str:
    """The entry of a scene's history the Builder shows, or empty."""
    history = segment.get(history_key) if isinstance(segment.get(history_key), list) else []
    if not history:
        return ""
    try:
        index = int(segment.get(index_key) or 0)
    except (TypeError, ValueError):
        index = 0
    return str(history[max(0, min(len(history) - 1, index))] or "")


def _scene_video(segment: Dict[str, Any]) -> str:
    candidates = (_selected(segment, "video_history", "video_history_index"), segment.get("video_path"), segment.get("rendered_video_path"))
    return next((str(path) for path in candidates if path and os.path.isfile(str(path))
                 and os.path.splitext(str(path))[1].lower() in _VIDEO_SUFFIXES), "")


def _scene_image(segment: Dict[str, Any]) -> str:
    candidates = (_selected(segment, "image_history", "image_history_index"), segment.get("approved_image_path"),
                  segment.get("custom_image_path"))
    return next((str(path) for path in candidates if path and os.path.isfile(str(path))), "")


def _seconds(segment: Dict[str, Any], key: str) -> float:
    try:
        return float(segment.get(key) or 0)
    except (TypeError, ValueError):
        return 0.0


def _number(body: Dict[str, Any], key: str) -> Optional[float]:
    value = body.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < float("inf"):
        raise ValidationError(f"{key} must be a number of seconds, 0 or more.")
    return float(value)


def take_thumbnail_frame(project_id: str, body: Any, if_match_revision: Optional[int] = None) -> Dict[str, Any]:
    """Choose the picture the thumbnail is made from: one frame of a scene's video, or its image when it has no video.

    Give ``scene_id`` (id or number) with ``seconds`` into that scene, or ``time``, the moment on the timeline.
    """
    if not isinstance(body, dict):
        raise ValidationError("The body must be a JSON object.")
    _reject_unknown(body, ("scene_id", "seconds", "time"), "frame")
    seconds, moment = _number(body, "seconds"), _number(body, "time")
    scene_ref = str(body.get("scene_id") if body.get("scene_id") is not None else "").strip()
    if bool(scene_ref) == (moment is not None):
        raise ValidationError("Send scene_id (with seconds into that scene) or time (seconds on the timeline), one of the two.")
    if moment is not None and seconds is not None:
        raise ValidationError("seconds goes with scene_id, not with time.")

    def change(folder: str, session: Dict[str, Any], intro: Dict[str, Any]) -> Dict[str, Any]:
        segments = [s for s in session.get("segments") or [] if isinstance(s, dict)]
        if scene_ref:
            segment = find_scene(session, scene_ref)
            if segment is None:
                raise SceneNotFoundError(scene_ref, project_id)
            local = seconds or 0.0
        else:
            # The scene that shows this moment. In a gap it is the next scene, and past the last one the last scene.
            ordered = sorted(segments, key=lambda s: _seconds(s, "start"))
            segment = next((s for s in ordered if moment < _seconds(s, "end")), ordered[-1] if ordered else None)
            if segment is None:
                raise ValidationError("The project has no scenes to take a frame from.")
            local = max(0.0, moment - _seconds(segment, "start"))
        first = round(_seconds(segment, "start") * TIMELINE_FPS)
        last = max(first, round(_seconds(segment, "end") * TIMELINE_FPS) - 1)
        frame = min(last, first + round(local * TIMELINE_FPS))
        video, kind = _scene_video(segment), "frame"
        if video:
            path = _extract_thumbnail_frame({"project_folder": folder, "video_path": video, "seconds": (frame - first) / TIMELINE_FPS})["image_path"]
        else:
            path, kind = _scene_image(segment), "image"
            if not path:
                raise ValidationError("That scene has no rendered video and no image. Render it or give it an image first.")
        return {
            **intro, "source_path": path, "source_kind": kind, "source_frame": frame, "source_seconds": frame / TIMELINE_FPS,
            "scene_id": str(segment.get("id") or ""),
        }

    return update_thumbnail(project_id, change, if_match_revision)


def apply_intro_after_stitch(session: Dict[str, Any], stitched: Dict[str, Any]) -> Dict[str, Any]:
    """Put the project's intro video and thumbnail in front of a full stitched video, as the Builder's stitch does.

    The intro video joins first and the picture second, so the picture is the very first frame. A step that fails leaves the
    video as it was and says why in ``warnings``. Blocking (ffmpeg): call it in a worker thread.
    """
    result = dict(stitched or {})
    path = str(result.get("final_video_path") or "")
    intro = normalize_thumbnail_intro((session or {}).get(SESSION_KEY))
    steps = []
    if intro["video_intro_enabled"] and intro["video_intro_path"]:
        steps.append(("video_intro", _prepend_video_intro, {"intro_path": intro["video_intro_path"]},
                      "The intro video could not be added, so the video starts with the first scene."))
    if intro["enabled"] and intro["image_path"]:
        steps.append(("thumbnail_intro", _prepend_thumbnail_intro, {"image_path": intro["image_path"]},
                      "The thumbnail could not be added."))
    if not path or not steps:
        return result
    warnings = list(result.get("warnings") or [])
    for key, prepend, extra, failure in steps:
        try:
            result[key] = prepend({"input_path": path, "replace_source": True, **extra})
        except Exception as exc:  # The stitched video is finished: a failed intro must not lose it.
            logger.warning("%s %s", failure, exc)
            print(f"[VRGDG API] {failure} {exc}")
            warnings.append(f"{failure} {exc}")
    if warnings:
        result["warnings"] = warnings
    return result
