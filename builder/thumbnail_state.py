"""What the Thumbnail intro keeps in the project (``thumbnail_intro`` in the session), for the Agent API.

Python twin of ``web/music_video_builder/thumbnail_state.mjs``: the engines, the saved shape, the history and the mandatory title
sentence. A change there needs the same change here (``tests/test_thumbnail_state.py`` compares the two).
"""

import math
import re
from typing import Any, Dict, List

from .thumbnail_overlay import OVERLAY_COLORS, OVERLAY_POSITIONS, overlay_strength

# How each engine uses the chosen frame, in the order of the dialog's list.
ENGINE_KINDS: Dict[str, str] = {
    "overlay": "overlay",
    "qwen_image_edit": "qwen_edit",
    "nano_banana": "edit",
    "api_image": "edit",
    "browser_flow": "edit",
    "browser_gpt": "edit",
    "browser_meta": "edit",
}
BROWSER_ENGINE_PROVIDERS: Dict[str, str] = {
    "browser_flow": "flow_nano_banana",
    "browser_gpt": "gpt_image",
    "browser_meta": "meta_ai",
}
DEFAULT_ENGINE = "nano_banana"
OWN_PICTURE = "own"
HISTORY_LIMIT = 12
TIMELINE_FPS = 24
TITLE_LIMIT = 120
STYLE_NOTES_LIMIT = 1200
PROMPT_LIMIT = 4000
PATH_LIMIT = 2000
_SOURCE_KINDS = ("frame", "image")
_TITLE_LOOK = (
    "in huge bold sans-serif capital letters with a thick dark outline and a slight glow, large enough to read on a phone, in the "
    "calmest part of the frame and never covering the face"
)
_QUOTES = "[\"“”'‘’]"


def engine_kind(engine: Any) -> str:
    """``edit``, ``qwen_edit`` or ``overlay``. An unknown engine is treated like the default one."""
    return ENGINE_KINDS.get(str(engine), ENGINE_KINDS[DEFAULT_ENGINE])


def _title_text(title: Any) -> str:
    return re.sub(r"\s+", " ", str(title or "").replace('"', "'")).strip()


def title_clause(title: Any, kind: str, style_notes: Any = "") -> str:
    """The sentence that makes an image workflow draw the title. Empty when there is no title."""
    text = _title_text(title)
    if not text:
        return ""
    if kind == "qwen_edit":
        look = re.sub(r"[.\s]+$", "", re.sub(r"\s+", " ", str(style_notes or "")).strip())
        lettering = f"lettering in this style: {look}" if look else "bold, high-contrast lettering with a thick outline and a glow"
        return (
            f'Add the text "{text}" as {lettering}, large enough to read on a phone, in a calm part of the frame, fully inside '
            "the frame and never covering the face."
        )
    return f'Add the title text "{text}" exactly as written and spelled {_TITLE_LOOK}. Add no other text.'


def ensure_title(prompt: Any, title: Any, kind: str, style_notes: Any = "") -> str:
    """The prompt with the title text in it, always: a quoted title is put back to the typed spelling, a missing one is added."""
    body = str(prompt or "").strip()
    text = _title_text(title)
    if not text or not body:
        return body
    words = r"\s+".join(re.escape(word) for word in text.split(" "))
    quoted = re.compile(f"{_QUOTES}\\s*{words}\\s*{_QUOTES}", re.IGNORECASE)
    if quoted.search(body):
        return quoted.sub(lambda _match: f'"{text}"', body, count=1)
    return f"{body} {title_clause(text, kind, style_notes)}"


def _text(value: Any, limit: int) -> str:
    return str(value if value is not None else "")[:limit]


def _count(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) and number > 0 else 0.0


def _engine_name(engine: Any, legacy_provider: Any) -> Any:
    """A project saved with the single ``browser_ai`` engine opens on the engine of its saved site (Flow when none was)."""
    if engine != "browser_ai":
        return engine
    return next((name for name, provider in BROWSER_ENGINE_PROVIDERS.items() if provider == legacy_provider), "browser_flow")


def normalize_overlay(value: Any) -> Dict[str, Any]:
    data = value if isinstance(value, dict) else {}
    color = data.get("color")
    position = data.get("position")
    strength = data.get("strength")
    return {
        "color": color if color in OVERLAY_COLORS else next(iter(OVERLAY_COLORS)),
        "position": position if position in OVERLAY_POSITIONS else OVERLAY_POSITIONS[0],
        "strength": overlay_strength(None if strength == "" else strength),
    }


def normalize_thumbnail_intro(value: Any) -> Dict[str, Any]:
    """The saved settings in a known shape. Anything missing or wrong falls back to its default."""
    data = value if isinstance(value, dict) else {}
    legacy = data.get("browser_ai")
    legacy_provider = legacy.get("provider") if isinstance(legacy, dict) else ""
    history: List[Dict[str, str]] = []
    for item in data.get("history") if isinstance(data.get("history"), list) else []:
        if not isinstance(item, dict) or not str(item.get("path") or "").strip():
            continue
        engine = _engine_name(item.get("engine"), legacy_provider)
        history.append({
            "path": str(item["path"]).strip(),
            "prompt": _text(item.get("prompt"), PROMPT_LIMIT),
            "engine": engine if engine == OWN_PICTURE or engine in ENGINE_KINDS else DEFAULT_ENGINE,
            "scene_id": _text(item.get("scene_id"), 200),
        })
    engine = _engine_name(data.get("engine"), legacy_provider)
    source_path = _text(data.get("source_path"), PATH_LIMIT).strip()
    source_kind = ""
    if source_path:
        source_kind = data["source_kind"] if data.get("source_kind") in _SOURCE_KINDS else "image"
    api_image = data.get("api_image") if isinstance(data.get("api_image"), dict) else {}
    return {
        "enabled": data.get("enabled") is True,
        "image_path": _text(data.get("image_path"), PATH_LIMIT).strip(),
        "video_intro_enabled": data.get("video_intro_enabled") is True,
        "video_intro_path": _text(data.get("video_intro_path"), PATH_LIMIT).strip(),
        "source_path": source_path,
        "source_kind": source_kind,
        "source_frame": int(_count(data.get("source_frame"))),
        "source_seconds": _count(data.get("source_seconds")),
        "scene_id": _text(data.get("scene_id"), 200),
        "engine": engine if engine in ENGINE_KINDS else DEFAULT_ENGINE,
        "overlay": normalize_overlay(data.get("overlay")),
        "api_image": {"model": _text(api_image.get("model"), 120).strip()},
        "title": _text(data.get("title"), TITLE_LIMIT),
        "style_notes": _text(data.get("style_notes"), STYLE_NOTES_LIMIT),
        "prompt": _text(data.get("prompt"), PROMPT_LIMIT),
        "history": history[-HISTORY_LIMIT:],
    }


def history_with(history: Any, entry: Dict[str, str]) -> List[Dict[str, str]]:
    """The history after a new picture: newest last, no duplicates, limited in length."""
    kept = [item for item in history if isinstance(item, dict) and item.get("path") != entry["path"]] if isinstance(history, list) else []
    return normalize_thumbnail_intro({"history": [*kept, entry]})["history"]
