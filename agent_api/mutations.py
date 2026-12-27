"""Transactional mutation operations for the VRGDG Agent API (Phase A3, Section 15 & 16)."""

import os
import re
import copy
import shutil
import uuid
from ..runner.h3_image_settings import effective_h3_image_settings
from typing import Any, Dict, List, Optional

from ..builder.audio import (
    _convert_audio_to_wav,
    _create_silent_audio,
    _read_audio_peaks,
    _save_project_audio,
    _save_project_srt,
    _srt_path,
)
from ..builder.elevenlabs import normalize_voice, validate_voice
from ..builder.elevenlabs_voice_design import normalize_design_draft, validate_design_draft
from ..builder.scene_audio_settings import require_speaking
from ..builder.lyric_scenes import (
    apply_length_fix,
    carry_lyrics_over,
    is_instrumental_lyric_text,
    merge_lyric_text,
    next_length_fix,
    split_lyric_text,
)
from ..builder.project import (
    _BUILDER_SAVE_LOCK,
    _SCENE_ASSET_NAME,
    _delete_builder_project,
    _load_builder_session,
    _load_model_defaults,
    _new_builder_project,
    _prepare_builder_project_export,
    _renumber_scene_assets_after_insert,
    _renumber_scene_assets_after_removal,
    _save_builder_project_as,
    _save_builder_session,
    _save_canonical_full_lyrics,
)
from ..builder.timeline import (
    TimelineJournal,
    close_all_base_timeline_gaps,
    close_base_timeline_gap,
    has_locked_video,
    move_scene_timing,
    normalize_segments,
    parse_bulk_scenes,
    recover_pending_journal,
    renumber_generic_base_scene_labels,
    resize_scene_timing,
    rewrite_renamed_scene_paths,
    shift_segment_timing,
    snap_to_beat,
    sort_segments,
    validate_timeline_consistency,
)
from ..minimax.latent_manager import SceneLatentManager
from ..minimax.scene_inputs import MAX_SCENE_REFERENCES, reference_choices, validate_reference_keys
from ..minimax.settings_payload import (
    apply_minimax_h3_settings_patch,
    minimax_h3_settings_for_scene,
    validate_minimax_h3_patch,
)
from ..minimax.prompt_assembly import (
    assemble_minimax_h3_prompt,
    build_minimax_prompt_context,
    effective_mode as effective_minimax_mode,
    validate_minimax_h3_prompt,
)

from ..builder import timeline_markers as markers_service
from ..core.atomic_write import atomic_write_text
from ..storyboard import persistence as storyboard_store
from ..storyboard import scene_card_fields as card_fields
from ..storyboard import session_sync

from .errors import (
    NotSupportedForModeError,
    ProjectNotFoundError,
    RevisionConflictError,
    SceneNotFoundError,
    SettingsInvalidError,
    TimelineNoteNotFoundError,
    ValidationError,
)
from .paths import get_project_id, resolve_project_folder
from .project_events import notify_project_changed
from .schemas import extract_effective_settings, validate_settings_patch


def _generate_scene_id() -> str:
    """Generate a unique segment ID conforming to the seg_<hex> standard."""
    return f"seg_{uuid.uuid4().hex[:12]}"


def _get_active_session_and_folder(project_id: str) -> tuple:
    folder = resolve_project_folder(project_id)
    recover_pending_journal(folder)
    load_result = _load_builder_session(folder)
    session = load_result.get("session")
    if not isinstance(session, dict):
        raise ProjectNotFoundError(project_id)
    return folder, session


def _persist_session(folder: str, session: Dict[str, Any], change: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Persist session changes through _save_builder_session with correct payload and revision.

    Open Video Builder windows are told about the save (``project_events``); ``change`` says what changed
    so they can merge it instead of reloading the whole project.
    """
    # The UI counts saves in builder_save_revision while the server counts them in
    # revision, and the two can drift apart. Stay above both so this save is never
    # mistaken for a stale snapshot and dropped.
    current_rev = max(int(session.get("revision") or 0), int(session.get("builder_save_revision") or 0))
    next_rev = current_rev + 1
    session["revision"] = next_rev
    # An open Video Builder window numbers its next save one above its last. Leave this number one higher still, so that save is
    # refused as stale (the server accepts a save that equals the saved number) until the window has reloaded, and does not
    # overwrite this edit with its older snapshot.
    session["builder_save_revision"] = next_rev + 1
    session["project_folder"] = folder
    payload = {
        "project_folder": folder,
        "session": session,
        "audio_path": session.get("audio_path", ""),
        "project_name": session.get("project_name", ""),
    }
    result = _save_builder_session(payload)
    if isinstance(result, dict) and result.get("stale"):
        # Never report success for a write the server discarded.
        raise RevisionConflictError(int(result.get("current_revision") or 0), int(next_rev))
    saved = result.get("session") if isinstance(result, dict) and isinstance(result.get("session"), dict) else session
    notify_project_changed(folder, saved, change)
    return result


def scene_field_change(scene_id: str, segment_keys: List[str], card_keys: Optional[List[str]] = None) -> Dict[str, Any]:
    """A ``scene_fields`` change notice for one scene (see ``project_events``)."""
    return {
        "kind": "scene_fields",
        "scenes": {str(scene_id): {"segment": sorted(segment_keys), "card": sorted(card_keys or []), "references": []}},
        "storyboard": bool(card_keys),
    }


# ==============================================================================
# 1. Scene CRUD and Structural Mutations (Section 15.4, 15.6)
# ==============================================================================

def create_scene(
    project_id: str,
    position: str = "append",
    ref_scene_id: Optional[str] = None,
    duration: float = 4.0,
    label: str = "",
    t2i_prompt: str = "",
    i2v_prompt: str = "",
    notes: str = "",
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Create a new scene with file slot reservation, renumbering, and transaction journaling (Section 15.4 T1, T2, T3, 15.6)."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        segments = session.setdefault("segments", [])
        sort_segments(segments)

        pos = str(position or "append").lower()
        dur = max(0.1, float(duration or 4.0))

        insert_idx = len(segments)
        start_time = 0.0

        if segments:
            last_end = float(segments[-1].get("end", 0.0) or 0.0)
            start_time = last_end

        if pos in ("before", "after") and ref_scene_id:
            ref_idx = next((i for i, s in enumerate(segments) if s.get("id") == ref_scene_id or str(i + 1) == str(ref_scene_id)), -1)
            if ref_idx < 0:
                raise SceneNotFoundError(ref_scene_id, project_id)

            if pos == "before":
                insert_idx = ref_idx
                start_time = float(segments[ref_idx].get("start", 0.0) or 0.0)
            else:
                insert_idx = ref_idx + 1
                start_time = float(segments[ref_idx].get("end", 0.0) or 0.0)

        slot_number = insert_idx + 1
        renamed = []

        journal = TimelineJournal(folder, "create_scene")
        journal.start()
        try:
            if insert_idx < len(segments):
                renamed = _renumber_scene_assets_after_insert(folder, slot_number)
                journal.record_renames(renamed)
                rewrite_renamed_scene_paths(session, renamed)

            new_scene = {
                "id": _generate_scene_id(),
                "label": label or f"Scene {slot_number}",
                "start": round(start_time, 4),
                "end": round(start_time + dur, 4),
                "t2i_prompt": t2i_prompt,
                "i2v_prompt": i2v_prompt,
                "notes": notes,
                "source": "inserted",
            }

            if insert_idx < len(segments):
                for s in segments[insert_idx:]:
                    shift_segment_timing(s, dur)

            segments.insert(insert_idx, new_scene)
            renumber_generic_base_scene_labels(segments)

            save_result = _persist_session(folder, session)
            journal.commit()

            return {
                "scene": new_scene,
                "renamed": renamed,
                "revision": save_result.get("revision", current_rev + 1),
            }
        except Exception:
            journal.rollback()
            raise


def delete_scene(
    project_id: str,
    scene_id: str,
    ripple: bool = True,
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Delete a scene, renumber later scene files down by 1, and ripple close the timeline gap (T4, 15.6)."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        segments = session.setdefault("segments", [])
        sort_segments(segments)

        target_idx = next((i for i, s in enumerate(segments) if s.get("id") == scene_id or str(i + 1) == str(scene_id)), -1)
        if target_idx < 0:
            raise SceneNotFoundError(scene_id, project_id)

        target_scene = segments[target_idx]
        slot_number = target_idx + 1
        start_time = float(target_scene.get("start", 0.0) or 0.0)
        end_time = float(target_scene.get("end", 0.0) or 0.0)

        journal = TimelineJournal(folder, "delete_scene")
        journal.start()
        try:
            renamed = _renumber_scene_assets_after_removal(folder, slot_number)
            journal.record_renames(renamed)
            rewrite_renamed_scene_paths(session, renamed)

            segments.pop(target_idx)

            if ripple:
                close_base_timeline_gap(segments, session.get("overlay_segments"), start_time, end_time)

            renumber_generic_base_scene_labels(segments)
            save_result = _persist_session(folder, session)
            journal.commit()

            return {
                "deleted_scene_id": target_scene.get("id"),
                "renamed": renamed,
                "revision": save_result.get("revision", current_rev + 1),
            }
        except Exception:
            journal.rollback()
            raise


def split_scene(
    project_id: str,
    scene_id: str,
    at_time: float,
    clear_right_media: bool = True,
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Split a base scene at a specified timestamp into two scenes (Section 15.4 T7, 15.6)."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        segments = session.setdefault("segments", [])
        sort_segments(segments)

        idx = next((i for i, s in enumerate(segments) if s.get("id") == scene_id or str(i + 1) == str(scene_id)), -1)
        if idx < 0:
            raise SceneNotFoundError(scene_id, project_id)

        left = segments[idx]
        if has_locked_video(left):
            raise ValidationError("Scene has rendered video. Clear or trim video before splitting.")

        start = float(left.get("start", 0.0) or 0.0)
        end = float(left.get("end", start) or start)
        t = float(at_time)

        if t < start + 0.05 or t > end - 0.05:
            raise ValidationError(f"Split time {t}s must be between {start + 0.05}s and {end - 0.05}s.")

        slot_number = idx + 2
        renamed = []

        journal = TimelineJournal(folder, "split_scene")
        journal.start()
        try:
            if slot_number <= len(segments):
                renamed = _renumber_scene_assets_after_insert(folder, slot_number)
                journal.record_renames(renamed)
                rewrite_renamed_scene_paths(session, renamed)

            left["end"] = round(t, 4)

            right = dict(left)
            right["id"] = _generate_scene_id()
            right["start"] = round(t, 4)
            right["end"] = round(end, 4)
            right["source"] = "split"

            # Each half keeps the lyrics sung during its own part of the scene.
            if str(left.get("lyric_text") or "").strip():
                left_text, right_text = split_lyric_text(left.get("lyric_text"), (t - start) / max(end - start, 0.01))
                left["lyric_text"], right["lyric_text"] = left_text, right_text
                left["lyric_no_lip_sync"] = is_instrumental_lyric_text(left_text)
                right["lyric_no_lip_sync"] = is_instrumental_lyric_text(right_text)

            if clear_right_media:
                right.pop("approved_image_path", None)
                right.pop("video_path", None)
                right.pop("video_output", None)
                right.pop("video_status", None)
                right.pop("image_history", None)
                right.pop("video_history", None)
                right["video_status"] = "none"

            segments.insert(idx + 1, right)
            renumber_generic_base_scene_labels(segments)

            save_result = _persist_session(folder, session)
            journal.commit()

            return {
                "left_scene": left,
                "right_scene": right,
                "renamed": renamed,
                "revision": save_result.get("revision", current_rev + 1),
            }
        except Exception:
            journal.rollback()
            raise


def merge_scenes(
    project_id: str,
    scene_id: str,
    with_direction: str = "next",
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Merge two adjacent base scenes without video into one (Section 15.4 T9, 15.6)."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        segments = session.setdefault("segments", [])
        sort_segments(segments)

        target_idx = next((i for i, s in enumerate(segments) if s.get("id") == scene_id or str(i + 1) == str(scene_id)), -1)
        if target_idx < 0:
            raise SceneNotFoundError(scene_id, project_id)

        direction = str(with_direction or "next").lower()
        if direction == "next":
            left_idx = target_idx
            right_idx = target_idx + 1
        elif direction == "previous":
            left_idx = target_idx - 1
            right_idx = target_idx
        else:
            raise ValidationError(f"Invalid merge direction '{with_direction}'. Must be 'next' or 'previous'.")

        if left_idx < 0 or right_idx >= len(segments):
            raise ValidationError(f"Cannot merge scene {scene_id} with {direction}: no adjacent neighbor.")

        left = segments[left_idx]
        right = segments[right_idx]

        if has_locked_video(left) or has_locked_video(right):
            raise ValidationError("Cannot merge scenes: one or both scenes already have rendered video.")

        slot_number = right_idx + 1
        journal = TimelineJournal(folder, "merge_scenes")
        journal.start()
        try:
            renamed = _renumber_scene_assets_after_removal(folder, slot_number)
            journal.record_renames(renamed)
            rewrite_renamed_scene_paths(session, renamed)

            left["start"] = min(float(left.get("start", 0.0) or 0.0), float(right.get("start", 0.0) or 0.0))
            left["end"] = max(float(left.get("end", 0.0) or 0.0), float(right.get("end", 0.0) or 0.0))

            notes_parts = [str(left.get("notes") or "").strip(), str(right.get("notes") or "").strip()]
            left["notes"] = "\n\n".join(p for p in notes_parts if p)
            if str(left.get("lyric_text") or "").strip() or str(right.get("lyric_text") or "").strip():
                left["lyric_text"] = merge_lyric_text(left.get("lyric_text"), right.get("lyric_text"))
                left["lyric_no_lip_sync"] = is_instrumental_lyric_text(left["lyric_text"])
            note_parts = [str(left.get("timeline_note") or "").strip(), str(right.get("timeline_note") or "").strip()]
            left["timeline_note"] = "\n".join(p for p in note_parts if p)

            segments.pop(right_idx)
            renumber_generic_base_scene_labels(segments)

            save_result = _persist_session(folder, session)
            journal.commit()

            return {
                "merged_scene": left,
                "renamed": renamed,
                "revision": save_result.get("revision", current_rev + 1),
            }
        except Exception:
            journal.rollback()
            raise


def move_scene(
    project_id: str,
    scene_id: str,
    start_time: float,
    ripple: bool = False,
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Move scene start boundary (Section 15.4 T10)."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        segments = session.setdefault("segments", [])
        res = move_scene_timing(segments, scene_id, start_time, ripple=ripple)
        save_result = _persist_session(folder, session)
        return {
            "scene": res["scene"],
            "delta": res["delta"],
            "revision": save_result.get("revision", current_rev + 1),
        }


def resize_scene(
    project_id: str,
    scene_id: str,
    duration: Optional[float] = None,
    end_time: Optional[float] = None,
    ripple: bool = False,
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Resize scene duration or end boundary (Section 15.4 T10)."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        segments = session.setdefault("segments", [])
        res = resize_scene_timing(segments, scene_id, new_duration=duration, new_end=end_time, ripple=ripple)
        save_result = _persist_session(folder, session)
        return {
            "scene": res["scene"],
            "delta": res["delta"],
            "revision": save_result.get("revision", current_rev + 1),
        }


# Scene fields PATCH /scenes/{id} can change. Anything else is rejected, so a request can never report
# success while silently saving nothing. Scene-card fields (notes, camera, performance, references, ...) are
# listed in ``storyboard/scene_card_fields.py`` and are saved on both the timeline and the Storyboard card.
_SCENE_PATCH_TEXT_FIELDS = (
    "t2i_prompt",
    "i2v_prompt",
    "enhance_prompt",
    "minimax_h3_prompt",
    "minimax_h3_i2v_frame_mode",
    "first_last_frame_end_image_path",
    "minimax_h3_continuation_direction",
    "flux_prompt",
    "nb_prompt",
    "flow_gpt_prompt",
    "ernie_t2i_prompt",
    "video_path",
    "video_output",
    "video_status",
    "approved_image_path",
    "audio_path",
    "custom_audio_path",
)
_SCENE_PATCH_NUMBER_FIELDS = ("start", "end")
# A number, or null to go back to the default (0.5 s). It is kept between 0.5 s and half of the scene when it is used.
_SCENE_PATCH_OPTIONAL_NUMBER_FIELDS = ("minimax_h3_continuation_start_seconds",)
_SCENE_PATCH_ECHOED_FIELDS = ("id",)  # clients often send back what they read; the id cannot change
_PROMPT_KEYS = ("t2i_prompt", "i2v_prompt", "minimax_h3_prompt", "minimax_h3_pass2_prompt")


def _supported_scene_fields() -> List[str]:
    return sorted(
        set(_SCENE_PATCH_TEXT_FIELDS) | set(_SCENE_PATCH_NUMBER_FIELDS)
        | set(_SCENE_PATCH_OPTIONAL_NUMBER_FIELDS) | set(card_fields.field_names())
    )


def _unsupported_scene_fields(patch: Dict[str, Any]) -> List[str]:
    known = set(_supported_scene_fields()) | set(_SCENE_PATCH_ECHOED_FIELDS)
    return sorted(
        key for key in patch
        if key not in known and not (key.startswith("use_scene_") or key.endswith("_settings"))
    )


def _apply_scene_references(session: Dict[str, Any], scene_id: str, values: Dict[str, Any]) -> List[str]:
    """Map the scene's characters (``subject_ids``) and location (``location_id``) like the Reference Builder.

    An empty list or empty id is saved as an explicit "none" for this scene, so it does not fall back to an
    older number-keyed mapping. Returns the scene maps that changed ("subjects", "locations").
    """
    refs = session.setdefault("flux_reference_builder", {})
    changed = []
    for name, api_name, list_key, switch in (
        ("subject_ids", "subjects", "subjects", "use_subject_reference"),
        ("location_id", "locations", "locations", "use_location_references"),
    ):
        if name not in values:
            continue
        known = {str(item.get("id")) for item in refs.get(list_key) or [] if isinstance(item, dict)}
        wanted = values[name] if name == "subject_ids" else ([values[name]] if values[name] else [])
        unknown = [item for item in wanted if item not in known]
        if unknown:
            raise ValidationError(
                f"Unknown {list_key[:-1]} id{'s' if len(unknown) > 1 else ''}: {', '.join(unknown)}. "
                f"Known: {', '.join(sorted(known)) or 'none'}."
            )
        scene_map = _reference_map(session, api_name)
        new_value = list(values[name]) if name == "subject_ids" else values[name]
        if scene_map.get(scene_id) != new_value:
            scene_map[scene_id] = new_value
            changed.append(api_name)
        refs[switch] = bool(refs.get(list_key) or any(scene_map.values()))
    return changed


def _storyboard_card_updates(session: Dict[str, Any], scene: Dict[str, Any], values: Dict[str, Any],
                             legacy: Dict[str, Any], references_changed: List[str]) -> Dict[str, Any]:
    """Storyboard card keys to write for a scene patch, keyed by card field."""
    updates: Dict[str, Any] = {}
    plain = {name: value for name, value in values.items() if name not in ("subject_ids", "location_id")}
    card = {}
    card_fields.apply_to_card(card, plain)
    updates.update(card)
    engine = session_sync.video_engine(session)
    if any(key in legacy for key in ("t2i_prompt", "flux_prompt", "nb_prompt", "flow_gpt_prompt", "ernie_t2i_prompt")):
        # The card shows the prompt the Builder picks for the project's image model.
        updates["image_prompt"] = session_sync.storyboard_prompt_for_segment(scene, session_sync.image_mode(session))
    prompt_key, origin_key = card_fields.video_prompt_keys(engine)
    if prompt_key in legacy:
        updates["video_prompt"] = str(scene.get(prompt_key) or "")
        updates["video_prompt_origin"] = "gemma" if str(scene.get(origin_key) or "").lower() == "gemma" else "manual"
    if references_changed or "no_character_present" in values:
        fresh = next((c for c in session_sync.scene_cards(session) if c["id"] == scene.get("id")), None)
        if fresh:
            for key in ("subject_refs", "subjects", "location_ref", "setting"):
                updates[key] = fresh[key]
    return updates


def _write_storyboard_card(folder: str, session: Dict[str, Any], scene_id: str, updates: Dict[str, Any],
                           card_only: List[str]) -> tuple:
    """Save the card changes into ``storyboard.json``. Returns (changed card keys, undo).

    Without a saved Storyboard nothing is written unless a field only the card stores is set; the Storyboard
    then starts from the timeline, as it does when it opens. A card the user deleted from the Storyboard stays
    deleted, and setting a card-only field on it is an error.
    """
    if not updates:
        return [], None
    saved = storyboard_store._load_storyboard({"project_folder": folder})
    exists = bool(saved.get("exists"))
    if not exists and not card_only:
        return [], None
    if exists:
        storyboard = {key: value for key, value in saved.items() if key not in ("path", "exists")}
    else:
        storyboard = session_sync.merge_storyboard(None, session)
    scenes = storyboard.setdefault("scenes", [])
    card = next((item for item in scenes if isinstance(item, dict) and item.get("id") == scene_id), None)
    if card is None:
        source_ids = storyboard.get("source_scene_ids")
        if isinstance(source_ids, list) and scene_id in source_ids:
            if card_only:
                raise ValidationError(
                    f"Scene {scene_id} was removed from the Storyboard, so {', '.join(card_only)} cannot be saved "
                    "on its card. The timeline fields were not changed either."
                )
            return [], None
        card = next((dict(c) for c in session_sync.scene_cards(session) if c["id"] == scene_id), None)
        if card is None:
            return [], None
        card["status"] = session_sync.video_prompt_status(card)
        scenes.append(card)
        storyboard["source_scene_ids"] = list(source_ids or []) + [scene_id]
    before = copy.deepcopy(card)
    card.update(copy.deepcopy(updates))
    # A timeline scene's card uses the project's engine (the Storyboard sets it when it opens); an LTX card
    # would get LTX facial wording added to its video prompt on save.
    card["project_video_engine"] = session_sync.video_engine(session)
    if "video_prompt" in updates:
        card["status"] = session_sync.video_prompt_status(card, str(before.get("status") or ""))
    changed = sorted(key for key in set(before) | set(card) if before.get(key) != card.get(key))
    if not changed and exists:
        return [], None
    path = saved.get("path") or ""
    previous = None
    if exists and path and os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as handle:
            previous = handle.read()
    storyboard_store._save_storyboard({"project_folder": folder, "storyboard": storyboard})

    def undo() -> None:
        if previous is not None:
            atomic_write_text(path, previous)
        elif path and os.path.isfile(path):
            os.remove(path)

    return changed, undo


def _validate_scene_minimax_h3_patch(legacy: Dict[str, Any]) -> None:
    """Check a scene's ``use_scene_minimax_h3_settings`` / ``minimax_h3_settings`` against the Builder's allowed values."""
    if "use_scene_minimax_h3_settings" in legacy and not isinstance(legacy["use_scene_minimax_h3_settings"], bool):
        raise ValidationError("use_scene_minimax_h3_settings must be true or false.")
    if "minimax_h3_settings" not in legacy:
        return
    value = legacy["minimax_h3_settings"]
    if value is None:
        return
    if not isinstance(value, dict):
        raise ValidationError("minimax_h3_settings must be an object of MiniMax H3 settings, or null.")
    problems = validate_minimax_h3_patch(value)
    if problems:
        detail = "; ".join(f"minimax_h3_settings.{key}: {problem}" for key, problem in problems.items())
        raise ValidationError(
            f"Invalid scene MiniMax H3 settings: {detail}. See GET /settings/minimax-h3/schema.",
            details={"invalid_fields": {f"minimax_h3_settings.{key}": problem for key, problem in problems.items()}},
        )


def patch_scene(
    project_id: str,
    scene_id: str,
    patch: Dict[str, Any],
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Merge-patch scene fields (prompts, scene-card fields, timing, overrides) and mark latents dirty on edits.

    Scene-card fields are written with the Builder's keys on the timeline segment and, when the project has a
    saved Storyboard (or a field only the card stores is set), on the Storyboard card too. Unsupported fields
    raise a ValidationError that lists what can be changed; nothing is saved then.
    """
    if not isinstance(patch, dict):
        raise ValidationError("The scene patch must be a JSON object.")
    if "minimax_h3_i2v_frame_mode" in patch and patch["minimax_h3_i2v_frame_mode"] not in ("normal", "flf", "", None):
        raise ValidationError("minimax_h3_i2v_frame_mode must be normal or flf.")
    try:
        values, legacy = card_fields.parse_scene_card_patch(patch)
    except card_fields.SceneCardFieldError as exc:
        raise ValidationError(str(exc)) from None
    unsupported = _unsupported_scene_fields(legacy)
    if unsupported:
        raise ValidationError(
            f"Unsupported scene field{'s' if len(unsupported) > 1 else ''}: {', '.join(unsupported)}. "
            f"Supported fields: {', '.join(_supported_scene_fields())}, plus use_scene_* and *_settings. "
            "POST /scenes/bulk with op=patch can write other fields."
        )
    _validate_scene_minimax_h3_patch(legacy)
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        segments = session.setdefault("segments", [])
        sort_segments(segments)

        idx = next((i for i, s in enumerate(segments) if s.get("id") == scene_id or str(i + 1) == str(scene_id)), -1)
        if idx < 0:
            raise SceneNotFoundError(scene_id, project_id)

        scene = segments[idx]
        slot_number = idx + 1
        resolved_id = str(scene.get("id") or scene_id)
        before = copy.deepcopy(scene)

        for key in _SCENE_PATCH_TEXT_FIELDS:
            if key in legacy:
                scene[key] = str(legacy[key] or "")

        for key in _SCENE_PATCH_NUMBER_FIELDS:
            if key in legacy:
                scene[key] = float(legacy[key])

        for key in _SCENE_PATCH_OPTIONAL_NUMBER_FIELDS:
            if key in legacy:
                value = legacy[key]
                if value is None or value == "":
                    scene[key] = None
                    continue
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    raise ValidationError(f"{key} must be a number of seconds, or null for the default.")
                if number != number or number in (float("inf"), float("-inf")) or number < 0:
                    raise ValidationError(f"{key} must be a number of seconds that is 0 or more, or null for the default.")
                scene[key] = round(number, 2)

        references_changed = _apply_scene_references(session, resolved_id, values)
        card_fields.apply_to_segment(
            scene,
            {name: value for name, value in values.items() if name not in ("subject_ids", "location_id")},
            video_engine=session_sync.video_engine(session),
            image_mode=session_sync.image_mode(session),
        )

        # Same as editing the lyric in the Builder: the scene is marked instrumental from its text.
        if "lyric_text" in values and "lyric_no_lip_sync" not in values:
            scene["lyric_no_lip_sync"] = is_instrumental_lyric_text(scene.get("lyric_text"))

        for key, val in legacy.items():
            if key == "minimax_h3_settings" and isinstance(val, dict):
                project_mode = (session.get("minimax_h3_settings") or {}).get("video_mode")
                scene[key] = apply_minimax_h3_settings_patch(
                    scene.get(key), val, scene.get("minimax_h3_mode") or project_mode,
                )
            elif key.startswith("use_scene_") or key.endswith("_settings"):
                scene[key] = val

        prompt_changed = any(str(before.get(key) or "") != str(scene.get(key) or "") for key in _PROMPT_KEYS)
        old_dur = float(before.get("end", 0.0) or 0.0) - float(before.get("start", 0.0) or 0.0)
        new_dur = float(scene.get("end", 0.0) or 0.0) - float(scene.get("start", 0.0) or 0.0)
        duration_changed = abs(old_dur - new_dur) > 0.05

        if prompt_changed or duration_changed:
            try:
                SceneLatentManager.mark_dirty(folder, slot_number)
            except Exception:
                pass

        if "start" in legacy or "end" in legacy:
            normalize_segments(segments, active_index=idx)

        segment_changed = sorted(key for key in set(before) | set(scene) if before.get(key) != scene.get(key))
        card_updates = _storyboard_card_updates(session, scene, values, legacy, references_changed)
        card_changed, undo_card = _write_storyboard_card(
            folder, session, resolved_id, card_updates, card_fields.card_only_names(values)
        )
        timing_changed = "start" in legacy or "end" in legacy
        change = {
            "kind": "project" if timing_changed else "scene_fields",
            "scenes": {resolved_id: {
                "segment": segment_changed, "card": card_changed, "references": references_changed,
            }},
            "storyboard": bool(card_changed),
        }
        try:
            save_result = _persist_session(folder, session, change)
        except Exception:
            if undo_card:
                undo_card()
            raise
        return {
            "scene": scene,
            "storyboard_card": card_changed,
            "revision": save_result.get("revision", current_rev + 1),
        }


def bulk_scene_operations(
    project_id: str,
    operations: List[Dict[str, Any]],
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute a batch of scene mutations atomically in one write (Section 6.4).

    Each operation is ``{"op": "move" | "resize" | "patch", "scene_id": id or timeline number, ...}``. A malformed
    operation or an unknown scene fails the whole batch and nothing is saved.
    """
    from .scene_audio import find_scene

    if not isinstance(operations, list) or not operations:
        raise ValidationError("operations must be a non-empty list of {op, scene_id, ...} objects.")
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        segments = session.setdefault("segments", [])
        applied = 0
        for position, op in enumerate(operations):
            where = f"operations[{position}]"
            if not isinstance(op, dict):
                raise ValidationError(f"{where} must be an object like {{\"op\": \"patch\", \"scene_id\": \"11\", \"fields\": {{...}}}}.")
            op_type = op.get("op") or op.get("action")
            if op_type not in ("move", "resize", "patch"):
                raise ValidationError(f"{where} needs \"op\" set to move, resize or patch (got {op_type!r}).")
            if op.get("scene_id") in (None, ""):
                raise ValidationError(f"{where} ({op_type}) needs scene_id: a scene id or its number on the timeline.")
            scene = find_scene(session, op["scene_id"])
            if scene is None:
                raise SceneNotFoundError(str(op["scene_id"]), project_id)
            scene_id = scene["id"]
            if op_type == "move":
                if op.get("start") is None:
                    raise ValidationError(f"{where} (move) needs start, in seconds.")
                move_scene_timing(segments, scene_id, float(op["start"]), ripple=bool(op.get("ripple", False)))
            elif op_type == "resize":
                if op.get("duration") is None and op.get("end") is None:
                    raise ValidationError(f"{where} (resize) needs duration or end, in seconds.")
                resize_scene_timing(
                    segments,
                    scene_id,
                    new_duration=op.get("duration"),
                    new_end=op.get("end"),
                    ripple=bool(op.get("ripple", False)),
                )
            else:
                fields = op.get("fields")
                if not isinstance(fields, dict) or not fields:
                    raise ValidationError(f"{where} (patch) needs fields: an object of scene fields to set.")
                for k, v in fields.items():
                    scene[k] = v
                if "lyric_text" in fields and "lyric_no_lip_sync" not in fields:
                    scene["lyric_no_lip_sync"] = is_instrumental_lyric_text(scene.get("lyric_text"))
            applied += 1

        save_result = _persist_session(folder, session)
        return {
            "applied_operations": applied,
            "revision": save_result.get("revision", current_rev + 1),
        }


# ==============================================================================
# 2. Timeline Batch Operations (Section 15.4 T13, T14, T15, T16)
# ==============================================================================

def timeline_close_gaps(project_id: str) -> Dict[str, Any]:
    """Close all gaps between base scenes (T15)."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        segments = session.setdefault("segments", [])
        overlays = session.setdefault("overlay_segments", [])

        removed = close_all_base_timeline_gaps(segments, overlays)
        save_result = _persist_session(folder, session)
        return {
            "removed_duration": removed,
            "revision": save_result.get("revision", 1),
        }


def enforce_scene_lengths_on_project(
    project_id: str,
    min_scene_seconds: float,
    max_scene_seconds: float,
    dry_run: bool = False,
    max_edits: int = 400,
) -> Dict[str, Any]:
    """Merge scenes shorter than ``min`` and cut scenes longer than ``max``, using the transactional edits.

    Long scenes are split into equal parts (a 12 s scene becomes 6 s + 6 s) and their lyrics are divided
    between the parts. Short scenes are merged into the neighbor that gives the shorter result. Scenes
    with rendered video are left alone and reported. ``dry_run`` returns the edits without making them.
    """
    edits: List[Dict[str, Any]] = []
    _folder, session = _get_active_session_and_folder(project_id)
    scenes_before = len(session.get("segments") or [])
    working = [dict(s) for s in session.get("segments") or []] if dry_run else None

    for _ in range(max(1, int(max_edits))):
        if dry_run:
            locked = {s.get("id") for s in working if has_locked_video(s)}
            fix = next_length_fix(working, min_scene_seconds, max_scene_seconds, locked)
            if fix is None:
                break
            apply_length_fix(working, fix)
        else:
            _folder, session = _get_active_session_and_folder(project_id)
            segments = session.get("segments") or []
            locked = {s.get("id") for s in segments if has_locked_video(s)}
            fix = next_length_fix(segments, min_scene_seconds, max_scene_seconds, locked)
            if fix is None:
                break
            if fix["op"] == "split":
                split_scene(project_id, fix["scene_id"], fix["at_time"])
            else:
                merge_scenes(project_id, fix["scene_id"], with_direction=fix["with"])
        edits.append(fix)
    else:
        raise ValidationError(f"Stopped after {max_edits} edits without reaching the limits; check the minimum and maximum.")

    final = working if dry_run else (_get_active_session_and_folder(project_id)[1].get("segments") or [])
    locked_ids = {s.get("id") for s in final if has_locked_video(s)}
    lengths = [float(s.get("end", 0)) - float(s.get("start", 0)) for s in final]
    still_outside = [
        {"scene_id": s.get("id"), "seconds": round(float(s["end"]) - float(s["start"]), 2), "reason": "has rendered video" if s.get("id") in locked_ids else "no valid edit"}
        for s in final
        if (float(s["end"]) - float(s["start"]) > float(max_scene_seconds) + 0.01
            or (len(final) > 1 and float(s["end"]) - float(s["start"]) < float(min_scene_seconds) - 0.01))
    ]
    return {
        "dry_run": bool(dry_run),
        "splits": sum(1 for e in edits if e["op"] == "split"),
        "merges": sum(1 for e in edits if e["op"] == "merge"),
        "scenes_before": scenes_before,
        "scenes_after": len(final),
        "shortest_seconds": round(min(lengths), 2) if lengths else None,
        "longest_seconds": round(max(lengths), 2) if lengths else None,
        "still_outside_limits": still_outside,
    }


_SNAP_SCOPES = ("edge", "all", "all_starts")


def timeline_snap(
    project_id: str,
    scope: str = "edge",
    scene_id: Optional[str] = None,
    edge: str = "start",
) -> Dict[str, Any]:
    """Snap scene boundaries to nearest beats (Section 15.4 T13, T14).

    ``scope`` is ``edge`` (one edge of ``scene_id``) or ``all`` (every scene start, which is also the end of the scene before it;
    ``all_starts`` is the same). A boundary only moves when a beat is within ``snap_to_beat``'s tolerance. ``moved`` counts the
    scenes whose start or end changed.
    """
    if scope not in _SNAP_SCOPES:
        raise ValidationError(f"Unknown snap scope '{scope}'. Supported: {', '.join(_SNAP_SCOPES)}.", details={"supported": list(_SNAP_SCOPES)})
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        segments = session.setdefault("segments", [])
        beats = _session_beats(session)
        if not beats:
            raise ValidationError("No beats loaded in project. Analyze audio first.")

        before = {id(s): (s.get("start"), s.get("end")) for s in segments}
        if scope == "edge":
            idx = next((i for i, s in enumerate(segments) if s.get("id") == scene_id or str(i + 1) == str(scene_id)), 0)
            if idx < len(segments):
                scene = segments[idx]
                target_key = "start" if edge == "start" else "end"
                scene[target_key] = snap_to_beat(float(scene.get(target_key, 0.0) or 0.0), beats)
                normalize_segments(segments, active_index=idx)
        else:
            # Snap one start at a time and settle it straight away: the settling puts the previous scene's end on the new start,
            # so settling once after all of them would put every start back where it was.
            for i in range(1, len(segments)):
                if has_locked_video(segments[i]):
                    continue
                segments[i]["start"] = snap_to_beat(float(segments[i].get("start", 0.0) or 0.0), beats)
                normalize_segments(segments, active_index=i)

        moved = sum(1 for s in segments if before.get(id(s)) != (s.get("start"), s.get("end")))
        save_result = _persist_session(folder, session)
        return {
            "snapped": True,
            "moved": moved,
            "revision": save_result.get("revision", 1),
        }


def _bulk_scene(start: float, end: float, lyric: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    scene: Dict[str, Any] = {"id": _generate_scene_id(), "start": start, "end": end, "source": "manual"}
    for key in ("lyric_text", "lyric_no_lip_sync", "lyric_singers"):
        if lyric and key in lyric:
            scene[key] = lyric[key]
    return scene


def timeline_bulk(
    project_id: str,
    text: str,
    mode: str = "durations",
    action: str = "replace",
    append_start: float = 0.0,
    clear_media: bool = False,
) -> Dict[str, Any]:
    """Apply bulk timings from text (Section 15.4 T16).

    A line can end with the words for its scene (``12.5 --> 16.0 Hello darkness``). When ``action`` is
    ``replace`` and no line carries words, the lyrics of the scenes being replaced move onto the new
    scenes by time, so replacing the timeline no longer wipes them.
    """
    parsed = parse_bulk_scenes(text, mode=mode)
    if not parsed:
        raise ValidationError("No valid timing lines found in input.")
    if action not in ("replace", "append"):
        raise ValidationError("action must be 'replace' or 'append'.")

    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        segments = session.setdefault("segments", [])

        explicit_lyrics = any(item.get("lyric_text") for item in parsed)
        lyrics_source = "from_text" if explicit_lyrics else "none"
        lyric_fields: List[Dict[str, Any]] = [{} for _ in parsed]
        if explicit_lyrics:
            for index, item in enumerate(parsed):
                if item.get("lyric_text"):
                    lyric_fields[index] = {
                        "lyric_text": item["lyric_text"],
                        "lyric_no_lip_sync": is_instrumental_lyric_text(item["lyric_text"]),
                    }

        new_segments: List[Dict[str, Any]] = []
        if action == "replace":
            if not explicit_lyrics and any(str(s.get("lyric_text") or "").strip() for s in segments):
                lyric_fields = carry_lyrics_over(segments, [(item["start"], item["end"]) for item in parsed])
                lyrics_source = "carried_over" if any(lyric_fields) else "none"
            for item, lyric in zip(parsed, lyric_fields):
                new_segments.append(_bulk_scene(item["start"], item["end"], lyric))
            session["segments"] = new_segments
            session["timing_frozen"] = False
        else:
            start_cursor = float(append_start) if append_start > 0 else (float(segments[-1]["end"]) if segments else 0.0)
            for item, lyric in zip(parsed, lyric_fields):
                dur = item["end"] - item["start"]
                new_segments.append(_bulk_scene(round(start_cursor, 4), round(start_cursor + dur, 4), lyric))
                start_cursor += dur
            segments.extend(new_segments)

        renumber_generic_base_scene_labels(session["segments"])
        save_result = _persist_session(folder, session)
        return {
            "scene_count": len(session["segments"]),
            "scenes_with_lyrics": sum(1 for scene in new_segments if str(scene.get("lyric_text") or "").strip()),
            "lyrics": lyrics_source,
            "revision": save_result.get("revision", 1),
        }


# ==============================================================================
# 2b. Timed Timeline Notes (the Builder's "+ Timeline Note" markers)
# ==============================================================================

def _timeline_note_view(marker: Dict[str, Any], segments: List[Dict[str, Any]]) -> Dict[str, Any]:
    """A saved note plus the scenes it overlaps (the scenes Story Arc planning applies it to)."""
    return {**marker, "scene_ids": markers_service.overlapping_scene_ids(marker, segments)}


def list_timeline_notes(project_id: str) -> Dict[str, Any]:
    """The project's timed Timeline Notes, sorted by start time."""
    _folder, session = _get_active_session_and_folder(project_id)
    segments = [s for s in session.get("segments") or [] if isinstance(s, dict)]
    notes = markers_service.normalize_markers(session.get("timeline_markers"))
    return {
        "notes": [_timeline_note_view(marker, segments) for marker in notes],
        "count": len(notes),
        "revision": int(session.get("revision") or session.get("builder_save_revision") or 0),
    }


def _edit_timeline_notes(project_id: str, if_match_revision: Optional[int], edit) -> Dict[str, Any]:
    """Load the notes under the save lock, apply ``edit(notes) -> (note, marker_id)``, save and notify."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)
        notes = markers_service.normalize_markers(session.get("timeline_markers"))
        try:
            note, marker_id = edit(notes, session)
        except markers_service.TimelineMarkerError as exc:
            raise ValidationError(str(exc)) from None
        except KeyError as exc:
            raise TimelineNoteNotFoundError(str(exc.args[0]), project_id) from None
        session["timeline_markers"] = notes
        save_result = _persist_session(folder, session, {"kind": "timeline_markers", "marker_ids": [marker_id]})
        segments = [s for s in session.get("segments") or [] if isinstance(s, dict)]
        return {
            "note": _timeline_note_view(note, segments) if note else None,
            "notes": [_timeline_note_view(marker, segments) for marker in notes],
            "revision": save_result.get("revision", current_rev + 1),
        }


def create_timeline_note(
    project_id: str,
    fields: Dict[str, Any],
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Add a timed note. ``start`` is required; leave ``end`` out (or null) for a point note."""
    def edit(notes, _session):
        note = markers_service.create_marker(notes, fields)
        return note, note["id"]
    return _edit_timeline_notes(project_id, if_match_revision, edit)


def update_timeline_note(project_id: str, note_id: str, fields: Dict[str, Any],
                         if_match_revision: Optional[int] = None) -> Dict[str, Any]:
    """Change only the given fields of a note. ``end: null`` turns a range note into a point note."""
    def edit(notes, _session):
        return markers_service.update_marker(notes, note_id, fields), note_id
    return _edit_timeline_notes(project_id, if_match_revision, edit)


def delete_timeline_note(project_id: str, note_id: str, if_match_revision: Optional[int] = None) -> Dict[str, Any]:
    """Remove a note. The Builder's active-note selection is cleared when it pointed at it."""
    def edit(notes, session):
        removed = markers_service.delete_marker(notes, note_id)
        if session.get("active_timeline_marker_id") == note_id:
            session["active_timeline_marker_id"] = ""
        return removed, note_id
    result = _edit_timeline_notes(project_id, if_match_revision, edit)
    result["deleted"] = result.pop("note")
    return result


# ==============================================================================
# 3. References CRUD & Mapping (Section 6.5, Section 24, T25-T33)
# ==============================================================================

# Reference scene maps the Video Builder keeps inside session["flux_reference_builder"],
# keyed by API name. Older versions of this API wrote subjects/locations at the top level
# of the session, where the UI never reads them, so those are migrated on write.
_REFERENCE_MAP_KEYS = {
    "subjects": "subject_scene_map",
    "locations": "scene_map",
    "ingredients": "ingredients_scene_map",
    "extras": "extra_scene_map",
}


def _reference_map(session: Dict[str, Any], api_name: str) -> Dict[str, Any]:
    """Return the live scene map for ``api_name``, folding in any legacy top-level map."""
    key = _REFERENCE_MAP_KEYS[api_name]
    ref_builder = session.setdefault("flux_reference_builder", {})
    current = ref_builder.setdefault(key, {})
    legacy = session.get(key) if api_name in ("subjects", "locations") else None
    if isinstance(legacy, dict) and legacy:
        for scene_id, value in legacy.items():
            current.setdefault(scene_id, value)
        session.pop(key, None)
    return current


def get_project_references(project_id: str) -> Dict[str, Any]:
    """Get all subjects, locations, and scene mappings for a project."""
    _folder, session = _get_active_session_and_folder(project_id)
    ref_builder = session.get("flux_reference_builder", {})
    return {
        "subjects": ref_builder.get("subjects", []),
        "locations": ref_builder.get("locations", []),
        "scene_mapping": {name: dict(_reference_map(session, name)) for name in _REFERENCE_MAP_KEYS},
    }


SCENE_MAPPING_INCLUDES = ("scenes",)


def _mapped_card(card: Dict[str, Any], map_name: str) -> Dict[str, Any]:
    """One mapped card with its RefMod source (read from the file like the RefMod render) and its picture."""
    from ..minimax import refmod_library, refpack_library
    from ..minimax.refmod_scene import is_refmod_card, pack_parts_for_card

    refmod = None
    if is_refmod_card(card):
        saved = card["refmod"]
        name = str(saved.get("name") or "").strip()
        entry = refmod_library.find_refmod(name)
        try:
            strength = min(1.0, max(0.0, float(saved.get("strength", 1.0))))
        except (TypeError, ValueError):
            strength = 1.0
        refmod = {
            "name": name, "found": entry is not None,
            "kind": (entry or {}).get("kind") or str(saved.get("kind") or "video"),
            "tokens": int((entry or {}).get("tokens") or saved.get("tokens") or 0), "strength": strength,
        }
        pack = None if entry else refpack_library.find_pack(name)
        if pack:
            on = {part["id"] for part in pack_parts_for_card(card)}
            refmod.update(
                found=True, kind="pack", pack_type=pack["pack_type"], tokens=int(saved.get("tokens") or pack["tokens"]),
                parts=[{"id": p["id"], "role": p["role"], "label": p["label"], "on": p["id"] in on} for p in pack["parts"]])
    image = card.get("image") if isinstance(card.get("image"), dict) else {}
    path = str(image.get("path") or "").strip()
    default_type = {"locations": "environment", "ingredients": "ingredients"}.get(map_name, "character")
    return {
        "map": map_name,
        "card_id": str(card.get("id") or ""),
        "name": str(card.get("name") or ""),
        "reference_type": str(card.get("reference_type") or default_type),
        "source": "refmod" if refmod else "image",
        "refmod": refmod,
        "picture": {"path": path, "exists": os.path.isfile(path)} if path else None,
    }


def get_scene_reference_overview(project_id: str, scene_id: Optional[str] = None) -> Dict[str, Any]:
    """Every scene (or one) with the cards its scene maps name, each with its RefMod source and picture. Read-only."""
    from ..minimax.scene_inputs import _split_ids, scene_map_value

    _folder, session = _get_active_session_and_folder(project_id)
    refs = session.get("flux_reference_builder") if isinstance(session.get("flux_reference_builder"), dict) else {}
    maps = {name: dict(_reference_map(copy.deepcopy(session), name)) for name in _REFERENCE_MAP_KEYS}
    cards_by_map = {
        "subjects": refs.get("subjects") or [], "locations": refs.get("locations") or [],
        "extras": refs.get("extra_subjects") or [], "ingredients": refs.get("ingredients_sheets") or [],
    }
    by_id = {name: {str(c.get("id")): c for c in cards if isinstance(c, dict)} for name, cards in cards_by_map.items()}
    segments = sorted(session.get("segments") or [], key=lambda s: float(s.get("start", 0.0) or 0.0))
    if scene_id is not None:
        _segment, wanted = _sorted_scene_with_index(session, scene_id, project_id)
    scenes = []
    for index, segment in enumerate(segments):
        if scene_id is not None and index != wanted:
            continue
        cards = []
        for map_name in ("subjects", "extras", "locations", "ingredients"):
            value = scene_map_value(maps[map_name], segment, index)
            if map_name == "extras":
                ids = [str((e or {}).get("extra_id") or (e or {}).get("extraId") or "") for e in (value if isinstance(value, list) else [])]
            else:
                ids = _split_ids(value)
            for card_id in ids:
                card = by_id[map_name].get(card_id)
                if card is not None:
                    cards.append(_mapped_card(card, map_name))
        scenes.append({
            "scene_id": str(segment.get("id") or ""), "scene_number": index + 1, "label": str(segment.get("label") or ""),
            "no_character_present": bool(segment.get("no_character_present")), "cards": cards,
        })
    engine = str(session.get("video_engine") or "minimax_h3").strip().lower()
    pipeline = "refmod" if engine in ("minimax_h3", "minimax") and str(
        (session.get("minimax_h3_settings") or {}).get("pipeline") or "") == "refmod" else "standard"
    return {**maps, "pipeline": pipeline, "scenes": scenes}


def _refmod_binding(payload: Dict[str, Any], existing: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The RefMod a card save binds, or ``None`` when the save does not mention one.

    ``source: "refmod"`` with ``refmod: {name, strength}`` (or ``refmod`` as the RefMod's name) picks a saved RefMod
    from ``GET /refmods``, the way the Reference Builder's RefMod picker does. Folder, type, kind, tokens and frames
    are read from the RefMod file. A RefPack name from ``GET /refpacks`` binds the pack, and ``refmod.parts`` (part
    ids) says which of its parts the card uses. ``source: "image"`` takes the RefMod off again. The result is
    ``{"source": ...}`` and, for a RefMod, ``{"refmod": {...}}`` too.
    """
    from ..minimax import refmod_library, refpack_library

    raw = payload.get("refmod")
    if payload.get("source") is None and raw is None and payload.get("refmod_name") is None:
        return None
    source = payload.get("source")
    if source not in (None, "image", "refmod"):
        raise ValidationError('source must be "image" or "refmod".')
    if source == "image":
        return {"source": "image"}
    picked = raw if isinstance(raw, dict) else {"name": raw if isinstance(raw, str) else payload.get("refmod_name")}
    name = str(picked.get("name") or "").strip()
    if not name:
        raise ValidationError('source "refmod" needs refmod: {"name": ...}, a saved RefMod from GET /refmods.')
    entry = refmod_library.find_refmod(name)
    pack = None if entry else refpack_library.find_pack(name)
    if entry is None and pack is None:
        available = [item["name"] for item in refmod_library.list_refmods("")][:40]
        available += [item["name"] for item in refpack_library.list_packs()][:40]
        raise ValidationError(
            f"RefMod '{name}' is not in models/refmods. Pick one from GET /refmods or GET /refpacks: "
            f"{', '.join(available) or 'none saved'}.")
    if pack is not None:
        return _refpack_binding(pack, picked, existing)
    saved = existing.get("refmod") if isinstance(existing.get("refmod"), dict) and existing["refmod"].get("name") == entry["name"] else {}
    strength = _binding_strength(picked, saved)
    return {"source": "refmod", "refmod": {
        "name": entry["name"], "folder": entry["folder"], "type": entry["type"], "kind": entry["kind"],
        "tokens": int(entry["tokens"]), "frames": int(entry["frames"]), "strength": strength,
    }}


def _binding_strength(picked: Dict[str, Any], saved: Dict[str, Any]) -> float:
    try:
        strength = float(picked.get("strength", saved.get("strength", 1.0)))
    except (TypeError, ValueError):
        strength = -1.0
    if not 0.0 <= strength <= 1.0:
        raise ValidationError("refmod.strength must be a number from 0 to 1.")
    return strength


# The card's reference type a pack of each type is made for, as the Reference Builder sets it on a new card.
_PACK_REFERENCE_TYPES = {
    "character": "character", "creature": "creature", "location": "environment", "outfit": "outfit", "style": "style",
    "object": "object", "prop": "prop", "vehicle": "vehicle", "motion": "other", "voice": "other",
}


def _part_ids(pack: Dict[str, Any], value: Any, label: str) -> List[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValidationError(f"{label} must be a list of part ids.")
    known = [part["id"] for part in pack["parts"]]
    unknown = [item for item in value if item not in known]
    if unknown:
        raise ValidationError(
            f"RefPack '{pack['name']}' has no part {', '.join(unknown)}. Its parts: {', '.join(known)}.")
    return [part_id for part_id in known if part_id in value]


def _refpack_binding(pack: Dict[str, Any], picked: Dict[str, Any], existing: Dict[str, Any]) -> Dict[str, Any]:
    """The card fields for a RefPack, the same ones the Reference Builder saves (``packCardRefmod``)."""
    saved = existing.get("refmod") if isinstance(existing.get("refmod"), dict) and existing["refmod"].get("name") == pack["name"] else {}
    keys = ("id", "role", "label", "description", "default", "kind", "count", "tokens")
    card_pack: Dict[str, Any] = {"type": pack["pack_type"], "parts": [
        {k: part[k] for k in (*keys, "pose", "frames") if k in part} for part in pack["parts"]]}
    if str(pack.get("prompt_notes") or "").strip():
        card_pack["notes"] = str(pack["prompt_notes"]).strip()
    kept = (saved.get("pack") or {}).get("on")
    if picked.get("parts") is not None:
        card_pack["on"] = _part_ids(pack, picked["parts"], "refmod.parts")
    elif isinstance(kept, list):
        card_pack["on"] = [part["id"] for part in pack["parts"] if part["id"] in kept]
    on = card_pack.get("on", [part["id"] for part in pack["parts"] if part["default"]])
    return {
        "source": "refmod", "reference_type": _PACK_REFERENCE_TYPES[pack["pack_type"]],
        "refmod": {
            "name": pack["name"], "folder": "packs", "type": pack["pack_type"], "kind": "pack",
            "tokens": sum(part["tokens"] for part in pack["parts"] if part["id"] in on), "frames": pack["members"],
            "strength": _binding_strength(picked, saved), "pack": card_pack,
        },
    }


def _apply_refmod_binding(card: Dict[str, Any], binding: Optional[Dict[str, Any]]) -> None:
    if binding is None:
        return
    card["source"] = binding["source"]
    if "refmod" in binding:
        card["refmod"] = binding["refmod"]
    else:
        card.pop("refmod", None)


def upsert_reference_subject(
    project_id: str,
    subject_id: str,
    payload: Dict[str, Any],
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Create or update a subject reference."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        ref_builder = session.setdefault("flux_reference_builder", {})
        subjects = ref_builder.setdefault("subjects", [])

        idx = next((i for i, s in enumerate(subjects) if s.get("id") == subject_id), -1)
        existing = subjects[idx] if idx >= 0 else {}
        binding = _refmod_binding(payload, existing)
        voice = payload.get("minimax_voice")
        if voice is None:
            voice = existing.get("minimax_voice", "none")
        elevenlabs_voice = normalize_voice(existing.get("elevenlabs_voice"))
        design_draft = normalize_design_draft(existing.get("elevenlabs_voice_design"))
        if "elevenlabs_voice_design" in payload:
            try:
                require_speaking(session)
                if payload.get("reference_type", existing.get("reference_type", "character")) != "character" or payload.get("extra_reference_for", existing.get("extra_reference_for", "")):
                    raise ValueError("Voice Design requires a primary character reference.")
                design_draft = validate_design_draft(payload["elevenlabs_voice_design"])
            except ValueError as exc:
                raise ValidationError(str(exc)) from exc
        if "elevenlabs_voice" in payload:
            try:
                require_speaking(session)
                elevenlabs_voice = validate_voice(payload["elevenlabs_voice"])
                if elevenlabs_voice["enabled"] and (
                    payload.get("reference_type", existing.get("reference_type", "character")) != "character"
                    or payload.get("extra_reference_for", existing.get("extra_reference_for", ""))
                ):
                    raise ValueError("ElevenLabs voices can only be assigned to primary characters.")
            except ValueError as exc:
                raise ValidationError(str(exc)) from exc
        subj = {
            "id": subject_id,
            "name": payload.get("name", existing.get("name", "Character")),
            "description": payload.get("description", existing.get("description", "")),
            "face_description": payload.get("face_description", existing.get("face_description", "")),
            "reference_type": payload.get("reference_type", existing.get("reference_type", "character")),
            "minimax_voice": voice,
            "elevenlabs_voice": elevenlabs_voice,
            "elevenlabs_voice_design": design_draft,
            "trigger_phrase": payload.get("trigger_phrase", existing.get("trigger_phrase", "")),
            "trigger_position": payload.get("trigger_position", existing.get("trigger_position", "start")),
            "extra_reference_for": payload.get("extra_reference_for", existing.get("extra_reference_for", "")),
            "extra_reference_note": payload.get("extra_reference_note", existing.get("extra_reference_note", "")),
            "image": payload.get("image", existing.get("image", {})),
        }

        if idx >= 0:
            subjects[idx].update(subj)
            item = subjects[idx]
        else:
            subjects.append(subj)
            item = subj
        _apply_refmod_binding(item, binding)
        # A new card takes the type its pack was made as.
        if idx < 0 and binding and binding.get("reference_type") and not payload.get("reference_type"):
            item["reference_type"] = binding["reference_type"]

        if subjects and item is subjects[0]:
            ref_builder.setdefault("subject", {})["elevenlabs_voice"] = dict(elevenlabs_voice)
            ref_builder["subject"]["elevenlabs_voice_design"] = dict(design_draft)

        save_result = _persist_session(folder, session)
        return {
            "subject": item,
            "revision": save_result.get("revision", current_rev + 1),
        }


def upsert_reference_location(
    project_id: str,
    location_id: str,
    payload: Dict[str, Any],
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Create or update a location reference."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        ref_builder = session.setdefault("flux_reference_builder", {})
        locations = ref_builder.setdefault("locations", [])

        idx = next((i for i, loc in enumerate(locations) if loc.get("id") == location_id), -1)
        existing = locations[idx] if idx >= 0 else {}
        binding = _refmod_binding(payload, existing)
        loc = {
            "id": location_id,
            "name": payload.get("name", existing.get("name", "Location")),
            "description": payload.get("description", existing.get("description", "")),
            "trigger_phrase": payload.get("trigger_phrase", existing.get("trigger_phrase", "")),
            "trigger_position": payload.get("trigger_position", existing.get("trigger_position", "start")),
            "image": payload.get("image", existing.get("image", {})),
        }

        if idx >= 0:
            locations[idx].update(loc)
            item = locations[idx]
        else:
            locations.append(loc)
            item = loc
        _apply_refmod_binding(item, binding)

        save_result = _persist_session(folder, session)
        return {
            "location": item,
            "revision": save_result.get("revision", current_rev + 1),
        }


def delete_reference(
    project_id: str,
    kind: str,
    ref_id: str,
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Delete a reference subject or location and clean up scene maps (Q-T5)."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        ref_builder = session.setdefault("flux_reference_builder", {})
        target_list_key = "subjects" if kind in ("subjects", "subject") else "locations"
        items = ref_builder.setdefault(target_list_key, [])

        initial_len = len(items)
        items[:] = [item for item in items if item.get("id") != ref_id]

        # Clean scene mappings (Q-T5)
        if target_list_key == "subjects":
            subj_map = _reference_map(session, "subjects")
            for sid, sub_list in list(subj_map.items()):
                if isinstance(sub_list, list):
                    subj_map[sid] = [s for s in sub_list if s != ref_id]
        else:
            loc_map = _reference_map(session, "locations")
            for sid, loc_val in list(loc_map.items()):
                if loc_val == ref_id:
                    loc_map.pop(sid, None)

        save_result = _persist_session(folder, session)
        return {
            "deleted": len(items) < initial_len,
            "kind": target_list_key,
            "id": ref_id,
            "revision": save_result.get("revision", current_rev + 1),
        }


def update_scene_reference_mapping(
    project_id: str,
    mapping: Dict[str, Any],
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Update subject and location assignments for scenes."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        for api_name in _REFERENCE_MAP_KEYS:
            current = _reference_map(session, api_name)
            if isinstance(mapping.get(api_name), dict):
                current.update(mapping[api_name])

        # Same switches the Builder sets after a scene mapping (reference_scene_mapping.mjs), so the
        # mapped subjects and locations are actually used.
        ref_builder = session["flux_reference_builder"]
        for api_name, list_key, switch in (
            ("subjects", "subjects", "use_subject_reference"),
            ("locations", "locations", "use_location_references"),
        ):
            if isinstance(mapping.get(api_name), dict):
                ref_builder[switch] = bool(ref_builder.get(list_key) or _reference_map(session, api_name))

        save_result = _persist_session(folder, session)
        return {
            "scene_mapping": {name: dict(_reference_map(session, name)) for name in _REFERENCE_MAP_KEYS},
            "revision": save_result.get("revision", current_rev + 1),
        }


def _sorted_scene_with_index(session: Dict[str, Any], scene_id: str, project_id: str):
    """The scene (by id or 1-based number) and its position in timeline order, which the reference maps use."""
    segments = sorted(session.get("segments") or [], key=lambda s: float(s.get("start", 0.0) or 0.0))
    index = next((i for i, s in enumerate(segments) if s.get("id") == scene_id or str(i + 1) == str(scene_id)), -1)
    if index < 0:
        raise SceneNotFoundError(scene_id, project_id)
    return segments[index], index


def _scene_reference_choices(session: Dict[str, Any], scene_id: str, project_id: str) -> Dict[str, Any]:
    segment, index = _sorted_scene_with_index(session, scene_id, project_id)
    mode = str(minimax_h3_settings_for_scene(session, segment).get("video_mode") or "")
    return reference_choices(session, segment, index, mode)


def _scene_pipeline(session: Dict[str, Any], segment: Dict[str, Any]) -> str:
    """``refmod`` when a MiniMax H3 project renders with RefMods (the whole project switches at once), else ``standard``."""
    engine = str(session.get("video_engine") or "minimax_h3").strip().lower()
    if engine not in ("minimax_h3", "minimax"):
        return "standard"
    return "refmod" if minimax_h3_settings_for_scene(session, segment).get("pipeline") == "refmod" else "standard"


def _scene_refmod_references(session: Dict[str, Any], segment: Dict[str, Any], index: int) -> Dict[str, Any]:
    """The RefMods a RefMod render sends for this scene, labelled and counted the way the render does.

    Same steps as ``run_video_job`` (refmod_items_for_scene, strength > 0) and ``runner/minimax_refmod.py``
    (kind and tokens from the RefMod file via ``find_refmod``, ``assign_labels`` with ``<Audio 1>`` for input
    audio, ``token_report``).
    """
    from ..minimax import refmod_library, refpack_library
    from ..minimax.refmod_scene import assign_labels, motion_length_warnings, refmod_items_for_scene, token_report
    from ..minimax.refpack_format import prompt_guide

    settings = minimax_h3_settings_for_scene(session, segment)
    with_audio = str(settings.get("audio_mode") or "input_audio") != "built_in_audio"
    items: List[Dict[str, Any]] = []
    warnings: List[str] = []
    sources: List[Dict[str, Any]] = []
    packs: Dict[str, Any] = {}
    for item in refmod_items_for_scene(session, segment, index):
        if item["strength"] <= 0:
            continue
        entry = None if item.get("pack") else refmod_library.find_refmod(item["mod_name"])
        source = {"type": "refmod", "refmod": item["mod_name"], "found": entry is not None,
                  "kind": item["kind"], "frames": None, "canvas": None}
        if item.get("pack"):
            pack = packs.setdefault(item["mod_name"], refpack_library.find_pack(item["mod_name"]))
            source.update(type="refpack", found=pack is not None, parts=item["parts"], frames=item["count"])
            if pack is None:
                warnings.append(f"RefPack '{item['mod_name']}' ({item['name']}) is not saved; the render will stop on it.")
        elif entry:
            item = {**item, "kind": entry["kind"], "tokens": int(entry.get("tokens") or 0)}
            source.update(kind=entry["kind"], frames=entry.get("frames"), canvas=entry.get("canvas"))
        elif not item.get("pack"):
            warnings.append(f"RefMod '{item['mod_name']}' ({item['name']}) is not in models/refmods; the render will stop on it.")
        items.append(item)
        sources.append(source)
    labelled = assign_labels(items, include_audio=with_audio)
    out = []
    for position, entry in enumerate(labelled):
        source = sources[position] if position < len(sources) else {"type": "scene_audio", "refmod": "", "found": True,
                                                                      "kind": "audio", "frames": None, "canvas": None}
        out.append({
            "label": entry["label"], "key": entry["key"], "card_id": entry["card_id"], "name": entry["name"],
            "category": entry["category"], "reference_type": entry["reference_type"], "kind": entry["kind"],
            "strength": entry["strength"], "tokens": int(entry.get("tokens") or 0), "wears": entry.get("wears", ""),
            "source": source,
            **({"labels": entry["labels"], "parts": entry["parts"]} if entry.get("pack") else {}),
        })
    pack_views = _scene_pack_views(session, segment, index, labelled, packs, prompt_guide)
    if not items:
        warnings.append("No RefMod is mapped to this scene; the render needs at least one.")
    if len(items) > MAX_SCENE_REFERENCES:
        warnings.append(
            f"This scene maps {len(items)} RefMods and a scene can use at most {MAX_SCENE_REFERENCES}; the render will stop. "
            "Remove some from the scene mapping."
        )
    warnings.extend(motion_length_warnings(
        labelled, float(segment.get("end") or 0) - float(segment.get("start") or 0)))
    report = token_report(labelled)
    if report["over_limit"]:
        warnings.append(
            f"These RefMods use {report['total']} tokens, above {report['limit']}; the scene may not render or may crash. "
            "The render is not stopped."
        )
    return {
        "pipeline": "refmod",
        "scene_id": str(segment.get("id") or ""),
        "scene_number": index + 1,
        "video_mode": str(settings.get("video_mode") or ""),
        "audio_mode": "input_audio" if with_audio else "built_in_audio",
        "items": out,
        "labels": [item["label"] for item in out],
        "tokens": report,
        "warnings": warnings,
        "editable": False,
        **({"refpacks": pack_views, "scene_pack_parts": segment.get("scene_pack_parts") or {},
            "how_to_choose_parts": "PUT this path with {\"pack_parts\": {card_id: [part ids]}}; null removes a scene choice."}
           if pack_views else {}),
    }


def _scene_pack_cards(session: Dict[str, Any], segment: Dict[str, Any], index: int) -> List[Dict[str, Any]]:
    """The cards the scene maps that use a RefPack, even when every part is switched off for the scene."""
    from ..minimax.refmod_scene import is_refmod_card, scene_subject_cards
    from ..minimax.scene_inputs import _builder, _subject_items_for_segment, scene_map_value

    refs = _builder(session)
    cards = scene_subject_cards(segment, _subject_items_for_segment(refs, segment, index))
    location_id = str(scene_map_value(refs.get("scene_map"), segment, index) or "").strip()
    cards += [card for card in refs.get("locations") or [] if location_id and str(card.get("id")) == location_id]
    return [card for card in cards if is_refmod_card(card) and isinstance(card["refmod"].get("pack"), dict)]


def _scene_pack_views(session: Dict[str, Any], segment: Dict[str, Any], index: int, labelled: List[Dict[str, Any]],
                      packs: Dict[str, Any], prompt_guide: Any) -> List[Dict[str, Any]]:
    """For each pack card of the scene: its parts, which are on here, and how to prompt it with this scene's labels."""
    from ..minimax import refpack_library
    from ..minimax.refmod_scene import pack_parts_for_card

    views = []
    for card in _scene_pack_cards(session, segment, index):
        name = str(card["refmod"].get("name") or "")
        pack = packs.get(name) or refpack_library.find_pack(name)
        card_id = str(card.get("id") or "")
        on = [part["id"] for part in pack_parts_for_card(card, segment.get("scene_pack_parts"))]
        view = {"card_id": card_id, "card_name": str(card.get("name") or ""), "refpack": name, "found": pack is not None,
                "parts_on": on}
        if pack:
            labels: Dict[str, List[str]] = {}
            for item in labelled:
                if item.get("mod_name") == name and (item["card_id"] == card_id or item["card_id"].startswith(f"{card_id}#")):
                    # Parts that share an item (several face parts) share its labels.
                    for part_id in item.get("parts") or []:
                        labels[part_id] = item.get("labels") or []
            view.update(
                parts=[{k: part[k] for k in ("id", "role", "label", "default", "kind", "count", "tokens", "pose", "frames")
                        if k in part} for part in pack["parts"]],
                prompt_guide=prompt_guide(pack, labels))
        views.append(view)
    return views


def get_scene_minimax_references(project_id: str, scene_id: str) -> Dict[str, Any]:
    """The references a scene's render sends. ``pipeline`` says which view this is.

    ``standard``: what "Choose MiniMax References" shows, every reference the scene can use and the order it sends.
    ``refmod``: the RefMods the RefMod render loads, with their labels, RefMod source and token counts.
    """
    _folder, session = _get_active_session_and_folder(project_id)
    segment, index = _sorted_scene_with_index(session, scene_id, project_id)
    if _scene_pipeline(session, segment) == "refmod":
        return _scene_refmod_references(session, segment, index)
    return {"pipeline": "standard", **_scene_reference_choices(session, scene_id, project_id)}


def _set_scene_pack_parts(project_id: str, scene_id: str, pack_parts: Any, if_match_revision: Optional[int]) -> Dict[str, Any]:
    from ..minimax import refpack_library

    if not isinstance(pack_parts, dict) or not pack_parts:
        raise ValidationError('pack_parts must be {card_id: [part ids]}, with null to remove a scene choice.')
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)
        segment, index = _sorted_scene_with_index(session, scene_id, project_id)
        if _scene_pipeline(session, segment) != "refmod":
            raise ValidationError("RefPack parts apply to projects that render from RefMods (pipeline refmod).")
        cards = {str(card.get("id")): card for card in _scene_pack_cards(session, segment, index)}
        choices = dict(segment.get("scene_pack_parts") or {})
        for card_id, parts in pack_parts.items():
            if parts is None:
                choices.pop(card_id, None)
                continue
            card = cards.get(card_id)
            if card is None:
                raise ValidationError(
                    f"Card '{card_id}' is not a RefPack card of this scene. RefPack cards here: {', '.join(cards) or 'none'}.")
            pack = refpack_library.find_pack(str(card["refmod"].get("name") or ""))
            if pack is None:
                raise ValidationError(f"The RefPack of card '{card_id}' is not saved.")
            choices[card_id] = _part_ids(pack, parts, f"pack_parts.{card_id}")
        if choices:
            segment["scene_pack_parts"] = choices
        else:
            segment.pop("scene_pack_parts", None)
        save_result = _persist_session(folder, session)
        return {**_scene_refmod_references(session, segment, index), "revision": save_result.get("revision", current_rev + 1)}


def set_scene_minimax_references(
    project_id: str,
    scene_id: str,
    keys: Any = None,
    automatic: bool = False,
    if_match_revision: Optional[int] = None,
    pack_parts: Any = None,
) -> Dict[str, Any]:
    """Choose the ordered MiniMax references for one scene (``keys``), or hand it back to the scene mappings.

    In a RefMod project ``pack_parts`` (``{card_id: [part ids] or null}``) chooses what each RefPack card sends.
    """
    if pack_parts is not None:
        if keys is not None or automatic:
            raise ValidationError("Send `pack_parts` on its own.")
        return _set_scene_pack_parts(project_id, scene_id, pack_parts, if_match_revision)
    if automatic and keys is not None:
        raise ValidationError("Send either `keys` (a chosen order) or `automatic: true`, not both.")
    if not automatic and keys is None:
        raise ValidationError("Send `keys` (a list of reference keys) or `automatic: true`.")
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        segment, _index = _sorted_scene_with_index(session, scene_id, project_id)
        if _scene_pipeline(session, segment) == "refmod":
            # The RefMod render ignores minimax_h3_reference_keys, so saving them would change nothing.
            raise NotSupportedForModeError(
                "This project renders with RefMods, which take the scene's references from the Reference Builder scene "
                "mappings, not from a chosen MiniMax reference order. Change them with PUT /references/scene-mapping "
                "(or PATCH the scene's subject_ids / location_id), and choose a RefPack's parts with `pack_parts` here. "
                "Nothing was saved.",
                mode="refmod", feature="minimax_h3_reference_keys",
            )
        if automatic:
            segment["minimax_h3_reference_keys"] = None
        else:
            try:
                segment["minimax_h3_reference_keys"] = validate_reference_keys(
                    _scene_reference_choices(session, scene_id, project_id), keys,
                )
            except ValueError as exc:
                raise ValidationError(str(exc)) from exc

        save_result = _persist_session(folder, session)
        return {
            "pipeline": "standard",
            **_scene_reference_choices(session, scene_id, project_id),
            "revision": save_result.get("revision", current_rev + 1),
        }


# ==============================================================================
# 4. Audio, Lyrics, Beats & Timing (Section 6.3)
# ==============================================================================

def get_project_lyrics(project_id: str) -> Dict[str, Any]:
    """Get canonical lyrics text and SRT content."""
    folder, session = _get_active_session_and_folder(project_id)
    lyrics_text = str(session.get("canonical_lyrics") or "")
    if not lyrics_text:
        possible_paths = [
            os.path.join(folder, "project_context", "full_lyrics.txt"),
            os.path.join(folder, "full_lyrics.txt"),
            os.path.join(folder, "canonical_full_lyrics.txt"),
        ]
        for p in possible_paths:
            if os.path.isfile(p):
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        lyrics_text = f.read()
                    if lyrics_text.strip():
                        break
                except Exception:
                    pass

    srt_file = _srt_path(folder)
    srt_text = ""
    if os.path.isfile(srt_file):
        try:
            with open(srt_file, "r", encoding="utf-8") as f:
                srt_text = f.read()
        except Exception:
            pass

    return {
        "lyrics_text": lyrics_text,
        "srt_text": srt_text,
        "has_srt": bool(srt_text.strip()),
    }


def set_project_lyrics(
    project_id: str,
    lyrics_text: Optional[str] = None,
    srt_text: Optional[str] = None,
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Set canonical lyrics text and or SRT file for the project."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        if lyrics_text is not None:
            _save_canonical_full_lyrics(folder, lyrics_text)
            session["canonical_lyrics"] = lyrics_text

        if srt_text is not None:
            _save_project_srt({"project_folder": folder, "srt_text": srt_text})
            session["srt_mode"] = True

        save_result = _persist_session(folder, session)
        return {
            "lyrics_saved": lyrics_text is not None,
            "srt_saved": srt_text is not None,
            "revision": save_result.get("revision", current_rev + 1),
        }


def attach_project_audio(
    project_id: str,
    audio_path: Optional[str] = None,
    audio_data: Optional[str] = None,
    audio_name: Optional[str] = None,
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Attach audio file or base64 data to project."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        payload = {
            "project_folder": folder,
            "source_path": audio_path,
            "audio_data": audio_data,
            # Keep the source file's own extension (an .mp3 saved as .wav would be a mislabeled file).
            "audio_name": audio_name or (os.path.basename(str(audio_path)) if audio_path else "") or "audio.wav",
        }
        res = _save_project_audio(payload)
        saved_path = res.get("saved_path") or res.get("audio_path")
        if not saved_path:
            raise ValidationError("The audio file could not be saved into the project.")
        # Same keys the Video Builder saves: audio_path, audio_duration, audio_peaks, beat_markers.
        session["audio_path"] = saved_path
        session["audio_duration"] = float(res.get("duration") or 0.0)
        peaks = res.get("peaks") if isinstance(res.get("peaks"), list) else []
        session["audio_peaks"] = peaks
        beats = res.get("beats") if isinstance(res.get("beats"), list) else []
        session["beat_markers"] = beats
        if res.get("tempo_bpm"):
            session["detected_tempo_bpm"] = float(res["tempo_bpm"])

        save_result = _persist_session(folder, session)
        return {
            "audio_path": saved_path,
            "duration": session["audio_duration"],
            "peaks_count": len(peaks),
            "beat_count": len(beats),
            "tempo_bpm": session.get("detected_tempo_bpm"),
            "revision": save_result.get("revision", current_rev + 1),
        }


def create_project_silent_audio(
    project_id: str,
    duration: Optional[float] = None,
    scope: str = "project",
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Create a silent WAV audio track."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        payload = {
            "project_folder": folder,
            "duration": duration or 10.0,
            "scope": scope,
        }
        res = _create_silent_audio(payload)
        session["audio_path"] = res.get("audio_path")
        session["audio_duration"] = res.get("duration", 0.0)
        if isinstance(res.get("peaks"), list):
            session["audio_peaks"] = res["peaks"]

        save_result = _persist_session(folder, session)
        return {
            "audio_path": res.get("audio_path"),
            "duration": res.get("duration"),
            "revision": save_result.get("revision", current_rev + 1),
        }


def get_audio_waveform(project_id: str, target_peaks: int = 1600) -> Dict[str, Any]:
    """Get audio waveform peaks for timeline display."""
    folder, session = _get_active_session_and_folder(project_id)
    audio_path = session.get("audio_path")
    if not audio_path or not os.path.isfile(audio_path):
        return {"peaks": [], "duration": 0.0}

    peaks = _read_audio_peaks(audio_path, target_peaks=target_peaks)
    return {
        "peaks": peaks,
        "duration": float(session.get("audio_duration", 0.0) or 0.0),
    }


def _session_beats(session: Dict[str, Any]) -> List[Any]:
    """Beat markers as the Video Builder saves them (``beat_markers``), falling back to the older ``beats`` key."""
    beats = session.get("beat_markers")
    if not isinstance(beats, list) or not beats:
        beats = session.get("beats")
    return beats if isinstance(beats, list) else []


def get_audio_beats(project_id: str) -> Dict[str, Any]:
    """Get detected audio beat markers and tempo."""
    _folder, session = _get_active_session_and_folder(project_id)
    return {
        "beats": _session_beats(session),
        "tempo_bpm": session.get("detected_tempo_bpm") or session.get("tempo_bpm") or session.get("bpm"),
        "beat_calibration": session.get("beat_calibration"),
    }


def set_audio_beats(
    project_id: str,
    beats: List[Any],
    tempo_bpm: Optional[float] = None,
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Update beat markers on project."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        session["beat_markers"] = beats
        session.pop("beats", None)
        if tempo_bpm is not None:
            session["detected_tempo_bpm"] = float(tempo_bpm)

        save_result = _persist_session(folder, session)
        return {
            "beat_count": len(beats),
            "tempo_bpm": session.get("detected_tempo_bpm"),
            "revision": save_result.get("revision", current_rev + 1),
        }


def calibrate_beats(
    project_id: str,
    offset_seconds: float = 0.0,
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Offset all beat times by offset_seconds."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        beats = _session_beats(session)
        offset = float(offset_seconds or 0.0)
        calibrated = []
        for b in beats:
            if isinstance(b, dict):
                nb = dict(b)
                nb["time"] = round(float(nb.get("time", 0.0)) + offset, 4)
                calibrated.append(nb)
            else:
                calibrated.append(round(float(b) + offset, 4))

        session["beat_markers"] = calibrated
        session.pop("beats", None)
        session["beat_calibration"] = {
            "offset_seconds": offset,
            "calibrated": True,
        }

        save_result = _persist_session(folder, session)
        return {
            "calibrated": True,
            "offset_seconds": offset,
            "beat_count": len(calibrated),
            "revision": save_result.get("revision", current_rev + 1),
        }


# ==============================================================================
# 5. Prompts: Context, Assembly, and Validation (Section 18.7)
# ==============================================================================

def get_prompt_context(project_id: str, scene_id: str, kind: str = "minimax") -> Dict[str, Any]:
    """Get structured prompt context brief for external agent authoring."""
    _folder, session = _get_active_session_and_folder(project_id)
    segments = session.get("segments", [])
    idx = next((i for i, s in enumerate(segments) if s.get("id") == scene_id or str(i + 1) == str(scene_id)), -1)
    if idx < 0:
        raise SceneNotFoundError(scene_id, project_id)

    segment = segments[idx]
    return build_minimax_prompt_context(segment, session)


def assemble_minimax_prompt_endpoint(
    project_id: str,
    scene_id: str,
    shots: List[str],
    mode: Optional[str] = None,
    save: bool = False,
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Assemble official MiniMax H3 prompt from shot descriptions and optionally save."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        segments = session.get("segments", [])
        idx = next((i for i, s in enumerate(segments) if s.get("id") == scene_id or str(i + 1) == str(scene_id)), -1)
        if idx < 0:
            raise SceneNotFoundError(scene_id, project_id)

        segment = segments[idx]
        assembled = assemble_minimax_h3_prompt(segment, session, shots, mode=mode)
        validation = validate_minimax_h3_prompt(assembled["prompt"], segment=segment, mode=assembled["mode"])

        revision = current_rev
        if save:
            segment["minimax_h3_prompt"] = assembled["prompt"]
            segment["minimax_h3_prompt_origin"] = "agent"
            save_result = _persist_session(folder, session)
            revision = save_result.get("revision", current_rev + 1)

        return {
            "prompt": assembled["prompt"],
            "characters": assembled["characters"],
            "shots_used": assembled["shots_used"],
            "valid": validation["valid"],
            "errors": validation["errors"],
            "warnings": validation["warnings"],
            "saved": save,
            "revision": revision,
        }


def validate_minimax_prompt_endpoint(
    project_id: str,
    scene_id: str,
    prompt: str,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate MiniMax prompt against rules."""
    _folder, session = _get_active_session_and_folder(project_id)
    segments = session.get("segments", [])
    idx = next((i for i, s in enumerate(segments) if s.get("id") == scene_id or str(i + 1) == str(scene_id)), -1)
    segment = segments[idx] if idx >= 0 else None
    resolved_mode = effective_minimax_mode(segment or {}, session, mode)
    return validate_minimax_h3_prompt(prompt, segment=segment, mode=resolved_mode, fail_on_invalid_prompt_formats=True)


def set_scene_prompt_field_endpoint(
    project_id: str,
    scene_id: str,
    field: str,
    prompt: str,
    origin: str = "agent",
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Directly set a prompt field on a scene."""
    allowed_fields = {
        "t2i_prompt",
        "i2v_prompt",
        "minimax_h3_prompt",
        "minimax_h3_pass2_prompt",
        "flux_prompt",
        "nb_prompt",
        "flow_gpt_prompt",
        "ernie_t2i_prompt",
        "enhance_prompt",
    }
    if field not in allowed_fields:
        raise ValidationError(f"Field '{field}' is not an editable prompt field.")

    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        segments = session.get("segments", [])
        idx = next((i for i, s in enumerate(segments) if s.get("id") == scene_id or str(i + 1) == str(scene_id)), -1)
        if idx < 0:
            raise SceneNotFoundError(scene_id, project_id)

        scene = segments[idx]
        scene[field] = str(prompt or "")
        scene[f"{field}_origin"] = origin

        save_result = _persist_session(folder, session)
        return {
            "scene_id": scene_id,
            "field": field,
            "prompt": scene[field],
            "origin": origin,
            "revision": save_result.get("revision", current_rev + 1),
        }


# ==============================================================================
# 6. Project Lifecycle: Export, Story, Settings & Preflight
# ==============================================================================

def export_project(project_id: str) -> Dict[str, Any]:
    """Export project as a zip archive."""
    folder = resolve_project_folder(project_id)
    res = _prepare_builder_project_export(folder)
    return res


def get_project_story(project_id: str) -> Dict[str, Any]:
    """Get builder story brief, arc, and beats."""
    _folder, session = _get_active_session_and_folder(project_id)
    return session.get("builder_story_layer") or session.get("builderStoryLayer") or session.get("story") or {}


def put_project_story(
    project_id: str,
    story_data: Dict[str, Any],
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Set builder story layer data."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        session["builder_story_layer"] = story_data
        session.pop("builderStoryLayer", None)
        save_result = _persist_session(folder, session)
        return {
            "story": story_data,
            "revision": save_result.get("revision", current_rev + 1),
        }


def preflight_project_settings(project_id: str) -> Dict[str, Any]:
    """Preflight check settings against selected video/image modes (Section 16)."""
    _folder, session = _get_active_session_and_folder(project_id)
    effective = extract_effective_settings(session)

    errors = []
    warnings = []

    video_engine = effective.get("project", {}).get("video_engine", "minimax_h3")
    if video_engine == "minimax_h3":
        mm = effective.get("minimax_h3", {})
        if not mm.get("aspect_ratio"):
            errors.append("MiniMax aspect_ratio is required.")
        if mm.get("steps", 0) <= 0:
            errors.append("MiniMax steps must be greater than 0.")
    elif video_engine == "ltx":
        ltx = effective.get("ltx_video", {})
        if ltx.get("fps", 0) <= 0:
            errors.append("LTX fps must be greater than 0.")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "effective_settings": effective,
    }


# Settings groups exposed by the API and where the Video Builder keeps them in the session file.
_SETTINGS_GROUP_SESSION_KEYS = {
    "minimax_h3": "minimax_h3_settings",
    "ltx_video": "i2v_video_settings",
    "zimage": "zimage_settings",
    "flux_klein": "flux_klein_settings",
    "minimax_h3_image": "flux_klein_settings",
}
_SETTINGS_FLAT_GROUPS = {"project", "llm", "post_process"}


def _activate_h3_image_settings(session, values):
    current = session.get("flux_klein_settings") or {}
    presets = dict(current.get("image_edit_presets") or {})
    previous = current.get("image_edit_model") or "flux_klein"
    presets[previous] = {k: v for k, v in current.items() if k != "image_edit_presets"}
    session["flux_klein_settings"] = {**effective_h3_image_settings(session), **values,
        "image_edit_model": "minimax_h3_image", "image_edit_presets": presets}
    session["image_model_mode"] = "flux_klein"


def _restore_flux_preset(session):
    current = session.get("flux_klein_settings") or {}
    if current.get("image_edit_model") != "minimax_h3_image":
        return
    presets = dict(current.get("image_edit_presets") or {})
    presets["minimax_h3_image"] = effective_h3_image_settings(session)
    session["flux_klein_settings"] = {**presets.get("flux_klein", {}),
        "image_edit_model": "flux_klein", "image_edit_presets": presets}


def patch_project_settings(
    project_id: str,
    patch: Dict[str, Any],
    if_match_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Patch settings on a project session (Section 16)."""
    validate_settings_patch(patch)
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        current_rev = int(session.get("revision") or session.get("builder_save_revision") or 0)
        if if_match_revision is not None and if_match_revision != current_rev:
            raise RevisionConflictError(current_rev, if_match_revision)

        for key, val in patch.items():
            group_key = _SETTINGS_GROUP_SESSION_KEYS.get(key)
            if key == "thumbnail_intro":
                # The same checks as PATCH .../thumbnail, so this route cannot save a value the dialog would drop.
                from .thumbnail import apply_settings_patch as apply_thumbnail_patch

                session[key] = apply_thumbnail_patch(folder, session.get(key), val)
            elif key == "minimax_h3_image" and isinstance(val, dict):
                _activate_h3_image_settings(session, val)
            elif key in _SETTINGS_FLAT_GROUPS and isinstance(val, dict):
                # Flat groups live as top-level session keys (e.g. lut_enabled, gemma_context_limit).
                session.update(val)
                if key == "project" and val.get("image_model_mode") == "minimax_h3_image":
                    _activate_h3_image_settings(session, {})
                elif key == "project" and val.get("image_model_mode") == "flux_klein":
                    _restore_flux_preset(session)
            elif group_key and isinstance(val, dict):
                # Nested groups live under the key the Video Builder UI saves and reads.
                current = session.get(group_key) if isinstance(session.get(group_key), dict) else {}
                session[group_key] = (
                    apply_minimax_h3_settings_patch(current, val)
                    if key == "minimax_h3" else {**current, **val}
                )
            elif isinstance(val, dict) and isinstance(session.get(key), dict):
                session[key].update(val)
            else:
                session[key] = val

        save_result = _persist_session(folder, session)
        saved_session = save_result.get("session") if isinstance(save_result.get("session"), dict) else session
        return {
            "settings": extract_effective_settings(saved_session),
            "revision": save_result.get("revision", current_rev + 1),
        }


def create_project(name: str, template_from: Optional[str] = None) -> Dict[str, Any]:
    """Create a new project folder and empty session structure."""
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValidationError("Project name cannot be empty.")

    payload = {"project_name": clean_name}
    created = _new_builder_project(payload)
    folder = created["project_folder"]
    pid = get_project_id(folder)

    revision = 1
    if template_from:
        src_folder = resolve_project_folder(template_from)
        src_session_file = os.path.join(src_folder, "vrgdg_builder_session.json")
        if os.path.isfile(src_session_file):
            shutil.copy2(src_session_file, created["session_path"])
    else:
        # Start from the saved model defaults, like a new project in the UI. Saving a session
        # also rewrites those defaults from the keys it contains, so an empty session would
        # replace them with nothing.
        defaults = copy.deepcopy(_load_model_defaults().get("defaults") or {})
        session = {
            **defaults,
            "project_name": clean_name,
            "project_folder": folder,
            "segments": [],
            "video_engine": defaults.get("video_engine") or "minimax_h3",
        }
        saved = _save_builder_session({"project_folder": folder, "project_name": clean_name, "session": session})
        revision = int(saved.get("revision") or 1)

    return {
        "project_id": pid,
        "name": clean_name,
        "project_folder": folder,
        "revision": revision,
    }


def delete_project_by_id(project_id: str, confirm: Optional[str] = None) -> Dict[str, Any]:
    """Delete a project directory after explicit confirmation matching."""
    if not confirm or confirm.strip() != project_id.strip():
        raise ValidationError(f"Confirm parameter must match project_id '{project_id}'.")

    folder = resolve_project_folder(project_id)
    _delete_builder_project({"project_folder": folder})
    return {"deleted": True, "project_id": project_id}


def duplicate_project(project_id: str, new_name: str, options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Branch a project under a new name with optional asset filtering.

    Sends the source's saved session and audio like the Builder's Save As does; without them the copy is empty.
    """
    folder, session = _get_active_session_and_folder(project_id)
    payload = {
        "source_project_folder": folder,
        "target_project_folder": new_name,
        "session": copy.deepcopy(session),
        "audio_path": str(session.get("audio_path") or ""),
        **(options or {}),
    }
    result = _save_builder_project_as(payload)
    new_folder = result.get("target_project_folder") or result.get("project_folder", "")
    return {
        "project_id": get_project_id(new_folder),
        "project_folder": new_folder,
        "revision": 1,
    }


def validate_project(project_id: str) -> Dict[str, Any]:
    """Run comprehensive validation on a project."""
    folder, session = _get_active_session_and_folder(project_id)
    segments = session.get("segments", [])
    overlays = session.get("overlay_segments", [])
    audio_dur = float(session.get("audio_duration", 0.0) or 0.0)

    issues = validate_timeline_consistency(segments, overlays, audio_dur)

    # Check for mismatched asset numbering (C17 / R10)
    for idx, scene in enumerate(segments):
        expected_num = idx + 1
        img_path = scene.get("approved_image_path")
        if img_path:
            base = os.path.basename(img_path)
            m = _SCENE_ASSET_NAME.match(base)
            if m and int(m.group(2)) != expected_num:
                actual_num = int(m.group(2))
                issues.append({
                    "type": "mismatched_asset_numbering",
                    "scene_id": scene.get("id"),
                    "scene_number": expected_num,
                    "asset_type": "image",
                    "expected_number": expected_num,
                    "actual_number": actual_num,
                    "path": img_path,
                    "message": f"Scene {expected_num} image asset '{base}' has mismatched numbering (expected image_{expected_num:04d}, got {m.group(1)}{actual_num:04d}).",
                })

        vid_path = scene.get("video_path") or scene.get("video_full_path")
        if vid_path:
            base = os.path.basename(vid_path)
            m = _SCENE_ASSET_NAME.match(base)
            if m and int(m.group(2)) != expected_num:
                actual_num = int(m.group(2))
                issues.append({
                    "type": "mismatched_asset_numbering",
                    "scene_id": scene.get("id"),
                    "scene_number": expected_num,
                    "asset_type": "video",
                    "expected_number": expected_num,
                    "actual_number": actual_num,
                    "path": vid_path,
                    "message": f"Scene {expected_num} video asset '{base}' has mismatched numbering (expected video_{expected_num:04d}, got {m.group(1)}{actual_num:04d}).",
                })

    dirty_latents = []
    try:
        dirty_latents = SceneLatentManager.list_dirty(folder)
    except Exception:
        pass

    if dirty_latents:
        issues.append({
            "type": "dirty_latents",
            "message": f"{len(dirty_latents)} scenes have modified prompts or timing without updated latents.",
            "scenes": dirty_latents,
        })

    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "scene_count": len(segments),
    }
