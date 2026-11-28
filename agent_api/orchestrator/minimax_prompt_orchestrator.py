"""MiniMax H3 video prompts for agents: the Video Builder's "create MiniMax prompts" for reference-to-video scenes.

The project's LLM writes the creative shot descriptions with the saved ``minimax_h3_reference_to_video``
instruction. The builder side (shot labels, cut times, the ``detailed_description`` wrapper and the format
checks, and the reference definitions and soundscape around the shots) is ``minimax.shot_prompt``. For LM Studio the model that is already loaded is used and never changed
(see ``llm_runtime``). Prompts are saved on each scene as ``minimax_h3_prompt``.
"""

from typing import Any, Callable, Dict, List, Optional

from ...storyboard.scene_card_fields import normalize_speaker_assignments
from ...storyboard.scene_defaults import normalize_scene_defaults
from ...storyboard.theatrical_presets import theatrical_project_defaults
from ...builder.lyric_scenes import is_instrumental_lyric_text
from ...llm import video_prompt_generation as vid_gen
from ...minimax import shot_prompt as sp
from ...minimax import lyric_free_performance as lfp
from ...minimax.reference_prompting import writer_blocks
from ...llm.prompts.emotion_expression import emotion_expression_input
from ...minimax.prompt_assembly import masked_continuation_context, scene_cut_plan, storyboard_cut_plan_for_duration
from ...minimax.refmod_scene import (
    attach_refmod_labels, enforce_cast_labels, prompt_reference_items, refmod_label_reserve,
)
from ...minimax.settings_payload import minimax_h3_settings_for_scene
from ..errors import ValidationError
from ..jobs.manager import JobManager, get_job_manager
from ..jobs.models import Job
from ..llm_runtime import llm_payload_from_session, prepare_llm_payload
from ..mutations import _BUILDER_SAVE_LOCK, _get_active_session_and_folder, _persist_session, scene_field_change
from ..scene_card_context import storyboard_video_context
from ..temporal_effect import append_temporal_world_effect, temporal_world_effect_verbiage
from ..video_style import apply_fx, fx_reserve, video_style_guidance, video_style_label
from .storyboard_orchestrator import scene_cards, sync_storyboard_files
from .lyrics_orchestrator import time_scene_singer_cues

MODE = "reference_to_video"
INSTRUCTION_KEY = "minimax_h3_reference_to_video"
# The Video Builder's instruction for a scene written from the previous scene's final frame (it shows the LLM that frame).
FRAME_INSTRUCTION_KEY = "minimax_h3_frame_continuity"
MAX_ATTEMPTS = 3


def _text(value: Any) -> str:
    return str(value or "").strip()


def _number(value: Any, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _scene_context(session: Dict[str, Any], segment: Dict[str, Any], card: Dict[str, Any], index: int) -> Dict[str, Any]:
    defaults = theatrical_project_defaults(session)
    scoped_defaults = normalize_scene_defaults(segment.get("scene_defaults"))
    defaults = {**defaults, **scoped_defaults}
    settings = minimax_h3_settings_for_scene(session, segment)
    start, end = _number(segment.get("start"), 0.0), _number(segment.get("end"), 0.0)
    duration = max(0.1, end - start)
    references = prompt_reference_items(
        session, segment, MODE, index, _text(settings.get("audio_mode")) or "input_audio")
    items = references["items"]
    lyric = _text(segment.get("lyric_text"))
    no_character = bool(segment.get("no_character_present"))
    visual_only = bool(segment.get("lyric_no_lip_sync")) or no_character or is_instrumental_lyric_text(lyric)
    # A speaking scene talks instead of sings: the scene's own performance first, then the project's video type.
    performance = _text(segment.get("performance_mode") or session.get("video_type")).lower().replace("-", "_").replace(" ", "_")
    speaking = not visual_only and performance in ("speaking", "short_film", "dialogue", "dialog")
    dialogue = next((rows for rows in (
        normalize_speaker_assignments(segment[key])
        for key in ("minimax_speaker_assignments", "speaker_assignments", "dialogue_cues")
        if isinstance(segment.get(key), list)) if rows), []) if speaking else []
    # A scene that continues the previous one with masked latent continuation is written as the next moment of that take.
    continuation = None
    previous_shot = ""
    location_contract = ""
    if index > 0 and minimax_h3_settings_for_scene(session, segment).get("continuity_mode") == "latent_continuation_masked":
        ordered = sorted((s for s in session.get("segments") or [] if isinstance(s, dict)), key=lambda s: _number(s.get("start"), 0.0))
        has_vocals = bool(lyric) and not visual_only
        continuation = masked_continuation_context(segment, duration, 1, has_vocals)
        if 0 < index <= len(ordered):
            previous_shot = sp.last_shot_text(_text(ordered[index - 1].get("minimax_h3_prompt")))
        scene_settings = minimax_h3_settings_for_scene(session, segment)
        by_number = {c.get("scene_number"): c for c in scene_cards(session)}
        previous_card = by_number.get(int(card.get("scene_number") or index + 1) - 1) or {}
        location_contract = sp.location_continuity_contract(
            card.get("location_ref"), previous_card.get("location_ref"),
            preset=_text(scene_settings.get("location_transition_preset")) or "normal",
            custom=_text(scene_settings.get("location_transition_custom")),
            hold_seconds=continuation["hold_seconds"], has_vocals=has_vocals,
        )
    return {
        "continuation": continuation,
        "previous_shot": previous_shot,
        "location_contract": location_contract,
        "items": items,
        "refmod_items": references["refmod_items"],
        "duration": duration,
        "cut_plan": sp.apply_cut_style(
            storyboard_cut_plan_for_duration(duration, int(_number(defaults.get("minimax_h3_cut_frequency"), 0))),
            defaults.get("minimax_h3_cut_style"),
        ),
        "style": video_style_label({**card, "video_style": card.get("video_style") or segment.get("minimax_h3_video_style"),
                                    "video_style_custom": card.get("video_style_custom") or segment.get("minimax_h3_video_style_custom")}, defaults),
        "style_text": video_style_guidance({**card, "video_style": card.get("video_style") or segment.get("minimax_h3_video_style"),
                                            "video_style_custom": card.get("video_style_custom") or segment.get("minimax_h3_video_style_custom")}, defaults),
        "defaults": defaults,
        "temporal": temporal_world_effect_verbiage(card, defaults),
        "aspect_ratio": _text(settings.get("aspect_ratio")) or "16:9",
        "audio_mode": _text(settings.get("audio_mode")) or "input_audio",
        "camera_speed": _number(scoped_defaults.get("camera_motion_speed", segment.get("camera_motion_speed", defaults.get("camera_motion_speed"))), 4.0),
        "character_speed": _number(scoped_defaults.get("character_motion_speed", segment.get("character_motion_speed", defaults.get("character_motion_speed"))), 4.0),
        "camera_guidance": _text(scoped_defaults.get("camera_guidance") or segment.get("camera_motion_speed_guidance") or defaults.get("camera_guidance")),
        "character_guidance": _text(scoped_defaults.get("character_guidance") or segment.get("character_motion_guidance") or defaults.get("character_guidance")),
        "lyric": "" if visual_only else " ".join(lyric.split()),
        "visual_only": visual_only,
        "no_character": no_character,
        "speaking": speaking,
        "dialogue": dialogue,
        "singers": [] if visual_only else list(card.get("lyric_singers") or []),
        "subject_text": "\n".join(f"{r['name']}: {r['description']}" if r["description"] else r["name"] for r in card.get("subject_refs") or []),
        "location_text": "\n".join(filter(None, [
            _text((card.get("location_ref") or {}).get("name")), _text((card.get("location_ref") or {}).get("description"))])),
    }


def generate_scene_prompt(session: Dict[str, Any], folder: str, segment: Dict[str, Any], card: Dict[str, Any], index: int,
                          params: Dict[str, Any], previous_frame: str = "",
                          on_timing_queued: Optional[Callable[[str], None]] = None,
                          check_cancel: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
    """Ask the LLM for the shot descriptions of one scene and assemble the saved prompt. Retries when too long.

    ``previous_frame`` is the final frame of the previous scene's rendered video. For a scene continued with
    ``latent_continuation_masked`` it is shown to the LLM as Attached Picture 1, like the Video Builder does, so the
    scene opens on what is really on screen. A loaded model that cannot read images falls back to the previous
    scene's last shot as text and says so in ``warnings``.
    """
    ctx = _scene_context(session, segment, card, index)
    if not ctx["items"]:
        wanted = ("RefMod or RefPack" if _text((session.get("minimax_h3_settings") or {}).get("pipeline")) == "refmod"
                  else "Reference Builder image")
        raise ValidationError(f"{card['label']} has no mapped {wanted}. Map a character to the scene first.")
    labels = sp.reference_labels(ctx["items"])
    timing_fields = {}
    if not ctx["continuation"] and ctx["audio_mode"] != "built_in_audio":
        timing_fields = time_scene_singer_cues(session, folder, segment, index, scene_cut_plan(segment, session),
                                              on_queued=on_timing_queued, check_cancel=check_cancel)
    plan = ctx["cut_plan"]
    omit_lyrics = lfp.scene_enabled(session, segment)
    if omit_lyrics:
        plan = scene_cut_plan(segment, session)
        if ctx["continuation"]:
            plan = storyboard_cut_plan_for_duration(ctx["duration"], 0)
    performer, performer_labels = lfp.scene_performers(session, segment, MODE) if omit_lyrics else ("", {})
    # A timed cue map ("Match exact sung words to each shot") cuts at each cue and gives every shot its own words,
    # like the Builder. A continued scene stays one take.
    cues: List[Dict[str, Any]] = []
    if (not omit_lyrics and not ctx["continuation"] and ctx["lyric"] and ctx["audio_mode"] != "built_in_audio"
            and str(segment.get("performance_mode") or session.get("video_type") or "singing") == "singing"):
        cues = sp.timed_cue_rows(segment)
        cue_plan = sp.apply_cut_style(sp.cue_cut_plan(plan, cues), ctx["defaults"].get("minimax_h3_cut_style")) if cues else plan
        if cues and len(sp.shot_plan(cue_plan)) == len(cues):
            plan = cue_plan
            subjects = [l for l in labels if l["kind"] == "subject"] or labels
            for cue in cues:
                singer = next((l for l in subjects if l["name"] and l["name"].lower() == cue["singer_name"].lower()), subjects[0] if subjects else None)
                cue["label"] = (f"{singer['label']} ({singer['name']})" if singer["name"] else singer["label"]) if singer else "The singer"
        else:
            cues = []
    # Reserve space for the selected output format before asking for the creative shots.
    frame = sp.reference_frame(ctx["items"], plan, ctx["style"], ctx["audio_mode"], _text(segment.get("audio_direction")))
    structured = bool(session.get("use_structured_outputs", False))
    compact_core = sp.assemble_prompt([""] * len(sp.shot_plan(plan)), plan, ctx["style"])
    compact_overhead = len(sp.compact_reference_prompt(compact_core, ctx["items"])) - len(compact_core)
    target_limit = sp.HARD_LIMIT - (len(frame["head"]) + len(frame["tail"]) if structured else compact_overhead)
    if ctx["refmod_items"]:
        # A RefMod prompt is the shots, with each reference's own label added after the writer is done.
        target_limit = sp.HARD_LIMIT - refmod_label_reserve(ctx["refmod_items"], len(sp.shot_plan(plan)))
    # The temporal / world effect is added after the shots, so its space is kept back like the rest of the format.
    temporal = ctx["temporal"]
    if temporal:
        target_limit -= len(temporal) + 2
    # The video style's look (in the opening line) and the FX sentences are added to the finished shots too.
    style_text = ctx["style_text"]
    if style_text:
        target_limit -= len(style_text) + 2
    target_limit -= fx_reserve(ctx["defaults"], len(sp.shot_plan(plan)))
    last_length = 0
    use_picture = bool(previous_frame and ctx["continuation"])
    warnings: List[str] = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        budget = sp.character_budget(plan, ctx["style"], target_limit)
        if budget["fixed_chars"] >= budget["hard_limit"]:
            raise ValidationError("The fixed MiniMax H3 format already exceeds 7,000 characters.")
        def build_request(with_picture: bool) -> Dict[str, Any]:
            task = sp.build_shot_task(
                mode_label="Reference to Video", duration=ctx["duration"], aspect_ratio=ctx["aspect_ratio"], audio_mode=ctx["audio_mode"],
                cut_plan=plan, style=ctx["style"], labels=labels, camera_speed=ctx["camera_speed"], character_speed=ctx["character_speed"],
                camera_guidance=ctx["camera_guidance"], character_guidance=ctx["character_guidance"], lyric_text=ctx["lyric"],
                visual_only=ctx["visual_only"], no_character=ctx["no_character"], story_beat=card.get("story_beat", ""),
                lyric_section=card.get("lyric_section", ""), scene_notes=_text(segment.get("notes") or segment.get("director_note")),
                subject_text=ctx["subject_text"], location_text=ctx["location_text"], seed=_text(segment.get("id") or card.get("label")),
                target_limit=target_limit,
                continuation=ctx["continuation"], previous_shot="" if with_picture else ctx["previous_shot"],
                with_picture=with_picture, location_contract=ctx["location_contract"],
                motion_request=_text(segment.get("i2v_notes")), audio_direction=_text(segment.get("audio_direction")),
                continuity=_text(segment.get("continuity")),
                cues=cues or None,
                performance_mode="speaking" if ctx["speaking"] else "singing", dialogue=ctx["dialogue"],
                reference_blocks=(writer_blocks(ctx["refmod_items"], ctx["audio_mode"] != "built_in_audio")
                                  if ctx["refmod_items"] else None),
                storyboard_context=storyboard_video_context(card, ctx["defaults"]) + (
                    "\n\nThe builder adds this exact video style look to the opening line. Write shots that fit it; do not copy it into the shots:\n"
                    + style_text if style_text else "") + (
                    "\n\nMANDATORY exact temporal / world effect verbiage — the builder appends it; do not copy or paraphrase it into the shots:\n"
                    + temporal if temporal else ""),
            )
            if omit_lyrics:
                task = lfp.prompt_context(task, segment, plan, performer, performer_labels, session)
            body: Dict[str, Any] = {
                **llm_payload_from_session(session),
                "project_folder": folder,
                "scene_id": segment.get("id") or "",
                "builder_instruction_key": FRAME_INSTRUCTION_KEY if with_picture else INSTRUCTION_KEY,
                "t2i_prompt": task,
                "user_notes": "",
                "subject_context": "",
                "location_context": "",
                "no_character_present": ctx["no_character"],
                "performance_mode": "no_lip_sync" if ctx["visual_only"] else "singing",
                "lyric_text": ctx["lyric"],
                **emotion_expression_input(segment, session),
                "omit_lyrics_from_video_prompts": omit_lyrics,
                "lyric_cue_map": (segment.get("lyric_cue_map") or []) if omit_lyrics else [],
                "singers": ctx["singers"],
                "audio_mode": ctx["audio_mode"],
                "camera_motion_speed": ctx["camera_speed"],
                "character_motion_speed": ctx["character_speed"],
                "unload_after": False,
                "temperature": _number(params.get("temperature"), 0.45),
                "top_p": _number(params.get("top_p"), 0.92),
                "max_new_tokens": min(int(_number(params.get("max_new_tokens"), 4000)), max(600, int(budget["shot_chars"] / 2.5) + 250)),
            }
            if with_picture:
                body["image_references"] = [{"path": previous_frame, "frame_continuity_source": True}]
                body["frame_continuity_prompt"] = True
            return prepare_llm_payload(body)

        request = build_request(use_picture)
        try:
            result = vid_gen._generate_builder_t2v_prompt(request)
        except Exception as exc:  # a loaded model without image input
            if not use_picture:
                raise
            use_picture = False
            warnings.append(f"The loaded LLM could not read the previous scene's final frame ({exc}). The previous scene's last shot was used instead.")
            request = build_request(False)
            result = vid_gen._generate_builder_t2v_prompt(request)
        raw = _text(result.get("prompt") if isinstance(result, dict) else result)
        descriptions = sp.parse_shot_descriptions(raw, budget["shot_count"])
        if omit_lyrics:
            descriptions = lfp.apply_shots(descriptions, segment, plan, performer, performer_labels, session)
        elif cues:
            descriptions = [sp.enforce_cue_shot(text, cue) for text, cue in zip(descriptions, cues)]
        elif ctx["speaking"]:
            descriptions = [sp.speaking_wording(text, ctx["audio_mode"] == "built_in_audio") for text in descriptions]
        elif ctx["lyric"] and ctx["audio_mode"] != "built_in_audio" and labels:
            # The prompt must say what the character sings: the lyric goes in the shot as <d>[English] words.</d>.
            cast = [l for l in labels if l["kind"] == "subject"] or labels
            performer = f"{cast[0]['label']} ({cast[0]['name']})" if cast[0]["name"] else cast[0]["label"]
            descriptions = sp.ensure_quoted_lyrics(descriptions, segment.get("lyric_text") or ctx["lyric"], performer)
        if (ctx["audio_mode"] != "built_in_audio"
                and str(segment.get("performance_mode") or session.get("video_type") or "singing") == "singing"):
            descriptions = [lfp.strip_singing_articulation(text) for text in descriptions]
        if ctx["refmod_items"]:
            subjects = list(zip(labels, ctx["items"]))
            garments = [label for label, item in subjects if item["refmod"]["category"] == "clothing"]
            people = [label for label, item in subjects if item["refmod"]["category"] in ("character", "extra")]
            descriptions = [enforce_cast_labels(text, people, garments) for text in descriptions]
        core = sp.assemble_prompt(descriptions, plan, ctx["style"], style_text)
        styled = apply_fx(core, ctx["defaults"])
        if ctx["refmod_items"]:
            prompt = attach_refmod_labels(styled, ctx["refmod_items"])
        else:
            prompt = sp.wrap_reference_prompt(styled, frame) if structured else sp.compact_reference_prompt(styled, ctx["items"])
        prompt = append_temporal_world_effect(prompt, temporal)
        try:
            sp.validate_prompt(core, plan)
            if len(prompt) > sp.HARD_LIMIT:
                raise sp.ShotPromptError(
                    f"The MiniMax H3 prompt is {len(prompt)} characters, over the {sp.HARD_LIMIT} maximum by {len(prompt) - sp.HARD_LIMIT}.",
                    "MINIMAX_H3_PROMPT_TOO_LONG", len(prompt))
        except sp.ShotPromptError as exc:
            if exc.code == "MINIMAX_H3_REFERENCE_COMPOSITION_LEAK" and attempt < MAX_ATTEMPTS:
                continue
            if exc.code != "MINIMAX_H3_PROMPT_TOO_LONG" or attempt >= MAX_ATTEMPTS:
                raise
            last_length = exc.length
            target_limit = max(budget["fixed_chars"], target_limit - max(350, exc.length - sp.HARD_LIMIT + 250))
            continue
        return {"prompt": prompt, "characters": len(prompt), "shots": budget["shot_count"], "attempts": attempt,
                "model": request.get("lmstudio_model") or request.get("model_file"),
                "used_previous_frame": use_picture, "warnings": warnings, "timing_fields": timing_fields}
    raise ValidationError(f"Could not fit the prompt in {sp.HARD_LIMIT} characters after {MAX_ATTEMPTS} tries (last {last_length}).")


def _save_scene_prompt(project_id: str, scene_id: str, prompt: str, origin: str = "gemma", extra: Optional[Dict[str, Any]] = None):
    """Save a written prompt on its scene the way the Video Builder does. Returns the new revision."""
    with _BUILDER_SAVE_LOCK:
        folder, session = _get_active_session_and_folder(project_id)
        fields = {
            "minimax_h3_prompt": prompt,
            "minimax_h3_prompt_origin": origin,
            "minimax_h3_mode": MODE,
            "video_prompt_type": "rtv",  # what the Video Builder saves for reference-to-video scenes
            **(extra or {}),
        }
        for stored in session.get("segments") or []:
            if isinstance(stored, dict) and stored.get("id") == scene_id:
                stored.update(fields)
        return _persist_session(folder, session, scene_field_change(scene_id, list(fields))).get("revision")


def write_continued_scene_prompt(project_id: str, scene_id: str, previous_frame: str, previous_scene_id: str = "",
                                 params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Write one scene's prompt from the previous scene's rendered final frame and save it (the Builder's automatic prompt).

    Used right before a scene renders with ``latent_continuation_masked`` and ``continuity_prompt_from_last_frame``.
    """
    folder, session = _get_active_session_and_folder(project_id)
    cards = {str(c["id"]): c for c in scene_cards(session, folder)}
    ordered = sorted((x for x in session.get("segments") or [] if isinstance(x, dict)), key=lambda x: _number(x.get("start"), 0.0))
    position = next((i for i, x in enumerate(ordered) if x.get("id") == scene_id or str(i + 1) == str(scene_id)), -1)
    if position < 0 or str(ordered[position].get("id")) not in cards:
        raise ValidationError(f"Scene {scene_id} was not found.")
    segment = ordered[position]
    result = generate_scene_prompt(session, folder, segment, cards[str(segment.get("id"))], position, dict(params or {}), previous_frame=previous_frame)
    import datetime

    extra = {
        "minimax_h3_continuity_prompt_source_scene_id": previous_scene_id,
        "minimax_h3_continuity_prompt_frame_path": previous_frame if result.get("used_previous_frame") else "",
        "minimax_h3_continuity_prompt_created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    result["revision"] = _save_scene_prompt(
        project_id, str(segment.get("id")), result["prompt"],
        origin="previous_final_frame" if result.get("used_previous_frame") else "gemma", extra=extra,
    )
    sync_storyboard_files(project_id)
    return result


def create_minimax_prompts(
    project_id: str,
    params: Optional[Dict[str, Any]] = None,
    progress: Optional[Callable[[int, int, str], None]] = None,
    on_timing_queued: Optional[Callable[[str], None]] = None,
    check_cancel: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Write a MiniMax prompt for each scene that has none, saving after every scene.

    ``replace_existing`` rewrites all, ``scene_ids`` or ``limit`` narrow the set. A scene whose prompt
    fails is reported in ``failures`` and the rest continue.
    """
    params = dict(params or {})
    folder, session = _get_active_session_and_folder(project_id)
    cards = scene_cards(session, folder)
    if not cards:
        raise ValidationError("The project has no scenes. Create the timeline first.")
    wanted = {str(x) for x in (params.get("scene_ids") or [])}
    replace = bool(params.get("replace_existing"))
    segments = {s.get("id"): (i, s) for i, s in enumerate(sorted((x for x in session.get("segments") or [] if isinstance(x, dict)),
                                                                   key=lambda x: _number(x.get("start"), 0.0)))}
    targets = [
        c for c in cards
        if (not wanted or str(c["id"]) in wanted or str(c["scene_number"]) in wanted)
        and (replace or wanted or not _text(segments[c["id"]][1].get("minimax_h3_prompt")))
    ]
    limit = int(params.get("limit") or 0)
    if limit > 0:
        targets = targets[:limit]
    created: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    revision = session.get("revision")
    for done, card in enumerate(targets):
        if progress:
            progress(done, len(targets), f"Scene {card['scene_number']}")
        index, segment = segments[card["id"]]
        try:
            result = generate_scene_prompt(session, folder, segment, card, index, params,
                                           on_timing_queued=on_timing_queued, check_cancel=check_cancel)
        except (ValidationError, sp.ShotPromptError) as exc:
            failures.append({"scene_id": card["id"], "scene_number": card["scene_number"], "error": str(exc)})
            continue
        revision = _save_scene_prompt(project_id, card["id"], result["prompt"], extra=result["timing_fields"])
        created.append({"scene_id": card["id"], "scene_number": card["scene_number"], "characters": result["characters"],
                        "shots": result["shots"], "attempts": result["attempts"], "warnings": result.get("warnings") or []})
    if progress:
        progress(len(targets), len(targets), "done")
    # The Storyboard Builder reads its own saved copy (storyboard/storyboard.json) and the exported prompt files.
    synced = sync_storyboard_files(project_id) if created else {}
    return {"created": len(created), "failed": len(failures), "skipped": len(cards) - len(targets), "prompts": created,
            "failures": failures, "storyboard": synced, "revision": revision}


def run_minimax_prompts_job(job: Job, manager: JobManager) -> Dict[str, Any]:
    def report(done: int, total: int, label: str) -> None:
        manager.update_progress(job.id, 5.0 + 90.0 * done / max(1, total), "minimax_prompts", message=f"MiniMax prompts {done}/{total} ({label})")
    return create_minimax_prompts(
        job.project_id, job.params, progress=report,
        on_timing_queued=lambda prompt_id: manager.set_current_comfy_prompt(job.id, prompt_id),
        check_cancel=lambda: job.cancel_requested,
    )


def register_minimax_prompt_orchestrator_handlers(manager: Optional[JobManager] = None) -> None:
    manager = manager or get_job_manager()
    manager.register_handler("minimax.prompts", run_minimax_prompts_job)
