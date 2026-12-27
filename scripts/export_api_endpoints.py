"""Write Api_Endpoints.md: every Agent API v1 endpoint and what it does.

The route list (method, path, query parameters, body keys, If-Match, job or immediate) is read from
``agent_api/router.py`` by the same parser that builds ``openapi.json``. The descriptions are written here, in
``DESCRIPTIONS``. A route with no description fails the run, so the document cannot fall behind the router.

Usage (from the pack root, with the portable Python)::

    ..\\..\\..\\python_embeded\\python.exe scripts/export_api_endpoints.py          # write Api_Endpoints.md
    ..\\..\\..\\python_embeded\\python.exe scripts/export_api_endpoints.py --check  # exit 1 if stale or incomplete
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_openapi as oa  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "Api_Endpoints.md"
JSON_PATH = ROOT / "agent_api" / "endpoints.json"

# (section title, path prefix test) in display order. The first matching section wins.
SECTIONS = [
    ("Service and discovery", ("/health", "/meta", "/modes", "/refmods", "/models", "/events", "/queue")),
    ("Projects", ("/projects", "/pipelines")),
    ("Jobs", ("/jobs",)),
    ("LLM and prompt instructions", ("/llm", "/instructions")),
    ("Post-processing library", ("/post",)),
    ("Settings schema", ("/settings",)),
]

DESCRIPTIONS: Dict[str, str] = {
    "POST /projects/{pid}/scenes/{sid}/dialogue/craft": "Speaking only: create an LLM job using the saved runner, assigned character voice and elevenlabs_dialogue instruction preset. Optional dialogue object overrides the saved scene draft: speaker_id, text, delivery, allow_rewrite (default false), model_id (eleven_v4 default or eleven_v3). Returns editable tagged text; preserves spoken words unless rewriting is explicitly allowed. Does not call ElevenLabs or save the draft. Wait for the returned job ID.",
    "POST /projects/{pid}/scenes/{sid}/dialogue/generate": "Speaking only: explicitly generate one MP3 take with the saved ElevenLabs key and the chosen character's enabled voice. Optional dialogue overrides the saved scene_dialogue draft. Returns audio_data (MP3 data URL), audio_name, voice_id and dialogue. Uses credits; never retries automatically and does not write project state. Preview, then import via PATCH audio-settings with audio_data, audio_name, dialogue and If-Match to fit/ripple the scene.",
    "POST /projects/{pid}/references/subjects/{rid}/voice-design/description": "Speaking mode only: submit an LLM job to turn user_input (1–4000 characters) and an existing primary character into a reviewable voice_description. Uses the project's saved LLM Runner, and only an already loaded LM Studio model. Does not call ElevenLabs or persist the result. Wait for the returned job ID.",
    "POST /projects/{pid}/elevenlabs/voice-design/previews": "Speaking mode only: generate ElevenLabs Voice Design previews using the saved project key. Accepts voice_description (20–1000 characters), model_id (eleven_ttv_v3 default or eleven_multilingual_ttv_v2), and optional text (100–1000 characters; blank generates sample dialogue). Returns temporary generated_voice_id and base64 MP3 candidates. Uses account credits; does not save a voice or project state.",
    "POST /projects/{pid}/elevenlabs/voice-design/create": "Speaking mode only: explicitly create an account voice from a chosen preview. Accepts voice_name (1–256), voice_description (20–1000) and generated_voice_id. Returns permanent voice_id and name. Does not assign it or mutate the project. Assign with PUT references/subjects/{rid} elevenlabs_voice and If-Match. Never retries account creation automatically; after an ambiguous failure refresh voices before retrying.",
    "GET /projects/{pid}/elevenlabs": "Speaking mode only: read whether an ElevenLabs API key is saved to this project, plus revision. Never returns the key.",
    "PUT /projects/{pid}/elevenlabs": "Speaking mode only: explicitly save `api_key` to `elevenlabs_api_key_project`, like the Builder's LLM runner key. An empty string clears it. Stored in the project session; existing export credential handling applies. Supports If-Match. Never echoes the key.",
    "GET /projects/{pid}/elevenlabs/voices": "Speaking mode only: list one page of account voices using the saved project key. Returns voice_id, name, category, public HTTPS preview_url, has_more and next_page_token. Pass next_page_token for another page. Does not generate speech.",
    "POST /projects/{pid}/elevenlabs/test": "Speaking mode only: test the saved API key's Voices read access. Returns connected: true on success. Does not save a key or generate speech.",
    "GET /projects/{pid}/speaking-audio/defaults": "Speaking mode only: read project defaults for `silence_before`, `silence_after` (seconds, initially 0) and `fit_duration` (initially true).",
    "PATCH /projects/{pid}/speaking-audio/defaults": "Speaking mode only: patch `settings` (`silence_before`, `silence_after`: 0–60 seconds; `fit_duration`: boolean). Reposition scene-owned dialogue and resize/ripple scenes inheriting defaults. Independent music/effect tracks stay fixed. Source files and scene numbering are preserved. Supports If-Match; frozen timelines and running scene renders reject edits.",
    "GET /projects/{pid}/scenes/{sid}/audio-settings": "Speaking mode only: read scene overrides, effective/project settings, scene-owned dialogue clips, audio span, padded total duration, current scene duration, needs_render and the scene_dialogue editor draft. Uses the scene ID, not its position.",
    "PATCH /projects/{pid}/scenes/{sid}/audio-settings": "Speaking mode only: patch `settings` (`use_project_defaults`, `fit_duration`: booleans; `silence_before`, `silence_after`: 0–60 seconds). Optionally import base64/data-URL `audio_data` with `audio_name`, or remove owned dialogue with `clear_audio: true`. Also accepts a `dialogue` draft (speaker_id, text, delivery, allow_rewrite, model_id) saved on that scene as scene_dialogue. Generated audio and API keys are never stored in the draft. Fits duration to dialogue plus silence and ripples later scenes and attached audio; independent tracks stay fixed. Originals are preserved. Supports If-Match; frozen timelines and running scene renders reject edits.",
    # --- Service and discovery -------------------------------------------------------------
    "GET /health": "Health check: `healthy` or `degraded`, whether ComfyUI is up, its queue depth, whether FFmpeg is found and whether a GPU is available.",
    "GET /meta": "API version (`v1`), pack version and update date, schema version and the list of capabilities (projects, scenes, prompts, videos, latents, post, face fix, pipelines, jobs, events).",
    "GET /modes": "Supported image and video modes with their requirements and capabilities.",
    "POST /refmods": "Make a saved RefMod from pictures, like RefMods Studio's Create. Needs `name`, `type` (identity, clothing_men, clothing_women, background, generic, object, prop, vehicle or creature) and `paths` (picture files on this computer, one or more, in order). Optional: `crops` (one [x0, y0, x1, y1] or null per picture), `quality` (maximum, high, balanced by default, compact or draft), `mode` (`Full Reference` by default or `Compressed Reference`), `steps` (0 to 2000, default 500), `description` and `overwrite` (replace a RefMod of the same name). A bad request is a 400 with no job. Needs ComfyUI with ComfyUI-MiniMaxH3Mod and the MiniMax H3 video VAE. The job result has `path`, `folder`, `name`, `kind`, `tokens`, `latent_frames` and `canvas`. Then pick the RefMod on a card with PUT references/subjects/{rid}: `source: \"refmod\"` and `refmod: {\"name\": \"<type>/<name>\"}`.",
    "GET /refmods": "Saved RefMods in models/refmods with their type (folder), kind, frame count, tokens and description. Filter with `folder` (for example `identity`). A project switched to the RefMod pipeline (`pipeline: refmod` in the MiniMax H3 settings) renders from these.",
    "GET /refpacks": "Saved RefPacks (`models/refmods/packs/<type>/<name>`): one file holding everything a character, place or thing needs, in named parts (face and body, outfits, voice, motion, style). Each pack has `name`, `pack_type`, `description`, `prompt_notes`, `features`, `parts` (`id`, `role`, `label`, `default`, `kind`, `count`, `tokens`), `tokens` (default parts) and `prompt_guide`, which says how to write prompts that use it. Filter with `type`, or ask for one with `name`. The answer also lists the `types` and which reference kinds each part `roles` may hold.",
    "POST /refpacks": "Make a RefPack, like the Video Builder's RefPack Studio, as a GPU job. Needs `name`, `type` (character, creature, location, outfit, style, object, prop, vehicle, motion or voice) and `parts`, at least one of them the type's own role. Each part: `role` (identity, outfit, location, style, object, motion or voice), `label`, optional `id` and `description`, `default` (switched on when the pack is added to a card; only the first outfit is on unless you say) and `sources`: `{refmod: name}` (a saved RefMod, copied unchanged; a RefMod made from several pictures gives one reference per picture), `{pack: name, part: id}` (a part of a saved pack), `{image: path, crop?}`, `{video: path}` (up to 10 seconds) or `{audio: path, start?, seconds?}` (up to 30 seconds). Optional: `description`, `prompt_notes`, `quality` for new pictures and `overwrite`. A bad request is a 400 with no job. The job result is the saved pack with its `prompt_guide`. Then bind it with PUT references/subjects/{rid}: `source: \"refmod\"` and `refmod: {\"name\": \"packs/<type>/<name>\", \"parts\": [..]}`.",
    "GET /models": "Models, checkpoints and LoRAs installed in ComfyUI, grouped by type.",
    "GET /events": "Server-sent events stream of job and project events, with a keep-alive every 15 seconds. Filter with `project_id`.",
    "GET /queue": "Summary of the API job queue: running, queued and finished jobs.",
    # --- Jobs ------------------------------------------------------------------------------
    "GET /jobs": "List jobs, newest first. Filter with `project_id`, `status` and `type`.",
    "GET /jobs/{id}": "One job: status (`queued`, `running`, `succeeded`, `failed`, `cancelled`, `interrupted`), progress, result and error.",
    "GET /jobs/{id}/log": "The job's progress log. Pass `since` (a sequence number) to read only new lines.",
    "POST /jobs/{id}/cancel": "Cancel a queued or running job. A running ComfyUI render is interrupted.",
    "POST /jobs/{id}/retry": "Start a failed or interrupted job again. `resume: true` skips work that already finished.",
    # --- LLM and instructions --------------------------------------------------------------
    "GET /llm/active": "Which LLM the API would use right now, for a project (`project_id`) or, with none, for a new project (your saved model defaults). For LM Studio this is the model that is loaded. For Gemma Local it lists `model` (text) and `vision_model` (image steps; the same file unless the LLM Runner sets a separate vision model). The API never loads or switches a model.",
    "GET /llm/models": "Models the configured LLM provider offers. `provider` selects LM Studio, an own server or an API provider.",
    "POST /llm/test": "Send a short test request to the configured LLM runner and report whether it answers.",
    "POST /llm/unload": "Free the memory held by the built-in LLM runners (clears their caches and the CUDA cache). It does not touch LM Studio.",
    "GET /instructions": "List the prompt-writing instructions (system prompts) the LLM steps use, with their override state.",
    "GET /instructions/{key}": "One instruction's current text, its default and whether a project override is set.",
    "PUT /instructions/{key}": "Save an instruction override for a project or for all projects.",
    "DELETE /instructions/{key}/override": "Remove an override and return to the built-in instruction.",
    "PUT /instructions/presets/{name}": "Save the current text of an instruction as a named preset.",
    "POST /instructions/presets/{name}/load": "Load a named preset into an instruction.",
    # --- Post-processing library -----------------------------------------------------------
    "GET /post/luts": "List the available LUT (color look-up table) files.",
    "POST /post/luts/upload": "Upload a LUT file (base64 `content` and `filename`).",
    "DELETE /post/luts/previews/{id}": "Delete a LUT, grain or color preview file the API created.",
    "GET /post/adjust/presets": "List the saved color and tone adjustment presets.",
    "PUT /post/adjust/presets/{name}": "Save a color and tone adjustment preset (`settings`).",
    # --- Settings schema -------------------------------------------------------------------
    "GET /settings/minimax-h3/schema": "Every MiniMax H3 video setting that can be patched under the `minimax_h3` group: type, default, allowed values and limits. `continuity_mode` takes `latent_continuation_masked` (the previous scene's latent is protected at the start of the next, Single and 2 Pass), `latent_context_frames` takes 39, 90, 141 or 192 for it, and `location_transition_preset` takes `masked`.",
    # --- Pipelines -------------------------------------------------------------------------
    "POST /pipelines/from-song": "Song to final video in one job: create the project if needed, attach audio and lyrics, make the scenes, then run the full build.",
    "GET /projects/{project_id}/pipelines/plan": "Dry-run plan for the full build: steps, estimated GPU minutes and missing prerequisites.",
    "POST /projects/{project_id}/pipelines/build-full-video": "Run the whole build for an existing project (prompts, images, videos, stitch) as one job.",
    "POST /projects/{project_id}/pipelines/build-flf": "Run the first/last-frame (FLF) build for an existing project as one job.",
    # --- Projects --------------------------------------------------------------------------
    "GET /projects": "List projects found in the allowed project roots. `root` limits the search to one root.",
    "POST /projects": "Create a project: folder, empty session seeded with your saved model defaults. Body: `name`, optional `template_from`.",
    "GET /projects/{pid}": "The project with its settings, scenes, audio, story and references. `include` picks some of those groups and/or top-level session keys by name (e.g. `audio_path`, `detected_tempo_bpm`, `flux_reference_builder`; API keys come back blank). A Builder session key the project has not saved yet comes back empty (`{}` for `flux_reference_builder`, `builder_story_layer` and `builder_storyboard_defaults`, otherwise `null`). A name that is not a Builder session key is a 400 that lists it.",
    "DELETE /projects/{pid}": "Delete a project folder from disk. Needs `confirm` equal to the project id.",
    "POST /projects/{pid}/duplicate": "Copy a project to `new_name`. `options` chooses what to keep (scenes, mappings, notes, prompts, media).",
    "POST /projects/{pid}/export": "Build a zip of the project for backup or sharing.",
    "POST /projects/{pid}/validate": "Check the project is consistent: files exist, scene timing, references, settings.",
    "GET /projects/{pid}/summary": "Compact status: scene counts, how many have images, prompts and videos, total duration.",
    "GET /projects/{pid}/assets": "Files in the project folder: images, videos, thumbnails, audio and final videos.",
    "GET /projects/{pid}/settings": "Effective settings in every group, including all MiniMax H3 options.",
    "PATCH /projects/{pid}/settings": "Change grouped settings with If-Match revision checking. minimax_h3_image accepts H3 Image model, sampling, delivery resize, seed and LoRA settings. This activates H3 Image in the Builder while preserving the previous Flux preset. GET settings and GET modes expose the H3 defaults. Existing video/image/LLM groups retain their behavior.",
    "POST /projects/{pid}/settings/preflight": "Check the saved settings against the chosen video and image modes and report problems before rendering.",
    # --- Audio and lyrics ------------------------------------------------------------------
    "PUT /projects/{pid}/audio": "Attach the song: a file path (`audio_path`) or uploaded data (`audio_data`, `audio_name`). Saves the waveform peaks, beats and tempo.",
    "POST /projects/{pid}/audio/stems": "Split the project's song into stems with Demucs (the Audio Mask's splitter, on the whole song) and write a vocal-free mix. Optional: `audio_path` (default the project song), `model_name` (htdemucs by default, htdemucs_ft, mdx_extra or htdemucs_6s), `device` (auto, cuda or cpu) and `input_gain_db` (-24 to 24, raise it when the vocals are quiet). The job result has `vocals_path`, `no_vocals_path`, `stems` (a wav for each stem), `model_name` and `duration_seconds`. The files are in project_audio/stems. To render a scene without the singer's voice, send `audio_path: <no_vocals_path>` in the render params, so a face that is not the singer has nothing to lip-sync to.",
    "GET /projects/{pid}/audio/waveform": "Waveform peaks for drawing the audio. `peaks` sets how many.",
    "POST /projects/{pid}/audio/silent": "Create a silent audio track of a given `duration` instead of a song.",
    "GET /projects/{pid}/audio/beats": "Beat markers and detected tempo.",
    "PUT /projects/{pid}/audio/beats": "Replace the beat markers (`beats`) and tempo (`tempo_bpm`).",
    "GET /projects/{pid}/lyrics": "The project's lyrics text and the lyric text on each scene.",
    "PUT /projects/{pid}/lyrics": "Set the lyrics (`lyrics_text`) or an SRT (`srt_text`). The text is the reference Line Mapping works from.",
    "POST /projects/{pid}/lyrics/align": "Time the song's words and write them onto the scenes already on the timeline (scene timing, images and videos are not changed), turn on the lyric lane and save the timed lines. Uses ElevenLabs Scribe on the vocals when a key is saved (this spends credits), else local Whisper; `use_elevenlabs: false` forces Whisper and `words` ([{text, start, end}]) supplies timings from elsewhere. Without lyrics the words are transcribed from the song. `replace_all: false` fills only scenes with no lyric, `apply_to_timeline: false` only saves the timing. The result gives `scenes_updated`, `source` and `warnings`.",
    # --- Timeline --------------------------------------------------------------------------
    "POST /projects/{pid}/timeline/from-lines": "Make the timeline scenes from the lyrics, like Line Mapping: one scene per lyric line, short scenes merged and long ones split to fit `min_scene_seconds` and `max_scene_seconds`. Turns on the lyric lane. Times the words like `lyrics/align` (ElevenLabs when a key is saved, else Whisper; without lyrics it transcribes the song).",
    "POST /projects/{pid}/timeline/enforce-length": "Merge scenes shorter than `min_scene_seconds` and cut scenes longer than `max_scene_seconds`. `dry_run` shows the plan only. Scenes with rendered video are left alone.",
    "POST /projects/{pid}/timeline/close-gaps": "Remove gaps between scenes by moving later scenes earlier.",
    "POST /projects/{pid}/timeline/snap": "Snap scene boundaries to a beat within 0.14 s: one edge (`scope` `edge`, with `scene_id` and `edge`) or every scene start (`scope` `all`). Returns how many scenes `moved`; an unknown `scope` is refused.",
    "POST /projects/{pid}/timeline/bulk": "Rebuild or extend the whole timeline from text. `mode` is `durations`, `ranges` or `markers`; `action` is `replace` or `append` (`append_start` sets where appended scenes begin). A line can end with the words for its scene, for example `12.5 --> 16.0 Hello darkness`. On `replace`, when no line carries words, the lyrics of the scenes being replaced move onto the new scenes by time, so they are not lost. Returns `scene_count`, `scenes_with_lyrics` and `lyrics` (`from_text`, `carried_over` or `none`).",
    "POST /projects/{pid}/timeline/calibrate": "Shift all beat markers by `offset_seconds`.",
    "GET /projects/{pid}/timeline/notes": "The timed Timeline Notes (the Builder's `+ Timeline Note` markers, saved as `timeline_markers`): `id`, `start` and `end` seconds (`end` is `null` for a point note), `type`, `label`, `note`, and `scene_ids`, the scenes each note overlaps. Story Arc generation uses them as timed story events.",
    "POST /projects/{pid}/timeline/notes": "Add a timed Timeline Note. `start` (seconds, required), `end` (later than `start`; leave out or `null` for a point note), `type`, `label`, `note`, optional `id`. The open Video Builder shows it.",
    "PATCH /projects/{pid}/timeline/notes/{nid}": "Change the sent fields of a timed Timeline Note (`start`, `end`, `type`, `label`, `note`). The id never changes; `end: null` makes it a point note.",
    "DELETE /projects/{pid}/timeline/notes/{nid}": "Delete a timed Timeline Note.",
    # --- Scenes ----------------------------------------------------------------------------
    "GET /projects/{pid}/scenes": "List scenes. Filter with `has_image`, `has_prompt`, `has_video` and `status`.",
    "POST /projects/{pid}/scenes": "Insert a scene (`position`, `ref_scene_id`, `duration`, `label`, `notes`, prompts). Later scene files are renumbered.",
    "POST /projects/{pid}/scenes/bulk": "Apply several scene operations in one atomic change. `operations` is a non-empty list of objects: `{\"op\": \"move\", \"scene_id\", \"start\", \"ripple\"}`, `{\"op\": \"resize\", \"scene_id\", \"duration\" or \"end\", \"ripple\"}` or `{\"op\": \"patch\", \"scene_id\", \"fields\": {...}}`. `scene_id` is a scene id or its number on the timeline. An operation with another `op`, a missing field or an unknown scene fails the whole batch with a 400 or 404 and saves nothing.",
    "GET /projects/{pid}/scenes/{sid}": "One scene: timing, lyrics, story beat, prompts (including `minimax_h3_prompt`), approved image, rendered video with its thumbnail, and scene audio. Each file is `null` when it does not exist. `scene_card` is the complete Storyboard scene card with every field PATCH can edit (Director Notes `timeline_note`, Video Notes `motion_summary`, Planning Notes `notes`, camera, performance, references, triggers and prompts). Read-only, under the Builder's own names: `audio_mask` (the scene's Audio Mask stems, or `null`), `use_scene_minimax_h3_settings` and the scene's own `minimax_h3_settings` (its locked MiniMax H3 settings such as `continuity_mode`, or `null`), and the continuity its last render used, `minimax_h3_continuity_mode_used` and `minimax_h3_continuity_source_scene_id`. `minimax_h3_attention` is the attention the scene renders with, resolved like the render (scene settings when locked, else the project's): `source` (`scene` or `project`), `render_pass`, `sage_attention`, `use_memory_efficient_sage_attention`, `block_sparse_attention` and `block_sparse_attention_by_pass`. The scene list leaves these out.",
    "PATCH /projects/{pid}/scenes/{sid}": "Edit a scene card. Scene-card fields are saved on the timeline scene with the Builder's keys and on the Storyboard card (when the project has a saved Storyboard, or the field is one only the card stores), and the open Video Builder and Storyboard show the change: `timeline_note` (Director Notes; alias `director_note`), `i2v_notes` (Video Notes; saved as `motion_summary` on the card; aliases `video_notes`, `motion_summary`), `notes` (Planning Notes), `prompt_summary` (card only), `label`, `lyric_text` (alias `lyrics`; sets `lyric_no_lip_sync` from the text unless you send it), `lyric_section`, `story_beat`, `lyric_singers`, `lyric_cue_map`, `lyric_no_lip_sync`, `lyric_instrumental`, `lyric_performance_mode`, `lyric_shot_word_timing_enabled`, `speaker_assignments`, `shot_type`, `camera_motion`, `character_motion`, `no_character_present`, `performance_mode` (`singing`, `speaking`, `no_lip_sync`), `performance_style`, `facial_performance`, `facial_performance_custom`, `emotion_expression_tags` (up to 1200 characters; scene mood/expression direction interpreted by the LLM), `include_microphone`, `audio_direction`, `continuity`, `flf_start_state`, `flf_transformation`, `flf_end_state`, `flf_carry_forward`, `video_style`, `video_style_custom`, `temporal_world_effect_override`, `temporal_world_effect_custom`, `trigger_phrase`, `trigger_position` (card only), `video_prompt_type`, `subject_ids` (the scene's characters) and `location_id` (the Reference Builder scene maps), `image_prompt` and `video_prompt` (written like a Builder prompt edit for the project's image model and video engine; `video_prompt_origin`), `minimax_h3_pass2_prompt`. Also the single fields `t2i_prompt`, `i2v_prompt`, `enhance_prompt`, `minimax_h3_prompt`, `flux_prompt`, `nb_prompt`, `flow_gpt_prompt`, `ernie_t2i_prompt`, `minimax_h3_i2v_frame_mode` (`normal` or `flf`, per scene), `first_last_frame_end_image_path` (explicit last image for I2V FLF), `minimax_h3_continuation_direction` (what a scene continued with `latent_continuation_masked` does after its first moments, one smooth movement, no cut), `minimax_h3_continuation_start_seconds` (second of that scene where the direction starts: 0.5 by default, at most half the scene, `null` resets), `start`, `end`, or per-scene `use_scene_*` / `*_settings`. `use_scene_minimax_h3_settings` must be a boolean, and `minimax_h3_settings` is checked against GET /settings/minimax-h3/schema (for example `sage_attention`, `use_memory_efficient_sage_attention`, `use_block_sparse_attention`, `two_pass_use_block_sparse_attention`, `pass1_use_block_sparse_attention`, `pass2_use_block_sparse_attention`) and merged into the scene's saved settings; an invalid value returns 400 and nothing is saved. Only the keys sent change; an empty string, `false`, `0` or `[]` is saved as sent, so a field can be cleared or turned off. A field that cannot be patched returns a validation error that lists the supported fields, and nothing is saved. `storyboard_card` in the reply lists the Storyboard card fields that changed. The scene_defaults object stores per-scene Scene Defaults under the project setting names (camera_flow, camera_motion_speed, character_motion_speed, minimax_h3_cut_frequency, minimax_h3_cut_style, performance/facial fields and visual options); false, zero and empty values are explicit overrides. Story arc detail stays project-wide. Nonempty scene_defaults objects merge existing overrides; an empty object clears that record.",
    "DELETE /projects/{pid}/scenes/{sid}": "Delete a scene. `ripple` closes the gap. Later scene files are renumbered.",
    "POST /projects/{pid}/scenes/{sid}/split": "Split a scene at `at_time`. `clear_right_media` drops the media on the new right half. Lyrics follow their words.",
    "POST /projects/{pid}/scenes/{sid}/merge": "Merge a scene with its neighbour (`with_direction`: previous or next). Lyrics are joined.",
    "POST /projects/{pid}/scenes/{sid}/move": "Move a scene to `start_time`. `ripple` shifts the others.",
    "POST /projects/{pid}/scenes/{sid}/resize": "Change a scene's length (`duration` or `end_time`). `ripple` shifts the others.",
    # --- References ------------------------------------------------------------------------
    "GET /projects/{pid}/references": "Characters, locations and the scene mappings.",
    "PUT /projects/{pid}/references/subjects/{rid}": "Create or update a character (name, description, `reference_type`, voice, trigger phrase, `image`). To render with a saved RefMod, send `source: \"refmod\"` and `refmod: {\"name\": \"vehicle/C8_Corvette\", \"strength\": 1}` (a name from GET /refmods, strength 0 to 1, default 1): the folder, type, kind, tokens and frames are read from the RefMod file, and an unknown name is a 400. A RefPack name from GET /refpacks binds the same way, and `refmod.parts` (part ids) says which parts the card uses (the pack's defaults when left out); a new card takes the pack's `reference_type`. `source: \"image\"` takes the RefMod off again. In Speaking mode also accepts `elevenlabs_voice`: {enabled: boolean, voice_id: string, name: string}. Enabled assignments require a voice ID and a primary character reference. Also accepts elevenlabs_voice_design editing fields: user_input, voice_description, preview_text, voice_name, model_id. Only durable draft fields are stored; preview audio and temporary IDs are discarded. Preserves existing voice and design fields when omitted; supports If-Match.",
    "PUT /projects/{pid}/references/locations/{rid}": "Create or update a location (name, description, trigger phrase, optional `image`). Fields that are not sent keep their saved value. `source: \"refmod\"` with `refmod: {\"name\", \"strength\", \"parts\"}` binds a saved RefMod or RefPack, as on a character.",
    "DELETE /projects/{pid}/references/{kind}/{rid}": "Delete a character or location (`kind` is `subjects` or `locations`) and its scene mappings.",
    "GET /projects/{pid}/references/scene-mapping": "Read which characters, locations, ingredients and extras each scene uses. A scene maps to one location here. To see every reference a MiniMax scene can pick from, and the order it sends, use `GET /projects/{pid}/scenes/{sid}/minimax-references`. Add `?include=scenes` (every scene) or `?scene_id=<id or number>` (one scene) to also get `pipeline` and `scenes`: each scene's `scene_id`, `scene_number`, `label`, `no_character_present` and `cards` (subjects, extras, location, ingredients in that order, as mapped), each with `map`, `card_id`, `name`, `reference_type`, `source` (`refmod` or `image`), `refmod` (`name`, `found`, `kind`, `tokens`, `strength`, read from the RefMod file like the render, or `null`) and `picture` (`path`, `exists`, or `null`). Read-only. An unknown include returns 400.",
    "PUT /projects/{pid}/references/scene-mapping": "Set which characters, locations, ingredients and extras each scene uses. Sending `subjects` or `locations` also turns on that \"use reference\" switch, as the Builder does.",
    "GET /projects/{pid}/scenes/{sid}/minimax-references": "What the Video Builder's Choose MiniMax References button shows for a scene: `available` (every character, extra, location and ingredients sheet with an image, each with its `key`, whether the scene mapping already picks it, and its `image_number` when selected), `selected` (the order sent to MiniMax), `custom` (chosen by hand or following the scene mappings), `automatic_keys` and the `limits` (`max_choices` is 8: a scene sends at most 8 references, and the scene image used as Image 1 is a ninth image) and `over_limit_by` (how many mapped references the render leaves out). `pipeline` says which view you got: `standard` (the view above) or, when the MiniMax H3 project renders with RefMods, `refmod`: `items` in render order, each with its prompt `label` (`<Video N>`, `<Picture N>`, `<Audio N>`), card, `category`, `reference_type` (props included), `strength`, `tokens` and `source` (`refmod` name, `found`, `kind`, `frames`, `canvas`, read from the RefMod file like the render), `labels`, `tokens` (`total`, `limit`, `over_limit`, `imbalance`), `warnings` and `editable: false`. A RefPack gives one item per part, with `labels` (one per picture), `parts` and `source.type` `refpack`; the scene then also has `refpacks` (each pack card with `parts_on`, every part and a `prompt_guide` written with this scene's labels) and `scene_pack_parts`. The scene audio is `<Audio 1>`, so a pack's voice is `<Audio 2>` or later.",
    "PUT /projects/{pid}/scenes/{sid}/minimax-references": "Choose the ordered MiniMax references for a scene: `keys` is the list from `available` (for example `[\"subject:ava\", \"location:roof\", \"location:alley\"]`, several locations are allowed), or `automatic: true` to follow the scene mappings again. Unknown or repeated keys and too many keys are refused with the allowed keys listed. In a RefMod project the render ignores this order, so the call returns 422 NOT_SUPPORTED_FOR_MODE and saves nothing; change the scene's references with PUT /references/scene-mapping instead. A RefMod project does take `pack_parts` here: `{\"pack_parts\": {\"<card id>\": [\"face\", \"voice\"]}}` chooses what that RefPack card sends in this scene (`null` removes the scene's choice) and answers with the RefMod view. _(If-Match)_",
    "POST /projects/{pid}/references/{kind}/{rid}/describe": "Describe a character or location image with the project's LLM (Gemma Describe) and save the description.",
    "POST /projects/{pid}/references/{kind}/images/generate": "Generate reference images sequentially as one tracked GPU job. Supports minimax_h3_image and Krea modes with the same settings and generate_prompt option as single-card generation. ref_ids restricts the batch; only_missing defaults true. All selected cards are validated before queueing. Stops on cancellation/failure and preserves completed outputs.",
    "POST /projects/{pid}/references/{kind}/{rid}/image/generate": "Generate and save a subject or location reference image as a GPU job. mode minimax_h3_image uses H3 Image at 5472x3072 by default, resized to output_width/output_height (1920x1080 defaults); krea2 and krea2_2pass retain Krea generation/refinement. kind is subjects or locations, rid is a saved card ID. prompt defaults to the card description; generate_prompt true first asks the saved LLM to write the selected model reference prompt. H3 settings overrides include unet_name, clip_name, vae_name, seed/seed_mode, use_loras, lora_count and loras [{name,strength}]. image_ingredients accepts ordered path/data references for editing. Existing image files are preserved. Poll job_id. Invalid cards, modes or settings shapes fail before a job is submitted.",
    "POST /projects/{pid}/references/locations/extract": "Create Reference Builder location cards from the saved Storyboard story (idea, arc and brief), preserving its named places and visual details. Without a story, scout filming locations from lyrics and scene notes. `style_theme` steers appearance. No images or location mappings are required. Existing cards and images are kept; missing descriptions are filled. Runs as a job.",
    "POST /projects/{pid}/references/assign-scenes": "Assign characters and locations to scenes by pattern (`random`, `rotate`, `blocks`, `unchanged`). `dry_run` previews.",
    # --- Story -----------------------------------------------------------------------------
    "GET /projects/{pid}/story": "The saved story layer: idea, arc, brief.",
    "PUT /projects/{pid}/story": "Replace the saved story layer.",
    "PUT /projects/{pid}/story/settings": "Save the Storyboard scene defaults (`defaults`: every key the Builder saves in `builder_storyboard_defaults`, e.g. video style, camera flow, motion speeds, cut frequency, short film planning, temporal and FX settings, plus `story_arc_detail`) and the story fields (`story`: every key of `builder_story_layer`, e.g. `enabled`, idea, strength, world style). Story Mode fields: `story_book_text` replaces the book (parsed into chapters and settings: `Chapter N: title`, then `Setting: name`), `story_settings` (setting looks: a list of `{id, name, look}`, ids as the book gave them), `story_acts` (a list of `{id, chapter_id, title, summary, cast_ids, scene_ids, location_note, direction}`, refused unless every scene is in exactly one act, in order), `story_scene_plan` (a list of `{scene_id, act_id, story_slice, spot, mood, performance_mode, cast_ids, continues_previous, continuation_direction}` with `performance_mode` singing, speaking, no_lip_sync or instrumental; it also sets each scene's performance, maps each planned scene's `cast_ids` onto the scene and makes a scene that continues its predecessor a masked continuation) `story_spot_min_scenes` (1-20), `story_cast_ids` (subject ids the story is about; empty means every card) `story_allow_new_cast` (true lets the story add people with no card) and `story_video_style` (`music_video`, `spoken` or `story_only`: how the story is told on screen).",
    "POST /projects/{pid}/story/{step}": "Write a story step with the project's LLM. `step` is `arc` (from the story idea, lyrics and saved timed Timeline Notes), `brief` or `beats` (references and location mappings are optional: use supplied locations when available, otherwise develop reusable named settings from the available story context; then POST /references/locations/extract to create location cards). `beats` writes a beat per scene without one (`replace_existing`, `scene_ids`, `limit`). Story Mode steps: `book` (the story book from `story_idea` and `tone_notes`; lyrics set mood only), `split` (a story you wrote, sent as `text`, divided into chapters with a setting each, every word kept), `convert` (an older project's song-section story arc becomes the book the same way; the arc is kept), `remove_people` (rewrite the book without the people in `names`, so only the story cast is left; acts and plan are cleared), `chapter` (rewrite `chapter_id` following `direction`), `cast` (story characters with no card yet; nothing saved), `acts` (each chapter gets a run of scenes and is split into acts; `chapter_id` rebuilds one chapter; timed Timeline Notes stay inside one act) and `plan` (each scene of each act gets `story_slice`, `spot` inside the chapter's setting, `mood` and `performance_mode`; `act_id` rebuilds one act; `spot_min_scenes` overrides the saved scenes-per-spot). The plan also writes each scene's performance to the timeline (`performance_mode`, `lyric_no_lip_sync`). `locations` gives each chapter setting a look and each place a location card named `Setting - Spot`, and maps every scene to its spot (`flux_reference_builder.scene_map`); it uses the story and `style_theme` only, never the lyrics. Run it before the acts (no plan yet) and it finds the places inside each chapter setting, the Story Builder's Places tab, keeping the location cards you made by hand. Run it with `map_only: true` after the plan and it asks the LLM nothing: each scene is mapped to the card of its spot, and a card is linked to its setting and acts. `regenerate_looks` rewrites setting looks, `replace_descriptions` rewrites card text (images are never touched). Director, Video and Planning Notes and timed notes win over the story. The book is saved in the story layer as `story_book`, `story_book_text` and `story_settings`; edit the text with PUT /story/settings `story.story_book_text`. Each step also updates the Storyboard Builder's saved copy.",
    # --- Prompts ---------------------------------------------------------------------------
    "POST /projects/{pid}/minimax-prompts": "Write MiniMax H3 reference-to-video prompts with the project's LLM for scenes that have none (`replace_existing`, `scene_ids`, `limit`). Multi-shot singing scenes using supplied audio automatically run Stable-ts word timing first; complete cue timings are preserved. Requires scene lyrics, a mapped singer and project/custom audio. Timing failure stops that scene prompt. Saves lyric_cue_map, lyric_performance_mode and lyric_shot_word_timing_enabled with the prompt. Runs as a GPU job; the MCP minimax_prompts tool uses this same route. Timed lyric cues assign each shot its own words and vocal interval. Saves them on the scenes and in the Storyboard Builder's copy (`storyboard/storyboard.json` and the `prompts/` files). Needs a mapped character with an image on each scene. Prompts use compact picture-grounded shot prose by default; use_structured_outputs enables the reference definitions, summary, retention analysis and soundscape sections.",
    "POST /projects/{pid}/prompts/concepts": "Write scene concept prompts for the whole project with the LLM.",
    "POST /projects/{pid}/prompts/motion-notes": "Write motion and camera notes for scenes with the LLM.",
    "POST /projects/{pid}/prompts/batch": "Write image or video prompts for many scenes (`kind`, `scope`, `run_mode`, `scene_ids`). Image prompts use each scene's notes, lyric and references.",
    "POST /projects/{pid}/scenes/{sid}/prompts/image": "Write a scene image prompt with the saved LLM. mode minimax_h3_image uses H3 four-section instructions and up to eight ordered references; no references uses text-only generation. Global and scene H3 selections and instruction overrides are respected. user_notes and image_ingredients override saved inputs.",
    "POST /projects/{pid}/scenes/{sid}/prompts/video": "Write one scene's video prompt with the LLM (`mode`), from its image prompt, motion notes and references.",
    "POST /projects/{pid}/scenes/{sid}/prompts/video-chained": "Write one scene's video prompt continuing from the previous scene's last frame, using the scene's own prompt, notes and references.",
    "POST /projects/{pid}/scenes/{sid}/prompts/enhance": "Improve an existing scene prompt with the LLM.",
    "POST /projects/{pid}/scenes/{sid}/prompts/edit": "Rewrite an existing scene prompt following an instruction.",
    "GET /projects/{pid}/scenes/{sid}/prompts/context": "The context brief an outside agent needs to write a prompt itself: cast, cut plan and character budget (`kind`). A scene continued with `latent_continuation_masked` also gets a `continuation` block: `hold_seconds`, the scene's `direction` and the `rules` for writing it as the next moment of the previous scene's take.",
    "POST /projects/{pid}/scenes/{sid}/prompts/minimax/assemble": "Build a MiniMax prompt from shot descriptions you provide (`shots`, `mode`). `save` stores it. A reference-to-video prompt gets the same subject definitions and soundscape as `minimax-prompts`.",
    "POST /projects/{pid}/scenes/{sid}/prompts/minimax/validate": "Check a MiniMax prompt against the length and format rules.",
    "PUT /projects/{pid}/scenes/{sid}/prompts/{field}": "Set a prompt field directly (`t2i_prompt`, `i2v_prompt`, `minimax_h3_prompt`, ...). Body: `prompt`, `origin`.",
    # --- Images ----------------------------------------------------------------------------
    "POST /projects/{project_id}/scenes/{scene_id}/image/generate": "Generate a scene image with ComfyUI. mode minimax_h3_image uses saved H3 settings and ordered mapped character/location images plus enabled global and scene ingredients. Explicit image_ingredients (up to eight) replaces that list; [] creates from text. H3 defaults to 16 MP with output_width/output_height controlling delivery resize. Select LoRAs with use_loras, lora_count and loras [{name,strength}]; model/seed/sampling overrides are supported. Krea modes retain existing behavior. The mode defaults to the project selection. Returns a tracked GPU job.",
    "POST /projects/{project_id}/images/generate": "Generate scene images sequentially with the same mode/settings as scene image generation, including minimax_h3_image, ordered references and LoRAs. scene_ids restricts targets; run_mode controls missing versus regenerated images. Honors cancellation and preserves completed outputs.",
    "POST /projects/{project_id}/scenes/{scene_id}/image/approve": "Approve one generated image as the scene's image (`image_path`).",
    "POST /projects/{project_id}/scenes/{scene_id}/image/revert": "Step through the scene's image history (`index` or `delta`).",
    "PUT /projects/{project_id}/scenes/{scene_id}/image": "Set the scene image from a file (`source_path`) or upload (`image_data`).",
    "DELETE /projects/{project_id}/scenes/{scene_id}/image": "Remove the scene's image.",
    "POST /projects/{project_id}/scenes/{scene_id}/image/from-video-frame": "Take the scene image from a frame of a video (`source_video_path`).",
    # --- Video -----------------------------------------------------------------------------
    "POST /projects/{project_id}/scenes/{scene_id}/video/render": "Render one scene's video with ComfyUI (`mode`, e.g. `minimax_h3`). To render against another sound than the project song, send `audio_path` (for example the `no_vocals_path` of POST audio/stems). Trims to the exact timeline length and saves it as `video_NNNN-audio.mp4`. Set `audio_mode: built_in_audio` in the MiniMax settings for H3 voices and sound (all MiniMax video modes and supported passes, including 2 Pass Advanced). With `continuity_mode: latent_continuation_masked` the previous scene must be rendered first (`PREDECESSOR_MISSING` otherwise); it works in Single and 2 Pass. When `continuity_prompt_from_last_frame` is also true, the scene's prompt is first written by the LLM from the previous scene's rendered final frame (the Video Builder's automatic prompt), saved on the scene, and then rendered. A `prompt` in `params` skips that. `render_phase` (MiniMax 2 Pass or 2 Pass Advanced only) matches the Builder's draft buttons: `draft` renders pass 1 only and saves its latent under `minimax_drafts/` (the scene gets `minimax_h3_draft` and the job result a `draft_id`); `finalize` runs pass 2 from that saved latent and replaces the draft video (the scene's timing and diffusion model must be unchanged, or render a new draft); `full` (default) runs both passes; `redecode` makes the video again from the scene's saved latent with no sampling, for a finer file than the render wrote (any MiniMax H3 scene that plays the song or another audio file, not built-in audio). Send `crf` (0 to 30, default 12; the render is 19) for the quality of the new video. The previous video is backed up, the latent and the next scene's continuation are untouched, and it is refused when the scene's settings or timing changed since it was rendered. The result of a 2 Pass render carries `chunked_pass2` (`enabled`, `windows`, `rendered_seconds`, `reason`), which says whether pass 2 ran in windows (`pass2_chunking`, `pass2_chunking_min_seconds`). It is `null` when chunking is off or the render is not 2 Pass.",
    "POST /projects/{project_id}/video/render": "Render many scenes' videos one after another as a GPU job, and stitch them when asked.",
    "POST /projects/{project_id}/video/graph": "Build the ComfyUI graph for a video `mode` and the given parameters without running it, to inspect what would be sent.",
    "GET /projects/{project_id}/scenes/{scene_id}/video/takes": "List the scene's raw (untrimmed) renders, newest first, with length, frame count and whether the file still exists. Takes in a sibling scratch folder with the same project name are marked `other_folder`. Only renders made through the API are always kept: the Video Builder deletes its scratch renders after each render. Use `take` on the trim call.",
    "POST /projects/{project_id}/scenes/{scene_id}/video/trim": "Trim a scene video as a job. Name the source with `source_path` (default: the scene's current video) or with `take` (`latest` or an index from `video/takes`, the raw render, so the clip can start earlier or end later than the current one). `start` is seconds into the source; give `duration` (and `frames`), or `to_end: true` to end on the source's last frame. Records the new clip on the scene and keeps the old one in its video history.",
    "POST /projects/{project_id}/scenes/{scene_id}/video/match-start-color": "Match the opening colors of a scene video to the previous scene's last frame.",
    "POST /projects/{project_id}/scenes/{scene_id}/video/recover": "Bring back a scene video from a backup or file (`source_path`).",
    "POST /projects/{project_id}/scenes/{scene_id}/video/select": "Choose which take is the scene's active video (`source_path`).",
    "DELETE /projects/{project_id}/scenes/{scene_id}/video": "Clear the scene's active video. Files stay on disk.",
    "POST /projects/{project_id}/video/scan": "Scan the project folder for rendered scene videos and thumbnails and re-link them to scenes.",
    "POST /projects/{project_id}/scenes/{scene_id}/video/minimax-stage-recover": "Recover a MiniMax pass-1 or pass-2 clip from the scratch folder.",
    "POST /projects/{project_id}/minimax/cleanup": "Delete MiniMax scratch outputs that are no longer needed.",
    "GET /projects/{project_id}/minimax/index": "Index of the MiniMax scratch outputs per scene.",
    "POST /projects/{project_id}/stitch": "Join the scenes' videos into one video (`output_prefix`, default `FINAL_VIDEO`), frame-accurate to the timeline like the Builder's stitch: in a MiniMax H3 project every clip is synced to its scene's frames at 24 fps, so the output has exactly the timeline's frames. `scene_ids` picks scenes by number (1 = first scene) or id and stitches them in timeline order (default: every scene); an unknown scene or a selected scene without a video is a 400. `audio`: `auto` (default) uses the scenes' own audio when every selected MiniMax scene renders with built-in audio, the project song otherwise; `embedded` or `project` forces one. With the project song (or `audio_path`) a selection is cut to its window of the song, so it must be contiguous. `overlays` adds insert clips (`path`, `start`, `end`, `source_start`). The job result lists the stitched `scene_ids`, `audio`, the requested song window (`requested_audio_start`, `requested_audio_duration`; `audio_start` repeats the start) and `expected_frame_count`, and describes the written file from ffprobe: `output_width`, `output_height`, `output_duration` and `audio_duration` (= `output_audio_duration`, the audio actually in the file). A full stitch (no `scene_ids`) then puts the project's intro video and thumbnail in front, as the Builder does, when they are switched on (see GET .../thumbnail); the result has `video_intro` and `thumbnail_intro`, and `warnings` names a step that failed. The frame counts and durations above describe the scenes without them. `intro: false` leaves both out. An unknown body field is a 400.",
    "POST /projects/{project_id}/slideshow": "Make a video from the scene images instead of rendered clips.",
    "GET /projects/{project_id}/finals": "List the project's final videos.",
    # --- Thumbnail and video intro ----------------------------------------------------------
    "GET /projects/{pid}/thumbnail": "The Thumbnail dialog's settings (`thumbnail`: the picture, whether it becomes the first frame, the intro video, the engine, title, style notes, prompt and history), the `engines` with what each one needs, the overlay colors and positions, and the pictures in the project's thumbnail folder (`files`).",
    "PATCH /projects/{pid}/thumbnail": "Change thumbnail settings: `enabled` (make the picture the first frame of a full stitch), `image_path` (a picture in the project's thumbnail folder), `video_intro_path` (your own intro video, which also switches it on; empty switches it off), `video_intro_enabled`, `engine`, `title`, `style_notes`, `prompt`, `overlay` (`color`, `position`, `strength`) and `api_image` (`model`).",
    "POST /projects/{pid}/thumbnail/picture": "Use your own thumbnail picture: `source_path` (a picture file) or `image_data` (base64). It is copied into the project, becomes the thumbnail and switches it on.",
    "POST /projects/{pid}/thumbnail/frame": "Choose the picture the thumbnail is made from: one frame of a scene's video, or its image when it has no video. Send `scene_id` with `seconds` into that scene, or `time` in seconds on the timeline.",
    "POST /projects/{pid}/thumbnail/prompt": "Have the project's LLM look at the chosen frame and write the thumbnail prompt, as a job. Optional `engine`, `title`, `style_notes` and `temperature`. Not needed for the `overlay` engine.",
    "POST /projects/{pid}/thumbnail/generate": "Make the thumbnail from the chosen frame, as a job, and select it. `engine` is `overlay`, `qwen_image_edit`, `nano_banana`, `api_image`, `browser_flow`, `browser_gpt` or `browser_meta`; also `title`, `style_notes`, `prompt`, `overlay`, `api_image` and `timeout_seconds`. Anything not sent comes from the saved settings. Every engine but `overlay` needs a prompt. It does not switch `enabled` on: PATCH it when the picture is good.",
    # --- Latents ---------------------------------------------------------------------------
    "GET /projects/{project_id}/latents": "Latent chain status for every scene (MiniMax continuity).",
    "GET /projects/{project_id}/latents/dirty": "Scenes whose latent is out of date because an earlier scene changed.",
    "POST /projects/{project_id}/latents/rebuild": "Rebuild out-of-date latents in order.",
    "GET /projects/{project_id}/scenes/{scene_id}/latent": "One scene's latent file and status.",
    "DELETE /projects/{project_id}/scenes/{scene_id}/latent": "Delete a scene's latent (`all`, `reindex`).",
    # --- Post-processing -------------------------------------------------------------------
    "POST /projects/{project_id}/scenes/{scene_id}/post/lut": "Apply a LUT to a scene video.",
    "POST /projects/{project_id}/scenes/{scene_id}/post/lut/preview": "Make a still preview of a LUT on the scene.",
    "POST /projects/{project_id}/scenes/{scene_id}/post/film-grain": "Apply film grain to a scene video.",
    "POST /projects/{project_id}/scenes/{scene_id}/post/film-grain/preview": "Make a still preview of film grain on the scene.",
    "POST /projects/{project_id}/scenes/{scene_id}/post/adjust": "Apply color and tone adjustments to a scene video.",
    "POST /projects/{project_id}/scenes/{scene_id}/post/adjust/preview": "Make a still preview of the adjustments on the scene.",
    "POST /projects/{project_id}/post/apply-all": "Apply the project's post-processing settings to every scene video.",
    # --- Face fix --------------------------------------------------------------------------
    "POST /projects/{project_id}/scenes/{scene_id}/face-fix/estimate": "Estimate the work and GPU time to fix faces in a scene video.",
    "POST /projects/{project_id}/scenes/{scene_id}/face-fix/prepare": "Find the faces and prepare anchor frames.",
    "POST /projects/{project_id}/scenes/{scene_id}/face-fix/anchors/{n}/enhance": "Enhance one anchor frame (`order`).",
    "POST /projects/{project_id}/scenes/{scene_id}/face-fix/runs/{n}/ltx": "Run the LTX face-fix pass for one run (`run_index`).",
    "POST /projects/{project_id}/scenes/{scene_id}/face-fix/finalize": "Combine the fixed runs into the scene video.",
    "POST /projects/{project_id}/scenes/{scene_id}/face-fix/auto": "Run prepare, enhance, LTX and finalize automatically.",
}


def _section_for(path: str) -> str:
    for title, prefixes in SECTIONS:
        if any(path == p or path.startswith(p + "/") for p in prefixes):
            if title == "Projects" and path.startswith("/projects/"):
                break
            return title
    return ""


def _group(path: str) -> str:
    """Sub-group for project routes, by what the route works on."""
    rest = path.split("/", 3)
    tail = rest[3] if len(rest) > 3 else ""
    parts = tail.split("/")
    # /projects/{pid}/<thing>/...
    first = parts[0] if parts else ""
    if path.startswith("/pipelines") or first == "pipelines":
        return "Pipelines"
    if "/prompts" in path or first in ("minimax-prompts", "prompts"):
        return "Prompts"
    if "/face-fix" in path:
        return "Face fix"
    if "/post/" in path:
        return "Post-processing (per project and scene)"
    if "/latent" in path or first == "latents":
        return "Latents"
    if first in ("minimax",):
        return "MiniMax files"
    if "/image" in path or first == "images":
        return "Images"
    if first == "thumbnail":
        return "Thumbnail and video intro"
    if first in ("video", "stitch", "slideshow", "finals") or "/video" in path:
        return "Video, stitch and finals"
    if first in ("audio", "lyrics"):
        return "Audio and lyrics"
    if first == "timeline":
        return "Timeline"
    if first == "references":
        return "References (characters and locations)"
    if first in ("story",):
        return "Story"
    if first == "scenes":
        return "Scenes"
    return "Project"


_GROUP_ORDER = ["Project", "Audio and lyrics", "Timeline", "Scenes", "References (characters and locations)", "Story", "Prompts",
                "Images", "Video, stitch and finals", "Thumbnail and video intro", "MiniMax files", "Latents", "Post-processing (per project and scene)",
                "Face fix", "Pipelines"]

INTRO = """# Agent API endpoints

Every endpoint of the VRGDG Agent API, and what it does. Generated from `agent_api/router.py` by
`scripts/export_api_endpoints.py`. The machine-readable contract is `agent_api/openapi.json`.

**Base URL:** `http://127.0.0.1:8188/vrgdg/api/v1` (ComfyUI's address plus the prefix).
Every path below is relative to it.

**Auth:** requests from the same machine need no token unless the server is configured to require one. Other
hosts send `Authorization: Bearer <token>`.

**Responses:** `{"ok": true, "data": ..., "revision": n}` on success and
`{"ok": false, "error": {"code", "message", "details", "retryable"}}` on failure. The HTTP status mirrors the error.

**Jobs:** an endpoint marked **job** returns `202` with a `job_id` at once and keeps working in the background.
Poll `GET /jobs/{id}` until `status` is `succeeded`, `failed`, `cancelled` or `interrupted`. The result is in
`result`, the reason for a failure in `error`.

**Revisions:** a project has a `revision` that goes up on every save. Endpoints marked **If-Match** accept the
header `If-Match: <revision>` and answer `409` when the project changed since you read it.

**LLM steps** use the runner saved in the project. For LM Studio they use the model that is already loaded and
never load or switch models. They answer `503 LLM_UNAVAILABLE` when nothing is loaded.

**Path names:** `{pid}`, `{project_id}` and `{id}` are the project or job id. `{sid}` and `{scene_id}` are a scene id
or its 1-based number.

"""


def _row(route: Dict, description: str) -> str:
    path = route["path"].replace(oa.API_PREFIX, "")
    notes: List[str] = []
    if route["status"] == 202:
        notes.append("**job**")
    if route["if_match"]:
        notes.append("If-Match")
    if route["query"]:
        notes.append("query: " + ", ".join(f"`{q}`" for q in sorted(route["query"])))
    if route["body_keys"]:
        notes.append("body: " + ", ".join(f"`{k}`" for k in sorted(route["body_keys"]) if k not in ("project_id", "scene_id")))
    suffix = f" _({'; '.join(n for n in notes if n and not n.endswith(': '))})_" if notes else ""
    return f"| `{route['method'].upper()}` | `{path}` | {description}{suffix} |"


def build_document() -> str:
    routes = oa.extract_routes()
    missing = []
    buckets: Dict[str, Dict[str, List[str]]] = {}
    for route in routes:
        path = route["path"].replace(oa.API_PREFIX, "")
        key = f"{route['method'].upper()} {path}"
        description = DESCRIPTIONS.get(key)
        if not description:
            missing.append(key)
            continue
        section = _section_for(path)
        group = ""
        if section in ("", "Projects"):
            section = "Project endpoints"
            group = _group(path)
        buckets.setdefault(section, {}).setdefault(group, []).append(_row(route, description))
    if missing:
        raise SystemExit("No description for:\n  " + "\n  ".join(missing))
    unknown = sorted(set(DESCRIPTIONS) - {f"{r['method'].upper()} {r['path'].replace(oa.API_PREFIX, '')}" for r in routes})
    if unknown:
        raise SystemExit("Description for a route that does not exist:\n  " + "\n  ".join(unknown))

    out = [INTRO, f"**Total:** {len(routes)} endpoints.\n"]
    table_head = "| Method | Path | What it does |\n|---|---|---|"
    for title in ["Service and discovery"]:
        out += [f"## {title}\n", table_head] + sum(buckets.get(title, {}).values(), []) + [""]
    out.append("## Project endpoints\n")
    groups = buckets.get("Project endpoints", {})
    for name in _GROUP_ORDER:
        rows = groups.get(name)
        if rows:
            out += [f"### {name}\n", table_head] + rows + [""]
    for title in ("Jobs", "LLM and prompt instructions", "Post-processing library", "Settings schema"):
        rows = sum(buckets.get(title, {}).values(), [])
        if rows:
            out += [f"## {title}\n", table_head] + rows + [""]
    return "\n".join(out).rstrip() + "\n"


def build_records() -> str:
    """Every endpoint as JSON (for the MCP server, which turns them into tools)."""
    records = []
    for route in oa.extract_routes():
        path = route["path"].replace(oa.API_PREFIX, "")
        key = f"{route['method'].upper()} {path}"
        records.append({
            "method": route["method"].upper(),
            "path": path,
            "description": DESCRIPTIONS[key],
            "path_params": route["path_params"],
            "query": sorted(route["query"]),
            "body_keys": sorted(route["body_keys"]),
            "job": route["status"] == 202,
            "if_match": bool(route["if_match"]),
        })
    return json.dumps({"endpoints": records}, indent=2, sort_keys=True) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if Api_Endpoints.md is stale")
    args = parser.parse_args(argv)
    document = build_document()
    records = build_records()
    if args.check:
        current = OUTPUT_PATH.read_text(encoding="utf-8") if OUTPUT_PATH.is_file() else ""
        current_json = JSON_PATH.read_text(encoding="utf-8") if JSON_PATH.is_file() else ""
        if current.replace("\r\n", "\n") != document or current_json.replace("\r\n", "\n") != records:
            print("[VRGDG] Api_Endpoints.md or agent_api/endpoints.json is stale. Run scripts/export_api_endpoints.py.")
            return 1
        return 0
    OUTPUT_PATH.write_text(document, encoding="utf-8")
    JSON_PATH.write_text(records, encoding="utf-8")
    print(f"[VRGDG] Wrote {OUTPUT_PATH} ({document.count(chr(10))} lines) and {JSON_PATH}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
