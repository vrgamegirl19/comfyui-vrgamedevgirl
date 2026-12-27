# 🤖 AI Agent Engineering Guide: comfyui-vrgamedevgirl

Welcome to **comfyui-vrgamedevgirl**. This repository is an enterprise-grade ComfyUI custom node suite and production application ecosystem. Its flagship tool is the **AI Video Builder**—a full digital audio workstation (DAW) and non-linear video editor (NLE) operating directly inside ComfyUI to produce AI music videos, narrative films, and cinematic sequences using engines like LTX-Video, MiniMax H3, FLUX, SDXL, and Z-Image.

This guide serves as the definitive technical manual for AI coding agents and human contributors. It provides an exhaustive map of the project architecture, detailed documentation of every active core file, guidelines for strict PEP 8 compliance, separation of concerns (SoC), and actionable recipes for extending the platform safely.

> [!IMPORTANT]
> **Operating the Video Builder through its API or MCP (not editing code)?** Read [Api_Endpoints.md](Api_Endpoints.md) first: every endpoint and what it does. Then follow [MUSIC_VIDEO_AGENT_PROMPT.md](MUSIC_VIDEO_AGENT_PROMPT.md), the step-by-step playbook for turning a song into a finished video. Connected MCP clients get both as resources (`vrgdg://docs/endpoints`, `vrgdg://docs/music-video-playbook`) and the playbook as the `make_music_video` prompt. See [Agent API Subsystem](#agent-api-subsystem-agent_api).

> [!NOTE]
> Standalone node packs are maintained in [VRGDG_CustomNodePack](https://github.com/vrgamegirl19/VRGDG_CustomNodePack). All documentation here focuses on the active core runtime registered in [__init__.py](__init__.py).

---

## Table of Contents

1. [Architectural Overview & Runtime Lifecycle](#1-architectural-overview--runtime-lifecycle)
2. [Complete Project Map & File Reference](#2-complete-project-map--file-reference)
   - [Core Infrastructure (`core/`)](#core-infrastructure-core)
   - [AI Video Builder Engine (`builder/`)](#ai-video-builder-engine-builder)
   - [Workflow Runner & Graph Compiler (`runner/`)](#workflow-runner--graph-compiler-runner)
   - [Unified LLM Subsystem (`llm/`)](#unified-llm-subsystem-llm)
   - [MiniMax H3 Video Engine (`minimax/`)](#minimax-h3-video-engine-minimax)
   - [Post-Processing & Enhancement (`post_process/`)](#post-processing--enhancement-post_process)
   - [Storyboard Subsystem (`storyboard/`)](#storyboard-subsystem-storyboard)
   - [Prompt Creator Subsystem (`prompt_creator/`)](#prompt-creator-subsystem-prompt_creator)
   - [General Custom Nodes (`general/`)](#general-custom-nodes-general)
   - [Browser AI Automation (`browser/` & `flow_automation/`)](#browser-ai-automation-browser--flow_automation)
   - [Frontend Web Applications (`web/`)](#frontend-web-applications-web)
   - [Agent API Subsystem (`agent_api/`)](#agent-api-subsystem-agent_api)
   - [Model Context Protocol Server (`mcp_server/`)](#model-context-protocol-server-mcp_server)
   - [Utility Scripts (`scripts/`)](#utility-scripts-scripts)
   - [Test Suites (`tests/`)](#test-suites-tests)
3. [Separation of Concerns (SoC) Principles](#3-separation-of-concerns-soc-principles)
4. [PEP 8 Coding Standards & Repository Conventions](#4-pep-8-coding-standards--repository-conventions)
5. [Developer Implementation Recipes](#5-developer-implementation-recipes)
   - [Recipe 1: Creating a New ComfyUI Custom Node](#recipe-1-creating-a-new-comfyui-custom-node)
   - [Recipe 2: Registering a Backend HTTP Route](#recipe-2-registering-a-backend-http-route)
   - [Recipe 3: Adding or Extending a Workflow Runner Pipeline](#recipe-3-adding-or-extending-a-workflow-runner-pipeline)
   - [Recipe 4: Modifying Builder Frontend Modules](#recipe-4-modifying-builder-frontend-modules)
   - [Recipe 5: Writing Unit & Integration Tests](#recipe-5-writing-unit--integration-tests)
6. [Critical Invariants & Anti-Patterns to Avoid](#6-critical-invariants--anti-patterns-to-avoid)

---

## 1. Architectural Overview & Runtime Lifecycle

### Dual Execution Paradigms

This codebase operates under two distinct paradigms:

```
+-----------------------------------------------------------------------------------+
|                                 ComfyUI Process                                   |
|                                                                                   |
|  +-------------------------------------+   +-----------------------------------+  |
|  |     Canvas Node Graph Execution     |   |   Headless API Prompt Execution   |  |
|  |   (Standard ComfyUI Canvas Mode)    |   |     (Video Builder Subsystem)     |  |
|  |                                     |   |                                   |  |
|  | - User connects nodes on canvas.    |   | - Web UI runs inside modal window.|  |
|  | - Execution scheduled via queue.    |   | - Server compiles workflow graph. |  |
|  | - Modules: general, minimax, llm   |   | - Dispatches to ComfyUI /prompt.  |  |
|  +-------------------------------------+   +-----------------------------------+  |
|                     ^                                        ^                    |
|                     |                                        |                    |
|  +------------------+----------------------------------------+-----------------+  |
|  |                          __init__.py Entry Point                            |  |
|  |  - Iterates _VRGDG_SUBMODULES tuple.                                        |  |
|  |  - Dynamically imports modules with fault tolerance.                       |  |
|  |  - Merges NODE_CLASS_MAPPINGS and NODE_DISPLAY_NAME_MAPPINGS.               |  |
|  |  - Exports WEB_DIRECTORY = "./web" for browser asset auto-registration.    |  |
|  |  - Binds HTTP route listeners to server.PromptServer.instance.routes.       |  |
|  +-----------------------------------------------------------------------------+  |
+-----------------------------------------------------------------------------------+
```

1. **Canvas Node Execution**: Custom nodes (e.g., `VRGDG_ShowText`, `VRGDG_LLM_Multi`, `H3FastVAEDecode`, `VRGDG_AudioCrop`) are placed directly onto the ComfyUI canvas, connected with noodles, and executed by ComfyUI's standard execution scheduler.
2. **Headless API Graph Compilation**: The AI Video Builder frontend ([web/music_video_builder/](web/music_video_builder)) acts as an integrated production studio. Instead of requiring users to wire up dozens of complex nodes manually, the builder dispatches HTTP commands to [runner/routes.py](runner/routes.py). The backend dynamically compiles complete execution graphs (in ComfyUI `/prompt` API format via [runner/api_graph.py](runner/api_graph.py)), sends them to ComfyUI's internal queue, streams progress back via WebSockets, and captures rendered frames or video clips.

### Initialization Sequence

1. ComfyUI discovers this custom node folder and executes [__init__.py](__init__.py).
2. `_VRGDG_SUBMODULES` is iterated. Each submodule (e.g., `.builder.nodes`, `.runner.nodes`, `.core.system_routes`) is imported.
3. Submodule import triggers route attachment to `server.PromptServer.instance.routes`.
4. Node dictionaries (`NODE_CLASS_MAPPINGS` and `NODE_DISPLAY_NAME_MAPPINGS`) are merged into the global scope. Collisions trigger console warnings.
5. ComfyUI serves static web assets from `WEB_DIRECTORY = "./web"`.

### Project Data Organization

Every Video Builder project resides in a dedicated directory on disk:

```
<project_root>/
├── vrgdg_builder_session.json   # Core project state (scenes, timeline, parameters, active models, revision)
├── builder_segments.srt         # Master SRT subtitle timing file
├── SceneNotes.json              # Per-scene prompt notes and instructions
├── project_context/             # Context files (full_lyrics.txt, ConceptPrompts.txt, I2VMotionNotes.txt)
│   └── full_lyrics.txt
├── latents/                     # Serialized MiniMax H3 latent tensors (scene_001.latent)
│   └── scene_001.latent
├── zimage_approved/             # Approved start frame images for scenes (image_0001.png)
├── scene_image_previews/        # Candidate image generation previews
│   └── scene_0001/
├── rendered_scene_videos/       # Rendered video clips per scene (video_0001-audio.mp4)
├── rendered_scene_videos_backup/# Backup of previous renders when overwriting
├── scene_audio/                 # Extracted audio clips per scene
├── scene_audio_trimmed/         # Trimmed audio clips matching scene durations
├── render_logs/                 # MiniMax / LTX render logs and diagnostics
├── session_backups/             # Automated snapshots of session state
└── removed_scene_assets/        # Quarantined assets from deleted scenes
```

---

## 2. Complete Project Map & File Reference

### Directory Overview Table

| Directory | Primary Responsibility | Key Files |
| :--- | :--- | :--- |
| [core/](core) | Shared primitives: atomic file writes, wildcard sockets, model directory resolution, resource monitoring | `atomic_write.py`, `any_type.py`, `model_paths.py`, `comfy_features.py`, `system_routes.py` |
| [builder/](builder) | AI Video Builder backend: session persistence, project branching, audio beat detection, media indexing, routes | `project.py`, `audio.py`, `media.py`, `paths.py`, `routes.py`, `ui_profiles.py`, `video_profiles.py`, `nodes.py` |
| [runner/](runner) | Dynamic workflow graph generation and rendering engine for LTX, MiniMax H3, Z-Image, Flux | `api_graph.py`, `ltx_workflows.py`, `minimax_workflows.py`, `routes.py` |
| [llm/](llm) | Multi-provider LLM integrations (GGUF, API, Google), prompt expansion, agent chat, JSON validation | `api.py`, `gguf.py`, `builder_agent.py`, `image_prompt_generation.py` |
| [minimax/](minimax) | MiniMax H3 video pipeline: latent caching, frame-token math, latent continuation, fast VAE decoding | `latent_manager.py`, `latent_continuation.py`, `latent_upscaler.py`, `tile_plan.py`, `resolution.py`, `settings_payload.py`, `scene_inputs.py`, `nodes.py` |
| [post_process/](post_process) | Face tracking, anchor enhancement, face paste-back compositing, 3D LUT grading, film grain | `face_fix.py`, `luts.py`, `lut_video_tools.py` |
| [storyboard/](storyboard) | Storyboard generation, three-act structure planning, scene beats, dialogue allocation | `story_layer.py`, `scene_prompts.py`, `dialogue_scenes.py`, `nodes.py` |
| [prompt_creator/](prompt_creator) | Structured prompt brainstorming, concept maps, motion notes, draft persistence routes | `nodes.py` |
| [general/](general) | General-purpose canvas nodes: lyrics extraction (stable-ts), video analysis, audio stems, LoRA utilities | `lyrics.py`, `video.py`, `audio.py`, `utility.py`, `ltx_msr_reference.py` |
| [browser/](browser) | External browser automation nodes bridging Flow, Meta AI, and ChatGPT image generators into ComfyUI | `nodes.py` |
| [flow_automation/](flow_automation) | Node.js / Playwright / Puppeteer automation scripts for browser-driven generation workflows | `flow-poc.mjs`, `manual-bridge.mjs`, `meta-ai-poc.mjs` |
| [web/](web) | ComfyUI web extensions, Video Builder application (79 ESM modules), Storyboard UI (22 ESM modules) | `music_video_builder/`, `storyboard_builder/`, `VRGDG_*.js` |
| [agent_api/](agent_api) | Headless REST API (`/vrgdg/api/v1`), transactional mutations, job management, SSE events, orchestrator | `router.py`, `mutations.py`, `jobs.py`, `envelope.py`, `paths.py`, `orchestrator/` |
| [mcp_server/](mcp_server) | Local-only (git-ignored) zero-dependency MCP server (JSON-RPC 2.0 stdio): 78 named tools plus one generated `api_*` tool per other endpoint and `api_request`, doc resources, prompt templates | `__main__.py`, `server.py`, `tools.py`, `endpoint_tools.py`, `resources.py`, `prompts.py`, `client.py` |
| [scripts/](scripts) | Standalone tooling, workflow generation scripts, backport utilities, Photoshop integration, contract exporters | `build_minimax_h3_ref2va_2pass_audio_api.py`, `far_face_repair_backend.py`, `export_openapi.py`, `export_api_endpoints.py`, `export_minimax_defaults.mjs` |
| [tests/](tests) | 84 test suites covering Python backend logic, node collision checks, and JavaScript UI contracts | `test_node_registration.py`, `test_atomic_write.py`, `builder_source.py` |

---

### Core Infrastructure (`core/`)

The `core` package houses critical cross-cutting utilities used across the entire codebase.

#### [core/atomic_write.py](core/atomic_write.py)
- **Purpose**: Provides crash-safe atomic file writing. Prevents corruption of project files, session state, and settings if a crash, timeout, or power disruption occurs mid-write.
- **Key Functions**:
  - `atomic_write_text(path, content, encoding="utf-8")`: Writes content to a hidden sibling temporary file (`.filename.tmp`) using `tempfile.mkstemp`, performs `handle.flush()` and `os.fsync()`, and replaces the target path atomically via `os.replace()`. Cleans up temporary files if an exception is raised.
  - `atomic_write_json(path, value)`: Formats data with `json.dumps(value, indent=2, ensure_ascii=False)` and calls `atomic_write_text`.
- **Usage Rule**: **Never** use raw `open(path, 'w')` when writing state or configuration files. Always use `atomic_write_json` or `atomic_write_text`.

#### [core/any_type.py](core/any_type.py)
- **Purpose**: Implements the ComfyUI wildcard socket type pattern.
- **Key Symbols**:
  - `class AnyType(str)`: Overrides `__ne__(self, value)` to always return `False`.
  - `any_typ = AnyType("*")`: The singleton wildcard socket instance. When assigned to node inputs or outputs, it connects to any ComfyUI slot type regardless of type checking.

#### [core/model_paths.py](core/model_paths.py)
- **Purpose**: Manages custom model directory registration, persistence, and discovery outside the standard ComfyUI `models/` directory.
- **Key Functions**:
  - `load_custom_model_root()`: Reads `custom_model_root.json` from `VRGDG_Model_Defaults`.
  - `save_custom_model_root(value)`: Atomically writes a new custom model root directory.
  - `register_custom_model_root(root=None)`: Recursively scans and registers subfolders (`diffusion_models`, `unet`, `text_encoders`, `clip`, `vae`, `loras`, `upscale_models`, `latent_upscale_models`, `LLM`) into ComfyUI's central resolver using `folder_paths.add_model_folder_path`.

#### [core/system_routes.py](core/system_routes.py)
- **Purpose**: Implements server-level system telemetry, GPU monitoring, process introspection, and memory management routes.
- **Key Endpoints**:
  - `GET /vrgdg/resource-monitor`: Queries host RAM (via `psutil`) and GPU metrics (via `nvidia-smi` without console popups) including utilization, VRAM usage, temperature, fan speed, clock frequencies, and power draw. Readings are protected by an async mutex and throttled to 1-second intervals.
  - `POST /vrgdg/resource-monitor/clear-memory`: Forces aggressive memory reclamation: runs Python `gc.collect()`, PyTorch `torch.cuda.empty_cache()` and `torch.cuda.ipc_collect()`, ComfyUI model cache clearing, and logs exact before/after RSS memory deltas.
  - `GET /vrgdg/update/v10/status` & `POST /vrgdg/update/v10`: Provides self-updating mechanisms for the node pack. The "What's New" banner reads `update_notes.json`, which holds the last five builds, newest first (`tests/test_builder_update_banner_notes.py` checks it). When a build ships, add its notes at the top (version, date, `commit` of the last code commit, `restart_required`, sections) and drop the oldest past five. The newest entry has to match `__version__` and `__updated__` in `__init__.py` and the version in `pyproject.toml`.
  - `GET /vrgdg/video_builder/custom_nodes/status` & `POST /vrgdg/video_builder/custom_nodes/install`: Allowlist-based dependency checker and installer for prerequisite custom nodes. The status also carries `manager_available`, `comfyui_version` and, for a pack ComfyUI may already have (`built_in_since`), `built_in`: such a pack is shown as "Built in" and is not installed. An entry with `pip` instead of `install` and `folders` is a Python library (today `nvidia_vfx`, the `nvidia-vfx` package): its row has `source: "pip"`, it is installed with `pip install --only-binary` from the entry's `index_url` (never ComfyUI-Manager), `is_installed` decides whether it shows as installed, and the dialog leaves it out of "Install Missing Nodes". H3 Studio passes both routes on to ComfyUI and reads the folder itself only when the pack there cannot answer (the dialog then shows the answer's `manager_note`). That folder scan also lists the VRGDG pack itself (`vrgdg`). When the Builder opens, once per page load, `web/music_video_builder/startup_node_check.mjs` reads the status (asking again while it has no `custom_nodes_dir`) and offers to install the missing packs, one request per pack, then to restart ComfyUI. "Don't ask again" ids are kept in the browser's storage.
  - `POST /vrgdg/video_builder/comfyui/restart`: The **Restart ComfyUI** button next to the engine badge in the Builder's top bar (`web/music_video_builder/comfy_restart.mjs`). It finds ComfyUI-Manager's reboot route among the server's routes (`/v2/manager/reboot`, then `/manager/reboot`) and calls it on the address the request came in on. Without ComfyUI-Manager it answers 501, and 502 when the Manager refuses (its security level) or fails. Manager restarts the process from inside that request, so the answer is usually lost: the button treats a dropped connection as success, asks again for `/system_stats` until ComfyUI stops answering and then answers again, and asks first (with the number of running and queued jobs from `/queue`, which a restart loses). H3 Studio serves the same route itself, so it works there with or without the pack.
  - `GET /vrgdg/video_builder/models/status`, `POST /vrgdg/video_builder/models/install` (`{ids}`) & `POST /vrgdg/video_builder/models/cancel` (`{ids}`): The Models dialog's **Dmad Models** tab and the **Edit LoRA** button under Download models > Image Models > MOSS-Image (`model_install_button.mjs`, which installs it instead of opening its page, so it is saved under the right name). Status lists each allowlisted model (installed or not, its path, the folder it installs to, download progress); install starts background downloads into ComfyUI's `models/loras`; cancel stops them. Logic lives in `core/model_downloads.py`; the routes only parse and answer.
  - `POST /vrgdg/video_builder/models/hf_token` (`{api_key}`) & `POST /vrgdg/video_builder/models/hf_token/test` (`{api_key}` optional): The Hugging Face token box at the top of the Models dialog's MiniMax H3, Image Models and LLM Models tabs (`hf_token_box.mjs`, drawn by `catalog_models_tab.mjs`). Save keeps the token in `VRGDG_Model_Defaults/hf_token.json` next to `llm_keys.json`, in a file of its own and not among the global LLM keys, so no route sends it back to the page (an empty string clears it). Test asks `huggingface.co/api/whoami-v2` whose token it is. `models/status` and `models/install` carry `hf_token_saved`, and each model `token_saved` and, for a gated file, `gated_message`. A gated file (the Flux Klein 9B diffusion model) can be installed only while a token is saved. `core/model_downloads.py` sends the token as a bearer header to huggingface.co only, on the first request and never along a redirect (Hugging Face sends the file itself to a storage server), and tries a public file again without it when Hugging Face answers 401. Logic in `core/hf_token.py`. The box shows only when the status carries `hf_token_saved`. H3 Studio serves the same two routes (its token is the one in Menu > App Settings).

#### [core/comfy_features.py](core/comfy_features.py)
- **Purpose**: What the running ComfyUI has built in, so a node uses it and a custom node pack is asked for only when it is missing. `comfyui_version()` reads ComfyUI's `comfyui_version.py`, `has_built_in(since)` compares it, `native_minimax_h3_upscaler()` is true from ComfyUI 0.44.0 on when its nodes import. Add the version a feature arrived in here, and `built_in_since` to the pack's entry in `VIDEO_BUILDER_CUSTOM_NODES`. Tests: `tests/test_minimax_h3_native_upscaler.py`, `tests/custom_nodes_status.cjs`.
- **RTX Video Super Resolution**: `nvidia_vsr_available()` is true when `nvvfx` (pip package `nvidia-vfx`, installed from `--extra-index-url https://pypi.nvidia.com`) imports. KJNodes' `ImageResizeKJv2` fails with `nvidia_rtx_vsr` without it, at the last node of a render. The MiniMax H3 2 Pass and 3 Pass compilers call `_fall_back_from_unavailable_rtx_vsr(prompt)` (`runner/api_graph.py`) last, which sets every such resize node to `lanczos` and prints a `[VRGDG MiniMax]` warning. Keep that call after every patch that can add or copy a resize node. Test: `tests/test_minimax_rtx_vsr_fallback.py`.

#### [core/model_downloads.py](core/model_downloads.py)
- **Purpose**: Allowlisted model downloads into ComfyUI's model folders. `DOWNLOADABLE_MODELS` maps an id to its Hugging Face `resolve` URL, file name and folder (today the two DMAD LoRAs, `dmad_lora` and `dmad_refiner`, and the two MOSS-Image LoRAs, `moss_turbo_lora` and `moss_edit_lora`). The file name is the name the file is **saved as**, which need not be the name in the URL: Hugging Face serves the Turbo LoRA as `lora.safetensors` and the Edit LoRA as `adapter_model.safetensors`, and they are saved as `moss_image_sft_8_steps_dmd_lora.safetensors` and `moss_image_edit_lora.safetensors`, the names `MOSS_TURBO_LORA` and `MOSS_EDIT_LORA` in `moss_settings.mjs` look for. A MOSS-Image download entry with `install` and `filename` in `models.mjs` installs through this module. The browser sends only ids, never a URL or a path.
- **Behavior**: Installs into the first ComfyUI folder for the kind (`models/loras`), creates it when missing, checks free disk space, downloads to `<name>.part`, checks the length and the safetensors header, and only then renames. A file that already exists, in the folder or a subfolder, is never replaced. Uses `llm.http_tls.urlopen_verified` (verified HTTPS with the bundled-CA fallback). Progress is kept in memory per id.
- **Keep in step**: the ids, URLs and file names are repeated in `DMAD_MODEL_FILES` and in the `install` entry of `MOSS_IMAGE_MODEL_DOWNLOADS` (`web/music_video_builder/models.mjs`) and in the DMAD settings (`MINIMAX_H3_DMAD_LORA_NAME`, `MINIMAX_H3_DMAD_REFINER_LORA_NAME` in `minimax_h3.mjs`, `DMAD_LORA_NAME` in `minimax/settings_payload.py`). `tests/test_model_downloads.py` checks them. H3 Studio needs the same routes.

---

### AI Video Builder Engine (`builder/`)

The `builder` package contains the backend business logic and HTTP API powering the **AI Video Builder UI**.

- `builder/error_log.py` owns the local append-only `logs/error_log.txt` in each saved project; `error_log_routes.py` handles read/append/clear and project API failure capture. `web/music_video_builder/error_log.mjs` captures redacted browser errors and owns **View Error Log**, **Copy Log**, and confirmed **Clear Log**. Background jobs and Builder-polled ComfyUI failures retain available tracebacks. See [Project error log](docs/PROJECT_ERROR_LOG.md).

#### [builder/nodes.py](builder/nodes.py)
- **Purpose**: Defines the primary canvas node `VRGDG_MusicVideoBuilderUI` and triggers the registration of builder server routes.
- **Node Registered**:
  - Class: `VRGDG_MusicVideoBuilderUI`
  - Display Name: `VRGDG Music Video Builder UI`
  - Category: `VRGDG/UI`
  - Inputs: `audio_path`, `project_folder`, `session_path`, `srt_path`
  - Outputs: `(project_folder, session_path, srt_path)`

#### [builder/routes.py](builder/routes.py)
- **Purpose**: The central API gateway for the Video Builder frontend. Implements over 50 async REST endpoints on `server.PromptServer.instance.routes`.
- **Key Route Categories**:
  - **Audio & Beat Analysis**: `/vrgdg/music_builder/analyze_audio`, `/vrgdg/music_builder/import_capcut_beats`, `/vrgdg/music_builder/save_scene_audio`, `/vrgdg/music_builder/trim_scene_audio`, `/vrgdg/music_builder/create_silent_audio`, `/vrgdg/music_builder/prepare_scene_audio_mix`.
  - **Session & Project State**: `/vrgdg/music_builder/save_session`, `/vrgdg/music_builder/load_session`, `/vrgdg/music_builder/new_project`, `/vrgdg/music_builder/save_project_as`, `/vrgdg/music_builder/delete_project`, `/vrgdg/music_builder/list_projects`, `/vrgdg/music_builder/export_project`, `/vrgdg/music_builder/import_project`.
  - **Media Asset Management**: `/vrgdg/music_builder/save_scene_image`, `/vrgdg/music_builder/archive_scene_image`, `/vrgdg/music_builder/extract_video_final_frame`, `/vrgdg/music_builder/scan_scene_videos`, `/vrgdg/music_builder/restore_scene_video`.
  - **Latent Lifecycle**: `/vrgdg/music_builder/latent_status`, `/vrgdg/music_builder/check_latent_predecessor`, `/vrgdg/music_builder/delete_scene_latent`, `/vrgdg/music_builder/list_dirty_latents`.
  - **Timeline Asset Renumbering**: `/vrgdg/music_builder/renumber_scenes_after_removal`, `/vrgdg/music_builder/renumber_scenes_after_insert`.
  - **Video Profiles**: `/vrgdg/music_builder/list_video_profiles`, `/vrgdg/music_builder/load_video_profile`, `/vrgdg/music_builder/save_video_profile` (409 with `exists` when the name is taken and `overwrite` is not set), `/vrgdg/music_builder/delete_video_profile`. Backed by `builder/video_profiles.py`, which also remembers the profile chosen last (`/vrgdg/music_builder/set_last_video_profile`, and `last` in the list response).
  - **UI Layout Profiles**: `/vrgdg/music_builder/list_ui_profiles`, `/vrgdg/music_builder/load_ui_profile`, `/vrgdg/music_builder/set_last_ui_profile`, `/vrgdg/music_builder/save_ui_profile` (409 with `exists` when the name is taken and `overwrite` is not set), `/vrgdg/music_builder/update_ui_profile_layout`, `/vrgdg/music_builder/delete_ui_profile`. Backed by `builder/ui_profiles.py`.
  - **LLM Prompt Generation & Agent**: `/vrgdg/music_builder/generate_t2i`, `/vrgdg/music_builder/generate_i2v`, `/vrgdg/music_builder/generate_chained_i2v`, `/vrgdg/music_builder/generate_t2v`, `/vrgdg/music_builder/agent_chat`, `/vrgdg/music_builder/flux_reference_extract_subjects`, `/vrgdg/music_builder/flux_reference_extract_locations`.

#### [builder/scene_defaults_presets.py](builder/scene_defaults_presets.py)
- **Purpose**: Named Scene Defaults snapshots shared by projects, stored beside video profiles at `<ComfyUI output>/VRGDG_Video_Profiles/scene_defaults/<name>.json`. Filters out project/scenes data, validates slider values and custom camera lists, prevents name collisions, and writes atomically. Presets always apply Default video aesthetic, world effects Off and shot FX Off; these controls remain editable afterward.
- **Builder routes** (not Agent API v1): `POST /vrgdg/music_builder/list_scene_defaults_presets` lists `{name}` entries; `POST /vrgdg/music_builder/load_scene_defaults_preset` takes `{name}` and returns `{preset: {name, settings}}`; `POST /vrgdg/music_builder/save_scene_defaults_preset` takes `{name, settings, overwrite?}` and returns the saved preset. Duplicate save returns 409 until `overwrite: true`; load missing returns 404. All disk work runs in `asyncio.to_thread`.
- **Frontend**: `web/storyboard_builder/defaults_presets.mjs` supplies Speed / Music style selectors and named save/load at the top of Scene Defaults. It applies the existing control input/change handlers, batches persistence into one defaults notification, restores custom camera lists without reopening the import dialog, and leaves existing scene overrides/prompts unchanged. The transient `state.applyingDefaultsPreset` flag is never included in persistence. See [docs/SCENE_DEFAULTS_PRESETS.md](docs/SCENE_DEFAULTS_PRESETS.md) for preset mappings; verify with `node --test tests/scene_defaults_presets.cjs tests/scene_defaults_layout.cjs` and `tests/test_scene_defaults_presets.py`.

#### [builder/video_profiles.py](builder/video_profiles.py)
- **Purpose**: Named MiniMax H3 video profiles shared by every project. A profile is the user's video type, render pass and every setting that belongs to them, saved as one JSON file under `<ComfyUI output>/VRGDG_Video_Profiles/minimax_h3/`. `EXCLUDED_PROFILE_KEYS` lists what a profile never carries (audio mode, between-scene continuity, the project's Standard / RefMod pipeline, the per-pass cache and settings-version markers); the server filters on save and again on load. The UI is `web/music_video_builder/video_profiles.mjs` (the row above the video type buttons); it applies a profile through the same steps as the video type and pass buttons. Profiles are a Builder feature and are not part of the Agent API.

#### [builder/ui_profiles.py](builder/ui_profiles.py)
- **Purpose**: Named Video Builder layout profiles shared by every project, independent of the video profiles. A profile stores `left_collapsed`, `right_collapsed`, `left_panel_width`, `right_panel_width`, `timeline_panel_height` and the floating LLM Prompting window's `llm_popout_open`, `llm_popout_width`, `llm_popout_height`, `llm_popout_x` and `llm_popout_y` as one JSON file under `<ComfyUI output>/VRGDG_UI_Profiles/music_video_builder/`, and `_last_selected.json` there remembers the profile chosen last. `normalize_layout` clamps every size on save and load. The UI is `web/music_video_builder/ui_profiles.mjs` (the UI Layout selector next to Video Type): the last profile loads when the Builder starts and wins over a project's own saved sizes, and while one is selected every layout change (side panel tab, panel drag, timeline drag) is written back to it. Builder feature only, not part of the Agent API.
- **LLM Prompting window**: `web/music_video_builder/llm_popout.mjs` opens a floating window (a checkbox at the top of the right panel) with mirrors of the MiniMax H3 prompt, the Save Updated Prompt button, the character count line and the 2nd pass prompt. The right panel and the Builder grid are not changed. Typing in a mirror sets the real field and fires its `input` event, the mirror's button clicks the real Save button, and a 200 ms timer copies the panel's values, status text and button state back, because panel code sets values without events. The window is a fixed-position element inside the Builder overlay, so it closes with the Builder. Its open state, size and screen position are saved with the project and the UI layout (`llm_popout_open`, `llm_popout_width`, `llm_popout_height`, `llm_popout_x`, `llm_popout_y`).

#### [builder/project.py](builder/project.py)
- **Purpose**: Project serialization, initialization, asset renumbering, and migration logic.
- **Key Functions**:
  - `_new_builder_project(payload)`: Sets up directory scaffolding (`zimage_approved`, `prompts`, `project_context`, `latents`, etc.) and writes the initial `vrgdg_builder_session.json`.
  - `_load_builder_session(payload)` / `_save_builder_session(payload)`: Reads and atomically persists project scene data, timeline markers, and render flags.
  - `_renumber_scene_assets_after_insert(project_folder, inserted_index)`: Renumbers all disk assets (`image_NNNN.*`, `video_NNNN.*`, etc.) backwards from the end to make room for an inserted scene without overwriting existing files.
  - `_renumber_scene_assets_after_removal(project_folder, removed_index)`: Shifts all subsequent assets forward by one to close the gap left by a deleted scene.

#### [builder/project_copy.py](builder/project_copy.py)
- **Purpose**: Non-destructive project duplication and branching.
- **Key Functions**:
  - `_save_builder_project_as(payload)`: Duplicates a project folder, selectively filters scene media based on user choices (e.g., keep approved images only, discard failed video renders), rewrites internal path references inside `vrgdg_builder_session.json`, and clones serialized MiniMax latents.

#### [builder/audio_clips.py](builder/audio_clips.py)
- **Purpose**: Builds a cached, atomic PCM mix from non-destructive timeline audio pieces. Gaps are silence;
  original source files remain unchanged. `/vrgdg/music_builder/prepare_audio_clip_mix` offloads this service
  to a worker thread. UI playback, scene renders, and Agent API rendering/stitching share this mix.
- **Persistence**: Session `audio_clips` is an array of pieces with `id`, `scene_id`, `path`, `name`, `start`,
  `source_start`, `duration`, `full_duration`, and waveform `peaks`. `null` keeps legacy per-scene audio;
  an empty array explicitly means silence. Derived mix paths and cache keys are not saved.
- **Frontend**: `audio_clip_editor.mjs` owns clip selection, playhead splitting, movement, edge trimming,
  and mix preparation. Speaking-mode imports from Clip Audio or the Audio panel use this shared track;
  edits participate in session saving and undo/redo without resizing scenes.
- **Speaking only**: `+ Audio Clip` appends files on independent lanes. Pieces also store `lane`, `role`
  (`dialogue`, `music`, `effect`), `volume` (0–2), `muted`, and `include_in_generation`. Legacy dialogue
  defaults to lane 0, 100% volume, and generation enabled. New scores start at 25% volume and stay out
  of speaking generation; playback and final stitching include them. `generation_only` selects the
  generation mix, separately cached in the UI. Generated embedded dialogue can also be mixed with scores
  at final stitch. Other video types hide the editor and ignore the saved speaking clip track.

#### [builder/audio.py](builder/audio.py)
- **Purpose**: Digital audio processing, waveform analysis, and beat detection.
- **Key Functions**:
  - `_read_audio_peaks(audio_path, target_peaks=1600)`: Extracts downsampled waveform peak envelopes for high-performance frontend timeline rendering.
  - `_estimate_beats_from_audio(audio_path, ...)`: Leverages `librosa` to compute audio onset envelopes, extract tempo (BPM), and determine precise beat frame timings.
  - `_convert_audio_to_wav(audio_path, target_path)`: Converts incoming audio formats (MP3, M4A, FLAC) to uncompressed 16-bit 44.1/48kHz WAV via `av` or `ffmpeg`.
  - `_trim_scene_audio(...)` & `_prepare_scene_audio_mix(...)`: Slices audio segments matching scene start/duration parameters and mixes final multi-track audio for video assembly.

#### [builder/scene_audio_settings.py](builder/scene_audio_settings.py)
- **Purpose**: Shared Speaking-mode audio settings and non-destructive timing service for the browser and Agent API. Project defaults live in `speaking_audio_defaults`; per-scene overrides live in `scene_audio_settings` (`use_project_defaults`, `silence_before`, `silence_after`, `fit_duration`). Defaults are zero silence and fitting enabled.
- `update_audio_settings()` returns an edited copy: scene-owned dialogue is positioned after opening silence, fitted duration includes ending silence, and later base scenes plus their attached audio ripple by the duration difference. Independent music/effects and overlay tracks remain fixed. Multiple dialogue pieces retain their internal gaps. Source files, scene IDs and numbered assets are preserved; no structural insert/delete operation occurs.
- `web/music_video_builder/scene_audio_settings.mjs` owns the audio-only dialog, available through right-click **Audio Settings…** or the Audio inspector's existing scene button. Project defaults have a separate button in the Audio inspector. All new controls are Speaking-only. Saves use the existing revision-checked session path, undo snapshots and atomic persistence; frozen timelines and running scene renders reject edits. Audio changes on a rendered scene set `scene_audio_render_dirty`, cleared by a successful render.
- `agent_api/scene_audio.py` exposes the same logic at `/projects/{pid}/speaking-audio/defaults` and `/projects/{pid}/scenes/{sid}/audio-settings` (GET/PATCH). PATCH supports `If-Match`; scene edits can import `audio_data`/`audio_name` or remove dialogue with `clear_audio`. The generated MCP `api_*` tools come from `endpoints.json`; do not add a separate local-only implementation.

#### [builder/elevenlabs.py](builder/elevenlabs.py)
- Speaking-only ElevenLabs account voice discovery through the official paginated API; no SDK dependency or speech generation. HTTP calls run in worker threads, with bounded responses/timeouts and errors that never echo keys or provider bodies.
- `web/music_video_builder/elevenlabs.mjs` owns Builder Settings key entry/test/explicit **Save API Key to Project** and Reference Builder character voice selection/public sample playback. Only `elevenlabs_api_key_project` is durable; the typed key and voice-list cache are transient. Restore/clear keys using the existing session lifecycle. Voice assignment is `flux_reference_builder.subjects[].elevenlabs_voice` (`enabled`, `voice_id`, `name`), mirrored to the primary subject and preserved by normalization. Scenes use the existing subject map.
- `agent_api/elevenlabs.py` exposes configured status, revision-checked key save/clear, voice pages and access tests at `/projects/{pid}/elevenlabs`, `/voices` and `/test`. Subject assignment uses existing reference upsert with validation. Refresh OpenAPI/endpoints for MCP parity. See [docs/ELEVENLABS_VOICES.md](docs/ELEVENLABS_VOICES.md) for local testing and API examples.

#### [builder/elevenlabs_voice_design.py](builder/elevenlabs_voice_design.py)
- Speaking-only Voice Design uses separate explicit ElevenLabs preview and account creation requests. Validate descriptions, sample text, model IDs and bounded base64 MP3 responses. Never retry account creation automatically or echo upstream error bodies.
- `llm/voice_design.py` writes an editable description through the selected Builder LLM Runner. UI/API coordinators use `prepare_llm_payload` to keep LM Studio on an already loaded model. API description generation runs as `elevenlabs.voice_description` in the existing job manager; job parameters contain no credentials.
- `web/music_video_builder/elevenlabs_voice_design.mjs` owns the character-card editor and candidate playback. `flux_reference_builder.subjects[].elevenlabs_voice_design` stores only `user_input`, `voice_description`, `preview_text`, `voice_name`, and `model_id`, mirrored to the primary subject. Audio and temporary generated IDs remain transient. Account creation returns a permanent ID; the UI assigns its local reference draft, while API clients use revision-checked subject upsert. See [docs/ELEVENLABS_VOICE_DESIGN.md](docs/ELEVENLABS_VOICE_DESIGN.md).

#### [builder/elevenlabs_speech.py](builder/elevenlabs_speech.py)
- Explicit one-take speech generation uses an enabled primary character voice and `eleven_v4` (default) or `eleven_v3`. Requests are bounded, run off the event loop, and are never retried automatically. Preview audio is returned as a transient MP3 data URL; existing scene audio import preserves the source file.
- Per-scene `scene_dialogue` stores only `speaker_id`, `text`, `delivery`, `allow_rewrite`, and `model_id`. `web/music_video_builder/scene_dialogue.mjs` owns the Speaking-only editor inside Audio Settings. Review, generate, preview, stage with Use Generated Speech, then Save Scene Audio Settings through the existing undo/revision/fit/ripple path. Draft and audio are committed together; no generated bytes or credentials enter session state.
- `llm/scene_dialogue.py` uses the selected runner and `elevenlabs_dialogue` instruction key from `llm/prompts/speech.py`, with existing scene/project overrides and shared presets. Reject changed spoken words unless rewriting is enabled. Instruction/preset writes use `atomic_write_text`. `agent_api/scene_dialogue.py` exposes craft jobs and read-only project speech generation; import through revision-checked audio-settings PATCH. See [docs/SCENE_DIALOGUE.md](docs/SCENE_DIALOGUE.md).

#### [builder/media.py](builder/media.py)
- **Purpose**: Visual asset tracking, frame extraction, and reference media management.
- **Key Functions**:
  - `_extract_video_final_frame_as_scene_image(video_path, target_image_path)`: Uses `torchcodec` or `cv2` to grab the exact final frame of a rendered scene video to use as the starting frame of the subsequent scene (First/Last Frame continuity).
  - `_archive_scene_image(project_folder, scene_num)`: Moves superseded scene images to a history folder before new iterations overwrite them.
  - `_scan_builder_scene_videos(project_folder)`: Traverses scene video directories and indexes render versions, timestamps, and resolutions.

#### [builder/paths.py](builder/paths.py)
- **Purpose**: Path sanitation, directory containment checks, native OS dialog integration.
- **Key Functions**:
  - `_resolve_existing_file(path, label)`: Validates that a file exists and normalizes Windows/POSIX path separators.
  - `_open_native_picker(type="file", ...)`: Spawns the operating system's native file/folder explorer dialog.
  - `_open_local_file(path)`: Launches the default system media player or image viewer for a rendered asset.

#### [builder/export_video.py](builder/export_video.py)
- **Purpose**: The timeline's **Export** button, next to Scenes Locked. `web/music_video_builder/export_video.mjs` turns it on only when every base scene has its final video (none rendering, no MiniMax draft), asks where to save with `POST /vrgdg/music_builder/pick_path` `kind: "save_video"` (`file_name` is the dialog's start name, from `builder/paths.py`), stitches with the Builder's own `stitchRenderedScenes` as `EXPORT_VIDEO.mp4`, then calls `POST /vrgdg/music_builder/export_final_video` (`source_path`, `destination_path`, `project_folder`, `remove_source`). That copies the stitch through a hidden `.partial` file and deletes it. Only an `.mp4` destination in an existing folder is accepted, and only an `EXPORT_VIDEO*` file directly in the project folder is ever removed. A Builder feature, not part of the Agent API (agents use `POST /projects/{project_id}/stitch`). The Rust app has the same two routes. Verify with `tests/test_export_video.py` and `node --test tests/export_video.cjs`.

#### [builder/thumbnail.py](builder/thumbnail.py)
- **Purpose**: The toolbar's **Thumbnail** button. `web/music_video_builder/thumbnail.mjs` opens a dialog whose first step is a scrubber over the whole timeline: the exact moment is picked by frame (1 frame and 1 s steps, scene jumps), and **Use this frame** calls `POST /vrgdg/music_builder/thumbnail/frame` (`project_folder`, `video_path`, `seconds` into that scene video), which snaps to the nearest frame, seeks half a frame before it so the frame the player showed is the one saved (a moment past the end gives the last frame) and keeps it as `<project>/thumbnail/source_NNNN.png`. A scene with no rendered video offers its scene image instead. `POST /vrgdg/music_builder/thumbnail/prompt` (`llm/thumbnail_prompt.py`, instruction in `llm/prompts/thumbnail.py`) has the Builder's LLM Runner look at that frame and write a YouTube-style prompt (title text, look and mood are inputs). Since 2026-11-07 the dialog offers only **Overlay**, **Qwen Image Edit**, **NanoBanana**, **API image** and **Browser AI** as three engines, **Flow**, **GPT Image** and **Meta AI** (Flux/Klein, MOSS-Image, MOSS-Image Edit, Krea 2, Z-Image, Ernie and the Change slider are gone from the front end). The backend keeps their builders, routes and prompt kinds, described next for whoever puts one back (`thumbnail_engines.mjs` builds each request from the Builder's own settings for that workflow): the **edit** workflows, NanoBanana, Flux/Klein, Qwen Image Edit and MOSS-Image Edit, take the frame as a reference image and follow an instruction (`engine_kind: "edit"`, or `"moss_edit"` for MOSS-Image Edit); the **restyle** workflows, Krea 2, Z-Image, Ernie and MOSS-Image, use it as an image-to-image source and are given a description of the finished picture (`engine_kind: "restyle"`, `THUMBNAIL_RESTYLE_PROMPT_INSTRUCTIONS`), with a Change setting mapped onto each one's own control (Z-Image and Ernie start step, Krea 2 creativity, MOSS-Image `denoise`). MOSS-Image's image to image (`use_image_to_image`, `image_to_image_path`, `denoise` in `build_moss_image_prompt`) only recolors the frame: it keeps the composition and ignores what the prompt asks to add, so it cannot be relied on to draw the title text. **MOSS-Image Edit** (`moss_image_edit`, `engine_kind: "moss_edit"`) is the real instruction edit: `build_moss_image_prompt` with `use_edit: true` builds ComfyUI's own `image_moss_image_edit` graph (`_build_moss_image_edit_api_prompt`, ComfyUI 0.43 or newer): the edit LoRA on the MOSS-Image model, `TextEncodeMOSSImageEdit` (format `Moss-Image-Edit`, the frame as `images.image_0` scaled to about 1 MP, the VAE connected, and again for the negative), skip layer guidance on layer 22, 30 steps, CFG 4, euler/normal. Every kind's LLM instruction starts with the project owner's own brief (`THUMBNAIL_ROLE_INSTRUCTIONS` in `llm/prompts/thumbnail.py`, word for word: change it only when they ask), followed by a short "Your Answer" section that turns it into the one prompt that step returns and carries the title rule. For MOSS-Image Edit that section asks for the short form the LoRA was trained on, "Add ... Keep the <named things> unchanged." (`THUMBNAIL_MOSS_EDIT_PROMPT_INSTRUCTIONS`): naming the headwear, hair and clothes in the Keep list is what stops them being redrawn. **The title text is mandatory in every kind**: the LLM rules ask for it in double quotes, and the dialog makes certain (`ensureThumbnailTitle` in `thumbnail_state.mjs`, after the LLM writes and again before Generate): a title already in quotes is put back to the typed spelling and case, a missing one gets `thumbnailTitleClause` appended, and the prompt box shows the result. `POST /vrgdg/music_builder/thumbnail/save` keeps each result as `<project>/thumbnail/thumbnail_NNNN.png`. The Flux/Klein and MOSS-Image builders replace each model name with the spelling ComfyUI lists (`runner/models.py` `_resolve_model_choice`: same path ignoring slash and case, else the same file name), so a factory default such as `flux\flux2-vae.safetensors` finds `flux2-vae.safetensors`; a model that is not installed says which one. `queueWorkflowPrompt` now puts ComfyUI's `node_errors` (node, input, value) in the message instead of only "Prompt outputs failed validation".
- **Intro**: the choice is the session key `thumbnail_intro` (`enabled`, `image_path`, `engine`, `overlay`, `api_image` (`{model}`), `title`, `style_notes`, `prompt`, `history`, and the chosen frame as `source_path`, `source_kind` `frame` or `image`, `source_frame`, `source_seconds`, `scene_id`; `thumbnail_state.mjs` normalizes it and owns the frame math, `BUILDER_SESSION_DATA_KEYS` lists it). `stitchRenderedScenes` calls `applyThumbnailIntroAfterStitch` after the overlay pass, only for the full video, which calls `POST /vrgdg/music_builder/thumbnail/prepend` (`input_path`, `image_path`, `replace_source`). The picture becomes the video's **first frame**: exactly one frame (1 / the video's frame rate, with the same length of silence, never a length of time) in front of the stitched video, made to match its size, frame rate and audio format and joined by stream copy. The join is checked by counting packets (exactly one more than before), and a re-encode takes over when the copy join does not give that. Scenes, timeline numbering and audio sync are never touched, so stitching again gives the plain video.
- **Own picture and own intro video** (the dialog no longer needs scenes: with none it opens with only these two choices and the picture preview). **Own picture**: `Choose a picture...` (`POST /vrgdg/music_builder/pick_path`, `kind: "image"`) or a typed path, then `POST /vrgdg/music_builder/thumbnail/save` with `source_path`, which copies it into `<project>/thumbnail/thumbnail_NNNN.png` like a generated one. It becomes `image_path`, switches `enabled` on and joins `history` with `engine: "own"` (`THUMBNAIL_OWN_PICTURE`; it is a history name, never an engine to generate with). A picture that is not the video's shape fills the frame and is cropped (the one-frame clip uses `scale ... increase,crop`). **Own intro video**: `thumbnail_intro.video_intro_path` and `video_intro_enabled` (`Choose a video...` uses `pick_path` `kind: "video"`; the file is used where it is, never copied). `stitchRenderedScenes` runs `applyVideoIntroAfterStitch` before `applyThumbnailIntroAfterStitch`, so with both on the finished video is: the thumbnail's one frame, then the intro video, then the video. `applyVideoIntroAfterStitch` calls `POST /vrgdg/music_builder/video_intro/prepend` (`input_path`, `intro_path`, `replace_source`, `crf`; `builder/video_intro.py`): the whole intro is conformed to the stitched video's size (fitted inside the frame with black bars, never cropped), frame rate (`fps`), pixel format and audio format (its own sound resampled to the video's sample rate and channels, silence when it has none, `apad` and `-t` so the sound is exactly as long as the picture), then joined by stream copy. The join is checked by counting packets (intro frames plus the video's frames) and a re-encode takes over when it does not match. Like the thumbnail it is only for the full video, a failure leaves the plain video and shows the reason, and nothing before the stitch is touched. `tests/test_video_intro.py` runs real ffmpeg.
- **Qwen Image Edit prompts** (`engine_kind: "qwen_edit"`, `THUMBNAIL_QWEN_EDIT_PROMPT_INSTRUCTIONS`): an edit model already sees the frame, so a prompt that describes the picture (the person, the scene, the camera, the grain) buries the one thing to make. On a real frame the generic brief ("recrop", "depth of field", a long description) gave a plain jagged headline, and a short prompt about the change gave a full wildstyle graffiti piece. The instruction therefore asks for the shape of Qwen's own prompt rewriter (https://github.com/QwenLM/Qwen-Image, `prompt_utils.py`): direct and specific, the change first (all text in double quotes, a style described by its key visual features), then one short "Keep ... unchanged.": (1) `Add the text "<title>" as ...` with most of the words on the lettering (style from the style notes, fill or gradient, outline and glow, drips, splatter, swirl lines and their colors, where it goes inside the frame, how big), (2) optionally one short enhancement sentence, (3) `Keep <the person, headwear, clothes, background> unchanged.` The lettering style comes from the dialog's **Style notes**, and the mandatory-title fallback sentence (`thumbnailTitleClause`) carries those notes instead of asking for sans-serif capitals. The other kinds still use the owner's brief.
- **Qwen Image Edit engine** (`qwen_image_edit`, kind `qwen_edit`): `POST /vrgdg/workflow_runner/build_qwen_image_edit_prompt` (`_build_qwen_image_edit_api_prompt`, Rust `build_qwen_image_edit`) builds the graph of ComfyUI's own `image_qwen_image_edit_2511` template: `TextEncodeQwenImageEditPlus` for the instruction and an empty negative (both see the pictures and the VAE), `FluxKontextMultiReferenceLatentMethod` on both, the first picture scaled by `FluxKontextImageScale` and also the start of the sampling, `ModelSamplingAuraFlow` (shift 3.1) and `CFGNorm`. The request carries no model names: the builder picks the newest installed `qwen_image_edit` diffusion model (2511 before 2509, a smaller fp8/int8 file before a bigger one), `qwen_2.5_vl_7b_fp8_scaled`, `qwen_image_vae` (not the 2.1 VAE) and the 4 step Lightning LoRA of the same version when it is installed (4 steps at CFG 1; without it 40 steps at CFG 4; `turbo: false` or `lora_name: "[none]"` leaves it out). Up to 3 pictures: the first scaled, the others as they are. On a real frame it kept the person, the skin tone and the scene (unlike Krea 2 and MOSS-Image Edit), but it still redraws pixels. H3 Studio's port is compared with the pack's graphs in `fixtures/image/qwen_image_edit.json`.
- **Overlay engine**: the only way to keep the person and the scene exactly. Every AI image workflow redraws the frame (MOSS-Image Edit keeps the composition but still redraws faces: the skin tone and the face drift; Krea 2 rebuilds the scene even at a low strength), so the first engine in the list, **Overlay**, uses no image model. `POST /vrgdg/music_builder/thumbnail/overlay` (`project_folder`, `source_path`, `title`, `color`, `position`, `strength`) calls `builder/thumbnail_overlay.py` (Pillow and numpy), which keeps every pixel of the frame and puts layers on it like a thumbnail made in an image editor: a color grade (S curve, more color, warm highlights over cool shadows), a glow on the brightest parts, a vignette, and the title in bold letters (Impact, with fallbacks; a line with Arabic in it is drawn whole, joined and right to left, by khatt's `khatt.pillow.text` in its bundled Lalezar, since Impact has no Arabic letters and one character at a time cannot join them) with an outline, a drop shadow and a glow in one of five looks (`yellow`, `white`, `orange`, `cyan`, `red`), wrapped to at most 3 lines, in the calmest part of the frame (the box with the fewest edges, from an integral image; `position` `auto` prefers the upper part, or `top`, `bottom`, `left`, `right` limit the search). `strength` 0 to 100 (60 by default) scales the grade, the glow and the vignette: with strength 0 and no title the result is the frame byte for byte. It saves `<project>/thumbnail/thumbnail_NNNN.png` itself, so the dialog skips the ComfyUI queue, the LLM and `thumbnail/save`. H3 Studio does not have it yet: its capabilities answer has no `overlay`, so the dialog does not offer the engine there (`tools/parity_report.py` names the route as left out). Verify with `tests/test_thumbnail_overlay.py`.
- **API image engine** (`api_image`, kind `edit`, the owner's brief): `POST /vrgdg/music_builder/thumbnail/api_image` (`project_folder`, `source_path`, `prompt`, `provider`, `api_key`, `model`) calls `builder/thumbnail_api_image.py`, which sends the frame and the prompt to the image API of the **LLM Runner's** provider with that provider's key (the dialog reads `llm_api_provider` and `llm_api_key` from `currentLlmRunnerPayload()`, so Gemini (`google`), Grok (`grok`, or the old `xai`) and OpenAI work and any other provider is refused with what to pick). `llm/api_image.py` has one function per provider and nothing else: Gemini `generateContent` with the key in the `x-goog-api-key` header (never the URL, so it cannot appear in an error), `responseModalities` text and image and `imageConfig.aspectRatio` 16:9; Grok `POST https://api.x.ai/v1/images/edits` with the frame as a `data:` URI in `image.url` and `response_format: "b64_json"`; OpenAI `POST /v1/images/edits` as a form at 1536x1024. A 400 on an option the model does not know is retried once as the plain request. The frame is shrunk to 2048 pixels on its long side before it is sent, and an answer that is not 16:9 (OpenAI has no 16:9 size) is centre-cropped to it (`fit_wide`). The image models offered per provider are `API_IMAGE_PROVIDERS` in `llm/api_image.py` (the capability answer carries them to the dialog, which also takes any model name typed in); they are kept apart from the chat model lists on purpose (`tests/test_builder_llm_runner_grok_models.py` keeps `grok-imagine` out of those). It saves `<project>/thumbnail/thumbnail_NNNN.png` itself, so the dialog skips the ComfyUI queue and `thumbnail/save`. The Grok image fields and answer shape are not fully documented by xAI (the adapter accepts `b64_json` or a `url`), and the three adapters have only been run against mocked HTTP. H3 Studio has the same engine (`rustapp/crates/h3-llm/src/api_image.rs` for the three provider calls and the 16:9 crop, `rustapp/crates/h3-builder/src/thumbnail_api_image.rs` for the route's checks and the saved file, with `api_image` in its capabilities answer). Verify with `tests/test_thumbnail_api_image.py`.
- **Browser AI engines** (`browser_flow`, `browser_gpt`, `browser_meta`, kind `edit`): the Image panel's Browser AI (Flow Nano Banana, GPT Image or Meta AI, driven in the person's own Chrome by the nodes of `browser/nodes.py`) as three more image workflows, one for each site, each its own entry in the engine list (`Flow: Nano Banana in your browser`, `GPT Image: ChatGPT Images in your browser`, `Meta AI: meta.ai in your browser`). Each is a ComfyUI workflow like NanoBanana: the dialog posts `{provider, prompt, aspect_ratio: "16:9", image_ingredients: [{path: <the frame>}], timeout_seconds, reuse_open_project: false}` to `POST /vrgdg/workflow_runner/build_flow_gpt_image_prompt`, queues the graph, waits for the picture in ComfyUI's history and keeps it with `thumbnail/save`. The site of an engine is fixed by the engine (`THUMBNAIL_BROWSER_ENGINE_PROVIDERS` in `thumbnail_state.mjs`, `thumbnailBrowserProvider(engine)`), so there is no provider dropdown and the engine is what is saved with the project (`thumbnail_intro.engine`). A project saved when Browser AI was one engine (`browser_ai` plus `thumbnail_intro.browser_ai.provider`) opens on the engine of that site, Flow when none was chosen (`normalizeThumbnailIntro`). The chosen engine's site is the only one that runs: `browserAiSettings()` takes the Image panel's settings (`state.flowGptBrowserSettings`, handed over by `engineSettings("browser_ai")`, so the timeouts and the login are the panel's) with that site and a `failure_mode` that never tries another one, whatever the panel's own failure mode says. The Browser AI nodes have no seed and ComfyUI skips a graph it already ran, so each try moves the timeout by one second (`browserAiTries` in `thumbnail.mjs`), like the Image panel does. The pack's capabilities answer says `browser_ai: true`. H3 Studio drives Chrome itself (`rustapp/crates/h3-browser`, no Node.js and no Playwright), so its capabilities answer also says `browser_ai_direct: true` and the dialog does not build a workflow: it posts `{project_folder, source_path, prompt, provider, timeout_seconds, reuse_open_project: false}` to `POST /vrgdg/music_builder/thumbnail/browser_ai`, which keeps the picture as the next `thumbnail_NNNN.png` (so there is no queue and no `thumbnail/save`), and an "Open Chrome and sign in" button posts the chosen engine's `{provider}` to `POST /vrgdg/music_builder/thumbnail/browser_ai/open` (each site has its own Chrome window and sign-in, so it is clicked once per engine). The pack has neither route and never says `browser_ai_direct`. `thumbnailBrowserAiDirectRequest` and `thumbnailBrowserAiOpenRequest` in `thumbnail_engines.mjs` build both requests. Verify with `node --test tests/thumbnail_engines.cjs tests/thumbnail_dialog.cjs`. The dialog has only been run against the fake DOM and mocked routes. The app's own Chrome driver (`rustapp/crates/h3-browser`) has run end to end on the real Flow site once (2026-11-10), but never on ChatGPT Images or Meta AI.
- **Capability**: `GET /vrgdg/music_builder/thumbnail/capabilities` answers `{version, frame, overlay, api_image, browser_ai, browser_ai_direct, video_intro}` (`api_image` is `{providers: {name: {label, models, default}}}`); a build without it leaves the button hidden and the stitch unchanged, one without `frame` can only offer scene images, one without `overlay` does not offer the Overlay engine, one without `api_image` does not offer the API image engine, one without `browser_ai` does not offer the Browser AI engine (one with `browser_ai_direct` runs it through its own route, see the Browser AI engine) and one without `video_intro` does not offer the own intro video (`state.videoIntroAvailable`). A Builder feature, not part of the Agent API. Verify with `tests/test_thumbnail.py`, `tests/test_video_intro.py`, `tests/test_thumbnail_engines.py`, `tests/test_thumbnail_api_image.py` and `node --test tests/thumbnail_state.cjs tests/thumbnail_engines.cjs tests/thumbnail_dialog.cjs tests/node_errors.cjs` (the dialog's logic against a fake DOM). The MOSS-Image Edit graph is in `tests/test_thumbnail_engines.py` (`MossImageEditTests`); H3 Studio's port is compared with the pack's graphs in `fixtures/image/moss_image_edit.json`.
- **MOSS-Image models and settings**: `web/music_video_builder/moss_settings.mjs` owns the one saved object (`localStorage` key `vrgdg_moss_image_reference_settings`: diffusion model, text encoder, VAE, sampling LoRA, Edit LoRA, preset, steps, CFG, size, seed) that the Reference Builder's MOSS-Image option, the Thumbnail dialog and the **MOSS-Image** tab of Models > Select models all read, so a model chosen in one place is the model used in the others. `moss_image_panel.mjs` is that tab. It is reached from **MOSS-Image (models)** in the Image tab's model list (`addMossImageOption`, which opens `showModelDownloadModal({ modelSelections, select: "MOSS-Image" })` and puts the list back on the mode in use), because MOSS-Image has no scene generator in the Image tab. The tab lists what ComfyUI has installed from `GET /vrgdg/workflow_runner/i2v_choices` and `lora_list`, never swaps a saved model that is not installed for another one, and warns when the Edit LoRA is missing (it also needs a ComfyUI newer than v0.42.1). Browser-side only: no route, Agent API or MCP change. Verify with `node --test tests/moss_settings.cjs tests/moss_image_panel.cjs tests/model_install_button.cjs`.

#### [builder/video_editor.py](builder/video_editor.py)
- **Purpose**: Static asset delivery endpoints for high-throughput video/image timeline streaming.
- **Key Endpoints**:
  - `GET /vrgdg/video_editor/video?path=<path>`: Streams video files with `Cache-Control: public, max-age=31536000, immutable` headers keyed to scene cache busters to enable instant browser timeline playback without re-fetching.
    - Preview downloads include an inline Content-Disposition with the actual basename. MP4/M4V clips explicitly use `video/mp4` and an `.mp4` download filename; other containers retain their own extensions. FileResponse preserves range playback. `makeEditorVideoUrl` adds stable `v=2` to bypass cached responses with older MIME/filename headers.
  - `GET /vrgdg/video_editor/image?path=<path>`: Serves image files and thumbnails.

---

### Workflow Runner & Graph Compiler (`runner/`)

The `runner` package is the code generation and execution engine that converts project settings into executable ComfyUI workflow prompt graphs.

#### [runner/nodes.py](runner/nodes.py)
- **Purpose**: Canvas UI nodes for workflow runners and system memory clearing.
- **Nodes Registered**:
  - `VRGDG_MiniMaxH3TurboLoRACompat`: "VRGDG MiniMax-H3 Turbo LoRA Compatibility"
  - `VRGDG_ZImageWorkflowRunnerUI`: "VRGDG Z-Image Workflow Runner UI"
  - `VRGDG_ClearMemoryButtonUI`: "VRGDG Clear Memory Button"

#### [runner/routes.py](runner/routes.py)
- **Purpose**: Compiles requested workflows and coordinates background generation jobs.
- **Key Endpoints**:
  - `/vrgdg/workflow_runner/build_zimage_prompt`: Assembles Z-Image / SDXL / Flux prompt graphs.
  - `/vrgdg/workflow_runner/build_i2v_prompt` & `build_t2v_prompt`: Assembles LTX-Video generation graphs.
  - `/vrgdg/workflow_runner/build_minimax_h3_prompt`, `build_minimax_h3_2pass_prompt`, `build_minimax_h3_advanced_2pass_prompt`: Assembles single- and multi-pass MiniMax H3 generation graphs.
  - `/vrgdg/workflow_runner/build_flf_prompt`: Assembles First/Last Frame guided interpolation graphs.
  - `/vrgdg/workflow_runner/collect_scene_video`: Locates rendered outputs in ComfyUI output folders and imports them into the project.
  - `/vrgdg/workflow_runner/match_scene_video_start_color`: Matches output video start frames to source image color profiles to prevent color shifts.
  - `/vrgdg/workflow_runner/stitch_scene_videos`: Invokes `ffmpeg` to stitch all approved scene video clips into a single continuous video with muxed audio.

#### [runner/api_graph.py](runner/api_graph.py)
- **Purpose**: Graph construction builder primitives. Generates unique string node IDs, links inputs between nodes, and formats the output into the standard ComfyUI API schema: `{node_id: {"class_type": ..., "inputs": {...}}}`.

#### [runner/ltx_workflows.py](runner/ltx_workflows.py)
- **Purpose**: Compiler for LTX-Video pipelines (Text-to-Video, Image-to-Video, First/Last Frame guidance, STG guidance, frame rate, and aspect ratio conditioning).

#### [runner/minimax_workflows.py](runner/minimax_workflows.py)
- **Purpose**: Compiler for MiniMax H3 pipelines. Assembles model loading, text conditioning, image reference attachment, audio drive conditioning, latent upscale stages, and fast VAE decoding.

#### [runner/minimax_inputs.py](runner/minimax_inputs.py)
- **Purpose**: Input parsing, validation, and token/frame duration alignment specifically for MiniMax H3 executions.
- **I2V 2 Pass**: selects `minimax_i2v_audio_driven_builder_latent_upscale_2pass_api.json` in `Workflows/UsedForUIDoNotTouch`. The shared two-pass compiler applies the same video settings as Reference to Video, using FL2VA/FL2V model and LoRA choices and separate first-frame conditioning at each pass's resolution. Input audio only; 2 Pass Advanced is not offered for I2V.

#### [runner/minimax_patches.py](runner/minimax_patches.py)
- **Purpose**: Injects optional patches (such as Turbo LoRA or camera motion control weights) into MiniMax H3 model nodes.

#### [runner/image_workflows.py](runner/image_workflows.py)
- **Purpose**: Compiles prompt graphs for image generators (Flux Schnell/Dev, Z-Image, SDXL) with support for reference conditioning images.

#### [runner/utility_workflows.py](runner/utility_workflows.py)
- **Purpose**: Compiles background helper workflows such as Whisper speech-to-text transcription and standalone memory cleanup prompts.

#### [runner/video_files.py](runner/video_files.py)
- **Purpose**: Output file handling, video trimming, format verification, and ffmpeg assembly.

#### [runner/models.py](runner/models.py)
- **Purpose**: Dataclasses and type definitions representing model configurations, samplers, schedulers, and resolution settings.

---

### Unified LLM Subsystem (`llm/`)

The `llm` package provides unified text generation, prompt rewriting, concept generation, and interactive agent capabilities across multiple backends.

#### [llm/api.py](llm/api.py)
- **Purpose**: Unified multi-provider API client node. Supports OpenAI, Anthropic Claude, Google Gemini, Grok (xAI), Ollama, and LM Studio.
- **Node Registered**:
  - `VRGDG_LLM_Multi`: "🤖 VRGDG LLM Multi 🤖"
- **Features**: Handles multimodal image inputs, system instructions, temperature/seed control, structured JSON schema enforcement, and retry loops.

#### [llm/gguf.py](llm/gguf.py)
- **Purpose**: Direct local GGUF model execution using `llama-cpp-python` with CUDA acceleration.
- **Nodes Registered**:
  - `VRGDG_QwenGGUF`: "🧠 VRGDG Qwen GGUF 🧠"
  - `VRGDG_SuperGemmaGGUFChat`: "🧠 VRGDG SuperGemma GGUF Chat 🧠"
  - `VRGDG_UnloadGemmaModels`: "VRGDG Unload Gemma/GGUF Models"
- **GPU choice**: the loaders take a GPU through the instance setting `_gpu_device` (`-1` is automatic, which lets llama.cpp spread a model over every GPU ComfyUI sees; a number puts the whole model on that GPU with `split_mode` none and `main_gpu`). The Builder sets it in `builder_runner._builder_local_llm` from the request's `gpu_device`, a node from its optional `gpu_device` input (always the last widget, so saved workflows keep their values). The model cache key includes it. The number is the CUDA number inside the ComfyUI process, which `CUDA_VISIBLE_DEVICES`, `--cuda-device` and `--default-device` change and which can differ from Task Manager and `nvidia-smi`.
- **Whole reply (`keep_all_text`)**: `VRGDG_GeneralGGUF.generate_prompt` ends with `_enforce_preset_output` (from `VRGDG_Qwen25`), which keeps one paragraph (the last one of 8 or more words), so a story or a list of sections comes back as its last paragraph. The Builder never meets this because `builder_runner._run_builder_text_llm` calls `_run_gguf_text_pipeline` itself. The SuperGemma node has an optional `keep_all_text` input (last widget, hidden with the advanced ones, off by default) that skips that cut. H3 Studio sets it for every step that keeps paragraphs and tells the user to update the pack when the node lacks the input (`tests/test_gguf_keep_all_text.py`).

#### [llm/gpus.py](llm/gpus.py)
- **Purpose**: The GPU list for the LLM Runner and the number rules (`normalize_gpu_device`, `gpu_kwargs`, `check_gpu_device`). `list_gpus` joins the cards of the computer (NVML, then `nvidia-smi`) with the cards the process sees (torch), matched by UUID, so a card hidden from ComfyUI is listed with the reason. It is served as `gpus` in `GET /vrgdg/music_builder/gemma_choices` and by `GET /vrgdg/music_builder/llm_gpus` (the app asks that route, because only the ComfyUI process knows its own numbers). Front end: `web/music_video_builder/gpu_choices.mjs`. The setting is saved as `gemma_gpu_device` with the other runner settings (project session, the global runner file, `llm_payload_from_session`).

#### [llm/google.py](llm/google.py)
- **Purpose**: Google Gemini and Imagen integration.
- **Node Registered**:
  - `VRGDG_NanoBananaPro`: "🚀 VRGDG NanoBanana Pro 🚀"

#### [llm/builder_agent.py](llm/builder_agent.py)
- **Purpose**: Conversational AI assistant logic embedded inside the Video Builder UI. Handles user queries about project planning, scene direction, prompt critique, and shot progression.

#### [llm/builder_instructions.py](llm/builder_instructions.py)
- **Purpose**: Manages system prompts, persona templates, and instruction presets for image and video prompt generation.

#### [llm/builder_runner.py](llm/builder_runner.py)
- **Purpose**: Dispatch router for builder LLM tasks. Dynamically routes requests to LM Studio, local GGUF, or cloud APIs with automatic fallback and seed retry. Local runs use the request's `gpu_device` (see GPU choice under `llm/gguf.py`).

#### [llm/image_prompt_generation.py](llm/image_prompt_generation.py)
- **Purpose**: Domain-specific prompt expansion for image models (Flux, Z-Image, SDXL). Generates consistent character descriptions, architectural lighting details, and color palettes from raw lyrics or concept notes.

#### [llm/video_prompt_generation.py](llm/video_prompt_generation.py)
- **Purpose**: Domain-specific prompt expansion for video models (LTX, MiniMax). Crafts dynamic camera motions (pan, tilt, crane, dolly, orbit), action beats, physical dynamics, and scene transitions.

#### [llm/output_checks.py](llm/output_checks.py)
- **Purpose**: Resilient JSON parsing and validation. Extracts JSON payloads enclosed in markdown code fences, fixes trailing commas, validates schema fields, and recovers gracefully from truncated responses.

#### [llm/text_cleaning.py](llm/text_cleaning.py)
- **Purpose**: Strips conversational preambles, trailing commentary, markdown formatting, and hallucinated prompt tags from raw LLM outputs.

#### [llm/cache.py](llm/cache.py)
- **Purpose**: In-memory and disk-based caching for prompt expansions to minimize redundant API costs.

---

### MiniMax H3 Video Engine (`minimax/`)

The `minimax` package implements high-performance conditioning, latent management, and decoding nodes for the MiniMax H3 video architecture.

- `minimax/vae_decode.py` owns batched spatial VAE decoding; `H3FastVAEDecode` delegates to it. Its seam blending follows the installed stock VAE's policy, including newer ComfyUI versions that blend already-composited overlap strips.
- I2V stores its Single/2 Pass caches in `i2v_pass_profiles`, separate from `ref_pass_profiles`. `i2v_pass_settings_version` migrates older I2V saves to Single because their saved `render_pass` was previously ignored. Keep these migrations and mode-specific defaults synchronized in `minimax_h3.mjs` and `minimax/settings_payload.py`.
- Image to Video and Image + Reference use per-scene frames and do not support between-scene continuity. Hide the continuity settings section in these modes; show continuation direction/timing only while final-frame prompt continuation is active. Keep frontend eligibility and `minimax/scene_inputs.py` synchronized, and ignore saved continuity modes when building image-mode render payloads.
- FLF transition style and optional direction are shared MiniMax settings (`i2v_transition_style`, `i2v_transition_direction`), inherited globally unless the existing scene settings lock is enabled. `minimax_h3.mjs` owns presets/default normalization; `minimax_i2v_transition.mjs` owns creative prompt guidance; keyframe UI controls save through the existing panel and event modules. Normal I2V ignores these settings. Changing them requires regenerating Create Prompt and does not change frame conditioning or sampler settings. Transition settings stay shared when switching Single / 2 Pass.
- I2V Normal / FLF is stored per scene as `minimax_h3_i2v_frame_mode`; the selected scene image is the first frame and `first_last_frame_end_image_path` is its independent last frame. Legacy last images imply FLF until an explicit mode is saved. `minimax_keyframe_state.mjs` owns eligibility/validation, and `minimax_keyframes.mjs` owns the pickers/previews. Existing image generators and scene image history supply frame choices. Both passes accept these same inputs. `runner/minimax_keyframes.py` inserts `VRGDG_MiniMaxH3KeyframeTiming`, whose service in `minimax/keyframes.py` aligns conditioning to the range retained by exact scene trimming without copying latent tensors. Normal ignores saved last images; FLF requires both frames. No previous-scene frame resolution is used.
- MiniMax I2V FLF uses the existing A → B timeline thumbnail layout. Eligibility uses the effective MiniMax mode for that scene and `miniMaxI2VFLFEnabled`; its thumbnail sources are the selected scene image and explicit last image, never LTX chaining resolvers. Keyframe edits repaint timeline segments directly as well as the scene list.

- **DMAD sampling** (`use_dmad`): a row under the pipeline buttons, shared by Standard and RefMod. Choosing DMAD fills in the existing settings instead of adding a second set: the DMAD LoRA as extra LoRA 1 on pass 1, the refiner as the pass 2 Turbo LoRA at 0.7, `lcm` / `simple` / 4 steps, 3 pass 2 steps at 0.2 denoise, and a pass 1 sigma shift of 12 video / 2 audio. `MINIMAX_H3_DMAD_PRESET` and `setMiniMaxH3Dmad` (`minimax_h3.mjs`) do it, for the current settings and every saved pass profile, and remember what they replaced in `dmad_backup` so Standard puts it back (LoRAs added meanwhile stay). Single and 2 Pass only: `three_pass` becomes `two_pass`. A scene with the MiniMax lock keeps its own `use_dmad`, and a scene locked before DMAD existed starts with it off. `set_minimax_h3_dmad` and `DMAD_PRESET` in `minimax/settings_payload.py` are the Python twin (an API patch of `use_dmad` goes through `apply_minimax_h3_settings_patch`); `tests/test_minimax_dmad.py` checks the twin against the UI. The graph compiler knows nothing about DMAD, only about the settings it fills in. The two files are installed from the Models dialog's Dmad Models tab (`core/model_downloads.py`).
- **Sigma shift** (`sigma_pass1_*`, `sigma_pass2_*`): the `MiniMaxH3SigmaShift` (ModelSamplingMiniMaxH3) node, off by default, with a video and an audio value per pass (pass 1 is also the single pass). `_patch_minimax_h3_sigma_shift` (`runner/minimax_patches.py`) puts it last on a pass's model path, after the LoRAs and optional patches, so the scheduler and guider read the shifted model. Single and 2 Pass only; 2 Pass Advanced ignores it. Node ids 9401 / 9402. The keys are in `build_minimax_render_payload` and `video_render.mjs`.

#### [minimax/latent_manager.py](minimax/latent_manager.py)
- **Purpose**: Serialized latent storage and frame-token math for MiniMax H3. Eliminates pixel-space VAE re-encoding drift across chained scene passes.
- **Key Symbols**:
  - `_FRAME_PER_TOKEN = (1, 4, 4, 4, 4)`: MiniMax H3 temporal latent token compression pattern.
  - `_tokens_to_frames(token_count)` & `_frames_to_tokens(frame_count)`: Performs exact conversions between video frame counts and temporal latent tokens.
  - `class SceneLatentManager`: Manages `.latent` safetensors files in `latents/`, tracks dirty flags, handles predecessor dependencies, and renames latent files when scenes are reordered.
  - `scene_latent_manager`: Singleton instance.

#### [minimax/nodes.py](minimax/nodes.py)
- **Purpose**: Core canvas nodes for MiniMax H3 generation.
- **Nodes Registered**:
  - `H3FastVAEDecode`: "H3 VAE Decode Fast (Batched Tiles)" — Memory-efficient tiled VAE decoder preventing out-of-memory errors on long clips.
  - `VRGDG_MiniMaxH3AudioDrive`: "VRGDG MiniMax H3 Audio Drive" — Injects audio waveform conditioning into MiniMax H3 to drive motion/sync.
  - `VRGDG_MiniMaxH3ReferenceMediaFromPaths`: "VRGDG MiniMax H3 Reference Media From Paths" — Binds character and background reference images.
  - `VRGDG_MiniMaxH3ImageReferenceToVideo`: "MiniMax H3 Image + Reference to Video" — High-level conditioning node for Image-to-Video with multiple reference images.

#### RefMod pipeline (`minimax/refmod_*.py`, `runner/minimax_refmod.py`)
- **Purpose**: A project-wide pipeline (`minimax_h3_settings.pipeline == "refmod"`) that renders scenes from saved RefMods (`models/refmods/<type>/<name>.safetensors`, made in RefMods Studio) instead of reference images. Full design: [docs/REFMOD_INTEGRATION_SPEC.md](docs/REFMOD_INTEGRATION_SPEC.md).
- **Files**:
  - `minimax/refmod_picker.py`: file-dialog image picker, describe prompts per type, metadata and combine nodes.
  - `minimax/refmod_studio.py`: create a RefMod from images (crops, quality presets, fixed folder per type) and save a Reference Builder image as a RefMod.
  - `minimax/refmod_library.py`: list saved RefMods and their previews (`/vrgdg/refmod/library`, `/vrgdg/refmod/preview`) and delete one with its preview (`POST /vrgdg/refmod/delete`, `delete_refmod`; the MiniMaxH3Mod pack folder is protected).
  - `minimax/refmod_server.py`: the pack's side of the RefMod server, the H3 RefMod Server, a separate project that is not part of this repository. The server wants a sign-in with GitHub or Discord, so no secret ships with this code: the server keeps its own OAuth secrets and gives each person a personal token. Routes under `/vrgdg/refmod/server`: `settings` (GET/POST `{url}`), `signin` (GET: the ways to sign in; POST `{provider}`: start, returns the address to open in a browser), `signin/poll` (POST: waits for the person to finish and then saves the token), `signout` (POST), `library` (GET), `preview?id=` (GET), `upload` (POST `{name}`; the answer has `status` `approved` or `pending`), `download` (POST `{id}`), `delete` (POST `{id}`, only your own) and `report` (POST `{id, reason}`). Failures carry the server's `code` (`signin_required`, `banned`, `signin_failed`, `signin_expired`). The browser never calls the server itself, and the secret that collects a sign-in stays in this process. Settings (address, token, the address the token came from, account name) live in `VRGDG_Model_Defaults/refmod_server.json`; a token is only sent to the address it came from, so changing the address means signing in again. A download never overwrites (a taken name becomes `name (2)`), checks the file against its id (SHA-256) and the RefMod header, and cleans the type and name itself. H3 Studio has the same routes (`crates/h3-api/src/vrgdg/refmod_server.rs`); change both together. The default address is `DEFAULT_SERVER_URL` (https://aidigitalcreations.com).
  - `agent_api/refmod_stems.py`: what an agent can do with them. `POST /refmods` (tool `refmod_create`) makes a RefMod from pictures as a GPU job with the same `create_refmod` the Studio calls, and a request that cannot work is a 400 before any job exists. A card is bound to a saved RefMod by `PUT /references/subjects|locations/{rid}` with `source: "refmod"` and `refmod: {name, strength}` (`_refmod_binding` in `agent_api/mutations.py` reads folder, type, kind, tokens and frames from the file and refuses a name that is not saved). `POST /projects/{pid}/audio/stems` (tool `audio_stems_split`, `separate_project_audio` in `builder/audio_stems.py`) splits the whole song and writes `no_vocals.wav` for a scene render's `audio_path`.
  - `web/music_video_builder/refmods_viewer.mjs` (+ `refmods_viewer_data.mjs`, pure helpers tested by `tests/refmods_viewer.mjs`): the RefMods Viewer next to the RefMods Studio button; categories, picture cards and details from `/vrgdg/refmod/library` and `/vrgdg/refmod/preview`, and a Delete button behind `confirmDestructiveAction`. A "My RefMods / Server RefMods" switch shows what others shared (`refmods_server.mjs`: the fetch helpers, the Server settings / sign-in dialog, which also precedes "Share to server", and the Report dialog); a shared card is keyed by its server `id`, not its name, shows who shared it and, for the uploader's own, "Waiting for approval" or "Hidden". Without a sign-in the Server tab offers "Sign in" instead of a list.
  - `web/music_video_builder/refmod_quick_add.mjs` (+ `refmod_quick_add_data.mjs`, tested in `tests/refmods_viewer.mjs`): the Quick Add RefMod button on the Reference Builder Subjects and Locations tabs (RefMod pipeline only). It adds one ready card per picked RefMod; the name, description, reference type, clothing set and `refmod` come from the library entry (`cardFieldsFromRefmod`). Backgrounds become location cards.
  - `minimax/refmod_scene.py`: which RefMods a scene uses, their order and the `<Video n>` / `<Picture n>` / `<Audio n>` labels. Twin of `web/music_video_builder/refmod_labels.mjs`; both are checked against `tests/refmod_scene_cases.json`.
  - `runner/minimax_refmod.py`: rewires a built single or 2 pass graph so the guiders read *Text Encode with RefMods* (needs ComfyUI-MiniMaxH3Mod). The scene audio becomes an audio RefMod so `<Audio 1>` still exists. A scene that uses a RefPack loads every reference through `VRGDG_RefPackSceneLoader` and joins its voice references after the scene audio; a scene with plain RefMods builds the same graph as before.
- **RefPacks** (`minimax/refpack_*.py`, `agent_api/refpacks.py`, `web/music_video_builder/refpack_*.mjs`): one file holding a character, place or thing in named parts (identity, outfit, location, style, object, motion, voice).
  - **Format** (`refpack_format.py`, pure): an ordinary ComfyUI-MiniMaxH3Mod bundle (`refmod_meta` with `_format_version` 5, tensors `ref_N`) plus a `vrgdg_refpack` header naming the parts and the members each one holds. Saved as `models/refmods/packs/<type>/<name>.safetensors`. The RefMod library leaves bundles out, so old RefMod flows do not see packs. A bundle saved by the RefMod pack itself is listed with one part per member.
  - `refpack_library.py`: list, find, delete and preview (`GET /vrgdg/refpack/library`, `/preview`, `POST /delete`). `/vrgdg/refmod/library` also returns `refpacks`, and `/vrgdg/refmod/preview` serves pack previews, so the Builder needs one request and one preview address.
  - `refpack_build.py` + `refpack_media.py`: combine saved RefMods (copied unchanged; a picture stack is split back into one member per picture), parts of other packs and new pictures, video or voice (encoded with the RefMod pack's extract nodes). Routes `POST /vrgdg/refpack/create` and `/upload` and the node `VRGDG_RefPackBuild` are in `refpack_nodes.py`.
  - **Scenes**: a card stays `source: "refmod"`, with `refmod.kind: "pack"` and `refmod.pack = {type, parts, on?}`; a scene's own choice is `segments[].scene_pack_parts {card id: [part ids]}`. `refmod_scene.py` and `refmod_labels.mjs` expand a pack card into one item per part (the face joins the card's item; others are `card id#part id`), label every picture, and number voice parts after the scene audio. `attach_refmod_labels` / `attachRefmodLabels` and `enforce_cast_labels` / `enforceCastLabels` are twins; `tests/refpack_scene_cases.json` checks both. Each part counts as one of the scene's 8 references.
  - **Prompting**: `minimax/reference_prompting.py` and `web/music_video_builder/reference_prompting.mjs` (twins, checked by `tests/reference_prompting_cases.json`) hold what each part role means (`ROLE_GUIDE`) and the blocks the prompt writer is given for a RefMod scene: wardrobe and objects, then RefPack parts, styles and the pack author's notes (`card.refmod.pack.notes`). Clothing, objects and styles are never in the cast. A RefMod writer is given subject labels only, plus the real labels of motion and voice.
  - **Studio** (`refpack_studio.mjs`, state in `refpack_studio_data.mjs`, picture trim in `ref_image_view.mjs`, saved RefMod chooser in `refpack_studio_picker.mjs`): laid out like RefMods Studio. `tests/refpack_studio_ui.mjs` drives it.
  - `token_report` (`refmod_scene.py`) / `tokenReport` (`refmod_labels.mjs`): scene token total (warns above 8,192 that the scene may not render or may crash, and never limits it) and the character balance (a character under half the strongest by tokens x strength tends to be duplicated). The panel status line and the render log use it.
  - `syncRefmodCards` (`web/music_video_builder/refmod_card.mjs`): a card copies `kind`, `tokens` and `frames` from its RefMod when the RefMod is picked, so a RefMod saved again under the same name leaves them stale. The card's picker calls it whenever it reads `/vrgdg/refmod/library`, and the RefMod scene status (`syncRefmodCardsWithLibrary` in `minimax_references.mjs`) calls it once per library read for the subject, location and extra cards, then redraws the status and autosaves. `strength` and other fields are kept, and a card whose RefMod is not in the library is left alone so its "not found" message still shows. Tested in `tests/refmod_card.mjs` and `tests/scene_reference_cap.cjs`.
  - Storyboard: `_refmod_card_fields` (`storyboard/scene_helpers.py`) and `refmodCardFields` keep RefMod fields on storyboard cards; `gpt_payload.mjs` adds `refmod_label` per subject and a `refmod_pipeline` block when the Builder opens the storyboard with `refmodPipeline`.
- **Rules**: one mode (reference_to_video), single or 2 pass only, no scene images. Settings normalisation keeps those rules in both `minimax_h3.mjs` and `minimax/settings_payload.py`.

#### [minimax/latent_continuation.py](minimax/latent_continuation.py)
- **Purpose**: Native latent-space continuation between adjacent scenes.
- **Nodes Registered**:
  - `VRGDG_MiniMaxH3SaveLatent`: "VRGDG H3 Save Latent"
  - `VRGDG_MiniMaxH3LoadLatent`: "VRGDG H3 Load Latent"
  - `VRGDG_MiniMaxH3ApplyLatentGuide`: "VRGDG H3 Apply Latent Continuation Guide"
  - `VRGDG_MiniMaxH3LoadExactFrame`: "VRGDG H3 Load Exact Last Frame"
  - `VRGDG_MiniMaxH3ApplyMaskedContinuation`: "VRGDG H3 Apply Masked Continuation"
- **Latent Continuation Masked** (`continuity_mode` = `latent_continuation_masked`): Single pass, 2 Pass and 2 Pass Advanced. `Load Latent` (`masked_av`) slices a phase-aligned window from `plan_masked_context` (39/90/141/192 frames, starts on a 5-token boundary, ends before the predecessor's padding). `Apply Masked Continuation` copies it into the head of the sampler's input latent and zeroes the denoise mask there (needs ComfyUI PR 15375, v0.34.0+). Nothing is added to the conditioning. With Audio Drive the song audio stays locked and only the video head is protected, with built-in audio the predecessor's audio ticks are copied too. The head is trimmed through the timing plan's warm-up (`_patch_minimax_h3_latent_continuation_masked` in `runner/minimax_patches.py`). In 2 Pass the learned upscale resets the video mask on purpose, so the same window is applied again to the second sampler (the predecessor is saved at the pass 2 size, so that head is exact). In 2 Pass Advanced the second pass runs inside MMH3 Ultimate Upscale, which builds its own masks, so only pass 1 is protected. Any other sampler layout raises a clear error.

#### [minimax/tile_plan.py](minimax/tile_plan.py) and [minimax/resolution.py](minimax/resolution.py)
- **Purpose**: Pure helpers (no ComfyUI or torch imports). `resolution.py` is the one output resolution shared by single pass, 2 Pass and 2 Pass Advanced (`resolution_preset` + `megapixels`, plus the migration of older saves); its JS twins are `miniMaxH3FrameSize` and `miniMaxH3PresetMegapixels` in `minimax_h3.mjs`. `tile_plan.py` plans 2 Pass Advanced tiling from the Pass 2 size and the VRAM preset and holds the fixed (hidden) MMH3 settings; `_build_minimax_h3_advanced_2pass_api_prompt` adds `VRGDG_MiniMaxH3SpatialTilePlan` to the graph so the plan is made from the real size at run time. Keep the JS and Python copies in step (`tests/test_minimax_tile_plan.py`, `tests/test_minimax_resolution.py`, `tests/minimax_pass_settings.cjs`).

#### [minimax/latent_upscaler.py](minimax/latent_upscaler.py)
- **Purpose**: Learned latent upscaling nodes operating directly on MiniMax latent tensors. ComfyUI 0.44.0 and newer has this upscaler built in, so the loader uses ComfyUI's `LatentUpscaleModelLoader` and the apply node uses `MiniMaxH3LatentUpscaleWithModel` (ComfyUI then chooses device and precision). Older ComfyUI loads the backend of the Comfyui_Minimax_h3_latent_Upscaler pack from its folder, as before (`_load_model`). The loader's output tells which one it is (`"native": True`), so the workflows and `minimax/chunked_pass2.py` are the same on both.
- **Nodes Registered**:
  - `VRGDG_MiniMaxH3LatentUpscaleModelLoader`: "Load MiniMax H3 Learned Latent Upscaler"
  - `VRGDG_MiniMaxH3UltimateUpscaleParams`: "MiniMax H3 Ultimate Upscale Params (VRGDG)"
  - `VRGDG_MiniMaxH3SpatialTilePlan`: "MiniMax H3 Spatial Tile Plan (VRGDG)" — derives grid, overlaps, fades, minimum tile and temporal chunk settings from the Pass 2 size and a VRAM preset (8-24 GB).
  - `VRGDG_MiniMaxH3LearnedLatentUpscale`: "MiniMax H3 Learned Latent Upscale"
  - `VRGDG_MiniMaxH3ReplaceUpscaledVideoLatent`: "MiniMax H3 Replace with Upscaled Video Latent"

#### Chunked 2 Pass second pass ([minimax/chunk_plan.py](minimax/chunk_plan.py), [minimax/chunked_pass2.py](minimax/chunked_pass2.py), [runner/minimax_chunked_pass2.py](runner/minimax_chunked_pass2.py))
- **Purpose**: The normal 2 Pass upscales the whole first-pass clip and refines it in one sampler call, so a long scene needs second-pass memory for every frame. With `pass2_chunking` = `auto` (settings, 2 Pass only) a render longer than `pass2_chunking_min_seconds` (default 8 s of rendered clip, which includes continuation warm-up and H3's 17k+5 frame padding) refines pass 2 in overlapping windows. A shorter clip keeps the single whole-clip pass. `off` always keeps it.
- **Files**:
  - `minimax/chunk_plan.py`: pure helpers. The window plan (starts on 5-token groups, `5k+2` tokens, 3 s windows, 1.6 s overlap, locked overlap, 0.7 s tail trim, per-window upscale: the values the Heat A/B test used), the token budget and `chunking_decision`.
  - `minimax/chunked_pass2.py`: node `VRGDG_MiniMaxH3ChunkedPass2` ("VRGDG H3 Chunked Pass 2"). The normal learned upscale and `SamplerCustomAdvanced` one window at a time, the refined latent assembled on the CPU, first-pass audio kept exactly. An optional `head_latent` (+ `head_vae`) is the masked-continuation predecessor: it becomes the locked first tokens of the refined clip (resized through pictures by the Builder's own Apply Masked Continuation node when its size differs).
  - `runner/minimax_chunked_pass2.py`: `apply_chunked_pass2`, called at the end of `_build_minimax_h3_2pass_api_prompt` (after every other patch and RefMod) when the payload says `pass2_chunking: "auto"`. It finds the second pass by node class (separate, learned upscale, replace, optional masked-continuation apply, sampler, guider, noise), puts the chunk node in its place and sends the first-pass latent, model, sampler, sigmas, scale and seed through unchanged. Only Reference to Video and RefMod conditioning are chunked. Any other graph, such as Image to Video, stays whole and the summary (`chunked_pass2` in the build result) says why. The scene render job result carries the same summary (`enabled`, `windows`, `rendered_seconds`, `reason`), so an agent can confirm what happened. 2 Pass Advanced forces it off.
  - The windows restart their clock at 0, so the second pass reads the same prompt with lyric cues, dialogue text and shot start times removed (`strip_prompt_timing`). A multi-shot scene keeps all its `[Shot n]` paragraphs in that prompt.
- **Tests**: `tests/test_minimax_chunked_pass2.py` (plan, 8 s rule, prompt rewrite, settings, compiled graph) and `tests/test_minimax_chunked_pass2_runtime.py`, which runs `tests/chunked_pass2_runtime_checks.py` under ComfyUI's Python with the sampler stubbed. A GPU render is still needed to judge seams and real VRAM.

---

### Post-Processing & Enhancement (`post_process/`)

#### [post_process/face_fix.py](post_process/face_fix.py)
- **Purpose**: High-precision video face repair backend. Tracks faces across video frames, extracts guided anchor crops, processes crops through enhancement models, and composites repaired faces back into the source video with feathered edge masks.
- **Key Functions**:
  - `register_face_fix_routes(server_instance)`: Registers endpoints `/vrgdg/face_fix/detect_anchors`, `/vrgdg/face_fix/accept_ltx_frames`, and `/vrgdg/face_fix/finalize`.

#### [post_process/luts.py](post_process/luts.py)
- **Purpose**: 3D LUT (.cube) parsing and PyTorch tensor application with strength blending.

#### [post_process/lut_video_tools.py](post_process/lut_video_tools.py)
- **Purpose**: Video grading and preview routes.
- **Key Functions**:
  - `register_lut_routes(server_instance)`: Registers endpoints for LUT discovery (`/vrgdg/music_builder/luts`), LUT image/video application (`apply_image`, `apply_video`), procedural film grain generation, and color adjustments (brightness, contrast, saturation).

---

### Storyboard Subsystem (`storyboard/`)

The `storyboard` package provides script breakdown, shot planning, and narrative structure tools.

#### [storyboard/nodes.py](storyboard/nodes.py)
- **Purpose**: Storyboard canvas UI node and HTTP route registration.
- **Node Registered**:
  - `VRGDG_StoryboardBuilderUI`: "VRGDG Storyboard Builder UI"
- **Key Routes**: `/vrgdg/storyboard/load`, `/vrgdg/storyboard/save`, `/vrgdg/storyboard/story_brief`, `/vrgdg/storyboard/story_arc`, `/vrgdg/storyboard/scene_story_beat`, `/vrgdg/storyboard/export_prompts`.

#### [storyboard/story_layer.py](storyboard/story_layer.py)
- **Purpose**: Narrative arc management. Breaks stories into Three-Act structures, defines emotional intensity curves, and maps plot points to visual beats.

#### [storyboard/timeline_notes.py](storyboard/timeline_notes.py)
- **Purpose**: Preserves user Timeline Notes and their timestamps, and maps range or point notes to overlapping scene cards for Story Arc planning. The UI supplies current `timeline_markers`; the Agent API uses the project's saved markers. Story Arc format retries and detailed scene entries keep this timing context.

#### [storyboard/scene_prompts.py](storyboard/scene_prompts.py)
- **Purpose**: Translates high-level storyboard cards into specific visual prompt strings for image generation and video rendering.

#### [storyboard/dialogue_scenes.py](storyboard/dialogue_scenes.py)
- **Purpose**: Parses scripts and song lyrics to identify character dialogue, attribute speakers, and time scene transitions.

#### [storyboard/persistence.py](storyboard/persistence.py)
- **Purpose**: Serialization of storyboard cards, beats, and shot configurations to `storyboard.json` using atomic writes.
- Every save counts a `revision` in `storyboard.json`. A save that sends `expected_revision` is refused with `StoryboardConflictError` (HTTP 409, `conflict: true`) when the file changed after that window loaded it. The Storyboard UI saves through `saveStoryboardFile()` (`web/storyboard_builder/api.mjs`), which sends its revision and asks before replacing newer Agent API / MCP edits. The save and export routes take `_BUILDER_SAVE_LOCK`, like Agent API card edits.

#### [storyboard/scene_card_fields.py](storyboard/scene_card_fields.py)
- **Purpose**: Every editable scene-card field and where it is saved: the timeline segment key(s) and the Storyboard card key. Python twin of the Storyboard Save mapping in `applyStoryboardPrompts` (`storyboard_bridge.mjs`). Director Notes are `timeline_note` on both, Video Notes are `i2v_notes` (and `video_notes`) on the segment and `motion_summary` on the card, Planning Notes are `notes`, lyrics are `lyric_text` / `lyrics`. `prompt_summary`, `trigger_phrase` and `trigger_position` live only on the card. Values are kept as sent, so `""`, `false`, `0` and `[]` clear or disable a field.

#### [storyboard/session_sync.py](storyboard/session_sync.py)
- **Purpose**: `scene_cards()` is the Python twin of `storyboardScenePayload` (`scene_output.mjs`): complete cards built from the session. `merge_storyboard()` is the twin of the Storyboard's `loadExisting` merge: linked cards take timeline-owned fields from the session, Storyboard-only cards and fields stay, cards deleted in the Storyboard (`source_scene_ids`) stay deleted, and the Storyboard's own settings are kept. `scene_card_context()` is the twin of `storyboardSceneCardContext`.

#### [storyboard/scene_helpers.py](storyboard/scene_helpers.py)
- **Purpose**: Math and timing utilities for calculating scene lengths, frame offsets, and shot classifications.

#### Story Mode (`video_type: "story"`)
Design and stages: [new_builder.md](new_builder.md). A story is a book of chapters (one general setting each, e.g. Home), split into acts (one event, a run of scenes), and every scene stands at one spot inside the setting (Home - Kitchen). Lyrics set timing, mood and emotion only; they are never sent to the location steps.
- **Data** (inside `builder_story_layer`, never a new top-level key): `story_flow_version` (2), `story_book`, `story_book_text`, `story_settings`, `story_acts`, `story_scene_plan`, `story_spot_min_scenes`, `story_cast_ids` (cards the story is about; empty means every card), `story_allow_new_cast` (false keeps the story to that cast; `story_book.story_cast` filters the cast every step sees), `story_video_style` (`music_video` / `spoken` / `story_only`; the book follows `story_book.song_map` and the plan keeps each scene's performance to the style). `storyboard/story_mode.py` normalizes them (twin `web/music_video_builder/story_mode_data.mjs`, cases `tests/story_mode_cases.json`); `_normalize_story_layer`, `normalizeBuilderStoryLayer` and the Storyboard's `normalizeStoryLayer` keep them only when present. Location cards built from the story carry `story_setting_id` and `story_act_ids`.
- **Steps** (`storyboard/story_book.py`, `story_plan.py`, `story_locations.py`, prompts in `llm/prompts/story_mode.py`): `book`, `split` (pasted story, every word kept), `convert` (an older story arc), `chapter`, `cast`, `acts`, `plan`, `locations`. UI route `POST /vrgdg/storyboard/story_mode/{action}`; Agent API `POST /projects/{pid}/story/{step}` (`agent_api/orchestrator/story_mode_orchestrator.py`). Each returns the story layer fields to save. Code repairs every LLM reply (`storyboard/story_acts.py`, JS twin `story_acts_data.mjs`): acts cover the timeline in order, timed notes stay in one act, spots keep `story_spot_min_scenes`, user notes win.
- **Performance**: `normalizeVideoType` returns `singing` for Story Mode, so render, audio and prompt code treat it as Singing; `normalizeProjectVideoType` keeps `story` where the project type is saved. In Story Mode a scene's `performance_mode` (singing or speaking) is honoured by `scenePerformanceForSegment` (`prompt_text.mjs`) and the Python twins; the plan writes it with `lyric_no_lip_sync` for story-only and instrumental scenes.
- **UI**: `web/music_video_builder/story_builder.mjs` (tabs Song, Cast, Story, Acts, Scenes, Places, Beats & Prompts; progress rules in `story_builder_data.mjs`). The toolbar's Storyboard button opens it in Story Mode. Cast and Places host the Reference Builder through `openFluxReferenceBuilderModal({ host })`. A scene's location is `flux_reference_builder.scene_map`; the Scenes tab's Spot is a list of the location cards whose pick writes that map and the plan's `spot` (the card name without its `Setting - ` prefix), and leaving a hosted Reference Builder makes the plan spots follow the map (`planSpotsFromMapping`). Planning maps scenes to any existing location card, keeping each card's `story_setting_id`. Timeline scenes show a chapter stripe; the wizard's References and Story steps open the Story Builder.

---

### Prompt Creator Subsystem (`prompt_creator/`)

#### [prompt_creator/nodes.py](prompt_creator/nodes.py)
- **Purpose**: Registers backend HTTP API routes for the interactive Prompt Creator tool (`/vrgdg/music_prompt_creator/*`): concept creation, motion notes extraction, segment repair, draft saving/loading, and Whisper prompt generation.

---

### General Custom Nodes (`general/`)

The `general` package contains modular canvas nodes that can be placed in any standard ComfyUI workflow.

#### [general/lyrics.py](general/lyrics.py)
- **Purpose**: Lyric transcription, alignment, and SRT segment processing.
- **Nodes Registered**:
  - `VRGDG_PromptTemplateBuilder`: Assembles multi-token prompt templates with variable replacement.
  - `VRGDG_ManualLyricsExtractor_SRT`: Extracts text and timing from standard SRT subtitle files.
  - `VRGDG_ManualLyricsExtractor_SRT_Advanced`: Advanced SRT extraction with character identification.
  - `VRGDG_TimestampedLyricsExtractor`: Generates word-level timestamped SRT subtitles directly from audio using `stable-ts` / Whisper.

#### [general/video.py](general/video.py)
- **Purpose**: Video analysis, beat-aligned scene sizing, image sequence management.
- **Nodes Registered**:
  - `VRGDG_BuildVideoOutputPath_General_SRT`: Generates deterministic, formatted output file paths.
  - `BeatImpactAnalysisNode`: Analyzes audio transients to detect cut opportunities.
  - `BeatSceneDurationNode`: Quantizes scene durations to musical bars and beats.
  - `IndexedImageFromFolder_ForRemakeMode`: Sequentially iterates image directories by index.
  - `VRGDG_LatestSRTAutoLoader`: Automatically finds and loads the newest SRT file in a directory.
  - `VRGDG_LoadAudioSplit_SRTOnly`: Extracts audio matching an SRT segment's time bounds.
  - `VRGDG_TrimImageBatch_SRTOnly`: Trims image batches to match target video frame counts.

#### [general/audio.py](general/audio.py)
- **Purpose**: Audio manipulation and stem separation nodes.
- **Nodes Registered**:
  - `VRGDG_AudioCrop`: Crops audio tensors by start and end timestamps.
  - `VRGDG_GetStems`: Performs 4-stem separation (vocals, drums, bass, other) using `demucs`.

#### [general/utility.py](general/utility.py)
- **Purpose**: Swiss-army utility nodes for types, strings, LoRAs, and prompt JSONs.
- **Nodes Registered**:
  - `VRGDG_ShowText`, `VRGDG_ShowAny`, `VRGDG_TextBox`: UI display and multiline text input.
  - `VRGDG_IntToFloat`: Type casting node.
  - `VRGDG_OptionalMultiLoraModelOnly`, `VRGDG_OptionalMultiLoraTwoPassStrengths`, `VRGDG_LoraFromPathModelOnly`: Dynamic multi-LoRA loading with strength control.
  - `VRGDG_MultiStringConcat`: Concatenates up to 10 strings with configurable delimiters.
  - `VRGDG_LyricSegmentJsonFixer`, `VRGDG_LyricSegmentTextCleaner`: Text sanitization and JSON repair.
  - `VRGDG_PromptMapJsonFixer`, `VRGDG_PromptJsonSubjectPrepender`: Injects subjects into prompt maps.
  - `VRGDG_LyricSegmentDurationMerger`: Merges short segments into coherent scenes.
  - `VRGDG_MultiReferenceConditioningFromPaths`, `VRGDG_ImageBatchMultiFromPaths`: Loads batches of reference images from paths for model conditioning.

#### [general/ltx_msr_reference.py](general/ltx_msr_reference.py)
- **Purpose**: Multi-Scale Reference (MSR) conditioning builder for LTX-Video.
- **Nodes Registered**:
  - `VRGDG_LTXMSRReferenceBuilder`: "VRGDG LTX MSR Reference Builder"
  - `VRGDG_LTX25MSRReferenceLoader`: "VRGDG LTX 2.5 MSR Reference Loader"

---

### Browser AI Automation (`browser/` & `flow_automation/`)

#### [browser/nodes.py](browser/nodes.py)
- **Purpose**: Browser automation nodes bridging external web-based image generators (Flow, Meta AI, ChatGPT) directly into ComfyUI workflows.
- **Nodes Registered**:
  - `VRGDG_FlowBrowserImageEdit`: "VRGDG Flow Browser Image Edit"
  - `VRGDG_FlowBrowserSetup`: "VRGDG Flow Browser Setup"
  - `VRGDG_ChatGPTImagesBrowser`: "VRGDG ChatGPT Images Browser"
  - `VRGDG_MetaAIBrowserImage`: "VRGDG Meta AI Browser Image"
- **Routes Registered**: `/vrgdg/browser_image/status`, `setup`, `open_login`, `manual_open`, `manual_upload`, `manual_submit`, `manual_finish`, `manual_wait_download`, `manual_import_latest`.

#### `flow_automation/`
- **Purpose**: Standalone Node.js automation scripts utilizing Puppeteer / Playwright to control external browser sessions:
  - `flow-poc.mjs`: Automation script for Flow.
  - `chatgpt-images-poc.mjs`: Automation script for ChatGPT DALL-E/image generator.
  - `meta-ai-poc.mjs`: Automation script for Meta AI generation.
  - `manual-bridge.mjs`: WebSocket bridge facilitating user login and manual image downloads.

---

### Frontend Web Applications (`web/`)

ComfyUI automatically loads all extensions placed in [web/](web) because `WEB_DIRECTORY = "./web"` is declared in [__init__.py](__init__.py).

#### Standalone Extension Scripts
- [web/VRGDG_MusicVideoBuilderUI.js](web/VRGDG_MusicVideoBuilderUI.js): Entry point registering the Video Builder modal dialog on the ComfyUI canvas node.
- [web/VRGDG_StoryboardBuilderUI.js](web/VRGDG_StoryboardBuilderUI.js): Entry point registering the Storyboard Builder modal dialog.
- [web/VRGDG_ResourceMonitor.js](web/VRGDG_ResourceMonitor.js): Canvas and top-bar widget rendering live host RAM and NVIDIA VRAM gauges.
- [web/VRGDG_UIThemes.js](web/VRGDG_UIThemes.js): Theme engine supporting dark, cinematic, and modern styling tokens across VRGDG UI dialogs.
- [web/VRGDG_FaceFixUI.js](web/VRGDG_FaceFixUI.js): Interactive face-repair preview and anchor selection interface.
- [web/VRGDG_RenderETA.js](web/VRGDG_RenderETA.js): Calculates and displays remaining render time based on historical frame rendering rates.

#### Video Builder Application Modules (`web/music_video_builder/`)
A modular 79-file ESM (`.mjs`) application structure:
- **Core Orchestration**: `builder.mjs` (main coordinator), `session.mjs` (session state), `history.mjs` (undo/redo).
  - For the Singing (music video) project video type, `toolbar.mjs` orders the first five workflow buttons as Wizard, Auto Build, Ref Builder, Line Mapping, Story Builder. Speaking, No lip sync and Story Mode retain their original toolbar order. `syncVideoTypeControl` invokes the toolbar's `syncWorkflowActionOrder` callback for live type changes, saved project loads and Wizard configuration; it reuses the same button elements and handlers without adding saved settings or API/MCP fields.
- **Timeline & Playback**: `timeline_view.mjs`, `timeline_state.mjs`, `timeline_actions.mjs`, `timeline_events.mjs`, `timeline_edit.mjs`, `beat_calibration.mjs`.
  - The timeline exposes one Scenes Locked/Unlocked button. The redundant Freeze SRT timing checkbox is removed. The scene button retains the browser-local drag/resize lock; unlocking also clears and saves any project `timing_frozen` flag from SRT import, older sessions or the API. Its appearance follows both flags on every timeline render, so loaded/undone timing freezes remain visible and releasable. Existing API timing guards and saved keys are unchanged.
- **Inspector & Settings**: `inspector.mjs`, `inspector_events.mjs`, `video_settings_panel.mjs`, `model_settings.mjs`, `model_pickers.mjs`.
- **Media & References**: `media_import.mjs`, `image_panels.mjs`, `reference_builder.mjs`, `reference_data.mjs`, `reference_subjects.mjs`, `reference_locations.mjs`, `reference_scene_mapping.mjs`.
  - MiniMax has one optional LoRA stack for single-pass LoRAs, including Turbo files; the separate legacy Turbo checkbox, picker, strength field and acceleration section are retired. `editableMiniMaxH3Settings` in `minimax_panel.mjs` adapts saved single-pass Turbo configurations to that ordinary stack, preserving the file, strength and effective steps/cache settings. Ignored legacy Turbo flags in multi-pass are cleared without activating a LoRA. Sampler, scheduler and normal-LoRA controls stay editable. Backend legacy payload compatibility and the dedicated two/advanced-pass LoRA selectors remain intact. Verify with `tests/minimax_pass_settings.cjs` and `tests/test_builder_minimax_turbo.py`.
  - Image and Video model tabs show render-model settings only. Configure prompt-writing models through `gemma_runner.mjs` (LLM Runner), including Gemma Local's shared vision mmproj and Qwen Local's model/mmproj. The legacy select objects remain internal payload adapters: `syncBuilderLlmModelSelectsFromRunner` in `inspector.mjs` synchronizes local model and projector values without presenting duplicate LLM sections or changing saved setting shapes.
  - The Image model chooser in `image_panels.mjs` is a single native dropdown for ZImage, Flux Klein, Nano B, Ernie, Krea 2, Browser AI, Enhance and + Custom. It delegates to the existing mode/import button handlers, retaining history, persistence and panel behavior. `imageModelSelect` is passed through `builder.mjs` to `createImagePanels`; `syncFluxKleinPanel` updates its value when modes, projects or undo state change. + Custom invokes image import and restores the current model selection; no new saved setting is introduced.
- **Prompting & LLM**: `prompt_editing.mjs`, `prompt_creator.mjs`, `builder_agent.mjs`, `llm_runner.mjs`, `gemma_runner.mjs`.
  - **Text that names the LLM**: write it with "Gemma" and let the runner rename it. `llmText(text)` (`controls.mjs`) returns the text for the selected LLM Runner (LM Studio, LLM API, Qwen Local, Custom Server), `bindLlmText(element, "textContent" | "title" | "placeholder", text)` sets it on an element and keeps it right when the runner changes (`updatePromptRunnerButtonLabels()` refreshes the bound elements), and `toast()` and `makeButton()` already use them. Gemma Local keeps the wording as written, a model name such as "Gemma 4" and the built-in-only "Gemma4" drafts are not renamed, and text about the Gemma Local settings themselves (model pickers, the runner panel, Prompt Creator, which has its own runner) is written without the helpers. `createLlmRunner` registers the transform. Test: `tests/llm_text.cjs`. Test harnesses that load single functions of `controls.mjs` need stubs for `bindLlmText` / `llmText`.
  - **Reference card prompts**: `POST /vrgdg/music_builder/reference_image_prompt` (the old path `flux_reference_zimage_prompt` is kept as an alias) writes the prompt of a subject or location card for every image engine.
  - `llm_setup.mjs` gates Builder LLM requests with missing keys/models before the POST or its timeout starts. `builder.mjs` registers the current Runner settings and disposes the gate when the Builder closes. The existing LLM Runner opens above the calling tool; Save & Continue validates/saves the selection and resumes the original request with fresh runner fields while retaining its prompt/image/scene inputs. Cancel/Escape leaves the calling tool open and sends no generation request. Concurrent requests share one setup dialog. `gemma_runner.mjs` restores focus and its borrowed mmproj control on exit. Runner tests bypass the gate to avoid recursive setup. This is frontend-only: no API/MCP routes or saved keys change, and no LM Studio model is loaded/switched automatically.
- **Rendering & Output**: `batch_render.mjs`, `scene_render_prep.mjs`, `video_render.mjs`, `render_log.mjs`, `post_process.mjs`.
- **Overlays**: `overlay_layers.mjs` (data and normalizers), `overlay_lane.mjs` (timeline lane, drag/trim/split, Delete key), `overlay_inspector.mjs`, `overlay_library_panel.mjs`, `overlay_preview.mjs` (live preview in the player), `overlay_render.mjs` (the pass after the stitch). Grain, vignette, text, lyric captions, a LUT and full-frame clips such as dust and light leaks, laid over the finished video in one ffmpeg pass. Session keys `overlay_layers` and `overlay_layer_track` (not `overlay_track` or `overlay_segments`, which are the Overlay Track of scenes). The front end is dormant until `GET /vrgdg/music_builder/overlay_layers/capabilities` answers: the H3 Studio app serves the overlay routes, this pack has no overlay render route yet, so here the Post Process tab keeps its LUTS, Film Grain and FX tabs. `fx_clips` and `fx_track` (the first builds' names) are still read and saved under the new keys. A text clip's `font` is a name of the list that `GET .../overlay_layers/fonts` returns (entries carry `bundled` and `system`: the app lists the fonts installed on the computer too), and the panel's "Font for text and captions" choice (`overlayChosenFont`) is sent as `font` to `.../overlay_layers/lyric_captions` and set on a new text clip. "Import folder" opens a screen (`overlay_pack_import.mjs`) that lists what the folder holds as tiles, four across with only the name under the picture, and imports only what the person chooses: the app answers `POST .../overlay_library/packs/scan` (a folder of effect packs gives the Overlay packs it can use, any other folder its videos, and what was imported before is left out) and `POST .../packs/import` with the chosen ids, `GET .../packs/image` serves a pack's picture, and `GET .../packs/preview` a small playable clip (the pack's clip joined with its matte, laid over a backdrop with the blend the import would use) that a tile plays while the pointer rests on it. Tests: `tests/overlay_*.cjs`, with the case files `tests/overlay_layer_cases.json` and `tests/overlay_render_cases.json` that the app's Rust twin runs too.
- **Transitions**: `transition_model.mjs` (the rules: which frames a block replaces, how far it moves and stretches, the stitch payload), `transition_lane.mjs` (timeline lane under the overlay lane, drag/stretch, double click, menu, Delete key), `transition_panel.mjs` (the Post Process Transitions tab and the selected block's settings), `transition_picker.mjs` (add/change dialog with a WebGL preview), `transition_preview.mjs` (live preview in the player), `transition_gl.mjs`, `transition_frames.mjs`, `transition_library.mjs` (capability and catalog), `transition_actions.mjs`, `transition_dom.mjs`. A transition is a block of the timeline like an overlay, `{id, transition, start, seconds, params}`: on a cut it draws one scene into the next, inside a scene it is an effect on that scene's footage. It replaces the same number of frames, so the video keeps the timeline's length and the song stays in step. Session key `scene_transitions` (an older `{after_scene, align}` entry is read as the block it stood for). The front end is dormant until `GET /vrgdg/music_builder/transitions/capabilities` answers: the H3 Studio app serves the catalog (143 transitions, each with its GLSL ES 3.00 source) and draws them in the final video with wgpu, this pack has no transition render route yet, so here the lane, the tab and the preview stay out of sight and the key is kept as the project saved it. Tests: `tests/transition_actions.cjs` (a build that cannot draw them leaves `scene_transitions` untouched) and `tests/transition_model.cjs` with the case file `tests/transition_window_cases.json` (`node scripts/export_transition_window_cases.mjs`, `--check` verifies it) that the app's Rust planner runs too.
- **Effects and Filters**: `look_model.mjs` (the rules: which frames a block covers, how far it moves and stretches, the stitch payload), `look_lane.mjs` (the filter lane and the effect lane under the transition lane, drag/stretch, double click, menu, Delete key), `look_panel.mjs` (the Post Process Effects and Filters tabs and the selected block's strength and settings), `look_picker.mjs` (add/change dialog: a grid of the looks drawn on the scene's frame, by category, with a live preview), `look_preview.mjs` (live preview in the player, drawn over the transition and under the overlays), `look_gl.mjs` (WebGL 2 chain of single-input passes), `look_library.mjs` (capabilities and catalogs), `look_actions.mjs`. Every module takes the kind (`filter` or `effect`, `LOOK_KINDS`) so one set of code serves both lanes. A look is a block of the timeline like an overlay, `{id, look, start, seconds, intensity, params}`: it changes the picture where it lies and never the number of frames, so the song stays in step. Blocks may overlap (they stack in rows), and on a frame every filter that covers it is applied first, then every effect, each in the order of the timeline, after the transitions and before the overlays. Session keys `video_filters` and `video_effects` (both are in `agent_api/session_keys.py` and `session.mjs`). The front end is dormant until `GET /vrgdg/music_builder/filters/capabilities` or `.../effects/capabilities` answers: the H3 Studio app serves the catalogs (126 filters, 78 effects, each with its GLSL ES 3.00 source) and draws them in the final video with wgpu, this pack has no render route for them yet, so here the lanes, the tabs and the preview stay out of sight and the keys are kept as the project saved them. Tests: `tests/look_actions.cjs` (a build that cannot draw them leaves `video_effects` and `video_filters` untouched) and `tests/look_model.cjs` with the case file `tests/look_frame_cases.json` (`node scripts/export_look_frame_cases.mjs`, `--check` verifies it) that the app's Rust planner runs too.
- **MiniMax H3 Panel**: `minimax_panel.mjs`, `minimax_panel_layout.mjs`, `minimax_panel_events.mjs`, `minimax_prompt.mjs`, `minimax_references.mjs`, `minimax_h3.mjs`.
  - The Standard pipeline's Video mode dropdown uses the existing five `MINIMAX_H3_MODE_OPTIONS` and saved `video_mode` values. Mode changes preserve the existing project/locked-scene scope, undo, autosave, start-frame cleanup and pass defaults (Image + Reference selects 2 Pass; other modes start at Single pass). Panel synchronization restores the selected value from effective settings after loading, undo or profile changes. RefMod hides the dropdown and retains its existing pipeline/pass controls. This is a presentation change with no new session keys, API routes or MCP tools.
- **Wizard**: `web/VRGDG_Wizard.js`, `wizard_bridge.mjs`, `wizard_models_layout.mjs`. The single Wizard toolbar button opens the current guided workflow; the legacy Wizard frontend, adapter and draft-only routes have been removed. Existing `wizard_beta_draft` session data remains supported. Shared lyric cleanup lives in `lyric_transcription.mjs`; Story Builder prompt helpers remain in `wizard_bridge.mjs`. `auto_build.mjs` is the separate Auto Build workflow.

#### Storyboard Builder Application Modules (`web/storyboard_builder/`)
A modular 22-file ESM (`.mjs`) application structure:
- `storyboard.mjs`: Main application entry and coordinator.
- `story_layer.mjs` & `story_layer_layout.mjs`: Narrative structure and act editor.
- `scene_editor.mjs` & `scene_table.mjs`: Scene card grid and table views.
- `shot_presets.mjs` & `video_style.mjs`: Cinematic shot presets and visual style definitions.
  - Timed vocal cues are normalized in place by `miniMaxH3MergeTimedCue` / `minimax.shot_prompt.merge_timed_cue`, retaining the LLM's acting prose and cue delivery while correcting authoritative words, actor and timing. Supplied-audio mouth cleanup must keep surrounding actors/actions grammatical. Keep these JS/Python twins aligned with `tests/minimax_cue_sentence_cases.json` and `test_minimax_performance_craft.py`.
  - Fresh Create Prompt requests exclude saved image/video output drafts from scene context (`freshPromptSceneContext` in `scenes.mjs`, Python twin `fresh_prompt_scene_context` in `storyboard/session_sync.py`). Storyboard payloads omit prior target outputs; backend scene-bundle filtering protects requests from older tabs. Persistence and manual direction stay intact. Enhancement and explicit conversion retain their requested source prompt. Verify with `tests/fresh_prompt_context.cjs`, `test_storyboard_scene_card_context.py` and `test_agent_api_scene_card_llm_inputs.py`.
  - The three **Theatrical** presets (camera flow, performance style and facial performance) are documented in [Theatrical presets](docs/THEATRICAL_PRESETS.md). `scripts/export_theatrical_presets.mjs` exports their browser definitions to `storyboard/theatrical_presets.json`; Python expands the selected directions for API/MCP prompt jobs and lyric-free facial emotion. Keep the snapshot current with `--check`. The camera's stable saved key remains `pretty_little_malfunction`. Prompt Options filters tools and Find/Replace by engine/mode; it adds no route or setting.
  - `defaults_panel_layout.mjs` creates the existing Scene Defaults controls; `defaults_cards.mjs` groups those same elements into Visual Style, Camera & Editing, Performance, and Facial & Story cards. A container query switches the two-column layout to one column below 720px of available panel width. Each setting starts collapsed, and one local accordion tracks the open setting across all four cards. Descriptions and conditional custom controls stay inside their parent setting; the existing controls' display styles still govern Image Prep/Video Prep eligibility. Keep expansion state transient and retain the control references used by settings handlers and persistence. Verify with `node --test tests/scene_defaults_layout.cjs` and the storyboard persistence tests.
  - Scene Defaults uses `defaults_auto_apply.mjs` for immediate all-scene/selected-scene edits, a visible scope/result row and single-operation Undo. The old Fill Missing / Replace All / Apply to selected controls are removed; selecting Saved presets loads automatically. Camera flow/speed, cuts, performance, character speed and facial direction are materialized per scene, so verses/choruses can differ; they do not change live global defaults. Story arc detail remains project-wide. Other settings respect selected scope as well. `scene_defaults_state.mjs` and `storyboard/scene_defaults.py` share the scene-level field contract, stored as `scene_defaults` on timeline segments and Storyboard cards. Preserve it in normalization, disk persistence, session sync, card edits and both UI/API prompt generation. The existing PATCH scene endpoint accepts/validates it; no separate route/tool is introduced. Existing scene-card controls remain unchanged. See [Scene Defaults presets](docs/SCENE_DEFAULTS_PRESETS.md).
  - Auto camera flow presets live in `STORYBOARD_CAMERA_FLOW_PRESETS` in `shot_presets.mjs`, shared by Scene Defaults, the Wizard, and video prompt framing candidates. `medium_shots` ("Medium shots") mixes six upper-body shots, four complete head-and-shoulders close-ups, and two subject-filling full-body shots per 12-entry cycle. Its prompt guidance prohibits wide shots and extreme close-ups throughout camera moves, cuts, and ending compositions. Changing the flow now immediately updates the targeted scenes, retaining their original timeline indexes.

- `gpt_payload.mjs` & `prompt_generation.mjs`: Prepares structured generation payloads for external LLMs.

---

### Agent API Subsystem (`agent_api/`)

The `agent_api` package provides a headless, production-grade REST API served at `/vrgdg/api/v1` by ComfyUI. Designed for autonomous external AI agents, headless worker processes, and IDE extensions, it exposes full control over the AI Video Builder without requiring a browser session.

#### Architecture & Design Principles
- **Uniform Envelopes (D6)**:
  - Success responses return: `{"ok": True, "data": {...}, "revision": n}`.
  - Failure responses return structured error blocks: `{"ok": False, "error": {"code": "...", "message": "...", "details": {...}, "retryable": bool}}`.
- **Revision-Based Optimistic Concurrency (D4)**:
  - Every project save increments a monotonically increasing `revision` stored in `vrgdg_builder_session.json`.
  - Mutation endpoints support optimistic concurrency via the HTTP `If-Match: <revision>` header, rejecting stale edits with `409 Conflict` (`REVISION_CONFLICT`) to prevent silent overwrites.
- **Transactional Timeline Journal (Section 15.6)**:
  - All structural scene operations (split, merge, insert, delete, move, resize) employ `TimelineJournal`.
  - Disk renumbering of assets (`image_NNNN.png`, `video_NNNN.mp4`, etc.) is recorded before disk renames and rolled back automatically if an error occurs mid-transaction.
- **SQLite Job Manager (Section 5)**:
  - Long-running generation jobs run in background worker threads, tracked in `agent_jobs.db` located inside the project directory.
  - Supports live Server-Sent Events (SSE) streaming (`GET /vrgdg/api/v1/jobs/{id}/events`).
  - Interrupted jobs left behind across ComfyUI restarts are safely recovered into `interrupted` status on startup.

#### Endpoint reference (agents read this first)
- **[Api_Endpoints.md](Api_Endpoints.md)** lists every endpoint with its method, path, what it does, and whether it is a **job** (returns `202` and a `job_id`), takes `If-Match`, or reads query parameters and body keys. Read it before calling anything. It is generated, so it always matches `router.py`.
- **Base URL** is `http://127.0.0.1:8188/vrgdg/api/v1`. Every path in the reference is relative to it.
- **Jobs**: an endpoint marked job returns at once. Poll `GET /jobs/{id}` until `status` is `succeeded`, `failed`, `cancelled` or `interrupted`. Run one GPU job at a time.
- **LLM steps use the loaded model.** Story, reference, description and prompt steps run on the project's saved runner. For LM Studio that is the model already loaded, found with the read-only `GET /api/v0/models`. The API never loads, unloads or switches a model (`agent_api/llm_runtime.py`). `GET /llm/active` shows what would be used and `503 LLM_UNAVAILABLE` means nothing is loaded.
- **The workflow** from song to final video, in order: create the project, set the MiniMax H3 settings, attach audio, set lyrics, `timeline/from-lines`, add the character, `references/{kind}/{rid}/describe`, `references/locations/extract`, `references/assign-scenes`, `story/settings`, `story/arc`, `story/brief`, `story/beats`, `minimax-prompts`, `scenes/{sid}/video/render` per scene, `stitch`. [MUSIC_VIDEO_AGENT_PROMPT.md](MUSIC_VIDEO_AGENT_PROMPT.md) spells out each call and its arguments.
- **Keeping the reference current**: `scripts/export_api_endpoints.py` writes `Api_Endpoints.md` and `agent_api/endpoints.json` from the router and the `DESCRIPTIONS` map inside the script. It stops if a route has no description. `tests/test_api_endpoints_doc.py` fails when either file is stale. The MCP server builds its generated tools from `endpoints.json`.

#### Contract and parity with the Video Builder UI
- **OpenAPI contract (D12)**: `agent_api/openapi.json` is generated from `router.py` (parsed with `ast`, never imported) and `schemas.py` by `scripts/export_openapi.py`. Run it after changing a route, a schema, or an error code. `tests/test_agent_api_contract.py` fails when the file is stale, when registered routes and documented routes differ, or when envelopes and settings groups drift from the schemas.
- **MiniMax H3 settings**: the UI saves every option in `session["minimax_h3_settings"]`. `minimax/h3_settings_defaults.json` lists all of them and is generated from the UI by `node scripts/export_minimax_defaults.mjs`. `minimax/settings_payload.py` validates patches, applies scene overrides, and builds the same render payload as `video_render.mjs`. A test fails when the browser payload gains a key the Python builder does not send. Agents read the full list with `GET /settings/minimax-h3/schema` and change settings with `PATCH /projects/{pid}/settings` under the `minimax_h3` group.
- **Reference caps**: a project holds any number of subjects (typing a count adds at most 100 blank cards at a time, `MAX_BLANK_SUBJECTS_PER_ENTRY` in `reference_data.mjs`). A scene sends at most 8 Reference Builder images or RefMods (`MAX_SCENE_REFERENCES` in `minimax_references.mjs`, `minimax/scene_inputs.py` and `h3-core/src/scene.rs`, 8 loader slots in `runner/minimax_refmod.py`). H3 still takes nine images in all, so the scene start frame and the continuity frame share the ninth slot and never raise the 8. `reference_choices` reports `over_limit_by`, the mapped references the render leaves out.
- **Scene inputs**: `minimax/scene_inputs.py` resolves reference images (start frame, mapped subjects, extras, locations, ingredients), previous-scene continuity frames, reference videos and the last frame, like the browser. Reference scene maps live inside `session["flux_reference_builder"]`, where the UI reads them.
- **Session keys the API must match**: project audio is `audio_path` (use `agent_api.paths.session_audio_path`), settings groups map to the UI's keys (see `_SETTINGS_GROUP_SESSION_KEYS` in `mutations.py`), and `builder_save_revision` (UI counter) can run ahead of `revision` (server counter). `_persist_session` stays above both and raises `REVISION_CONFLICT` instead of reporting a discarded write as saved.
- **Files the API writes must look like the Builder's.** A rendered scene is finished the Builder's way: trim the raw render to the exact timeline length (label `minimax_exact`, marked as the audio video), then collect it as `rendered_scene_videos/video_NNNN-audio.mp4`. Record it on the segment with `agent_api/scene_video.apply_scene_video()`, which sets `video_path`, `video_thumbnail_path`, `video_history`, `video_thumbnail_history`, `video_status` and `video_cache_bust`. Setting only `video_path` leaves the timeline without a picture. Scene audio for MiniMax is cut at render time into `minimax_h3_scene_audio/`. The lyric lane shows when `show_timeline_lyric_notes` is true, which `timeline/from-lines` and `lyrics/align` set.
- **Scene views read what the session saved.** `agent_api/projects.py` reports each scene's `lyric_text`, `story_beat`, `minimax_h3_prompt`, image, rendered video, thumbnail and scene audio from the session's own paths, with the old fixed file names only as a fallback.
- **The Storyboard Builder reads its own copy.** It shows video prompts, story beats and the green or red status from `storyboard/storyboard.json`, not from the session. The story steps and `minimax-prompts` call `sync_storyboard_files()` (`storyboard_orchestrator.py`), which merges the session into the saved copy with `storyboard/session_sync.merge_storyboard()` (manual prompts, Storyboard-only cards and fields, deleted cards and Storyboard settings are kept) and runs the same save and export as "Save Storyboard" (`storyboard/persistence.py`): `storyboard.json` with each scene's `video_prompt` and `status`, plus `prompts/i2v_prompts.txt` and `video_prompts.json`. Segments also get `video_prompt_type: "rtv"`.
- **Scene-card edits (`PATCH /scenes/{id}`, MCP `scene_update`)** accept every field in `storyboard/scene_card_fields.py`, plus `subject_ids` and `location_id` (the Reference Builder scene maps), and save them with the Builder's keys on the segment and on the Storyboard card (`_write_storyboard_card` in `mutations.py`: only that card changes; without a saved Storyboard a file is created only for card-only fields; a card deleted in the Storyboard stays deleted). The card write is undone when the session save fails. `GET /scenes/{id}` returns the complete card as `scene_card`.
- **Timed Timeline Notes (`/timeline/notes`, MCP `timeline_notes_list` / `timeline_note_create` / `timeline_note_update` / `timeline_note_delete`)** edit the session's `timeline_markers` with `builder/timeline_markers.py`, the Python twin of `normalizeTimelineMarkers`: ids, labels, types and text are kept, `end: null` is a point note. Story Arc reads them through `storyboard/timeline_notes.py`. They are not a scene's Director Note (`timeline_note`).
- **Open windows follow API edits.** `_persist_session` calls `agent_api/project_events.notify_project_changed()`, which sends `vrgdg.project_changed` over ComfyUI's websocket with the saved revision and what changed (`scene_fields` with segment, card and reference keys per scene, `timeline_markers` with note ids, `storyboard`, or `project`; the H3 Studio app also names the transition, effect and filter lanes that changed in `lists` of a `scene_fields` change). `web/music_video_builder/external_changes.mjs` merges scene fields, reference maps and notes field by field against the last loaded or saved state, and each named lane list (`scene_transitions`, `video_effects`, `video_filters`) as a whole with no reload, so a render in the window cannot hold a lane back: local unsaved values win and are listed, then the window's save revision is synced. Every scene is also brought up to the server's copy field by field (so fields an API save did not announce, such as the video history of a render, arrive), and values the Builder fills in itself (empty defaults, a history derived from backups) are taken as saved while the user has not touched anything since the last save, so they never count as unsaved edits. Other changes reload the project, putting the user's unsaved scene fields back on it; while a text field is focused or a render runs in the window, or settings, cards or the scene list are unsaved, the reload waits and is retried every few seconds, and the server keeps refusing the window's older snapshot until then. The Builder forwards the merge to an open Storyboard (`web/storyboard_builder/external_changes.mjs`), which merges the same card fields and leaves a card whose editor is open alone.
- **LLM input parity.** API scene beats, image prompts, video prompts and MiniMax prompts carry the complete scene card (`agent_api/scene_card_context.py`, with the Storyboard's `_STORYBOARD_SCENE_CARD_CONTEXT_INSTRUCTIONS`), as the Storyboard sends it. Beats get `scene_card` and `director_note`; image prompts add the Director Note and the card before the still-image rule; video and MiniMax prompts add the card's motion, performance, audio and continuity directions (`build_shot_task` gained the Builder's "Motion/camera request", staging notes and "Storyboard Builder context" sections).
- **Lyrics are in the prompt, in a `<d>` tag.** A singing scene's shot says what is sung: `<Subject 1> (name) sings <d>[English] The exact words.</d> in sync with <Audio 1>`. The task text asks for it, and `minimax/shot_prompt.ensure_quoted_lyrics()` (Python) and `miniMaxH3EnsureQuotedLyricInShot` (`minimax_prompt.mjs`, used by the normal Builder) tag a quoted or plain copy or add the sentence, so it does not depend on the LLM. Lyric lines are shared across cuts in order. Tagged words are never dropped as negative wording.
- **MiniMax prompt format**: a saved reference-to-video prompt is the Builder's full format: `subject_definitions:` (each `<Subject N>` tied to its `<Picture N>`, plus `<Audio 1>` for input audio), `summary:`, `retention_analysis:`, then `detailed_description:` with the style line and the `[Shot N]` blocks, then `overall_soundscape:` and `non_diegetic_music:`. The render sends the saved text as it is, so the definitions must be in it. `minimax/shot_prompt.py` builds, parses and validates the shots and `reference_frame()` / `wrap_reference_prompt()` add the sections around them (picture numbers follow `scene_inputs.ordered_reference_items`, the order the images are sent). Both `minimax-prompts` and `prompts/minimax/assemble` use it, and the 7,000-character budget counts the added sections.
- **Built-in audio and 2 Pass**: `audio_mode: built_in_audio` works across MiniMax video modes with Single, 2 Pass, and 2 Pass Advanced wherever those passes are available. 2 Pass takes the audio-driven template and `runner/minimax_workflows._use_minimax_h3_native_audio()` rewires it by node class: the audio file and `VRGDG_MiniMaxH3AudioDrive` go away, pass 1 samples the conditioning node's own joint video/audio latent and its audio is decoded with `LTXVAudioVAEDecode`. The Builder and wizard allow built-in audio for every supported pass. Refinement and draft/finalize reuse the audio generated in pass 1; the legacy three-pass API path also preserves it. With built-in audio the warm-up frames are never cut short by a missing source file. Explicit API project/scene pass patches stamp the matching T2V/I2V pass-settings version through `apply_minimax_h3_settings_patch`, so selecting 2 Pass is not mistaken for an ignored legacy save. The MCP settings and render tools forward these same API calls. Native-audio API renders skip supplied-audio and speaking-clip mix preparation.
- **Latent Continuation Masked over the API**: `continuity_mode` accepts `latent_continuation_masked` (every spelling is saved as that value, an unknown mode is rejected by `validate_minimax_h3_patch`), `latent_context_frames` accepts 16, 22, 39, 56, 90, 141 and 192, and `location_transition_preset` accepts `masked`; `minimax_h3_settings_schema()` lists them with notes. The render payload carries the mode for Single and 2 Pass, and the orchestrator checks the predecessor's latent (`PREDECESSOR_MISSING`). The scene field `minimax_h3_continuation_direction` is PATCHable and shown on the scene. The browser's frame-to-frame prompt writer is ported: with `continuity_prompt_from_last_frame` on, `render_scene_video_async` extracts the previous scene's final frame, calls `minimax_prompt_orchestrator.write_continued_scene_prompt()` (the LLM is shown the frame as Attached Picture 1 with the `minimax_h3_frame_continuity` instruction), saves the prompt on the scene (`minimax_h3_prompt_origin` `previous_final_frame`, plus the `minimax_h3_continuity_prompt_*` fields the Builder saves) and renders it. The task text is `shot_prompt.continuation_task_text(with_picture=True)` and `shot_prompt.location_continuity_contract()`, Python twins of the contracts in `minimax_prompt.mjs`, so a change to one needs the other. A loaded model that cannot read images falls back to the previous scene's last shot as text and reports it in `warnings`. Writing prompts ahead of time (`minimax-prompts`) has no final frame yet, so it always uses that text stand-in, and `build_minimax_prompt_context` adds a `continuation` block (hold seconds, the direction and the writing rules) for agents that write the shots themselves. `continuation_hold_seconds()` (Python) and `miniMaxH3ContinuationHoldSeconds` (`minimax_prompt.mjs`) must stay equal, `tests/test_minimax_masked_continuation_api.py` pins the values. After a MiniMax render the API saves `minimax_h3_continuity_mode_used` and `minimax_h3_continuity_source_scene_id` on the scene like the Builder does, taken from the graph's `latent_continuation_settings` (what was really loaded, so a scene's locked settings win over the project default); `tests/test_agent_api_render_records_continuity.py` covers it.
- **Known gaps against the browser render**: per-scene custom audio ranges, the supporting renderer pictures in the frame-based prompt request (only the final frame is attached), the older latent modes' frame-based prompt (only `latent_continuation_masked` has it), and the rest of the Storyboard's per-scene GPT payload (vocal direction blocks, style verbiage, camera-flow guidance) are not ported; the scene-card context is. Server renders use the saved prompts.
- **Scene GET shows the scene's locked settings (read-only)**: `GET /projects/{pid}/scenes/{sid}` also shows, read-only and under the Builder's names, the scene's `audio_mask`, its lock (`use_scene_minimax_h3_settings` plus the scene's own `minimax_h3_settings`, where a locked `continuity_mode` lives) and the continuity its last render recorded (`minimax_h3_continuity_mode_used`, `minimax_h3_continuity_source_scene_id`); `projects._scene_locked_settings()` builds them and the scene list leaves them out.
- **Run on server (opt-in)**: "Build Full Video" offers "On the server (background job)". It saves the project, starts `pipelines/build-full-video` (`web/music_video_builder/server_pipeline.mjs`), follows the job, and reloads the project. The browser loop remains the default.

#### Key Modules & Endpoints
- **[agent_api/router.py](agent_api/router.py)**:
  - Registers `/vrgdg/api/v1` route endpoints across all subsystems.
- **[agent_api/mutations.py](agent_api/mutations.py)**:
  - Scene CRUD, timeline snapping, gap closing, bulk edits, beat calibration, reference management, lyrics attachment, settings patching, and comprehensive project validation (`validate_project`).
- **[agent_api/jobs.py](agent_api/jobs.py)**:
  - Thread-safe job execution manager, log file management, status transitions, and SSE subscriber broker.
- **[agent_api/schemas.py](agent_api/schemas.py)**:
  - JSON Schema definitions and validator functions for mode-specific settings (LTX 6 modes, MiniMax H3 5 modes, image engines).
- **[agent_api/paths.py](agent_api/paths.py)**:
  - Multi-root project discovery, project ID validation, and path traversal containment safeguards.
- **[agent_api/orchestrator/](agent_api/orchestrator)**:
  - `pipeline_orchestrator.py`: End-to-end dry-run planning (`GET /pipelines/plan`) and full autonomous builds (`pipeline.build_full_video`, `pipeline.build_flf`, `pipeline.from_song`). `POST /pipelines/from-song` creates the project if needed, attaches audio and lyrics, cuts even scenes (`plan_scene_boundaries`), then runs the full build. A project that already has scenes keeps them.
  - `video_orchestrator.py`: Video rendering jobs (`video.render`), latent caching, color matching, and final video stitching.
  - `image_orchestrator.py`: Single-scene and batch image generation (`image.generate`) across Z-Image, Flux/Klein, NanoBanana, Ernie, and Krea 2.
  - `prompt_orchestrator.py`: LLM batch prompt generation jobs (`prompt.batch_generate`).
  - `post_orchestrator.py`: Video LUT application, film grain overlay, color adjust presets, and Face Fix pipelines.
  - `lyrics_orchestrator.py`: `lyrics.align` and `timeline.from_lines` (Line Mapping with a min and max scene length). Words are timed by ElevenLabs Scribe on the vocal stem when a key is saved (`builder/elevenlabs_scribe.py`), else by Stable-ts; Scribe's words go into the same ComfyUI timestamp node as `timed_words_json`. `lyrics.align` then writes the words onto existing scenes (`lyrics_for_scenes`, the twin of Transcribe Existing Scenes). Pure rules are in `builder/lyric_scenes.py`.
  - `reference_orchestrator.py`: Gemma Describe (`reference.describe`), LM Extract for locations (`reference.extract_locations`) and Assign Scenes patterns.
  - `storyboard_orchestrator.py`: scene defaults and story idea, then the story arc, story brief and scene beats (`storyboard.story_arc`, `storyboard.story_brief`, `storyboard.scene_beats`) through `storyboard/story_layer.py`.
  - `minimax_prompt_orchestrator.py`: MiniMax H3 reference-to-video prompts (`minimax.prompts`) with the saved instruction and `minimax/shot_prompt.py`.
- **[agent_api/llm_runtime.py](agent_api/llm_runtime.py)**: picks the LLM for a request. The saved runner settings become the generator keys, and for LM Studio the loaded model and its context length are used.
- **[agent_api/scene_video.py](agent_api/scene_video.py)**: records a rendered video on a segment like the Builder does.
- **[agent_api/session_keys.py](agent_api/session_keys.py)**: the top-level keys of the Builder session, a Python twin of `currentSessionData()` in `web/music_video_builder/session.mjs` (`tests/test_agent_api_project_include_fresh.py` fails when they drift). `GET /projects/{pid}?include=` accepts these even before a project has saved them.

---

### Model Context Protocol Server (`mcp_server/`)

The `mcp_server` package is a standalone, zero-dependency Model Context Protocol (MCP) server over stdio (JSON-RPC 2.0). An MCP client such as Claude Code, Claude Desktop or LM Studio starts it as a subprocess, and it calls the Agent API on the same machine. ComfyUI must be running.

#### Server features and design
- **Zero external dependencies**: Python standard library only, so it runs on the portable `python_embeded`.
- **Protocol**: MCP `2024-11-05` over stdin and stdout. Nothing else may print to stdout.
- **Start it**: a client runs the entry file. The portable Python ignores the current folder for `-m`, so do not use `-m mcp_server` with it.
  ```bash
  ..\..\..\python_embeded\python.exe mcp_server\__main__.py
  ```
  `start_mcp_server.bat` (git-ignored) does the same, finds the portable Python and sets `VRGDG_API_URL` to the default. Settings: `VRGDG_API_URL` (default `http://127.0.0.1:8188/vrgdg/api/v1`) and `VRGDG_API_TOKEN` when a token is required.
- **Client config**: Claude Code: `claude mcp add vrgdg -- <python_embeded\python.exe> <pack>\mcp_server\__main__.py`. LM Studio `mcp.json`: `{"mcpServers": {"vrgdg": {"command": "<python>", "args": ["<pack>/mcp_server/__main__.py"], "env": {"VRGDG_API_URL": "http://127.0.0.1:8188/vrgdg/api/v1"}}}}`.
- **Server instructions**: the `initialize` reply carries `instructions` that point the agent to the `make_music_video` prompt and the doc resources and remind it never to change the LM Studio model.
- **Actionable errors**: a failed call returns `isError: true` with `next_steps` in the text, so an agent is not left retrying blindly.
- **Saves while the Builder is open**: `_persist_session` leaves `builder_save_revision` one above the new `revision`. An open Video Builder numbers its next save one above its last, and the server only refuses a snapshot whose number is lower than the saved one, so without the extra one that save would equal the agent's number, be accepted and overwrite the agent's edit. `tests/test_agent_api_concurrency.py` pins it.
- **Scenes by number**: every route that takes a scene accepts its id or its 1-based number on the timeline (the number `scene_list` shows as `number` and the Video Builder shows as Scene N), so "scene 11" is `scene_id` `"11"`. The `scene_id` and `scene_ids` hints (`SCENE_ID_HINT` and the other constants in `mcp_server/tools.py`), the `scene_list` and `scene_get` descriptions, the server instructions and `CHAT_AGENT_PROMPT.md` say so. A new route that looks a scene up must take both, as `agent_api/scene_audio.find_scene()` does. `tests/test_mcp_scene_numbers.py` covers the wording and the speaking routes.

> `mcp_server/` is local-only (listed in `.gitignore`). `tests/test_mcp_server.py` and `tests/test_mcp_endpoints.py` need the folder.

#### Tools
#### MiniMax H3 Image

Use `modes_list` to inspect `minimax_h3_image`. This mode creates still images locally in ComfyUI. Open **Models → Download models → H3 Image** to install the diffusion model, Qwen3-VL text encoder and image VAE. Choose **H3 Image dependencies** to check ComfyUI's MiniMaxH3ImageConditioning and install KJNodes for ImageResizeKJv2. The final resize uses Lanczos when the optional NVIDIA VFX library is unavailable.

New presets use eight Euler steps, the beta scheduler, CFG 1 and denoise 1. LoRAs are off by default. Slot strengths start at 0.3 for the first slot and 1.0 for the rest. To use them, enable LoRAs, choose one to four slots in the UI and pick each installed file and strength. For agent requests set `use_loras` to true, `lora_count` to the number of slots and `loras` to a list of objects with `name` and `strength`. Use sampling settings suited to the selected model and LoRAs.

- To generate a character or environment, call `reference_image_generate` with `project_id`, `kind` (`subjects` or `locations`), `ref_id` and `mode` set to `minimax_h3_image`. Supply a prompt or use the saved description. Set `generate_prompt` to true to ask the configured LLM to write a three-view character sheet or an empty location. The LLM may be remote depending on the user's settings.
- To fill missing cards, use `reference_images_generate` with the same mode and kind. Optional `ref_ids` limit the batch. Leave `only_missing` true to keep existing pictures. Wait for the job to finish before using the new cards.
- To create a start frame, map references to the scene. Use `prompts_generate` with `kind` set to `image` if a prompt is needed, then use `image_generate`. For one scene pass the project and scene IDs and set `params.mode` to `minimax_h3_image`. For `prompts_generate` also set `scope` to `one`. Supply up to eight ordered `params.image_ingredients` to replace automatic mapping. Pass an empty array for text only.
- The default canvas is 5472 × 3072. The output resize defaults to 1920 × 1080. Use `output_width` and `output_height` for delivery size. For reference tools put overrides in `settings`. For scene tools put them in `params`. Use `project_update_settings` with the `minimax_h3_image` group to save a preset.

- **Named tools (78)**, written by hand in `tools.py`:
  - *System and projects*: `system_health`, `list_modes`, `list_models`, `llm_active`, `project_list`, `project_create`, `project_get`, `project_summary`, `project_get_settings`, `project_update_settings`, `minimax_settings_schema`, `project_duplicate`, `project_validate`, `project_export`, `project_delete`.
  - *Audio, lyrics, timeline*: `audio_attach`, `audio_analyze`, `audio_stems_split`, `lyrics_set`, `lyrics_transcribe`, `lyrics_align`, `timeline_build`, `timeline_from_lines`, `timeline_enforce_length`, `timeline_notes_list`, `timeline_note_create`, `timeline_note_update`, `timeline_note_delete`.
  - *Scenes*: `scene_list`, `scene_get`, `scene_update`, `scene_insert`, `scene_delete`, `scene_split_merge_move_resize`, `scenes_bulk_edit`.
  - *References and story*: `references_get`, `reference_upsert`, `references_extract`, `reference_describe`, `reference_image_generate`, `reference_images_generate`, `reference_extract_locations`, `reference_assign_scenes`, `reference_scene_mapping_set`, `refmod_create`, `story_get_set`, `story_generate`, `story_settings`, `story_create`.
  - *Prompts*: `prompts_generate`, `minimax_prompts`, `instructions_get_set`.
  - *Generation and pipelines*: `image_generate`, `image_set_from_upload`, `image_approve_revert`, `video_render`, `video_recover`, `video_select_take`, `latents_status_rebuild`, `post_apply`, `stitch_final`, `pipeline_build_full_video`, `pipeline_from_song`, `pipeline_plan`.
  - *Jobs and files*: `job_get`, `job_wait`, `job_cancel`, `job_retry`, `asset_view`, `asset_download_url`, `upload_file`.
- **Generated `api_*` tools**: `endpoint_tools.py` reads `agent_api/endpoints.json` and adds one tool for every endpoint the named tools do not call, for example `api_post_scenes_video_trim` or `api_get_finals`. Names are `api_<method>_<path words>`. Arguments are the path ids (`project_id`, `scene_id`, ...), an optional `body`, `query` and `if_match_revision`. Every endpoint can therefore be reached through a named tool.
- **`api_request`**: calls any method and path directly, for example `{"method": "GET", "path": "/projects/MySong/scenes"}`.
- **Tests that keep this honest**: `tests/test_mcp_endpoints.py` fails when a named tool calls a route the router does not have, when an endpoint has no tool, or when names collide. When you change a route, regenerate `Api_Endpoints.md` and `endpoints.json` (see above) and the generated tools follow.

#### Resources and prompt templates
- **Docs an agent can read**:
  - `vrgdg://docs/endpoints`: [Api_Endpoints.md](Api_Endpoints.md), every endpoint and what it does.
  - `vrgdg://docs/music-video-playbook`: [MUSIC_VIDEO_AGENT_PROMPT.md](MUSIC_VIDEO_AGENT_PROMPT.md), the song-to-video steps.
  - `vrgdg://docs/openapi`: `agent_api/openapi.json`, the machine-readable contract.
- **Live data**: `vrgdg://projects`, `vrgdg://modes`, `vrgdg://project/{id}`, `vrgdg://project/{id}/scene/{sid}`, `vrgdg://project/{id}/lyrics`, `vrgdg://jobs/{id}/log`.
- **Prompts**:
  - `make_music_video`: takes the project name, audio, lyrics, character name and image, location style theme and story idea, and returns them followed by the full playbook.
  - `review_scene`, `fix_failed_render`, `polish_timeline`: scene critique, failed-job diagnosis and timeline pacing.

---

### Utility Scripts (`scripts/`)

- [scripts/build_minimax_h3_ref2va_2pass_audio_api.py](scripts/build_minimax_h3_ref2va_2pass_audio_api.py): Offline standalone generator for 2-pass MiniMax H3 reference-to-video API workflow JSON files.
- [scripts/build_ltx25_normal_sampler_workflow.py](scripts/build_ltx25_normal_sampler_workflow.py): Generates baseline LTX 2.5 sampler API graphs.
- [scripts/export_api_endpoints.py](scripts/export_api_endpoints.py): Writes `Api_Endpoints.md` and `agent_api/endpoints.json` from the router and the descriptions in the script. `--check` exits 1 when they are stale or a route has no description.
- [scripts/export_transition_window_cases.mjs](scripts/export_transition_window_cases.mjs): Writes `tests/transition_window_cases.json`, the window cases the Builder's transition rule and the app's Rust planner both run. `--check` fails when the file is stale.
- [scripts/export_look_frame_cases.mjs](scripts/export_look_frame_cases.mjs): Writes `tests/look_frame_cases.json`, the frame cases the Builder's effect and filter rule and the app's Rust planner both run. `--check` fails when the file is stale.
- [scripts/far_face_repair_backend.py](scripts/far_face_repair_backend.py): Standalone backend testing script for small/distant face detection and super-resolution repair.
- [scripts/Backport-Krea2ToMusubi.ps1](scripts/Backport-Krea2ToMusubi.ps1): PowerShell script for migrating dataset captions and LoRA configurations between training engines.

---

### Test Suites (`tests/`)

The repository includes 84 test suites verifying backend logic, API contracts, and JavaScript source code integrity.

- [tests/test_node_registration.py](tests/test_node_registration.py): Parses AST of all submodules in `_VRGDG_SUBMODULES` and asserts that every node identifier in `NODE_CLASS_MAPPINGS` and `NODE_DISPLAY_NAME_MAPPINGS` is globally unique. **Must always pass.**
- [tests/test_atomic_write.py](tests/test_atomic_write.py): Simulates disk interruptions, asserts file replacement integrity, and verifies temp file cleanup.
- [tests/test_builder_branch_project.py](tests/test_builder_branch_project.py): Tests non-destructive project cloning and path rewriting.
- [tests/test_minimax_h3_latent_continuation.py](tests/test_minimax_h3_latent_continuation.py): Validates frame-to-token conversions, latent tensor guide alignment, and safetensors persistence.
- [tests/test_minimax_masked_continuation_api.py](tests/test_minimax_masked_continuation_api.py): Latent Continuation Masked through the Agent API: settings enums and aliases, the PATCHable `minimax_h3_continuation_direction`, the hold time (twin of the Builder's), the `continuation` prompt context block, and the LLM task text for a continued scene.
- [tests/builder_source.py](tests/builder_source.py): AST and regex extraction helper allowing Python unit tests to validate frontend JavaScript logic and contracts without spinning up a headless browser.

---

## 3. Separation of Concerns (SoC) Principles

Every module in this codebase has a single, strictly bounded responsibility. Adhere to these architectural boundaries:

```
+-----------------------------------------------------------------------------------+
|                        PRESENTATION LAYER (web/**/*.mjs)                          |
|  - Renders UI controls, timeline tracks, inspector panels, and dialogs.           |
|  - Handles DOM events, keyboard shortcuts, and local UI state.                    |
|  - NEVER accesses local filesystem directly; communicates strictly via REST API.  |
+-----------------------------------------+-----------------------------------------+
                                          | HTTP REST / WebSockets
                                          v
+-----------------------------------------------------------------------------------+
|                           API LAYER (**/routes.py)                                |
|  - Validates request payloads and query parameters.                               |
|  - Returns standardized JSON envelopes: {"ok": true, ...} or {"ok": false, ...}. |
|  - Dispatches heavy CPU/GPU tasks to asyncio.to_thread.                           |
|  - NEVER contains complex business algorithms directly.                           |
+-----------------------------------------+-----------------------------------------+
                                          | Function Calls
                                          v
+-----------------------------------------------------------------------------------+
|                         SERVICE LAYER (**/project.py, etc.)                       |
|  - Implements core business logic: project lifecycle, beat detection, latents.   |
|  - Performs disk I/O using atomic_write primitives.                               |
|  - Stateless where possible; receives arguments and returns structured results.   |
+-------------------+-------------------------------------+-------------------------+
                    |                                     |
                    v                                     v
+-----------------------------------+ +---------------------------------------------+
|    GRAPH COMPILER (runner/*.py)   | |         COMFYUI NODES (**/nodes.py)         |
| - Builds /prompt API dicts.       | | - Declares INPUT_TYPES, RETURN_TYPES, etc.  |
| - Connects node slots via IDs.    | | - Receives tensors/strings from ComfyUI.    |
| - Independent of UI state.        | | - Calls service layer and returns outputs.  |
+-----------------------------------+ +---------------------------------------------+
```

### Golden Invariants
1. **Never Mix Node Logic with Server Routes**: A file declaring `NODE_CLASS_MAPPINGS` should only handle ComfyUI socket inputs and outputs. HTTP endpoints belong in `routes.py` files.
2. **Never Perform Blocking I/O on the Event Loop**: All synchronous disk I/O, subprocess executions (e.g. `ffmpeg`, `nvidia-smi`), or heavy math calculations within route handlers must be offloaded via `await asyncio.to_thread(...)`.
3. **Always Use Atomic Writes for State Mutation**: Any file written by the backend (`session.json`, `storyboard.json`, settings) must be written via `atomic_write_json` or `atomic_write_text`.
4. **Preserve Latent-Space Fidelity**: When implementing video continuation between scenes (as in MiniMax H3), always pass the raw latent tensor guide. Never round-trip through VAE decode and pixel re-encode unless explicitly requested by the user.

---

## 4. PEP 8 Coding Standards & Repository Conventions

All Python code must strictly follow **PEP 8** standards along with repository-specific conventions:

### Formatting & Layout
- **Indentation**: Exactly 4 spaces per indentation level. No tabs.
- **Line Length**: Soft limit of 100 characters; hard limit of 120 characters where readability is improved.
- **Blank Lines**:
  - 2 blank lines between top-level functions and class definitions.
  - 1 blank line between methods inside a class.
- **Quotes**: Double quotes (`"`) preferred for docstrings and standard strings; single quotes (`'`) acceptable for dictionary keys or internal identifiers if consistent within the module.

### Naming Conventions
- **ComfyUI Node Classes**: `VRGDG_<DescriptivePascalCase>` (e.g., `VRGDG_MiniMaxH3AudioDrive`, `VRGDG_AudioCrop`).
- **Internal Helper Functions**: Leading underscore with lowercase snake_case (e.g., `_read_audio_peaks`, `_save_builder_session`).
- **Public Service Functions & Classes**: Standard `snake_case` for functions, `PascalCase` for classes (e.g., `SceneLatentManager`, `atomic_write_json`).
- **Constants**: Upper snake_case (e.g., `_FRAME_PER_TOKEN`, `_CUSTOM_MODEL_ROOT_FILE`).

### Import Ordering
Imports must be grouped in three distinct blocks separated by single blank lines:
```python
# 1. Standard library imports
import asyncio
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# 2. Third-party dependencies
from aiohttp import web
import psutil
import torch

# 3. ComfyUI core & local package imports
import folder_paths
from server import PromptServer

from ..core.atomic_write import atomic_write_json
from ..core.model_paths import load_custom_model_root
```

### Type Annotations & Docstrings
- Type annotate all new function signatures: parameters and return values.
- Include concise, descriptive docstrings explaining the contract, side effects, and potential exceptions:

```python
def calculate_minimax_h3_timing(
    duration_seconds: float,
    fps: int = 25,
) -> Tuple[int, int]:
    """Calculate the required frame count and latent token count for MiniMax H3.

    Args:
        duration_seconds: Desired video duration in seconds.
        fps: Video frame rate (default 25 fps).

    Returns:
        A tuple of (frame_count, token_count).

    Raises:
        ValueError: If duration_seconds is negative or zero.
    """
    if duration_seconds <= 0:
        raise ValueError("Duration must be strictly positive.")
    ...
```

### Logging & Error Envelopes
- Never use bare `except:`. Always catch specific exception types (`OSError`, `ValueError`, `json.JSONDecodeError`) or `Exception` when wrapping top-level route handlers.
- Prepend console messages with `[VRGDG]` or `[VRGDG <Subsystem>]` (e.g., `print(f"[VRGDG] Loaded {len(nodes)} nodes.")`).
- HTTP endpoints must return standardized JSON response dictionaries:
  - Success: `web.json_response({"ok": True, "data": ...})`
  - Client Error: `web.json_response({"ok": False, "error": str(exc)}, status=400)`
  - Server Error: `web.json_response({"ok": False, "error": str(exc)}, status=500)`

---

## 5. Developer Implementation Recipes

### Recipe 1: Creating a New ComfyUI Custom Node

When adding a new canvas node:

1. **Choose the appropriate package** (e.g., [general/utility.py](general/utility.py), [general/video.py](general/video.py), or [minimax/nodes.py](minimax/nodes.py)).
2. **Implement the node class conforming to ComfyUI standards**:

```python
class VRGDG_ExampleColorGrade:
    """Applies a cinematic tint adjustment to an input image batch."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "tint_r": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "tint_g": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "tint_b": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
            "optional": {
                "mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "apply_grade"
    CATEGORY = "VRGDG/PostProcess"
    DESCRIPTION = "Adjusts RGB channel tint multipliers across image tensors."

    def apply_grade(self, images: torch.Tensor, tint_r: float, tint_g: float, tint_b: float, mask: Optional[torch.Tensor] = None):
        # images tensor shape: [B, H, W, C]
        multipliers = torch.tensor([tint_r, tint_g, tint_b], device=images.device, dtype=images.dtype)
        processed = torch.clamp(images * multipliers, 0.0, 1.0)
        if mask is not None:
            mask = mask.unsqueeze(-1).to(images.device)
            processed = (processed * mask) + (images * (1.0 - mask))
        return (processed,)
```

3. **Register the node in the module's mappings**:

```python
NODE_CLASS_MAPPINGS = {
    "VRGDG_ExampleColorGrade": VRGDG_ExampleColorGrade,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VRGDG_ExampleColorGrade": "🎨 VRGDG Example Color Grade",
}
```

4. **Verify [__init__.py](__init__.py)**: Ensure the file containing the node is listed in `_VRGDG_SUBMODULES`.
5. **Run the node registration test**:
```bash
python -m unittest tests/test_node_registration.py
```

---

### Recipe 2: Registering a Backend HTTP Route

When adding a route to the Agent API (`/vrgdg/api/v1`, in `agent_api/router.py`) also:

1. Give the handler a one-line docstring and return `api_success(...)` or raise an `AgentApiError`.
2. Add `"METHOD /path": "what it does"` to `DESCRIPTIONS` in `scripts/export_api_endpoints.py`.
3. Run `scripts/export_openapi.py` and `scripts/export_api_endpoints.py`. The contract and endpoint-doc tests fail until you do.
4. The MCP server adds an `api_*` tool for the route by itself. Add a named tool in `mcp_server/tools.py` only when a friendlier tool is worth it, and call the real route (`tests/test_mcp_endpoints.py` checks this).

When adding a backend route:

1. **Locate the appropriate `routes.py`** (e.g., [builder/routes.py](builder/routes.py) or [runner/routes.py](runner/routes.py)).
2. **Implement an async handler wrapped in a registration guard**:

```python
from aiohttp import web
from server import PromptServer

_VRGDG_MY_ROUTES_REGISTERED = False

def _ensure_my_routes():
    global _VRGDG_MY_ROUTES_REGISTERED
    if _VRGDG_MY_ROUTES_REGISTERED:
        return
    server_instance = getattr(PromptServer, "instance", None)
    if server_instance is None:
        return

    @server_instance.routes.post("/vrgdg/my_feature/process_task")
    async def vrgdg_my_feature_process_task(request: web.Request) -> web.Response:
        try:
            payload = await request.json()
            param = str(payload.get("param", "")).strip()
            if not param:
                return web.json_response({"ok": False, "error": "Missing 'param' field."}, status=400)

            # Offload synchronous business logic or disk I/O to a worker thread
            result = await asyncio.to_thread(_heavy_computation_service, param)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

        return web.json_response({"ok": True, "result": result})

    _VRGDG_MY_ROUTES_REGISTERED = True

_ensure_my_routes()
```

---

### Recipe 3: Adding or Extending a Workflow Runner Pipeline

When adding a new generation model or pipeline to the headless Workflow Runner:

1. **Define the model parameters in [runner/models.py](runner/models.py)**.
2. **Implement the graph compiler function** in a dedicated file (e.g. `runner/my_new_model_workflows.py`):

```python
def build_my_model_prompt_graph(
    positive_prompt: str,
    negative_prompt: str,
    checkpoint_name: str,
    steps: int = 30,
    cfg: float = 7.0,
    width: int = 1024,
    height: int = 576,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compiles a ComfyUI /prompt API graph dictionary."""
    graph = {}
    
    # 1. Checkpoint Loader
    graph["1"] = {
        "class_type": "CheckpointLoaderSimple",
        "inputs": {"ckpt_name": checkpoint_name},
    }
    
    # 2. Positive Conditioning
    graph["2"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": positive_prompt, "clip": ["1", 1]},
    }
    
    # 3. Negative Conditioning
    graph["3"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": negative_prompt, "clip": ["1", 1]},
    }
    
    # 4. Latent Space
    graph["4"] = {
        "class_type": "EmptyLatentImage",
        "inputs": {"width": width, "height": height, "batch_size": 1},
    }
    
    # 5. KSampler
    graph["5"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["1", 0],
            "positive": ["2", 0],
            "negative": ["3", 0],
            "latent_image": ["4", 0],
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "normal",
            "denoise": 1.0,
        },
    }
    
    # 6. VAE Decode & Save
    graph["6"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["5", 0], "vae": ["1", 2]},
    }
    graph["7"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["6", 0], "filename_prefix": "VRGDG_MyModel"},
    }
    
    return graph
```

3. **Expose the compiler via [runner/routes.py](runner/routes.py)**:
   - Add a POST route `/vrgdg/workflow_runner/build_my_model_prompt` that accepts the JSON payload, calls your compiler, and returns the assembled graph.

---

### Recipe 4: Modifying Builder Frontend Modules

When updating or adding UI features in [web/music_video_builder/](web/music_video_builder):

1. **Follow ESM Conventions**: All files are `.mjs` modules. Use explicit imports and exports.
2. **Never store transient UI state in `session.json`**:
   - `session.json` is reserved for durable project data (scenes, prompts, assigned references, render versions).
   - Ephemeral UI state (e.g., active tab, dropdown visibility, timeline dragging offsets) should remain in frontend module variables.
3. **Use the Central ComfyUI API Fetch Helper**:
   - Make HTTP requests using `api.fetchApi(...)` so authentication tokens, reverse proxies, and ComfyUI path prefixes are properly handled.
4. **Cache Busting**:
   - When referencing rendered media assets, always append the scene's `video_cache_bust` query parameter (e.g., `/vrgdg/video_editor/video?path=...&cb=169823412`) so the browser reuses cached video during scrubbing but fetches fresh bytes immediately upon re-render.

---

### Recipe 5: Writing Unit & Integration Tests

All new functionality must be accompanied by tests in [tests/](tests):

1. **Use `unittest`**:
2. **Mock ComfyUI Dependencies**: Many modules import `server` or `folder_paths`. Use `importlib.util` or `unittest.mock.patch` to test backend components without booting the full ComfyUI server:

```python
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]

# Dynamic loading of isolated modules
SPEC = importlib.util.spec_from_file_location("my_module", ROOT / "core/atomic_write.py")
my_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(my_module)

class MyFeatureTests(unittest.TestCase):
    def test_basic_behavior(self):
        self.assertTrue(hasattr(my_module, "atomic_write_json"))

if __name__ == "__main__":
    unittest.main()
```

3. **Run the Test Suite**:
```bash
python -m unittest discover -s tests -p "test_*.py"
```

---

## 6. Critical Invariants & Anti-Patterns to Avoid

> [!CAUTION]
> Violating any of the following rules will introduce regressions, corrupt user projects, or cause ComfyUI startup failures.

1. **DO NOT introduce duplicate node names**: Every key in `NODE_CLASS_MAPPINGS` across all submodules must be unique. Run `python -m unittest tests/test_node_registration.py` after editing any node dictionary.
2. **DO NOT perform raw file writes for project state**: Never do `open("session.json", "w").write(...)`. If the process is terminated mid-write, the project is destroyed. Always use `atomic_write_json`.
3. **DO NOT block the server event loop**: Never call `time.sleep()`, synchronous `subprocess.run()`, or heavy tensor loops directly inside an async route handler. Use `await asyncio.to_thread(...)`.
4. **DO NOT hardcode path separators**: Never use string concatenation like `folder + "\\" + filename`. Always use `os.path.join(...)` or `pathlib.Path` to maintain cross-platform compatibility across Windows and Linux.
5. **Keep standalone node packs separate**: Maintain standalone nodes in [VRGDG_CustomNodePack](https://github.com/vrgamegirl19/VRGDG_CustomNodePack). Put new core nodes in their proper domain packages (`general/`, `builder/`, `runner/`, `minimax/`, `post_process/`, `llm/`).
6. **DO NOT forget `[VRGDG]` log prefixes**: All stdout/stderr output from custom nodes must begin with `[VRGDG]` so users and developers can filter custom node output from ComfyUI core logs.
7. **DO NOT create global state without mutex locks**: If shared state must be cached in memory (such as GPU resource readings in `system_routes.py`), protect updates with an `asyncio.Lock()`.
8. **DO NOT change or load an LLM model from the API.** For LM Studio use the model that is already loaded (`agent_api/llm_runtime.py`). Naming a model that is not loaded makes LM Studio load it and unload the current one.
9. **DO NOT let API-written project files differ from the Builder's.** Use the Builder's own functions and key names, finish renders as described under "Files the API writes", and set the session keys the UI reads. A project must open in the Video Builder as if it had been built there.

MiniMax prompt options and reference-scene grounding: see [MINIMAX_PROMPT_OPTIONS.md](docs/MINIMAX_PROMPT_OPTIONS.md), [LYRIC_FREE_VIDEO_PROMPTS.md](docs/LYRIC_FREE_VIDEO_PROMPTS.md) and [EMOTION_EXPRESSION_TAGS.md](docs/EMOTION_EXPRESSION_TAGS.md). Keep browser and Python prompt policy aligned. Scene emotion direction uses the existing `emotion_expression_tags` field; the speaking-only timeline lane shares it. Structured reference wrappers are opt-in through `use_structured_outputs`.
