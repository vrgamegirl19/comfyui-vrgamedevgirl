"""Canvas and render nodes for RefPacks, and the routes that create them.

``VRGDG_RefPackSceneLoader`` loads one scene's references (whole RefMods and chosen pack members) in a given order,
with the audio references on their own output so the render can put the scene audio before them.
``VRGDG_RefPackBuild`` creates a pack inside ComfyUI's queue. The Video Builder, H3 Studio and the canvas all use it.
"""

import asyncio
import json
import os
import uuid
from typing import Any, Dict, List, Tuple

from .refmod_picker import _find_refmod_file, _read_safetensors_header
from .refpack_bexplains import export_bundle, list_bexplains
from .refpack_build import PackExistsError, build_pack
from .refpack_format import BUNDLE_META_KEY, metadata_from_header
from .refpack_library import public_entry


def _reference_rows(references: str) -> List[Dict[str, Any]]:
    try:
        rows = json.loads(references)
    except (TypeError, ValueError):
        raise ValueError("[VRGDG RefPack] The reference list is not valid JSON.")
    if not isinstance(rows, list) or not rows:
        raise ValueError("[VRGDG RefPack] The reference list is empty.")
    checked = []
    for position, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or not str(row.get("name") or "").strip():
            raise ValueError(f"[VRGDG RefPack] Reference {position} needs a name.")
        members = row.get("members")
        if members is not None and (not isinstance(members, list) or not members
                                    or any(not isinstance(i, int) or i < 0 for i in members)):
            raise ValueError(f"[VRGDG RefPack] Reference {position} has a bad member list.")
        strength = float(row.get("strength", 1.0))
        if not 0.0 <= strength <= 1.0:
            raise ValueError(f"[VRGDG RefPack] Reference {position} strength must be between 0 and 1.")
        checked.append({"name": str(row["name"]).strip(), "members": members, "strength": strength})
    return checked


def _mod_module() -> Tuple[Any, Any]:
    """The RefMod pack's ``core`` and ``bundle`` modules, found through its loader node."""
    import importlib

    import nodes

    loader = nodes.NODE_CLASS_MAPPINGS.get("MiniMaxH3RefModsLoader")
    if loader is None:
        raise RuntimeError("[VRGDG RefPack] ComfyUI-MiniMaxH3Mod is not installed or did not load.")
    package = loader.__module__.rsplit(".", 1)[0]
    return importlib.import_module(f"{package}.core"), importlib.import_module(f"{package}.bundle")


class VRGDG_RefPackSceneLoader:
    """Load a scene's RefMods and RefPack parts in order."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"references": ("STRING", {
            "multiline": True, "default": "[]",
            "tooltip": 'JSON list: {"name": RefMod or pack, "members": [pack member numbers] or null, "strength": 0..1}.',
        })}}

    RETURN_TYPES = ("H3_REF_MODS", "H3_REF_MODS", "STRING")
    RETURN_NAMES = ("mods", "audio_mods", "report")
    FUNCTION = "load"
    CATEGORY = "VRGDG/RefPack"
    DESCRIPTION = (
        "Loads a scene's saved RefMods and chosen RefPack members in order. Picture and video references come out of "
        "mods, voice references out of audio_mods so they can be joined after the scene audio."
    )

    @classmethod
    def IS_CHANGED(cls, references):
        try:
            stamps = []
            for row in _reference_rows(references):
                state = os.stat(_find_refmod_file(row["name"]))
                stamps.append((row["name"], state.st_size, state.st_mtime_ns))
            return json.dumps(stamps)
        except (ValueError, OSError):
            return float("nan")

    def load(self, references):
        core, bundle = _mod_module()
        visual: List[Any] = []
        audio: List[Any] = []
        report: List[str] = []
        for row in _reference_rows(references):
            if row["strength"] <= 0:
                continue
            path = _find_refmod_file(row["name"])[: -len(".safetensors")]
            meta = metadata_from_header(_read_safetensors_header(path + ".safetensors"), BUNDLE_META_KEY) or {}
            if meta.get("kind") == "bundle":
                loaded = {mod.bundle_index: mod for mod, _ in bundle.load_bundle(path)}
                wanted = row["members"] if row["members"] is not None else sorted(loaded)
                missing = [index for index in wanted if index not in loaded]
                if missing:
                    raise ValueError(
                        f"[VRGDG RefPack] '{row['name']}' has no member {missing}. The pack changed: prepare the "
                        "scene again.")
                mods = [loaded[index] for index in wanted]
            else:
                mods = [core.H3RefMod.load(path, device="cpu")]
            for mod in mods:
                (audio if mod.kind == "audio" else visual).append((mod, row["strength"]))
            report.append(f"{row['name']}: {', '.join(mod.kind for mod in mods)} @ {row['strength']:.2f}")
        if not visual and not audio:
            raise ValueError("[VRGDG RefPack] No reference has a strength above 0.")
        text = "\n".join(report)
        print("[VRGDG RefPack] " + "; ".join(report))
        return (visual, audio, text)


class VRGDG_RefPackBuild:
    """Create a RefPack from a JSON request, inside the ComfyUI queue."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"spec": ("STRING", {
            "multiline": True,
            "default": json.dumps({
                "name": "Hero", "type": "character", "description": "", "overwrite": False,
                "parts": [{"role": "identity", "label": "Face and body", "sources": [{"refmod": "identity/hero"}]}],
            }, indent=2),
            "tooltip": "Name, type and parts. Sources: refmod, pack + part, image, video or audio.",
        })}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("result",)
    FUNCTION = "build"
    CATEGORY = "VRGDG/RefPack"
    OUTPUT_NODE = True
    DESCRIPTION = "Combines saved RefMods and new pictures, video and voice into one RefPack under refmods/packs."

    @classmethod
    def IS_CHANGED(cls, spec):
        # A build writes a file, so it runs every time it is queued.
        return float("nan")

    def build(self, spec):
        try:
            payload = json.loads(spec)
        except ValueError:
            raise ValueError("[VRGDG RefPack] The request is not valid JSON.")
        entry = build_pack(payload)
        text = json.dumps(public_entry(entry), indent=2, ensure_ascii=False)
        return {"ui": {"text": [text]}, "result": (text,)}


class VRGDG_RefPackExportBExplains:
    """Save a RefPack as a BExplains bundle."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pack": ("STRING", {"default": "packs/character/Hero", "tooltip": "A saved RefPack's name."}),
                "filename": ("STRING", {"default": "", "tooltip": "Bundle name. Empty uses the pack's name."}),
                "overwrite": ("BOOLEAN", {"default": False}),
            },
            "optional": {"vae": ("VAE", {"tooltip": "MiniMax H3 video VAE. Loaded for you when not connected."})},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("file",)
    FUNCTION = "export"
    CATEGORY = "VRGDG/RefPack"
    OUTPUT_NODE = True
    DESCRIPTION = "Saves a RefPack as a bundle the BExplains RefPacks nodes load, in models/refpacks/references."

    @classmethod
    def IS_CHANGED(cls, pack, filename, overwrite, vae=None):
        # An export writes a file, so it runs every time it is queued.
        return float("nan")

    def export(self, pack, filename, overwrite, vae=None):
        result = export_bundle(pack.strip(), filename.strip(), overwrite, vae)
        return {"ui": {"text": [result["file"]]}, "result": (result["file"],)}


UPLOAD_EXTENSIONS = (
    ".png", ".jpg", ".jpeg", ".webp", ".bmp",
    ".mp4", ".mov", ".webm", ".mkv", ".avi", ".gif",
    ".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus",
)
MAX_UPLOAD_BYTES = 256 * 1024 * 1024


def upload_path(filename: str) -> str:
    """A new file in ComfyUI's temp folder for an uploaded picture, clip or recording."""
    import folder_paths

    extension = os.path.splitext(str(filename or ""))[1].lower()
    if extension not in UPLOAD_EXTENSIONS:
        raise ValueError(f"'{extension or filename}' is not a supported picture, video or audio file.")
    directory = os.path.join(folder_paths.get_temp_directory(), "vrgdg_refpack_uploads")
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, f"{uuid.uuid4().hex}{extension}")


def _register_routes() -> None:
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return
    instance = getattr(PromptServer, "instance", None)
    if instance is None:
        return

    @instance.routes.post("/vrgdg/refpack/upload")
    async def vrgdg_refpack_upload(request):
        """Receive one file for RefPack Studio, written to disk as it arrives."""
        path = ""
        try:
            reader = await request.multipart()
            field = await reader.next()
            while field is not None and field.name != "file":
                field = await reader.next()
            if field is None:
                raise ValueError("Send the file as the 'file' field.")
            path = upload_path(field.filename)
            size = 0
            handle = await asyncio.to_thread(open, path, "wb")
            try:
                while True:
                    chunk = await field.read_chunk(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise ValueError("The file is larger than 256 MB.")
                    await asyncio.to_thread(handle.write, chunk)
            finally:
                await asyncio.to_thread(handle.close)
        except Exception as exc:
            if path and os.path.isfile(path):
                os.remove(path)
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return web.json_response({"ok": True, "path": path})

    @instance.routes.get("/vrgdg/refpack/bexplains")
    async def vrgdg_refpack_bexplains(request):
        try:
            files = await asyncio.to_thread(list_bexplains)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return web.json_response({"ok": True, "files": files})

    @instance.routes.post("/vrgdg/refpack/export_bexplains")
    async def vrgdg_refpack_export_bexplains(request):
        try:
            payload = await request.json()
            result = await asyncio.to_thread(
                export_bundle, str(payload.get("name") or ""), str(payload.get("filename") or ""),
                bool(payload.get("overwrite")))
        except Exception as exc:
            print(f"[VRGDG RefPack] Could not export the pack: {exc}")
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return web.json_response({"ok": True, **result})

    @instance.routes.post("/vrgdg/refpack/create")
    async def vrgdg_refpack_create(request):
        try:
            payload = await request.json()
            entry = await asyncio.to_thread(build_pack, payload)
        except PackExistsError as exc:
            return web.json_response({"ok": False, "exists": True, "path": exc.path, "error": str(exc)}, status=409)
        except Exception as exc:
            print(f"[VRGDG RefPack] Could not create the pack: {exc}")
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return web.json_response({"ok": True, "refpack": public_entry(entry)})


_register_routes()

NODE_CLASS_MAPPINGS = {
    "VRGDG_RefPackSceneLoader": VRGDG_RefPackSceneLoader,
    "VRGDG_RefPackBuild": VRGDG_RefPackBuild,
    "VRGDG_RefPackExportBExplains": VRGDG_RefPackExportBExplains,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VRGDG_RefPackSceneLoader": "VRGDG RefPack Scene Loader",
    "VRGDG_RefPackBuild": "VRGDG RefPack Build",
    "VRGDG_RefPackExportBExplains": "VRGDG RefPack Export (BExplains)",
}
