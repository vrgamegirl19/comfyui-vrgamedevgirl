"""The RefPacks on disk: list them, find one, delete one. Reads only safetensors headers.

Packs live in the RefMod folders under ``packs/<type>/<name>.safetensors``. They are RefMod bundles, so the RefMod
library (which lists single image and video RefMods) leaves them out, and this library lists only bundles. A bundle
saved anywhere in a RefMod folder by the RefMod pack's own Bundle Save is listed too, with one part per member.
"""

import asyncio
import os
from typing import Any, Dict, List, Optional

from .refmod_picker import _read_safetensors_header, _refmod_dirs
from .refpack_format import PACK_FOLDER, pack_entry

PREVIEW_SUFFIX = ".preview.png"
_SKIP_DIRS = {"graph_presets", ".git", "__pycache__"}


def _entry(name: str, path: str, directory: str) -> Optional[Dict[str, Any]]:
    try:
        header = _read_safetensors_header(path)
        entry = pack_entry(name, header)
        if entry is None:
            return None
        entry.update(
            path=path, directory=directory, size=os.path.getsize(path),
            has_preview=os.path.isfile(os.path.splitext(path)[0] + PREVIEW_SUFFIX),
        )
    except (OSError, ValueError, TypeError):
        return None
    return entry


def list_packs(pack_type: str = "") -> List[Dict[str, Any]]:
    """Every readable RefPack, optionally only those of one type. Sorted by name."""
    seen = set()
    entries: List[Dict[str, Any]] = []
    for directory in _refmod_dirs():
        for root, subdirs, files in os.walk(directory):
            subdirs[:] = sorted(name for name in subdirs if name not in _SKIP_DIRS)
            for filename in sorted(files):
                if not filename.endswith(".safetensors"):
                    continue
                path = os.path.join(root, filename)
                name = os.path.relpath(path[: -len(".safetensors")], directory).replace("\\", "/")
                if name in seen:
                    continue
                entry = _entry(name, path, directory)
                if entry and (not pack_type or entry["pack_type"] == pack_type):
                    seen.add(name)
                    entries.append(entry)
    return sorted(entries, key=lambda item: item["name"].lower())


def _safe_name(name: Any) -> str:
    text = str(name or "").replace("\\", "/").strip()
    if not text or text.startswith("/") or ":" in text or ".." in text.split("/"):
        return ""
    return text


def find_pack(name: str) -> Optional[Dict[str, Any]]:
    """One RefPack by name, or None. Rejects names that could leave the RefMod folders."""
    text = _safe_name(name)
    if not text:
        return None
    for directory in _refmod_dirs():
        path = os.path.join(directory, text + ".safetensors")
        if os.path.isfile(path):
            return _entry(text, path, directory)
    return None


def public_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    """An entry without local paths, for the browser and the API."""
    return {key: value for key, value in entry.items() if key not in ("path", "directory")}


def preview_path(name: str) -> Optional[str]:
    entry = find_pack(name)
    return os.path.splitext(entry["path"])[0] + PREVIEW_SUFFIX if entry else None


def writable_root() -> str:
    """The RefMod folder new packs are saved in: the first one that is not the RefMod pack's own ``mods`` folder."""
    for directory in _refmod_dirs():
        if os.path.basename(os.path.dirname(directory)) != "ComfyUI-MiniMaxH3Mod":
            return directory
    import folder_paths

    return os.path.join(folder_paths.models_dir, "refmods")


def delete_pack(name: str) -> Dict[str, Any]:
    """Delete one RefPack file and its preview. Only files under a ``packs`` folder are deleted."""
    entry = find_pack(name)
    if not entry:
        raise ValueError(f"No RefPack named '{name}'.")
    if entry["name"].split("/")[0] != PACK_FOLDER:
        raise ValueError(f"'{entry['name']}' is not in the {PACK_FOLDER} folder, so it is not deleted here.")
    if os.path.basename(os.path.dirname(entry["directory"])) == "ComfyUI-MiniMaxH3Mod":
        raise ValueError(f"'{entry['name']}' belongs to the MiniMaxH3Mod pack and cannot be deleted here.")
    preview = os.path.splitext(entry["path"])[0] + PREVIEW_SUFFIX
    os.remove(entry["path"])
    if os.path.isfile(preview):
        os.remove(preview)
    print(f"[VRGDG RefPack] Deleted {entry['name']}")
    return {"name": entry["name"]}


def _register_routes() -> None:
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return
    instance = getattr(PromptServer, "instance", None)
    if instance is None:
        return

    def failure(exc: Exception, status: int):
        return web.json_response({"ok": False, "error": str(exc)}, status=status)

    @instance.routes.get("/vrgdg/refpack/library")
    async def vrgdg_refpack_library(request):
        try:
            entries = await asyncio.to_thread(list_packs, str(request.query.get("type", "") or ""))
        except Exception as exc:
            return failure(exc, 400)
        return web.json_response({"ok": True, "refpacks": [public_entry(entry) for entry in entries]})

    @instance.routes.post("/vrgdg/refpack/delete")
    async def vrgdg_refpack_delete(request):
        try:
            payload = await request.json()
            result = await asyncio.to_thread(delete_pack, str((payload or {}).get("name", "") or ""))
        except ValueError as exc:
            return failure(exc, 400)
        except Exception as exc:
            return failure(exc, 500)
        return web.json_response({"ok": True, **result})

    @instance.routes.get("/vrgdg/refpack/preview")
    async def vrgdg_refpack_preview(request):
        path = await asyncio.to_thread(preview_path, str(request.query.get("name", "") or ""))
        if not path or not os.path.isfile(path):
            return web.json_response({"ok": False, "error": "No preview for this RefPack."}, status=404)
        return web.FileResponse(path, headers={"Cache-Control": "no-cache"})


_register_routes()

NODE_CLASS_MAPPINGS: Dict[str, Any] = {}
NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {}
