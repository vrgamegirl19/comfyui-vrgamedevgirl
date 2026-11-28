"""Exchange with the BExplains RefPacks nodes, whose files live in ``models/refpacks``.

Import copies a BExplains pack's or bundle's latents into a RefPack part by part, with no GPU. Export decodes a
RefPack's latents back to pictures (BExplains keeps both) and saves a BExplains bundle with their own nodes' code.
"""

import json
import os
from typing import Any, Dict, List, Optional

from .refmod_picker import _read_safetensors_header
from .refpack_build import Member
from .refpack_format import metadata_from_header, valid_member_shape

PACK_META_KEY = "bexplains_refpack"
BUNDLE_META_KEY = "bexplains_references"
BUNDLE_SUFFIX = ".references.safetensors"
# BExplains role -> RefPack part role, and back.
PART_ROLES = {
    "subject": "identity", "character": "identity", "outfit": "outfit", "location": "location", "style": "style",
    "item": "object", "reference": "object", "motion": "motion", "video": "motion", "audio": "voice",
}
EXPORT_ROLES = {
    "identity": "subject", "outfit": "outfit", "location": "location", "style": "style", "object": "item",
    "motion": "motion", "voice": "audio",
}
_KIND_ROLES = {"image": "identity", "video": "motion", "audio": "voice"}


def bexplains_root() -> str:
    import folder_paths

    return os.path.join(folder_paths.models_dir, "refpacks")


def _path(name: str) -> str:
    text = str(name or "").replace("\\", "/").strip()
    if not text or text.startswith("/") or ":" in text or ".." in text.split("/"):
        raise ValueError("Choose a BExplains file inside models/refpacks.")
    path = os.path.join(bexplains_root(), text)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"BExplains RefPack '{text}' was not found in models/refpacks.")
    return path


def _groups(path: str) -> List[Dict[str, Any]]:
    """The groups of a bundle, or the one group a single pack is. Each entry still names its tensors."""
    header = _read_safetensors_header(path)
    bundle = metadata_from_header(header, BUNDLE_META_KEY)
    if bundle is not None:
        stored = (bundle.get("references") or {}).get("groups")
        groups = [group for group in stored or [] if isinstance(group, dict)]
    else:
        pack = metadata_from_header(header, PACK_META_KEY)
        if pack is None:
            raise ValueError(f"'{os.path.basename(path)}' is not a BExplains RefPack.")
        groups = [{"role": "", "name": pack.get("name"), "entries": pack.get("entries")}]
    result = []
    for group in groups:
        entries = []
        for entry in group.get("entries") or []:
            kind = str(entry.get("kind") or "")
            key = entry.get("audio_latent_key" if kind == "audio" else "latent_key")
            tensor = header.get(key) if isinstance(key, str) else None
            shape = tensor.get("shape") if isinstance(tensor, dict) else None
            if not isinstance(shape, list):
                break
            if len(shape) == 4 and kind != "audio":
                shape = [shape[0], shape[1], 1, shape[2], shape[3]]
            if kind not in _KIND_ROLES or not valid_member_shape(kind, shape):
                break
            entries.append({"kind": kind, "key": key, "shape": shape})
        else:
            if not entries:
                continue
            role = PART_ROLES.get(str(group.get("role") or ""), _KIND_ROLES[entries[0]["kind"]])
            result.append({"name": str(group.get("name") or "Part"), "role": role, "entries": entries})
    return result


def list_bexplains() -> List[Dict[str, Any]]:
    """Every BExplains pack and bundle that holds MiniMax H3 references, with what each group would become."""
    root = bexplains_root()
    found = []
    for directory, _subdirs, files in os.walk(root):
        for filename in sorted(files):
            if not filename.endswith(".safetensors"):
                continue
            path = os.path.join(directory, filename)
            try:
                groups = _groups(path)
            except (OSError, ValueError, TypeError, AttributeError):
                continue
            if not groups:
                continue
            found.append({
                "file": os.path.relpath(path, root).replace("\\", "/"), "bundle": filename.endswith(BUNDLE_SUFFIX),
                "groups": [{"index": index, "name": group["name"], "role": group["role"],
                            "kind": group["entries"][0]["kind"], "count": len(group["entries"])}
                           for index, group in enumerate(groups)],
            })
    return sorted(found, key=lambda item: item["file"].lower())


def bexplains_members(name: str, group: int = 0) -> List[Member]:
    """One group of a BExplains file as RefPack members."""
    from safetensors import safe_open

    path = _path(name)
    groups = _groups(path)
    if not 0 <= group < len(groups):
        raise ValueError(f"'{name}' has no group {group}.")
    members = []
    with safe_open(path, framework="pt", device="cpu") as handle:
        for number, entry in enumerate(groups[group]["entries"], start=1):
            latent = handle.get_tensor(entry["key"]).clone()
            if entry["kind"] != "audio" and latent.ndim == 4:
                latent = latent.unsqueeze(2)
            meta = {
                "name": f"{groups[group]['name']} {number}", "kind": entry["kind"], "mode": "encode",
                "source": entry["kind"], "tags": ["bexplains"], "sample_rate": 32000,
            }
            members.append(Member(meta, latent))
    return members


def export_bundle(pack_name: str, filename: str = "", overwrite: bool = False, vae: Optional[Any] = None) -> Dict[str, Any]:
    """Save a RefPack as a BExplains bundle in ``models/refpacks/references``. Decodes on the GPU."""
    from safetensors import safe_open

    from .refpack_format import BUNDLE_META_KEY as REFMOD_META_KEY
    from .refpack_library import find_pack

    try:
        from bexplains_refpacks.core import FORMAT, VERSION, add_pack
        from bexplains_refpacks.storage import save_references
    except ImportError as exc:
        raise RuntimeError("Exporting needs the ComfyUI-RefPacks custom node (BExplains) to be installed.") from exc
    entry = find_pack(pack_name)
    if not entry:
        raise ValueError(f"No RefPack named '{pack_name}'.")
    stem = os.path.basename(str(filename or entry["stem"]).replace("\\", "/")).removesuffix(BUNDLE_SUFFIX).strip(" .")
    if not stem:
        raise ValueError("Enter a name for the BExplains bundle.")
    destination = os.path.join(bexplains_root(), "references", stem + BUNDLE_SUFFIX)
    if os.path.isfile(destination) and not overwrite:
        raise ValueError(f"{stem} already exists in models/refpacks/references. Allow overwrite to replace it.")
    if vae is None:
        from .refmod_studio import _load_video_vae

        vae = _load_video_vae()
    bundle = json.loads(_read_safetensors_header(entry["path"])["__metadata__"][REFMOD_META_KEY])
    references = None
    with safe_open(entry["path"], framework="pt", device="cpu") as handle:
        for part in entry["parts"]:
            entries = []
            for index in part["members"]:
                latent = handle.get_tensor(f"ref_{index}").float().clone()
                meta = bundle["members"][index]
                entries.append(_export_entry(part["kind"], latent, meta, vae))
            pictures = part["kind"] == "image"
            pack = {"format": FORMAT, "version": VERSION, "name": part["label"],
                    "target": "h3" if pictures else "h3_video", "source_target": "h3_video", "entries": entries}
            references = add_pack(pack, references, EXPORT_ROLES[part["role"]], 0)
    save_references(references, destination, overwrite)
    print(f"[VRGDG RefPack] Exported {pack_name} to {destination}")
    return {"file": f"references/{stem}{BUNDLE_SUFFIX}", "parts": len(entry["parts"])}


def _export_entry(kind: str, latent: Any, meta: Dict[str, Any], vae: Any) -> Dict[str, Any]:
    if kind == "audio":
        return {"kind": "audio", "audio_latent": latent, "ref_audio_t": int(latent.shape[-1]),
                "duration_seconds": latent.shape[-1] / 40.0, "source_sample_rate": 32000,
                "vae_sample_rate": int(meta.get("sample_rate") or 32000)}
    pixels = vae.decode(latent)
    if pixels.ndim == 5:
        pixels = pixels.reshape(-1, *pixels.shape[-3:])
    pixels = pixels[..., :3].detach().cpu().float().clamp(0.0, 1.0)
    if kind == "image":
        return {"kind": "image", "latent": latent, "vision": pixels[:1].contiguous()}
    count = int(pixels.shape[0])
    picked = list(range(0, count, 12))
    return {"kind": "video", "latent": latent, "vision": pixels[picked].contiguous(),
            "timestamps": [index / 24.0 for index in picked], "frame_count": count, "fps": 24.0}
