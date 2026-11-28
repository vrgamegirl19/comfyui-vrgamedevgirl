"""Build a RefPack from saved RefMods, parts of other packs, and new pictures, video or audio.

Existing RefMods and pack parts are copied tensor for tensor, so nothing is encoded again and no GPU is needed.
A RefMod made from several pictures is split back into one member per picture. New media is encoded by a ``media``
object (:class:`refpack_media.MediaEncoder` by default), which uses the RefMod pack's own extract nodes.
"""

import json
import os
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple

from .refmod_picker import _find_refmod_file, _read_safetensors_header
from .refpack_format import (
    BUNDLE_FORMAT_VERSION, BUNDLE_META_KEY, PACK_FOLDER, PACK_FORMAT, PACK_META_KEY, PACK_VERSION, MAX_MEMBERS,
    ROLE_KINDS, is_picture_stack, metadata_from_header, normalize_spec, pack_name, valid_member_shape,
)
from .refpack_library import PREVIEW_SUFFIX, find_pack, writable_root

# The concept type a copied or new member gets from the part it belongs to, so the RefMod pack's own tools read it.
_ROLE_CONCEPTS = {
    "identity": "identity", "outfit": "clothing", "location": "background", "style": "style", "object": "generic",
    "motion": "pose_motion", "voice": "voice",
}
_AUDIO_CONCEPTS = ("voice", "singing", "music_style", "sound_fx", "ambience")

_build_lock = threading.Lock()


class PackExistsError(ValueError):
    """A pack with this name is already saved and the request did not allow replacing it."""

    def __init__(self, path: str):
        super().__init__(f"A RefPack already exists at {path}.")
        self.path = path


class Member:
    """One reference of a pack: its RefMod metadata and its latent tensor. ``pose`` marks a stick-figure video."""

    def __init__(self, meta: Dict[str, Any], latent: Any, pose: bool = False):
        self.meta = meta
        self.latent = latent
        self.pose = pose

    @property
    def kind(self) -> str:
        return str(self.meta.get("kind") or "")


def _load_tensor(path: str, key: str) -> Any:
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as handle:
        return handle.get_tensor(key).clone()


def _preview_beside(path: str) -> Optional[str]:
    preview = os.path.splitext(path)[0] + PREVIEW_SUFFIX
    return preview if os.path.isfile(preview) else None


def refmod_members(name: str) -> Tuple[List[Member], Optional[str]]:
    """The members one saved RefMod gives a pack, and its preview. A picture stack gives one member per picture."""
    path = _find_refmod_file(name)
    header = _read_safetensors_header(path)
    meta = metadata_from_header(header, BUNDLE_META_KEY) or metadata_from_header(header, "audio_refmod_meta")
    if not meta:
        raise ValueError(f"'{name}' is not a RefMod.")
    if meta.get("kind") == "bundle":
        raise ValueError(f"'{name}' is a RefPack or bundle. Copy one of its parts instead of the whole file.")
    latent = _load_tensor(path, "latent")
    kind = str(meta.get("kind") or "")
    if not valid_member_shape(kind, list(latent.shape)):
        raise ValueError(f"'{name}' has a tensor layout a RefPack cannot hold: {tuple(latent.shape)}.")
    if is_picture_stack(meta) and latent.shape[2] > 1:
        members = []
        for index in range(latent.shape[2]):
            picture = {**meta, "name": f"{meta.get('name') or name} {index + 1}", "kind": "image", "latent_t": 1,
                       "source": "image"}
            members.append(Member(picture, latent[:, :, index:index + 1].contiguous().clone()))
        return members, _preview_beside(path)
    return [Member(dict(meta), latent)], _preview_beside(path)


def pack_part_members(name: str, part_id: str) -> Tuple[List[Member], Optional[str]]:
    """The members of one part of a saved pack, and that pack's preview."""
    entry = find_pack(name)
    if not entry:
        raise ValueError(f"No RefPack named '{name}'.")
    part = next((item for item in entry["parts"] if item["id"] == part_id), None)
    if part is None:
        raise ValueError(f"RefPack '{name}' has no part named '{part_id}'.")
    header = _read_safetensors_header(entry["path"])
    bundle = metadata_from_header(header, BUNDLE_META_KEY) or {}
    metas = bundle.get("members") or []
    members = [Member(dict(metas[i]), _load_tensor(entry["path"], f"ref_{i}"), bool(part.get("pose")))
               for i in part["members"]]
    return members, _preview_beside(entry["path"])


def _finish_member(member: Member, name: str, role: str, description: str) -> Member:
    meta = dict(member.meta)
    concept = str(meta.get("concept_type") or "")
    if role == "voice":
        concept = concept if concept in _AUDIO_CONCEPTS else "voice"
    elif not (role == "outfit" and concept.startswith("clothing")):
        concept = _ROLE_CONCEPTS[role]
    latent = member.latent.detach().cpu().contiguous()
    meta.update(name=name, concept_type=concept, description=description, _format_version=4,
                sample_rate=int(meta.get("sample_rate") or 32000))
    meta.pop("refmod_config", None)
    if member.kind == "audio":
        meta.update(latent_t=int(latent.shape[-1]), latent_h=0, latent_w=0)
    else:
        meta.update(latent_t=int(latent.shape[2]), latent_h=int(latent.shape[3]), latent_w=int(latent.shape[4]))
    return Member(meta, latent, member.pose)


def write_pack_file(path: str, bundle: Dict[str, Any], pack: Dict[str, Any], members: List[Member]) -> None:
    """Write the bundle to a temporary file beside ``path`` and move it into place."""
    from safetensors.torch import save_file

    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".refpack-", suffix=".tmp", dir=directory)
    os.close(descriptor)
    try:
        save_file(
            {f"ref_{index}": member.latent for index, member in enumerate(members)}, temporary,
            metadata={BUNDLE_META_KEY: json.dumps(bundle), PACK_META_KEY: json.dumps(pack)},
        )
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _source_note(source: Dict[str, Any]) -> str:
    """Where a part came from, without local folder names: packs are shared."""
    if "refmod" in source:
        return f"refmod:{source['refmod']}"
    if "pack" in source:
        return f"pack:{source['pack']}#{source['part']}"
    if "bexplains" in source:
        return f"bexplains:{source['bexplains']}#{source['group']}"
    kind = next(key for key in ("image", "video", "audio") if key in source)
    return f"{kind}:{os.path.basename(str(source[kind]).replace(chr(92), '/'))}"


def build_pack(payload: Dict[str, Any], media: Any = None) -> Dict[str, Any]:
    """Create or replace one RefPack. Blocking: run it off the event loop. Returns the saved pack's library entry."""
    spec = normalize_spec(payload)
    name = pack_name(spec["type"], spec["name"])
    path = os.path.join(writable_root(), PACK_FOLDER, spec["type"], spec["name"] + ".safetensors")
    if os.path.isfile(path) and not spec["overwrite"]:
        raise PackExistsError(path)
    if not _build_lock.acquire(blocking=False):
        raise RuntimeError("A RefPack is already being created. Wait for it to finish.")
    try:
        members: List[Member] = []
        parts: List[Dict[str, Any]] = []
        previews: Dict[str, Any] = {}
        for part in spec["parts"]:
            collected: List[Member] = []
            for source in part["sources"]:
                if "refmod" in source:
                    found, preview = refmod_members(source["refmod"])
                elif "pack" in source:
                    found, preview = pack_part_members(source["pack"], source["part"])
                elif "bexplains" in source:
                    from .refpack_bexplains import bexplains_members

                    found, preview = bexplains_members(source["bexplains"], source["group"]), None
                else:
                    if media is None:
                        from .refpack_media import MediaEncoder

                        media = MediaEncoder(spec["quality"])
                    found, preview = media.encode(source, part["role"], part["label"])
                collected.extend(found)
                if preview is not None:
                    previews.setdefault(part["role"], preview)
            kinds = {member.kind for member in collected}
            if len(kinds) != 1:
                raise ValueError(
                    f"Part '{part['label']}' mixes {', '.join(sorted(kinds))}. Put each kind in its own part.")
            if not kinds <= set(ROLE_KINDS[part["role"]]):
                raise ValueError(f"Part '{part['label']}': a {part['role']} part cannot hold {kinds.pop()} references.")
            indices = []
            for number, member in enumerate(collected, start=1):
                suffix = f" {number}" if len(collected) > 1 else ""
                indices.append(len(members))
                members.append(_finish_member(
                    member, f"{spec['name']} - {part['id']}{suffix}", part["role"], part["description"]))
            parts.append({
                "id": part["id"], "role": part["role"], "label": part["label"], "description": part["description"],
                "default": part["default"], "members": indices,
                "from": [_source_note(source) for source in part["sources"]],
                **({"pose": True} if any(member.pose for member in collected) else {}),
            })
        if len(members) > MAX_MEMBERS:
            raise ValueError(f"A RefPack can hold at most {MAX_MEMBERS} references.")
        bundle = {"_format_version": BUNDLE_FORMAT_VERSION, "kind": "bundle", "name": spec["name"],
                  "members": [member.meta for member in members]}
        pack = {"format": PACK_FORMAT, "version": PACK_VERSION, "name": spec["name"], "type": spec["type"],
                "description": spec["description"], "prompt_notes": spec["prompt_notes"], "parts": parts}
        # Read the preview before the file is replaced: an edit may copy its preview from the pack it overwrites.
        preview_bytes = _preview_bytes(previews, parts)
        write_pack_file(path, bundle, pack, members)
        _write_preview(path, preview_bytes)
    finally:
        _build_lock.release()
    entry = find_pack(name)
    if not entry:
        raise RuntimeError(f"The RefPack was written to {path} but could not be read back.")
    print(f"[VRGDG RefPack] Saved {name}: {len(parts)} part(s), {len(members)} reference(s)")
    return entry


def _preview_bytes(previews: Dict[str, Any], parts: List[Dict[str, Any]]) -> Optional[bytes]:
    """PNG bytes of the preview: the first part's role that has a picture. Sources give a file path or a PIL image."""
    for part in parts:
        preview = previews.get(part["role"])
        if preview is None:
            continue
        if isinstance(preview, str):
            with open(preview, "rb") as handle:
                return handle.read()
        import io

        from .refmod_library import PREVIEW_MAX_SIDE

        image = preview.convert("RGB")
        image.thumbnail((PREVIEW_MAX_SIDE, PREVIEW_MAX_SIDE))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        return buffer.getvalue()
    return None


def _write_preview(path: str, data: Optional[bytes]) -> None:
    from ..core.atomic_write import atomic_write_bytes

    preview = os.path.splitext(path)[0] + PREVIEW_SUFFIX
    if data is None:
        if os.path.isfile(preview):
            os.remove(preview)
        return
    atomic_write_bytes(preview, data)
