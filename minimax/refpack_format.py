"""The RefPack file format: one RefMod bundle that carries a character, place or style with all its parts.

A RefPack is an ordinary ComfyUI-MiniMaxH3Mod bundle (``refmod_meta`` with ``_format_version`` 5 and tensors
``ref_0`` ... ``ref_N``), so the RefMod pack's own loader can open it. One extra header entry, ``vrgdg_refpack``,
says what the bundle is: its type, and named parts (the face, an outfit, a voice ...) that each point at some of the
bundle's members. A part is the unit a scene turns on or off, and counts as one scene reference.

Pure Python: no ComfyUI, torch or aiohttp imports. Everything here works from a safetensors header.
"""

import json
import re
from typing import Any, Dict, List, Optional

from .reference_prompting import ROLE_GUIDE

BUNDLE_META_KEY = "refmod_meta"
PACK_META_KEY = "vrgdg_refpack"
PACK_FORMAT = "vrgdg.refpack"
PACK_VERSION = 1
BUNDLE_FORMAT_VERSION = 5
PACK_FOLDER = "packs"
MAX_MEMBERS = 256
MAX_PARTS = 32

# What a part is for, and which member kinds it may hold.
ROLE_KINDS = {
    "identity": ("image", "video"),
    "outfit": ("image", "video"),
    "location": ("image", "video"),
    "style": ("image", "video"),
    "object": ("image", "video"),
    "motion": ("video",),
    "voice": ("audio",),
}
ROLES = tuple(ROLE_KINDS)

PACK_TYPES = ("character", "creature", "location", "outfit", "style", "object", "prop", "vehicle", "motion", "voice")
# The role that makes a pack what its type says it is.
TYPE_MAIN_ROLE = {
    "character": "identity", "creature": "identity", "location": "location", "outfit": "outfit", "style": "style",
    "object": "object", "prop": "object", "vehicle": "object", "motion": "motion", "voice": "voice",
}
# Short words the pickers and shared listings show for a pack's parts.
ROLE_FEATURES = {
    "identity": "face and body", "outfit": "outfits", "location": "location", "style": "style", "object": "object",
    "motion": "motion", "voice": "voice",
}
# What a RefMod's concept type becomes when a plain bundle (no pack header) is read as a pack.
# What the prompt guide adds for a motion part saved as a pose.
POSE_ADVICE = (
    "This is a pose video (a stick figure): copy its movement only, "
    "and never show a stick figure.")
_CONCEPT_ROLES = {
    "identity": "identity", "clothing": "outfit", "clothing_men": "outfit", "clothing_women": "outfit",
    "background": "location", "style": "style", "pose_motion": "motion", "voice": "voice", "singing": "voice",
    "music_style": "voice", "sound_fx": "voice", "ambience": "voice",
}


def _text(value: Any) -> str:
    return str(value if value is not None else "").strip()


def video_frames(latent_t: int) -> int:
    """The frames at 24 fps a video latent of this length was made from (H3 clips are 5 + 17 n frames)."""
    return 1 if latent_t <= 1 else max(latent_t - 2, 0) // 5 * 17 + 5


def clean_name(name: Any) -> str:
    """A pack's file name: no path separators or characters Windows refuses."""
    text = _text(name)
    for char in '\\/:*?"<>|\x00':
        text = text.replace(char, "_")
    text = text.strip(" .")[:80].strip(" .")
    if not text:
        raise ValueError("Enter a name for the RefPack.")
    return text


def part_id(label: str, taken: List[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:40] or "part"
    candidate, number = base, 2
    while candidate in taken:
        candidate = f"{base}-{number}"
        number += 1
    return candidate


def pack_name(pack_type: str, stem: str) -> str:
    """The library name of a pack: its path below the RefMod folder, without the extension."""
    return f"{PACK_FOLDER}/{pack_type}/{stem}"


def member_tokens(kind: str, shape: List[int]) -> int:
    """H3 tokens of one member from its tensor shape: ``[1,24,T,H,W]`` visual or ``[1,32,2,T]`` audio."""
    if kind == "audio":
        return int(shape[-1]) * 2
    return int(shape[2]) * (int(shape[3]) // 2) * (int(shape[4]) // 2)


def valid_member_shape(kind: str, shape: List[int]) -> bool:
    if kind == "audio":
        return len(shape) == 4 and list(shape[:3]) == [1, 32, 2] and shape[3] > 0
    if len(shape) != 5 or list(shape[:2]) != [1, 24] or min(shape[2:]) < 1 or shape[3] % 2 or shape[4] % 2:
        return False
    return kind == "video" or shape[2] == 1


def is_picture_stack(meta: Dict[str, Any]) -> bool:
    """True for a RefMod made from several separate pictures.

    RefMods Studio encodes each picture on its own and joins the latents along time, but saves the result as a
    "video". Splitting it back along time returns the original picture latents unchanged.
    """
    if _text(meta.get("kind")) != "video" or _text(meta.get("source")) != "stack":
        return False
    if _text(meta.get("mode")) not in ("encode", "full"):
        return False
    counts = [str(tag) for tag in (meta.get("tags") or [])]
    has_pictures = any(re.match(r"^[1-9]\d* img, 0 vid$", tag) for tag in counts)
    return has_pictures and not any(tag.startswith("merged") for tag in counts)


def normalize_spec(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Check a create request and return it in one shape. Raises ``ValueError`` with a message the UI can show.

    ``{"name", "type", "description", "prompt_notes", "overwrite", "quality",
    "parts": [{"id"?, "role", "label", "description", "default", "sources": [source, ...]}]}``

    A source is one of ``{"refmod": name}``, ``{"pack": name, "part": id}``, ``{"bexplains": file, "group"?: n}``,
    ``{"image": path, "crop"?: [x0,y0,x1,y1]}``, ``{"video": path, "pose"?: true}`` or
    ``{"audio": path, "start"?: seconds, "seconds"?: seconds}``. ``pose`` saves a motion clip as a stick-figure video.
    """
    if not isinstance(payload, dict):
        raise ValueError("The RefPack request must be an object.")
    pack_type = _text(payload.get("type")).lower()
    if pack_type not in PACK_TYPES:
        raise ValueError(f"Pack type must be one of: {', '.join(PACK_TYPES)}.")
    name = clean_name(payload.get("name"))
    raw_parts = payload.get("parts")
    if not isinstance(raw_parts, list) or not raw_parts:
        raise ValueError("Add at least one part to the RefPack.")
    if len(raw_parts) > MAX_PARTS:
        raise ValueError(f"A RefPack can hold at most {MAX_PARTS} parts.")
    parts: List[Dict[str, Any]] = []
    taken: List[str] = []
    for position, raw in enumerate(raw_parts, start=1):
        if not isinstance(raw, dict):
            raise ValueError(f"Part {position} is not an object.")
        role = _text(raw.get("role")).lower()
        if role not in ROLE_KINDS:
            raise ValueError(f"Part {position}: role must be one of: {', '.join(ROLES)}.")
        label = _text(raw.get("label"))[:80] or ROLE_FEATURES[role].capitalize()
        wanted = _text(raw.get("id"))
        identifier = part_id(wanted or label, taken)
        taken.append(identifier)
        sources = raw.get("sources")
        if not isinstance(sources, list) or not sources:
            raise ValueError(f"Part '{label}' needs at least one source.")
        parts.append({
            "id": identifier, "role": role, "label": label, "description": _text(raw.get("description"))[:1000],
            "default": raw.get("default") is not False,
            "sources": [_normalize_source(source, role, label) for source in sources],
        })
    main_role = TYPE_MAIN_ROLE[pack_type]
    if not any(part["role"] == main_role for part in parts):
        raise ValueError(f"A {pack_type} pack needs at least one '{main_role}' part.")
    _default_parts(parts, raw_parts, main_role)
    return {
        "name": name, "type": pack_type, "description": _text(payload.get("description"))[:2000],
        "prompt_notes": _text(payload.get("prompt_notes"))[:4000], "overwrite": bool(payload.get("overwrite")),
        "quality": _text(payload.get("quality")), "parts": parts,
    }


def _default_parts(parts: List[Dict[str, Any]], raw_parts: List[Any], main_role: str) -> None:
    """Which parts are on when the request does not say.

    Outfits are alternatives, so only the first one is on. A voice and a movement are chosen per scene, so they are off
    unless they are what the pack is (then the first one is on).
    """
    on: Dict[str, bool] = {}
    for part, raw in zip(parts, raw_parts):
        role = part["role"]
        if role not in ("outfit", "voice", "motion"):
            continue
        if "default" not in raw:
            part["default"] = not on.get(role) and (role == "outfit" or role == main_role)
        on[role] = on.get(role, False) or part["default"]


def _normalize_source(source: Any, role: str, label: str) -> Dict[str, Any]:
    if not isinstance(source, dict):
        raise ValueError(f"Part '{label}': every source must be an object.")
    if _text(source.get("refmod")):
        return {"refmod": _text(source.get("refmod"))}
    if _text(source.get("pack")):
        if not _text(source.get("part")):
            raise ValueError(f"Part '{label}': name the part to copy from pack '{source.get('pack')}'.")
        return {"pack": _text(source.get("pack")), "part": _text(source.get("part"))}
    if _text(source.get("bexplains")):
        group = source.get("group", 0)
        if not isinstance(group, int) or isinstance(group, bool) or group < 0:
            raise ValueError(f"Part '{label}': the BExplains group must be a whole number.")
        return {"bexplains": _text(source.get("bexplains")), "group": group}
    for media, kinds in (("image", ("image", "video")), ("video", ("video",)), ("audio", ("audio",))):
        path = _text(source.get(media))
        if not path:
            continue
        if not set(kinds) & set(ROLE_KINDS[role]):
            raise ValueError(f"Part '{label}': a {role} part cannot use {media} files.")
        result: Dict[str, Any] = {media: path}
        if media == "image" and source.get("crop") is not None:
            result["crop"] = source["crop"]
        if media == "video" and source.get("pose") is True:
            if role != "motion":
                raise ValueError(f"Part '{label}': only a motion part can turn a video into a pose.")
            result["pose"] = True
        if media == "audio":
            for key, low in (("start", 0.0), ("seconds", 0.1)):
                if source.get(key) is None:
                    continue
                try:
                    value = float(source[key])
                except (TypeError, ValueError):
                    raise ValueError(f"Part '{label}': audio {key} must be a number.")
                if not low <= value <= 36000:
                    raise ValueError(f"Part '{label}': audio {key} is out of range.")
                result[key] = value
        return result
    raise ValueError(f"Part '{label}': a source needs a refmod, pack, bexplains file, image, video or audio.")


def metadata_from_header(header: Dict[str, Any], key: str) -> Optional[Dict[str, Any]]:
    raw = (header.get("__metadata__") or {}).get(key)
    if raw is None:
        return None
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _plain_bundle_parts(members: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Parts for a bundle saved without a pack header (the RefMod pack's own Bundle Save): one per member."""
    parts: List[Dict[str, Any]] = []
    taken: List[str] = []
    outfits = 0
    for index, member in enumerate(members):
        kind = _text(member.get("kind"))
        role = "voice" if kind == "audio" else _CONCEPT_ROLES.get(_text(member.get("concept_type")), "object")
        if kind not in ROLE_KINDS[role]:
            role = "object" if kind != "audio" else "voice"
        label = _text(member.get("name")) or ROLE_FEATURES[role].capitalize()
        identifier = part_id(label, taken)
        taken.append(identifier)
        outfits += role == "outfit"
        parts.append({
            "id": identifier, "role": role, "label": label, "description": _text(member.get("description")),
            "default": role != "outfit" or outfits == 1, "members": [index],
        })
    return parts


def pack_entry(name: str, header: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A library entry for a pack from its safetensors header, or None when the file is not a usable pack."""
    bundle = metadata_from_header(header, BUNDLE_META_KEY)
    if not bundle or bundle.get("kind") != "bundle" or bundle.get("_format_version") != BUNDLE_FORMAT_VERSION:
        return None
    members = bundle.get("members")
    if not isinstance(members, list) or not members or len(members) > MAX_MEMBERS:
        return None
    tensors = []
    for index, member in enumerate(members):
        tensor = header.get(f"ref_{index}")
        if not isinstance(member, dict) or not isinstance(tensor, dict):
            return None
        shape = tensor.get("shape")
        kind = member.get("kind")
        if kind not in ("image", "video", "audio") or not isinstance(shape, list) or not valid_member_shape(kind, shape):
            return None
        tensors.append((kind, shape, member_tokens(kind, shape)))

    pack = metadata_from_header(header, PACK_META_KEY)
    if pack is not None and (pack.get("format") != PACK_FORMAT or pack.get("version") != PACK_VERSION):
        return None
    labelled = pack is not None
    raw_parts = pack.get("parts") if labelled else _plain_bundle_parts(members)
    if not isinstance(raw_parts, list) or not raw_parts:
        return None
    parts: List[Dict[str, Any]] = []
    for raw in raw_parts[:MAX_PARTS]:
        if not isinstance(raw, dict):
            return None
        role = _text(raw.get("role"))
        indices = raw.get("members")
        if role not in ROLE_KINDS or not isinstance(indices, list) or not indices:
            return None
        if any(not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(tensors) for i in indices):
            return None
        kinds = {tensors[i][0] for i in indices}
        if len(kinds) != 1 or not kinds <= set(ROLE_KINDS[role]):
            return None
        kind = kinds.pop()
        parts.append({
            "id": _text(raw.get("id")) or part_id(role, [p["id"] for p in parts]), "role": role,
            "label": _text(raw.get("label")) or ROLE_FEATURES[role].capitalize(),
            "description": _text(raw.get("description")), "default": raw.get("default") is not False,
            "kind": kind, "count": len(indices), "tokens": sum(tensors[i][2] for i in indices),
            "members": list(indices), **({"pose": True} if raw.get("pose") is True else {}),
            # How long a movement is, so a scene can be made as long as its clip.
            **({"frames": max(video_frames(tensors[i][1][2]) for i in indices)}
               if role == "motion" and kind == "video" else {}),
        })
    if len({part["id"] for part in parts}) != len(parts):
        return None
    stem = name.rsplit("/", 1)[-1]
    pack_type = _text((pack or {}).get("type"))
    if pack_type not in PACK_TYPES:
        first = parts[0]["role"]
        pack_type = next((t for t, role in TYPE_MAIN_ROLE.items() if role == first), "object")
    features = [ROLE_FEATURES[role] for role in ROLES if any(part["role"] == role for part in parts)]
    return {
        "name": name, "stem": stem, "pack_type": pack_type, "labelled": labelled,
        "title": _text((pack or {}).get("name")) or _text(bundle.get("name")) or stem,
        "description": _text((pack or {}).get("description")),
        "prompt_notes": _text((pack or {}).get("prompt_notes")),
        "parts": parts, "features": features, "members": len(tensors),
        "tokens": sum(part["tokens"] for part in parts if part["default"]),
        "all_tokens": sum(part["tokens"] for part in parts),
    }


def default_part_ids(entry: Dict[str, Any]) -> List[str]:
    return [part["id"] for part in entry.get("parts", []) if part.get("default")]


def selected_parts(entry: Dict[str, Any], wanted: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """The parts a scene uses, in pack order. ``None`` means the pack's defaults; unknown ids are an error."""
    chosen = default_part_ids(entry) if wanted is None else [_text(item) for item in wanted]
    known = {part["id"] for part in entry.get("parts", [])}
    missing = [item for item in chosen if item not in known]
    if missing:
        raise ValueError(f"RefPack '{entry.get('name')}' has no part named {', '.join(missing)}.")
    return [part for part in entry["parts"] if part["id"] in chosen]


def _label_list(labels: List[str]) -> str:
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]


def prompt_guide(entry: Dict[str, Any], labels_by_part: Optional[Dict[str, List[str]]] = None) -> str:
    """How to write a prompt that uses this pack, for people and agents.

    ``labels_by_part`` gives the real ``<Picture n>`` / ``<Video n>`` / ``<Audio n>`` labels of a scene. Without it the
    guide describes each part's kind instead.
    """
    title = entry.get("title") or entry.get("stem") or "Pack"
    lines = [f"{title} is a {entry.get('pack_type')} RefPack."]
    if entry.get("description"):
        lines.append(entry["description"])
    kinds = {"image": "picture", "video": "video", "audio": "audio clip"}
    for part in entry.get("parts", []):
        labels = (labels_by_part or {}).get(part["id"])
        if labels_by_part is not None and not labels:
            continue
        if labels:
            where = _label_list(labels)
        else:
            plural = "s" if part["count"] != 1 else ""
            where = f"{part['count']} {kinds[part['kind']]}{plural}" + ("" if part["default"] else ", off by default")
        line = f"- {part['label']} (part id \"{part['id']}\", {part['role']}): {where}."
        advice, example = ROLE_GUIDE[part["role"]]
        line += f" {advice} Example: \"{example}\""
        if part["role"] == "identity" and labels:
            line += f" This character's label is {labels[0]}."
        if part.get("pose"):
            line += f" {POSE_ADVICE}"
        if part.get("description"):
            line += f" Details: {part['description']}"
        lines.append(line)
    if entry.get("prompt_notes"):
        lines.append(f"Author's notes: {entry['prompt_notes']}")
    return "\n".join(lines)
