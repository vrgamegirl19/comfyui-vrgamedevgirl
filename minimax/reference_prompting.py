"""What the prompt writer is told about each kind of reference in a scene.

Twin of ``web/music_video_builder/reference_prompting.mjs``: the browser and the agent API write the same words.
``tests/reference_prompting_cases.json`` holds the shared cases.

A writer names people and things by ``<Subject n>``, the n-th reference of the scene; the Builder swaps each for the
reference's own label afterwards. A pack's movement and voice are not subjects, so the writer is given their real
``<Video n>`` and ``<Audio n>`` labels.

Pure Python: no ComfyUI, torch or aiohttp imports.
"""

from typing import Any, Dict, List

# What each part of a pack is for and how a prompt uses it: (advice, example). Shown to people, agents and writers.
ROLE_GUIDE = {
    "identity": (
        "Who the character is. Name them with their label and give them their own actions. The pictures supply face, "
        "hair and body only: the scene decides pose, framing and background.",
        "<Picture 1> (Mara) walks toward the camera and looks up.",
    ),
    "outfit": (
        "Clothes, never a person. Write the character wearing it in every shot they appear in, or with several outfits "
        "on, one at a time, changing where the scene says. It has no face, action or place of its own.",
        "<Picture 1> (Mara), wearing <Picture 2> (Mara's Red coat), crosses the street.",
    ),
    "location": (
        "The setting. Place the action inside it. The scene decides the camera and framing, and it is never a person.",
        "<Picture 1> (Mara) waits under the lamps of <Picture 2> (Old station).",
    ),
    "style": (
        "A look only: colours, light, medium and texture for the whole scene. It adds no people, objects or places.",
        "The whole shot is rendered in the style of <Picture 2> (Neon noir).",
    ),
    "object": (
        "A thing in the scene. Say who holds, uses or stands beside it. It never acts on its own.",
        "<Picture 1> (Mara) lifts <Picture 2> (Mara's Lantern) to see ahead.",
    ),
    "motion": (
        "Movement only. Say once who performs it. Describe that person from their own pictures, never from the video.",
        "<Picture 1> (Mara) performs the movement shown in <Video 1>.",
    ),
    "voice": (
        "How the character sounds. Say once whose voice it is. It is not the soundtrack: never ask for its words or "
        "music to be played.",
        "<Picture 1> (Mara) has the voice heard in <Audio 2>.",
    ),
}

WARDROBE_HEADER = (
    "WARDROBE, OBJECTS AND PROPS — MANDATORY: These labels are things, not people. Never give one a face, a pose, an "
    "action, dialogue or a will of its own, and never list one among the people in a shot. The name in parentheses "
    "says what each thing is: use it as exactly that kind of thing, the way it is normally worn, held, used or placed."
)
PACK_HEADER = (
    "REFPACK REFERENCES — MANDATORY: Use each of these only for what it is. For a person or a thing write its "
    "<Subject n> label. For movement and voice write the <Video n> or <Audio n> label shown."
)
SUBJECT_LABELS_NOTE = (
    "Never write <Picture n> or <Video n> for a person or a thing: the Builder puts each reference's own label in."
)


def _text(value: Any) -> str:
    return str(value if value is not None else "").strip()


def subject_labels_line(labels: List[str]) -> str:
    """The labels a RefMod scene's writer may use."""
    return f"Available reference labels: {', '.join(labels)}. {SUBJECT_LABELS_NOTE} Do not define labels in the shot text."


def wardrobe_block(things: List[Dict[str, Any]], cast: List[Dict[str, Any]]) -> str:
    """How clothing, objects, props and vehicles appear. Empty when the scene has none.

    ``things``: ``{"label", "name", "kind": "clothing"|"object", "reference_type", "wears"}``.
    ``cast``: ``{"label", "card_id"}`` of the people and creatures, first one first.
    """
    if not things:
        return ""
    main = cast[0]["label"] if cast else "the main character"

    def named(thing: Dict[str, Any]) -> str:
        return f"{thing['label']} ({_text(thing.get('name')) or 'reference'})"

    def wearer_of(thing: Dict[str, Any]) -> str:
        return next((person["label"] for person in cast
                     if _text(thing.get("wears")) and person.get("card_id") == thing.get("wears")), main)

    outfits: Dict[str, List[str]] = {}
    for thing in things:
        if thing.get("kind") == "clothing":
            outfits.setdefault(wearer_of(thing), []).append(named(thing))
    lines = [WARDROBE_HEADER]
    for thing in things:
        name = _text(thing.get("name"))
        label = named(thing)
        wearer = wearer_of(thing)
        if thing.get("kind") == "clothing":
            worn = outfits[wearer]
            if len(worn) == 1:
                lines.append(f"- {label} is clothing worn by {wearer}: write {wearer} wearing it in every shot where "
                             f"{wearer} appears.")
            elif label == worn[0]:
                # Several outfits of one person are one rule, in the place of the first.
                lines.append(f"- {', '.join(worn[:-1])} and {worn[-1]} are different outfits of {wearer}, worn one at "
                             f"a time and never together: write {wearer} in {worn[0]} at the start and change only "
                             "where the scene directions say, in the order they give. Every shot where "
                             f"{wearer} appears says which one outfit {wearer} wears and names its main garments and colours "
                             "from its details or picture, which overrides any rule against describing clothing. Where the "
                             "outfit changes, write that it changes instantly to the new outfit, name the new garments and "
                             "colours, and say that they completely replace the earlier ones, naming those too. Word this "
                             "positively, because a sentence with \"no\" or \"not\" is removed.")
        elif thing.get("reference_type") == "vehicle":
            lines.append(f"- {label} is a vehicle ({name or 'item'}): show {main} driving it, or standing in front of "
                         "or beside it.")
        elif thing.get("reference_type") == "prop":
            lines.append(f"- {label} is a prop ({name or 'item'}) that is part of the set: place it where it naturally "
                         "belongs in the scene and stage the action around it. Nobody needs to hold it, and it stays "
                         "where it is unless a person moves it.")
        else:
            lines.append(f"- {label} is an object ({name or 'item'}) used by {wearer}: show {wearer} holding and using "
                         f"it the way it is normally used, in the shots where {wearer} appears.")
    return "\n".join(lines)


def pack_block(items: List[Dict[str, Any]], scene_audio: bool) -> str:
    """The rules for a scene's RefPack parts and any style reference, plus each pack author's notes.

    ``items`` are the scene's labelled references in render order, movement and voice last. ``scene_audio`` says the
    render already has a soundtrack as ``<Audio 1>``. Empty when there is nothing to say.
    """
    tags = {id(item): f"<Subject {number}>" for number, item in enumerate(items, start=1)}
    people = [item for item in items if item.get("category") in ("character", "extra")]

    def owner_of(item: Dict[str, Any]) -> str:
        owner = next((p for p in people if _text(item.get("wears")) and p.get("card_id") == item.get("wears")), None)
        owner = owner or next((p for p in people if p.get("category") == "character"), None)
        return tags[id(owner)] if owner else "the performer"

    lines: List[str] = []
    for item in items:
        if not item.get("label"):
            continue
        category, packed = item.get("category"), bool(item.get("pack"))
        named = f"{tags[id(item)]} ({item.get('name')})"
        if category == "style":
            lines.append(f"- {named} is a look only: colours, light, medium and texture for the whole scene. Say once "
                         f"that the shot is rendered in the style of {tags[id(item)]}. Never put people, objects or "
                         "places from it into the scene, and never list it among the people.")
        elif category == "background" and packed:
            lines.append(f"- {named} is the setting: place the action inside it. Choose the camera and framing from the "
                         "scene directions, not from the reference. It is not a person.")
        elif category == "motion" and item.get("pose"):
            mover = owner_of(item)
            lines.append(f"- {item['label']} is the choreography and alone decides how {mover}'s body moves, overriding "
                         f"the action, motion energy and acting rules for the body: write once, as the whole action, that "
                         f"{mover} performs exactly the movement of {item['label']} from the first frame to the last. Add "
                         f"nothing about what {mover}'s head, shoulders, torso, arms, hips, legs, feet or weight do, or how "
                         "fast or strong it is. Acting covers brows, eyes and mouth only. Unless the scene directions "
                         f"ask for a camera move, open with a still full-body wide shot that holds {mover} from head to "
                         "feet, overriding the camera movement rules. Word every sentence positively, because a sentence "
                         "with \"no\" or \"not\" is removed. Never mention a stick figure, a pose video, lines or a black background, and add no "
                         "spoken or sung lines of your own.")
        elif category == "motion":
            mover = owner_of(item)
            lines.append(f"- {item['label']} is movement only: write once that {mover} performs the movement shown in "
                         f"{item['label']}. Do not describe the person, clothes or place in that video.")
        elif category == "voice":
            speaker = owner_of(item)
            soundtrack = " <Audio 1> stays the only soundtrack." if scene_audio else ""
            lines.append(f"- {item['label']} is how {speaker} sounds: write once that {speaker} has the voice heard in "
                         f"{item['label']}. Never ask for its words or music to be played.{soundtrack}")
        # A pose clip is the whole description of its movement: words about it would compete with it.
        if packed and category in ("clothing", "object", "background", "style", "motion", "voice") and not item.get("pose"):
            detail = _text(item.get("description"))
            if detail:
                subject = item["label"] if category in ("motion", "voice") else named
                lines.append(f"- {subject} details: {detail}")
    seen = set()
    for item in items:
        notes = _text(item.get("pack_notes"))
        owner = _text(item.get("pack_owner"))
        if item.get("label") and notes and (owner, notes) not in seen:
            seen.add((owner, notes))
            lines.append(f"- Notes from the author of the {owner} pack (follow them): {notes}")
    return "\n".join([PACK_HEADER, *lines]) if lines else ""


def writer_blocks(items: List[Dict[str, Any]], scene_audio: bool) -> List[str]:
    """The wardrobe and RefPack blocks for a RefMod scene's writer task."""
    tagged = [(f"<Subject {number}>", item) for number, item in enumerate(items, start=1)]
    cast = [{"label": tag, "card_id": item.get("card_id")} for tag, item in tagged
            if item.get("category") in ("character", "extra")]
    things = [{"label": tag, "name": item.get("name"), "kind": item.get("category"),
               "reference_type": item.get("reference_type"), "wears": item.get("wears")}
              for tag, item in tagged if item.get("category") in ("clothing", "object")]
    return [block for block in (wardrobe_block(things, cast), pack_block(items, scene_audio)) if block]
