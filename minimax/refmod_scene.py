"""Which RefMods a scene uses, in what order, and the labels the text encoder will give them.

Python twin of ``refmod_labels.mjs`` in the Video Builder. The two must agree, because the prompt is written with
the browser's labels and the render must produce the same ones. ``tests/refmod_scene_cases.json`` holds the shared
test cases.

A RefMod reference is a Reference Builder card with ``source == "refmod"``. Its saved RefMod is named in
``card["refmod"]["name"]``. The Text Encode with RefMods node numbers visual mods per kind in loader order:
``<Picture n>`` for single-frame mods, ``<Video n>`` for mods with several frames, and ``<Audio n>`` for audio.
Mods with strength 0 are skipped and take no number.

A card whose ``refmod`` carries a ``pack`` names a RefPack. It gives one item per part the scene uses: the parts
that make up the card itself (a character's face) join into the card's own item, and every other part (an outfit, a
voice) is an item of its own with the id ``card id#part id``. A picture part takes one ``<Picture n>`` per picture.
The scene audio is always ``<Audio 1>``, so voice parts are numbered after it.

Pure Python: no ComfyUI, torch or aiohttp imports.
"""

import re
from typing import Any, Callable, Dict, List, Optional

from .refpack_format import TYPE_MAIN_ROLE
from .scene_inputs import (
    _builder,
    _extra_target_id,
    _forced_extra_keys,
    _split_ids,
    _subject_items_for_segment,
    _text,
    ordered_reference_items,
    scene_map_value,
)

KIND_LABELS = {"image": "Picture", "video": "Video", "audio": "Audio"}

# Order in a scene: characters, extras, clothing, objects, background, style, then a pack's movement and voice.
CATEGORY_RANK = {
    "character": 0, "extra": 1, "clothing": 2, "object": 3, "background": 4, "style": 5, "motion": 6, "voice": 7,
}
# What each part of a pack is in a scene when it is not part of the card itself: (category, reference type).
_PART_CATEGORIES = {
    "identity": ("character", "character"), "outfit": ("clothing", "outfit"), "location": ("background", "environment"),
    "style": ("style", "style"), "object": ("object", "object"), "motion": ("motion", "other"),
    "voice": ("voice", "other"),
}
_OBJECT_TYPES = ("object", "prop", "vehicle", "other")


def is_refmod_card(card: Any) -> bool:
    return (
        isinstance(card, dict)
        and _text(card.get("source")) == "refmod"
        and isinstance(card.get("refmod"), dict)
        and bool(_text(card["refmod"].get("name")))
    )


def card_category(card: Dict[str, Any], kind: str = "subject") -> str:
    """The ordering category of a card: character, extra, clothing, object, background or style."""
    if kind == "extra":
        return "extra"
    if kind == "location":
        return "background"
    reference_type = _text(card.get("reference_type")) or "character"
    # A creature is stored as a creature but acts in the scene like a character.
    if reference_type in ("character", "creature"):
        return "character"
    if reference_type == "outfit":
        return "clothing"
    if reference_type == "environment":
        return "background"
    if reference_type == "style":
        return "style"
    return "object"


def _strength(card: Dict[str, Any]) -> float:
    try:
        value = float(card["refmod"].get("strength", 1.0))
    except (TypeError, ValueError):
        return 1.0
    return min(1.0, max(0.0, value))


def _item(card: Dict[str, Any], kind: str) -> Dict[str, Any]:
    refmod = card["refmod"]
    return {
        "key": f"{kind}:{_text(card.get('id'))}",
        "card_id": _text(card.get("id")),
        "name": _text(card.get("name")) or _text(refmod.get("name")),
        "category": card_category(card, kind),
        "reference_type": _text(card.get("reference_type")) or ("environment" if kind == "location" else "character"),
        "mod_name": _text(refmod.get("name")),
        "kind": _text(refmod.get("kind")) or "video",
        "strength": _strength(card),
        "tokens": int(refmod.get("tokens") or 0),
        "description": _text(card.get("description")),
        "wears": _text(card.get("wears")),
    }


def pack_parts_for_card(card: Dict[str, Any], choices: Any = None) -> List[Dict[str, Any]]:
    """The parts of a pack card a scene uses, in pack order. Twin of ``packPartsForCard``.

    The scene's own choice (``choices[card id]``) wins, then the card's (``pack["on"]``), then the pack's defaults.
    """
    refmod = card.get("refmod") if isinstance(card.get("refmod"), dict) else {}
    pack = refmod.get("pack") if isinstance(refmod.get("pack"), dict) else {}
    parts = [p for p in pack.get("parts") or [] if isinstance(p, dict) and _text(p.get("id"))]
    chosen = choices.get(_text(card.get("id"))) if isinstance(choices, dict) else None
    if not isinstance(chosen, list):
        chosen = pack.get("on")
    if not isinstance(chosen, list):
        return [p for p in parts if p.get("default") is not False]
    wanted = {_text(item) for item in chosen}
    return [p for p in parts if _text(p.get("id")) in wanted]


def _pack_entry(base: Dict[str, Any], parts: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        **base, "pack": True, "parts": [_text(p["id"]) for p in parts],
        "kind": _text(parts[0].get("kind")) or "image",
        "count": sum(max(1, int(p.get("count") or 1)) for p in parts),
        "tokens": sum(int(p.get("tokens") or 0) for p in parts),
        **({"pose": True} if any(p.get("pose") is True for p in parts) else {}),
        **({"frames": max(int(p.get("frames") or 0) for p in parts)} if any(p.get("frames") for p in parts) else {}),
    }


def _pack_items(card: Dict[str, Any], kind: str, choices: Any) -> List[Dict[str, Any]]:
    pack = card["refmod"]["pack"]
    own = _item(card, kind)
    own.update(pack_owner=own["name"], pack_notes=_text(pack.get("notes")))
    main_role = TYPE_MAIN_ROLE.get(_text(pack.get("type")), "identity")
    parts = pack_parts_for_card(card, choices)
    main = [p for p in parts if _text(p.get("role")) == main_role]
    # Movement and voice packs are not a person or a thing, whatever type their card was given.
    if main_role in ("motion", "voice") and own["category"] != "extra":
        own["category"] = main_role
    items: List[Dict[str, Any]] = []
    if main:
        items.append(_pack_entry(own, [p for p in main if _text(p.get("kind")) == _text(main[0].get("kind"))]))
    person = own["category"] in ("character", "extra")
    for part in parts:
        role = _text(part.get("role"))
        if role == main_role or role not in _PART_CATEGORIES:
            continue
        category, reference_type = _PART_CATEGORIES[role]
        card_id = f"{own['card_id']}#{_text(part['id'])}"
        items.append(_pack_entry({
            **own, "key": f"{kind}:{card_id}", "card_id": card_id,
            "name": f"{own['name']}'s {_text(part.get('label')) or role}", "category": category,
            "reference_type": reference_type, "description": _text(part.get("description")),
            "wears": own["card_id"] if person else own["wears"],
        }, [part]))
    return items


def scene_subject_cards(segment: Dict[str, Any], subject_cards: List[Any]) -> List[Any]:
    """The subject cards a scene sends: none for a "no character present" scene. Twin of ``sceneSubjectCards``.

    ``_subject_items_for_segment`` (shared with the standard pipeline) still returns the project's first character
    for such a scene, so RefMod selection drops it here, like the browser does.
    """
    return [] if isinstance(segment, dict) and segment.get("no_character_present") else list(subject_cards or [])


def compose_items(
    subject_cards: List[Any],
    extra_cards: List[Any],
    location_card: Any,
    all_subjects: List[Any],
    override: Optional[Dict[str, Any]] = None,
    part_choices: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Turn the cards a scene uses into ordered RefMod items. Mirrors ``composeRefmodItems`` in refmod_labels.mjs.

    ``subject_cards``: the subject cards the scene maps to, in map order. ``extra_cards``: extras sent to MiniMax.
    ``location_card``: the scene's location card or None. ``all_subjects``: every subject card (clothing cards are
    found here). Clothing is used in a scene only when the scene selects it (it is one of ``subject_cards``). Its
    ``wears`` link says who wears it, which decides its place in the order, but never adds it to a scene by itself.
    ``override`` (``{character_id: clothing card id(s)}``, an empty string for none) is no longer set by any control.
    ``part_choices`` (``segment["scene_pack_parts"]``) names the parts a pack card uses in this scene.
    Cards that are not RefMods are ignored.
    """
    override = override if isinstance(override, dict) else {}
    items: List[Dict[str, Any]] = []
    seen = set()
    subjects = [s for s in all_subjects if isinstance(s, dict)]

    def add(card: Any, kind: str) -> None:
        if not is_refmod_card(card):
            return
        key = f"{kind}:{_text(card.get('id'))}"
        if key in seen:
            return
        seen.add(key)
        if isinstance(card["refmod"].get("pack"), dict):
            items.extend(_pack_items(card, kind, part_choices))
        else:
            items.append(_item(card, kind))

    for card in subject_cards:
        add(card, "subject")
    for card in extra_cards:
        add(card, "extra")

    for character_id in [i["card_id"] for i in items if i["category"] == "character"]:
        if character_id in override:
            chosen = set(_split_ids(override[character_id]))
            items = [i for i in items if not (i["category"] == "clothing" and i["wears"] == character_id and i["card_id"] not in chosen)]
            for card in subjects:
                if _text(card.get("id")) in chosen:
                    add(card, "subject")

    add(location_card, "location")
    return order_items(items)


def refmod_items_for_scene(session: Dict[str, Any], segment: Dict[str, Any], index: int) -> List[Dict[str, Any]]:
    """The scene's RefMod references in render order, with no labels yet.

    Selects cards with the same scene maps as the standard pipeline (``subject_scene_map``, ``extra_scene_map``,
    ``scene_map``), leaves out subjects when the scene has no character (:func:`scene_subject_cards`), then orders
    them with :func:`compose_items`.
    """
    refs = _builder(session)
    subjects = [s for s in (refs.get("subjects") or []) if isinstance(s, dict)]
    extras = {_text(e.get("id")): e for e in (refs.get("extra_subjects") or []) if isinstance(e, dict)}
    extra_cards = [extras[key.split(":", 1)[1]] for key in _forced_extra_keys(refs, segment, index) if key.split(":", 1)[1] in extras]
    location_id = _text(scene_map_value(refs.get("scene_map"), segment, index))
    location = next((l for l in (refs.get("locations") or []) if isinstance(l, dict) and _text(l.get("id")) == location_id), None) if location_id else None
    # A scene's clothing comes from its scene mapping and each clothing card's "worn by" link, which the scene's own
    # choice (``scene_item_users``) replaces. The old per-scene clothing choice (``refmod_clothing_override``) has no
    # control any more, so it is not applied.
    items = compose_items(
        scene_subject_cards(segment, _subject_items_for_segment(refs, segment, index)), extra_cards, location, subjects,
        part_choices=segment.get("scene_pack_parts") if isinstance(segment, dict) else None,
    )
    return apply_scene_item_users(items, segment.get("scene_item_users") if isinstance(segment, dict) else None)


def apply_scene_item_users(items: List[Dict[str, Any]], users: Any) -> List[Dict[str, Any]]:
    """Who wears or uses each piece of clothing or prop in one scene. Twin of ``applySceneItemUsers``.

    ``users`` is ``segment["scene_item_users"]``: ``{card id: character card id}``. A choice naming a character who
    is not in the scene is ignored.
    """
    chosen = users if isinstance(users, dict) else {}
    characters = {item["card_id"] for item in items if item["category"] == "character"}
    changed = []
    for item in items:
        user = _text(chosen.get(item["card_id"]))
        if item["category"] in ("clothing", "object") and user in characters:
            item = {**item, "wears": user}
        changed.append(item)
    return order_items(changed)


def order_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Stable order: category rank, then (for clothing) the position of the character who wears it."""
    characters = [item["card_id"] for item in items if item["category"] == "character"]

    def sort_key(pair):
        position, item = pair
        wearer = characters.index(item["wears"]) if item["category"] == "clothing" and item["wears"] in characters else len(characters)
        return (CATEGORY_RANK.get(item["category"], 3), wearer if item["category"] == "clothing" else 0, position)

    return [item for _, item in sorted(enumerate(items), key=sort_key)]


def assign_labels(items: List[Dict[str, Any]], include_audio: bool = False,
                  scene_audio: Optional[bool] = None) -> List[Dict[str, Any]]:
    """Add ``label`` (for example ``<Video 2>``) to each item the way Text Encode with RefMods numbers them.

    Items with strength 0 get an empty label. An item with several references (a pack's picture part) also gets
    ``labels``, one per reference. ``scene_audio`` says the render has the scene audio, which is ``<Audio 1>``, so
    voice items are numbered after it (it defaults to ``include_audio``). With ``include_audio`` an entry for the
    scene audio is appended, matching the mod the render adds.
    """
    if scene_audio is None:
        scene_audio = include_audio
    counters = {"image": 0, "video": 0, "audio": 1 if scene_audio else 0}
    labelled: List[Dict[str, Any]] = []
    for item in items:
        entry = dict(item)
        kind = entry.get("kind") if entry.get("kind") in ("image", "video", "audio") else "video"
        labels: List[str] = []
        if entry["strength"] > 0:
            for _ in range(max(1, int(entry.get("count") or 1))):
                counters[kind] += 1
                labels.append(f"<{KIND_LABELS[kind]} {counters[kind]}>")
        entry["label"] = labels[0] if labels else ""
        if entry.get("pack"):
            entry["labels"] = labels
        labelled.append(entry)
    if include_audio and scene_audio:
        labelled.append({
            "key": "audio:scene", "card_id": "", "name": "Scene audio", "category": "audio", "reference_type": "audio",
            "mod_name": "", "kind": "audio", "strength": 1.0, "tokens": 0, "description": "", "wears": "",
            "label": "<Audio 1>",
        })
    return labelled


def _sentence_for(item: Dict[str, Any], main: str, user: str) -> str:
    """The sentence that places a reference the writer never named, worded for what it is."""
    label, name, category = item["label"], item["name"], item["category"]
    if category == "background":
        return f"The setting is {label}."
    if category == "style":
        return f"The visual style follows {label}."
    if category == "voice":
        return f"{user} has the voice heard in {label}." if user else f"The voice in the scene is the one heard in {label}."
    if category == "motion":
        return f"{user} performs the movement shown in {label}." if user else f"The movement follows {label}."
    if category == "clothing":
        return f"{main} wears {label} ({name})." if main else f"{label} ({name}) is worn in the scene."
    if category == "object":
        reference_type = _text(item.get("reference_type"))
        if reference_type == "vehicle":
            return f"{main} stands beside {label} ({name})." if main else f"{label} ({name}) is parked in the scene."
        if reference_type == "prop":
            return f"{label} ({name}) stands in the scene as part of the set."
        return f"{user} holds {label} ({name})." if user else f"{label} ({name}) is placed in the scene."
    return f"{label} ({name}) is in the scene."


def _add_sentence(text: str, sentence: str, last: bool = False) -> str:
    """Put a sentence at the end of the first shot (or the last), or at the end of a prompt without shots."""
    shots = [match.start() for match in re.finditer(r"\[Shot \d+\]", text)]
    if not shots:
        return f"{text.rstrip()} {sentence}"
    start = shots[-1] if last else shots[0]
    # The last shot ends where the next section of an assembled prompt begins.
    following = re.search(r"\n\s*\n(?=[a-z_]+:\n)", text[start:])
    end = shots[1] if not last and len(shots) > 1 else (start + following.start() if following else len(text))
    block = text[start:end]
    trailing = block[len(block.rstrip()):]
    return f"{text[:start]}{block.rstrip()} {sentence}{trailing}{text[end:]}"


def attach_refmod_labels(prompt_text: Any, items: List[Dict[str, Any]]) -> str:
    """Put each reference's real label into a prompt written with ``<Subject n>`` tags. Twin of ``attachRefmodLabels``.

    ``<Subject n>`` is the n-th item. Text Encode with RefMods only binds a reference to the words around its own label,
    so every tag becomes ``<Video 1> (Darrel)``. A reference the text never names gets one sentence in the first shot.
    Running it again changes nothing.
    """
    text = str(prompt_text or "")
    labelled = [item for item in items if item.get("label")]
    if not labelled:
        return text
    positions = {id(item): index for index, item in enumerate(items, start=1)}
    for item in labelled:
        tag = re.escape(f"<Subject {positions[id(item)]}>")
        replacement = f"{item['label']} ({item['name']})"
        text = re.sub(tag + r"(?:\s*\([^)]*\))?", lambda _match: replacement, text)

    def named(card_id: str = "") -> str:
        found = next((c for c in labelled if c["category"] == "character" and (not card_id or c["card_id"] == card_id)), None)
        return f"{found['label']} ({found['name']})" if found else ""

    for item in [entry for entry in labelled if entry["label"] not in text]:
        wearer = next((c for c in labelled if c["card_id"] == item.get("wears") and c["label"] in text), None)
        # Somebody already shown in one outfit changes into the next; they never wear both.
        if item["category"] == "clothing" and wearer and any(
                other is not item and other["category"] == "clothing" and other.get("wears") == item.get("wears")
                and other["label"] in text for other in labelled):
            text = _add_sentence(text, f"Later in the scene, {wearer['label']} ({wearer['name']}) wears {item['label']} "
                                       f"({item['name']}) instead.", last=True)
            continue
        if item["category"] == "clothing" and wearer:
            at = text.index(wearer["label"]) + len(wearer["label"])
            name = re.match(r"\s*\([^)]*\)", text[at:])
            end = at + name.end() if name else at
            closing = "" if re.match(r"\s*[.,;]", text[end:]) else ","
            text = f"{text[:end]}, wearing {item['label']} ({item['name']}){closing}{text[end:]}"
            continue
        main = named()
        user = (named(item["wears"]) if item.get("wears") else "") or main
        text = _add_sentence(text, _sentence_for(item, main, user))
    # A pack part with several pictures names the others once, so every one of them is tied to what it shows.
    for item in labelled:
        others = [label for label in (item.get("labels") or [])[1:] if label not in text]
        if not others:
            continue
        listed = others[0] if len(others) == 1 else f"{', '.join(others[:-1])} and {others[-1]}"
        text = _add_sentence(text, f"{listed} also {'shows' if len(others) == 1 else 'show'} {item['name']}.")
    return text


def prompt_reference_items(
    session: Dict[str, Any], segment: Dict[str, Any], mode: str, index: int, audio_mode: str = "input_audio",
) -> Dict[str, Any]:
    """What the prompt writer is given for a scene: ``{"items", "refmod_items"}``.

    ``items`` are the reference images of the standard pipeline. In the RefMod pipeline they are the scene's RefMods in
    the same shape, in render order, and ``refmod_items`` holds every labelled reference (a pack's movement and voice
    are not subjects, so they are only in that list). Twin of ``miniMaxOrderedImageReferenceItemsForSegment``.
    """
    settings = session.get("minimax_h3_settings") if isinstance(session.get("minimax_h3_settings"), dict) else {}
    if _text(settings.get("pipeline")) != "refmod":
        return {"items": ordered_reference_items(session, segment, mode, index), "refmod_items": []}
    references = assign_labels(
        [i for i in refmod_items_for_scene(session, segment, index) if i["strength"] > 0],
        scene_audio=audio_mode != "built_in_audio")
    items = []
    for item in references:
        if item["category"] in ("motion", "voice"):
            continue
        name = f"{item['mod_name']}#{'+'.join(item['parts'])}" if item.get("pack") else item["mod_name"]
        kind = {"background": "location", "extra": "extra"}.get(item["category"], "subject")
        items.append({
            "key": item["key"], "kind": kind, "source_id": item["card_id"], "label": item["name"],
            "name": item["name"], "description": item["description"], "refmod": item,
            "image": {"path": f"refmod://{name}"},
        })
    return {"items": items, "refmod_items": references}


def enforce_cast_labels(shot_text: str, people: List[Dict[str, str]], garments: List[Dict[str, str]]) -> str:
    """Repair one shot before the RefMod labels are attached. Twin of ``enforceCastLabels`` in refmod_labels.mjs.

    A person named without their ``<Subject n>`` tag gets it, and a sentence in which a garment acts like a person is
    dropped. Quoted lyrics are left alone.
    """
    result = str(shot_text or "")

    def outside_quotes(value: str, change: Callable[[str], str]) -> str:
        chunks = re.split('(“[^”]*”|"[^"]*")', value)
        return "".join(chunk if position % 2 else change(chunk) for position, chunk in enumerate(chunks))

    for person in people:
        label, name = _text(person.get("label")), _text(person.get("name"))
        if not label or not name or label in result:
            continue
        pattern = re.compile(rf"\b{re.escape(name)}(?:\s*\(\s*{re.escape(name)}\s*\))?(?!\w)", re.IGNORECASE)
        seen: List[bool] = []

        def replace(_match: Any, label: str = label, name: str = name, seen: List[bool] = seen) -> str:
            seen.append(True)
            return f"{label} ({name})" if len(seen) == 1 else label

        result = outside_quotes(result, lambda chunk: pattern.sub(replace, chunk))
    doing = r"(?:remain|stand|sit|rest|stay|wait|watch|observ|look|lie|lean|hover|float|appear|is|are)\w*"
    for garment in garments:
        label, name = _text(garment.get("label")), _text(garment.get("name"))
        names = "|".join(re.escape(value) for value in (label, name) if value)
        if not names:
            continue
        result = re.sub(rf"(^|[.!?]\s+)(?:{names})(?:\s*\([^)]*\))?\s+{doing}\b[^.!?]*[.!?]\s*", r"\1", result,
                        flags=re.IGNORECASE)
        # A garment the writer still names ("wearing Warm Clothing") gets its tag.
        if label and name and label not in result:
            plain = re.compile(
                rf"(?<![\w(]){re.escape(name)}(?:\s*\(\s*{re.escape(name)}\s*\))?(?![\w)])", re.IGNORECASE)
            found = [False]

            def tag(chunk: str, plain: Any = plain, label: str = label, name: str = name, found: List[bool] = found) -> str:
                if found[0] or not plain.search(chunk):
                    return chunk
                found[0] = True
                return plain.sub(lambda _match: f"{label} ({name})", chunk, count=1)

            result = outside_quotes(result, tag)
    return re.sub(r" {2,}", " ", result).strip()


def refmod_label_reserve(references: List[Dict[str, Any]], shots: int) -> int:
    """The characters the labels add to a finished prompt, kept back from the writer's budget."""
    total = 0
    for item in references:
        label = item.get("label") or ""
        if item["category"] in ("character", "extra"):
            total += (len(label) + 1) * shots
        else:
            total += len(label) + 47
        labels = item.get("labels") or []
        if len(labels) > 1:
            total += len(", ".join(labels)) + len(item["name"]) + 20
    return total


# How far a scene's length may differ from its movement clip before it is mentioned.
MOTION_LENGTH_SLACK = 0.25


def motion_length_warnings(items: List[Dict[str, Any]], scene_seconds: float) -> List[str]:
    """One line for each movement whose clip is not as long as the scene. Twin of ``motionLengthWarnings``."""
    warnings = []
    for item in items:
        frames = int(item.get("frames") or 0)
        if item.get("category") != "motion" or not frames or item.get("strength", 1) <= 0 or scene_seconds <= 0:
            continue
        if abs(scene_seconds - frames / 24) > MOTION_LENGTH_SLACK:
            warnings.append(f"{item['name']}: the movement clip is {frames / 24:.2f} s and the scene is "
                            f"{scene_seconds:.2f} s. A movement is copied best when the scene is as long as its clip.")
    return warnings


def total_tokens(items: List[Dict[str, Any]]) -> int:
    return sum(int(item.get("tokens") or 0) for item in items if item.get("strength", 0) > 0)


TOKEN_WARN_LIMIT = 8192
IMBALANCE_RATIO = 2.0


def token_report(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Scene token total and the character balance. Twin of ``tokenReport`` in refmod_labels.mjs.

    A character whose weight (tokens x strength) is less than half of the strongest character's tends to be duplicated
    or replaced by the stronger ones, so the weakest and strongest are named when the ratio passes ``IMBALANCE_RATIO``.
    """
    active = [item for item in items if item.get("strength", 0) > 0]
    total = sum(int(item.get("tokens") or 0) for item in active)
    people = [
        (int(item.get("tokens") or 0) * float(item["strength"]), item) for item in active
        if item.get("category") in ("character", "extra") and int(item.get("tokens") or 0) > 0
    ]
    imbalance = None
    if len(people) >= 2:
        weak = min(people, key=lambda pair: pair[0])
        strong = max(people, key=lambda pair: pair[0])
        if weak[0] > 0 and strong[0] / weak[0] > IMBALANCE_RATIO:
            imbalance = {"weak": weak[1]["name"], "strong": strong[1]["name"], "ratio": round(strong[0] / weak[0], 1)}
    return {"total": total, "limit": TOKEN_WARN_LIMIT, "over_limit": total > TOKEN_WARN_LIMIT, "imbalance": imbalance}


def reference_payload(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The ``refmod_references`` list the render payload carries: visual items only, already ordered."""
    payload = []
    for item in items:
        if not item.get("mod_name"):
            continue
        entry = {
            "name": item["mod_name"], "strength": item["strength"], "kind": item["kind"], "label": item.get("label", ""),
            "card_id": item["card_id"], "display_name": item["name"], "category": item["category"],
        }
        if item.get("pack"):
            entry.update(pack=True, parts=list(item["parts"]), labels=list(item.get("labels") or []))
        payload.append(entry)
    return payload
