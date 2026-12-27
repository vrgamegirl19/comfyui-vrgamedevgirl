"""Ordered Reference Builder ingredients shared by image rendering and prompt jobs."""


def scene_image_reference_ingredients(session, segment):
    refs = session.get("flux_reference_builder") or {}
    ingredients = []
    seen = set()

    def add(image):
        if not isinstance(image, dict):
            return
        key = image.get("path") or image.get("data")
        if key and key not in seen:
            seen.add(key)
            ingredients.append({key: image.get(key, "") for key in ("path", "data", "name")})

    subjects = refs.get("subjects") or []
    logical = [item for item in subjects if not (item.get("extra_reference_for") or item.get("same_subject_as"))]
    mapped = (refs.get("subject_scene_map") or {}).get(segment.get("id"), [])
    mapped = mapped if isinstance(mapped, list) else [mapped]
    if refs.get("use_subject_reference", True) and not segment.get("no_character_present"):
        if len(logical) <= 1:
            selected = list(logical) or ([refs["subject"]] if refs.get("subject") else [])
        else:
            selected = [item for item in logical if item.get("id") in mapped]
        ids = {item.get("id") for item in selected}
        selected += [item for item in subjects if (item.get("extra_reference_for") or item.get("same_subject_as")) in ids]
        for item in selected:
            add(item.get("image"))
    if refs.get("use_location_references", True) and not refs.get("locations_cleared"):
        location_id = (refs.get("scene_map") or {}).get(segment.get("id"))
        for item in refs.get("locations") or []:
            if item.get("id") == location_id:
                add(item.get("image"))
    if refs.get("include_manual_ingredients", True):
        if session.get("use_flux_global_image_ingredients"):
            for image in session.get("flux_global_image_ingredients") or []:
                add(image)
        for image in segment.get("flux_image_ingredients") or []:
            add(image)
    return ingredients
