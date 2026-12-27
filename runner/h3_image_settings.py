"""H3 Image workflow defaults shared by the runner and Agent API."""

import copy
import json
import os


def _minimax_h3_image_api_template_path():
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "Workflows", "UsedForUIDoNotTouch", "minimax_h3_image_edit_API.json")


def _minimax_h3_image_defaults():
    with open(_minimax_h3_image_api_template_path(), encoding="utf-8") as handle:
        graph = json.load(handle)
    sampler = graph["38"]["inputs"]
    loras = graph["80"]["inputs"]
    return {
        "image_edit_model": "minimax_h3_image",
        "unet_name": graph["29"]["inputs"]["unet_name"],
        "clip_name": graph["30"]["inputs"]["clip_name"],
        "vae_name": graph["31"]["inputs"]["vae_name"],
        "width": graph["64"]["inputs"]["value"],
        "height": graph["65"]["inputs"]["value"],
        **{key: sampler[key] for key in ("seed", "steps", "cfg", "sampler_name", "scheduler", "denoise")},
        "output_width": graph["66"]["inputs"]["width"],
        "output_height": graph["66"]["inputs"]["height"],
        "use_loras": loras["use_custom_loras"], "lora_count": loras["lora_count"],
        "loras": [{"name": loras[f"lora_{slot}"], "strength": loras[f"strength_{slot}"]}
                  for slot in range(1, 5)],
    }


def effective_h3_image_settings(session, segment=None):
    """Use the H3 preset even when another image engine is currently selected."""
    current = (segment or {}).get("flux_klein_settings") if (segment or {}).get("use_scene_flux_klein_settings") else session.get("flux_klein_settings")
    current = current or {}
    saved = current if current.get("image_edit_model") == "minimax_h3_image" else (current.get("image_edit_presets") or {}).get("minimax_h3_image", {})
    defaults = _minimax_h3_image_defaults()
    # Avoid passing model snapshots or embedded images into settings responses and new jobs.
    overrides = {key: copy.deepcopy(value) for key, value in (saved or {}).items()
                 if key in defaults or key == "seed_mode"}
    return {**defaults, **overrides, "image_edit_model": "minimax_h3_image"}
