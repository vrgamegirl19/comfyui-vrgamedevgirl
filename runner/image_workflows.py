"""Image workflow graphs: MiniMax H3 Image, Z-Image, Krea2, MOSS-Image, Ernie, Flux Klein, NanoBanana and Z upscale enhance."""

import copy
import json
import os
import random
import re
import time
import folder_paths

from .h3_image_settings import _minimax_h3_image_api_template_path, _minimax_h3_image_defaults
from .paths import _bool_payload, _float_payload, _int_payload, _resolve_existing_file
from .models import _MAX_LORA_SLOTS, _NONE_LORA, _clean_lora_name, _folder_choices, _installed_model_choice, _require_model_choice
from .api_graph import _fall_back_from_unavailable_rtx_vsr, _api_node_id_by_class, _ensure_placeholder_load_image, _expand_subgraphs, _load_api_template, _load_workflow_template, _node_by_id, _prepare_load_image_name, _set_api_input, _set_widget, _workflow_node_id_by_class, _workflow_to_api_prompt


def _zimage_api_template_path():
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "Workflows",
        "UsedForUIDoNotTouch",
        "text2image_zimage_API.json",
    )


def _krea2_api_template_path():
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "Workflows",
        "UsedForUIDoNotTouch",
        "Krea2_TextToImage_API.json",
    )


def _krea2_2pass_api_template_path():
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "Workflows",
        "UsedForUIDoNotTouch",
        "Krea2_API_2Pass.json",
    )


def _flux_klein_api_template_path():
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "Workflows",
        "UsedForUIDoNotTouch",
        "fluxKleinMultiImage_API.json",
    )


def _ernie_image_api_template_path():
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "Workflows",
        "UsedForUIDoNotTouch",
        "image_ernie_image_turbo_API.json",
    )


def _nb_image_api_template_path():
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "Workflows",
        "UsedForUIDoNotTouch",
        "NB_API.json",
    )


def _z_upscale_enhance_template_path():
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "Workflows",
        "UsedForUIDoNotTouch",
        "z_upscaleEnhance.json",
    )


def _z_upscale_enhance_api_template_path():
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "Workflows",
        "UsedForUIDoNotTouch",
        "z_upscaleEnhance_API.json",
    )


def _patch_zimage_workflow(workflow, payload):
    workflow = copy.deepcopy(workflow)
    prompt_text = str(payload.get("prompt", "") or "").strip()
    if not prompt_text:
        raise ValueError("Prompt text is empty.")

    first_width = _int_payload(payload, "first_pass_width", 1280, 64, 4096)
    first_height = _int_payload(payload, "first_pass_height", 720, 64, 4096)
    second_width = _int_payload(payload, "second_pass_width", 1920, 64, 4096)
    second_height = _int_payload(payload, "second_pass_height", 1080, 64, 4096)
    batch_size = _int_payload(payload, "batch_size", 1, 1, 16)
    seed = _int_payload(payload, "seed", 1, 0, 0xFFFFFFFFFFFFFFFF)

    use_custom_loras = _bool_payload(payload, "use_custom_loras", False)
    lora_count = _int_payload(payload, "lora_count", 0, 0, _MAX_LORA_SLOTS)
    ltx_two_pass_mode = _bool_payload(payload, "ltx_two_pass_mode", False)

    _set_widget(workflow, 971, 0, prompt_text)
    _set_widget(workflow, 960, 0, str(payload.get("clip_name", "") or ""))
    _set_widget(workflow, 961, 0, str(payload.get("vae_name", "") or ""))
    _set_widget(workflow, 972, 0, str(payload.get("unet_name", "") or ""))
    _set_widget(workflow, 965, 0, first_width)
    _set_widget(workflow, 965, 1, first_height)
    _set_widget(workflow, 965, 2, batch_size)
    _set_widget(workflow, 967, 1, second_width)
    _set_widget(workflow, 967, 2, second_height)
    _set_widget(workflow, 964, 1, seed)
    _set_widget(workflow, 966, 1, seed)

    lora_node_id = _workflow_node_id_by_class(workflow, "VRGDG_OptionalMultiLoraTwoPassStrengths", fallback=974)
    lora_node = _node_by_id(workflow, lora_node_id)
    is_two_pass_lora = lora_node.get("type") == "VRGDG_OptionalMultiLoraTwoPassStrengths" or lora_node.get("class_type") == "VRGDG_OptionalMultiLoraTwoPassStrengths"
    _set_widget(workflow, lora_node_id, 0, use_custom_loras)
    _set_widget(workflow, lora_node_id, 1, lora_count)
    if is_two_pass_lora:
        for slot in range(1, _MAX_LORA_SLOTS + 1):
            lora_name = _clean_lora_name(payload.get(f"lora_{slot}", _NONE_LORA))
            legacy_strength = _float_payload(payload, f"strength_{slot}", 1.0)
            first_pass_strength = _float_payload(payload, f"first_pass_strength_{slot}", legacy_strength)
            second_pass_strength = _float_payload(payload, f"second_pass_strength_{slot}", legacy_strength)
            base_index = 2 + ((slot - 1) * 3)
            _set_widget(workflow, lora_node_id, base_index, lora_name)
            _set_widget(workflow, lora_node_id, base_index + 1, first_pass_strength)
            _set_widget(workflow, lora_node_id, base_index + 2, second_pass_strength)
    else:
        _set_widget(workflow, lora_node_id, 2, ltx_two_pass_mode)
        for slot in range(1, _MAX_LORA_SLOTS + 1):
            lora_name = _clean_lora_name(payload.get(f"lora_{slot}", _NONE_LORA))
            strength = _float_payload(payload, f"strength_{slot}", 1.0)
            base_index = 3 + ((slot - 1) * 2)
            _set_widget(workflow, lora_node_id, base_index, lora_name)
            _set_widget(workflow, lora_node_id, base_index + 1, strength)

    return workflow


def _patch_zimage_api_prompt(prompt, payload):
    prompt = copy.deepcopy(prompt)
    prompt_text = str(payload.get("prompt", "") or "").strip()
    if not prompt_text:
        raise ValueError("Prompt text is empty.")

    first_width = _int_payload(payload, "first_pass_width", 1280, 64, 4096)
    first_height = _int_payload(payload, "first_pass_height", 720, 64, 4096)
    second_width = _int_payload(payload, "second_pass_width", 1920, 64, 4096)
    second_height = _int_payload(payload, "second_pass_height", 1080, 64, 4096)
    batch_size = _int_payload(payload, "batch_size", 1, 1, 16)
    seed_mode = str(payload.get("seed_mode", "fixed") or "fixed").strip().lower()
    seed = _int_payload(payload, "seed", 1, 0, 0xFFFFFFFFFFFFFFFF)
    if seed_mode in {"random", "randomize"}:
        seed = random.randint(0, 0xFFFFFFFFFFFFFFFF)
    use_i2i = _bool_payload(payload, "use_image_to_image", False)
    start_at_step = _int_payload(payload, "image_to_image_start_at_step", 5, 1, 8)

    _set_api_input(prompt, "971", "text", prompt_text)
    _set_api_input(prompt, "960", "clip_name", str(payload.get("clip_name", "") or ""))
    _set_api_input(prompt, "961", "vae_name", str(payload.get("vae_name", "") or ""))
    _set_api_input(prompt, "972", "unet_name", str(payload.get("unet_name", "") or ""))
    _set_api_input(prompt, "965", "width", first_width)
    _set_api_input(prompt, "965", "height", first_height)
    _set_api_input(prompt, "965", "batch_size", batch_size)
    _set_api_input(prompt, "967", "width", second_width)
    _set_api_input(prompt, "967", "height", second_height)
    _set_api_input(prompt, "964", "noise_seed", seed)
    _set_api_input(prompt, "966", "noise_seed", seed)

    _set_api_input(prompt, "978", "switch", use_i2i)
    _set_api_input(prompt, "981", "switch", use_i2i)
    _set_api_input(prompt, "983", "value", start_at_step)
    _set_api_input(prompt, "979", "image", _ensure_placeholder_load_image())
    if use_i2i:
        image_name = _prepare_load_image_name(
            payload.get("image_to_image_path", ""),
            payload.get("image_to_image_data", ""),
            payload.get("image_to_image_name", "image.png"),
        )
        if not image_name:
            raise ValueError("Image-to-image is enabled, but no source image was provided.")
        _set_api_input(prompt, "979", "image", image_name)

    use_custom_loras = _bool_payload(payload, "use_custom_loras", False)
    lora_count = _int_payload(payload, "lora_count", 0, 0, _MAX_LORA_SLOTS)
    ltx_two_pass_mode = _bool_payload(payload, "ltx_two_pass_mode", False)
    lora_node_id = _api_node_id_by_class(prompt, "VRGDG_OptionalMultiLoraTwoPassStrengths", fallback=974)
    is_two_pass_lora = prompt.get(str(lora_node_id), {}).get("class_type") == "VRGDG_OptionalMultiLoraTwoPassStrengths"
    _set_api_input(prompt, lora_node_id, "use_custom_loras", use_custom_loras)
    _set_api_input(prompt, lora_node_id, "lora_count", lora_count)
    if is_two_pass_lora:
        for slot in range(1, _MAX_LORA_SLOTS + 1):
            legacy_strength = _float_payload(payload, f"strength_{slot}", 1.0)
            first_pass_strength = _float_payload(payload, f"first_pass_strength_{slot}", legacy_strength)
            second_pass_strength = _float_payload(payload, f"second_pass_strength_{slot}", legacy_strength)
            _set_api_input(prompt, lora_node_id, f"lora_{slot}", _clean_lora_name(payload.get(f"lora_{slot}", _NONE_LORA)))
            _set_api_input(prompt, lora_node_id, f"first_pass_strength_{slot}", first_pass_strength)
            _set_api_input(prompt, lora_node_id, f"second_pass_strength_{slot}", second_pass_strength)
    else:
        _set_api_input(prompt, lora_node_id, "ltx_two_pass_mode", ltx_two_pass_mode)
        for slot in range(1, _MAX_LORA_SLOTS + 1):
            _set_api_input(prompt, lora_node_id, f"lora_{slot}", _clean_lora_name(payload.get(f"lora_{slot}", _NONE_LORA)))
            _set_api_input(prompt, lora_node_id, f"strength_{slot}", _float_payload(payload, f"strength_{slot}", 1.0))
    return prompt, seed


def _patch_krea2_api_prompt(prompt, payload):
    prompt = copy.deepcopy(prompt)
    prompt_text = str(payload.get("prompt", "") or "").strip()
    if not prompt_text:
        raise ValueError("Prompt text is empty.")

    width = _int_payload(payload, "width", 1920, 64, 4096)
    height = _int_payload(payload, "height", 1080, 64, 4096)
    first_width = _int_payload(payload, "first_pass_width", 1024, 64, 4096)
    first_height = _int_payload(payload, "first_pass_height", 576, 64, 4096)
    seed_mode = str(payload.get("seed_mode", "fixed") or "fixed").strip().lower()
    seed = _int_payload(payload, "seed", 1, 0, 0xFFFFFFFFFFFFFFFF)
    if seed_mode in {"random", "randomize"}:
        seed = random.randint(0, 0xFFFFFFFFFFFFFFFF)

    use_zimage_enhance = _bool_payload(payload, "use_zimage_enhance", True)
    enhance_strength = max(0.1, min(1.0, _float_payload(payload, "zimage_enhance_strength", 0.5)))

    krea_unet = str(payload.get("krea_unet_name") or payload.get("unet_name") or "krea2_turbo_fp8_scaled.safetensors").strip()
    krea_clip = str(payload.get("krea_clip_name") or payload.get("clip_name") or "qwen3vl_4b_fp8_scaled.safetensors").strip()
    krea_vae = str(payload.get("krea_vae_name") or payload.get("vae_name") or "qwen_image_vae.safetensors").strip()
    z_unet = str(payload.get("z_unet_name") or payload.get("enhance_unet_name") or "z_image_turbo_bf16.safetensors").strip()
    z_clip = str(payload.get("z_clip_name") or payload.get("enhance_clip_name") or "qwen_3_4b.safetensors").strip()
    z_vae = str(payload.get("z_vae_name") or payload.get("enhance_vae_name") or "ae.safetensors").strip()

    _require_model_choice(("diffusion_models", "unet"), krea_unet, "Krea2 diffusion model")
    _require_model_choice(("text_encoders", "clip"), krea_clip, "Krea2 text encoder")
    _require_model_choice("vae", krea_vae, "Krea2 VAE")
    if use_zimage_enhance:
        _require_model_choice(("unet", "diffusion_models"), z_unet, "ZImage enhancer diffusion model")
        _require_model_choice(("clip", "text_encoders"), z_clip, "ZImage enhancer text encoder")
        _require_model_choice("vae", z_vae, "ZImage enhancer VAE")

    _set_api_input(prompt, "200", "text", prompt_text)
    _set_api_input(prompt, "30:10", "unet_name", krea_unet)
    _set_api_input(prompt, "30:11", "clip_name", krea_clip)
    _set_api_input(prompt, "30:12", "vae_name", krea_vae)
    _set_api_input(prompt, "30:3", "seed", seed)
    _set_api_input(prompt, "30:5", "batch_size", _int_payload(payload, "batch_size", 1, 1, 16))
    _set_api_input(prompt, "201", "width", first_width)
    _set_api_input(prompt, "201", "height", first_height)

    _set_api_input(prompt, "193:16", "unet_name", z_unet)
    _set_api_input(prompt, "193:18", "clip_name", z_clip)
    _set_api_input(prompt, "193:17", "vae_name", z_vae)
    _set_api_input(prompt, "193:86", "noise_seed", seed)
    _set_api_input(prompt, "193:98", "width", width)
    _set_api_input(prompt, "193:98", "height", height)

    # The ZImage branch uses a 10-step partial-denoise schedule. A larger
    # strength begins earlier and therefore allows ZImage to change/add more.
    enhance_steps = 10
    enhance_start = max(0, min(enhance_steps - 1, round(enhance_steps * (1.0 - enhance_strength))))
    _set_api_input(prompt, "193:82", "steps", enhance_steps)
    _set_api_input(prompt, "193:82", "start_at_step", enhance_start)
    _set_api_input(prompt, "193:82", "end_at_step", enhance_steps)

    if not use_zimage_enhance:
        # PreviewImage is the workflow output. Pointing it at the Krea decode
        # removes the unreferenced ZImage branch from ComfyUI execution.
        _set_api_input(prompt, "199", "images", ["30:8", 0])

    aspect_node = prompt.get("49")
    if isinstance(aspect_node, dict):
        inputs = aspect_node.setdefault("inputs", {})
        ratio = width / max(1, height)
        if abs(ratio - (16 / 9)) < 0.04:
            inputs["aspect_ratio"] = "16:9 (Widescreen)"
        elif abs(ratio - 1) < 0.04:
            inputs["aspect_ratio"] = "1:1 (Square)"
        elif ratio < 1:
            inputs["aspect_ratio"] = "9:16 (Portrait)"
        inputs["megapixels"] = max(0.25, round((first_width * first_height) / 1000000, 2))
    return prompt, seed


def _patch_ernie_image_api_prompt(prompt, payload):
    prompt = copy.deepcopy(prompt)
    prompt_text = str(payload.get("prompt", "") or "").strip()
    if not prompt_text:
        raise ValueError("Prompt text is empty.")

    width = _int_payload(payload, "width", 1280, 64, 4096)
    height = _int_payload(payload, "height", 720, 64, 4096)
    batch_size = _int_payload(payload, "batch_size", 1, 1, 16)
    seed_mode = str(payload.get("seed_mode", "fixed") or "fixed").strip().lower()
    seed = _int_payload(payload, "seed", 1, 0, 0xFFFFFFFFFFFFFFFF)
    if seed_mode in {"random", "randomize"}:
        seed = random.randint(0, 0xFFFFFFFFFFFFFFFF)
    use_i2i = _bool_payload(payload, "use_image_to_image", False)
    start_at_step = _int_payload(payload, "image_to_image_start_at_step", 5, 1, 8)

    _set_api_input(prompt, "111", "text", prompt_text)
    _set_api_input(prompt, "105", "unet_name", str(payload.get("unet_name", "") or ""))
    _set_api_input(prompt, "108", "clip_name", str(payload.get("clip_name", "") or ""))
    _set_api_input(prompt, "109", "vae_name", str(payload.get("vae_name", "") or ""))
    for node_id in ("104", "120"):
        _set_api_input(prompt, node_id, "width", width)
        _set_api_input(prompt, node_id, "height", height)
        _set_api_input(prompt, node_id, "batch_size", batch_size)
    _set_api_input(prompt, "121", "noise_seed", seed)

    _set_api_input(prompt, "114", "switch", use_i2i)
    _set_api_input(prompt, "117", "switch", use_i2i)
    _set_api_input(prompt, "115", "value", start_at_step)
    _set_api_input(prompt, "118", "image", _ensure_placeholder_load_image())
    if use_i2i:
        image_name = _prepare_load_image_name(
            payload.get("image_to_image_path", ""),
            payload.get("image_to_image_data", ""),
            payload.get("image_to_image_name", "image.png"),
        )
        if not image_name:
            raise ValueError("Image-to-image is enabled, but no source image was provided.")
        _set_api_input(prompt, "118", "image", image_name)

    use_custom_loras = _bool_payload(payload, "use_custom_loras", False)
    lora_count = _int_payload(payload, "lora_count", 0, 0, _MAX_LORA_SLOTS)
    _set_api_input(prompt, "113", "use_custom_loras", use_custom_loras)
    _set_api_input(prompt, "113", "lora_count", lora_count)
    _set_api_input(prompt, "113", "ltx_two_pass_mode", False)
    for slot in range(1, _MAX_LORA_SLOTS + 1):
        _set_api_input(prompt, "113", f"lora_{slot}", _clean_lora_name(payload.get(f"lora_{slot}", _NONE_LORA)))
        _set_api_input(prompt, "113", f"strength_{slot}", _float_payload(payload, f"strength_{slot}", 1.0))
    return prompt, seed


def _patch_krea2_2pass_api_prompt(prompt, payload):
    prompt = copy.deepcopy(prompt)
    prompt_text = str(payload.get("prompt", "") or "").strip()
    if not prompt_text:
        raise ValueError("Krea 2 prompt text is empty.")

    aspect_ratio = str(payload.get("aspect_ratio") or "16:9 (Widescreen)").strip()
    batch_size = _int_payload(payload, "batch_size", 1, 1, 16)
    seed_mode = str(payload.get("seed_mode", "fixed") or "fixed").strip().lower()
    seed = _int_payload(payload, "seed", 1, 0, 0xFFFFFFFFFFFFFFFF)
    if seed_mode in {"random", "randomize"}:
        seed = random.randint(0, 0xFFFFFFFFFFFFFFFF)
    cfg = max(1.0, min(1.2, _float_payload(payload, "cfg", 1.2)))
    sampler_name = str(payload.get("sampler_name") or "euler_ancestral_cfg_pp").strip()
    use_i2i = _bool_payload(payload, "use_image_to_image", False)
    creativity = _int_payload(payload, "image_to_image_creativity", 5, 0, 10)

    unet_name = str(payload.get("unet_name") or "krea2_turbo_fp8_scaled.safetensors").strip()
    clip_name = str(payload.get("clip_name") or "qwen3vl_4b_fp8_scaled.safetensors").strip()
    vae_name = str(payload.get("vae_name") or "qwen_image_vae.safetensors").strip()
    use_loras = _bool_payload(payload, "use_custom_loras", _bool_payload(payload, "use_loras", False))
    lora_count = _int_payload(payload, "lora_count", 0, 0, 20) if use_loras else 0

    _require_model_choice(("diffusion_models", "unet"), unet_name, "Krea 2 diffusion model")
    _require_model_choice(("text_encoders", "clip"), clip_name, "Krea 2 text encoder")
    _require_model_choice("vae", vae_name, "Krea 2 VAE")
    for slot in range(1, lora_count + 1):
        lora_name = _clean_lora_name(payload.get(f"lora_{slot}", _NONE_LORA))
        if lora_name != _NONE_LORA:
            _require_model_choice("loras", lora_name, f"Krea 2 LoRA {slot}")

    _set_api_input(prompt, "228", "text", prompt_text)
    _set_api_input(prompt, "236", "unet_name", unet_name)
    _set_api_input(prompt, "233", "clip_name", clip_name)
    _set_api_input(prompt, "234", "vae_name", vae_name)
    _set_api_input(prompt, "248", "use_custom_loras", bool(use_loras and lora_count > 0))
    _set_api_input(prompt, "248", "lora_count", lora_count if use_loras else 0)
    for slot in range(1, 21):
        lora_name = _clean_lora_name(payload.get(f"lora_{slot}", _NONE_LORA))
        legacy_strength = _float_payload(payload, f"strength_{slot}", 1.0)
        first_pass_strength = _float_payload(payload, f"first_pass_strength_{slot}", legacy_strength)
        second_pass_strength = _float_payload(payload, f"second_pass_strength_{slot}", legacy_strength)
        if not use_loras or slot > lora_count:
            lora_name = _NONE_LORA
        _set_api_input(prompt, "248", f"lora_{slot}", lora_name)
        _set_api_input(prompt, "248", f"first_pass_strength_{slot}", first_pass_strength)
        _set_api_input(prompt, "248", f"second_pass_strength_{slot}", second_pass_strength)
    _set_api_input(prompt, "238", "aspect_ratio", aspect_ratio)
    _set_api_input(prompt, "49", "aspect_ratio", aspect_ratio)
    _set_api_input(prompt, "240", "batch_size", batch_size)
    # Reference Builder supplies explicit generation and upscale dimensions.
    # Other callers retain the template's aspect-ratio/megapixel selectors.
    for node_id, width_key, height_key in (
        ("240", "first_pass_width", "first_pass_height"),
        ("226", "width", "height"),
    ):
        if width_key in payload:
            _set_api_input(prompt, node_id, "width", _int_payload(payload, width_key, 1024, 64, 4096))
        if height_key in payload:
            _set_api_input(prompt, node_id, "height", _int_payload(payload, height_key, 576, 64, 4096))
    _set_api_input(prompt, "245", "value", creativity)
    _set_api_input(prompt, "242", "switch", use_i2i)
    _set_api_input(prompt, "243", "switch", use_i2i)
    _set_api_input(prompt, "235", "sampler_name", sampler_name)
    for node_id in ("230", "231"):
        _set_api_input(prompt, node_id, "noise_seed", seed)
        _set_api_input(prompt, node_id, "cfg", cfg)

    if use_i2i:
        image_name = _prepare_load_image_name(
            payload.get("image_to_image_path", ""),
            payload.get("image_to_image_data", ""),
            payload.get("image_to_image_name", "image.png"),
        )
        if not image_name:
            raise ValueError("Krea 2 image-to-image is enabled, but no source image was provided.")
        _set_api_input(prompt, "249", "image", image_name)
    return prompt, seed


def _patch_flux_klein_api_prompt(prompt, payload):
    prompt = copy.deepcopy(prompt)
    prompt_text = str(payload.get("prompt", "") or "").strip()
    if not prompt_text:
        raise ValueError("Flux/Klein prompt text is empty.")

    ingredients = payload.get("image_ingredients") or payload.get("images") or []
    if isinstance(ingredients, str):
        try:
            ingredients = json.loads(ingredients)
        except Exception:
            ingredients = [{"path": line.strip()} for line in ingredients.splitlines() if line.strip()]
    if not isinstance(ingredients, list):
        raise ValueError("Flux/Klein image ingredients must be a list.")

    image_paths = []
    input_dir = folder_paths.get_input_directory()
    for index, item in enumerate(ingredients, start=1):
        if isinstance(item, str):
            item = {"path": item}
        if not isinstance(item, dict):
            continue
        raw_path = str(item.get("path", "") or "").strip()
        raw_data = str(item.get("data", "") or "").strip()
        raw_name = str(item.get("name", "") or f"ingredient_{index}.png").strip() or f"ingredient_{index}.png"
        if raw_data:
            load_image_name = _prepare_load_image_name("", raw_data, raw_name)
            image_paths.append(os.path.abspath(os.path.join(input_dir, load_image_name)))
        elif raw_path:
            image_paths.append(os.path.abspath(_resolve_existing_file(raw_path, f"Flux/Klein ingredient image {index}")))

    width = _int_payload(payload, "width", 1024, 64, 4096)
    height = _int_payload(payload, "height", 576, 64, 4096)
    seed = _int_payload(payload, "seed", 100, 0, 0xFFFFFFFFFFFFFFFF)

    _set_api_input(prompt, "1067", "text", prompt_text)
    if "1065" in prompt:
        _set_api_input(prompt, "1065", "width", width)
        _set_api_input(prompt, "1065", "height", height)
    if "1052" in prompt:
        _set_api_input(prompt, "1052", "width", width)
        _set_api_input(prompt, "1052", "height", height)
    if "1057" in prompt:
        _set_api_input(prompt, "1057", "width", width)
        _set_api_input(prompt, "1057", "height", height)
        _set_api_input(prompt, "1057", "batch_size", 1)
    _set_api_input(prompt, "1056", "noise_seed", seed)
    _set_api_input(prompt, "1068", "unet_name", str(payload.get("unet_name", "") or ""))
    _set_api_input(prompt, "1066", "clip_name", str(payload.get("clip_name", "") or ""))
    _set_api_input(prompt, "1064", "vae_name", str(payload.get("vae_name", "") or ""))
    lora_node_id = _api_node_id_by_class(prompt, "VRGDG_OptionalMultiLoraModelOnly", fallback=1075)
    use_custom_loras = _bool_payload(payload, "use_custom_loras", False)
    lora_count = _int_payload(payload, "lora_count", 0, 0, _MAX_LORA_SLOTS)
    _set_api_input(prompt, lora_node_id, "use_custom_loras", use_custom_loras)
    _set_api_input(prompt, lora_node_id, "lora_count", lora_count)
    if "ltx_two_pass_mode" in prompt[lora_node_id].get("inputs", {}):
        _set_api_input(prompt, lora_node_id, "ltx_two_pass_mode", False)
    for slot in range(1, _MAX_LORA_SLOTS + 1):
        _set_api_input(prompt, lora_node_id, f"lora_{slot}", _clean_lora_name(payload.get(f"lora_{slot}", _NONE_LORA)))
        _set_api_input(prompt, lora_node_id, f"strength_{slot}", _float_payload(payload, f"strength_{slot}", 1.0))
    if image_paths:
        _set_api_input(prompt, "1072", "image_paths", json.dumps(image_paths, ensure_ascii=False))
    else:
        if "1053" in prompt:
            _set_api_input(prompt, "1053", "positive", ["1067", 0])
            _set_api_input(prompt, "1053", "negative", ["1058", 0])
        prompt.pop("1072", None)
        prompt.pop("1059", None)
    return prompt


def _image_paths_from_payload_ingredients(payload, label="image ingredient"):
    ingredients = payload.get("image_ingredients") or payload.get("images") or []
    if isinstance(ingredients, str):
        try:
            ingredients = json.loads(ingredients)
        except Exception:
            ingredients = [{"path": line.strip()} for line in ingredients.splitlines() if line.strip()]
    if not isinstance(ingredients, list):
        raise ValueError(f"{label.title()}s must be a list.")

    image_paths = []
    input_dir = folder_paths.get_input_directory()
    for index, item in enumerate(ingredients, start=1):
        if isinstance(item, str):
            item = {"path": item}
        if not isinstance(item, dict):
            continue
        raw_path = str(item.get("path", "") or "").strip()
        raw_data = str(item.get("data", "") or "").strip()
        raw_name = str(item.get("name", "") or f"{label}_{index}.png").strip() or f"{label}_{index}.png"
        if raw_data:
            load_image_name = _prepare_load_image_name("", raw_data, raw_name)
            image_paths.append(os.path.abspath(os.path.join(input_dir, load_image_name)))
        elif raw_path:
            image_paths.append(os.path.abspath(_resolve_existing_file(raw_path, f"{label.title()} {index}")))
    return image_paths


def _looks_like_prompt_text(value):
    text = str(value or "").strip()
    return len(text) > 20 and any(ch.isspace() for ch in text)


def _looks_like_api_key(value):
    text = str(value or "").strip()
    return len(text) >= 20 and not any(ch.isspace() for ch in text)


def _patch_nb_image_api_prompt(prompt, payload):
    prompt = copy.deepcopy(prompt)
    prompt_text = str(payload.get("prompt", "") or "").strip()
    api_key = str(payload.get("api_key", "") or "").strip()
    if _looks_like_prompt_text(api_key) and _looks_like_api_key(prompt_text):
        api_key, prompt_text = prompt_text, api_key
    if not prompt_text:
        raise ValueError("NanoBanana prompt text is empty.")
    if not api_key:
        raise ValueError("NanoBanana needs an API key.")
    if any(ch.isspace() for ch in api_key):
        raise ValueError("NanoBanana API key looks invalid. It appears to contain prompt text; paste the Google API key into the NanoBanana API key field.")

    image_paths = _image_paths_from_payload_ingredients(payload, "NanoBanana reference image")

    nb_node_id = _api_node_id_by_class(prompt, "VRGDG_NanoBananaPro", fallback=1)
    image_loader_id = _api_node_id_by_class(prompt, "VRGDG_ImageBatchMultiFromPaths", fallback=3)
    _set_api_input(prompt, nb_node_id, "api_key", api_key)
    _set_api_input(prompt, nb_node_id, "prompt", prompt_text)
    _set_api_input(prompt, nb_node_id, "model", str(payload.get("model", "") or "gemini-3-pro-image-preview"))
    if image_paths:
        _set_api_input(prompt, image_loader_id, "image_paths", json.dumps(image_paths, ensure_ascii=False))
    else:
        prompt.get(str(nb_node_id), {}).get("inputs", {}).pop("image1", None)
        prompt.pop(str(image_loader_id), None)
    return prompt


def _patch_z_upscale_enhance_workflow(workflow, payload):
    workflow = copy.deepcopy(workflow)
    prompt_text = str(payload.get("prompt", "") or "").strip()
    width = _int_payload(payload, "width", 1920, 64, 4096)
    height = _int_payload(payload, "height", 1080, 64, 4096)
    seed_mode = str(payload.get("seed_mode", "fixed") or "fixed").strip().lower()
    seed = _int_payload(payload, "seed", 1, 0, 0xFFFFFFFFFFFFFFFF)
    if seed_mode in {"random", "randomize"}:
        seed = random.randint(0, 0xFFFFFFFFFFFFFFFF)
    enhance_amount = _int_payload(payload, "enhance_amount", 8, 1, 20)

    image_name = _prepare_load_image_name(
        payload.get("source_image_path", ""),
        payload.get("source_image_data", ""),
        payload.get("source_image_name", "source.png"),
    )
    if not image_name:
        raise ValueError("Upscale/enhance needs a source image.")

    _set_widget(workflow, 960, 0, str(payload.get("clip_name", "") or ""))
    _set_widget(workflow, 961, 0, str(payload.get("vae_name", "") or ""))
    _set_widget(workflow, 972, 0, str(payload.get("unet_name", "") or ""))
    _set_widget(workflow, 971, 0, prompt_text)
    _set_widget(workflow, 967, 1, width)
    _set_widget(workflow, 967, 2, height)
    _set_widget(workflow, 979, 0, image_name)
    _set_widget(workflow, 983, 0, enhance_amount)
    _set_widget(workflow, 983, 1, "fixed")
    _set_widget(workflow, 964, 1, seed)
    _set_widget(workflow, 964, 2, "fixed")

    use_custom_loras = _bool_payload(payload, "use_custom_loras", False)
    lora_count = _int_payload(payload, "lora_count", 0, 0, _MAX_LORA_SLOTS)
    _set_widget(workflow, 974, 0, use_custom_loras)
    _set_widget(workflow, 974, 1, lora_count)
    _set_widget(workflow, 974, 2, False)
    for slot in range(1, _MAX_LORA_SLOTS + 1):
        lora_name = _clean_lora_name(payload.get(f"lora_{slot}", _NONE_LORA))
        strength = _float_payload(payload, f"strength_{slot}", 1.0)
        base_index = 3 + (slot - 1) * 2
        _set_widget(workflow, 974, base_index, lora_name)
        _set_widget(workflow, 974, base_index + 1, strength)

    return workflow, seed


def _patch_z_upscale_enhance_api_prompt(prompt, payload):
    prompt = copy.deepcopy(prompt)
    prompt_text = str(payload.get("prompt", "") or "").strip()
    width = _int_payload(payload, "width", 1920, 64, 4096)
    height = _int_payload(payload, "height", 1080, 64, 4096)
    seed_mode = str(payload.get("seed_mode", "fixed") or "fixed").strip().lower()
    seed = _int_payload(payload, "seed", 1, 0, 0xFFFFFFFFFFFFFFFF)
    if seed_mode in {"random", "randomize"}:
        seed = random.randint(0, 0xFFFFFFFFFFFFFFFF)
    enhance_amount = _int_payload(payload, "enhance_amount", 8, 1, 20)

    image_name = _prepare_load_image_name(
        payload.get("source_image_path", ""),
        payload.get("source_image_data", ""),
        payload.get("source_image_name", "source.png"),
    )
    if not image_name:
        raise ValueError("Upscale/enhance needs a source image.")

    _set_api_input(prompt, "960", "clip_name", str(payload.get("clip_name", "") or ""))
    _set_api_input(prompt, "961", "vae_name", str(payload.get("vae_name", "") or ""))
    _set_api_input(prompt, "972", "unet_name", str(payload.get("unet_name", "") or ""))
    _set_api_input(prompt, "971", "text", prompt_text)
    _set_api_input(prompt, "967", "width", width)
    _set_api_input(prompt, "967", "height", height)
    _set_api_input(prompt, "979", "image", image_name)
    _set_api_input(prompt, "983", "value", enhance_amount)
    _set_api_input(prompt, "964", "noise_seed", seed)

    use_custom_loras = _bool_payload(payload, "use_custom_loras", False)
    lora_count = _int_payload(payload, "lora_count", 0, 0, _MAX_LORA_SLOTS)
    _set_api_input(prompt, "974", "use_custom_loras", use_custom_loras)
    _set_api_input(prompt, "974", "lora_count", lora_count)
    _set_api_input(prompt, "974", "ltx_two_pass_mode", False)
    for slot in range(1, _MAX_LORA_SLOTS + 1):
        _set_api_input(prompt, "974", f"lora_{slot}", _clean_lora_name(payload.get(f"lora_{slot}", _NONE_LORA)))
        _set_api_input(prompt, "974", f"strength_{slot}", _float_payload(payload, f"strength_{slot}", 1.0))

    return prompt, seed


def _build_zimage_api_prompt(payload):
    workflow_path, prompt = _load_api_template(_zimage_api_template_path())
    patched_prompt, used_seed = _patch_zimage_api_prompt(prompt, payload)
    return {
        "workflow_path": workflow_path,
        "prompt": patched_prompt,
        "used_seed": used_seed,
    }


def _build_krea2_api_prompt(payload):
    workflow_path, prompt = _load_api_template(_krea2_api_template_path())
    patched_prompt, used_seed = _patch_krea2_api_prompt(prompt, payload)
    return {
        "workflow_path": workflow_path,
        "prompt": patched_prompt,
        "used_seed": used_seed,
    }


_MOSS_EDIT_LORA = "moss_image_edit_lora.safetensors"
_MOSS_EDIT_FORMATS = ("Moss-Image-Edit", "ai-toolkit", "ai-toolkit (kv_cache off)")
_MOSS_EDIT_MAX_REFERENCES = 4
# The negative line the edit LoRA's author recommends (ComfyUI's image_moss_image_edit template).
_MOSS_EDIT_NEGATIVE = "nsfw, worst quality, bad anatomy, watermark, jpeg artifact"


def _build_moss_image_edit_api_prompt(payload):
    """MOSS-Image instruction edit: the edit LoRA on the MOSS-Image model, ComfyUI's ``TextEncodeMOSSImageEdit`` and 1 to 4 pictures.

    Same graph as ComfyUI's own ``image_moss_image_edit`` template (needs ComfyUI 0.43 or newer, which has the node). Each reference
    picture (``image_ingredients``: ``[{path}]`` or ``[{data}]``) is scaled to about ``megapixels`` (1 by default, a multiple of 16),
    both encoders see all of them, and the new picture takes the size of the first one, so the result keeps its shape. The prompt
    is an instruction in the phrasing the LoRA was trained on ("Change only X. Keep the character, face, hair, pose, background and
    composition unchanged."), written for it, not a description of the finished picture. The sampler is the LoRA author's: 30 steps,
    CFG 4, euler, normal, with skip layer guidance on layer 22, and the recommended negative line. The 8-step turbo LoRA is not used.
    """
    prompt_text = str(payload.get("prompt", "") or "").strip()
    if not prompt_text:
        raise ValueError("Prompt text is empty.")
    paths = _image_paths_from_payload_ingredients(payload, "reference image")[:_MOSS_EDIT_MAX_REFERENCES]
    if not paths:
        raise ValueError("MOSS-Image Edit needs at least one reference image: the frame to edit.")
    unet_name = _installed_model_choice(
        ("diffusion_models", "unet"), str(payload.get("unet_name") or "moss_image_sft_bf16.safetensors").strip(), "MOSS-Image diffusion model")
    clip_name = _installed_model_choice(
        ("text_encoders", "clip"), str(payload.get("clip_name") or "qwen3.5_9b_int8_convrot.safetensors").strip(), "MOSS-Image text encoder")
    vae_name = _installed_model_choice("vae", str(payload.get("vae_name") or "flux2-vae.safetensors").strip(), "MOSS-Image VAE")
    edit_lora = _installed_model_choice(
        "loras", str(payload.get("edit_lora_name") or _MOSS_EDIT_LORA).strip(), "MOSS-Image Edit LoRA (moss_image_edit_lora.safetensors)")
    edit_format = str(payload.get("edit_format") or _MOSS_EDIT_FORMATS[0]).strip()
    if edit_format not in _MOSS_EDIT_FORMATS:
        edit_format = _MOSS_EDIT_FORMATS[0]
    seed = _int_payload(payload, "seed", 1, 0, 0xFFFFFFFFFFFFFFFF)
    if str(payload.get("seed_mode", "fixed") or "fixed").strip().lower() in {"random", "randomize"}:
        seed = random.randint(0, 0xFFFFFFFFFFFFFFFF)
    negative = payload.get("negative_prompt")
    negative = _MOSS_EDIT_NEGATIVE if negative is None else str(negative)

    prompt = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "moss_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "4": {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["1", 0], "lora_name": edit_lora, "strength_model": _float_payload(payload, "edit_lora_strength", 1.0, -10.0, 10.0),
        }},
    }
    model = ["4", 0]
    if _bool_payload(payload, "skip_layer_guidance", True):
        prompt["5"] = {"class_type": "SkipLayerGuidanceDiTSimple", "inputs": {
            "model": model, "double_layers": "", "single_layers": "22", "start_percent": 0.0, "end_percent": 1.0,
        }}
        model = ["5", 0]
    megapixels = _float_payload(payload, "megapixels", 1.0, 0.25, 4.0)
    references = {}
    for index, path in enumerate(paths):
        if index:
            # The copies in ComfyUI's input folder are named by the millisecond, so two made together would share a name.
            time.sleep(0.002)
        prompt[str(20 + index)] = {"class_type": "LoadImage", "inputs": {"image": _prepare_load_image_name(path)}}
        prompt[str(30 + index)] = {"class_type": "ImageScaleToTotalPixels", "inputs": {
            "image": [str(20 + index), 0], "upscale_method": "lanczos", "megapixels": megapixels, "resolution_steps": 16,
        }}
        references[f"images.image_{index}"] = [str(30 + index), 0]
    prompt["40"] = {"class_type": "GetImageSize", "inputs": {"image": ["30", 0]}}
    prompt["9"] = {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": ["40", 0], "height": ["40", 1], "batch_size": 1}}
    for node_id, text in (("7", prompt_text), ("8", negative)):
        prompt[node_id] = {"class_type": "TextEncodeMOSSImageEdit", "inputs": {
            "clip": ["2", 0], "prompt": text, "edit_format": edit_format, **references, "image_strength": 1.0, "vae": ["3", 0],
        }}
    prompt.update({
        "10": {"class_type": "KSampler", "inputs": {
            "model": model, "positive": ["7", 0], "negative": ["8", 0], "latent_image": ["9", 0],
            "seed": seed, "steps": _int_payload(payload, "steps", 30, 1, 200), "cfg": _float_payload(payload, "cfg", 4.0, 1.0, 20.0),
            "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0,
        }},
        "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
        "12": {"class_type": "PreviewImage", "inputs": {"images": ["11", 0]}},
    })
    return {"workflow_path": "", "prompt": prompt, "used_seed": seed}


_QWEN_EDIT_CLIP = "qwen_2.5_vl_7b_fp8_scaled.safetensors"
_QWEN_EDIT_VAE = "qwen_image_vae.safetensors"
_QWEN_EDIT_MAX_REFERENCES = 3


def _basename_lower(name):
    return os.path.basename(str(name or "").replace("\\", "/")).lower()


def _newest_installed_qwen_edit_model():
    """The installed Qwen Image Edit diffusion model to use, or ``None``: the newest version, and a smaller fp8 or int8 file before a bigger one."""
    best, best_rank = None, None
    for name in _folder_choices(("diffusion_models", "unet")):
        base = _basename_lower(name)
        if "qwen_image_edit" not in base:
            continue
        rank = (3 if "2511" in base else 2 if "2509" in base else 1, 1 if re.search(r"fp8|int8", base) else 0)
        if best_rank is None or rank > best_rank:
            best, best_rank = name, rank
    return best


def _qwen_edit_lightning_lora(unet_name):
    """The installed 4 step Lightning LoRA made for this version of Qwen Image Edit (2511 or 2509), or ``None``. A bf16 file comes first."""
    base = _basename_lower(unet_name)
    version = "2511" if "2511" in base else "2509" if "2509" in base else ""
    if not version:
        return None
    wanted = f"qwen-image-edit-{version}-lightning-4steps"
    matches = [name for name in _folder_choices("loras") if wanted in _basename_lower(name)]
    return next((name for name in matches if "bf16" in _basename_lower(name)), matches[0] if matches else None)


def _build_qwen_image_edit_api_prompt(payload):
    """Qwen Image Edit (2511 or 2509) on ComfyUI's native nodes: an instruction edit of 1 to 3 pictures.

    The graph of ComfyUI's own ``image_qwen_image_edit_2511`` template: ``TextEncodeQwenImageEditPlus`` for the instruction and for an empty
    negative (both see the pictures and the VAE), ``FluxKontextMultiReferenceLatentMethod`` on both, the first picture scaled by
    ``FluxKontextImageScale`` and also the start of the sampling (so the result keeps its shape), ``ModelSamplingAuraFlow`` (shift 3.1)
    and ``CFGNorm``. With the 4 step Lightning LoRA of the same version, which is used when it is installed (``turbo`` false or
    ``lora_name`` ``[none]`` leaves it out), it samples 4 steps at CFG 1. Without it, 40 steps at CFG 4. Models not named in the
    request are the newest installed Qwen Image Edit (2511 before 2509), ``qwen_2.5_vl_7b_fp8_scaled`` and ``qwen_image_vae``.
    """
    prompt_text = str(payload.get("prompt", "") or "").strip()
    if not prompt_text:
        raise ValueError("Prompt text is empty.")
    paths = _image_paths_from_payload_ingredients(payload, "reference image")[:_QWEN_EDIT_MAX_REFERENCES]
    if not paths:
        raise ValueError("Qwen Image Edit needs at least one reference image: the frame to edit.")
    unet_name = str(payload.get("unet_name") or "").strip() or _newest_installed_qwen_edit_model()
    if not unet_name:
        raise ValueError(
            "No Qwen Image Edit diffusion model was found in ComfyUI/models/diffusion_models. Install qwen_image_edit_2511 "
            "(Comfy-Org/Qwen-Image-Edit_ComfyUI) there, refresh/restart ComfyUI, then try again."
        )
    unet_name = _installed_model_choice(("diffusion_models", "unet"), unet_name, "Qwen Image Edit diffusion model")
    clip_name = _installed_model_choice(
        ("text_encoders", "clip"), str(payload.get("clip_name") or _QWEN_EDIT_CLIP).strip(), "Qwen Image Edit text encoder")
    vae_name = _installed_model_choice("vae", str(payload.get("vae_name") or _QWEN_EDIT_VAE).strip(), "Qwen Image Edit VAE")
    asked = str(payload.get("lora_name") or "").strip()
    if asked and asked != _NONE_LORA:
        lora_name = _installed_model_choice("loras", asked, "Qwen Image Edit LoRA")
    elif asked == _NONE_LORA or not _bool_payload(payload, "turbo", True):
        lora_name = None
    else:
        lora_name = _qwen_edit_lightning_lora(unet_name)
    seed = _int_payload(payload, "seed", 1, 0, 0xFFFFFFFFFFFFFFFF)
    if str(payload.get("seed_mode", "fixed") or "fixed").strip().lower() in {"random", "randomize"}:
        seed = random.randint(0, 0xFFFFFFFFFFFFFFFF)

    prompt = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "qwen_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.1}},
        "5": {"class_type": "CFGNorm", "inputs": {"model": ["4", 0], "strength": 1.0}},
    }
    model = ["5", 0]
    if lora_name:
        prompt["6"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model, "lora_name": lora_name, "strength_model": 1.0}}
        model = ["6", 0]
    pictures = {}
    for index, path in enumerate(paths):
        if index:
            # The copies in ComfyUI's input folder are named by the millisecond, so two made together would share a name.
            time.sleep(0.002)
        prompt[str(20 + index)] = {"class_type": "LoadImage", "inputs": {"image": _prepare_load_image_name(path)}}
    prompt["30"] = {"class_type": "FluxKontextImageScale", "inputs": {"image": ["20", 0]}}
    # The first picture is the scaled one. The others go to the encoders as they are.
    pictures["image1"] = ["30", 0]
    for index in range(1, len(paths)):
        pictures[f"image{index + 1}"] = [str(20 + index), 0]
    for node_id, words in (("7", prompt_text), ("8", str(payload.get("negative_prompt") or ""))):
        prompt[node_id] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["2", 0], "prompt": words, "vae": ["3", 0], **pictures}}
    for node_id, source in (("9", "7"), ("10", "8")):
        prompt[node_id] = {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {
            "conditioning": [source, 0], "reference_latents_method": "index_timestep_zero"}}
    prompt["11"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["30", 0], "vae": ["3", 0]}}
    prompt["12"] = {"class_type": "KSampler", "inputs": {
        "model": model, "positive": ["9", 0], "negative": ["10", 0], "latent_image": ["11", 0], "seed": seed,
        "steps": _int_payload(payload, "steps", 4 if lora_name else 40, 1, 200),
        "cfg": _float_payload(payload, "cfg", 1.0 if lora_name else 4.0, 1.0, 20.0),
        "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
    }}
    prompt["13"] = {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["3", 0]}}
    prompt["14"] = {"class_type": "PreviewImage", "inputs": {"images": ["13", 0]}}
    return {"workflow_path": "", "prompt": prompt, "used_seed": seed}


def _build_moss_image_api_prompt(payload):
    """Build a MOSS-Image graph from ComfyUI's native MOSS-Image support: text to image, image to image, or instruction edit.

    A model-only LoRA (the 8-step DMD turbo LoRA) is optional. The native model already
    samples with shift 5 and a timestep multiplier of 1, so there is no ModelSamplingSD3
    node: it forces a multiplier of 1000 and the result is noise.

    Image to image (``use_image_to_image`` with ``image_to_image_path`` or ``image_to_image_data``) restyles a picture: it is scaled
    to ``width`` x ``height`` (cropped from the center), encoded with the VAE and sampled from at ``denoise`` (0.05 to 1, 0.65 by
    default; lower keeps more of the picture). That only recolors the picture: it does not follow instructions or draw new text.
    For that use ``use_edit`` (see ``_build_moss_image_edit_api_prompt``): the edit LoRA and ComfyUI's MOSS-Image Edit encoder.
    """
    if _bool_payload(payload, "use_edit", False):
        return _build_moss_image_edit_api_prompt(payload)
    prompt_text = str(payload.get("prompt", "") or "").strip()
    if not prompt_text:
        raise ValueError("Prompt text is empty.")
    unet_name = str(payload.get("unet_name") or "moss_image_sft_bf16.safetensors").strip()
    clip_name = str(payload.get("clip_name") or "qwen3.5_9b_int8_convrot.safetensors").strip()
    vae_name = str(payload.get("vae_name") or "flux2-vae.safetensors").strip()
    lora_name = str(payload.get("lora_name") or _NONE_LORA).strip()
    # Each name is the spelling ComfyUI lists (a saved name may differ from it by a folder or by case).
    unet_name = _installed_model_choice(("diffusion_models", "unet"), unet_name, "MOSS-Image diffusion model")
    clip_name = _installed_model_choice(("text_encoders", "clip"), clip_name, "MOSS-Image text encoder")
    vae_name = _installed_model_choice("vae", vae_name, "MOSS-Image VAE")
    if lora_name != _NONE_LORA:
        lora_name = _installed_model_choice("loras", lora_name, "MOSS-Image LoRA")
    use_i2i = _bool_payload(payload, "use_image_to_image", False)
    width = _int_payload(payload, "width", 1344, 256, 4096)
    height = _int_payload(payload, "height", 768, 256, 4096)

    seed = _int_payload(payload, "seed", 1, 0, 0xFFFFFFFFFFFFFFFF)
    if str(payload.get("seed_mode", "fixed") or "fixed").strip().lower() in {"random", "randomize"}:
        seed = random.randint(0, 0xFFFFFFFFFFFFFFFF)
    cfg = _float_payload(payload, "cfg", 1.0, 1.0, 20.0)

    model = ["1", 0]
    prompt = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "moss_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
    }
    if lora_name != _NONE_LORA:
        prompt["4"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model, "lora_name": lora_name,
            "strength_model": _float_payload(payload, "lora_strength", 1.0, -10.0, 10.0),
        }}
        model = ["4", 0]
    if use_i2i:
        image_name = _prepare_load_image_name(
            payload.get("image_to_image_path", ""),
            payload.get("image_to_image_data", ""),
            payload.get("image_to_image_name", "image.png"),
        )
        if not image_name:
            raise ValueError("MOSS-Image image-to-image is enabled, but no source image was provided.")
        prompt["13"] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
        prompt["14"] = {"class_type": "ImageScale", "inputs": {
            "image": ["13", 0], "upscale_method": "lanczos", "width": width, "height": height, "crop": "center",
        }}
        prompt["15"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["14", 0], "vae": ["3", 0]}}
        latent, denoise = ["15", 0], _float_payload(payload, "denoise", 0.65, 0.05, 1.0)
    else:
        prompt["9"] = {"class_type": "EmptyFlux2LatentImage", "inputs": {
            "width": width, "height": height, "batch_size": _int_payload(payload, "batch_size", 1, 1, 16),
        }}
        latent, denoise = ["9", 0], 1.0
    prompt.update({
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt_text}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": str(payload.get("negative_prompt") or "")}},
        "10": {"class_type": "KSampler", "inputs": {
            "model": model, "positive": ["7", 0], "negative": ["8", 0], "latent_image": latent,
            "seed": seed, "steps": _int_payload(payload, "steps", 8, 1, 200), "cfg": cfg,
            "sampler_name": "euler", "scheduler": "sgm_uniform", "denoise": denoise,
        }},
        "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
        "12": {"class_type": "PreviewImage", "inputs": {"images": ["11", 0]}},
    })
    return {"workflow_path": "", "prompt": prompt, "used_seed": seed}


def _build_krea2_2pass_api_prompt(payload):
    workflow_path, prompt = _load_api_template(_krea2_2pass_api_template_path())
    patched_prompt, used_seed = _patch_krea2_2pass_api_prompt(prompt, payload)
    return {
        "workflow_path": workflow_path,
        "prompt": patched_prompt,
        "used_seed": used_seed,
    }


def _build_krea2_reference_api_prompt(payload):
    """Agent equivalent of the Reference Builder's Krea 2 two-pass request.

    Older saved reference settings use krea_* model keys and may contain
    obsolete Z-image settings; only Krea's models and dimensions are forwarded.
    """
    request = dict(payload)
    for key, default in (
        ("unet_name", "krea2_turbo_fp8_scaled.safetensors"),
        ("clip_name", "qwen3vl_4b_fp8_scaled.safetensors"),
        ("vae_name", "qwen_image_vae.safetensors"),
    ):
        request[key] = payload.get(key) or payload.get(f"krea_{key}") or default
    for key, default in (("first_pass_width", 1024), ("first_pass_height", 576), ("width", 1920), ("height", 1080)):
        request.setdefault(key, default)
    request["use_image_to_image"] = False
    return _build_krea2_2pass_api_prompt(request)


def _build_ernie_image_api_prompt(payload):
    workflow_path, prompt = _load_api_template(_ernie_image_api_template_path())
    patched_prompt, used_seed = _patch_ernie_image_api_prompt(prompt, payload)
    return {
        "workflow_path": workflow_path,
        "prompt": patched_prompt,
        "used_seed": used_seed,
    }


def _resolve_flux_klein_models(payload):
    """A copy of ``payload`` whose model names are the spellings ComfyUI lists.

    The saved settings may carry a factory default spelled with a folder (``flux\\flux2-vae.safetensors``) that this install does not
    use. ComfyUI only accepts the exact spelling it lists, so each name is replaced by it, and a model that is not installed says
    so here instead of as ComfyUI's own "Prompt outputs failed validation". An empty name is left as it is. This is done when the
    graph is built, not in ``_patch_flux_klein_api_prompt``, which only fills a template from the values it is given.
    """
    resolved = dict(payload)
    for key, categories, label in (
        ("unet_name", ("diffusion_models", "unet"), "Flux/Klein diffusion model"),
        ("clip_name", ("text_encoders", "clip"), "Flux/Klein text encoder"),
        ("vae_name", "vae", "Flux/Klein VAE"),
    ):
        requested = str(payload.get(key, "") or "")
        if requested.strip():
            resolved[key] = _installed_model_choice(categories, requested, label)
    return resolved


def _build_flux_klein_api_prompt(payload):
    if payload.get("image_edit_model") == "minimax_h3_image":
        return _build_minimax_h3_image_api_prompt(payload)
    workflow_path, prompt = _load_api_template(_flux_klein_api_template_path())
    patched_prompt = _patch_flux_klein_api_prompt(prompt, _resolve_flux_klein_models(payload))
    return {
        "workflow_path": workflow_path,
        "prompt": patched_prompt,
    }


def _build_minimax_h3_image_api_prompt(payload):
    workflow_path, graph = _load_api_template(_minimax_h3_image_api_template_path())
    _fall_back_from_unavailable_rtx_vsr(graph)
    text = str(payload.get("prompt") or "").strip()
    if not text:
        raise ValueError("H3 Image prompt text is empty.")
    for nid, field, category in (("29", "unet_name", ("diffusion_models", "unet")),
                                 ("30", "clip_name", ("text_encoders", "clip")),
                                 ("31", "vae_name", "vae")):
        value = str(payload.get(field) or graph[nid]["inputs"][field])
        graph[nid]["inputs"][field] = _installed_model_choice(category, value, "H3 Image " + field)
    graph["32"]["inputs"]["prompt"] = text
    for nid, field in (("64", "width"), ("65", "height")):
        graph[nid]["inputs"]["value"] = _int_payload(payload, field, graph[nid]["inputs"]["value"], 32, 16384)
    sampler = graph["38"]["inputs"]
    for field in ("steps", "seed"):
        sampler[field] = _int_payload(payload, field, sampler[field], 1 if field == "steps" else 0,
                                      200 if field == "steps" else 0xFFFFFFFFFFFFFFFF)
    if payload.get("seed_mode") in ("random", "randomize"):
        sampler["seed"] = random.randint(0, 0xFFFFFFFFFFFFFFFF)
    for field in ("cfg", "denoise"):
        sampler[field] = _float_payload(payload, field, sampler[field])
    for field in ("sampler_name", "scheduler"):
        sampler[field] = str(payload.get(field) or sampler[field])
    for field in ("width", "height"):
        graph["66"]["inputs"][field] = _int_payload(payload, "output_" + field, graph["66"]["inputs"][field], 32, 16384)
    loras = graph["80"]["inputs"]
    enabled = _bool_payload(payload, "use_custom_loras", _bool_payload(payload, "use_loras", False))
    count = _int_payload(payload, "lora_count", 0, 0, _MAX_LORA_SLOTS) if enabled else 0
    loras["use_custom_loras"] = count > 0
    loras["lora_count"] = count
    configs = (payload.get("loras") or []) if count else []
    if not isinstance(configs, list) or not all(isinstance(config, dict) for config in configs):
        raise ValueError("H3 Image LoRAs must be a list of objects.")
    for slot in range(1, _MAX_LORA_SLOTS + 1):
        config = configs[slot - 1] if slot <= len(configs) else {}
        name = _NONE_LORA
        strength = loras[f"strength_{slot}"]
        if slot <= count:
            name = str(payload.get(f"lora_{slot}", config.get("name")) or "").strip() or _NONE_LORA
            strength = _float_payload(payload, f"strength_{slot}", config.get("strength", strength))
        if name != _NONE_LORA:
            name = _installed_model_choice("loras", name, f"H3 Image LoRA {slot}")
        loras[f"lora_{slot}"] = name
        loras[f"strength_{slot}"] = strength
    paths = _image_paths_from_payload_ingredients(payload, "H3 Image reference")
    if len(paths) > 8:
        raise ValueError("H3 Image supports up to 8 reference images.")
    for index, path in enumerate(paths, 1):
        nid = str(1000 + index)
        graph[nid] = {"class_type": "VRGDG_ImageBatchMultiFromPaths", "inputs": {
            "image_paths": json.dumps([path]), "upscale_method": "bilinear"}}
        graph["32"]["inputs"][f"images.image_{index}"] = [nid, 0]
    return {"workflow_path": workflow_path, "prompt": graph, "used_seed": sampler["seed"]}


def _build_nb_image_api_prompt(payload):
    workflow_path, prompt = _load_api_template(_nb_image_api_template_path())
    patched_prompt = _patch_nb_image_api_prompt(prompt, payload)
    return {
        "workflow_path": workflow_path,
        "prompt": patched_prompt,
    }


def _build_z_upscale_enhance_prompt(payload):
    api_template = _z_upscale_enhance_api_template_path()
    if os.path.isfile(api_template):
        workflow_path, prompt = _load_api_template(api_template)
        patched_prompt, used_seed = _patch_z_upscale_enhance_api_prompt(prompt, payload)
        return {
            "workflow_path": workflow_path,
            "prompt": patched_prompt,
            "used_seed": used_seed,
        }
    workflow_path, workflow = _load_workflow_template(_z_upscale_enhance_template_path())
    patched_workflow, used_seed = _patch_z_upscale_enhance_workflow(workflow, payload)
    expanded = _expand_subgraphs(patched_workflow)
    return {
        "workflow_path": workflow_path,
        "prompt": _workflow_to_api_prompt(expanded),
        "used_seed": used_seed,
    }
