"""Dynamic discovery and enumeration of image & video generation modes (C9, Section 16.9)."""

from typing import Any, Dict

from ..minimax.settings_payload import minimax_h3_defaults
from ..runner.h3_image_settings import _minimax_h3_image_defaults


def get_modes_catalog() -> Dict[str, Any]:
    """Generate the structured /modes catalog describing supported engines, modes, and features."""
    return {
        "video_engines": {
            "minimax_h3": {
                "name": "MiniMax Hailuo H3",
                "modes": {
                    "image_to_video": {
                        "name": "Image to Video",
                        "scene_inputs": ["approved_image", "audio"],
                        "prompt_fields": ["i2v_prompt"],
                        "settings_group": "minimax_h3",
                        # Full list: GET /settings/minimax-h3/schema (types, defaults, limits).
                        "settings_keys": sorted(minimax_h3_defaults()),
                        "supports": {
                            "scene_override": True,
                            "post_process": True,
                            "latent_continuation": True,
                            "audio_drive": True,
                            "continuity": ["off", "i2v_chain"],
                        },
                    },
                    "refmod_pipeline": {
                        "name": "RefMod pipeline",
                        "description": (
                            "Set `pipeline` to `refmod` in the MiniMax H3 settings. The whole project then renders from saved "
                            "RefMods (GET /refmods) picked on Reference Builder cards (`source: refmod`, `refmod: {name, strength}`): "
                            "one mode (reference_to_video), single or 2 pass, no scene images."
                        ),
                        "scene_inputs": ["refmods", "audio"],
                        "render_pass": ["single", "two_pass"],
                        "limits": {"refmods_per_scene": 8},
                        "supports": {"audio_drive": True, "latent_continuation": True},
                    },
                    "reference_to_video": {
                        "name": "Reference to Video",
                        "scene_inputs": ["reference_images", "audio"],
                        "limits": {"reference_images": 8, "video_references": 0},
                        "render_pass": ["single", "two_pass", "three_pass"],
                        "audio_mode": ["input_audio", "built_in_audio"],
                        "supports": {
                            "reference_images": True,
                            "audio_drive": True,
                        },
                    },
                },
            },
            "ltx_video": {
                "name": "LTX-Video 2.x",
                "modes": {
                    "image_to_video": {
                        "name": "Image to Video",
                        "scene_inputs": ["approved_image", "audio"],
                        "prompt_fields": ["i2v_prompt"],
                        "settings_group": "ltx_video",
                        "settings_keys": ["fps", "width", "height", "steps", "motion_bucket", "guidance_scale"],
                        "supports": {
                            "scene_override": True,
                            "post_process": True,
                            "latent_continuation": False,
                            "audio_drive": False,
                        },
                    },
                    "flf": {
                        "name": "First and Last Frame (FLF)",
                        "scene_inputs": ["start_image", "end_image", "audio"],
                        "settings_group": "ltx_video",
                        "settings_keys": ["fps", "width", "height", "flf_pre_frames", "flf_first_guide_strength"],
                        "supports": {
                            "end_image": True,
                            "scene_override": True,
                        },
                    },
                },
            },
        },
        "image_modes": {
            "minimax_h3_image": {
                "name": "MiniMax H3 Image",
                "prompt_fields": ["t2i_prompt", "flux_prompt"],
                "instruction_key": "minimax_h3_image_t2i",
                "settings_group": "minimax_h3_image",
                "defaults": _minimax_h3_image_defaults(),
                "settings_keys": ["unet_name", "clip_name", "vae_name", "steps", "cfg", "sampler_name", "scheduler", "denoise", "output_width", "output_height", "seed", "seed_mode", "use_loras", "lora_count", "loras"],
                "supports": {"reference_conditioning": True, "max_reference_images": 8, "scene_override": True, "batch": True, "reference_card_generation": True, "custom_loras": True},
                "notes": "Defaults to 5472x3072 generation and 1920x1080 delivery resize. References and LoRAs are configurable; image_generate and reference_image_generate accept mode minimax_h3_image.",
            },
            "zimage": {
                "name": "Z-Image Turbo",
                "prompt_fields": ["t2i_prompt"],
                "settings_group": "zimage",
                "settings_keys": ["steps", "guidance_scale", "sampler_name", "scheduler", "width", "height", "seed_mode"],
                "supports": {
                    "reference_conditioning": True,
                    "scene_override": True,
                },
            },
            "flux_klein": {
                "name": "FLUX Klein",
                "prompt_fields": ["t2i_prompt", "flux_prompt"],
                "settings_group": "flux_klein",
                "settings_keys": ["steps", "guidance_scale", "width", "height"],
                "supports": {
                    "prompt_enhancer": True,
                },
            },
            "ernie_image": {
                "name": "Ernie / Image Gen",
                "prompt_fields": ["t2i_prompt"],
                "settings_group": "ernie_image",
                "settings_keys": ["width", "height", "steps"],
            },
            "krea2": {
                "name": "Krea 2 Reference Builder (two passes)",
                "prompt_fields": ["t2i_prompt"],
                "settings_group": "reference_krea2_settings",
                "settings_keys": ["krea_unet_name", "krea_clip_name", "krea_vae_name", "first_pass_width", "first_pass_height", "width", "height", "seed", "seed_mode"],
                "notes": "Krea 2 generates and refines; no Z-image. Reference cards: POST /projects/{pid}/references/{kind}/{rid}/image/generate or MCP reference_image_generate.",
            },
            "krea2_2pass": {
                "name": "Krea 2 Two-Pass",
                "prompt_fields": ["t2i_prompt"],
                "settings_group": "krea2_2pass_settings",
                "settings_keys": ["unet_name", "clip_name", "vae_name", "aspect_ratio", "seed", "seed_mode", "cfg", "sampler_name", "first_pass_width", "first_pass_height", "width", "height"],
            },
        },
        "enums": {
            "continuity_mode": ["off", "i2v_chain", "img2img"],
            "video_engines": ["minimax_h3", "ltx_video"],
            "render_passes": ["single", "two_pass", "three_pass"],
            "audio_modes": ["input_audio", "built_in_audio"],
            "seed_modes": ["randomize", "fixed"],
        },
    }
