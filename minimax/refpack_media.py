"""Encode new pictures, video and audio into RefPack members with the RefMod pack's own extract nodes.

Runs inside ComfyUI only (it needs torch, the MiniMax H3 VAEs and ComfyUI-MiniMaxH3Mod). The VAEs are loaded on first
use, so a pack built only from saved RefMods never touches the GPU.
"""

import os
from typing import Any, Dict, List, Tuple

from .refpack_build import Member
from .refmod_studio import (
    DEFAULT_QUALITY, FIXED_SETTINGS, QUALITY_SCALES, _ensure_progress_context, _extract_class, _load_video_vae,
    prepare_images,
)

AUDIO_VAE_NAME = "minimax_h3_audio_vae_fp32.safetensors"
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
VIDEO_EXTENSIONS = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".gif")
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus")
VIDEO_FPS = 24
VIDEO_MAX_SECONDS = 10
VIDEO_SHORT_EDGE = 448
AUDIO_MAX_SECONDS = 30.0
# The concept the extract node is told. It only knows a few; the pack sets its own on the saved member.
_EXTRACT_CONCEPTS = {
    "identity": "identity", "outfit": "clothing", "location": "background", "style": "style", "object": "generic",
    "motion": "pose_motion",
}


def _existing(path: str, extensions: Tuple[str, ...], what: str) -> str:
    if os.path.splitext(path)[1].lower() not in extensions or not os.path.isfile(path):
        raise ValueError(f"{what} file not found or not a supported type: {path}")
    return path


class MediaEncoder:
    """Turns one media source of a pack request into members."""

    def __init__(self, quality: str = ""):
        self.quality = quality if quality in QUALITY_SCALES else DEFAULT_QUALITY
        self._video_vae = None
        self._audio_vae = None

    def encode(self, source: Dict[str, Any], role: str, label: str) -> Tuple[List[Member], Any]:
        """Return the new members and a preview (a PIL image) or None."""
        import torch

        # The Studio's route calls this outside ComfyUI's queue, where gradients are tracked: encoding a clip then keeps
        # every intermediate and runs out of memory.
        with torch.inference_mode():
            if "image" in source:
                return self._image(source, role, label)
            if "video" in source:
                return self._video(source, role, label)
            return self._audio(source, label)

    def video_vae(self) -> Any:
        if self._video_vae is None:
            self._video_vae = _load_video_vae()
        return self._video_vae

    def audio_vae(self) -> Any:
        if self._audio_vae is None:
            import folder_paths
            import nodes

            if AUDIO_VAE_NAME not in folder_paths.get_filename_list("vae"):
                raise FileNotFoundError(f"The MiniMax H3 audio VAE '{AUDIO_VAE_NAME}' was not found in models/vae.")
            self._audio_vae = nodes.VAELoader().load_vae(AUDIO_VAE_NAME)[0]
        return self._audio_vae

    def _extract(self, role: str, label: str, **inputs: Any) -> Member:
        extract = _extract_class()
        _ensure_progress_context()
        settings = {**FIXED_SETTINGS, "identity": 0, **inputs}
        output = extract.execute(
            name=label, mode="encode", concept_type=_EXTRACT_CONCEPTS[role], vae=self.video_vae(), description="",
            save=False, subfolder="", **settings,
        )
        mod = output[0][0][0]
        return Member(mod.metadata(), mod.latent)

    def _image(self, source: Dict[str, Any], role: str, label: str) -> Tuple[List[Member], Any]:
        from PIL import Image

        path = _existing(source["image"], IMAGE_EXTENSIONS, "Image")
        tensors, _canvas = prepare_images([path], [source.get("crop")], self.quality)
        member = self._extract(role, label, refs_bundle=tensors)
        pixels = (tensors[0][0].clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy()
        return [member], Image.fromarray(pixels)

    def _video(self, source: Dict[str, Any], role: str, label: str) -> Tuple[List[Member], Any]:
        import torch
        from comfy_api.latest import InputImpl
        from PIL import Image

        path = _existing(source["video"], VIDEO_EXTENSIONS, "Video")
        components = InputImpl.VideoFromFile(path).get_components()
        frames = components.images
        rate = float(components.frame_rate)
        if frames is None or frames.shape[0] < 2 or rate <= 0:
            raise ValueError(f"No usable video frames in {os.path.basename(path)}.")
        # H3 reads reference video at 24 fps.
        count = max(1, min(round(frames.shape[0] * VIDEO_FPS / rate), VIDEO_MAX_SECONDS * VIDEO_FPS))
        picked = (torch.arange(count, dtype=torch.float64) * rate / VIDEO_FPS).floor().long()
        frames = frames[picked.clamp(max=frames.shape[0] - 1)][..., :3]
        if source.get("pose"):
            from .refpack_pose import pose_frames

            _ensure_progress_context()
            frames = pose_frames(frames, VIDEO_SHORT_EDGE, os.path.basename(path))
        # Every frame is kept: the default of the extract node keeps only a handful and loses the movement.
        member = self._extract(
            role, label, refs_video={"ref_video_1": frames}, latent_frames=int(frames.shape[0]), max_tokens=0,
            ref_resolution=VIDEO_SHORT_EDGE,
        )
        member.pose = bool(source.get("pose"))
        pixels = (frames[0].clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy()
        return [member], Image.fromarray(pixels)

    def _audio(self, source: Dict[str, Any], label: str) -> Tuple[List[Member], Any]:
        import nodes
        from comfy_extras.nodes_audio import load

        path = _existing(source["audio"], AUDIO_EXTENSIONS, "Audio")
        waveform, rate = load(path)
        start = int(float(source.get("start", 0.0)) * rate)
        seconds = min(float(source.get("seconds", AUDIO_MAX_SECONDS)), AUDIO_MAX_SECONDS)
        waveform = waveform[:, start:start + int(seconds * rate)]
        if waveform.shape[-1] < rate // 10:
            raise ValueError(f"No audio left in {os.path.basename(path)} after that start time.")
        extract = nodes.NODE_CLASS_MAPPINGS.get("MiniMaxH3RefModAudioExtract")
        if extract is None:
            raise RuntimeError("ComfyUI-MiniMaxH3Mod is not installed or did not load.")
        _ensure_progress_context()
        output = extract().extract(
            {"waveform": waveform.unsqueeze(0), "sample_rate": int(rate)}, self.audio_vae(), name=label,
            max_seconds=seconds, max_tokens=0, budget_policy="error", concept_type="voice", description="",
            subfolder="", save=False,
        )
        mod = output[0][0][0]
        return [Member(mod.metadata(), mod.latent)], None
