export const LTX_23_MODEL_DOWNLOADS = [
  { label: "LTX GGUF", url: "https://huggingface.co/Abiray/LTX-2.3-22B-DISTILLED-1.1-GGUF/tree/main" },
  { label: "Video VAE", url: "https://huggingface.co/Kijai/LTX2.3_comfy/tree/main/vae" },
  { label: "Gemma Clip", url: "https://huggingface.co/Sikaworld1990/gemma-3-12b-it-abliterated-sikaworld-high-fidelity-edition-Ltx-2/resolve/main/gemma-3-12b-it-abliterated-sikaworld-high-fidelity-edition.safetensors" },
  { label: "Text Projection", url: "https://huggingface.co/Kijai/LTX2.3_comfy/tree/main/text_encoders" },
  { label: "Latent Upscaler", url: "https://huggingface.co/prince-canuma/LTX-2.3-distilled/resolve/main/ltx-2.3-spatial-upscaler-x2-1.1.safetensors" },
  { label: "Audio VAE", url: "https://huggingface.co/Kijai/LTX2.3_comfy/tree/main/vae" },
];
export const LTX_25_MODEL_DOWNLOADS = [
  { label: "Gemma 4 E2B Text Encoder", url: "https://huggingface.co/Comfy-Org/gemma-4/resolve/main/text_encoders/gemma4_e2b_it_bf16.safetensors" },
  { label: "Gemma 4 12B LTX 2.5 Text Encoder", url: "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors" },
  { label: "LTX 2.5 Distilled Transformer", url: "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors" },
  { label: "LTX 2.5 Video VAE", url: "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/vae/ltx-2.5-video-vae-bf16.safetensors" },
  { label: "LTX 2.5 Audio VAE", url: "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/vae/ltx-2.5-audio-vae-bf16.safetensors" },
  { label: "LTX 2.5 Latent Upscaler", url: "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors" },
];
export const MINIMAX_H3_IMAGE_MODEL_DOWNLOADS = [
  { label: "H3 Image diffusion models — choose a variant", url: "https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/main/diffusion_models" },
  { label: "H3 Image text encoders — choose a variant", url: "https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/main/text_encoders" },
  { label: "H3 Image VAE models", url: "https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/main/vae" },
];
export const MINIMAX_H3_MODEL_DOWNLOADS = [
  { label: "Diffusion models", choices: [
    { label: "Official MiniMax H3 — FL2VA / Ref2VA", url: "https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/diffusion_models" },
    { label: "Singularity models", url: "https://huggingface.co/WarmBloodAban/Minimax-h3_Singularity/tree/main" },
  ] },
  { label: "Qwen3-VL text encoder", url: "https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" },
  { label: "Video VAE", url: "https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_video_vae_fp16.safetensors" },
  { label: "Audio VAE", url: "https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_audio_vae_fp32.safetensors" },
  { label: "Kijai MiniMax H3 LoRAs", url: "https://huggingface.co/Kijai/MiniMax-H3_comfy/tree/main/loras" },
  { label: "LightX2V MiniMax H3 Turbo LoRAs", url: "https://huggingface.co/lightx2v/Minimax-h3-Turbo/tree/main" },
  { label: "MMH3 Ultimate Upscale custom nodes", url: "https://github.com/bbaudio-2025/Comfyui-MMH3-UltimateUpscale" },
  { label: "MiniMax H3 latent upscaler models", url: "https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler" },
];
// The two files DMAD sampling uses (see MINIMAX_H3_DMAD_LORA_NAME in minimax_h3.mjs). The Dmad Models tab installs them
// into models/loras through the Builder's own routes (core/model_downloads.py, which holds the same ids and urls).
export const DMAD_MODEL_FILES = [
  {
    id: "dmad_lora",
    label: "DMAD 4-step LoRA",
    filename: "dmad_minimax_h3_4step_full_critic_comfyui.safetensors",
    url: "https://huggingface.co/ZhengmingYu/DMAD/resolve/main/minimax_h3/dmad_minimax_h3_4step_full_critic_comfyui.safetensors",
    page: "https://huggingface.co/ZhengmingYu/DMAD/tree/main/minimax_h3",
    note: "Pass 1 LoRA. Use the ComfyUI file (name ends in _comfyui). The Diffusers file does not load in ComfyUI.",
  },
  {
    id: "dmad_refiner",
    label: "Refiner LoRA",
    filename: "minimax_h3_open_regenerate_2k_refiner_rank_16_bf16.safetensors",
    url: "https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/loras/minimax_h3_open_regenerate_2k_refiner_rank_16_bf16.safetensors",
    page: "https://huggingface.co/Kijai/MiniMax-H3-experimental/blob/main/loras/minimax_h3_open_regenerate_2k_refiner_rank_16_bf16.safetensors",
    note: "Pass 2 LoRA. Restores detail in 2 to 3 steps.",
  },
];
export const VIDEO_BUILDER_CUSTOM_NODES = [
  { id: "vrgdg", label: "VRGameDevGirl Video Builder", note: "The builder’s own custom-node pack. It provides the VRGDG nodes the render workflows use.", url: "https://github.com/vrgamegirl19/comfyui-vrgamedevgirl", current: true },
  { id: "videohelpersuite", label: "ComfyUI-VideoHelperSuite", note: "Video loading, combining, and output nodes used by the builder workflows.", url: "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite" },
  { id: "kjnodes", label: "ComfyUI-KJNodes", note: "Provides ImageResizeKJv2 for H3 Image and utility nodes used by LTX and MiniMax video workflows.", url: "https://github.com/kijai/ComfyUI-KJNodes" },
  { id: "euler_flow_matching", label: "ComfyUI-EulerFlowMatchingDiscreteScheduler", note: "Required FlowMatchEulerDiscreteScheduler (Custom) node used by Z-Image and Krea image workflows.", url: "https://github.com/erosDiffusion/ComfyUI-EulerDiscreteScheduler" },
  { id: "gguf", label: "ComfyUI-GGUF", note: "GGUF diffusion and text-encoder loaders used by the LTX 2.3 and local LLM options.", url: "https://github.com/city96/ComfyUI-GGUF" },
  { id: "ltxvideo", label: "ComfyUI-LTXVideo", note: "Official LTX-Video support, including the sampler wrappers used by LTX builder workflows.", url: "https://github.com/Lightricks/ComfyUI-LTXVideo" },
  { id: "te_speed_minimax_h3", label: "TE-Speed-MiniMaxH3-OSS", note: "Optional MiniMax H3 acceleration node used by the TE-Speed setting in two-pass workflows.", url: "https://github.com/HELPMEEADICE/TE-Speed-MiniMaxH3-OSS" },
  { id: "mmh3_ultimate_upscale", label: "Comfyui-MMH3-UltimateUpscale", note: "Optional MiniMax H3 advanced upscale node used by the advanced upscale/refinement path.", url: "https://github.com/bbaudio-2025/Comfyui-MMH3-UltimateUpscale" },
  { id: "minimax_h3_audio_t8", label: "comfyui-minimax-h3-audio-T8", note: "Required by MiniMax H3 Ref to Video 2 Pass for audio/video latent separation.", url: "https://github.com/T8mars/comfyui-minimax-h3-audio-T8" },
  { id: "minimax_h3_latent_upscaler", label: "Comfyui_Minimax_h3_latent_Upscaler", note: "Only for ComfyUI older than 0.44.0. ComfyUI 0.44.0 and newer has the MiniMax H3 latent upscaler built in, which the 2 Pass workflows and the experimental video upscaler then use. The latent-upscaler checkpoint must be installed separately either way.", url: "https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler" },
  { id: "minimax_h3_mod", label: "ComfyUI-MiniMaxH3Mod", note: "Required for RefMods and RefPacks: it creates them and loads them into MiniMax H3 renders.", url: "https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod" },
  { id: "controlnet_aux", label: "comfyui_controlnet_aux", note: "RefPack Studio uses its DWPose node to save a motion clip as a pose video, which is the default for motion parts. The pose models download the first time a clip is converted.", url: "https://github.com/Fannovel16/comfyui_controlnet_aux" },
  { id: "bexplains_refpacks", label: "BExplains RefPacks", note: "Optional. Needed to export a RefPack in the BExplains format and to run BExplains RefPack workflows.", url: "https://github.com/BExplains/ComfyUI-RefPacks" },
  { id: "bexplains_h3_refpacks", label: "MiniMax H3 RefPacks (BExplains)", note: "Optional, only for BExplains MiniMax H3 workflows in ComfyUI. The Video Builder does not use it. Needs BExplains RefPacks too.", url: "https://github.com/BExplains/ComfyUI-MiniMax-H3-RefPacks" },
  { id: "nvidia_vfx", label: "nvidia-vfx (RTX Video Super Resolution)", note: "Optional Python library, not a custom node. The H3 Image and MiniMax H3 2 Pass and 3 Pass final resize can use NVIDIA RTX Video Super Resolution (nvidia_rtx_vsr), which needs it and an NVIDIA RTX GPU. Without it the final resize uses lanczos. Installed with pip from NVIDIA’s index (about 800 MB), so it is not part of Install Missing Nodes.", url: "https://pypi.org/project/nvidia-vfx/" },
];
export const ZIMAGE_MODEL_DOWNLOADS = [
  { label: "Z-Image Turbo", url: "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/diffusion_models/z_image_turbo_bf16.safetensors" },
  { label: "Qwen CLIP", url: "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/text_encoders/qwen_3_4b.safetensors" },
  { label: "Z-Image VAE", url: "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors" },
];
export const KREA2_MODEL_DOWNLOADS = [
  { label: "Krea2 diffusion model", url: "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/diffusion_models/krea2_turbo_fp8_scaled.safetensors" },
  { label: "Krea2 text encoder", url: "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/text_encoders/qwen3vl_4b_fp8_scaled.safetensors" },
  { label: "Krea2 VAE", url: "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/vae/qwen_image_vae.safetensors" },
];
export const MOSS_IMAGE_MODEL_DOWNLOADS = [
  { label: "MOSS-Image SFT diffusion model", url: "https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/diffusion_models/moss_image_sft_bf16.safetensors" },
  { label: "Qwen3.5 9B text encoder", url: "https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/text_encoders/qwen3.5_9b_int8_convrot.safetensors" },
  { label: "Flux2 VAE", url: "https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/vae/flux2-vae.safetensors" },
  // `install` makes the button install the file through the Builder's own routes (core/model_downloads.py, which holds the same id and url)
  // and save it as `filename`. Hugging Face calls the Turbo LoRA lora.safetensors and the Edit LoRA adapter_model.safetensors.
  { label: "8-step Turbo LoRA", url: "https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd/resolve/main/lora.safetensors", install: "moss_turbo_lora", filename: "moss_image_sft_8_steps_dmd_lora.safetensors" },
  { label: "Edit LoRA", url: "https://huggingface.co/chinoll/Moss-Image-Edit/resolve/main/adapter_model.safetensors", install: "moss_edit_lora", filename: "moss_image_edit_lora.safetensors" },
];
export const DEFAULT_KREA2_REFERENCE_SETTINGS = {
  krea_unet_name: "krea2_turbo_fp8_scaled.safetensors",
  krea_clip_name: "qwen3vl_4b_fp8_scaled.safetensors",
  krea_vae_name: "qwen_image_vae.safetensors",
  first_pass_width: 1024,
  first_pass_height: 576,
  width: 1920,
  height: 1080,
  seed: 1,
  seed_mode: "fixed",
};

export function cloneKrea2ReferenceSettings(settings = {}) {
  return {
    ...DEFAULT_KREA2_REFERENCE_SETTINGS,
    ...(settings && typeof settings === "object" ? settings : {}),
  };
}
export const FLUX_KLEIN_9B_MODEL_DOWNLOADS = [
  { label: "9B diffusion model", url: "https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-fp8/resolve/main/flux-2-klein-9b-fp8.safetensors" },
  { label: "9B Qwen CLIP", url: "https://huggingface.co/Comfy-Org/flux2-klein-9B/resolve/main/split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors" },
  { label: "9B VAE", url: "https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/resolve/main/full_encoder_small_decoder.safetensors" },
];
export const FLUX_KLEIN_4B_MODEL_DOWNLOADS = [
  { label: "4B diffusion model", url: "https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8/resolve/main/flux-2-klein-4b-fp8.safetensors" },
  { label: "4B Qwen CLIP", url: "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/text_encoders/qwen_3_4b.safetensors" },
  { label: "4B VAE", url: "https://huggingface.co/Comfy-Org/flux2-dev/resolve/main/split_files/vae/flux2-vae.safetensors" },
];
export const ERNIE_MODEL_DOWNLOADS = [
  { label: "Ernie diffusion model", url: "https://huggingface.co/Comfy-Org/ERNIE-Image/resolve/main/diffusion_models/ernie-image-turbo.safetensors" },
  { label: "Ministral text encoder", url: "https://huggingface.co/Comfy-Org/ERNIE-Image/resolve/main/text_encoders/ministral-3-3b.safetensors" },
  { label: "Ernie VAE", url: "https://huggingface.co/Comfy-Org/ERNIE-Image/resolve/main/vae/flux2-vae.safetensors" },
];
export const GEMMA_LLM_MODEL_DOWNLOADS = [
  { label: "SuperGemma GGUF", url: "https://huggingface.co/Jiunsong/supergemma4-26b-uncensored-gguf-v2/resolve/main/supergemma4-26b-uncensored-fast-v2-Q4_K_M.gguf" },
  { label: "Gemma Vision GGUF", url: "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/gemma-4-26B-A4B-it-UD-IQ2_M.gguf" },
  { label: "Gemma Vision mmproj", url: "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/mmproj-BF16.gguf" },
];
export const QWEN_LLM_MODEL_DOWNLOADS = [
  { label: "Qwen3.8-27B GGUF (choose a quantization/model)", url: "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main" },
  { label: "Qwen3.8 vision mmproj (rename to qwen-mmproj-BF16.gguf)", url: "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/mmproj-BF16.gguf" },
];
export const MODEL_FOLDER_HINTS = {
  "MiniMax H3 Image": `ComfyUI/
models/
  diffusion_models/
    <chosen MiniMax H3 Image diffusion model>
  text_encoders/
    <chosen Qwen3-VL 32B MiniMax H3 text encoder>
  vae/
    <chosen MiniMax H3 Image VAE>
  loras/
    <optional H3 Image LoRAs>

Choose model variants from the linked folders, then select the downloaded files in the H3 Image settings.
The generation text encoder is Qwen3-VL 32B. The prompt-enhancer models in the text_encoders folder serve a separate purpose.`,
  "LLM / Gemma": `ComfyUI/
models/
  LLM/
    supergemma4-26b-uncensored-fast-v2-Q4_K_M.gguf
    gemma-4-26B-A4B-it-UD-IQ2_M.gguf
    mmproj-BF16.gguf

Gemma Vision requires both the model GGUF and its matching mmproj.`,
  "LLM / Qwen": `ComfyUI/
models/
  LLM/
    <chosen Qwen3.8 GGUF model files>
    qwen-mmproj-BF16.gguf

Qwen3.8 requires BOTH the chosen model GGUF (including all shards for that quantization) and its matching vision mmproj.
Rename the downloaded Qwen projector to qwen-mmproj-BF16.gguf.`,
  "ZImage": `ComfyUI/
models/
  text_encoders/
    qwen_3_4b.safetensors
  diffusion_models/
    z_image_turbo_bf16.safetensors
  vae/
    ae.safetensors`,
  "MOSS-Image": `ComfyUI/
models/
  diffusion_models/
    moss_image_sft_bf16.safetensors
  text_encoders/
    qwen3.5_9b_int8_convrot.safetensors
  vae/
    flux2-vae.safetensors
  loras/
    moss_image_sft_8_steps_dmd_lora.safetensors
    moss_image_edit_lora.safetensors

The 8-step Turbo LoRA button installs the Turbo LoRA (lodestones/MOSS-Image-SFT-8-steps-dmd) here as moss_image_sft_8_steps_dmd_lora.safetensors. If you download it yourself it is called lora.safetensors: rename it.
The Edit LoRA button installs the Edit LoRA (chinoll/Moss-Image-Edit) here as moss_image_edit_lora.safetensors. If you download it yourself it is called adapter_model.safetensors: rename it. It follows a written instruction with one to four reference images, and it needs a ComfyUI that has the "Text Encode MOSS-Image Edit" node (newer than v0.42.1). Update ComfyUI first.`,
  "Krea2": `ComfyUI/
models/
  diffusion_models/
    krea2_turbo_fp8_scaled.safetensors
  text_encoders/
    qwen3vl_4b_fp8_scaled.safetensors
  vae/
    qwen_image_vae.safetensors`,
  "Flux/Klein 9B": `ComfyUI/
models/
  diffusion_models/
    flux-2-klein-9b-fp8.safetensors
  text_encoders/
    qwen_3_8b_fp8mixed.safetensors
  vae/
    full_encoder_small_decoder.safetensors`,
  "Flux/Klein 4B": `ComfyUI/
models/
  text_encoders/
    qwen_3_4b.safetensors
  diffusion_models/
    flux-2-klein-4b-fp8.safetensors
  vae/
    flux2-vae.safetensors`,
  "Ernie Image": `ComfyUI/
models/
  diffusion_models/
    ernie-image-turbo.safetensors
  text_encoders/
    ministral-3-3b.safetensors
  vae/
    flux2-vae.safetensors`,
  "LTX 2.3": `ComfyUI/
models/
  diffusion_models/
    ltx-2.3-distilled_1.1-Q6_k.gguf
  text_encoders/
    ltx-2.3-text_projection_bf16.safetensors
    abliterated-sikaworld-high-fidelity-edition.safetensors
  vae/
    LTX2.3_video_vae_bf16.safetensors
    LTX2.3_audio_vae_bf16.safetensors
  latent_upscale_models/
    ltx-2.3-spatial-upscaler-x2-1.1.safetensors`,
  "LTX 2.5": `ComfyUI/
models/
  text_encoders/
    gemma4_e2b_it_bf16.safetensors
    gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors
  diffusion_models/
    ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors
  vae/
    ltx-2.5-video-vae-bf16.safetensors
    ltx-2.5-audio-vae-bf16.safetensors
  latent_upscale_models/
    ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors`,
  "DMAD Models": `ComfyUI/
models/
  loras/
    dmad_minimax_h3_4step_full_critic_comfyui.safetensors
    minimax_h3_open_regenerate_2k_refiner_rank_16_bf16.safetensors

The Install buttons put both files here for you.`,
  "MiniMax H3": `ComfyUI/
models/
  diffusion_models/
    minimax_h3_ref2va_pruned_int8_convrot.safetensors
  text_encoders/
    qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
  vae/
    minimax_h3_video_vae_fp16.safetensors
    minimax_h3_audio_vae_fp32.safetensors
  loras/
    <the Turbo LoRAs you install>
  latent_upscale_models/
    minimax_h3_latent_upscaler_3d_bf16.safetensors

The Install buttons put every file in its own folder for you.`,
};
