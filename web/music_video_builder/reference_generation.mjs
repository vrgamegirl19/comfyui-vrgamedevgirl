import { buildBrowserImagePrompt } from "../VRGDG_BrowserImageBridge.js";
import { getJson, postJson, queueWorkflowPrompt, waitForImages } from "./comfy_api.mjs";
import { llmText, makeButton, makeCheckbox, makeField, makeInput, makeSearchableLoraPicker, makeSelect, toast } from "./controls.mjs";
import { showGemmaBatchFailures } from "./dialogs.mjs";
import { hasReferenceImage } from "./llm_runner.mjs";
import { chooseModelValue, wireSearchablePicker } from "./model_pickers.mjs";
import {
  browserImageProviderLabel,
  browserImageProviderTimeout,
  cloneFlowGptBrowserSettings,
  cloneZImageSettings,
} from "./model_settings.mjs";
import { cloneKrea2ReferenceSettings, DEFAULT_KREA2_REFERENCE_SETTINGS } from "./models.mjs";
import {
  DEFAULT_MOSS_REFERENCE_SETTINGS, loadMossReferenceSettings, MOSS_PRESETS, mossReferencePayload, saveMossReferenceSettings,
} from "./moss_settings.mjs";
import { loadContextTextQuiet, lyricsFromSegmentsForPromptCreator } from "./project_files.mjs";
import { applyTriggerPhrase, isRecoverableBuildGemmaError } from "./prompt_text.mjs";
import { normalizeFluxReferenceBuilder } from "./reference_data.mjs";

function zimageReferencePayload(prompt, settings) {
  const zSettings = cloneZImageSettings(settings);
  const useLoras = Boolean(zSettings.use_loras && zSettings.lora_count > 0);
  const trigger = zSettings.image_trigger_phrase || "";
  const payload = {
    prompt: applyTriggerPhrase(prompt, trigger, { validateJunk: true }),
    unet_name: zSettings.unet_name || "",
    clip_name: zSettings.clip_name || "",
    vae_name: zSettings.vae_name || "",
    first_pass_width: zSettings.first_pass_width,
    first_pass_height: zSettings.first_pass_height,
    second_pass_width: zSettings.second_pass_width,
    second_pass_height: zSettings.second_pass_height,
    seed: zSettings.seed,
    seed_mode: zSettings.seed_mode || "fixed",
    batch_size: zSettings.batch_size || 1,
    use_custom_loras: useLoras,
    lora_count: useLoras ? zSettings.lora_count : 0,
    ltx_two_pass_mode: false,
    use_image_to_image: false,
    image_to_image_start_at_step: zSettings.image_to_image_start_at_step || 5,
    image_to_image_path: "",
    image_to_image_data: "",
    image_to_image_name: "",
  };
  for (let index = 0; index < 4; index += 1) {
    const lora = zSettings.loras?.[index] || {};
    payload[`lora_${index + 1}`] = useLoras && index < zSettings.lora_count ? (lora.name || "[none]") : "[none]";
    payload[`first_pass_strength_${index + 1}`] = Number(lora.first_pass_strength ?? lora.strength ?? 0.5);
    payload[`second_pass_strength_${index + 1}`] = Number(lora.second_pass_strength ?? lora.strength ?? 1);
    payload[`strength_${index + 1}`] = Number(lora.second_pass_strength ?? lora.strength ?? 1);
  }
  return payload;
}

// MOSS-Image's saved settings, presets and request live in moss_settings.mjs, which the MOSS-Image tab of Models > Select models and the
// Thumbnail dialog use too.

export function h3ReferencePayload(prompt, settings = {}) {
  const count = settings.use_loras ? Math.max(0, Math.min(4, Math.trunc(Number(settings.lora_count) || 0))) : 0;
  return {
    ...settings,
    prompt: String(prompt || "").trim(),
    width: 5472,
    height: 3072,
    image_ingredients: [],
    use_custom_loras: count > 0,
    lora_count: count,
    loras: (settings.loras || []).slice(0, count),
  };
}

function referenceGeneratorPickerOptions(options = [], defaults = []) {
  const merged = [...(Array.isArray(defaults) ? defaults : [defaults]), ...(options || [])];
  return Array.from(new Set(merged.map((item) => String(item || "").trim()).filter(Boolean)));
}

function setReferenceGeneratorOptions(picker, options = [], preferred = "") {
  const preferredList = Array.isArray(preferred) ? preferred : [preferred];
  picker.options = referenceGeneratorPickerOptions(options, preferredList);
  picker.input.value = chooseModelValue(picker.options, picker.input.value, preferredList) || picker.input.value || preferredList[0] || "";
  wireSearchablePicker(picker);
}

function krea2ReferencePayload(prompt, settings = {}) {
  return {
    prompt: String(prompt || "").trim(),
    unet_name: settings.krea_unet_name || "krea2_turbo_fp8_scaled.safetensors",
    clip_name: settings.krea_clip_name || "qwen3vl_4b_fp8_scaled.safetensors",
    vae_name: settings.krea_vae_name || "qwen_image_vae.safetensors",
    first_pass_width: Number(settings.first_pass_width || 1024),
    first_pass_height: Number(settings.first_pass_height || 576),
    width: Number(settings.width || 1920),
    height: Number(settings.height || 1080),
    seed: Number(settings.seed ?? 1),
    seed_mode: settings.seed_mode || "fixed",
    batch_size: 1,
  };
}

export function createReferenceGeneration({
  activeSegment, advanceZImageSeedAfterRun, autoMapLocations, autoSaveSessionQuiet,
  createAllMissingLocationZImages, createAllMissingSubjectImages, createProgressWindow,
  describeReferenceImageWithGemma, ensureSubjectCount, extractLocations, extractSubjects, gemmaRunnerLine,
  i2vTextGemmaModelSelect, inlineProgress, inlineProgressBar, inlineProgressText, keepGemmaLoadedForLocations,
  locationScoutLyricsPayloadForGpt, projectInput, refs, renderAll, renderFluxIngredientList,
  renderNBIngredientList, runImageMemoryCleanupQuiet, saveSession, saveZImageSettingsFromPanel, state,
  subjectDescription, subjectNameInput, subjectTypeSelect, syncZImageSettingsPanel, t2iTextGemmaModelSelect,
  textGemmaRunnerPayload, themeStyleInput, useLocations, useSubject, zClipPicker, zSeed, zUnetPicker,
  zVaePicker,
}) {
  function setInlineProgress(message, percent = 8) {
    inlineProgress.style.display = "flex";
    inlineProgressText.textContent = message || "Working...";
    inlineProgressBar.style.width = `${Math.max(0, Math.min(100, Number(percent) || 0))}%`;
  }
  function hideInlineProgress(delay = 1200) {
    setTimeout(() => {
      inlineProgress.style.display = "none";
      inlineProgressBar.style.width = "0%";
    }, delay);
  }

  function currentZImageReferenceSettings() {
    const settings = cloneZImageSettings(saveZImageSettingsFromPanel());
    settings.use_image_to_image = false;
    settings.image_to_image_path = "";
    settings.image_to_image_data = "";
    settings.image_to_image_name = "";
    return settings;
  }

  function currentKrea2ReferenceSettings() {
    state.referenceKrea2Settings = cloneKrea2ReferenceSettings(state.referenceKrea2Settings);
    return state.referenceKrea2Settings;
  }

  function rememberKrea2ReferenceSettings(settings = {}) {
    state.referenceKrea2Settings = cloneKrea2ReferenceSettings(settings);
    return state.referenceKrea2Settings;
  }

  function buildH3ReferenceControls() {
    const storageKey = "vrgdg_h3_image_reference_settings";
    const panel = document.createElement("div");
    panel.style.cssText = "display:flex;flex-direction:column;gap:8px;";
    const status = document.createElement("div");
    status.textContent = "Loading H3 Image settings...";
    const model = makeSearchableLoraPicker("");
    const clip = makeSearchableLoraPicker("");
    const vae = makeSearchableLoraPicker("");
    const width = makeInput("1920", "number");
    const height = makeInput("1080", "number");
    const seed = makeInput("0", "number");
    const seedMode = makeSelect(["random", "fixed"], "random");
    const useLoras = makeCheckbox("Use H3 Image LoRAs", false);
    const count = makeInput("0", "number");
    count.min = "0"; count.max = "4";
    const slots = [];
    const loraPanel = document.createElement("div");
    loraPanel.style.cssText = "display:flex;flex-direction:column;gap:8px;";
    loraPanel.append(makeField("LoRA count", count));
    for (let i = 0; i < 4; i++) {
      const picker = makeSearchableLoraPicker("[none]");
      wireSearchablePicker(picker);
      const strength = makeInput("1", "number");
      strength.step = "0.01";
      const row = document.createElement("div");
      row.style.cssText = "display:grid;grid-template-columns:minmax(0,1fr) 84px;gap:8px;";
      row.append(makeField(`LoRA ${i + 1}`, picker.wrapper), makeField("Strength", strength));
      slots.push({picker, strength, row});
      loraPanel.append(row);
    }
    const syncLoras = () => {
      loraPanel.style.display = useLoras.input.checked ? "flex" : "none";
      slots.forEach((slot, i) => { slot.row.style.display = i < Number(count.value) ? "grid" : "none"; });
    };
    useLoras.input.addEventListener("change", syncLoras);
    count.addEventListener("input", syncLoras);
    panel.append(status, makeField("Diffusion model", model.wrapper), makeField("Text encoder", clip.wrapper),
      makeField("Image VAE", vae.wrapper), makeField("Output width", width), makeField("Output height", height),
      makeField("Seed", seed), makeField("Seed mode", seedMode), useLoras.wrapper, loraPanel);
    const inputs = [model.input, clip.input, vae.input, width, height, seed, seedMode, useLoras.input, count,
      ...slots.flatMap(slot => [slot.picker.input, slot.strength])];
    inputs.forEach(input => { input.disabled = true; });
    let defaults = null;
    const ready = getJson("/vrgdg/workflow_runner/h3_image_defaults").then(data => {
      let saved = {};
      try { saved = JSON.parse(window.localStorage.getItem(storageKey) || "{}"); } catch (_error) { /* Use workflow defaults. */ }
      defaults = {...data.settings, ...(saved && typeof saved === "object" ? saved : {})};
      setReferenceGeneratorOptions(model, zUnetPicker.options || [], defaults.unet_name);
      setReferenceGeneratorOptions(clip, zClipPicker.options || [], defaults.clip_name);
      setReferenceGeneratorOptions(vae, zVaePicker.options || [], defaults.vae_name);
      model.input.value = defaults.unet_name; clip.input.value = defaults.clip_name; vae.input.value = defaults.vae_name;
      width.value = defaults.output_width || 1920; height.value = defaults.output_height || 1080;
      seed.value = defaults.seed ?? 0; seedMode.value = defaults.seed_mode || "random";
      useLoras.input.checked = Boolean(defaults.use_loras); count.value = defaults.lora_count || 0;
      slots.forEach((slot, i) => {
        const config = defaults.loras?.[i] || {};
        slot.picker.input.value = config.name || "[none]"; slot.strength.value = config.strength ?? 1;
      });
      inputs.forEach(input => { input.disabled = false; });
      syncLoras();
      status.textContent = "Generates at 16 MP (5472 × 3072). Output size controls the final resize.";
    }).catch(error => { status.textContent = `H3 Image settings unavailable: ${error?.message || error}`; });
    getJson("/vrgdg/workflow_runner/lora_list").then(data => {
      const options = referenceGeneratorPickerOptions(data.loras, "[none]");
      slots.forEach(slot => { slot.picker.options = options; });
    }).catch(() => null);
    return {
      panel,
      read: async () => {
        await ready;
        if (!defaults) throw new Error(status.textContent);
        const settings = {...defaults, unet_name: model.input.value.trim(), clip_name: clip.input.value.trim(),
          vae_name: vae.input.value.trim(), output_width: Number(width.value), output_height: Number(height.value),
          seed: Number(seed.value), seed_mode: seedMode.value, use_loras: useLoras.input.checked,
          lora_count: Math.max(0, Math.min(4, Math.trunc(Number(count.value) || 0))),
          loras: slots.map(slot => ({name: slot.picker.input.value || "[none]", strength: Number(slot.strength.value === "" ? 1 : slot.strength.value)}))};
        try { window.localStorage.setItem(storageKey, JSON.stringify(settings)); } catch (_error) { /* Per-viewer convenience only. */ }
        return settings;
      },
    };
  }

  function buildReferenceGeneratorControls() {
    const zSettings = currentZImageReferenceSettings();
    const kreaSettings = currentKrea2ReferenceSettings();
    const zModel = makeSearchableLoraPicker(zSettings.unet_name);
    const zClip = makeSearchableLoraPicker(zSettings.clip_name);
    const zVae = makeSearchableLoraPicker(zSettings.vae_name);
    const kreaModel = makeSearchableLoraPicker(kreaSettings.krea_unet_name || DEFAULT_KREA2_REFERENCE_SETTINGS.krea_unet_name);
    const kreaClip = makeSearchableLoraPicker(kreaSettings.krea_clip_name || DEFAULT_KREA2_REFERENCE_SETTINGS.krea_clip_name);
    const kreaVae = makeSearchableLoraPicker(kreaSettings.krea_vae_name || DEFAULT_KREA2_REFERENCE_SETTINGS.krea_vae_name);

    setReferenceGeneratorOptions(zModel, zUnetPicker.options || [], zSettings.unet_name);
    setReferenceGeneratorOptions(zClip, zClipPicker.options || [], zSettings.clip_name);
    setReferenceGeneratorOptions(zVae, zVaePicker.options || [], zSettings.vae_name);
    setReferenceGeneratorOptions(kreaModel, zUnetPicker.options || [], DEFAULT_KREA2_REFERENCE_SETTINGS.krea_unet_name);
    setReferenceGeneratorOptions(kreaClip, zClipPicker.options || [], DEFAULT_KREA2_REFERENCE_SETTINGS.krea_clip_name);
    setReferenceGeneratorOptions(kreaVae, zVaePicker.options || [], DEFAULT_KREA2_REFERENCE_SETTINGS.krea_vae_name);

    const seed = makeInput(String(kreaSettings.seed || zSettings.seed || DEFAULT_KREA2_REFERENCE_SETTINGS.seed), "number");
    seed.min = "0";
    seed.step = "1";
    const seedMode = makeSelect(["fixed", "random"], kreaSettings.seed_mode || zSettings.seed_mode || DEFAULT_KREA2_REFERENCE_SETTINGS.seed_mode);
    const firstWidth = makeInput(String(kreaSettings.first_pass_width || DEFAULT_KREA2_REFERENCE_SETTINGS.first_pass_width), "number");
    const firstHeight = makeInput(String(kreaSettings.first_pass_height || DEFAULT_KREA2_REFERENCE_SETTINGS.first_pass_height), "number");
    const width = makeInput(String(kreaSettings.width || zSettings.second_pass_width || DEFAULT_KREA2_REFERENCE_SETTINGS.width), "number");
    const height = makeInput(String(kreaSettings.height || zSettings.second_pass_height || DEFAULT_KREA2_REFERENCE_SETTINGS.height), "number");
    for (const input of [firstWidth, firstHeight, width, height]) {
      input.min = "64";
      input.step = "8";
    }

    const readZImage = () => ({
      unet_name: zModel.input.value,
      clip_name: zClip.input.value,
      vae_name: zVae.input.value,
    });
    const readKrea2 = () => rememberKrea2ReferenceSettings({
      krea_unet_name: kreaModel.input.value,
      krea_clip_name: kreaClip.input.value,
      krea_vae_name: kreaVae.input.value,
      first_pass_width: Number(firstWidth.value || DEFAULT_KREA2_REFERENCE_SETTINGS.first_pass_width),
      first_pass_height: Number(firstHeight.value || DEFAULT_KREA2_REFERENCE_SETTINGS.first_pass_height),
      width: Number(width.value || DEFAULT_KREA2_REFERENCE_SETTINGS.width),
      height: Number(height.value || DEFAULT_KREA2_REFERENCE_SETTINGS.height),
      seed: Number(seed.value || DEFAULT_KREA2_REFERENCE_SETTINGS.seed),
      seed_mode: seedMode.value || DEFAULT_KREA2_REFERENCE_SETTINGS.seed_mode,
    });

    const mossSaved = loadMossReferenceSettings();
    const mossModel = makeSearchableLoraPicker(mossSaved.unet_name);
    const mossClip = makeSearchableLoraPicker(mossSaved.clip_name);
    const mossVae = makeSearchableLoraPicker(mossSaved.vae_name);
    const mossLora = makeSearchableLoraPicker(mossSaved.lora_name || "[none]");
    setReferenceGeneratorOptions(mossModel, zUnetPicker.options || [], DEFAULT_MOSS_REFERENCE_SETTINGS.unet_name);
    setReferenceGeneratorOptions(mossClip, zClipPicker.options || [], DEFAULT_MOSS_REFERENCE_SETTINGS.clip_name);
    setReferenceGeneratorOptions(mossVae, zVaePicker.options || [], DEFAULT_MOSS_REFERENCE_SETTINGS.vae_name);
    setReferenceGeneratorOptions(mossLora, ["[none]"], mossLora.input.value);
    getJson("/vrgdg/workflow_runner/lora_list")
      .then((data) => setReferenceGeneratorOptions(mossLora, ["[none]", ...(data.loras || [])], mossLora.input.value))
      .catch(() => null);
    const mossPreset = makeSelect([
      { value: "turbo", label: "Turbo (8-step LoRA)" },
      { value: "quality", label: "Quality (no LoRA, 50 steps)" },
      { value: "custom", label: "Custom" },
    ], mossSaved.preset || "turbo");
    const mossSteps = makeInput(String(mossSaved.steps), "number");
    const mossCfg = makeInput(String(mossSaved.cfg), "number");
    const mossWidth = makeInput(String(mossSaved.width), "number");
    const mossHeight = makeInput(String(mossSaved.height), "number");
    const mossSeed = makeInput(String(mossSaved.seed), "number");
    const mossSeedMode = makeSelect(["random", "fixed"], mossSaved.seed_mode || "random");
    mossSteps.min = "1";
    mossCfg.min = "1";
    mossCfg.step = "0.1";
    mossSeed.min = "0";
    for (const input of [mossWidth, mossHeight]) {
      input.min = "256";
      input.step = "16";
    }
    mossPreset.addEventListener("change", () => {
      const preset = MOSS_PRESETS[mossPreset.value];
      if (!preset) return;
      mossLora.input.value = preset.lora_name;
      mossSteps.value = String(preset.steps);
      mossCfg.value = String(preset.cfg);
    });
    for (const control of [mossLora.input, mossSteps, mossCfg]) {
      control.addEventListener("input", () => { mossPreset.value = "custom"; });
    }
    const readMoss = () => {
      const settings = {
        unet_name: mossModel.input.value.trim(),
        clip_name: mossClip.input.value.trim(),
        vae_name: mossVae.input.value.trim(),
        lora_name: mossLora.input.value.trim() || "[none]",
        preset: mossPreset.value,
        steps: Math.max(1, Math.floor(Number(mossSteps.value) || 8)),
        cfg: Math.max(1, Number(mossCfg.value) || 1),
        width: Math.max(256, Math.floor(Number(mossWidth.value) || 1920)),
        height: Math.max(256, Math.floor(Number(mossHeight.value) || 1088)),
        seed: Math.max(0, Math.floor(Number(mossSeed.value) || 0)),
        seed_mode: mossSeedMode.value || "random",
      };
      // Merged into what is saved, so a setting this dialog does not show (the Edit LoRA of the MOSS-Image tab) is kept.
      saveMossReferenceSettings({ ...loadMossReferenceSettings(), ...settings });
      return settings;
    };

    return {
      zModel, zClip, zVae, kreaModel, kreaClip, kreaVae, seed, seedMode, firstWidth, firstHeight, width, height, readZImage, readKrea2,
      mossModel, mossClip, mossVae, mossLora, mossPreset, mossSteps, mossCfg, mossWidth, mossHeight, mossSeed, mossSeedMode, readMoss,
      h3: buildH3ReferenceControls(),
    };
  }

  // One layout for the single and the batch generate dialogs: the image workflows sit side by side as cards.
  function referenceEngineCards(controls, { batch = false } = {}) {
    const help = (text) => {
      const node = document.createElement("div");
      node.textContent = text;
      node.style.cssText = "font-size:12px;color:#94a3b8;line-height:1.4;";
      return node;
    };
    const pair = (...fields) => {
      const row = document.createElement("div");
      row.style.cssText = "display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;";
      row.append(...fields);
      return row;
    };
    const c = controls;
    const all = batch ? " For All Missing" : "";
    return [
      {
        key: "zimage", heading: "ZImage", tagline: "Local, fast. Uses the ZImage panel's LoRAs and sizes.", actionLabel: `Use ZImage${all}`,
        body: [
          makeField("Diffusion model", c.zModel.wrapper),
          makeField("Text encoder", c.zClip.wrapper),
          makeField("VAE", c.zVae.wrapper),
        ],
        settings: () => ({ zimage: c.readZImage() }),
      },
      {
        key: "krea2", heading: "Krea 2", tagline: "Local. Krea 2 generates, upscales and refines in two passes.", actionLabel: `Use Krea 2${all}`,
        body: [
          makeField("Krea2 diffusion model", c.kreaModel.wrapper),
          makeField("Krea2 text encoder", c.kreaClip.wrapper),
          makeField("Krea2 VAE", c.kreaVae.wrapper),
          pair(makeField("First width", c.firstWidth), makeField("First height", c.firstHeight)),
          pair(makeField("Final width", c.width), makeField("Final height", c.height)),
          pair(makeField("Seed", c.seed), makeField("Seed mode", c.seedMode)),
        ],
        settings: () => ({ krea2: c.readKrea2() }),
      },
      {
        key: "moss_image", heading: "MOSS-Image", tagline: "Local 5B model. Long prompts and legible text.", actionLabel: `Use MOSS-Image${all}`,
        body: [
          makeField("Diffusion model", c.mossModel.wrapper),
          makeField("Text encoder", c.mossClip.wrapper),
          makeField("VAE", c.mossVae.wrapper),
          makeField("Preset", c.mossPreset),
          makeField("LoRA", c.mossLora.wrapper),
          pair(makeField("Steps", c.mossSteps), makeField("CFG", c.mossCfg)),
          pair(makeField("Width", c.mossWidth), makeField("Height", c.mossHeight)),
          pair(makeField("Seed", c.mossSeed), makeField("Seed mode", c.mossSeedMode)),
        ],
        settings: () => ({ moss: c.readMoss() }),
      },
      {
        key: "minimax_h3_image", heading: "H3 Image", tagline: "Local H3 Image at 16 MP, with selectable LoRAs and output size.", actionLabel: `Use H3 Image${all}`,
        body: [c.h3.panel],
        settings: async () => ({h3: await c.h3.read()}),
      },
      {
        key: "flow_gpt", heading: "Flow / GPT", tagline: "Browser AI. Uses the provider and login from the Browser AI image panel.", actionLabel: `Use Flow/GPT${all}`,
        body: [help("Flow needs its browser profile and manual aspect setup. GPT Image appends the selected aspect ratio. Meta AI uses the meta.ai profile and login.")],
        settings: () => ({}),
      },
    ];
  }

  function openReferenceGeneratorShell({ title, subtitle, note, top = [], cards, onRun, onClose = null }) {
    const backdrop = document.createElement("div");
    backdrop.style.cssText = "position:fixed;inset:0;z-index:100009;background:rgba(0,0,0,.65);display:flex;align-items:center;justify-content:center;";
    const box = document.createElement("div");
    box.style.cssText = "width:min(1500px,calc(100vw - 36px));max-height:calc(100vh - 44px);overflow:auto;border:1px solid #155e75;border-radius:8px;background:#111827;color:#f8fafc;box-shadow:0 20px 70px rgba(0,0,0,.6);padding:16px;display:flex;flex-direction:column;gap:12px;";
    const header = document.createElement("div");
    header.style.cssText = "display:flex;align-items:flex-start;justify-content:space-between;gap:12px;";
    const heading = document.createElement("div");
    const headingTitle = document.createElement("div");
    headingTitle.style.cssText = "font-size:16px;font-weight:900;color:#cffafe;";
    headingTitle.textContent = title;
    const headingSub = document.createElement("div");
    headingSub.style.cssText = "font-size:12px;color:#94a3b8;margin-top:3px;line-height:1.4;";
    headingSub.textContent = note ? `${subtitle} ${note}` : subtitle;
    heading.append(headingTitle, headingSub);
    const close = makeButton("Close");
    header.append(heading, close);
    const sectionLabel = document.createElement("div");
    sectionLabel.style.cssText = "font-size:13px;font-weight:900;color:#cffafe;margin-top:2px;";
    sectionLabel.textContent = "Image workflow";
    const grid = document.createElement("div");
    grid.style.cssText = "display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;align-items:stretch;";
    for (const card of cards) {
      const node = document.createElement("div");
      node.style.cssText = "border:1px solid #334155;border-radius:8px;background:#0f172a;padding:12px;display:flex;flex-direction:column;gap:10px;min-width:0;";
      const h = document.createElement("div");
      h.style.cssText = "font-size:14px;font-weight:900;color:#cffafe;";
      h.textContent = card.heading;
      const tagline = document.createElement("div");
      tagline.style.cssText = "font-size:12px;color:#cbd5e1;line-height:1.4;margin-top:-6px;";
      tagline.textContent = card.tagline;
      const button = makeButton(card.actionLabel, "primary");
      button.style.marginTop = "auto";
      button.onclick = async () => {
        button.disabled = true;
        try {
          const settings = await card.settings();
          if (onRun && onRun(card) === false) return;
          closeModal();
          await card.run(settings);
        } catch (error) {
          toast(String(error?.message || error), true);
        } finally { button.disabled = false; }
      };
      node.append(h, tagline, ...card.body, button);
      grid.append(node);
    }
    box.append(header, ...top, sectionLabel, grid);
    backdrop.append(box);
    document.body.append(backdrop);
    function closeModal() {
      onClose?.();
      backdrop.remove();
    }
    close.onclick = closeModal;
    backdrop.addEventListener("pointerdown", (event) => {
      if (event.target === backdrop) closeModal();
    });
    return closeModal;
  }

  function applyReferenceDescription(referenceType, target, description = "") {
    description = String(description || "").trim();
    if (!description || !target || typeof target !== "object") return;
    target.description = description;
    if (referenceType === "subject") {
      const matchingSubject = refs.subjects.find((subject) => subject === target || (subject.id && subject.id === target.id));
      if (matchingSubject) matchingSubject.description = description;
      if (refs.subject_count === 1 && (!matchingSubject || refs.subjects[0]?.id === matchingSubject.id || target === refs.subject)) {
        refs.subject.description = description;
        if (refs.subjects[0]) refs.subjects[0].description = description;
        subjectDescription.value = description;
      }
    }
  }

  async function describeGeneratedReference(referenceType, target, prompt = "") {
    if (referenceType === "subject") {
      setInlineProgress(`Vision Gemma describing the generated subject image...\n${gemmaRunnerLine({ vision: true })}`, 91);
      const description = await describeReferenceImageWithGemma(target, "subject", {
        unloadAfter: true,
        clearBeforeLoad: false,
      });
      applyReferenceDescription("subject", target, description);
      return description;
    }
    applyReferenceDescription(referenceType, target, prompt);
    return String(prompt || "").trim();
  }

  async function persistGeneratedReferenceImage(referenceType, target) {
    state.fluxReferenceBuilder = normalizeFluxReferenceBuilder(refs);
    renderFluxIngredientList(activeSegment());
    renderNBIngredientList(activeSegment());
    try {
      await saveSession({ quiet: true, throwOnError: true });
    } catch (error) {
      console.warn(`[VRGDG Music Builder] Generated ${referenceType} reference image was saved, but the Reference Builder session autosave failed:`, error);
      toast(`The generated image file was saved, but the Reference Builder list could not be autosaved.\nPlease click Save Reference Builder before closing.\n${String(error?.message || error)}`, true);
    }
    return target;
  }

  async function runFluxReferenceWithZImage(referenceType, target, sourceText, name = "", generatorSettings = null) {
    const text = String(sourceText || "").trim();
    if (!text) {
      toast(referenceType === "subject" ? "Enter a subject description first." : "Enter a location description first.", true);
      return;
    }
    const modelFile = String(t2iTextGemmaModelSelect.value || i2vTextGemmaModelSelect.value || "").trim();
    let progress = null;
    let ranZImage = false;
    try {
      setInlineProgress(referenceType === "subject" ? "Creating subject prompt with Gemma..." : "Creating location prompt with Gemma...", 8);
      progress = createProgressWindow(referenceType === "subject" ? "Creating subject reference" : "Creating location reference", { zIndex: 100008 });
      progress.set(`Creating ZImage prompt with Gemma...\n${gemmaRunnerLine()}`, 8);
      const styleTheme = state.useVrgdgTextContext ? await loadContextTextQuiet(themeStyleInput.value) : "";
      const promptData = await postJson("/vrgdg/music_builder/reference_image_prompt", {
        ...textGemmaRunnerPayload(),
        model_file: modelFile,
        reference_type: referenceType,
        source_text: text,
        style_theme: styleTheme,
        unload_after: true,
      }, 3 * 60 * 1000);
      const zSettings = generatorSettings?.zimage ? cloneZImageSettings({ ...currentZImageReferenceSettings(), ...generatorSettings.zimage }) : currentZImageReferenceSettings();
      setInlineProgress("Building ZImage reference workflow...", 28);
      progress.set("Building ZImage reference workflow...", 28);
      const built = await postJson("/vrgdg/workflow_runner/build_zimage_prompt", zimageReferencePayload(promptData.prompt, zSettings));
      if (Number.isFinite(Number(built.used_seed))) {
        zSettings.seed = Number(built.used_seed);
        state.zimageSettings = zSettings;
        zSeed.value = String(zSettings.seed);
      }
      setInlineProgress("Queueing ZImage reference workflow...", 42);
      progress.set("Queueing ZImage reference workflow...", 42);
      const queued = await queueWorkflowPrompt(built.prompt);
      const promptId = queued?.prompt_id;
      if (!promptId) throw new Error("ComfyUI queued the ZImage reference but did not return a prompt_id.");
      ranZImage = true;
      const images = await waitForImages(promptId, (message) => {
        setInlineProgress(`${message}\nPrompt ID: ${promptId}`, 66);
        progress?.set(`${message}\nPrompt ID: ${promptId}`, 66);
      });
      const image = images[images.length - 1];
      if (!image) throw new Error("ZImage did not return a reference image.");
      setInlineProgress("Saving reference image into the project...", 88);
      progress.set("Saving reference image into the project...", 88);
      const saved = await postJson("/vrgdg/music_builder/save_flux_reference_image", {
        project_folder: projectInput.value || state.projectFolder,
        reference_type: referenceType,
        name: name || text.slice(0, 48) || referenceType,
        image,
      });
      target.image.path = saved.saved_path || "";
      target.image.data = "";
      target.image.name = `${name || referenceType}.png`;
      await describeGeneratedReference(referenceType, target, promptData.prompt);
      await persistGeneratedReferenceImage(referenceType, target);
      advanceZImageSeedAfterRun(zSettings);
      syncZImageSettingsPanel();
      renderAll();
      setInlineProgress("Cleaning memory after ZImage reference...", 94);
      await runImageMemoryCleanupQuiet(progress, "ZImage reference", 94);
      setInlineProgress("Reference image ready.", 100);
      progress.set("Reference image ready.", 100);
      progress.close(1300);
      hideInlineProgress();
      toast(referenceType === "subject" ? "Subject reference created with ZImage." : "Location reference created with ZImage.");
    } catch (error) {
      if (ranZImage) {
        setInlineProgress("Cleaning memory after failed ZImage reference...", 100);
        await runImageMemoryCleanupQuiet(progress, "failed ZImage reference", 100);
      }
      setInlineProgress(`Error:\n${String(error?.message || error)}`, 100);
      progress?.set(`Error:\n${String(error?.message || error)}`, 100);
      toast(String(error?.message || error), true);
    }
  }

  async function runFluxReferenceWithFlowGpt(referenceType, target, sourceText, name = "") {
    const text = String(sourceText || "").trim();
    if (!text) {
      toast(referenceType === "subject" ? "Enter a subject description first." : "Enter a location description first.", true);
      return;
    }
    const modelFile = String(t2iTextGemmaModelSelect.value || i2vTextGemmaModelSelect.value || "").trim();
    let progress = null;
    try {
      const browserSettings = cloneFlowGptBrowserSettings(state.flowGptBrowserSettings);
      const providerLabel = browserImageProviderLabel(browserSettings.provider);
      setInlineProgress(referenceType === "subject" ? "Creating subject prompt with Gemma..." : "Creating location prompt with Gemma...", 8);
      progress = createProgressWindow(referenceType === "subject" ? "Creating subject reference" : "Creating location reference", { zIndex: 100008 });
      progress.set(`Creating ${providerLabel} reference prompt with Gemma...\n${gemmaRunnerLine()}`, 8);
      const styleTheme = state.useVrgdgTextContext ? await loadContextTextQuiet(themeStyleInput.value) : "";
      const promptData = await postJson("/vrgdg/music_builder/reference_image_prompt", {
        ...textGemmaRunnerPayload(),
        model_file: modelFile,
        reference_type: referenceType,
        source_text: text,
        style_theme: styleTheme,
        unload_after: true,
      }, 3 * 60 * 1000);
      const timeout = browserImageProviderTimeout(browserSettings);
      setInlineProgress(`Building ${providerLabel} browser workflow...`, 28);
      progress.set(`Building ${providerLabel} browser workflow...`, 28);
      const built = await buildBrowserImagePrompt({
        provider: browserSettings.provider,
        prompt: promptData.prompt,
        aspect_ratio: browserSettings.aspect_ratio || "16:9",
        image_ingredients: [],
        timeout_seconds: timeout || browserSettings.timeout_seconds || 600,
      });
      setInlineProgress(`Queueing ${built.provider_label || providerLabel} reference workflow...`, 42);
      progress.set(`Queueing ${built.provider_label || providerLabel} reference workflow...`, 42);
      const queued = await queueWorkflowPrompt(built.prompt);
      const promptId = queued?.prompt_id;
      if (!promptId) throw new Error(`ComfyUI queued the ${providerLabel} reference but did not return a prompt_id.`);
      const images = await waitForImages(promptId, (message) => {
        setInlineProgress(`${message}\nPrompt ID: ${promptId}`, 66);
        progress?.set(`${message}\nPrompt ID: ${promptId}`, 66);
      });
      const image = images[images.length - 1];
      if (!image) throw new Error(`${providerLabel} did not return a reference image.`);
      setInlineProgress("Saving reference image into the project...", 88);
      progress.set("Saving reference image into the project...", 88);
      const saved = await postJson("/vrgdg/music_builder/save_flux_reference_image", {
        project_folder: projectInput.value || state.projectFolder,
        reference_type: referenceType,
        name: name || text.slice(0, 48) || referenceType,
        image,
      });
      if (!target.image) target.image = { path: "", data: "", name: "" };
      target.image.path = saved.saved_path || "";
      target.image.data = "";
      target.image.name = `${name || referenceType}.png`;
      await describeGeneratedReference(referenceType, target, promptData.prompt);
      await persistGeneratedReferenceImage(referenceType, target);
      renderAll();
      setInlineProgress("Reference image ready.", 100);
      progress.set("Reference image ready.", 100);
      progress.close(1300);
      hideInlineProgress();
      toast(referenceType === "subject" ? `Subject reference created with ${providerLabel}.` : `Location reference created with ${providerLabel}.`);
    } catch (error) {
      setInlineProgress(`Error:\n${String(error?.message || error)}`, 100);
      progress?.set(`Error:\n${String(error?.message || error)}`, 100);
      toast(String(error?.message || error), true);
    }
  }

  async function createMissingLocationReferencesWithZImage(workflow = "zimage", generatorSettings = {}) {
    const useKrea2 = workflow === "krea2";
    const useMoss = workflow === "moss_image";
    const useH3 = workflow === "minimax_h3_image";
    const useFlowGpt = workflow === "flow_gpt";
    const useOwnServer = workflow === "own_server";
    const useZImage = !useKrea2 && !useMoss && !useH3 && !useFlowGpt && !useOwnServer;
    const browserSettings = cloneFlowGptBrowserSettings(state.flowGptBrowserSettings);
    const workflowLabel = useFlowGpt
      ? browserImageProviderLabel(browserSettings.provider)
      : useOwnServer ? "Custom Server" : useKrea2 ? "Krea 2" : useMoss ? "MOSS-Image" : useH3 ? "H3 Image" : "ZImage";
    const missingLocations = refs.locations
      .map((location, index) => ({ location, index }))
      .filter(({ location }) => {
        const image = location?.image || {};
        return String(location?.name || location?.description || "").trim()
          && !String(image.path || image.data || "").trim();
      });
    if (!missingLocations.length) {
      toast("All listed locations already have images, or no usable locations were found.");
      return;
    }
    if (useOwnServer && ownServerRunnerMissing()) return;
    const modelFile = String(t2iTextGemmaModelSelect.value || i2vTextGemmaModelSelect.value || "").trim();
    const progress = createProgressWindow("Creating location references", { zIndex: 100008 });
    createAllMissingLocationZImages.disabled = true;
    extractLocations.disabled = true;
    autoMapLocations.disabled = true;
    createAllMissingLocationZImages.textContent = "Creating...";
    const keepGemmaLoaded = Boolean(keepGemmaLoadedForLocations.input.checked);
    let ranWorkflow = false;
    try {
      const styleTheme = state.useVrgdgTextContext ? await loadContextTextQuiet(themeStyleInput.value) : "";
      const promptJobs = [];
      for (let index = 0; index < missingLocations.length; index += 1) {
        const { location } = missingLocations[index];
        const sourceText = `${location.name || ""}\n${location.description || ""}`.trim();
        const isLastPrompt = index === missingLocations.length - 1;
        const percent = 6 + Math.round((index / Math.max(1, missingLocations.length)) * 34);
        const message = `Creating location prompts with Gemma...\n${index + 1}/${missingLocations.length}: ${location.name || `Location ${index + 1}`}\n${gemmaRunnerLine()}`;
        setInlineProgress(message, percent);
        progress.set(message, percent);
        const promptData = await postJson("/vrgdg/music_builder/reference_image_prompt", {
          ...textGemmaRunnerPayload(),
          model_file: modelFile,
          reference_type: "location",
          image_edit_model: useH3 ? "minimax_h3_image" : "",
          project_folder: projectInput.value || state.projectFolder,
          source_text: sourceText,
          style_theme: styleTheme,
          unload_after: keepGemmaLoaded ? isLastPrompt : true,
        }, 3 * 60 * 1000);
        promptJobs.push({ location, prompt: promptData.prompt });
      }

      const applyLocationImage = async (location, index, saved, prompt) => {
        if (!location.image) location.image = { path: "", data: "", name: "" };
        location.image.path = saved.saved_path || "";
        location.image.data = "";
        location.image.name = `${location.name || `location_${index + 1}`}.png`;
        await describeGeneratedReference("location", location, prompt);
        await persistGeneratedReferenceImage("location", location);
      };
      let zSettings = generatorSettings?.zimage ? cloneZImageSettings({ ...currentZImageReferenceSettings(), ...generatorSettings.zimage }) : currentZImageReferenceSettings();
      const kreaSettings = generatorSettings?.krea2 || {};
      for (let index = 0; index < promptJobs.length; index += 1) {
        const { location, prompt } = promptJobs[index];
        const label = location.name || `Location ${index + 1}`;
        const basePercent = 42 + Math.round((index / Math.max(1, promptJobs.length)) * 50);
        if (useOwnServer) {
          setInlineProgress(`Generating the image on the Custom Server...\n${index + 1}/${promptJobs.length}: ${label}`, basePercent);
          progress.set(`Generating the image on the Custom Server...\n${index + 1}/${promptJobs.length}: ${label}`, basePercent);
          const saved = await ownServerReferenceImage("location", prompt, location.name || `location_${index + 1}`, generatorSettings);
          await applyLocationImage(location, index, saved, prompt);
          renderAll();
          continue;
        }
        setInlineProgress(`Building ${workflowLabel} location workflow...\n${index + 1}/${promptJobs.length}: ${label}`, basePercent);
        progress.set(`Building ${workflowLabel} location workflow...\n${index + 1}/${promptJobs.length}: ${label}`, basePercent);
        const built = useFlowGpt
          ? await buildBrowserImagePrompt({
            provider: browserSettings.provider,
            prompt,
            aspect_ratio: browserSettings.aspect_ratio || "16:9",
            image_ingredients: [],
            timeout_seconds: browserImageProviderTimeout(browserSettings),
          })
          : useKrea2
            ? await postJson("/vrgdg/workflow_runner/build_krea2_2pass_prompt", krea2ReferencePayload(prompt, kreaSettings))
            : useH3
              ? await postJson("/vrgdg/workflow_runner/build_h3_image_prompt", h3ReferencePayload(prompt, generatorSettings?.h3 || {}))
            : useMoss
              ? await postJson("/vrgdg/workflow_runner/build_moss_image_prompt", mossReferencePayload(prompt, generatorSettings?.moss || {}))
              : await postJson("/vrgdg/workflow_runner/build_zimage_prompt", zimageReferencePayload(prompt, zSettings));
        if (useZImage && Number.isFinite(Number(built.used_seed))) {
          zSettings.seed = Number(built.used_seed);
          state.zimageSettings = zSettings;
          zSeed.value = String(zSettings.seed);
        }
        setInlineProgress(`Queueing ${workflowLabel} location workflow...\n${index + 1}/${promptJobs.length}: ${label}`, basePercent + 3);
        progress.set(`Queueing ${workflowLabel} location workflow...\n${index + 1}/${promptJobs.length}: ${label}`, basePercent + 3);
        const queued = await queueWorkflowPrompt(built.prompt);
        const promptId = queued?.prompt_id;
        if (!promptId) throw new Error(`ComfyUI queued ${label} but did not return a prompt_id.`);
        ranWorkflow = true;
        const images = await waitForImages(promptId, (message) => {
          setInlineProgress(`${index + 1}/${promptJobs.length}: ${label}\n${message}\nPrompt ID: ${promptId}`, basePercent + 6);
          progress.set(`${index + 1}/${promptJobs.length}: ${label}\n${message}\nPrompt ID: ${promptId}`, basePercent + 6);
        });
        const image = images[images.length - 1];
        if (!image) throw new Error(`${workflowLabel} did not return a reference image for ${label}.`);
        const saved = await postJson("/vrgdg/music_builder/save_flux_reference_image", {
          project_folder: projectInput.value || state.projectFolder,
          reference_type: "location",
          name: location.name || `location_${index + 1}`,
          image,
        });
        await applyLocationImage(location, index, saved, prompt);
        if (useZImage) {
          advanceZImageSeedAfterRun(zSettings);
          zSettings = cloneZImageSettings(state.zimageSettings);
          syncZImageSettingsPanel();
        }
        renderAll();
      }
      refs.use_location_references = true;
      useLocations.input.checked = true;
      if (!useFlowGpt && !useOwnServer) {
        setInlineProgress("Cleaning memory after location references...", 94);
        await runImageMemoryCleanupQuiet(progress, "location references", 94);
      }
      setInlineProgress("Location reference images ready.", 100);
      progress.set(`Created ${promptJobs.length} location reference image${promptJobs.length === 1 ? "" : "s"}.`, 100);
      progress.close(1800);
      hideInlineProgress();
      toast(`Created ${promptJobs.length} location reference image${promptJobs.length === 1 ? "" : "s"} with ${workflowLabel}.`);
    } catch (error) {
      if (ranWorkflow && !useFlowGpt) {
        setInlineProgress("Cleaning memory after failed location reference batch...", 100);
        await runImageMemoryCleanupQuiet(progress, "failed location references", 100);
      }
      setInlineProgress(`Error:\n${String(error?.message || error)}`, 100);
      progress?.set(`Error:\n${String(error?.message || error)}`, 100);
      toast(String(error?.message || error), true);
    } finally {
      createAllMissingLocationZImages.disabled = false;
      extractLocations.disabled = false;
      autoMapLocations.disabled = false;
      createAllMissingLocationZImages.textContent = "Generate Missing Images";
    }
  }

  async function createMissingSubjectReferencesWithImageWorkflow(workflow = "zimage", generatorSettings = {}) {
    ensureSubjectCount();
    if (refs.subject_count === 1 && refs.subjects[0]) {
      refs.subjects[0].name = subjectNameInput.value || refs.subjects[0].name || refs.subject.name || "Subject";
      refs.subjects[0].reference_type = subjectTypeSelect.value || refs.subjects[0].reference_type || refs.subject.reference_type || "character";
      refs.subjects[0].description = subjectDescription.value || refs.subjects[0].description || refs.subject.description || "";
      refs.subject = { ...refs.subject, ...refs.subjects[0], image: refs.subjects[0].image || refs.subject.image || { path: "", data: "", name: "" } };
    }
    const useKrea2 = workflow === "krea2";
    const useMoss = workflow === "moss_image";
    const useH3 = workflow === "minimax_h3_image";
    const useFlowGpt = workflow === "flow_gpt";
    const useOwnServer = workflow === "own_server";
    const useZImage = !useKrea2 && !useMoss && !useH3 && !useFlowGpt && !useOwnServer;
    const browserSettings = cloneFlowGptBrowserSettings(state.flowGptBrowserSettings);
    const workflowLabel = useFlowGpt
      ? browserImageProviderLabel(browserSettings.provider)
      : useOwnServer ? "Custom Server" : useKrea2 ? "Krea 2" : useMoss ? "MOSS-Image" : useH3 ? "H3 Image" : "ZImage";
    const missingSubjects = refs.subjects
      .map((subject, index) => ({ subject, index }))
      .filter(({ subject }) => {
        const image = subject?.image || {};
        return String(subject?.name || subject?.description || "").trim()
          && !String(image.path || image.data || "").trim();
      });
    if (!missingSubjects.length) {
      toast("All listed subjects already have images, or no usable subjects were found.");
      return;
    }
    if (useOwnServer && ownServerRunnerMissing()) return;
    const modelFile = String(t2iTextGemmaModelSelect.value || i2vTextGemmaModelSelect.value || "").trim();
    const progress = createProgressWindow("Creating subject references", { zIndex: 100008 });
    createAllMissingSubjectImages.disabled = true;
    extractSubjects.disabled = true;
    createAllMissingSubjectImages.textContent = "Creating...";
    let ranWorkflow = false;
    try {
      const styleTheme = state.useVrgdgTextContext ? await loadContextTextQuiet(themeStyleInput.value) : "";
      const promptJobs = [];
      for (let index = 0; index < missingSubjects.length; index += 1) {
        const { subject } = missingSubjects[index];
        const sourceText = `${subject.name || ""}\n${subject.reference_type ? `Reference type: ${subject.reference_type}` : ""}\n${subject.description || ""}`.trim();
        const percent = 6 + Math.round((index / Math.max(1, missingSubjects.length)) * 34);
        const message = `Creating subject prompts with Gemma...\n${index + 1}/${missingSubjects.length}: ${subject.name || `Subject ${index + 1}`}\n${gemmaRunnerLine()}`;
        setInlineProgress(message, percent);
        progress.set(message, percent);
        const promptData = await postJson("/vrgdg/music_builder/reference_image_prompt", {
          ...textGemmaRunnerPayload(),
          model_file: modelFile,
          reference_type: "subject",
          image_edit_model: useH3 ? "minimax_h3_image" : "",
          project_folder: projectInput.value || state.projectFolder,
          source_text: sourceText,
          style_theme: styleTheme,
          unload_after: index === missingSubjects.length - 1,
        }, 3 * 60 * 1000);
        promptJobs.push({ subject, prompt: promptData.prompt });
      }

      const applySubjectImage = async (subject, index, saved, prompt) => {
        if (!subject.image) subject.image = { path: "", data: "", name: "" };
        subject.image.path = saved.saved_path || "";
        subject.image.data = "";
        subject.image.name = `${subject.name || `subject_${index + 1}`}.png`;
        await describeGeneratedReference("subject", subject, prompt);
        await persistGeneratedReferenceImage("subject", subject);
        if (refs.subject_count === 1 && refs.subjects[0]?.id === subject.id) {
          refs.subject.image = subject.image;
        }
      };
      let zSettings = generatorSettings?.zimage ? cloneZImageSettings({ ...currentZImageReferenceSettings(), ...generatorSettings.zimage }) : currentZImageReferenceSettings();
      const kreaSettings = generatorSettings?.krea2 || {};
      for (let index = 0; index < promptJobs.length; index += 1) {
        const { subject, prompt } = promptJobs[index];
        const label = subject.name || `Subject ${index + 1}`;
        const basePercent = 42 + Math.round((index / Math.max(1, promptJobs.length)) * 50);
        if (useOwnServer) {
          setInlineProgress(`Generating the image on the Custom Server...\n${index + 1}/${promptJobs.length}: ${label}`, basePercent);
          progress.set(`Generating the image on the Custom Server...\n${index + 1}/${promptJobs.length}: ${label}`, basePercent);
          const saved = await ownServerReferenceImage("subject", prompt, subject.name || `subject_${index + 1}`, generatorSettings);
          await applySubjectImage(subject, index, saved, prompt);
          renderAll();
          continue;
        }
        setInlineProgress(`Building ${workflowLabel} subject workflow...\n${index + 1}/${promptJobs.length}: ${label}`, basePercent);
        progress.set(`Building ${workflowLabel} subject workflow...\n${index + 1}/${promptJobs.length}: ${label}`, basePercent);
        const built = useFlowGpt
          ? await buildBrowserImagePrompt({
            provider: browserSettings.provider,
            prompt,
            aspect_ratio: browserSettings.aspect_ratio || "16:9",
            image_ingredients: [],
            timeout_seconds: browserImageProviderTimeout(browserSettings),
          })
          : useKrea2
            ? await postJson("/vrgdg/workflow_runner/build_krea2_2pass_prompt", krea2ReferencePayload(prompt, kreaSettings))
            : useH3
              ? await postJson("/vrgdg/workflow_runner/build_h3_image_prompt", h3ReferencePayload(prompt, generatorSettings?.h3 || {}))
            : useMoss
              ? await postJson("/vrgdg/workflow_runner/build_moss_image_prompt", mossReferencePayload(prompt, generatorSettings?.moss || {}))
              : await postJson("/vrgdg/workflow_runner/build_zimage_prompt", zimageReferencePayload(prompt, zSettings));
        if (useZImage && Number.isFinite(Number(built.used_seed))) {
          zSettings.seed = Number(built.used_seed);
          state.zimageSettings = zSettings;
          zSeed.value = String(zSettings.seed);
        }
        setInlineProgress(`Queueing ${workflowLabel} subject workflow...\n${index + 1}/${promptJobs.length}: ${label}`, basePercent + 3);
        progress.set(`Queueing ${workflowLabel} subject workflow...\n${index + 1}/${promptJobs.length}: ${label}`, basePercent + 3);
        const queued = await queueWorkflowPrompt(built.prompt);
        const promptId = queued?.prompt_id;
        if (!promptId) throw new Error(`ComfyUI queued ${label} but did not return a prompt_id.`);
        ranWorkflow = true;
        const images = await waitForImages(promptId, (message) => {
          setInlineProgress(`${index + 1}/${promptJobs.length}: ${label}\n${message}\nPrompt ID: ${promptId}`, basePercent + 6);
          progress.set(`${index + 1}/${promptJobs.length}: ${label}\n${message}\nPrompt ID: ${promptId}`, basePercent + 6);
        });
        const image = images[images.length - 1];
        if (!image) throw new Error(`${workflowLabel} did not return a reference image for ${label}.`);
        const saved = await postJson("/vrgdg/music_builder/save_flux_reference_image", {
          project_folder: projectInput.value || state.projectFolder,
          reference_type: "subject",
          name: subject.name || `subject_${index + 1}`,
          image,
        });
        await applySubjectImage(subject, index, saved, prompt);
        if (useZImage) {
          advanceZImageSeedAfterRun(zSettings);
          zSettings = cloneZImageSettings(state.zimageSettings);
          syncZImageSettingsPanel();
        }
        renderAll();
      }
      refs.use_subject_reference = true;
      useSubject.input.checked = true;
      if (!useFlowGpt && !useOwnServer) {
        setInlineProgress("Cleaning memory after subject references...", 94);
        await runImageMemoryCleanupQuiet(progress, "subject references", 94);
      }
      setInlineProgress("Subject reference images ready.", 100);
      progress.set(`Created ${promptJobs.length} subject reference image${promptJobs.length === 1 ? "" : "s"}.`, 100);
      progress.close(1800);
      hideInlineProgress();
      toast(`Created ${promptJobs.length} subject reference image${promptJobs.length === 1 ? "" : "s"} with ${workflowLabel}.`);
    } catch (error) {
      if (ranWorkflow && !useFlowGpt) {
        setInlineProgress("Cleaning memory after failed subject reference batch...", 100);
        await runImageMemoryCleanupQuiet(progress, "failed subject references", 100);
      }
      setInlineProgress(`Error:\n${String(error?.message || error)}`, 100);
      progress?.set(`Error:\n${String(error?.message || error)}`, 100);
      toast(String(error?.message || error), true);
    } finally {
      createAllMissingSubjectImages.disabled = false;
      extractSubjects.disabled = false;
      createAllMissingSubjectImages.textContent = "Generate Missing Images";
    }
  }

  async function describeReferenceItemsWithGemma(items, referenceType, options = {}) {
    const failedIds = new Set((options.failedIds || []).map((value) => String(value)));
    const jobs = items
      .filter((item) => item?.target && hasReferenceImage(item.target.image || {})
        && (failedIds.size ? failedIds.has(String(item.target.id || "")) : !String(item.target.description || "").trim()));
    if (!jobs.length) {
      toast(referenceType === "location" ? "No location images are missing descriptions." : "No character images are missing descriptions.");
      return 0;
    }
    const progress = createProgressWindow(referenceType === "location" ? "Describing locations" : "Describing characters", { zIndex: 100008 });
    let completed = 0;
    const failures = [];
    try {
      for (let index = 0; index < jobs.length; index += 1) {
        const { target, label } = jobs[index];
        const isLast = index === jobs.length - 1;
        try {
          progress.set(`Vision Gemma describing ${referenceType} image...\n${index + 1}/${jobs.length}: ${label || target.name || referenceType}\n${gemmaRunnerLine({ vision: true })}`, 8 + Math.round((index / Math.max(1, jobs.length)) * 84));
          await describeReferenceImageWithGemma(target, referenceType, {
            unloadAfter: options.keepLoaded ? isLast : true,
            clearBeforeLoad: index === 0 && Boolean(options.clearBeforeLoad),
          });
          if (referenceType === "subject" && refs.subject_count === 1) {
            subjectDescription.value = target.description || "";
            refs.subject.description = target.description || "";
          }
          completed += 1;
          renderAll();
          await autoSaveSessionQuiet(`Gemma described ${referenceType} ${label || target.name || index + 1}`);
        } catch (error) {
          if (!isRecoverableBuildGemmaError(error)) throw error;
          failures.push({
            key: `reference-description:${referenceType}:${target.id}`,
            segmentId: String(target.id || ""),
            sceneLabel: label || target.name || referenceType,
            error: String(error?.message || error),
            raw: String(error?.message || error),
          });
          progress.set(`${label || target.name || referenceType} skipped. Continuing with the remaining descriptions...`, 8 + Math.round((index / Math.max(1, jobs.length)) * 84));
        }
      }
      progress.set(`Gemma descriptions complete.\nUpdated ${completed} ${referenceType}${completed === 1 ? "" : "s"}.${failures.length ? ` ${failures.length} skipped.` : ""}`, 100);
      progress.close(1800);
      toast(`Gemma described ${completed} ${referenceType}${completed === 1 ? "" : "s"}${failures.length ? ` with ${failures.length} skipped` : ""}.`, Boolean(failures.length));
      if (failures.length) showGemmaBatchFailures(failures, {
        retryHandler: (failed) => describeReferenceItemsWithGemma(items, referenceType, {
          ...options,
          failedIds: failed.map((item) => item.segmentId),
        }),
      });
      return completed;
    } catch (error) {
      progress.set(`Error:\n${String(error?.message || error)}`, 100);
      toast(String(error?.message || error), true);
      return completed;
    }
  }

  async function describeSingleReferenceWithGemma(target, referenceType, label = "") {
    const effectiveType = referenceType === "subject" ? (target?.reference_type || "character") : referenceType;
    const progress = createProgressWindow(referenceType === "location" ? "Describing location" : "Describing reference", { zIndex: 100008 });
    try {
      progress.set(`Vision Gemma describing ${effectiveType} image...\n${label || target?.name || effectiveType}\n${gemmaRunnerLine({ vision: true })}`, 18);
      const description = await describeReferenceImageWithGemma(target, referenceType, { unloadAfter: true, clearBeforeLoad: false });
      applyReferenceDescription(referenceType, target, description);
      renderAll();
      await autoSaveSessionQuiet(`Gemma described ${effectiveType}`);
      progress.set("Description updated.", 100);
      progress.close(1200);
      toast(referenceType === "location" ? "Location description updated." : "Reference description updated.");
    } catch (error) {
      progress.set(`Error:\n${String(error?.message || error)}`, 100);
      toast(String(error?.message || error), true);
    }
  }

  function runFluxReferenceWithKrea2(referenceType, target, sourceText, name = "", generatorSettings = {}) {
    return runFluxReferenceWithComfyGraph(referenceType, target, sourceText, name, {
      label: "Krea2",
      workflowLabel: "Krea 2",
      build: (prompt) => postJson("/vrgdg/workflow_runner/build_krea2_2pass_prompt", krea2ReferencePayload(prompt, generatorSettings.krea2 || {})),
    });
  }

  function runFluxReferenceWithH3(referenceType, target, sourceText, name = "", generatorSettings = {}) {
    return runFluxReferenceWithComfyGraph(referenceType, target, sourceText, name, {
      label: "H3 Image", workflowLabel: "H3 Image", imageModel: "minimax_h3_image",
      build: (prompt) => postJson("/vrgdg/workflow_runner/build_h3_image_prompt", h3ReferencePayload(prompt, generatorSettings.h3 || {})),
    });
  }

  function runFluxReferenceWithMoss(referenceType, target, sourceText, name = "", generatorSettings = {}) {
    return runFluxReferenceWithComfyGraph(referenceType, target, sourceText, name, {
      label: "MOSS-Image",
      workflowLabel: "MOSS-Image",
      build: (prompt) => postJson("/vrgdg/workflow_runner/build_moss_image_prompt", mossReferencePayload(prompt, generatorSettings.moss || {})),
    });
  }

  async function runFluxReferenceWithComfyGraph(referenceType, target, sourceText, name, { label, workflowLabel, build, imageModel = "" }) {
    const text = String(sourceText || "").trim();
    if (!text) {
      toast(referenceType === "subject" ? "Enter a subject description first." : "Enter a location description first.", true);
      return;
    }
    const modelFile = String(t2iTextGemmaModelSelect.value || i2vTextGemmaModelSelect.value || "").trim();
    let progress = null;
    let ranWorkflow = false;
    try {
      setInlineProgress(referenceType === "subject" ? "Creating subject prompt with Gemma..." : "Creating location prompt with Gemma...", 8);
      progress = createProgressWindow(referenceType === "subject" ? "Creating subject reference" : "Creating location reference", { zIndex: 100008 });
      progress.set(`Creating reference prompt with Gemma...\n${gemmaRunnerLine()}`, 8);
      const styleTheme = state.useVrgdgTextContext ? await loadContextTextQuiet(themeStyleInput.value) : "";
      const promptData = await postJson("/vrgdg/music_builder/reference_image_prompt", {
        ...textGemmaRunnerPayload(),
        model_file: modelFile,
        reference_type: referenceType,
        image_edit_model: imageModel,
        project_folder: projectInput.value || state.projectFolder,
        source_text: text,
        style_theme: styleTheme,
        unload_after: true,
      }, 3 * 60 * 1000);
      setInlineProgress(`Building ${workflowLabel} workflow...`, 28);
      progress.set(`Building ${workflowLabel} workflow...`, 28);
      const built = await build(promptData.prompt);
      setInlineProgress(`Queueing ${label} reference workflow...`, 42);
      progress.set(`Queueing ${label} reference workflow...`, 42);
      const queued = await queueWorkflowPrompt(built.prompt);
      const promptId = queued?.prompt_id;
      if (!promptId) throw new Error(`ComfyUI queued the ${label} reference but did not return a prompt_id.`);
      ranWorkflow = true;
      const images = await waitForImages(promptId, (message) => {
        setInlineProgress(`${message}\nPrompt ID: ${promptId}`, 66);
        progress?.set(`${message}\nPrompt ID: ${promptId}`, 66);
      });
      const image = images[images.length - 1];
      if (!image) throw new Error(`${label} did not return a reference image.`);
      setInlineProgress("Saving reference image into the project...", 88);
      progress.set("Saving reference image into the project...", 88);
      const saved = await postJson("/vrgdg/music_builder/save_flux_reference_image", {
        project_folder: projectInput.value || state.projectFolder,
        reference_type: referenceType,
        name: name || text.slice(0, 48) || referenceType,
        image,
      });
      target.image.path = saved.saved_path || "";
      target.image.data = "";
      target.image.name = `${name || referenceType}.png`;
      await describeGeneratedReference(referenceType, target, promptData.prompt);
      await persistGeneratedReferenceImage(referenceType, target);
      renderAll();
      setInlineProgress(`Cleaning memory after ${label} reference...`, 94);
      await runImageMemoryCleanupQuiet(progress, `${label} reference`, 94);
      setInlineProgress("Reference image ready.", 100);
      progress.set("Reference image ready.", 100);
      progress.close(1300);
      hideInlineProgress();
      toast(referenceType === "subject" ? `Subject reference created with ${label}.` : `Location reference created with ${label}.`);
    } catch (error) {
      if (ranWorkflow) {
        setInlineProgress(`Cleaning memory after failed ${label} reference...`, 100);
        await runImageMemoryCleanupQuiet(progress, `failed ${label} reference`, 100);
      }
      setInlineProgress(`Error:\n${String(error?.message || error)}`, 100);
      progress?.set(`Error:\n${String(error?.message || error)}`, 100);
      toast(String(error?.message || error), true);
    }
  }

  const OWN_SERVER_IMAGE_STORAGE_KEY = "vrgdg_own_server_image_settings";
  const DEFAULT_OWN_SERVER_IMAGE_SETTINGS = { image_model: "", width: 1024, height: 1024, steps: 0, seed: "" };

  function loadOwnServerImageSettings() {
    try {
      const saved = JSON.parse(window.localStorage.getItem(OWN_SERVER_IMAGE_STORAGE_KEY) || "{}");
      return { ...DEFAULT_OWN_SERVER_IMAGE_SETTINGS, ...(saved && typeof saved === "object" ? saved : {}) };
    } catch (_error) {
      return { ...DEFAULT_OWN_SERVER_IMAGE_SETTINGS };
    }
  }

  function saveOwnServerImageSettings(settings) {
    try {
      window.localStorage.setItem(OWN_SERVER_IMAGE_STORAGE_KEY, JSON.stringify(settings));
    } catch (_error) {
      // Per-viewer convenience only.
    }
  }

  // The Custom Server card of the single and the batch generate dialogs. Its settings are the image request fields.
  function ownServerEngineCard({ batch = false } = {}) {
    const ownSaved = loadOwnServerImageSettings();
    const ownImageModel = makeInput(String(ownSaved.image_model || ""));
    const ownImageWidth = makeInput(String(ownSaved.width || 1024), "number");
    const ownImageHeight = makeInput(String(ownSaved.height || 1024), "number");
    const ownImageSteps = makeInput(String(ownSaved.steps || 0), "number");
    const ownImageSeed = makeInput(String(ownSaved.seed ?? ""), "number");
    for (const input of [ownImageWidth, ownImageHeight]) {
      input.min = "256";
      input.max = "2048";
      input.step = "32";
    }
    ownImageSteps.min = "0";
    ownImageSeed.min = "0";
    const readOwnImage = () => {
      const settings = {
        image_model: ownImageModel.value.trim(),
        width: Number(ownImageWidth.value) || 1024,
        height: Number(ownImageHeight.value) || 1024,
        steps: Math.max(0, Math.floor(Number(ownImageSteps.value) || 0)),
        seed: ownImageSeed.value.trim() === "" ? "" : Math.max(0, Math.floor(Number(ownImageSeed.value) || 0)),
      };
      saveOwnServerImageSettings(settings);
      return settings;
    };
    const ownServerHelp = document.createElement("div");
    ownServerHelp.textContent = "Calls /v1/images/generations with the LLM Runner's Custom Server URL and API key. Set the LLM Runner to Custom Server first.";
    ownServerHelp.style.cssText = "font-size:12px;color:#94a3b8;line-height:1.4;";
    const pair = (...fields) => {
      const row = document.createElement("div");
      row.style.cssText = "display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;";
      row.append(...fields);
      return row;
    };
    return {
      key: "own_server", heading: "Custom Server", tagline: "Any OpenAI-compatible image endpoint.",
      actionLabel: `Use Custom Server${batch ? " For All Missing" : ""}`,
      body: [
        ownServerHelp,
        makeField("Image model (optional)", ownImageModel),
        pair(makeField("Width", ownImageWidth), makeField("Height", ownImageHeight)),
        pair(makeField("Steps (0 = default)", ownImageSteps), makeField("Seed (blank = random)", ownImageSeed)),
      ],
      settings: readOwnImage,
    };
  }

  function ownServerRunnerMissing() {
    if (state.textGemmaRunner === "own_server") return false;
    toast("Set the LLM Runner to Custom Server first. Image generation uses its URL, API key and model.", true);
    return true;
  }

  // One picture from the Custom Server's image endpoint, saved in the project. Answers like save_flux_reference_image.
  function ownServerReferenceImage(referenceType, prompt, name, imageSettings = {}) {
    return postJson("/vrgdg/music_builder/own_server_reference_image", {
      ...textGemmaRunnerPayload(),
      prompt,
      image_model: imageSettings.image_model || "",
      width: imageSettings.width,
      height: imageSettings.height,
      steps: imageSettings.steps,
      seed: imageSettings.seed,
      project_folder: projectInput.value || state.projectFolder,
      reference_type: referenceType,
      name,
    }, 12 * 60 * 1000);
  }

  async function runFluxReferenceWithOwnServer(referenceType, target, sourceText, name = "", imageSettings = {}) {
    const text = String(sourceText || "").trim();
    if (!text) {
      toast(referenceType === "subject" ? "Enter a subject description first." : "Enter a location description first.", true);
      return;
    }
    if (ownServerRunnerMissing()) return;
    let progress = null;
    try {
      setInlineProgress(referenceType === "subject" ? "Creating subject prompt with Custom Server..." : "Creating location prompt with Custom Server...", 8);
      progress = createProgressWindow(referenceType === "subject" ? "Creating subject reference" : "Creating location reference", { zIndex: 100008 });
      progress.set(`Creating reference prompt...\n${gemmaRunnerLine()}`, 8);
      const styleTheme = state.useVrgdgTextContext ? await loadContextTextQuiet(themeStyleInput.value) : "";
      const promptData = await postJson("/vrgdg/music_builder/reference_image_prompt", {
        ...textGemmaRunnerPayload(),
        model_file: String(t2iTextGemmaModelSelect.value || i2vTextGemmaModelSelect.value || "").trim(),
        reference_type: referenceType,
        source_text: text,
        style_theme: styleTheme,
        unload_after: true,
      }, 3 * 60 * 1000);
      setInlineProgress("Generating the image on the Custom Server...", 40);
      progress.set("Generating the image on the Custom Server...", 40);
      const saved = await ownServerReferenceImage(referenceType, promptData.prompt, name || text.slice(0, 48) || referenceType, imageSettings);
      if (!target.image) target.image = { path: "", data: "", name: "" };
      target.image.path = saved.saved_path || "";
      target.image.data = "";
      target.image.name = `${name || referenceType}.png`;
      await describeGeneratedReference(referenceType, target, promptData.prompt);
      await persistGeneratedReferenceImage(referenceType, target);
      renderAll();
      setInlineProgress("Reference image ready.", 100);
      progress.set("Reference image ready.", 100);
      progress.close(1300);
      hideInlineProgress();
      toast(referenceType === "subject" ? "Subject reference created with the Custom Server." : "Location reference created with the Custom Server.");
    } catch (error) {
      setInlineProgress(`Error:\n${String(error?.message || error)}`, 100);
      progress?.set(`Error:\n${String(error?.message || error)}`, 100);
      toast(String(error?.message || error), true);
    }
  }

  function createFluxReferenceWithZImage(referenceType, target, sourceText, name = "") {
    const text = String(sourceText || "").trim();
    const generatorControls = buildReferenceGeneratorControls();
    const subjectOptionsCard = document.createElement("div");
    subjectOptionsCard.style.cssText = "border:1px solid #334155;border-radius:8px;background:#0f172a;padding:12px;display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:12px;align-items:start;";
    const subjectOptionsLeft = document.createElement("div");
    subjectOptionsLeft.style.cssText = "display:flex;flex-direction:column;gap:10px;min-width:0;";
    const subjectOptionsRight = document.createElement("div");
    subjectOptionsRight.style.cssText = "display:flex;flex-direction:column;gap:10px;min-width:0;";
    const subjectMode = makeSelect([
      { value: "description_only", label: "Use description only" },
      { value: "invent_from_lyrics", label: "Invent character from lyrics/style" },
      { value: "description_lyrics", label: "Use description + lyrics/style" },
      { value: "image_description", label: "Use image/description identity" },
      { value: "image_lyrics", label: "Use image identity + lyrics/style" },
      { value: "all", label: "Use everything" },
    ], "description_only");
    const savedDraft = target?.reference_generation_draft && typeof target.reference_generation_draft === "object" ? target.reference_generation_draft : {};
    if (referenceType === "subject" && savedDraft.subject_mode && Array.from(subjectMode.options).some((option) => option.value === savedDraft.subject_mode)) {
      subjectMode.value = savedDraft.subject_mode;
    }
    const subjectLabel = makeInput(savedDraft.subject_label || target?.name || name || "");
    subjectLabel.placeholder = "lead performer, the woman, villain, dancer...";
    const genderRole = makeInput(savedDraft.gender_role || "");
    genderRole.placeholder = "optional: female lead singer, older male narrator, nonbinary dancer...";
    const songStyle = document.createElement("textarea");
    songStyle.value = savedDraft.song_style || "";
    songStyle.placeholder = "Optional song / visual style: dark synthpop, southern gothic, glossy K-pop, VHS horror...";
    songStyle.style.cssText = "min-height:58px;resize:vertical;border:1px solid #3f3f46;border-radius:6px;background:#09090b;color:#f8fafc;padding:8px;font-size:12px;line-height:1.35;";
    const lyricsInput = document.createElement("textarea");
    lyricsInput.value = savedDraft.lyrics_context || locationScoutLyricsPayloadForGpt() || lyricsFromSegmentsForPromptCreator(state.segments || []);
    lyricsInput.placeholder = "Optional lyrics/dialogue context...";
    lyricsInput.style.cssText = "min-height:100px;resize:vertical;border:1px solid #3f3f46;border-radius:6px;background:#09090b;color:#f8fafc;padding:8px;font-size:12px;line-height:1.35;font-family:monospace;";
    const extraDirection = document.createElement("textarea");
    extraDirection.value = savedDraft.extra_direction || "";
    extraDirection.placeholder = "Optional extra direction: age, wardrobe, hair, era, attitude, what to avoid...";
    extraDirection.style.cssText = "min-height:70px;resize:vertical;border:1px solid #3f3f46;border-radius:6px;background:#09090b;color:#f8fafc;padding:8px;font-size:12px;line-height:1.35;";
    const subjectSourceGrid = document.createElement("div");
    subjectSourceGrid.style.cssText = "display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;";
    subjectSourceGrid.append(
      makeField("Generate subject from", subjectMode),
      makeField("Subject label", subjectLabel),
      makeField("Gender / role", genderRole),
      makeField("Song / visual style", songStyle),
    );
    subjectOptionsLeft.append(subjectSourceGrid, makeField("Extra user direction", extraDirection));
    subjectOptionsRight.append(makeField("Lyrics / dialogue context", lyricsInput));
    subjectOptionsCard.append(subjectOptionsLeft, subjectOptionsRight);
    const hasSubjectImage = () => hasReferenceImage(target?.image || {});
    const subjectImageNote = document.createElement("div");
    subjectImageNote.style.cssText = "font-size:11px;color:#94a3b8;line-height:1.35;";
    const syncSubjectModeHint = () => {
      const needsImage = /^image_|^all$/.test(subjectMode.value || "");
      subjectImageNote.textContent = needsImage
        ? hasSubjectImage()
          ? llmText("This subject already has an image. Gemma will use the row description/image identity notes as identity guidance while creating the new reference sheet prompt.")
          : "No subject image is loaded yet. This mode will still use text, but upload/drop an image first if you want image identity guidance."
        : "Description and lyrics/style modes do not require an uploaded image.";
    };
    subjectMode.addEventListener("change", syncSubjectModeHint);
    subjectOptionsLeft.append(subjectImageNote);
    syncSubjectModeHint();
    lyricsInput.style.minHeight = "190px";
    const persistReferenceGenerationDraft = () => {
      if (!target || typeof target !== "object") return;
      target.reference_generation_draft = {
        subject_mode: subjectMode.value || "description_only",
        subject_label: String(subjectLabel.value || ""),
        gender_role: String(genderRole.value || ""),
        song_style: String(songStyle.value || ""),
        lyrics_context: String(lyricsInput.value || ""),
        extra_direction: String(extraDirection.value || ""),
      };
      if (referenceType === "subject") {
        const matchingSubject = refs.subjects.find((subject) => subject === target || (subject.id && subject.id === target.id));
        if (matchingSubject) matchingSubject.reference_generation_draft = target.reference_generation_draft;
        if (refs.subject_count === 1 && (!matchingSubject || refs.subjects[0]?.id === matchingSubject.id || target === refs.subject)) {
          refs.subject.reference_generation_draft = target.reference_generation_draft;
          if (refs.subjects[0]) refs.subjects[0].reference_generation_draft = target.reference_generation_draft;
        }
      }
    };
    [subjectMode, subjectLabel, genderRole, songStyle, lyricsInput, extraDirection].forEach((control) => {
      control.addEventListener("input", persistReferenceGenerationDraft);
      control.addEventListener("change", persistReferenceGenerationDraft);
    });
    const subjectSourceTextForRun = () => {
      persistReferenceGenerationDraft();
      if (referenceType !== "subject") return text;
      const mode = subjectMode.value || "description_only";
      const label = String(subjectLabel.value || target?.name || name || "Subject").trim();
      const description = String(target?.description || text || "").trim();
      const type = String(target?.reference_type || "character").trim() || "character";
      const includeDescription = ["description_only", "description_lyrics", "image_description", "all"].includes(mode);
      const includeLyrics = ["invent_from_lyrics", "description_lyrics", "image_lyrics", "all"].includes(mode);
      const includeImage = ["image_description", "image_lyrics", "all"].includes(mode);
      const parts = [
        `Generation mode: ${mode.replace(/_/g, " ")}`,
        `Subject label: ${label || "Subject"}`,
        `Reference type: ${type}`,
      ];
      if (includeDescription) parts.push(`Existing description:\n${description || "(none provided)"}`);
      if (includeImage) {
        const image = target?.image || {};
        parts.push(`Reference image guidance:\n${hasReferenceImage(image) ? `Use the already loaded subject image identity as guidance. Image name/path: ${image.name || image.path || "loaded image"}.` : "No image is currently loaded; rely on text context only."}`);
      }
      if (includeLyrics) parts.push(`Lyrics / dialogue context:\n${String(lyricsInput.value || "").trim() || "(none provided)"}`);
      if (String(songStyle.value || "").trim()) parts.push(`Song / visual style:\n${String(songStyle.value || "").trim()}`);
      if (String(genderRole.value || "").trim()) parts.push(`Gender / role:\n${String(genderRole.value || "").trim()}`);
      if (String(extraDirection.value || "").trim()) parts.push(`Extra user direction:\n${String(extraDirection.value || "").trim()}`);
      if (!includeDescription && !includeLyrics && !String(extraDirection.value || "").trim()) {
        parts.push(`Existing description:\n${description || label || "Create a visually distinctive character that fits the project."}`);
      }
      return parts.join("\n\n");
    };

    let runText = "";
    const runners = {
      zimage: (settings) => runFluxReferenceWithZImage(referenceType, target, runText, name, settings),
      krea2: (settings) => runFluxReferenceWithKrea2(referenceType, target, runText, name, settings),
      moss_image: (settings) => runFluxReferenceWithMoss(referenceType, target, runText, name, settings),
      minimax_h3_image: (settings) => runFluxReferenceWithH3(referenceType, target, runText, name, settings),
      flow_gpt: () => runFluxReferenceWithFlowGpt(referenceType, target, runText, name),
    };
    const cards = referenceEngineCards(generatorControls).map((card) => ({ ...card, run: runners[card.key] }));
    cards.push({ ...ownServerEngineCard(), run: (settings) => runFluxReferenceWithOwnServer(referenceType, target, runText, name, settings) });
    openReferenceGeneratorShell({
      title: `Generate ${referenceType === "subject" ? "Subject" : "Location"} Reference`,
      subtitle: referenceType === "subject"
        ? llmText("Choose what Gemma builds the character from, then pick an image workflow.")
        : llmText("Gemma writes the location prompt from its description, then the workflow you pick draws it."),
      note: referenceType === "subject"
        ? "Lyrics/style modes can invent a character that fits the song. Run it again if you do not like the result."
        : "",
      top: referenceType === "subject" ? [subjectOptionsCard] : [],
      cards,
      onRun: () => {
        runText = subjectSourceTextForRun();
        if (String(runText || "").trim()) return true;
        toast(referenceType === "subject" ? "Enter a subject description, lyrics, or extra direction first." : "Enter a location description first.", true);
        return false;
      },
      onClose: () => {
        persistReferenceGenerationDraft();
        autoSaveSessionQuiet("reference generation draft saved").catch(() => null);
      },
    });
  }

  function openMissingSubjectImageGeneratorDialog() {
    ensureSubjectCount();
    if (refs.subject_count === 1 && refs.subjects[0]) {
      refs.subjects[0].name = subjectNameInput.value || refs.subjects[0].name || refs.subject.name || "Subject";
      refs.subjects[0].reference_type = subjectTypeSelect.value || refs.subjects[0].reference_type || refs.subject.reference_type || "character";
      refs.subjects[0].description = subjectDescription.value || refs.subjects[0].description || refs.subject.description || "";
      refs.subject = { ...refs.subject, ...refs.subjects[0], image: refs.subjects[0].image || refs.subject.image || { path: "", data: "", name: "" } };
    }
    const missingCount = refs.subjects
      .filter((subject) => {
        const image = subject?.image || {};
        return String(subject?.name || subject?.description || "").trim()
          && !String(image.path || image.data || "").trim();
      }).length;
    if (!missingCount) {
      toast("All listed subjects already have images, or no usable subjects were found.");
      return;
    }
    const cards = referenceEngineCards(buildReferenceGeneratorControls(), { batch: true })
      .concat(ownServerEngineCard({ batch: true }))
      .map((card) => ({ ...card, run: (settings) => createMissingSubjectReferencesWithImageWorkflow(card.key, settings) }));
    openReferenceGeneratorShell({
      title: "Generate Missing Subject Images",
      subtitle: llmText(`Gemma writes a prompt for each of the ${missingCount} subject${missingCount === 1 ? "" : "s"} without an image, then the workflow you pick draws them all.`),
      cards,
    });
  }

  function openMissingLocationImageGeneratorDialog() {
    const missingCount = refs.locations
      .filter((location) => {
        const image = location?.image || {};
        return String(location?.name || location?.description || "").trim()
          && !String(image.path || image.data || "").trim();
      }).length;
    if (!missingCount) {
      toast("All listed locations already have images, or no usable locations were found.");
      return;
    }
    const cards = referenceEngineCards(buildReferenceGeneratorControls(), { batch: true })
      .concat(ownServerEngineCard({ batch: true }))
      .map((card) => ({ ...card, run: (settings) => createMissingLocationReferencesWithZImage(card.key, settings) }));
    openReferenceGeneratorShell({
      title: "Generate Missing Location Images",
      subtitle: llmText(`Gemma writes a prompt for each of the ${missingCount} location${missingCount === 1 ? "" : "s"} without an image, then the workflow you pick draws them all.`),
      cards,
    });
  }

  return {
    applyReferenceDescription, createFluxReferenceWithZImage, describeReferenceItemsWithGemma,
    describeSingleReferenceWithGemma, openMissingLocationImageGeneratorDialog,
    openMissingSubjectImageGeneratorDialog,
  };
}
