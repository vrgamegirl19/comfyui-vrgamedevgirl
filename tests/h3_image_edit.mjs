import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";

function declaration(path, name) {
  const source = fs.readFileSync(new URL(path, import.meta.url), "utf8");
  const start = source.indexOf(`function ${name}(`);
  assert.ok(start >= 0, `${name} is present`);
  return source.slice(start, source.indexOf("\n}", start) + 2);
}
const context = vm.createContext({});
for (const [path, name] of [
  ["../web/music_video_builder/model_settings.mjs", "defaultFluxKleinSettings"],
  ["../web/music_video_builder/model_settings.mjs", "cloneFluxKleinSettings"],
  ["../web/music_video_builder/image_generation.mjs", "fluxKleinLoraPayload"],
  ["../web/music_video_builder/image_prompts.mjs", "builderImageInstructionKey"],
]) vm.runInContext(declaration(path, name), context);
const stored = {
  image_edit_model: "minimax_h3_image", width: 5472, height: 3072,
  output_width: 1280, output_height: 720, seed: 0,
  steps: 4, cfg: 1, sampler_name: "lcm", scheduler: "simple", denoise: 1,
  use_loras: true, lora_count: 2,
  loras: [{name: "custom-a.safetensors", strength: 0}, {name: "custom-b.safetensors", strength: 0.4}],
  image_edit_presets: {flux_klein: {width: 1024, height: 576}},
};
context.stored = stored;
const settings = vm.runInContext("cloneFluxKleinSettings(stored)", context);
assert.equal(settings.width, 5472);
assert.equal(settings.height, 3072);
assert.equal(settings.output_width, 1280);
assert.equal(settings.output_height, 720);
assert.equal(settings.seed, 0);
assert.equal(settings.image_edit_presets.flux_klein.width, 1024);
const payload = vm.runInContext("fluxKleinLoraPayload(cloneFluxKleinSettings(stored))", context);
assert.equal(payload.image_edit_model, "minimax_h3_image");
assert.equal(payload.output_width, 1280);
assert.equal(payload.steps, 4);
assert.equal(payload.strength_1, 0);
assert.equal(payload.lora_2, "custom-b.safetensors");
assert.equal(vm.runInContext('builderImageInstructionKey("flux_klein", stored)', context), "minimax_h3_image_t2i");
assert.equal(vm.runInContext('builderImageInstructionKey("flux_klein")', context), "flux_klein_t2i");
context.stored = {...stored, use_loras: false};
assert.equal(vm.runInContext("fluxKleinLoraPayload(stored).lora_count", context), 0);
assert.equal(vm.runInContext("fluxKleinLoraPayload(stored).lora_1", context), "[none]");
context.stored = {...stored, lora_count: 1};
assert.equal(vm.runInContext("fluxKleinLoraPayload(stored).lora_2", context), "[none]");
console.log("H3 Image: settings, output resize, LoRA controls and prompt instruction routing passed.");

// Exercise the actual main selector and its existing-mode delegation.
const panelSource = fs.readFileSync(new URL("../web/music_video_builder/image_panels.mjs", import.meta.url), "utf8");
assert.ok(!panelSource.includes("data-image-edit-engine"), "there is no second engine dropdown");
const makeElement = () => ({style: {}, dataset: {}, append() {}, setAttribute() {}});
const clicks = [];
const uiState = {imageModelMode: "zimage", fluxKleinSettings: {image_edit_model: "flux_klein", unet_name: "my-flux.safetensors", width: 1024, height: 576, loras: [{name: "my-lora", strength: 0.7}]}};
const ui = vm.createContext({
  document: {createElement: makeElement},
  makeImageModelCard: (label, value) => ({textContent: label, dataset: {model: value}, click() {clicks.push(value); uiState.imageModelMode = value;}}),
  makeSelect: (options, value) => ({...makeElement(), options, value}),
  state: uiState, activeFluxKleinSettings: () => uiState.fluxKleinSettings,
  activeSegment: () => null, hasMultiSceneBatchSelection: () => false,
  applyImageSettingsToMultiSelection() {}, pushHistory() {}, syncFluxKleinPanel() {},
  getJson: async () => ({settings: {image_edit_model: "minimax_h3_image", unet_name: "h3.safetensors", width: 5472, height: 3072, output_width: 1920, output_height: 1080}}),
  defaultFluxKleinSettings: context.defaultFluxKleinSettings,
  toast: (error) => {throw new Error(error);},
});
const chooserStart = panelSource.indexOf('  const imageModelChooserWrap =');
const chooserEnd = panelSource.indexOf('  const zImageModePanel =', chooserStart);
vm.runInContext(panelSource.slice(chooserStart, chooserEnd), ui);
const options = vm.runInContext('imageModelSelect.options', ui);
for (const mode of ["zimage", "flux_klein", "minimax_h3_image", "nano_banana", "ernie_image", "krea2_2pass", "flow_gpt", "z_enhance", "custom_image"]) {
  assert.ok(options.some((item) => item.value === mode), `${mode} remains in the main model list`);
}
assert.equal(options.find(item => item.value === "flux_klein").label, "Flux Klein");
const handlerStart = panelSource.indexOf('  const selectExistingImageMode =');
const handlerEnd = panelSource.indexOf('  for (const input of fluxKleinPanel.querySelectorAll', handlerStart);
vm.runInContext(panelSource.slice(handlerStart, handlerEnd), ui);
await vm.runInContext('imageModelSelect.value = "minimax_h3_image"; imageModelSelect.onchange()', ui);
assert.equal(uiState.fluxKleinSettings.image_edit_model, "minimax_h3_image");
assert.equal(uiState.fluxKleinSettings.width, 5472);
await vm.runInContext('imageModelSelect.value = "zimage"; imageModelSelect.onchange()', ui);
assert.equal(clicks.at(-1), "zimage");
await vm.runInContext('imageModelSelect.value = "flux_klein"; imageModelSelect.onchange()', ui);
assert.equal(uiState.fluxKleinSettings.unet_name, "my-flux.safetensors");
assert.equal(uiState.fluxKleinSettings.loras[0].name, "my-lora");
console.log("Main image selector: all existing modes retained, H3 added, Flux settings restored.");

const referenceSource = fs.readFileSync(new URL("../web/music_video_builder/reference_generation.mjs", import.meta.url), "utf8");
function nestedReferenceFunction(name) {
  const start = referenceSource.indexOf(`  function ${name}(`);
  assert.ok(start >= 0);
  return referenceSource.slice(start, referenceSource.indexOf("\n  }", start) + 4);
}
const referenceRequests = [];
const referenceSettings = {unet_name: "chosen-h3.safetensors", output_width: 1280, output_height: 720,
  use_loras: true, lora_count: 1, loras: [{name: "chosen-lora.safetensors", strength: 0.3}], seed: 0};
const referenceUi = vm.createContext({
  document: {createElement: makeElement}, makeField: (label, control) => ({label, control}),
  postJson: async (route, payload) => {referenceRequests.push({route, payload}); return {prompt: {}};},
  runFluxReferenceWithComfyGraph: (type, target, text, name, options) => options.build(text),
});
vm.runInContext(declaration("../web/music_video_builder/reference_generation.mjs", "h3ReferencePayload"), referenceUi);
vm.runInContext(nestedReferenceFunction("runFluxReferenceWithH3"), referenceUi);
vm.runInContext(nestedReferenceFunction("referenceEngineCards"), referenceUi);
referenceUi.settings = referenceSettings;
const disabled = vm.runInContext('h3ReferencePayload("Portrait", {...settings, use_loras: false})', referenceUi);
assert.equal(disabled.use_custom_loras, false);
assert.equal(disabled.lora_count, 0);
assert.equal(disabled.loras.length, 0);
for (const type of ["subject", "location"]) {
  referenceUi.type = type;
  await vm.runInContext('runFluxReferenceWithH3(type, {}, "A new reference", "Reference", {h3: settings})', referenceUi);
  const request = referenceRequests.at(-1);
  assert.equal(request.route, "/vrgdg/workflow_runner/build_h3_image_prompt");
  assert.equal(request.payload.width, 5472);
  assert.equal(request.payload.height, 3072);
  assert.equal(request.payload.output_width, 1280);
  assert.equal(request.payload.loras[0].name, "chosen-lora.safetensors");
  assert.equal(request.payload.image_ingredients.length, 0);
}
referenceUi.controls = new Proxy({h3: {panel: {}, read: async () => referenceSettings}}, {get: (object, key) => object[key] || {}});
for (const batch of [false, true]) {
  referenceUi.batch = batch;
  const cards = vm.runInContext('referenceEngineCards(controls, {batch})', referenceUi);
  for (const key of ["zimage", "krea2", "moss_image", "minimax_h3_image", "flow_gpt"]) assert.ok(cards.some(card => card.key === key));
  const h3 = cards.find(card => card.key === "minimax_h3_image");
  assert.equal((await h3.settings()).h3, referenceSettings);
  assert.equal(h3.actionLabel.includes("For All Missing"), batch);
}
assert.equal((referenceSource.match(/const useH3 = workflow === "minimax_h3_image"/g) || []).length, 2, "both batch workflows recognize H3");
assert.equal((referenceSource.match(/h3ReferencePayload\(prompt, generatorSettings\?\.h3/g) || []).length, 2, "both batch workflows build H3 payloads");
console.log("H3 reference generation: subject, location, single and batch cards passed.");

// Use the real reference controls and asynchronous model lists. No installed LoRA is auto-selected.
const fields = new Map();
const storage = new Map();
const wired = new Set();
const control = (value) => ({...makeElement(), value, addEventListener(type, fn) {this[type] = fn;}});
const referenceControls = vm.createContext({
  document: {createElement: makeElement},
  window: {localStorage: {getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value)}},
  makeField: (name, element) => {fields.set(name, element); return element;},
  makeInput: control, makeSelect: (_, value) => control(value),
  makeCheckbox: (name, checked) => {
    const input = {...control(""), checked};
    fields.set(name, input);
    return {input, wrapper: makeElement()};
  },
  makeSearchableLoraPicker: value => {
    const picker = {input: control(value), options: []};
    picker.wrapper = picker;
    return picker;
  },
  wireSearchablePicker: picker => {assert.ok(!wired.has(picker)); wired.add(picker);},
  chooseModelValue: (_, value) => value,
  zUnetPicker: {}, zClipPicker: {}, zVaePicker: {},
  getJson: async route => route.endsWith("/lora_list")
    ? {loras: ["installed.safetensors"]} : {settings: {unet_name: "diffusion", clip_name: "encoder", vae_name: "vae", use_loras: false, lora_count: 0}},
});
for (const name of ["referenceGeneratorPickerOptions", "setReferenceGeneratorOptions"]) {
  vm.runInContext(declaration("../web/music_video_builder/reference_generation.mjs", name), referenceControls);
}
vm.runInContext(nestedReferenceFunction("buildH3ReferenceControls"), referenceControls);
const controls = referenceControls.buildH3ReferenceControls();
const initial = await controls.read();
assert.equal(initial.use_loras, false);
assert.equal(initial.lora_count, 0);
assert.ok(initial.loras.every(item => item.name === "[none]"));
assert.ok(fields.get("LoRA 1").options.includes("installed.safetensors"));
const toggle = fields.get("Use H3 Image LoRAs");
toggle.checked = true;
toggle.change();
fields.get("LoRA count").value = "2";
fields.get("LoRA count").input();
fields.get("LoRA 2").input.value = "installed.safetensors";
await controls.read();
const reopened = await referenceControls.buildH3ReferenceControls().read();
assert.equal(reopened.lora_count, 2);
assert.equal(reopened.loras[0].name, "[none]");
assert.equal(reopened.loras[1].name, "installed.safetensors");

const imagePromptsSource = fs.readFileSync(new URL("../web/music_video_builder/image_prompts.mjs", import.meta.url), "utf8");
const storyboardStart = imagePromptsSource.indexOf("  async function generateStoryboardT2IPromptForSegment(");
const storyboardEnd = imagePromptsSource.indexOf("\n  }", storyboardStart) + 4;
const storyboardRequests = [];
const batchState = {imageModelMode: "flux_klein", videoModelMode: "i2v", fluxKleinSettings: {image_edit_model: "minimax_h3_image"}};
const batchSegment = {id: "one", story_beat: "Coastal close-up"};
const batchUi = vm.createContext({
  state: batchState, segment: batchSegment, syncInspector() {}, pushHistory() {}, render() {},
  storyboardScenePayload: () => [{id: "one"}], wizardStoryboardState: () => ({}),
  normalizeBuilderStoryLayer: () => ({}), promptRunnerActionName: () => "LLM",
  textGemmaRunnerPayload: () => ({}), t2iTextGemmaModelSelect: {value: ""}, i2vTextGemmaModelSelect: {value: ""},
  storyboardGptPayload: () => ({}), activeProjectFolderForSave: () => "project",
  postJson: async (route, payload) => {storyboardRequests.push({route, payload});return {prompt: "subject_definitions:\nA singer.\n\nsummary:\nA portrait."};},
  applyMappedTriggerPhrases: text => text, applyImageTriggerToPrompt: text => text,
  syncSegmentT2IPrompt: (segment, text) => {segment.t2i_prompt = text;},
});
vm.runInContext(declaration("../web/music_video_builder/image_prompts.mjs", "builderImageInstructionKey"), batchUi);
vm.runInContext(imagePromptsSource.slice(storyboardStart, storyboardEnd), batchUi);
await vm.runInContext('generateStoryboardT2IPromptForSegment(segment, null, 30, "LLM Image All", {imageMode: "flux_klein"})', batchUi);
assert.equal(storyboardRequests.at(-1).payload.builder_instruction_key, "minimax_h3_image_t2i");
assert.equal(storyboardRequests.at(-1).payload.image_edit_model, "minimax_h3_image");
batchSegment.use_scene_flux_klein_settings = true;
batchSegment.flux_klein_settings = {image_edit_model: "flux_klein"};
await vm.runInContext('generateStoryboardT2IPromptForSegment(segment, null, 30, "LLM Image All", {imageMode: "flux_klein"})', batchUi);
assert.equal(storyboardRequests.at(-1).payload.builder_instruction_key, "flux_klein_t2i");
console.log("LLM Image All: H3 global instructions and per-scene model overrides passed.");

const standaloneSource = fs.readFileSync(new URL("../web/storyboard_builder/prompt_generation.mjs", import.meta.url), "utf8");
const standaloneStart = standaloneSource.indexOf("  function storyboardGemmaPayload(");
const standaloneEnd = standaloneSource.indexOf("\n  }", standaloneStart) + 4;
const standaloneState = {imageMode: "minimax_h3_image", mode: "storyboard_prompts", projectFolder: "project", imagePromptModes: {flux: "flux_klein"}};
const standalone = vm.createContext({state: standaloneState, normalizeStoryLayer: () => ({}),
  storyboardGptPayload: (state) => ({image_model_mode: state.imageMode})});
vm.runInContext(standaloneSource.slice(standaloneStart, standaloneEnd), standalone);
const single = vm.runInContext('storyboardGemmaPayload({id: "h3"})', standalone);
assert.equal(single.builder_instruction_key, "minimax_h3_image_t2i");
assert.equal(single.storyboard_payload.image_model_mode, "minimax_h3_image");
assert.equal(single.project_folder, "project");
const overridden = vm.runInContext('storyboardGemmaPayload({id: "flux"})', standalone);
assert.equal(overridden.builder_instruction_key, "flux_klein_t2i");
standaloneState.mode = "image_to_video_prep";
assert.equal(vm.runInContext('storyboardGemmaPayload({id: "h3"})', standalone).builder_instruction_key, undefined);
console.log("Standalone Storyboard: H3 instructions, scene overrides, and separate video prompting passed.");
