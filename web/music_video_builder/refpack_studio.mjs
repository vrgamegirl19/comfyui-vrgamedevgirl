// RefPack Studio: put a character's face, outfits, voice and more into one RefPack. Laid out like RefMods Studio: the
// pack's details on the left, its parts with their pictures on the right. Saved RefMods are copied as they are. New
// pictures, clips and recordings are uploaded and encoded when the pack is created (POST /vrgdg/refpack/create).
//   editPack: a pack's library entry, to edit it instead of starting a new one
//   draft:    a form to start from (formFromCards)
//   onSaved:  called with the saved pack

import { api } from "../../../scripts/api.js";
import { confirmDestructiveAction } from "./confirm_dialog.mjs";
import { BUILDER_FONT_STACK } from "./constants.mjs";
import { makeButton, makeCheckbox, makeField, makeInput, makeSelect, toast } from "./controls.mjs";
import { buildImageView, cropForRequest, keptSize, measureImage } from "./ref_image_view.mjs";
import { loadRefmodLibrary, refmodLibraryChanged } from "./refmod_card.mjs";
import { QUALITY_PRESETS } from "./refmod_trim.mjs";
import { openRefmodPicker, previewTile, REFPACK_PICKER_ID, refmodPreviewUrl, refpackPreviewUrl } from "./refpack_studio_picker.mjs";
import {
  acceptFor, addBExplainsParts, addNote, changeType, estimatePack, fitDescription, formFromPack, formProblems, mainRoleOf,
  mediaFor, mediaOfFile, needsEncoding, newForm, newPart, offeredParts, orderedSources, PACK_TYPES, PART_DESCRIBE_AS,
  PART_DESCRIPTION_LIMIT, promptingFor, requestFromForm, roleInfo, SCENE_TOKEN_WARNING, slotsFor, sourceLabel, typeInfo,
  uploadedPictures,
} from "./refpack_studio_data.mjs";

const STUDIO_ID = "vrgdg-refpack-studio";
const BACKDROP_STYLE = "position:fixed;inset:0;z-index:100020;background:rgba(0,0,0,.62);display:flex;align-items:center;justify-content:center;padding:16px;";
const BOX_STYLE = `width:min(1720px,calc(100vw - 32px));height:calc(100vh - 32px);box-sizing:border-box;overflow:hidden;border:1px solid #3f3f46;border-radius:8px;background:#111827;color:#f8fafc;box-shadow:0 20px 70px rgba(0,0,0,.55);padding:16px;display:flex;flex-direction:column;gap:12px;font-family:${BUILDER_FONT_STACK};`;
const PANEL_STYLE = "border:1px solid #27272a;border-radius:8px;background:#18181b;padding:12px;display:flex;flex-direction:column;gap:10px;flex:0 0 auto;";
const DROP_STYLE = "border:2px dashed #3f3f46;border-radius:8px;background:#0b1220;padding:10px;display:flex;flex-direction:column;gap:10px;min-width:0;";
const TEXTAREA_STYLE = `width:100%;box-sizing:border-box;border:1px solid #3f3f46;border-radius:6px;background:#18181b;color:#fafafa;padding:8px;font-family:${BUILDER_FONT_STACK};font-size:12px;resize:vertical;`;
const DROP_BUTTONS = { image: "pictures", video: "a video", audio: "a recording" };
// What the Describe button asks the vision model for, per pack type. Motion and voice packs have no pictures to describe.
const DESCRIBE_AS = {
  character: "face_and_hair", creature: "creature", location: "background", outfit: "clothing_men", style: "generic",
  object: "object", prop: "prop", vehicle: "vehicle",
};

let defaultRunner = null;
// The Video Builder's selected LLM, used to describe pictures.
export function setRefPackRunner(runnerPayload) {
  defaultRunner = runnerPayload;
}

const div = (css, text) => {
  const element = document.createElement("div");
  if (css) element.style.cssText = css;
  if (text !== undefined) element.textContent = text;
  return element;
};
const sectionTitle = (text) => div("font-size:13px;font-weight:800;color:#e4e4e7;", text);
const note = (text) => div("font-size:11px;color:#a1a1aa;line-height:1.45;", text);

function smallButton(label, kind) {
  const button = makeButton(label, kind);
  button.style.padding = "5px 9px";
  button.style.fontSize = "11px";
  return button;
}

function setEnabled(button, enabled) {
  button.disabled = !enabled;
  button.style.opacity = enabled ? "1" : "0.5";
  button.style.cursor = enabled ? "pointer" : "not-allowed";
}

function textArea(rows, value, placeholder, onInput) {
  const area = document.createElement("textarea");
  area.rows = rows;
  area.value = value;
  area.placeholder = placeholder;
  area.style.cssText = TEXTAREA_STYLE;
  area.oninput = () => onInput(area.value);
  return area;
}

// Files dropped on `element` are handed to `onFiles`.
function attachDrop(element, onFiles) {
  let depth = 0;
  const hasFiles = (event) => Array.from(event.dataTransfer?.types || []).includes("Files");
  const paint = (active) => {
    element.style.borderColor = active ? "#06b6d4" : "#3f3f46";
    element.style.background = active ? "#0c2a3a" : "#0b1220";
  };
  element.addEventListener("dragenter", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    depth += 1;
    paint(true);
  });
  element.addEventListener("dragover", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
  });
  element.addEventListener("dragleave", (event) => {
    if (!hasFiles(event)) return;
    depth = Math.max(0, depth - 1);
    if (!depth) paint(false);
  });
  element.addEventListener("drop", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    event.stopPropagation();
    depth = 0;
    paint(false);
    onFiles(Array.from(event.dataTransfer.files || []));
  });
}

// Upload one file with real progress (fetch cannot report upload progress).
function uploadFile(file, onProgress) {
  return new Promise((resolve, reject) => {
    const data = new FormData();
    data.append("file", file, file.name);
    const request = new XMLHttpRequest();
    request.open("POST", api.apiURL("/vrgdg/refpack/upload"));
    if (api.user) request.setRequestHeader("Comfy-User", api.user);
    request.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(event.loaded / event.total);
    };
    request.onload = () => {
      try {
        const result = JSON.parse(request.responseText);
        if (request.status >= 200 && request.status < 300 && result.ok) resolve(result);
        else reject(new Error(result.error || "The upload failed."));
      } catch (error) {
        reject(new Error(request.status === 404 ? "Restart ComfyUI to finish installing RefPacks." : "The upload failed."));
      }
    };
    request.onerror = () => reject(new Error("The upload failed."));
    request.send(data);
  });
}

export function openRefPackStudio({ editPack = null, draft = null, onSaved, runnerPayload } = {}) {
  document.getElementById(STUDIO_ID)?.remove();
  const form = editPack ? formFromPack(editPack) : draft || newForm();
  const view = { height: 220, trim: true, hideBoxes: false };
  let library = [];
  let imports = [];
  let busy = false;
  let describing = false;
  let statusText = "";
  let errorText = "";
  const objectUrls = new Set();
  // The part cards are rebuilt when a file finishes uploading, so the field being typed in is found again afterwards.
  let fields = new Map();
  const ids = new WeakMap();
  let nextId = 0;
  const idOf = (object) => {
    if (!ids.has(object)) ids.set(object, ++nextId);
    return ids.get(object);
  };
  const keepField = (object, name, input) => {
    fields.set(`${idOf(object)}:${name}`, input);
    return input;
  };
  const trimOn = (part) => view.trim && roleInfo(part.role).trim;
  const sizeOf = (source) => {
    const part = form.parts.find((item) => item.sources.includes(source));
    return part ? keptSize(source, trimOn(part)) : null;
  };

  const backdrop = div(BACKDROP_STYLE);
  backdrop.id = STUDIO_ID;
  backdrop.setAttribute("role", "dialog");
  backdrop.setAttribute("aria-modal", "true");
  const box = div(BOX_STYLE);

  const close = () => {
    document.removeEventListener("keydown", onKey, true);
    document.getElementById(REFPACK_PICKER_ID)?.remove();
    for (const url of objectUrls) URL.revokeObjectURL(url);
    backdrop.remove();
  };
  const onKey = (event) => {
    if (event.key !== "Escape" || busy || document.getElementById(REFPACK_PICKER_ID)) return;
    event.preventDefault();
    event.stopPropagation();
    close();
  };

  const header = div("display:flex;align-items:center;justify-content:space-between;gap:12px;flex:0 0 auto;");
  const titleWrap = div("");
  titleWrap.append(
    div("font-size:18px;font-weight:900;", editPack ? `Edit RefPack: ${editPack.title || editPack.name}` : "RefPack Studio"),
    note("One RefPack holds everything a character or place needs, in parts. Each scene chooses the parts it uses."),
  );
  const closeButton = makeButton("Close");
  closeButton.onclick = close;
  header.append(titleWrap, closeButton);

  // ---- Left: what the pack is, and how it will be prompted ----
  const columns = div("display:grid;grid-template-columns:400px minmax(0,1fr);gap:14px;flex:1 1 auto;min-height:0;");
  const left = div("display:flex;flex-direction:column;gap:12px;min-width:0;min-height:0;overflow:auto;padding-right:2px;");

  const typeSelect = makeSelect(PACK_TYPES.map((item) => ({ value: item.value, label: item.label })), form.type);
  const typeHint = note("");
  const nameInput = makeInput(form.name);
  const savePath = div("border:1px solid #3f3f46;border-radius:6px;background:#0f172a;padding:8px;color:#bae6fd;font-size:11px;overflow-wrap:anywhere;");
  typeSelect.disabled = Boolean(editPack);
  nameInput.disabled = Boolean(editPack);
  const typePanel = div(PANEL_STYLE);
  typePanel.append(sectionTitle("Type and name"), makeField("Pack type", typeSelect), typeHint, makeField("Name", nameInput), savePath);

  const descriptionInput = textArea(5, form.description, "", (value) => { form.description = value; });
  const describeButton = makeButton("Describe from pictures");
  const describeStatus = note("");
  const descriptionPanel = div(PANEL_STYLE);
  descriptionPanel.append(
    sectionTitle("Description"),
    note("Who or what this is. People and AI agents read it when they pick the pack."),
    descriptionInput, describeButton, describeStatus,
  );

  const promptingList = div("display:flex;flex-direction:column;gap:8px;");
  const notesInput = textArea(3, form.prompt_notes, "Anything the prompt writer should always do with this pack", (value) => {
    form.prompt_notes = value;
  });
  const ideas = div("display:flex;flex-wrap:wrap;gap:6px;");
  const promptingPanel = div(PANEL_STYLE);
  promptingPanel.append(
    sectionTitle("How scenes are prompted"),
    note("The AI prompt writer follows these rules by itself. They come from the parts you add."),
    promptingList,
    makeField("Your extra instructions (optional)", notesInput),
    ideas,
  );

  const qualitySelect = makeSelect(QUALITY_PRESETS.map((preset) => ({ value: preset.key, label: preset.label })), form.quality);
  const qualityNote = note("");
  const trimCheck = makeCheckbox("Trim face, outfit and object pictures to the subject", view.trim);
  const resetBoxes = smallButton("Reset all trim boxes");
  const picturePanel = div(PANEL_STYLE);
  picturePanel.append(
    sectionTitle("Pictures"), makeField("Quality", qualitySelect), qualityNote, trimCheck.wrapper,
    note("Drag an edge or corner of a dashed box to change what is kept."), resetBoxes,
  );
  left.append(typePanel, descriptionPanel, promptingPanel, picturePanel);

  // ---- Right: the parts ----
  const right = div(`${PANEL_STYLE}min-width:0;min-height:0;overflow:auto;flex:1 1 auto;`);
  const addBar = div("display:flex;gap:8px;align-items:center;flex-wrap:wrap;");
  const viewBar = div("display:flex;gap:10px;align-items:center;flex-wrap:wrap;");
  const hideBoxes = smallButton("Hide trim boxes");
  const sizeSlider = document.createElement("input");
  sizeSlider.type = "range";
  sizeSlider.min = "120";
  sizeSlider.max = "520";
  sizeSlider.step = "20";
  sizeSlider.value = String(view.height);
  sizeSlider.style.cssText = "width:160px;";
  const sizeWrap = div("display:flex;align-items:center;gap:8px;margin-left:auto;");
  sizeWrap.append(note("Preview size"), sizeSlider);
  viewBar.append(hideBoxes, sizeWrap);
  const tokenBox = div("border:1px solid #3f3f46;border-radius:6px;background:#0f172a;padding:8px 10px;font-size:12px;color:#d4d4d8;line-height:1.5;");
  const partsBox = div("display:flex;flex-direction:column;gap:14px;");
  right.append(sectionTitle("Parts of the pack"), addBar, viewBar, tokenBox, partsBox);
  columns.append(left, right);

  // ---- Footer ----
  const footer = div("display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;flex:0 0 auto;");
  const status = div("font-size:12px;color:#a1a1aa;flex:1 1 320px;min-width:240px;");
  const create = makeButton(editPack ? "Save RefPack" : "Create RefPack", "primary");
  footer.append(status, create);
  box.append(header, columns, footer);
  backdrop.append(box);

  const refreshStatus = () => {
    const problems = formProblems(form);
    const waiting = describing ? "Wait for the description to finish." : "";
    status.textContent = errorText || statusText || waiting || problems[0] || (needsEncoding(form)
      ? "Ready. New files are encoded on the GPU, so create the pack when no render is running."
      : "Ready. The saved RefMods are copied as they are.");
    status.style.color = errorText ? "#fca5a5" : !statusText && (waiting || problems.length) ? "#fde68a" : "#86efac";
    setEnabled(create, !busy && !describing && !problems.length);
    const main = mainRoleOf(form.type);
    const canDescribe = Boolean(DESCRIBE_AS[form.type])
      && uploadedPictures(form.parts.filter((part) => part.role === main)).length > 0;
    setEnabled(describeButton, !busy && !describing && canDescribe);
    describeButton.title = canDescribe ? "" : "Add new pictures to the main part first.";
  };

  const refreshTokens = () => {
    const estimate = estimatePack(form, library, sizeOf);
    const over = estimate.on > SCENE_TOKEN_WARNING;
    const lines = [
      `Parts that are on when the pack is added: ${Math.round(estimate.on).toLocaleString()} tokens. All parts: ${Math.round(estimate.all).toLocaleString()}.`,
    ];
    if (estimate.later) lines.push(`${estimate.later} video, voice or imported item(s) are counted once the pack is created.`);
    if (over) lines.push(`Over ${SCENE_TOKEN_WARNING.toLocaleString()} tokens: a scene using all of these may not render. Switch parts off, trim closer or lower the quality.`);
    tokenBox.replaceChildren(...lines.map((line) => div("", line)));
    tokenBox.style.borderColor = over ? "#b45309" : "#3f3f46";
    tokenBox.style.color = over ? "#fbbf24" : "#d4d4d8";
    estimate.parts.forEach((part, index) => {
      const element = form.parts[index]?.tokenText;
      if (element) {
        element.textContent = part.tokens ? `${Math.round(part.tokens).toLocaleString()} tokens${part.later ? " +" : ""}` : "";
      }
    });
  };

  const refreshPrompting = () => {
    promptingList.replaceChildren(...promptingFor(form).map((entry) => {
      const item = div(`border-left:3px solid ${entry.color};padding:2px 0 2px 8px;display:flex;flex-direction:column;gap:3px;`);
      item.append(
        div(`font-size:12px;font-weight:800;color:${entry.color};`, entry.label),
        note(entry.advice),
        div("font-size:11px;color:#e4e4e7;background:#0b1220;border-radius:4px;padding:5px 7px;overflow-wrap:anywhere;", entry.example),
      );
      return item;
    }));
  };

  const refreshType = () => {
    const info = typeInfo(form.type);
    typeHint.textContent = info.hint;
    nameInput.placeholder = info.name;
    descriptionInput.placeholder = `What is in the pack, for example the look of "${info.name}".`;
    savePath.textContent = `models/refmods/packs/${form.type}/${form.name.trim() || "<name>"}.safetensors`;
    ideas.replaceChildren(...info.notes.map((idea) => {
      const chip = smallButton(`+ ${idea}`);
      chip.style.borderRadius = "999px";
      chip.style.fontWeight = "500";
      chip.onclick = () => { notesInput.value = addNote(form, idea); };
      return chip;
    }));
  };

  const refreshQuality = () => {
    qualityNote.textContent = QUALITY_PRESETS.find((preset) => preset.key === form.quality)?.detail || "";
  };

  // Errors stay in the footer: a toast can sit behind this window.
  const fail = (message) => {
    errorText = message;
    toast(message, true);
    refreshStatus();
  };

  const removeSource = (part, source) => {
    errorText = "";
    if (source.url && objectUrls.delete(source.url)) URL.revokeObjectURL(source.url);
    part.sources = part.sources.filter((item) => item !== source);
    render();
  };

  const startUpload = async (source, kind, file) => {
    try {
      const result = await uploadFile(file, (fraction) => {
        if (source.progressText) source.progressText.textContent = `Uploading ${Math.round(fraction * 100)}%`;
      });
      source[kind] = result.path;
      source.status = "ready";
    } catch (error) {
      source.status = "failed";
      fail(`Could not add ${file.name}: ${error?.message || error}`);
    }
    if (backdrop.isConnected !== false) render();
  };

  // `slot` is a face slot key, which holds one picture.
  const addFiles = (part, files, slot = "") => {
    let usable = files.map((file) => ({ file, kind: mediaOfFile(file, part.role) })).filter((entry) => entry.kind);
    const skipped = files.length - usable.length;
    if (slot) usable = usable.filter((entry) => entry.kind === "image").slice(0, 1);
    errorText = "";
    if (skipped) fail(`${skipped} file(s) cannot go into a ${roleInfo(part.role).label.toLowerCase()} part and were skipped.`);
    if (!usable.length) return;
    if (slot) part.sources = part.sources.filter((source) => source.slot !== slot);
    for (const { file, kind } of usable) {
      const url = URL.createObjectURL(file);
      objectUrls.add(url);
      const source = { [kind]: "", name: file.name, url, status: "uploading", ...(slot ? { slot } : {}) };
      part.sources.push(source);
      startUpload(source, kind, file);
    }
    render();
  };

  const browse = (part, slot = "") => {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = acceptFor(part.role);
    input.multiple = !slot;
    input.onchange = () => addFiles(part, Array.from(input.files || []), slot);
    input.click();
  };

  const removeButton = (part, source) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "x";
    button.title = "Remove";
    button.setAttribute("aria-label", `Remove ${sourceLabel(source)}`);
    button.style.cssText = "position:absolute;top:4px;right:4px;width:22px;height:22px;border:0;border-radius:4px;background:rgba(9,9,11,.85);color:#fecaca;cursor:pointer;font-weight:800;line-height:1;z-index:3;";
    button.onclick = () => removeSource(part, source);
    return button;
  };

  const tile = (part, source) => {
    const card = div("position:relative;border:1px solid #27272a;border-radius:6px;background:#09090b;overflow:hidden;display:flex;flex-direction:column;flex:0 0 auto;max-width:100%;min-width:150px;");
    const caption = div(`padding:4px 6px;font-size:10px;color:${source.status === "failed" ? "#fca5a5" : "#d4d4d8"};overflow:hidden;text-overflow:ellipsis;white-space:nowrap;width:0;min-width:100%;box-sizing:border-box;`);
    caption.title = sourceLabel(source);
    caption.textContent = source.status === "failed" ? `${source.name} (failed)` : source.name || sourceLabel(source);
    if (source.image !== undefined) {
      const picture = buildImageView(source, {
        height: view.height, trim: trimOn(part), showBox: !view.hideBoxes,
        onDrag: () => refreshTokens(),
        onDone: () => render(),
      });
      card.append(picture);
      const size = keptSize(source, trimOn(part));
      if (size) caption.textContent = `${source.name} · ${size.width}x${size.height}${source.crop ? " (edited)" : ""}`;
      measureImage(source, () => render());
    } else if (source.video !== undefined) {
      const clip = document.createElement("video");
      clip.src = source.url;
      clip.controls = true;
      clip.muted = true;
      clip.loop = true;
      clip.preload = "metadata";
      clip.style.cssText = `display:block;height:${view.height}px;max-width:100%;background:#000;`;
      card.append(clip);
    } else if (source.audio !== undefined) {
      const player = document.createElement("audio");
      player.src = source.url;
      player.controls = true;
      player.preload = "metadata";
      player.style.cssText = "display:block;width:340px;max-width:100%;margin:28px 8px 6px;";
      const times = div("display:grid;grid-template-columns:1fr 1fr;gap:8px;padding:0 8px 4px;");
      for (const [key, label, placeholder] of [["start", "Start at (seconds)", "0"], ["seconds", "Length (seconds)", "up to 30"]]) {
        const input = makeInput(source[key] ?? "", "number");
        input.min = "0";
        input.step = "0.1";
        input.placeholder = placeholder;
        input.oninput = () => {
          if (input.value === "") delete source[key];
          else source[key] = Number(input.value);
        };
        times.append(makeField(label, keepField(source, key, input)));
      }
      card.append(player, times);
    } else {
      const saved = source.refmod || source.pack;
      const entry = library.find((item) => item.name === saved);
      const url = source.refmod ? refmodPreviewUrl(source.refmod) : source.pack ? refpackPreviewUrl(source.pack) : "";
      const preview = previewTile(url, Boolean(entry?.has_preview), Math.min(view.height, 220));
      preview.style.minWidth = "200px";
      card.append(preview);
      const savedPart = source.pack ? entry?.parts?.find((item) => item.id === source.part) : null;
      caption.textContent = source.refmod
        ? `Saved RefMod · ${source.refmod.split("/").pop()}`
        : source.pack
          ? `Kept as saved${savedPart ? ` · ${savedPart.count} reference${savedPart.count === 1 ? "" : "s"}` : ""}${savedPart?.pose ? " · pose" : ""}`
          : sourceLabel(source);
    }
    card.append(caption, removeButton(part, source));
    if (source.crop && trimOn(part)) {
      const reset = smallButton("Reset box");
      reset.style.cssText += "position:absolute;top:4px;left:4px;z-index:3;";
      reset.onclick = () => {
        delete source.crop;
        render();
      };
      card.append(reset);
    }
    if (source.status === "uploading") {
      const overlay = div("position:absolute;inset:0;background:rgba(2,6,23,.72);display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:700;color:#a5f3fc;z-index:2;", "Uploading...");
      source.progressText = overlay;
      card.append(overlay);
    }
    return card;
  };

  const slotCard = (part, slot) => {
    const source = part.sources.find((item) => item.slot === slot.key);
    const card = div(DROP_STYLE);
    card.append(div("font-size:12px;font-weight:800;color:#f4f4f5;", slot.label), note(slot.hint));
    const stage = div(`display:flex;align-items:center;justify-content:center;min-height:${view.height}px;`);
    if (source) stage.append(tile(part, source));
    else stage.append(div("color:#71717a;font-size:12px;text-align:center;padding:16px;", `Drop the ${slot.key} picture here`));
    const choose = smallButton(source ? "Replace..." : "Browse...");
    choose.onclick = () => browse(part, slot.key);
    card.append(stage, choose);
    attachDrop(card, (files) => addFiles(part, files, slot.key));
    return card;
  };

  const partCard = (part, position) => {
    const info = roleInfo(part.role);
    const card = div(`border:1px solid #3f3f46;border-left:4px solid ${info.color};border-radius:8px;background:#111827;padding:12px;display:flex;flex-direction:column;gap:10px;`);
    const top = div("display:flex;align-items:center;gap:10px;flex-wrap:wrap;");
    const badge = div(`font-size:11px;font-weight:900;color:#0b1220;background:${info.color};border-radius:999px;padding:3px 10px;white-space:nowrap;`, info.label);
    const label = makeInput(part.label);
    label.placeholder = "Name shown in lists and prompts";
    label.setAttribute("aria-label", "Part name");
    label.style.cssText += "flex:1 1 220px;width:auto;";
    label.oninput = () => {
      part.label = label.value;
      refreshStatus();
    };
    keepField(part, "label", label);
    const on = makeCheckbox("On when added to a card", part.default);
    on.input.onchange = () => {
      part.default = on.input.checked;
      refreshTokens();
    };
    part.tokenText = div("font-size:11px;color:#94a3b8;white-space:nowrap;");
    const remove = smallButton("Remove part");
    remove.onclick = () => {
      for (const source of [...part.sources]) if (source.url && objectUrls.delete(source.url)) URL.revokeObjectURL(source.url);
      form.parts.splice(position, 1);
      render();
    };
    top.append(badge, label, part.tokenText, on.wrapper, remove);
    const describeAs = PART_DESCRIBE_AS[part.role];
    const placeholder = `What this ${info.label.toLowerCase()} looks or sounds like (helps the prompt writer)`;
    const description = describeAs
      ? textArea(3, part.description, placeholder, (value) => { part.description = value; })
      : makeInput(part.description);
    description.setAttribute("aria-label", "Part description");
    keepField(part, "description", description);
    let descriptionRow = description;
    if (describeAs) {
      description.maxLength = PART_DESCRIPTION_LIMIT;
      const hasPictures = uploadedPictures([part]).length > 0;
      const ask = smallButton(part.describing ? "Describing..." : "Describe with LLM", "primary");
      ask.title = hasPictures
        ? "The Video Builder's LLM writes the description from this part's pictures. It replaces the text."
        : "Add new pictures to this part first.";
      setEnabled(ask, !busy && !describing && hasPictures);
      ask.onclick = () => describePart(part);
      descriptionRow = div("display:flex;gap:8px;align-items:flex-start;");
      description.style.cssText += "flex:1 1 auto;min-width:0;";
      descriptionRow.append(description, ask);
    } else {
      description.placeholder = placeholder;
      description.oninput = () => { part.description = description.value; };
    }
    card.append(top, note(info.hint), descriptionRow);
    if (part.role === "motion") {
      const pose = makeCheckbox("Convert new videos to a pose (stick figure) before saving", part.pose);
      pose.input.onchange = () => { part.pose = pose.input.checked; };
      card.append(pose.wrapper, note("Keeps only the movement: the filmed person and the room are removed. "
        + "Clear it for a clip that already is a pose or mannequin video."));
    }

    const slots = slotsFor(form, part);
    if (slots.length) {
      const row = div(`display:grid;grid-template-columns:repeat(${slots.length},minmax(0,1fr));gap:10px;`);
      for (const slot of slots) row.append(slotCard(part, slot));
      card.append(note("Face close-ups give the strongest identity and are sent first. All three are optional."), row);
    }
    const zone = div(DROP_STYLE);
    const head = div("display:flex;align-items:center;gap:8px;flex-wrap:wrap;");
    const kinds = mediaFor(part.role).map((media) => DROP_BUTTONS[media]).join(" or ");
    head.append(div("font-size:12px;font-weight:800;color:#f4f4f5;margin-right:auto;",
      slots.length ? "More pictures of the same character" : `Drop ${kinds} here`));
    const choose = smallButton("Browse files...", "primary");
    choose.onclick = () => browse(part);
    head.append(choose);
    if (library.some((entry) => entry.kind !== "pack") && part.role !== "voice") {
      const saved = smallButton("Saved RefMods...");
      saved.onclick = () => openRefmodPicker({
        library, role: part.role, roleLabel: part.label || info.label,
        taken: part.sources.map((source) => source.refmod).filter(Boolean),
        onAdd: (names) => {
          part.sources.push(...names.map((refmod) => ({ refmod })));
          render();
        },
      });
      head.append(saved);
    }
    const grid = div("display:flex;flex-wrap:wrap;gap:12px;align-items:flex-start;");
    const others = orderedSources(part).filter((source) => !source.slot || !slots.length);
    if (!others.length) {
      grid.append(div("margin:auto;color:#71717a;font-size:13px;padding:22px;text-align:center;",
        slots.length ? "Full body, other angles and expressions go here." : `Nothing added yet. Drop ${kinds} here.`));
    }
    for (const source of others) grid.append(tile(part, source));
    zone.append(head, grid);
    attachDrop(zone, (files) => addFiles(part, files));
    card.append(zone);
    return card;
  };

  const renderAddBar = () => {
    addBar.replaceChildren(note("Add a part:"));
    for (const offer of offeredParts(form)) {
      const button = smallButton(`+ ${offer.label}${offer.count ? ` (${offer.count})` : ""}`);
      button.style.borderColor = offer.color;
      button.onclick = () => {
        form.parts.push(newPart(offer.role, form.parts, mainRoleOf(form.type)));
        render();
      };
      addBar.append(button);
    }
    if (imports.length) {
      const picker = makeSelect([
        { value: "", label: "Import a BExplains RefPack..." },
        ...imports.map((file) => ({ value: file.file, label: `${file.file} · ${file.groups.map((group) => group.name).join(", ")}` })),
      ], "");
      picker.style.cssText += "max-width:340px;margin-left:auto;";
      picker.onchange = () => {
        const file = imports.find((item) => item.file === picker.value);
        if (file) addBExplainsParts(form, file);
        nameInput.value = form.name;
        refreshType();
        render();
      };
      addBar.append(picker);
    }
  };

  function render() {
    const typing = [...fields].find(([, input]) => input === document.activeElement);
    const caret = typing ? [typing[1].selectionStart, typing[1].selectionEnd] : null;
    fields = new Map();
    renderAddBar();
    partsBox.replaceChildren(...form.parts.map((part, position) => partCard(part, position)));
    const again = typing && fields.get(typing[0]);
    if (again) {
      again.focus();
      // Number fields have no caret to restore.
      if (caret[0] !== null && caret[0] !== undefined) again.setSelectionRange?.(caret[0], caret[1]);
    }
    refreshPrompting();
    refreshTokens();
    refreshStatus();
  }

  typeSelect.onchange = () => {
    changeType(form, typeSelect.value);
    statusText = "";
    refreshType();
    render();
  };
  nameInput.oninput = () => {
    form.name = nameInput.value;
    statusText = "";
    refreshType();
    refreshPrompting();
    refreshStatus();
  };
  qualitySelect.onchange = () => {
    form.quality = qualitySelect.value;
    refreshQuality();
    refreshTokens();
  };
  trimCheck.input.onchange = () => {
    view.trim = trimCheck.input.checked;
    render();
  };
  resetBoxes.onclick = () => {
    for (const part of form.parts) for (const source of part.sources) delete source.crop;
    render();
  };
  hideBoxes.onclick = () => {
    view.hideBoxes = !view.hideBoxes;
    hideBoxes.textContent = view.hideBoxes ? "Show trim boxes" : "Hide trim boxes";
    render();
  };
  sizeSlider.oninput = () => {
    view.height = Number(sizeSlider.value) || 220;
    render();
  };
  // Ask the Video Builder's selected LLM what the pictures show.
  async function askLlm(paths, conceptType, nameHint = "") {
    const llm = (runnerPayload || defaultRunner)?.() || null;
    const response = await api.fetchApi("/vrgdg/refmod/describe", {
      method: "POST", timeoutMs: null, headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ paths, concept_type: conceptType, name_hint: nameHint, llm }),
    });
    const result = await response.json();
    if (!response.ok || !result.ok) throw new Error(result.error || "The description failed.");
    return result.description;
  }

  async function describePart(part) {
    const paths = uploadedPictures([part]);
    if (!paths.length || busy || describing) return;
    describing = true;
    part.describing = true;
    errorText = "";
    render();
    try {
      part.description = fitDescription(await askLlm(paths, PART_DESCRIBE_AS[part.role]));
    } catch (error) {
      fail(`Could not describe "${part.label || roleInfo(part.role).label}": ${error?.message || error}`);
    } finally {
      describing = false;
      part.describing = false;
      if (backdrop.isConnected !== false) render();
    }
  }

  describeButton.onclick = async () => {
    const main = mainRoleOf(form.type);
    const paths = uploadedPictures(form.parts.filter((part) => part.role === main));
    if (!paths.length || busy || describing) return;
    describing = true;
    describeStatus.textContent = "Asking the Video Builder's LLM to describe the pictures...";
    render();
    try {
      form.description = await askLlm(paths, DESCRIBE_AS[form.type], form.name);
      descriptionInput.value = form.description;
      describeStatus.textContent = "Description added. Edit it if needed.";
    } catch (error) {
      describeStatus.textContent = "";
      fail(`Could not describe the pictures: ${error?.message || error}`);
    } finally {
      describing = false;
      if (backdrop.isConnected !== false) render();
    }
  };

  const send = async (overwrite) => {
    const cropOf = (source, part) => cropForRequest(source, trimOn(part));
    const response = await api.fetchApi("/vrgdg/refpack/create", {
      method: "POST", timeoutMs: null, headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...requestFromForm(form, cropOf), overwrite }),
    });
    if (response.status === 404) throw new Error("Restart ComfyUI to finish installing RefPacks.");
    return { response, result: await response.json() };
  };

  create.onclick = async () => {
    if (create.disabled) return;
    busy = true;
    errorText = "";
    statusText = "Creating the RefPack. New files load the VAE first, so it can take a minute.";
    refreshStatus();
    try {
      let { response, result } = await send(form.overwrite);
      if (response.status === 409 && result.exists) {
        const answer = await confirmDestructiveAction({
          title: "Replace this RefPack?",
          message: "A RefPack with this name already exists for this type. Creating it again replaces the file.",
          details: [result.path],
          confirmLabel: "Replace",
        });
        if (!answer.confirmed) return;
        ({ response, result } = await send(true));
      }
      if (!response.ok || !result.ok) throw new Error(result.error || "The RefPack could not be created.");
      refmodLibraryChanged();
      toast(`Saved RefPack: ${result.refpack.name}`);
      onSaved?.(result.refpack);
      close();
    } catch (error) {
      fail(`Could not create the RefPack: ${error?.message || error}`);
    } finally {
      busy = false;
      statusText = "";
      if (backdrop.isConnected !== false) refreshStatus();
    }
  };

  backdrop.addEventListener("pointerdown", (event) => {
    if (event.target === backdrop && !busy) close();
  });
  // A file dropped outside a drop area must not make the browser open it.
  for (const eventName of ["dragover", "drop"]) {
    backdrop.addEventListener(eventName, (event) => {
      if (Array.from(event.dataTransfer?.types || []).includes("Files")) event.preventDefault();
    });
  }
  document.addEventListener("keydown", onKey, true);
  document.body.append(backdrop);
  refreshType();
  refreshQuality();
  render();
  nameInput.focus?.();
  loadRefmodLibrary(true).then((entries) => {
    library = entries || [];
    if (backdrop.isConnected !== false) render();
  });
  api.fetchApi("/vrgdg/refpack/bexplains")
    .then((response) => response.json())
    .then((result) => {
      imports = result?.ok ? result.files || [] : [];
      if (imports.length && backdrop.isConnected !== false) render();
    })
    .catch(() => {});
}
