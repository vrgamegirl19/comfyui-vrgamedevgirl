// RefPack Studio's visual chooser for saved RefMods: pictures to click, with a search box.

import { api } from "../../../scripts/api.js";
import { BUILDER_FONT_STACK } from "./constants.mjs";
import { makeButton, makeInput } from "./controls.mjs";
import { pickerEntries } from "./refpack_studio_data.mjs";

export const REFPACK_PICKER_ID = "vrgdg-refpack-picker";

const div = (css, text) => {
  const element = document.createElement("div");
  if (css) element.style.cssText = css;
  if (text !== undefined) element.textContent = text;
  return element;
};

export const refmodPreviewUrl = (name) => api.apiURL(`/vrgdg/refmod/preview?name=${encodeURIComponent(name)}`);
export const refpackPreviewUrl = (name) => api.apiURL(`/vrgdg/refpack/preview?name=${encodeURIComponent(name)}`);

// A picture tile, or the file's name where there is no preview.
export function previewTile(url, hasPreview, height) {
  const frame = div(`height:${height}px;display:flex;align-items:center;justify-content:center;background:#020617;border-radius:6px;overflow:hidden;color:#71717a;font-size:11px;`);
  if (!hasPreview) {
    frame.textContent = "No preview";
    return frame;
  }
  const picture = document.createElement("img");
  picture.src = url;
  picture.alt = "";
  picture.loading = "lazy";
  picture.style.cssText = "max-width:100%;max-height:100%;object-fit:contain;";
  picture.onerror = () => { frame.textContent = "No preview"; };
  frame.append(picture);
  return frame;
}

// Choose any number of saved RefMods that fit a part of `role`. `onAdd` receives their names.
export function openRefmodPicker({ library, role, roleLabel, taken = [], onAdd }) {
  document.getElementById(REFPACK_PICKER_ID)?.remove();
  const chosen = new Set();
  const backdrop = div("position:fixed;inset:0;z-index:100030;background:rgba(0,0,0,.66);display:flex;align-items:center;justify-content:center;padding:24px;");
  backdrop.id = REFPACK_PICKER_ID;
  backdrop.setAttribute("role", "dialog");
  backdrop.setAttribute("aria-modal", "true");
  const box = div(`width:min(1100px,100%);height:min(780px,100%);box-sizing:border-box;border:1px solid #3f3f46;border-radius:8px;background:#111827;color:#f8fafc;padding:16px;display:flex;flex-direction:column;gap:12px;font-family:${BUILDER_FONT_STACK};box-shadow:0 20px 70px rgba(0,0,0,.6);`);
  const search = makeInput("");
  search.placeholder = "Search by name or description";
  const grid = div("flex:1 1 auto;min-height:0;overflow:auto;display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px;align-content:start;");
  const add = makeButton("Add", "primary");
  const cancel = makeButton("Cancel");
  const count = div("font-size:12px;color:#a1a1aa;margin-right:auto;");

  const close = () => {
    document.removeEventListener("keydown", onKey, true);
    backdrop.remove();
  };
  const onKey = (event) => {
    if (event.key !== "Escape") return;
    event.preventDefault();
    event.stopPropagation();
    close();
  };
  const refresh = () => {
    count.textContent = chosen.size ? `${chosen.size} chosen` : "Click the RefMods to add.";
    add.disabled = !chosen.size;
    add.style.opacity = chosen.size ? "1" : "0.5";
  };
  const render = () => {
    const entries = pickerEntries(library, role, search.value).filter((entry) => !taken.includes(entry.name));
    grid.replaceChildren();
    if (!entries.length) grid.append(div("color:#71717a;font-size:13px;padding:24px;", "No saved RefMod fits this part."));
    for (const entry of entries) {
      const card = document.createElement("button");
      card.type = "button";
      card.style.cssText = `text-align:left;border:2px solid ${chosen.has(entry.name) ? "#22d3ee" : "#27272a"};border-radius:8px;background:${chosen.has(entry.name) ? "#0c2a3a" : "#18181b"};color:#f4f4f5;padding:8px;display:flex;flex-direction:column;gap:6px;cursor:pointer;font-family:${BUILDER_FONT_STACK};`;
      card.setAttribute("aria-pressed", chosen.has(entry.name) ? "true" : "false");
      card.title = entry.description || entry.name;
      card.append(
        previewTile(refmodPreviewUrl(entry.name), entry.has_preview, 140),
        div("font-size:12px;font-weight:700;overflow-wrap:anywhere;", entry.name.split("/").pop()),
        div("font-size:11px;color:#a1a1aa;", `${entry.folder || "refmods"} · ${(entry.tokens || 0).toLocaleString()} tokens`),
      );
      card.onclick = () => {
        if (chosen.has(entry.name)) chosen.delete(entry.name);
        else chosen.add(entry.name);
        render();
        refresh();
      };
      grid.append(card);
    }
  };

  search.oninput = render;
  cancel.onclick = close;
  add.onclick = () => {
    close();
    onAdd([...chosen]);
  };
  const footer = div("display:flex;align-items:center;gap:8px;");
  footer.append(count, cancel, add);
  box.append(div("font-size:16px;font-weight:900;", `Saved RefMods for: ${roleLabel}`), search, grid, footer);
  backdrop.append(box);
  backdrop.addEventListener("pointerdown", (event) => {
    if (event.target === backdrop) close();
  });
  document.addEventListener("keydown", onKey, true);
  document.body.append(backdrop);
  render();
  refresh();
  search.focus?.();
}
