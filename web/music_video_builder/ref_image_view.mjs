// A reference picture shown at its own shape with an adjustable trim box, the way RefMods Studio shows it.
// A "source" is any object with a url; measuring adds natural { width, height } and autoBox, dragging adds crop.

import { clampBox, expandBox, MIN_CROP_SIZE, trimBoxFromPixels } from "./refmod_trim.mjs";

export const TRIM_MARGIN = 16;
const OUTLINE_IDLE = "2px dashed #22d3ee";
const OUTLINE_HOT = "2px solid #a5f3fc";
// Invisible grab zones along each edge and corner. The edges come first so the corners sit on top of them.
const HANDLES = [
  ["n", "left:14px;right:14px;top:-3px;height:11px;cursor:ns-resize;"],
  ["s", "left:14px;right:14px;bottom:-3px;height:11px;cursor:ns-resize;"],
  ["w", "top:14px;bottom:14px;left:-3px;width:11px;cursor:ew-resize;"],
  ["e", "top:14px;bottom:14px;right:-3px;width:11px;cursor:ew-resize;"],
  ["nw", "left:-3px;top:-3px;width:17px;height:17px;cursor:nwse-resize;"],
  ["ne", "right:-3px;top:-3px;width:17px;height:17px;cursor:nesw-resize;"],
  ["se", "right:-3px;bottom:-3px;width:17px;height:17px;cursor:nwse-resize;"],
  ["sw", "left:-3px;bottom:-3px;width:17px;height:17px;cursor:nesw-resize;"],
];

// Read a picture's size and find the subject in it, once. `done` is called when both are known.
export function measureImage(source, done) {
  if (source.natural || source.measuring || !source.url) return;
  source.measuring = true;
  const element = new Image();
  element.onload = () => {
    const width = element.naturalWidth;
    const height = element.naturalHeight;
    let found = null;
    let scale = 1;
    try {
      // The subject is found on a reduced copy, which is quick and accurate enough.
      scale = Math.min(1, 800 / Math.max(width, height));
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, Math.round(width * scale));
      canvas.height = Math.max(1, Math.round(height * scale));
      const context = canvas.getContext("2d", { willReadFrequently: true });
      context.drawImage(element, 0, 0, canvas.width, canvas.height);
      found = trimBoxFromPixels(context.getImageData(0, 0, canvas.width, canvas.height).data, canvas.width, canvas.height);
    } catch (error) {
      found = null;
    }
    source.natural = { width, height };
    source.autoBox = found
      ? { x0: found.x0 / scale, y0: found.y0 / scale, x1: found.x1 / scale, y1: found.y1 / scale }
      : { x0: 0, y0: 0, x1: width, y1: height };
    source.measuring = false;
    done();
  };
  element.onerror = () => {
    source.natural = { width: 0, height: 0 };
    source.measuring = false;
    done();
  };
  element.src = source.url;
}

// The box kept from a picture: the one dragged, or the subject's box plus a margin. Null keeps the whole picture.
export function cropBoxFor(source, trim) {
  if (!trim || !source.natural?.width) return null;
  return source.crop || expandBox(source.autoBox, TRIM_MARGIN, source.natural.width, source.natural.height);
}

// The size { width, height } that is encoded, or null while the picture has not been read.
export function keptSize(source, trim) {
  if (!source.natural?.width) return null;
  const box = cropBoxFor(source, trim);
  return box
    ? { width: Math.max(1, Math.round(box.x1 - box.x0)), height: Math.max(1, Math.round(box.y1 - box.y0)) }
    : { ...source.natural };
}

// The box as the server reads it, or null for the whole picture.
export function cropForRequest(source, trim) {
  const box = cropBoxFor(source, trim);
  return box ? [Math.round(box.x0), Math.round(box.y0), Math.round(box.x1), Math.round(box.y1)] : null;
}

function place(outline, source) {
  const box = cropBoxFor(source, true);
  const { width, height } = source.natural;
  outline.style.left = `${(box.x0 / width) * 100}%`;
  outline.style.top = `${(box.y0 / height) * 100}%`;
  outline.style.width = `${((box.x1 - box.x0) / width) * 100}%`;
  outline.style.height = `${((box.y1 - box.y0) / height) * 100}%`;
}

// Drag the whole box, an edge or a corner, kept inside the picture.
function attachDrag(source, picture, outline, onDrag, onDone) {
  outline.addEventListener("pointerdown", (event) => {
    const mode = event.target === outline ? "move" : event.target.dataset?.cropHandle;
    if (!mode) return;
    event.preventDefault();
    event.stopPropagation();
    const { width: natW, height: natH } = source.natural;
    const start = { ...cropBoxFor(source, true) };
    const rect = picture.getBoundingClientRect();
    const scaleX = natW / rect.width;
    const scaleY = natH / rect.height;
    const originX = event.clientX;
    const originY = event.clientY;
    outline.setPointerCapture?.(event.pointerId);
    const move = (moveEvent) => {
      const dx = (moveEvent.clientX - originX) * scaleX;
      const dy = (moveEvent.clientY - originY) * scaleY;
      let { x0, y0, x1, y1 } = start;
      if (mode === "move") {
        const width = x1 - x0;
        const height = y1 - y0;
        x0 = Math.min(Math.max(0, start.x0 + dx), natW - width);
        y0 = Math.min(Math.max(0, start.y0 + dy), natH - height);
        x1 = x0 + width;
        y1 = y0 + height;
      } else {
        if (mode.includes("w")) x0 = start.x0 + dx;
        if (mode.includes("e")) x1 = start.x1 + dx;
        if (mode.includes("n")) y0 = start.y0 + dy;
        if (mode.includes("s")) y1 = start.y1 + dy;
        const minimum = Math.min(MIN_CROP_SIZE, natW, natH);
        if (x1 - x0 < minimum) { if (mode.includes("w")) x0 = x1 - minimum; else x1 = x0 + minimum; }
        if (y1 - y0 < minimum) { if (mode.includes("n")) y0 = y1 - minimum; else y1 = y0 + minimum; }
        ({ x0, y0, x1, y1 } = clampBox({ x0, y0, x1, y1 }, natW, natH));
      }
      source.crop = { x0, y0, x1, y1 };
      place(outline, source);
      onDrag();
    };
    const finish = () => {
      outline.removeEventListener("pointermove", move);
      outline.removeEventListener("pointerup", finish);
      outline.removeEventListener("pointercancel", finish);
      onDone();
    };
    outline.addEventListener("pointermove", move);
    outline.addEventListener("pointerup", finish);
    outline.addEventListener("pointercancel", finish);
  });
}

// The picture of a source, `height` pixels tall, with its trim box when `trim` is on and `showBox` is not off.
export function buildImageView(source, { height, trim, showBox = true, onDrag = () => {}, onDone = () => {} }) {
  const stage = document.createElement("div");
  // The stage is exactly as large as the picture, so the box lines up with it.
  stage.style.cssText = "position:relative;overflow:hidden;line-height:0;touch-action:none;width:fit-content;align-self:center;";
  const picture = document.createElement("img");
  picture.alt = source.name || "reference";
  picture.src = source.url;
  picture.draggable = false;
  picture.style.cssText = `display:block;height:${height}px;width:auto;`;
  stage.append(picture);
  if (trim && showBox && source.natural?.width) {
    const outline = document.createElement("div");
    outline.style.cssText = `position:absolute;border:${OUTLINE_IDLE};box-shadow:0 0 0 9999px rgba(0,0,0,.45);box-sizing:border-box;cursor:move;touch-action:none;`;
    place(outline, source);
    for (const [mode, css] of HANDLES) {
      const zone = document.createElement("div");
      zone.dataset.cropHandle = mode;
      zone.style.cssText = `position:absolute;background:transparent;box-sizing:border-box;${css}`;
      // The edge you are about to grab turns solid, so you can tell where it is.
      zone.addEventListener("pointerenter", () => { outline.style.border = OUTLINE_HOT; });
      zone.addEventListener("pointerleave", () => { outline.style.border = OUTLINE_IDLE; });
      outline.append(zone);
    }
    stage.append(outline);
    attachDrag(source, picture, outline, onDrag, onDone);
  }
  return stage;
}
