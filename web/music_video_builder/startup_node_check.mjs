// At Builder startup: looks for custom node packs the Builder uses that ComfyUI does not have, and offers to install them.
// The status and the install are the Custom Nodes routes, so the Builder in ComfyUI and H3 Studio behave the same.

import { api } from "../../../scripts/api.js";
import { confirmComfyRestart, restartComfyUi, runningJobCount } from "./comfy_restart.mjs";
import { BUILDER_FONT_STACK } from "./constants.mjs";
import { makeButton, toast } from "./controls.mjs";
import { managerNoteText, startupMissingIds } from "./custom_nodes_status.mjs";
import { VIDEO_BUILDER_CUSTOM_NODES } from "./models.mjs";

export const NODE_STATUS_URL = "/vrgdg/video_builder/custom_nodes/status";
export const NODE_INSTALL_URL = "/vrgdg/video_builder/custom_nodes/install";
export const SKIPPED_NODES_KEY = "vrgdg.custom_nodes.skipped";
const RETRY_MS = 10000;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
let checked = false;

// The packs set aside with "Don't ask again".
function skippedIds(storage) {
  try {
    const saved = JSON.parse(storage?.getItem(SKIPPED_NODES_KEY) || "[]");
    return Array.isArray(saved) ? saved : [];
  } catch {
    return [];
  }
}

function skip(storage, ids) {
  try {
    storage?.setItem(SKIPPED_NODES_KEY, JSON.stringify([...new Set([...skippedIds(storage), ...ids])]));
  } catch {
    // Storage is not available: the packs are asked about again next time.
  }
}

async function readJson(url, options) {
  const response = await api.fetchApi(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok || !data?.ok) throw new Error(String(data?.error || `Request failed (HTTP ${response.status}).`));
  return data;
}

function element(tag, css = "", text = "") {
  const node = document.createElement(tag);
  node.style.cssText = css;
  if (text) node.textContent = text;
  return node;
}

function button(label, onClick, kind = "neutral") {
  const made = makeButton(label, kind);
  made.onclick = onClick;
  return made;
}

// The window that lists the missing packs and installs them, one request for each so one failure does not stop the others.
export function showMissingNodesDialog(ids, status, { storage = window.localStorage, confirm = confirmComfyRestart, restart = restartComfyUi } = {}) {
  // In the order of the Custom Nodes list, which is also the order they are installed in.
  const items = VIDEO_BUILDER_CUSTOM_NODES.filter((item) => ids.includes(item.id));
  if (!items.length) return null;
  let waiting = items;
  let needsRestart = false;
  let hidden = false;

  const backdrop = element("div", "position:fixed;inset:0;z-index:100008;background:rgba(0,0,0,.72);display:flex;align-items:center;justify-content:center;padding:20px;box-sizing:border-box;");
  const box = element("div", `width:min(640px,calc(100vw - 40px));max-height:calc(100vh - 40px);border:1px solid #155e75;border-radius:10px;background:#0f172a;color:#f8fafc;box-shadow:0 24px 80px rgba(0,0,0,.65);padding:16px;display:flex;flex-direction:column;gap:12px;font-family:${BUILDER_FONT_STACK};`);
  const title = element("div", "font-size:17px;font-weight:600;color:#cffafe;", "Custom nodes are missing");
  const intro = element("div", "font-size:13px;line-height:1.45;color:#cbd5e1;", "ComfyUI does not have these custom node packs that the Video Builder uses:");
  const list = element("div", "display:flex;flex-direction:column;gap:8px;overflow:auto;min-height:60px;");
  for (const item of items) {
    const row = element("div", "border:1px solid #334155;border-radius:7px;background:#111827;padding:9px 11px;");
    row.append(element("div", "font-size:13px;font-weight:700;", item.label), element("div", "margin-top:3px;font-size:12px;line-height:1.4;color:#94a3b8;", item.note));
    list.append(row);
  }
  const canInstall = status?.manager_available !== false;
  const warning = element("div", `display:${canInstall ? "none" : "block"};padding:10px 12px;border:1px solid #b91c1c;border-radius:7px;background:#450a0a;color:#fecaca;font-size:12px;line-height:1.4;`, canInstall ? "" : managerNoteText(status));
  const message = element("div", "display:none;max-height:180px;overflow:auto;white-space:pre-wrap;word-break:break-word;padding:10px 12px;border:1px solid #1d4ed8;border-radius:7px;background:#172554;color:#bfdbfe;font-size:12px;line-height:1.45;");
  const dontAsk = element("label", "display:flex;align-items:center;gap:7px;font-size:12px;color:#cbd5e1;cursor:pointer;");
  const dontAskBox = element("input");
  dontAskBox.type = "checkbox";
  dontAsk.append(dontAskBox, element("span", "", "Don't ask again for these packs"));
  const actions = element("div", "display:flex;justify-content:flex-end;flex-wrap:wrap;gap:8px;");

  const say = (text) => {
    message.textContent = text;
    message.style.display = text ? "block" : "none";
  };
  const close = () => {
    if (dontAskBox.checked) skip(storage, waiting.map((item) => item.id));
    backdrop.remove();
  };

  function resultButtons() {
    const shown = [];
    if (needsRestart) shown.push(button("Restart ComfyUI", restartNow, "primary"));
    if (waiting.length) shown.push(button("Try Again", install, needsRestart ? "neutral" : "primary"));
    shown.push(button("Close", close));
    actions.replaceChildren(...shown);
  }

  async function install() {
    dontAskBox.checked = false;
    dontAsk.style.display = "none";
    const running = button("Installing...", null, "primary");
    running.disabled = true;
    actions.replaceChildren(running, button("Hide", () => {
      hidden = true;
      backdrop.remove();
    }));
    const todo = waiting;
    const failed = [];
    for (const [index, item] of todo.entries()) {
      say(`Installing ${index + 1} of ${todo.length}: ${item.label}. This can take several minutes.`);
      try {
        await readJson(NODE_INSTALL_URL, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ids: [item.id] }), timeoutMs: null });
      } catch (error) {
        failed.push({ item, reason: String(error?.message || error) });
      }
    }
    waiting = failed.map((entry) => entry.item);
    const installed = todo.length - failed.length;
    needsRestart = needsRestart || installed > 0;
    const lines = installed ? [`Installed ${installed} of ${todo.length}. Restart ComfyUI to load ${installed === 1 ? "it" : "them"}.`] : [];
    for (const { item, reason } of failed) lines.push(`${item.label} could not be installed:\n${reason.slice(-600)}`);
    say(lines.join("\n\n"));
    resultButtons();
    // A hidden window comes back with the result.
    if (hidden) {
      hidden = false;
      document.body.append(backdrop);
      toast(failed.length ? "Some custom nodes could not be installed." : "Custom nodes installed. Restart ComfyUI to load them.", failed.length > 0);
    }
  }

  async function restartNow() {
    if (!(await confirm(await runningJobCount(api)))) return;
    actions.replaceChildren(button("Close", close));
    say("Restarting ComfyUI. This takes about a minute.");
    try {
      await restart(api);
      needsRestart = false;
      say("ComfyUI restarted. If you use the Builder in a browser, refresh the page.");
    } catch (error) {
      say(String(error?.message || error));
    }
    resultButtons();
  }

  const installButton = button("Install Missing Nodes", install, "primary");
  installButton.disabled = !canInstall;
  actions.append(installButton, button("Not now", close));
  box.append(title, intro, list, warning, message, dontAsk, actions);
  backdrop.append(box);
  document.body.append(backdrop);
  return backdrop;
}

// Asks until ComfyUI can say what is installed (H3 Studio can start before ComfyUI), then offers the missing packs.
// Gives the ids it found missing, or null when the Builder closed first.
export async function checkCustomNodes({ isOpen = () => true, storage = window.localStorage, wait = sleep, show = showMissingNodesDialog } = {}) {
  while (isOpen()) {
    const status = await readJson(NODE_STATUS_URL, { cache: "no-store" }).catch(() => null);
    const ids = startupMissingIds(status, skippedIds(storage));
    if (ids) {
      if (ids.length && isOpen()) show(ids, status, { storage });
      return ids;
    }
    await wait(RETRY_MS);
  }
  return null;
}

// Once for each page load. A Builder closed before ComfyUI answered checks again when it is opened.
export function startCustomNodesCheck(options) {
  if (checked) return;
  checked = true;
  checkCustomNodes(options)
    .then((ids) => {
      checked = ids !== null;
    })
    .catch((error) => {
      checked = false;
      console.warn("[VRGDG Music Builder] The custom node check failed:", error);
    });
}
