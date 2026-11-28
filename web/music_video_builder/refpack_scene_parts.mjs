import { BUILDER_FONT_STACK } from "./constants.mjs";
import { makeButton } from "./controls.mjs";
import { MOTION_LENGTH_SLACK, packPartsForCard } from "./refmod_labels.mjs";
import { ROLE_GUIDE } from "./reference_prompting.mjs";
import { partSummary, setScenePart } from "./refpack_data.mjs";
import { previewTile, refpackPreviewUrl } from "./refpack_studio_picker.mjs";
import { roleInfo } from "./refpack_studio_data.mjs";

// The parts each RefPack uses in one scene: which outfit, whether the voice is sent. A choice here is saved on the
// scene (segment.scene_pack_parts) and wins over the card's own parts. Switching back to the card's parts removes it.
//   segment:   the scene (mutated in place)
//   cards:     the scene's pack cards
//   limit:     the most references a scene can send
//   countNow:  returns how many references the scene sends now
//   onChange:  called after every change
//   sceneSeconds: returns the scene's length
//   matchClip: makes the scene as long as a movement clip of so many frames

const div = (css, text) => {
  const element = document.createElement("div");
  if (css) element.style.cssText = css;
  if (text !== undefined) element.textContent = text;
  return element;
};

export function openScenePackParts({
  segment, sceneName = "This scene", cards, limit = 8, countNow = () => 0, onChange = () => {}, sceneSeconds = () => 0,
  matchClip = null,
}) {
  document.getElementById("vrgdg-refpack-scene-parts")?.remove();
  const backdrop = div("position:fixed;inset:0;z-index:100030;background:rgba(0,0,0,.62);display:flex;align-items:center;justify-content:center;padding:16px;");
  backdrop.id = "vrgdg-refpack-scene-parts";
  backdrop.setAttribute("role", "dialog");
  backdrop.setAttribute("aria-modal", "true");
  const box = div(`width:min(620px,calc(100vw - 32px));max-height:calc(100vh - 32px);overflow:auto;box-sizing:border-box;border:1px solid #3f3f46;border-radius:8px;background:#111827;color:#f8fafc;box-shadow:0 20px 70px rgba(0,0,0,.55);padding:16px;display:flex;flex-direction:column;gap:12px;font-family:${BUILDER_FONT_STACK};`);

  const close = () => {
    document.removeEventListener("keydown", onKey, true);
    backdrop.remove();
  };
  const onKey = (event) => {
    if (event.key === "Escape") {
      event.stopPropagation();
      close();
    }
  };

  const status = div("font-size:12px;color:#a1a1aa;");
  const list = div("display:flex;flex-direction:column;gap:12px;");

  const render = () => {
    list.replaceChildren();
    for (const card of cards) {
      const group = div("border:1px solid #27272a;border-radius:8px;background:#18181b;padding:10px;display:flex;flex-direction:column;gap:6px;");
      const head = div("display:flex;align-items:center;gap:10px;");
      const picture = previewTile(refpackPreviewUrl(card.refmod.name), true, 56);
      picture.style.width = "56px";
      picture.style.flex = "0 0 auto";
      head.append(picture, div("font-size:13px;font-weight:800;", card.name || card.refmod.name));
      group.append(head);
      const on = new Set(packPartsForCard(card, segment.scene_pack_parts).map((part) => part.id));
      for (const part of card.refmod.pack.parts) {
        const info = roleInfo(part.role);
        const row = document.createElement("label");
        row.style.cssText = `display:flex;align-items:flex-start;gap:8px;font-size:12px;cursor:pointer;border-left:3px solid ${info.color};padding:4px 0 4px 8px;`;
        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";
        checkbox.checked = on.has(part.id);
        checkbox.onchange = () => {
          setScenePart(segment, card, part.id, checkbox.checked);
          onChange();
          render();
        };
        const words = div("display:flex;flex-direction:column;gap:2px;min-width:0;");
        words.append(
          div("font-weight:700;", `${part.label || part.id} · ${info.label}`),
          div("font-size:11px;color:#94a3b8;", partSummary(part)),
          // How the prompt writer uses this part.
          div("font-size:11px;color:#a1a1aa;line-height:1.4;", ROLE_GUIDE[part.role]?.[0] || ""),
        );
        row.append(checkbox, words);
        row.title = part.description || "";
        group.append(row);
        // A movement is copied best by a scene as long as its clip.
        if (part.role === "motion" && part.frames && on.has(part.id)) {
          const clip = part.frames / 24;
          const length = sceneSeconds();
          const differs = Math.abs(length - clip) > 0.02;
          const line = div("display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding-left:32px;");
          line.append(div(`font-size:11px;color:${Math.abs(length - clip) > MOTION_LENGTH_SLACK ? "#fbbf24" : "#a1a1aa"};`,
            `${part.pose ? "Pose clip" : "Clip"}: ${clip.toFixed(2)} s · this scene: ${length.toFixed(2)} s`));
          if (differs && matchClip) {
            const match = makeButton("Match scene to clip");
            match.style.padding = "4px 9px";
            match.style.fontSize = "11px";
            match.onclick = () => {
              matchClip(part.frames);
              render();
            };
            line.append(match);
          }
          group.append(line);
        }
      }
      list.append(group);
    }
    const count = countNow();
    status.textContent = `${sceneName} sends ${count} of ${limit} references.${count > limit ? " Switch some parts off before rendering." : ""}`;
    status.style.color = count > limit ? "#fca5a5" : "#a1a1aa";
  };

  const reset = makeButton("Use each card's parts");
  reset.onclick = () => {
    delete segment.scene_pack_parts;
    onChange();
    render();
  };
  const done = makeButton("Done", "primary");
  done.onclick = close;
  const buttons = div("display:flex;justify-content:space-between;gap:8px;");
  buttons.append(reset, done);

  box.append(
    div("font-size:17px;font-weight:900;", "RefPack parts for this scene"),
    div("font-size:12px;color:#a1a1aa;line-height:1.5;", "Choose what each pack sends here, for example another outfit, or the voice for a speaking scene. Create the scene prompt again after changing parts."),
    list, status, buttons,
  );
  backdrop.append(box);
  backdrop.addEventListener("click", (event) => {
    if (event.target === backdrop) close();
  });
  document.addEventListener("keydown", onKey, true);
  document.body.append(backdrop);
  render();
}
