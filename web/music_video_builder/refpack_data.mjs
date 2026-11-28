// Pure helpers for RefPacks in the Builder: how a pack from the library appears beside single RefMods in the pickers,
// and what a Reference Builder card stores for it. Tested with Node.
//
// A card that uses a pack is still a RefMod card (source "refmod"), with refmod.kind "pack" and refmod.pack =
// { type, parts, on? }. "on" lists the parts the card uses; without it the pack's own defaults apply.

import { cleanCardPack, packPartsForCard } from "./refmod_labels.mjs";

// The RefMod folders whose cards may pick a pack of each type, first one first.
export const PACK_TYPE_FOLDERS = {
  character: ["identity"],
  creature: ["creature"],
  location: ["background"],
  outfit: ["clothing_men", "clothing_women"],
  style: ["style"],
  object: ["object"],
  prop: ["prop"],
  vehicle: ["vehicle"],
  motion: ["pose_motion"],
  voice: ["generic"],
};

export const PACK_TYPE_LABELS = {
  character: "Character", creature: "Creature", location: "Location", outfit: "Outfit", style: "Style",
  object: "Object", prop: "Prop", vehicle: "Vehicle", motion: "Motion", voice: "Voice",
};

const REFERENCE_TYPE_BY_PACK = {
  character: "character", creature: "creature", location: "environment", outfit: "outfit", style: "style",
  object: "object", prop: "prop", vehicle: "vehicle", motion: "other", voice: "other",
};

const KIND_WORDS = { image: "picture", video: "video", audio: "audio clip" };

export const isPackEntry = (entry) => entry?.kind === "pack";

export function referenceTypeForPack(packType) {
  return REFERENCE_TYPE_BY_PACK[packType] || "other";
}

// One entry of GET /vrgdg/refpack/library in the shape of a RefMod library entry, so the pickers can list both.
export function packLibraryEntry(pack) {
  const folders = PACK_TYPE_FOLDERS[pack?.pack_type] || ["generic"];
  return {
    name: pack.name, folder: folders[0], folders, type: folders[0], kind: "pack", pack_type: pack.pack_type,
    title: pack.title || pack.stem || pack.name, frames: Number(pack.members) || 0, canvas: [0, 0],
    tokens: Number(pack.tokens) || 0, description: String(pack.description || ""),
    prompt_notes: String(pack.prompt_notes || ""), features: pack.features || [], tags: pack.features || [],
    mode: "pack", has_preview: Boolean(pack.has_preview), size: Number(pack.size) || 0,
    parts: (pack.parts || []).map((part) => ({ ...part })),
  };
}

// The words a list shows for what a pack carries.
export function packSummary(entry) {
  const parts = entry?.parts || [];
  const count = `${parts.length} part${parts.length === 1 ? "" : "s"}`;
  const features = (entry?.features || []).join(", ");
  return features ? `${count}: ${features}` : count;
}

export function partSummary(part) {
  const count = Number(part?.count) || 1;
  return `${count} ${KIND_WORDS[part?.kind] || "reference"}${count === 1 ? "" : "s"} · ${(Number(part?.tokens) || 0).toLocaleString()} tokens`;
}

// The tokens of the parts a card has switched on.
export function packCardTokens(card, choices) {
  return packPartsForCard(card, choices).reduce((sum, part) => sum + (Number(part.tokens) || 0), 0);
}

// What a card stores when a pack is picked. The parts it had switched on are kept when the pack still has them.
export function packCardRefmod(entry, previous = null) {
  const strength = Number(previous?.strength ?? 1);
  const pack = cleanCardPack({ type: entry.pack_type, parts: entry.parts, notes: entry.prompt_notes });
  const kept = previous?.name === entry.name && Array.isArray(previous?.pack?.on) ? previous.pack.on : null;
  if (kept) pack.on = kept.filter((id) => pack.parts.some((part) => part.id === id));
  const refmod = {
    name: entry.name, folder: "packs", type: entry.pack_type, kind: "pack", frames: entry.frames, tokens: 0,
    strength: Number.isFinite(strength) ? Math.min(1, Math.max(0, strength)) : 1, pack,
  };
  refmod.tokens = packCardTokens({ refmod });
  return refmod;
}

// Switch one part of a card's pack on or off. Choosing exactly the pack's defaults removes the card's own list, so a
// pack saved again with other defaults is followed.
export function setCardPart(card, partId, on) {
  const pack = card?.refmod?.pack;
  if (!pack) return;
  const chosen = new Set(packPartsForCard(card).map((part) => part.id));
  if (on) chosen.add(partId);
  else chosen.delete(partId);
  const ordered = pack.parts.map((part) => part.id).filter((id) => chosen.has(id));
  const defaults = pack.parts.filter((part) => part.default !== false).map((part) => part.id);
  if (ordered.join("\n") === defaults.join("\n")) delete pack.on;
  else pack.on = ordered;
  card.refmod.tokens = packCardTokens(card);
}

// The scene's own choice for one card. Matching the card's choice removes the scene override.
export function setScenePart(segment, card, partId, on) {
  const choices = { ...(segment.scene_pack_parts || {}) };
  const cardId = String(card.id);
  const chosen = new Set(packPartsForCard(card, choices).map((part) => part.id));
  if (on) chosen.add(partId);
  else chosen.delete(partId);
  const ordered = card.refmod.pack.parts.map((part) => part.id).filter((id) => chosen.has(id));
  const usual = packPartsForCard(card).map((part) => part.id);
  if (ordered.join("\n") === usual.join("\n")) delete choices[cardId];
  else choices[cardId] = ordered;
  if (Object.keys(choices).length) segment.scene_pack_parts = choices;
  else delete segment.scene_pack_parts;
}

// A character card that has just had its RefMods combined into a pack: only the face is switched on, because the
// clothing and object cards stay mapped to their scenes and must not be sent twice. Strength is kept.
export function switchCardToNewPack(card, entry) {
  const refmod = packCardRefmod(entry, { strength: card.refmod?.strength });
  refmod.pack.on = refmod.pack.parts.filter((part) => part.role === "identity").map((part) => part.id);
  refmod.tokens = packCardTokens({ refmod });
  card.source = "refmod";
  card.refmod = refmod;
  return card;
}

// Bring a card's copy of its pack in line with the library. Returns true when it changed.
export function syncPackCard(card, entry) {
  const refmod = card?.refmod;
  if (!refmod || !isPackEntry(entry)) return false;
  const next = packCardRefmod(entry, refmod);
  if (JSON.stringify([next.pack, next.tokens, next.frames, next.kind]) === JSON.stringify([refmod.pack, refmod.tokens, refmod.frames, refmod.kind])) {
    return false;
  }
  Object.assign(refmod, next);
  return true;
}
