// Which RefMods a scene uses, their order, and the labels the text encoder gives them.
// Pure functions with no imports, so they can be tested with Node.
// The Python twin is minimax/refmod_scene.py. Both are checked against tests/refmod_scene_cases.json.
//
// A RefMod reference is a Reference Builder card with source "refmod" and card.refmod = { name, kind, tokens, strength }.
// The Text Encode with RefMods node numbers visual mods per kind in loader order: <Picture n> for single-frame mods,
// <Video n> for mods with several frames, and <Audio n> for audio. Mods with strength 0 are skipped.
//
// A card whose refmod carries a "pack" names a RefPack. It gives one item per part the scene uses: the parts that make
// up the card itself (a character's face) join into the card's own item, and every other part (an outfit, a voice) is
// an item of its own with the id "card id#part id". A picture part takes one <Picture n> per picture. The scene audio
// is always <Audio 1>, so voice parts are numbered after it.

export const KIND_LABELS = { image: "Picture", video: "Video", audio: "Audio" };
export const CATEGORY_RANK = { character: 0, extra: 1, clothing: 2, object: 3, background: 4, style: 5, motion: 6, voice: 7 };
// The role that makes a pack what its type says. Twin of TYPE_MAIN_ROLE in minimax/refpack_format.py.
export const PACK_TYPE_MAIN_ROLE = {
  character: "identity", creature: "identity", location: "location", outfit: "outfit", style: "style", object: "object",
  prop: "object", vehicle: "object", motion: "motion", voice: "voice",
};
// What each part of a pack is in a scene when it is not part of the card itself: [category, reference type].
const PART_CATEGORIES = {
  identity: ["character", "character"], outfit: ["clothing", "outfit"], location: ["background", "environment"],
  style: ["style", "style"], object: ["object", "object"], motion: ["motion", "other"], voice: ["voice", "other"],
};

const text = (value) => String(value ?? "").trim();

export function isRefmodCard(card) {
  return Boolean(card && typeof card === "object" && text(card.source) === "refmod"
    && card.refmod && typeof card.refmod === "object" && text(card.refmod.name));
}

// The pack part of a card's refmod, cleaned. Null when the card names a single RefMod.
export function cleanCardPack(pack) {
  if (!pack || typeof pack !== "object" || !Array.isArray(pack.parts)) return null;
  const whole = (value) => Math.max(0, Math.trunc(Number(value) || 0));
  const parts = pack.parts.filter((part) => part && typeof part === "object" && text(part.id)).map((part) => ({
    id: text(part.id), role: text(part.role), label: text(part.label), description: text(part.description),
    default: part.default !== false, kind: ["image", "video", "audio"].includes(text(part.kind)) ? text(part.kind) : "image",
    count: Math.max(1, whole(part.count)), tokens: whole(part.tokens),
    // A motion part: saved as a pose video, and how many frames at 24 fps the movement lasts.
    ...(part.pose === true ? { pose: true } : {}), ...(whole(part.frames) ? { frames: whole(part.frames) } : {}),
  }));
  const cleaned = { type: text(pack.type), parts };
  // The pack author's instructions for whoever writes prompts with it.
  if (text(pack.notes)) cleaned.notes = text(pack.notes);
  if (Array.isArray(pack.on)) cleaned.on = pack.on.map(text).filter(Boolean);
  return cleaned;
}

// The RefMod part of a card, cleaned, for places that rebuild cards field by field (the storyboard catalog). Returns {}
// for cards that are not RefMods. Twin of _refmod_card_fields in storyboard/scene_helpers.py.
export function refmodCardFields(card) {
  if (!isRefmodCard(card)) return {};
  const refmod = card.refmod;
  const number = (value, fallback) => (Number.isFinite(Number(value)) ? Number(value) : fallback);
  const fields = {
    source: "refmod",
    refmod: {
      name: text(refmod.name), folder: text(refmod.folder), type: text(refmod.type),
      kind: text(refmod.kind) === "image" ? "image" : "video",
      tokens: Math.trunc(number(refmod.tokens, 0)), frames: Math.trunc(number(refmod.frames, 1)),
      strength: Math.min(1, Math.max(0, number(refmod.strength ?? 1, 1))),
    },
  };
  const pack = cleanCardPack(refmod.pack);
  if (pack) {
    fields.refmod.kind = "pack";
    fields.refmod.pack = pack;
  }
  if (text(card.reference_type)) fields.reference_type = text(card.reference_type);
  if (text(card.wears)) fields.wears = text(card.wears);
  if (text(card.clothing_set)) fields.clothing_set = text(card.clothing_set);
  if (card.follow === false) fields.follow = false;
  return fields;
}

// The card fields as one scene sends them: a pack card carries the parts that scene chose.
export function refmodSceneCardFields(card, scene) {
  const fields = refmodCardFields(card);
  const chosen = scene?.scene_pack_parts?.[text(card?.id)];
  if (fields.refmod?.pack && Array.isArray(chosen)) fields.refmod.pack = { ...fields.refmod.pack, on: chosen.map(text).filter(Boolean) };
  return fields;
}

// A card that is somebody: every card that is not a RefMod, and RefMods of the character or creature type. Clothing, objects,
// props, vehicles, styles and settings are things in a scene, so they are never performers, speakers or part of the cast.
export function isIdentityCard(card) {
  return !isRefmodCard(card) || cardCategory(card) === "character";
}

export function cardCategory(card, kind = "subject") {
  if (kind === "extra") return "extra";
  if (kind === "location") return "background";
  const referenceType = text(card?.reference_type) || "character";
  // A creature is stored as a creature but acts in the scene like a character.
  if (referenceType === "character" || referenceType === "creature") return "character";
  if (referenceType === "outfit") return "clothing";
  if (referenceType === "environment") return "background";
  if (referenceType === "style") return "style";
  return "object";
}

function strengthOf(card) {
  const value = Number(card.refmod.strength ?? 1);
  if (!Number.isFinite(value)) return 1;
  return Math.min(1, Math.max(0, value));
}

function itemFor(card, kind) {
  const refmod = card.refmod;
  return {
    key: `${kind}:${text(card.id)}`,
    card_id: text(card.id),
    name: text(card.name) || text(refmod.name),
    category: cardCategory(card, kind),
    reference_type: text(card.reference_type) || (kind === "location" ? "environment" : "character"),
    mod_name: text(refmod.name),
    kind: text(refmod.kind) || "video",
    strength: strengthOf(card),
    tokens: Math.trunc(Number(refmod.tokens) || 0),
    description: text(card.description),
    wears: text(card.wears),
  };
}

// The parts of a pack card a scene uses, in pack order: the scene's own choice (choices[card id]) wins, then the
// card's (pack.on), then the pack's defaults. Twin of pack_parts_for_card in minimax/refmod_scene.py.
export function packPartsForCard(card, choices) {
  const pack = card?.refmod?.pack;
  const parts = (Array.isArray(pack?.parts) ? pack.parts : []).filter((part) => part && text(part.id));
  const scene = choices && typeof choices === "object" ? choices[text(card?.id)] : undefined;
  const chosen = Array.isArray(scene) ? scene : pack?.on;
  if (!Array.isArray(chosen)) return parts.filter((part) => part.default !== false);
  const wanted = new Set(chosen.map(text));
  return parts.filter((part) => wanted.has(text(part.id)));
}

function packEntry(base, parts) {
  return {
    ...base, pack: true, parts: parts.map((part) => text(part.id)), kind: text(parts[0].kind) || "image",
    count: parts.reduce((sum, part) => sum + Math.max(1, Math.trunc(Number(part.count) || 1)), 0),
    tokens: parts.reduce((sum, part) => sum + Math.trunc(Number(part.tokens) || 0), 0),
    ...(parts.some((part) => part.pose === true) ? { pose: true } : {}),
    ...(parts.some((part) => part.frames) ? { frames: Math.max(...parts.map((part) => Math.trunc(Number(part.frames) || 0))) } : {}),
  };
}

function packItems(card, kind, choices) {
  const base = itemFor(card, kind);
  const own = { ...base, pack_owner: base.name, pack_notes: text(card.refmod.pack.notes) };
  const mainRole = PACK_TYPE_MAIN_ROLE[text(card.refmod.pack.type)] || "identity";
  const parts = packPartsForCard(card, choices);
  const main = parts.filter((part) => text(part.role) === mainRole);
  // Movement and voice packs are not a person or a thing, whatever type their card was given.
  if ((mainRole === "motion" || mainRole === "voice") && own.category !== "extra") own.category = mainRole;
  const items = [];
  if (main.length) items.push(packEntry(own, main.filter((part) => text(part.kind) === text(main[0].kind))));
  const person = own.category === "character" || own.category === "extra";
  for (const part of parts) {
    const role = text(part.role);
    if (role === mainRole || !PART_CATEGORIES[role]) continue;
    const [category, referenceType] = PART_CATEGORIES[role];
    const cardId = `${own.card_id}#${text(part.id)}`;
    items.push(packEntry({
      ...own, key: `${kind}:${cardId}`, card_id: cardId, name: `${own.name}'s ${text(part.label) || role}`, category,
      reference_type: referenceType, description: text(part.description), wears: person ? own.card_id : own.wears,
    }, [part]));
  }
  return items;
}

function splitIds(value) {
  if (Array.isArray(value)) return value.map(text).filter(Boolean);
  return String(value ?? "").split(",").map((item) => item.trim()).filter(Boolean);
}

// Stable order: category rank, then (for clothing) the position of the character who wears it.
export function orderItems(items) {
  const characters = items.filter((item) => item.category === "character").map((item) => item.card_id);
  const keyed = items.map((item, position) => {
    const wearer = item.category === "clothing" && characters.includes(item.wears) ? characters.indexOf(item.wears) : characters.length;
    return { item, position, rank: CATEGORY_RANK[item.category] ?? 3, wearer: item.category === "clothing" ? wearer : 0 };
  });
  keyed.sort((a, b) => (a.rank - b.rank) || (a.wearer - b.wearer) || (a.position - b.position));
  return keyed.map((entry) => entry.item);
}

// The subject cards a scene sends: none when the scene is marked "no character present", even though the standard
// subject fallback still picks the project's first character for it. Twin of scene_subject_cards in refmod_scene.py.
export function sceneSubjectCards(scene, subjectCards) {
  return scene?.no_character_present ? [] : (subjectCards || []);
}

// Turn the cards a scene uses into ordered RefMod items.
//   subjectCards: the subject cards the scene maps to, in map order
//   extraCards:   extras sent to MiniMax
//   locationCard: the scene's location card or null
//   allSubjects:  every subject card (clothing cards are found here)
//   override:     { characterId: clothing card id(s) } chosen for this scene ("" means none)
//   partChoices:  segment.scene_pack_parts, the parts each pack card uses in this scene
// Clothing is used in a scene only when the scene selects it (it is one of subjectCards). Its "wears" link says who wears
// it, and decides where it sits in the order and how the prompt words it, but never adds it to a scene by itself, so an
// unselected clothing card is not sent to the render. An override (no longer set by any control) can still name cards.
export function composeRefmodItems(subjectCards, extraCards, locationCard, allSubjects, override = {}, partChoices = {}) {
  const chosenFor = override && typeof override === "object" ? override : {};
  let items = [];
  const seen = new Set();
  const subjects = (allSubjects || []).filter((card) => card && typeof card === "object");
  const add = (card, kind) => {
    if (!isRefmodCard(card)) return;
    const key = `${kind}:${text(card.id)}`;
    if (seen.has(key)) return;
    seen.add(key);
    if (card.refmod.pack && typeof card.refmod.pack === "object") items.push(...packItems(card, kind, partChoices));
    else items.push(itemFor(card, kind));
  };
  for (const card of subjectCards || []) add(card, "subject");
  for (const card of extraCards || []) add(card, "extra");
  const characterIds = items.filter((item) => item.category === "character").map((item) => item.card_id);
  for (const characterId of characterIds) {
    if (Object.prototype.hasOwnProperty.call(chosenFor, characterId)) {
      const chosen = new Set(splitIds(chosenFor[characterId]));
      items = items.filter((item) => !(item.category === "clothing" && item.wears === characterId && !chosen.has(item.card_id)));
      for (const card of subjects) {
        if (chosen.has(text(card.id))) add(card, "subject");
      }
    }
  }
  add(locationCard, "location");
  return orderItems(items);
}

// Who wears or uses each piece of clothing or prop in one scene. users: segment.scene_item_users, { card id: character
// card id }, set in the Story Builder's Scenes tab. A choice naming a character who is not in the scene is ignored.
// Twin of apply_scene_item_users in minimax/refmod_scene.py.
export function applySceneItemUsers(items, users) {
  const chosen = users && typeof users === "object" ? users : {};
  const characters = new Set((items || []).filter((item) => item.category === "character").map((item) => item.card_id));
  const changed = (items || []).map((item) => {
    const user = text(chosen[item.card_id]);
    return (item.category === "clothing" || item.category === "object") && characters.has(user) ? { ...item, wears: user } : item;
  });
  return orderItems(changed);
}

// Add a label (for example "<Video 2>") to each item the way Text Encode with RefMods numbers them. Items with strength 0
// get an empty label. An item with several references (a pack's picture part) also gets "labels", one per reference.
// sceneAudio says the render has the scene audio, which is <Audio 1>, so voice items are numbered after it. With
// includeAudio an entry for the scene audio mod is appended.
export function assignLabels(items, includeAudio = false, sceneAudio = includeAudio) {
  const counters = { image: 0, video: 0, audio: sceneAudio ? 1 : 0 };
  const labelled = items.map((item) => {
    const kind = Object.prototype.hasOwnProperty.call(KIND_LABELS, item.kind) ? item.kind : "video";
    const labels = [];
    if (item.strength > 0) {
      for (let index = 0; index < Math.max(1, Math.trunc(Number(item.count) || 1)); index += 1) {
        counters[kind] += 1;
        labels.push(`<${KIND_LABELS[kind]} ${counters[kind]}>`);
      }
    }
    return { ...item, label: labels[0] || "", ...(item.pack ? { labels } : {}) };
  });
  if (includeAudio && sceneAudio) {
    labelled.push({
      key: "audio:scene", card_id: "", name: "Scene audio", category: "audio", reference_type: "audio", mod_name: "",
      kind: "audio", strength: 1, tokens: 0, description: "", wears: "", label: "<Audio 1>",
    });
  }
  return labelled;
}

// How far a scene's length may differ from its movement clip before it is mentioned.
export const MOTION_LENGTH_SLACK = 0.25;

// One line for each movement whose clip is not as long as the scene. Twin of motion_length_warnings.
export function motionLengthWarnings(items, sceneSeconds) {
  return (items || []).filter((item) => {
    const frames = Math.trunc(Number(item.frames) || 0);
    return item.category === "motion" && frames && (item.strength ?? 1) > 0 && sceneSeconds > 0
      && Math.abs(sceneSeconds - frames / 24) > MOTION_LENGTH_SLACK;
  }).map((item) => `${item.name}: the movement clip is ${(item.frames / 24).toFixed(2)} s and the scene is ${sceneSeconds.toFixed(2)} s. A movement is copied best when the scene is as long as its clip.`);
}

// The end that makes a scene starting at `start` as long as a clip of `frames` at 24 fps. Rounded down to a millisecond,
// so the render never asks for one frame more than the clip has.
export function clipSceneEnd(start, frames) {
  return Math.floor((Number(start || 0) + frames / 24) * 1000 + 1e-6) / 1000;
}

export function totalTokens(items) {
  return items.filter((item) => item.strength > 0).reduce((sum, item) => sum + (Number(item.tokens) || 0), 0);
}

// What the scene's clothing control shows: one row per character in the scene, with every saved-RefMod clothing card as
// a choice. "current" is the clothing the scene uses for that character now ("" = none), "overridden" says whether the
// scene overrides the card defaults. items: the scene's composed items. override: segment.refmod_clothing_override.
export function clothingChoices(items, allSubjects, override) {
  const chosenFor = override && typeof override === "object" ? override : {};
  const clothing = (allSubjects || []).filter((card) => isRefmodCard(card) && cardCategory(card) === "clothing");
  if (!clothing.length) return [];
  return (items || []).filter((item) => item.category === "character").map((character) => {
    const overridden = Object.prototype.hasOwnProperty.call(chosenFor, character.card_id);
    const chosen = new Set(overridden ? splitIds(chosenFor[character.card_id]) : []);
    const worn = items.find((item) => item.category === "clothing" && (overridden ? chosen.has(item.card_id) : item.wears === character.card_id));
    return {
      character_id: character.card_id,
      character: character.name,
      current: worn ? worn.card_id : "",
      overridden,
      options: clothing.map((card) => ({ id: text(card.id), name: text(card.name) || "Clothing" })),
    };
  });
}

export const TOKEN_WARN_LIMIT = 8192;
export const IMBALANCE_RATIO = 2;

// Scene token total and character balance. Twin of token_report in minimax/refmod_scene.py. A character weighing less
// than half of the strongest one (tokens x strength) tends to be duplicated or replaced by the stronger ones.
export function tokenReport(items) {
  const active = (items || []).filter((item) => item.strength > 0);
  const total = active.reduce((sum, item) => sum + (Number(item.tokens) || 0), 0);
  const people = active
    .filter((item) => (item.category === "character" || item.category === "extra") && Number(item.tokens) > 0)
    .map((item) => ({ weight: Number(item.tokens) * Number(item.strength), item }));
  let imbalance = null;
  if (people.length >= 2) {
    const weak = people.reduce((best, entry) => (entry.weight < best.weight ? entry : best));
    const strong = people.reduce((best, entry) => (entry.weight > best.weight ? entry : best));
    if (weak.weight > 0 && strong.weight / weak.weight > IMBALANCE_RATIO) {
      imbalance = { weak: weak.item.name, strong: strong.item.name, ratio: Math.round((strong.weight / weak.weight) * 10) / 10 };
    }
  }
  return { total, limit: TOKEN_WARN_LIMIT, over_limit: total > TOKEN_WARN_LIMIT, imbalance };
}

// One short line for the scene status: the token total plus any warning. Empty when there is nothing to show.
export function tokenStatusText(items) {
  if (!(items || []).some((item) => item.strength > 0)) return "";
  const report = tokenReport(items);
  let line = `RefMods: ${report.total.toLocaleString()} tokens.`;
  if (report.over_limit) line += ` Over ${report.limit.toLocaleString()}: this scene may not render or may crash. Lower a strength or use lighter RefMods.`;
  if (report.imbalance) {
    line += ` ${report.imbalance.weak} is ${report.imbalance.ratio}x lighter than ${report.imbalance.strong} and may be duplicated. Add images to ${report.imbalance.weak} or lower ${report.imbalance.strong}'s strength.`;
  }
  return line;
}

// The prompt writer names cast members as <Subject n> (name), numbered in scene order, so <Subject n> is the n-th
// RefMod item. Text Encode with RefMods only binds a RefMod to the words around its real label (<Video n>, <Picture n>),
// so every <Subject n> mention is replaced by the label with the name beside it: "<Video 1> (The man)".
// A RefMod the shots never name gets one short sentence in the first shot instead (clothing goes after its wearer).
// Call this once, on freshly assembled prompt text. Running it again changes nothing.
export function attachRefmodLabels(promptText, items) {
  let text = String(promptText ?? "");
  const labelled = (items || []).filter((item) => item.label);
  if (!labelled.length) return text;
  // Every <Subject n> becomes the RefMod's own label with its name beside it, on every mention: "<Video 1> (Darrel)".
  // The text encoder binds a RefMod to the words around its real label, so the label replaces the writer's tag.
  const escapeTag = (value) => String(value).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  for (const item of labelled) {
    const tag = `<Subject ${(items.indexOf(item) + 1)}>`;
    text = text.replace(new RegExp(`${escapeTag(tag)}(?:\\s*\\([^)]*\\))?`, "g"), () => `${item.label} (${item.name})`);
  }
  // A RefMod the writer never named is placed the way its kind belongs in a scene: clothing is worn by its character,
  // an object is held by the character who uses it, a vehicle is stood beside by the main character, a prop is part of
  // the set, and only people and creatures are "in the scene".
  const mainLabel = () => {
    const main = labelled.find((candidate) => candidate.category === "character");
    return main ? `${main.label} (${main.name})` : "";
  };
  const userLabel = (item) => {
    const user = labelled.find((candidate) => candidate.category === "character" && candidate.card_id === item.wears);
    return user ? `${user.label} (${user.name})` : mainLabel();
  };
  const sentenceFor = (item) => {
    if (item.category === "background") return `The setting is ${item.label}.`;
    if (item.category === "style") return `The visual style follows ${item.label}.`;
    if (item.category === "voice") {
      const speaker = userLabel(item);
      return speaker ? `${speaker} has the voice heard in ${item.label}.` : `The voice in the scene is the one heard in ${item.label}.`;
    }
    if (item.category === "motion") {
      const mover = userLabel(item);
      return mover ? `${mover} performs the movement shown in ${item.label}.` : `The movement follows ${item.label}.`;
    }
    const main = mainLabel();
    if (item.category === "clothing") return main ? `${main} wears ${item.label} (${item.name}).` : `${item.label} (${item.name}) is worn in the scene.`;
    if (item.category === "object") {
      const type = String(item.reference_type ?? "").trim();
      if (type === "vehicle") return main ? `${main} stands beside ${item.label} (${item.name}).` : `${item.label} (${item.name}) is parked in the scene.`;
      if (type === "prop") return `${item.label} (${item.name}) stands in the scene as part of the set.`;
      const user = userLabel(item);
      return user ? `${user} holds ${item.label} (${item.name}).` : `${item.label} (${item.name}) is placed in the scene.`;
    }
    return `${item.label} (${item.name}) is in the scene.`;
  };
  // A sentence the writer did not write goes at the end of the first shot, or at the end of a prompt without shots.
  const addSentence = (extra, last = false) => {
    const shots = [...text.matchAll(/\[Shot \d+\]/g)].map((match) => match.index);
    if (!shots.length) {
      text = `${text.trimEnd()} ${extra}`;
      return;
    }
    const start = last ? shots[shots.length - 1] : shots[0];
    // The last shot ends where the next section of an assembled prompt begins.
    const following = text.slice(start).search(/\n\s*\n(?=[a-z_]+:\n)/);
    const end = !last && shots.length > 1 ? shots[1] : following >= 0 ? start + following : text.length;
    const block = text.slice(start, end);
    const trailing = block.match(/\s*$/)[0];
    text = `${text.slice(0, start)}${block.slice(0, block.length - trailing.length)} ${extra}${trailing}${text.slice(end)}`;
  };
  const missing = labelled.filter((item) => !text.includes(item.label));
  for (const item of missing) {
    const wearer = item.category === "clothing" ? labelled.find((candidate) => candidate.card_id === item.wears && text.includes(candidate.label)) : null;
    // Somebody already shown in one outfit changes into the next; they never wear both.
    if (wearer && labelled.some((other) => other !== item && other.category === "clothing" && other.wears === item.wears && text.includes(other.label))) {
      addSentence(`Later in the scene, ${wearer.label} (${wearer.name}) wears ${item.label} (${item.name}) instead.`, true);
      continue;
    }
    if (wearer) {
      // After the wearer's label and its "(name)", so the name stays next to the person it names.
      const at = text.indexOf(wearer.label);
      const afterLabel = at + wearer.label.length;
      const named = text.slice(afterLabel).match(/^\s*\([^)]*\)/);
      const end = named ? afterLabel + named[0].length : afterLabel;
      const closing = /^\s*[.,;]/.test(text.slice(end)) ? "" : ",";
      text = `${text.slice(0, end)}, wearing ${item.label} (${item.name})${closing}${text.slice(end)}`;
      continue;
    }
    addSentence(sentenceFor(item));
  }
  // A pack part with several pictures names the others once, so every one of them is tied to what it shows.
  for (const item of labelled) {
    const others = (item.labels || []).slice(1).filter((label) => !text.includes(label));
    if (!others.length) continue;
    const list = others.length === 1 ? others[0] : `${others.slice(0, -1).join(", ")} and ${others[others.length - 1]}`;
    addSentence(`${list} also ${others.length === 1 ? "shows" : "show"} ${item.name}.`);
  }
  return text;
}

// The writer sometimes names a person without their <Subject n> label ("Darrel (Darrel)") and sometimes writes a garment
// as if it were a person ("Warm Clothing remains still beside him"). This repairs one shot's text before the RefMod
// labels are attached: a person is named by label with the name in parentheses on first mention and by label after
// that (quoted lyrics are left alone), and a sentence that starts with a garment doing something a person does is dropped.
//   people:   [{ label: "<Subject 1>", name: "Darrel" }]
//   garments: [{ label: "<Subject 2>", name: "Warm Clothing" }]
export function enforceCastLabels(shotText, people = [], garments = []) {
  let result = String(shotText ?? "");
  const escape = (value) => String(value).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const outsideQuotes = (value, change) => value.split(/(“[^”]*”|"[^"]*")/).map((chunk, index) => (index % 2 ? chunk : change(chunk))).join("");
  for (const person of people) {
    const label = text(person?.label);
    const name = text(person?.name);
    if (!label || !name || result.includes(label)) continue;
    const pattern = new RegExp(`\\b${escape(name)}(?:\\s*\\(\\s*${escape(name)}\\s*\\))?(?!\\w)`, "gi");
    let first = true;
    result = outsideQuotes(result, (chunk) => chunk.replace(pattern, () => {
      const replacement = first ? `${label} (${name})` : label;
      first = false;
      return replacement;
    }));
  }
  const doing = "(?:remain|stand|sit|rest|stay|wait|watch|observ|look|lie|lean|hover|float|appear|is|are)\\w*";
  for (const garment of garments) {
    const names = [text(garment?.label), text(garment?.name)].filter(Boolean).map(escape).join("|");
    if (!names) continue;
    result = result.replace(new RegExp(`(^|[.!?]\\s+)(?:${names})(?:\\s*\\([^)]*\\))?\\s+${doing}\\b[^.!?]*[.!?]\\s*`, "gi"), "$1");
    // A garment the writer still names ("wearing Warm Clothing") gets its tag, so it ends up as "<Video 2> (Warm Clothing)".
    const label = text(garment?.label);
    const name = text(garment?.name);
    if (label && name && !result.includes(label)) {
      const plain = new RegExp(`(?<![\\w(])${escape(name)}(?:\\s*\\(\\s*${escape(name)}\\s*\\))?(?![\\w)])`, "i");
      result = outsideQuotes(result, (chunk) => chunk.replace(plain, `${label} (${name})`));
    }
  }
  return result.replace(/ {2,}/g, " ").trim();
}

// The ordered list the render payload carries: everything but the scene audio, which the render adds itself.
export function referencePayload(items) {
  return items.filter((item) => item.mod_name).map((item) => ({
    name: item.mod_name, strength: item.strength, kind: item.kind, label: item.label || "",
    card_id: item.card_id, display_name: item.name, category: item.category,
    ...(item.pack ? { pack: true, parts: [...item.parts], labels: [...(item.labels || [])] } : {}),
  }));
}
