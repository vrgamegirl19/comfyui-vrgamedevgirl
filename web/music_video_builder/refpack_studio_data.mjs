// Pure state for RefPack Studio: the form for a new or saved pack, which sources each kind of part may take, what each
// pack type offers, the token estimate, and the request POST /vrgdg/refpack/create expects (see
// minimax/refpack_format.py). Tested with Node.

import { ROLE_GUIDE } from "./reference_prompting.mjs";
import { canvasFor, qualityScale } from "./refmod_trim.mjs";

//   role:  the part every pack of this type needs
//   adds:  the parts offered for it, most useful first
//   name:  the placeholder of the name field
//   notes: instructions people often want the prompt writer to follow, offered as one click each
export const PACK_TYPES = [
  {
    value: "character", label: "Character", role: "identity", hint: "A person: face and body, with outfits, voice and more.",
    adds: ["outfit", "voice", "object", "motion", "style", "identity"], name: "Mara",
    notes: ["Keep the same hairstyle in every shot.", "Keep the outfit on in every shot.", "Keep the face visible; no masks or sunglasses."],
  },
  {
    value: "creature", label: "Creature", role: "identity", hint: "An animal, monster or other creature that acts like a character.",
    adds: ["voice", "motion", "object", "style", "identity"], name: "Grey wolf",
    notes: ["It moves on four legs.", "It never speaks or stands upright.", "Show its full body in at least one shot."],
  },
  {
    value: "location", label: "Location", role: "location", hint: "A place or set that scenes happen in.",
    adds: ["style", "object", "location"], name: "Old station",
    notes: ["Keep the time of day the pictures show.", "Add no crowds or passers-by.", "Keep the same layout between shots."],
  },
  {
    value: "outfit", label: "Outfit", role: "outfit", hint: "Clothes any character can wear.",
    adds: ["object", "outfit"], name: "Red coat",
    notes: ["Keep it buttoned.", "Keep every layer on.", "Show the full outfit in at least one shot."],
  },
  {
    value: "style", label: "Style", role: "style", hint: "A look: colour, light, medium and texture.",
    adds: ["location", "style"], name: "Neon noir",
    notes: ["Use the colours and light only.", "Keep it photographic, not drawn.", "Apply it to the background as well as the people."],
  },
  {
    value: "object", label: "Object", role: "object", hint: "Something a person holds or uses. Name it what it is.",
    adds: ["style", "object"], name: "Brass lantern",
    notes: ["Hold it in one hand.", "Keep it the same size in every shot.", "Show it clearly in a close shot."],
  },
  {
    value: "prop", label: "Prop", role: "object", hint: "Part of the set, such as a lamp or a table. Name it what it is.",
    adds: ["style", "object"], name: "Floor lamp",
    notes: ["Nobody picks it up.", "It stays in the background.", "Keep it switched on."],
  },
  {
    value: "vehicle", label: "Vehicle", role: "object", hint: "A car, bike, boat or other vehicle. Name it what it is.",
    adds: ["style", "object"], name: "Black muscle car",
    notes: ["It stays parked.", "Show the character driving it.", "Keep the paint and wheels unchanged."],
  },
  {
    value: "motion", label: "Motion", role: "motion", hint: "A movement the character performs, taken from a short clip.",
    adds: ["motion"], name: "Limping walk",
    notes: ["Perform it once.", "Perform it facing the camera.", "Match the speed of the clip."],
  },
  {
    value: "voice", label: "Voice", role: "voice", hint: "How somebody sounds, taken from a clean recording.",
    adds: ["voice"], name: "Mara voice",
    notes: ["Speak slowly and quietly.", "Use it only for spoken lines.", "Keep the same accent."],
  },
];

export const PART_ROLES = [
  { value: "identity", label: "Face and body", media: ["image", "video"], color: "#22d3ee", trim: true, hint: "Pictures of the same person or creature from several angles." },
  { value: "outfit", label: "Outfit", media: ["image", "video"], color: "#f472b6", trim: true, hint: "One outfit per part. A scene picks which outfit it uses." },
  { value: "location", label: "Location", media: ["image", "video"], color: "#a3e635", trim: false, hint: "A place. Pictures are kept whole." },
  { value: "style", label: "Style", media: ["image", "video"], color: "#fbbf24", trim: false, hint: "Pictures that show the look. Pictures are kept whole." },
  { value: "object", label: "Object, prop or vehicle", media: ["image", "video"], color: "#fb923c", trim: true, hint: "A thing in the scene, from one or more angles." },
  { value: "motion", label: "Motion", media: ["video"], color: "#818cf8", trim: false, hint: "A short clip whose movement the character performs. Up to 10 seconds are used." },
  { value: "voice", label: "Voice", media: ["audio"], color: "#2dd4bf", trim: false, hint: "A clean recording of the voice, without music. Up to 30 seconds are used." },
];

// The face close-ups a character's pictures start with, like RefMods Studio. They are sent first, in this order.
export const FACE_SLOTS = [
  { key: "front", label: "1. Front", hint: "Close-up of the face, looking at the camera." },
  { key: "left", label: "2. Left", hint: "Close-up of the left side of the face." },
  { key: "right", label: "3. Right", hint: "Close-up of the right side of the face." },
];

// A scene's references warn above this many tokens in total.
export const SCENE_TOKEN_WARNING = 8192;

// A part's description is cut at this length when the pack is saved (minimax/refpack_format.py).
export const PART_DESCRIPTION_LIMIT = 1000;

// The roles whose parts the LLM can describe, and what POST /vrgdg/refmod/describe is asked for.
export const PART_DESCRIBE_AS = { outfit: "clothing" };

const MEDIA_EXTENSIONS = {
  image: /\.(png|jpe?g|webp|bmp)$/i,
  video: /\.(mp4|mov|webm|mkv|avi|gif)$/i,
  audio: /\.(wav|mp3|flac|ogg|m4a|aac|opus)$/i,
};

const roleOf = (role) => PART_ROLES.find((item) => item.value === role) || PART_ROLES[0];
const text = (value) => String(value ?? "").trim();
export const typeInfo = (type) => PACK_TYPES.find((item) => item.value === type) || PACK_TYPES[0];
export const roleInfo = (role) => roleOf(role);
export const mainRoleOf = (type) => PACK_TYPES.find((item) => item.value === type)?.role || "identity";
export const mediaFor = (role) => roleOf(role).media;
export const fileName = (path) => text(path).split(/[\\/]/).pop();
export const isMedia = (source) => Boolean(source && (source.image !== undefined || source.video !== undefined || source.audio !== undefined));
export const mediaKind = (source) => ["image", "video", "audio"].find((key) => source?.[key] !== undefined) || "";

// What a dropped or chosen file is for a part of this role, or "" when the part cannot take it.
export function mediaOfFile(file, role) {
  const name = text(file?.name);
  const kind = Object.keys(MEDIA_EXTENSIONS).find((key) => MEDIA_EXTENSIONS[key].test(name)) || "";
  return mediaFor(role).includes(kind) ? kind : "";
}

export function acceptFor(role) {
  return mediaFor(role).map((media) => `${media}/*`).join(",");
}

export function newPart(role = "identity", parts = [], mainRole = "identity") {
  const same = parts.filter((part) => part.role === role).length;
  const label = roleOf(role).label;
  // Outfits are alternatives, so only the first one is on. A voice is for speaking scenes and a movement for the scenes
  // that perform it, so both start off unless they are what the pack is.
  const optional = role === "voice" || role === "motion";
  const on = !(same && (optional || role === "outfit")) && !(optional && role !== mainRole);
  return {
    id: "", role, label: same ? `${label} ${same + 1}` : label, description: "", default: on, sources: [],
    // A new motion clip is saved as a pose video unless the box is cleared.
    ...(role === "motion" ? { pose: true } : {}),
  };
}

export function newForm(type = "character") {
  const main = mainRoleOf(type);
  return { name: "", type, description: "", prompt_notes: "", quality: "balanced", overwrite: false, parts: [newPart(main, [], main)] };
}

// The parts a form offers as one click, with how often each is there already.
export function offeredParts(form) {
  return typeInfo(form.type).adds.map((role) => ({
    role, label: roleOf(role).label, color: roleOf(role).color, count: form.parts.filter((part) => part.role === role).length,
  }));
}

// Change the type of a new pack. Parts that hold something are kept; empty ones are replaced by the new main part.
export function changeType(form, type) {
  form.type = type;
  const kept = form.parts.filter((part) => part.sources.length);
  const main = mainRoleOf(type);
  form.parts = kept.some((part) => part.role === main) ? kept : [newPart(main, kept, main), ...kept];
  return form;
}

// The face slots of a part: only a character's own face has them.
export function slotsFor(form, part) {
  return form.type === "character" && part.role === "identity" ? FACE_SLOTS : [];
}

// A part's sources in the order they are sent: the face slots first, in slot order, then everything else.
export function orderedSources(part) {
  const rank = (source) => {
    const index = FACE_SLOTS.findIndex((slot) => slot.key === source.slot);
    return index < 0 ? FACE_SLOTS.length : index;
  };
  return part.sources.map((source, position) => ({ source, position }))
    .sort((a, b) => (rank(a.source) - rank(b.source)) || (a.position - b.position))
    .map((entry) => entry.source);
}

// The uploaded pictures of these parts, in the order they are sent. Only these can be shown to the LLM.
export function uploadedPictures(parts) {
  return parts.flatMap((part) => orderedSources(part)
    .filter((source) => source.image && source.status === "ready").map((source) => source.image));
}

// A written description that fits a part: whole sentences when it is too long.
export function fitDescription(value, limit = PART_DESCRIPTION_LIMIT) {
  const full = text(value);
  if (full.length <= limit) return full;
  const cut = full.slice(0, limit);
  const end = cut.lastIndexOf(". ");
  return end > limit / 2 ? cut.slice(0, end + 1) : cut.trim();
}

// The form for editing a saved pack: every part starts as a copy of itself, so nothing is encoded again.
export function formFromPack(entry) {
  return {
    name: text(entry.name).split("/").pop(), type: entry.pack_type, description: text(entry.description),
    prompt_notes: text(entry.prompt_notes), quality: "balanced", overwrite: true,
    parts: (entry.parts || []).map((part) => ({
      id: part.id, role: part.role, label: part.label, description: part.description || "", default: part.default !== false,
      sources: [{ pack: entry.name, part: part.id }], ...(part.role === "motion" ? { pose: true } : {}),
    })),
  };
}

// A pack started from the RefMods a character card already uses: the character's own RefMod, and the clothing and
// objects whose cards say this character wears or uses them. Null when the card is not a character with a single RefMod.
// The new parts of other cards start off: those cards stay mapped to their scenes, so nothing is sent twice.
export function formFromCards(card, cards = []) {
  const type = text(card?.reference_type) || "character";
  const own = (item) => item?.source === "refmod" && text(item.refmod?.name) && !item.refmod.pack;
  if (!own(card) || !["character", "creature"].includes(type)) return null;
  const form = newForm(type);
  form.name = text(card.name) || text(card.refmod.name).split("/").pop();
  form.description = text(card.description);
  form.parts = [{ ...newPart("identity"), description: text(card.description), sources: [{ refmod: card.refmod.name }] }];
  for (const item of cards) {
    const role = { outfit: "outfit", object: "object", prop: "object", vehicle: "object" }[text(item?.reference_type)];
    if (!role || text(item.wears) !== text(card.id) || !own(item)) continue;
    form.parts.push({
      ...newPart(role, form.parts), label: text(item.name) || newPart(role).label, description: text(item.description),
      default: false, sources: [{ refmod: item.refmod.name }],
    });
  }
  return form;
}

// The groups of a BExplains pack or bundle as parts of a form. Parts the form still has empty are replaced.
export function addBExplainsParts(form, file) {
  form.parts = form.parts.filter((part) => part.sources.length);
  for (const group of file?.groups || []) {
    form.parts.push({
      ...newPart(group.role, form.parts, mainRoleOf(form.type)), label: text(group.name) || newPart(group.role).label,
      sources: [{ bexplains: file.file, group: group.index, name: `${file.file} · ${group.name}` }],
    });
  }
  if (!text(form.name)) form.name = fileName(file?.file).replace(/(\.references)?\.safetensors$/i, "");
  return form;
}

// A saved RefMod can go into a part of its own kind. Audio parts take recordings, not library entries.
export function refmodFitsRole(entry, role) {
  if (entry?.kind === "pack" || role === "voice") return false;
  if (role === "motion") return entry?.kind === "video";
  return entry?.kind === "image" || entry?.kind === "video";
}

// The RefMod folders that usually hold each role, so the picker can show the likely ones first.
const ROLE_FOLDERS = {
  identity: ["identity", "creature"], outfit: ["clothing_men", "clothing_women", "clothing"], location: ["background"],
  style: ["style"], object: ["object", "prop", "vehicle"], motion: ["pose_motion"],
};

// The saved RefMods a part can take, the likely ones first, filtered by a search text.
export function pickerEntries(library, role, search = "") {
  const wanted = text(search).toLowerCase();
  const likely = ROLE_FOLDERS[role] || [];
  return (library || [])
    .filter((entry) => refmodFitsRole(entry, role) && (!wanted || `${entry.name} ${entry.description || ""}`.toLowerCase().includes(wanted)))
    .map((entry) => ({ ...entry, likely: likely.includes(entry.folder) }))
    .sort((a, b) => (Number(b.likely) - Number(a.likely)) || a.name.localeCompare(b.name));
}

export function sourceLabel(source) {
  if (source.refmod) return `RefMod ${source.refmod}`;
  if (source.pack) return `Saved part "${source.part}"`;
  if (source.bexplains) return `BExplains ${source.name || source.bexplains}`;
  const kind = mediaKind(source);
  const trim = source.audio !== undefined && (source.start || source.seconds) ? ` from ${source.start || 0}s${source.seconds ? ` for ${source.seconds}s` : ""}` : "";
  return `${kind ? kind[0].toUpperCase() + kind.slice(1) : "File"} ${source.name || fileName(source[kind])}${trim}`;
}

// The tokens of one picture: it gets its own canvas, sized by the quality, as the encoder does.
export function imageTokens(width, height, quality) {
  if (!(width > 0 && height > 0)) return 0;
  const canvas = canvasFor([{ width, height }], qualityScale(quality));
  return (canvas.width / 32) * (canvas.height / 32);
}

// What the pack costs a scene. `sizeOf(source)` gives the kept size { width, height } of a picture (its crop box), or
// null while unknown. Video and audio are only counted once the pack is created, so they are reported as `later`.
export function estimatePack(form, library = [], sizeOf = () => null) {
  const parts = form.parts.map((part) => {
    let tokens = 0;
    let later = 0;
    for (const source of part.sources) {
      if (source.image !== undefined) {
        const size = sizeOf(source);
        if (size) tokens += imageTokens(size.width, size.height, form.quality);
        else later += 1;
      } else if (source.refmod) {
        const entry = library.find((item) => item.name === source.refmod);
        if (entry) tokens += Number(entry.tokens) || 0;
        else later += 1;
      } else if (source.pack) {
        const saved = library.find((item) => item.name === source.pack)?.parts?.find((item) => item.id === source.part);
        if (saved) tokens += Number(saved.tokens) || 0;
        else later += 1;
      } else {
        later += 1;
      }
    }
    return { tokens, later, on: Boolean(part.default) };
  });
  const total = (list) => list.reduce((sum, item) => sum + item.tokens, 0);
  return {
    parts, on: total(parts.filter((item) => item.on)), all: total(parts),
    later: parts.filter((item) => item.on).reduce((sum, item) => sum + item.later, 0),
  };
}

// How scenes will be prompted with this pack: one entry per kind of part it has, in the order the roles are listed.
export function promptingFor(form) {
  const name = text(form.name) || typeInfo(form.type).name;
  return PART_ROLES.filter((role) => form.parts.some((part) => part.role === role.value)).map((role) => {
    const [advice, example] = ROLE_GUIDE[role.value];
    return { role: role.value, label: role.label, color: role.color, advice, example: example.replaceAll("Mara", name) };
  });
}

// Add one of the suggested instructions to the writer notes, once.
export function addNote(form, note) {
  const current = text(form.prompt_notes);
  if (!current.includes(note)) form.prompt_notes = current ? `${current} ${note}` : note;
  return form.prompt_notes;
}

// What is still missing before the pack can be made, in the words the Studio shows. Empty when it is ready.
export function formProblems(form) {
  const problems = [];
  if (!text(form.name)) problems.push("Enter a name.");
  if (!form.parts.length) problems.push("Add at least one part.");
  const main = mainRoleOf(form.type);
  if (form.parts.length && !form.parts.some((part) => part.role === main)) {
    problems.push(`A ${form.type} pack needs a ${roleOf(main).label.toLowerCase()} part.`);
  }
  for (const part of form.parts) {
    const name = part.label || roleOf(part.role).label;
    if (!part.sources.length) problems.push(`Add something to the part "${name}".`);
    else if (part.sources.some((source) => source.status === "uploading")) problems.push(`Wait for the files of "${name}" to upload.`);
    else if (part.sources.some((source) => source.status === "failed")) problems.push(`Remove the file of "${name}" that failed to upload.`);
  }
  return problems;
}

// True when creating the pack encodes new media, which needs the GPU.
export function needsEncoding(form) {
  return form.parts.some((part) => part.sources.some(isMedia));
}

// One source as the server reads it: only the fields it knows. `cropOf(source, part)` gives a picture's crop box.
function requestSource(source, part, cropOf) {
  if (source.refmod) return { refmod: source.refmod };
  if (source.pack) return { pack: source.pack, part: source.part };
  if (source.bexplains) return { bexplains: source.bexplains, group: source.group };
  const kind = mediaKind(source);
  const result = { [kind]: source[kind] };
  if (kind === "video" && part.role === "motion" && part.pose) result.pose = true;
  if (kind === "image") {
    const crop = cropOf(source, part);
    if (crop) result.crop = crop;
  }
  if (kind === "audio") {
    for (const key of ["start", "seconds"]) if (source[key] !== undefined && source[key] !== "") result[key] = Number(source[key]);
  }
  return result;
}

export function requestFromForm(form, cropOf = (source) => source.crop || null) {
  return {
    name: text(form.name), type: form.type, description: text(form.description), prompt_notes: text(form.prompt_notes),
    quality: form.quality, overwrite: Boolean(form.overwrite),
    parts: form.parts.map((part) => ({
      ...(part.id ? { id: part.id } : {}), role: part.role, label: text(part.label), description: text(part.description),
      default: Boolean(part.default),
      sources: orderedSources(part).map((source) => requestSource(source, part, cropOf)),
    })),
  };
}
