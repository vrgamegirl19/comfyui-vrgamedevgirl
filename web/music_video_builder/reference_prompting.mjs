// What the prompt writer is told about each kind of reference in a scene. Pure, tested with Node.
// Twin of minimax/reference_prompting.py: both are checked against tests/reference_prompting_cases.json.
//
// A writer names people and things by <Subject n>, the n-th reference of the scene; the Builder swaps each for the
// reference's own label afterwards. A pack's movement and voice are not subjects, so the writer is given their real
// <Video n> and <Audio n> labels.

// What each part of a pack is for and how a prompt uses it: [advice, example]. Shown to people, agents and writers.
export const ROLE_GUIDE = {
  identity: [
    "Who the character is. Name them with their label and give them their own actions. The pictures supply face, "
      + "hair and body only: the scene decides pose, framing and background.",
    "<Picture 1> (Mara) walks toward the camera and looks up.",
  ],
  outfit: [
    "Clothes, never a person. Write the character wearing it in every shot they appear in, or with several outfits "
      + "on, one at a time, changing where the scene says. It has no face, action or place of its own.",
    "<Picture 1> (Mara), wearing <Picture 2> (Mara's Red coat), crosses the street.",
  ],
  location: [
    "The setting. Place the action inside it. The scene decides the camera and framing, and it is never a person.",
    "<Picture 1> (Mara) waits under the lamps of <Picture 2> (Old station).",
  ],
  style: [
    "A look only: colours, light, medium and texture for the whole scene. It adds no people, objects or places.",
    "The whole shot is rendered in the style of <Picture 2> (Neon noir).",
  ],
  object: [
    "A thing in the scene. Say who holds, uses or stands beside it. It never acts on its own.",
    "<Picture 1> (Mara) lifts <Picture 2> (Mara's Lantern) to see ahead.",
  ],
  motion: [
    "Movement only. Say once who performs it. Describe that person from their own pictures, never from the video.",
    "<Picture 1> (Mara) performs the movement shown in <Video 1>.",
  ],
  voice: [
    "How the character sounds. Say once whose voice it is. It is not the soundtrack: never ask for its words or "
      + "music to be played.",
    "<Picture 1> (Mara) has the voice heard in <Audio 2>.",
  ],
};

export const WARDROBE_HEADER = "WARDROBE, OBJECTS AND PROPS — MANDATORY: These labels are things, not people. Never give one a face, a pose, an "
  + "action, dialogue or a will of its own, and never list one among the people in a shot. The name in parentheses "
  + "says what each thing is: use it as exactly that kind of thing, the way it is normally worn, held, used or placed.";
export const PACK_HEADER = "REFPACK REFERENCES — MANDATORY: Use each of these only for what it is. For a person or a thing write its "
  + "<Subject n> label. For movement and voice write the <Video n> or <Audio n> label shown.";
const SUBJECT_LABELS_NOTE = "Never write <Picture n> or <Video n> for a person or a thing: the Builder puts each reference's own label in.";

const text = (value) => String(value ?? "").trim();

// The labels a RefMod scene's writer may use.
export function subjectLabelsLine(labels) {
  return `Available reference labels: ${labels.join(", ")}. ${SUBJECT_LABELS_NOTE} Do not define labels in the shot text.`;
}

// How clothing, objects, props and vehicles appear. Empty when the scene has none.
//   things: [{ label, name, kind: "clothing"|"object", reference_type, wears }]
//   cast:   [{ label, card_id }] of the people and creatures, first one first
export function wardrobeBlock(things, cast) {
  if (!things?.length) return "";
  const main = cast?.[0]?.label || "the main character";
  const named = (thing) => `${thing.label} (${text(thing.name) || "reference"})`;
  const wearerOf = (thing) => (cast || []).find((person) => text(thing.wears) && person.card_id === thing.wears)?.label || main;
  const outfits = new Map();
  for (const thing of things) {
    if (thing.kind === "clothing") outfits.set(wearerOf(thing), [...(outfits.get(wearerOf(thing)) || []), named(thing)]);
  }
  const lines = [WARDROBE_HEADER];
  for (const thing of things) {
    const name = text(thing.name);
    const label = named(thing);
    const wearer = wearerOf(thing);
    if (thing.kind === "clothing") {
      const worn = outfits.get(wearer);
      if (worn.length === 1) {
        lines.push(`- ${label} is clothing worn by ${wearer}: write ${wearer} wearing it in every shot where ${wearer} appears.`);
      } else if (label === worn[0]) {
        // Several outfits of one person are one rule, in the place of the first.
        lines.push(`- ${worn.slice(0, -1).join(", ")} and ${worn[worn.length - 1]} are different outfits of ${wearer}, worn one at a time and never together: write ${wearer} in ${worn[0]} at the start and change only where the scene directions say, in the order they give. Every shot where ${wearer} appears says which one outfit ${wearer} wears and names its main garments and colours from its details or picture, which overrides any rule against describing clothing. Where the outfit changes, write that it changes instantly to the new outfit, name the new garments and colours, and say that they completely replace the earlier ones, naming those too. Word this positively, because a sentence with "no" or "not" is removed.`);
      }
    } else if (thing.reference_type === "vehicle") {
      lines.push(`- ${label} is a vehicle (${name || "item"}): show ${main} driving it, or standing in front of or beside it.`);
    } else if (thing.reference_type === "prop") {
      lines.push(`- ${label} is a prop (${name || "item"}) that is part of the set: place it where it naturally belongs in the scene and stage the action around it. Nobody needs to hold it, and it stays where it is unless a person moves it.`);
    } else {
      lines.push(`- ${label} is an object (${name || "item"}) used by ${wearer}: show ${wearer} holding and using it the way it is normally used, in the shots where ${wearer} appears.`);
    }
  }
  return lines.join("\n");
}

// The rules for a scene's RefPack parts and any style reference, plus each pack author's notes. items: the scene's
// labelled references in render order, movement and voice last. sceneAudio says the render already has a soundtrack as
// <Audio 1>. Empty when there is nothing to say.
export function packBlock(items, sceneAudio) {
  const tags = new Map((items || []).map((item, index) => [item, `<Subject ${index + 1}>`]));
  const people = (items || []).filter((item) => item.category === "character" || item.category === "extra");
  const ownerOf = (item) => {
    const owner = people.find((person) => text(item.wears) && person.card_id === item.wears)
      || people.find((person) => person.category === "character");
    return owner ? tags.get(owner) : "the performer";
  };
  const lines = [];
  for (const item of items || []) {
    if (!item.label) continue;
    const { category } = item;
    const packed = Boolean(item.pack);
    const named = `${tags.get(item)} (${item.name})`;
    if (category === "style") {
      lines.push(`- ${named} is a look only: colours, light, medium and texture for the whole scene. Say once that the shot is rendered in the style of ${tags.get(item)}. Never put people, objects or places from it into the scene, and never list it among the people.`);
    } else if (category === "background" && packed) {
      lines.push(`- ${named} is the setting: place the action inside it. Choose the camera and framing from the scene directions, not from the reference. It is not a person.`);
    } else if (category === "motion" && item.pose) {
      const mover = ownerOf(item);
      lines.push(`- ${item.label} is the choreography and alone decides how ${mover}'s body moves, overriding the action, motion energy and acting rules for the body: write once, as the whole action, that ${mover} performs exactly the movement of ${item.label} from the first frame to the last. Add nothing about what ${mover}'s head, shoulders, torso, arms, hips, legs, feet or weight do, or how fast or strong it is. Acting covers brows, eyes and mouth only. Unless the scene directions ask for a camera move, open with a still full-body wide shot that holds ${mover} from head to feet, overriding the camera movement rules. Word every sentence positively, because a sentence with "no" or "not" is removed. Never mention a stick figure, a pose video, lines or a black background, and add no spoken or sung lines of your own.`);
    } else if (category === "motion") {
      const mover = ownerOf(item);
      lines.push(`- ${item.label} is movement only: write once that ${mover} performs the movement shown in ${item.label}. Do not describe the person, clothes or place in that video.`);
    } else if (category === "voice") {
      const speaker = ownerOf(item);
      const soundtrack = sceneAudio ? " <Audio 1> stays the only soundtrack." : "";
      lines.push(`- ${item.label} is how ${speaker} sounds: write once that ${speaker} has the voice heard in ${item.label}. Never ask for its words or music to be played.${soundtrack}`);
    }
    // A pose clip is the whole description of its movement: words about it would compete with it.
    if (packed && ["clothing", "object", "background", "style", "motion", "voice"].includes(category) && !item.pose) {
      const detail = text(item.description);
      if (detail) lines.push(`- ${category === "motion" || category === "voice" ? item.label : named} details: ${detail}`);
    }
  }
  const seen = new Set();
  for (const item of items || []) {
    const notes = text(item.pack_notes);
    const owner = text(item.pack_owner);
    const key = `${owner}\n${notes}`;
    if (item.label && notes && !seen.has(key)) {
      seen.add(key);
      lines.push(`- Notes from the author of the ${owner} pack (follow them): ${notes}`);
    }
  }
  return lines.length ? [PACK_HEADER, ...lines].join("\n") : "";
}
