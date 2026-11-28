// The writer rule cases shared with tests/test_reference_prompting.py.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { packBlock, ROLE_GUIDE, wardrobeBlock } from "../web/music_video_builder/reference_prompting.mjs";

const cases = JSON.parse(readFileSync(new URL("./reference_prompting_cases.json", import.meta.url), "utf8"));
const python = readFileSync(new URL("../minimax/reference_prompting.py", import.meta.url), "utf8");

// The Builder builds the same two blocks from its labelled scene items.
function writerBlocks(items, sceneAudio) {
  const tagged = items.map((item, index) => [`<Subject ${index + 1}>`, item]);
  const cast = tagged.filter(([, item]) => item.category === "character" || item.category === "extra")
    .map(([label, item]) => ({ label, card_id: item.card_id }));
  const things = tagged.filter(([, item]) => item.category === "clothing" || item.category === "object")
    .map(([label, item]) => ({ label, name: item.name, kind: item.category, reference_type: item.reference_type, wears: item.wears }));
  return [wardrobeBlock(things, cast), packBlock(items, sceneAudio)].filter(Boolean);
}

test("shared writer rule cases", () => {
  for (const entry of cases) assert.deepEqual(writerBlocks(entry.items, entry.scene_audio), entry.expected, entry.name);
});

test("both languages describe every part role the same way", () => {
  assert.deepEqual(Object.keys(ROLE_GUIDE), ["identity", "outfit", "location", "style", "object", "motion", "voice"]);
  // The Python source joins long strings across lines, so the quotes and line breaks are removed before comparing.
  const joined = python.replace(/"\s*\n\s*"/g, "").replace(/\\"/g, '"');
  for (const [role, [advice, example]] of Object.entries(ROLE_GUIDE)) {
    assert.ok(joined.includes(advice), `advice for ${role}`);
    assert.ok(joined.includes(example), `example for ${role}`);
  }
});
