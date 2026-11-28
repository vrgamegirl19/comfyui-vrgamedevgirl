// The RefPack scene cases shared with tests/test_refpack_scene.py.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import {
  assignLabels, attachRefmodLabels, composeRefmodItems, referencePayload, refmodCardFields, totalTokens,
} from "../web/music_video_builder/refmod_labels.mjs";

const cases = JSON.parse(readFileSync(new URL("./refpack_scene_cases.json", import.meta.url), "utf8"));

const labelledFor = (entry) => assignLabels(
  composeRefmodItems(entry.subjects, [], entry.location, entry.subjects, {}, entry.part_choices),
  entry.include_audio, entry.scene_audio,
);

test("shared RefPack scene cases", () => {
  for (const entry of cases) {
    const labelled = labelledFor(entry);
    const actual = labelled.map((item) => ({
      card_id: item.card_id, category: item.category, label: item.label, mod_name: item.mod_name,
      ...(item.labels ? { labels: item.labels } : {}), wears: item.wears,
    }));
    assert.deepEqual(actual, entry.expected, entry.name);
    const items = labelled.filter((item) => item.mod_name);
    assert.equal(totalTokens(items), entry.expected_tokens, entry.name);
    const written = attachRefmodLabels(entry.prompt, items);
    assert.equal(written, entry.expected_prompt, entry.name);
    assert.equal(attachRefmodLabels(written, items), written, `${entry.name}: attaching again changes nothing`);
  }
});

test("the payload names the pack parts and the card fields keep the pack", () => {
  const items = labelledFor(cases[1]);
  const payload = referencePayload(items);
  assert.deepEqual(payload.map((row) => row.parts || null), [["face"], null, ["suit"], ["voice"]]);
  assert.deepEqual(payload[3].labels, ["<Audio 2>"]);
  assert.equal(payload[1].pack, undefined);
  const fields = refmodCardFields(cases[0].subjects[0]);
  assert.equal(fields.refmod.kind, "pack");
  assert.deepEqual(fields.refmod.pack.parts.map((part) => part.id), ["face", "coat", "suit", "voice"]);
  assert.equal(refmodCardFields(cases[1].subjects[1]).refmod.pack, undefined);
});
