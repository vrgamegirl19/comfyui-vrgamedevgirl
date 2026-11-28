import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  packCardRefmod, packLibraryEntry, packSummary, partSummary, setCardPart, setScenePart, switchCardToNewPack, syncPackCard,
} from '../web/music_video_builder/refpack_data.mjs';
import { cardFieldsFromRefmod, entriesForScope, usedRefmodNames } from '../web/music_video_builder/refmod_quick_add_data.mjs';
import { filterRefmods, refmodKindLabel } from '../web/music_video_builder/refmods_viewer_data.mjs';
import {
  addBExplainsParts, formFromCards, formFromPack, formProblems, needsEncoding, newForm, newPart, refmodFitsRole, requestFromForm, sourceLabel,
} from '../web/music_video_builder/refpack_studio_data.mjs';

const PACK = {
  name: 'packs/character/Gabriel', stem: 'Gabriel', title: 'Gabriel', pack_type: 'character', members: 6, tokens: 2240,
  description: 'The singer.', features: ['face and body', 'outfits', 'voice'], has_preview: true, size: 500000,
  parts: [
    { id: 'face', role: 'identity', label: 'Face', default: true, kind: 'image', count: 1, tokens: 576, members: [0] },
    { id: 'coat', role: 'outfit', label: 'Coat', default: true, kind: 'image', count: 4, tokens: 1664, members: [1, 2, 3, 4] },
    { id: 'voice', role: 'voice', label: 'Voice', default: false, kind: 'audio', count: 1, tokens: 756, members: [5] },
  ],
};
const entry = packLibraryEntry(PACK);

test('a pack appears in the library beside the RefMods, in the folder of its type', () => {
  assert.deepEqual([entry.kind, entry.folder, entry.type, entry.frames], ['pack', 'identity', 'identity', 6]);
  assert.deepEqual(packLibraryEntry({ ...PACK, pack_type: 'outfit' }).folders, ['clothing_men', 'clothing_women']);
  assert.equal(packLibraryEntry({ ...PACK, pack_type: 'location' }).type, 'background');
  assert.equal(packSummary(entry), '3 parts: face and body, outfits, voice');
  assert.equal(partSummary(PACK.parts[1]), '4 pictures · 1,664 tokens');
  assert.equal(refmodKindLabel(entry), 'RefPack (3 parts)');
  assert.deepEqual(filterRefmods([entry], { query: 'refpack coat' }).map((item) => item.name), [PACK.name]);
});

test('a card keeps the parts, counts the tokens of those switched on, and forgets a choice equal to the defaults', () => {
  const card = { id: 's1', source: 'refmod', refmod: packCardRefmod(entry) };
  assert.deepEqual([card.refmod.kind, card.refmod.type, card.refmod.tokens, card.refmod.strength], ['pack', 'character', 2240, 1]);
  assert.equal(card.refmod.pack.on, undefined);
  setCardPart(card, 'voice', true);
  assert.deepEqual(card.refmod.pack.on, ['face', 'coat', 'voice']);
  assert.equal(card.refmod.tokens, 2996);
  setCardPart(card, 'voice', false);
  assert.equal(card.refmod.pack.on, undefined);
});

test('a scene choice wins over the card and is removed when it matches', () => {
  const card = { id: 's1', source: 'refmod', refmod: packCardRefmod(entry) };
  const scene = {};
  setScenePart(scene, card, 'coat', false);
  assert.deepEqual(scene.scene_pack_parts, { s1: ['face'] });
  setScenePart(scene, card, 'coat', true);
  assert.equal(scene.scene_pack_parts, undefined);
});

test('a pack saved again updates its cards and keeps the parts they still have', () => {
  const card = { id: 's1', source: 'refmod', refmod: packCardRefmod(entry) };
  card.refmod.strength = 0.6;
  setCardPart(card, 'voice', true);
  assert.equal(syncPackCard(card, entry), false);
  const smaller = packLibraryEntry({ ...PACK, members: 2, parts: [PACK.parts[0], { ...PACK.parts[2], members: [1] }] });
  assert.equal(syncPackCard(card, smaller), true);
  assert.deepEqual(card.refmod.pack.on, ['face', 'voice']);
  assert.deepEqual([card.refmod.tokens, card.refmod.strength, card.refmod.frames], [1332, 0.6, 2]);
});

test('quick add makes a ready card from a pack, with backgrounds as locations', () => {
  const fields = cardFieldsFromRefmod(entry);
  assert.deepEqual([fields.name, fields.reference_type, fields.source, fields.refmod.kind], ['Gabriel', 'character', 'refmod', 'pack']);
  const place = packLibraryEntry({ ...PACK, name: 'packs/location/Stoop', title: 'Stoop', pack_type: 'location' });
  assert.deepEqual(entriesForScope([entry, place], 'location').map((item) => item.name), ['packs/location/Stoop']);
  assert.equal(cardFieldsFromRefmod(place).reference_type, undefined);
  assert.ok(usedRefmodNames({ subjects: [{ refmod: fields.refmod }] }).has(PACK.name));
});

test('RefPack Studio asks for what is missing and sends each part with its sources', () => {
  const form = newForm();
  assert.deepEqual(formProblems(form), ['Enter a name.', 'Add something to the part "Face and body".']);
  form.name = ' Hero ';
  form.parts[0].sources.push({ refmod: 'identity/hero' });
  form.parts.push(newPart('outfit', form.parts));
  form.parts.push(newPart('outfit', form.parts));
  form.parts.push(newPart('voice', form.parts));
  assert.deepEqual(form.parts.map((part) => [part.label, part.default]), [
    ['Face and body', true], ['Outfit', true], ['Outfit 2', false], ['Voice', false]]);
  form.parts[1].sources.push({ image: 'C:/temp/a.png', name: 'coat.png' });
  form.parts[2].sources.push({ refmod: 'clothing_men/suit' });
  form.parts[3].sources.push({ audio: 'C:/temp/v.wav', name: 'v.wav', start: 1.5, seconds: 8 });
  assert.deepEqual(formProblems(form), []);
  assert.equal(needsEncoding(form), true);
  const request = requestFromForm(form);
  assert.equal(request.name, 'Hero');
  assert.deepEqual(request.parts[1].sources, [{ image: 'C:/temp/a.png' }]);
  assert.deepEqual(request.parts[3].sources, [{ audio: 'C:/temp/v.wav', start: 1.5, seconds: 8 }]);
  assert.equal('id' in request.parts[0], false);
  assert.equal(sourceLabel(form.parts[3].sources[0]), 'Audio v.wav from 1.5s for 8s');
  assert.deepEqual(formProblems({ ...newForm('location'), name: 'x', parts: [newPart('identity')] }),
    ['A location pack needs a location part.', 'Add something to the part "Face and body".']);
});

test('editing a pack copies its own parts, so nothing is encoded again', () => {
  const form = formFromPack(entry);
  assert.deepEqual([form.name, form.type, form.overwrite], ['Gabriel', 'character', true]);
  assert.deepEqual(form.parts[1].sources, [{ pack: PACK.name, part: 'coat' }]);
  assert.equal(needsEncoding(form), false);
  assert.equal(requestFromForm(form).parts[2].default, false);
});

test('a character card and what it wears become one pack, without changing what scenes send', () => {
  const mod = (name) => ({ name, kind: 'video', tokens: 100 });
  const hero = { id: 's1', name: 'Hero', source: 'refmod', description: 'Tall', refmod: { ...mod('identity/hero'), strength: 0.7 } };
  const cards = [
    hero,
    { id: 'c1', name: 'Suit', reference_type: 'outfit', wears: 's1', source: 'refmod', refmod: mod('clothing_men/suit') },
    { id: 'c2', name: 'Coat', reference_type: 'outfit', wears: 's1', source: 'refmod', refmod: mod('clothing_men/coat') },
    { id: 'o1', name: 'Truck', reference_type: 'vehicle', wears: 's1', source: 'refmod', refmod: mod('vehicle/truck') },
    { id: 'c3', name: 'Other', reference_type: 'outfit', wears: 's2', source: 'refmod', refmod: mod('clothing_men/other') },
    { id: 'c4', name: 'Photo', reference_type: 'outfit', wears: 's1', source: 'image' },
  ];
  const form = formFromCards(hero, cards);
  assert.deepEqual(form.parts.map((part) => [part.role, part.label, part.default, part.sources[0].refmod]), [
    ['identity', 'Face and body', true, 'identity/hero'], ['outfit', 'Suit', false, 'clothing_men/suit'],
    ['outfit', 'Coat', false, 'clothing_men/coat'], ['object', 'Truck', false, 'vehicle/truck']]);
  assert.deepEqual([form.name, form.type, formProblems(form).length], ['Hero', 'character', 0]);
  assert.equal(formFromCards(cards[1], cards), null);
  assert.equal(formFromCards({ ...hero, source: 'image' }, cards), null);
  switchCardToNewPack(hero, entry);
  assert.deepEqual([hero.refmod.name, hero.refmod.strength, hero.refmod.pack.on, hero.refmod.tokens], [PACK.name, 0.7, ['face'], 576]);
});

test('a BExplains file fills the parts of a pack', () => {
  const form = newForm();
  addBExplainsParts(form, { file: 'references/duo.references.safetensors', groups: [
    { index: 0, name: 'Hero', role: 'identity' }, { index: 1, name: 'Dance', role: 'motion' }] });
  assert.equal(form.name, 'duo');
  assert.deepEqual(form.parts.map((part) => [part.role, part.label, part.sources[0].group]), [['identity', 'Hero', 0], ['motion', 'Dance', 1]]);
  assert.deepEqual(requestFromForm(form).parts[1].sources, [{ bexplains: 'references/duo.references.safetensors', group: 1 }]);
  assert.match(sourceLabel(form.parts[0].sources[0]), /^BExplains references\/duo/);
});

test('only fitting RefMods are offered for a part', () => {
  const video = { kind: 'video' };
  const image = { kind: 'image' };
  assert.deepEqual([refmodFitsRole(image, 'identity'), refmodFitsRole(video, 'motion'), refmodFitsRole(image, 'motion'),
    refmodFitsRole(image, 'voice'), refmodFitsRole(entry, 'identity')], [true, true, false, false, false]);
});
