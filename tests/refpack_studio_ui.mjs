// RefPack Studio driven through a small fake DOM: add parts, drop files, pick saved RefMods and create the pack.
import assert from 'node:assert/strict';
import { register } from 'node:module';
import { test } from 'node:test';

register('./stub_comfy_loader.mjs', import.meta.url);

class FakeStyle {
  constructor() { this.cssText = ''; }
}
class FakeElement {
  constructor(tagName) {
    this.tagName = tagName;
    this.children = [];
    this.parent = null;
    this.style = new FakeStyle();
    this.dataset = {};
    this.attributes = {};
    this.listeners = {};
    this.disabled = false;
    this.checked = false;
    this.text = '';
    this._value = '';
  }
  get textContent() { return this.text + this.children.map((child) => child.textContent ?? '').join(''); }
  set textContent(next) { this.text = String(next); this.children = []; }
  get isConnected() { return this === document.body || Boolean(this.parent?.isConnected); }
  append(...nodes) { for (const node of nodes) { if (node && typeof node === 'object') node.parent = this; this.children.push(node); } }
  appendChild(node) { this.append(node); return node; }
  replaceChildren(...nodes) { for (const child of this.children) child.parent = null; this.children = []; this.text = ''; this.append(...nodes); }
  remove() { if (this.parent) this.parent.children = this.parent.children.filter((child) => child !== this); this.parent = null; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  addEventListener(type, listener) { (this.listeners[type] ||= []).push(listener); }
  removeEventListener(type, listener) { this.listeners[type] = (this.listeners[type] || []).filter((item) => item !== listener); }
  emit(type, event = {}) {
    const payload = { type, target: this, preventDefault() {}, stopPropagation() {}, ...event };
    for (const listener of this.listeners[type] || []) listener(payload);
    this[`on${type}`]?.(payload);
  }
  click() { if (this.disabled) return; this.emit('click'); }
  focus() { document.activeElement = this; }
  setSelectionRange(start, end) { this.selectionStart = start; this.selectionEnd = end; }
  getBoundingClientRect() { return { width: 100, height: 100 }; }
  getContext() { return { drawImage() {}, getImageData: (x, y, w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }) }; }
  get value() { return this._value; }
  set value(next) { this._value = String(next ?? ''); }
}
const body = new FakeElement('body');
const walk = (node, found = []) => {
  if (node instanceof FakeElement) { found.push(node); for (const child of node.children) walk(child, found); }
  return found;
};
globalThis.document = {
  body, head: new FakeElement('head'),
  createElement: (tag) => new FakeElement(tag),
  createTextNode: (text) => ({ textContent: String(text) }),
  getElementById: (id) => walk(body).find((node) => node.id === id) || null,
  addEventListener() {}, removeEventListener() {},
};
globalThis.window = { dispatchEvent() {}, addEventListener() {} };
globalThis.CustomEvent = class { constructor(type, init) { this.type = type; this.detail = init?.detail; } };
globalThis.Image = class {
  set src(value) { this.naturalWidth = 800; this.naturalHeight = 1200; queueMicrotask(() => this.onload?.()); }
};
let urls = 0;
URL.createObjectURL = () => `blob:test-${++urls}`;
URL.revokeObjectURL = () => {};
globalThis.FormData = class { constructor() { this.items = []; } append(...item) { this.items.push(item); } };
globalThis.XMLHttpRequest = class {
  constructor() { this.upload = {}; }
  open() {}
  setRequestHeader() {}
  send(data) {
    const name = data.items[0][2];
    queueMicrotask(() => { this.status = 200; this.responseText = JSON.stringify({ ok: true, path: `C:/temp/${name}` }); this.onload(); });
  }
};

const { api } = await import('../../../scripts/api.js');
const LIBRARY = {
  ok: true,
  refmods: [{ name: 'identity/mara', folder: 'identity', kind: 'video', tokens: 1200, has_preview: true, description: '' },
    { name: 'clothing_women/coat', folder: 'clothing_women', kind: 'image', tokens: 300, has_preview: false, description: 'red coat' }],
  refpacks: [],
};
const sent = [];
const asked = [];
let answer = { ok: true, description: 'A mustard corduroy jacket over a cream sweater.' };
Object.assign(api, {
  apiURL: (path) => path,
  fetchApi: async (url, options = {}) => {
    if (url === '/vrgdg/refmod/describe') {
      asked.push(JSON.parse(options.body));
      return { ok: answer.ok, status: answer.ok ? 200 : 400, json: async () => answer };
    }
    if (url.startsWith('/vrgdg/refmod/library')) return { ok: true, status: 200, json: async () => LIBRARY };
    if (url === '/vrgdg/refpack/bexplains') return { ok: true, status: 200, json: async () => ({ ok: true, files: [] }) };
    if (url === '/vrgdg/refpack/create') {
      sent.push(JSON.parse(options.body));
      return { ok: true, status: 200, json: async () => ({ ok: true, refpack: { name: 'packs/character/Mara' } }) };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true }) };
  },
});

const { openRefPackStudio } = await import('../web/music_video_builder/refpack_studio.mjs');
const settle = async () => { for (let i = 0; i < 8; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const studio = () => document.getElementById('vrgdg-refpack-studio');
const all = (root = studio()) => walk(root);
const buttons = (label, root) => all(root).filter((node) => node.tagName === 'button' && node.textContent === label);
const button = (label, root) => {
  const [found] = buttons(label, root);
  assert.ok(found, `button "${label}"`);
  return found;
};
const type = (input, value) => { input.value = value; input.emit('input'); };
const field = (placeholderStart) => all().find((node) => String(node.placeholder || '').startsWith(placeholderStart));
const file = (name) => ({ name, type: '' });
const drop = (zone, files) => zone.emit('drop', { dataTransfer: { types: ['Files'], files } });
// The drop area whose heading starts with this text.
const zone = (heading) => all().find((node) => node.listeners.drop && node.children[0]?.textContent?.startsWith(heading));

test('a new character pack is built from dropped pictures, a saved RefMod and a voice', async () => {
  openRefPackStudio();
  await settle();
  const create = button('Create RefPack');
  assert.equal(create.disabled, true);
  assert.match(studio().textContent, /Enter a name\./);
  assert.match(studio().textContent, /How scenes are prompted/);
  assert.match(studio().textContent, /Who the character is\./);
  assert.doesNotMatch(studio().textContent, /It is not the soundtrack/);

  type(field('Mara'), 'Mara');
  assert.match(studio().textContent, /models\/refmods\/packs\/character\/Mara\.safetensors/);
  // A face slot takes one picture; the extras take several and skip files the part cannot hold.
  drop(zone('1. Front'), [file('front.png')]);
  drop(zone('More pictures'), [file('body.jpg'), file('song.mp3')]);
  await settle();
  button('+ Voice').click();
  button('+ Outfit').click();
  assert.match(studio().textContent, /It is not the soundtrack/);
  assert.match(studio().textContent, /<Picture 1> \(Mara\) has the voice heard in <Audio 2>\./);
  assert.equal(create.disabled, true, 'the new parts are empty');
  drop(zone('Drop a recording here'), [file('voice.wav')]);
  await settle();

  buttons('Saved RefMods...').at(-1).click();
  const picker = document.getElementById('vrgdg-refpack-picker');
  const card = all(picker).find((node) => node.tagName === 'button' && node.textContent.includes('coat'));
  card.click();
  button('Add', document.getElementById('vrgdg-refpack-picker')).click();
  assert.equal(document.getElementById('vrgdg-refpack-picker'), null);
  await settle();

  assert.match(studio().textContent, /Parts that are on when the pack is added: [\d,]+ tokens/);
  button('+ Keep the outfit on in every shot.').click();
  assert.equal(create.disabled, false, studio().textContent);
  create.click();
  await settle();
  assert.equal(sent.length, 1);
  const request = sent[0];
  assert.deepEqual([request.name, request.type, request.prompt_notes], ['Mara', 'character', 'Keep the outfit on in every shot.']);
  assert.deepEqual(request.parts.map((part) => [part.role, part.default]), [['identity', true], ['voice', false], ['outfit', true]]);
  const [face, voice, outfit] = request.parts;
  assert.deepEqual(face.sources.map((source) => source.image), ['C:/temp/front.png', 'C:/temp/body.jpg']);
  assert.deepEqual(face.sources[0].crop, [0, 0, 800, 1200]);
  assert.deepEqual(Object.keys(face.sources[0]).sort(), ['crop', 'image']);
  assert.deepEqual(voice.sources, [{ audio: 'C:/temp/voice.wav' }]);
  assert.deepEqual(outfit.sources, [{ refmod: 'clothing_women/coat' }]);
  assert.equal(studio(), null, 'the Studio closes once the pack is saved');
});

test('changing the type changes the main part, the offered parts and the prompting rules', async () => {
  openRefPackStudio();
  await settle();
  const select = all().find((node) => node.tagName === 'select');
  select.value = 'style';
  select.emit('change');
  assert.match(studio().textContent, /A look only: colours, light, medium and texture/);
  assert.doesNotMatch(studio().textContent, /Who the character is\./);
  assert.equal(buttons('+ Voice').length, 0);
  assert.equal(buttons('+ Location').length, 1);
  assert.equal(zone('1. Front'), undefined);
  button('Close').click();
  assert.equal(studio(), null);
});

test('typing in a part keeps its place when an upload finishes', async () => {
  openRefPackStudio();
  await settle();
  const label = () => all().find((node) => node.attributes['aria-label'] === 'Part name');
  drop(zone('More pictures'), [file('body.jpg')]);
  const before = label();
  before.focus();
  before.setSelectionRange(2, 2);
  await settle();
  const after = label();
  assert.notEqual(after, before, 'the card was rebuilt');
  assert.equal(document.activeElement, after);
  assert.equal(after.selectionStart, 2);
  button('Close').click();
});

test('an outfit part is described by the LLM from its own pictures', async () => {
  sent.length = 0;
  openRefPackStudio({ runnerPayload: () => ({ text_runner: 'lm_studio' }) });
  await settle();
  type(field('Mara'), 'Mara');
  drop(zone('1. Front'), [file('front.png')]);
  await settle();
  assert.equal(buttons('Describe with LLM').length, 0, 'only outfit parts have the button');
  button('Describe from pictures').click();
  await settle();
  assert.equal(asked.at(-1).concept_type, 'face_and_hair', 'a character is described without its clothes');
  button('+ Outfit').click();
  assert.equal(button('Describe with LLM').disabled, true, 'the outfit has no pictures yet');
  drop(all().filter((node) => node.listeners.drop && node.children[0]?.textContent?.startsWith('Drop pictures')).at(-1), [file('coat.png')]);
  await settle();

  button('Describe with LLM').click();
  assert.equal(button('Describing...').disabled, true);
  assert.equal(button('Create RefPack').disabled, true, 'the pack waits for the description');
  await settle();
  assert.deepEqual(asked.at(-1), {
    paths: ['C:/temp/coat.png'], concept_type: 'clothing', name_hint: '', llm: { text_runner: 'lm_studio' },
  });
  const descriptions = () => all().filter((node) => node.attributes['aria-label'] === 'Part description');
  assert.equal(descriptions().at(-1).value, 'A mustard corduroy jacket over a cream sweater.');

  answer = { ok: false, error: 'No model is loaded in LM Studio.' };
  button('Describe with LLM').click();
  await settle();
  assert.match(studio().textContent, /Could not describe "Outfit": No model is loaded in LM Studio\./);
  assert.equal(descriptions().at(-1).value, 'A mustard corduroy jacket over a cream sweater.', 'a failure keeps the text');

  // A long answer is cut at a sentence, so saving does not cut it in the middle.
  answer = { ok: true, description: `${'A long coat. '.repeat(100)}` };
  button('Describe with LLM').click();
  await settle();
  const long = descriptions().at(-1).value;
  assert.ok(long.length <= 1000 && long.endsWith('A long coat.'), long.slice(-30));
  button('Create RefPack').click();
  await settle();
  assert.equal(sent[0].parts[1].description, long);
});

test('a motion clip is saved as a pose unless the box is cleared', async () => {
  sent.length = 0;
  const build = async (clear) => {
    openRefPackStudio();
    await settle();
    type(field('Mara'), 'Mara');
    drop(zone('1. Front'), [file('front.png')]);
    button('+ Motion').click();
    const zones = all().filter((node) => node.listeners.drop && node.children[0]?.textContent?.startsWith('Drop a video'));
    drop(zones.at(-1), [file('dance.mp4')]);
    await settle();
    const box = all().find((node) => node.tagName === 'label' && node.textContent.startsWith('Convert new videos to a pose'));
    const input = walk(box).find((node) => node.tagName === 'input');
    assert.equal(input.checked, true);
    if (clear) {
      input.checked = false;
      input.emit('change');
    }
    button('Create RefPack').click();
    await settle();
    return sent.at(-1).parts[1].sources;
  };
  assert.deepEqual(await build(false), [{ video: 'C:/temp/dance.mp4', pose: true }]);
  assert.deepEqual(await build(true), [{ video: 'C:/temp/dance.mp4' }]);
});

test('editing a pack keeps its saved parts and cannot rename it', async () => {
  sent.length = 0;
  openRefPackStudio({
    editPack: {
      name: 'packs/character/Mara', title: 'Mara', pack_type: 'character', description: 'd', prompt_notes: 'n',
      parts: [{ id: 'face', role: 'identity', label: 'Face', default: true }],
    },
  });
  await settle();
  assert.equal(field('Mara').disabled, true);
  assert.match(studio().textContent, /Kept as saved/);
  button('Save RefPack').click();
  await settle();
  assert.deepEqual(sent[0].parts[0].sources, [{ pack: 'packs/character/Mara', part: 'face' }]);
  assert.equal(sent[0].overwrite, true);
});
