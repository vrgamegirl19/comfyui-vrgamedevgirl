import assert from 'node:assert/strict';
import { register } from 'node:module';
import { test } from 'node:test';

// startup_node_check.mjs imports controls.mjs, which imports ComfyUI's scripts/app.js (browser only). The loader stubs it.
register('./stub_comfy_loader.mjs', import.meta.url);

class FakeElement {
  constructor(tagName) {
    this.tagName = tagName;
    this.children = [];
    this.style = { cssText: '' };
    this.listeners = {};
    this.textContent = '';
    this.disabled = false;
    this.checked = false;
    this.parent = null;
  }
  append(...nodes) {
    for (const node of nodes) node.parent = this;
    this.children.push(...nodes);
  }
  appendChild(node) { this.append(node); }
  replaceChildren(...nodes) {
    this.children = [];
    this.append(...nodes);
  }
  setAttribute() {}
  addEventListener(type, listener) { (this.listeners[type] ||= []).push(listener); }
  remove() {
    if (this.parent) this.parent.children = this.parent.children.filter((node) => node !== this);
    this.parent = null;
  }
}
globalThis.document = { createElement: (tag) => new FakeElement(tag), body: new FakeElement('body') };
globalThis.window = { localStorage: { getItem: () => null, setItem: () => {} }, dispatchEvent: () => true };

// Every import of scripts/api.js gets the same stub, so this is the object the module calls.
const { api } = await import('../web/scripts/api.js');
const { checkCustomNodes, showMissingNodesDialog, NODE_INSTALL_URL, NODE_STATUS_URL, SKIPPED_NODES_KEY } = await import('../web/music_video_builder/startup_node_check.mjs');

const all = (node) => [node, ...node.children.flatMap(all)];
const texts = (node) => all(node).map((item) => item.textContent).filter(Boolean);
const find = (node, label) => all(node).find((item) => item.tagName === 'button' && item.textContent === label);
const checkbox = (node) => all(node).find((item) => item.type === 'checkbox');
const reply = (data, ok = true) => ({ ok, status: ok ? 200 : 400, json: async () => data });

function memory(initial = {}) {
  const values = new Map(Object.entries(initial));
  return { getItem: (key) => values.get(key) ?? null, setItem: (key, value) => values.set(key, value), values };
}

const status = (nodes, extra = {}) => ({ ok: true, custom_nodes_dir: 'C:/ComfyUI/custom_nodes', manager_available: true, nodes, ...extra });

test('it waits while ComfyUI cannot say what is installed, then offers only the packs that are missing', async () => {
  const answers = [
    () => { throw new TypeError('Failed to fetch'); },
    () => reply(status([{ id: 'gguf', installed: false }], { custom_nodes_dir: '' })),
    () => reply(status([{ id: 'kjnodes', installed: true }, { id: 'minimax_h3_mod', installed: false }, { id: 'ltxvideo', installed: false }, { id: 'nvidia_vfx', installed: false, source: 'pip' }])),
  ];
  const routes = [];
  api.fetchApi = async (route) => {
    routes.push(route);
    return answers.shift()();
  };
  let waits = 0;
  const shown = [];
  const ids = await checkCustomNodes({ storage: memory({ [SKIPPED_NODES_KEY]: '["ltxvideo"]' }), wait: async () => { waits += 1; }, show: (found) => shown.push(found) });
  assert.deepEqual(ids, ['minimax_h3_mod']);
  assert.deepEqual(shown, [['minimax_h3_mod']]);
  assert.equal(waits, 2);
  assert.deepEqual(routes, [NODE_STATUS_URL, NODE_STATUS_URL, NODE_STATUS_URL]);
});

test('nothing is shown when every pack is there, and a closed Builder stops asking', async () => {
  api.fetchApi = async () => reply(status([{ id: 'kjnodes', installed: true }]));
  const shown = [];
  assert.deepEqual(await checkCustomNodes({ storage: memory(), show: (found) => shown.push(found) }), []);
  assert.equal(await checkCustomNodes({ isOpen: () => false, show: (found) => shown.push(found) }), null);
  assert.deepEqual(shown, []);
});

test('Not now closes the window, and remembers the packs only when asked not to ask again', () => {
  const storage = memory();
  const first = showMissingNodesDialog(['gguf'], status([]), { storage });
  find(first, 'Not now').onclick();
  assert.equal(storage.values.size, 0);
  assert.equal(document.body.children.length, 0);

  const second = showMissingNodesDialog(['gguf', 'ltxvideo'], status([]), { storage });
  checkbox(second).checked = true;
  find(second, 'Not now').onclick();
  assert.deepEqual(JSON.parse(storage.values.get(SKIPPED_NODES_KEY)), ['gguf', 'ltxvideo']);
});

test('without ComfyUI-Manager the window says why and cannot install', () => {
  const dialog = showMissingNodesDialog(['gguf'], status([], { manager_available: false, manager_note: 'ComfyUI-Manager is not here.' }), { storage: memory() });
  assert.equal(find(dialog, 'Install Missing Nodes').disabled, true);
  assert.ok(texts(dialog).includes('ComfyUI-Manager is not here.'));
  find(dialog, 'Not now').onclick();
});

test('each pack is installed on its own, a failure does not stop the others, and a restart is offered', async () => {
  const sent = [];
  api.fetchApi = async (route, options = {}) => {
    if (route === NODE_INSTALL_URL) {
      const [id] = JSON.parse(options.body).ids;
      sent.push(id);
      return id === 'gguf' ? reply({ ok: false, error: 'cm_cli failed for gguf' }, false) : reply({ ok: true, results: [] });
    }
    return reply({ queue_running: [], queue_pending: [] });
  };
  let restarted = 0;
  const dialog = showMissingNodesDialog(['ltxvideo', 'gguf', 'kjnodes'], status([]), { storage: memory(), confirm: async () => true, restart: async () => { restarted += 1; } });
  await find(dialog, 'Install Missing Nodes').onclick();
  assert.deepEqual(sent, ['kjnodes', 'gguf', 'ltxvideo'], 'in the order of the Custom Nodes list');
  const message = texts(dialog).find((text) => text.startsWith('Installed 2 of 3.'));
  assert.match(message, /ComfyUI-GGUF could not be installed:\ncm_cli failed for gguf/);
  assert.ok(find(dialog, 'Try Again'));

  await find(dialog, 'Restart ComfyUI').onclick();
  assert.equal(restarted, 1);
  assert.equal(find(dialog, 'Restart ComfyUI'), undefined);

  sent.length = 0;
  await find(dialog, 'Try Again').onclick();
  assert.deepEqual(sent, ['gguf'], 'only what failed is tried again');
  find(dialog, 'Close').onclick();
  assert.equal(document.body.children.length, 0);
});

test('a window hidden during the install comes back with the result', async () => {
  let finish;
  api.fetchApi = () => new Promise((resolve) => { finish = () => resolve(reply({ ok: true, results: [] })); });
  document.body.replaceChildren();
  const dialog = showMissingNodesDialog(['gguf'], status([]), { storage: memory() });
  const done = find(dialog, 'Install Missing Nodes').onclick();
  find(dialog, 'Hide').onclick();
  assert.equal(document.body.children.includes(dialog), false);
  finish();
  await done;
  assert.equal(document.body.children.includes(dialog), true);
  assert.ok(find(dialog, 'Restart ComfyUI'));
});
