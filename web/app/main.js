// Boot: theme, the four views, loading the model, and wiring the parts together.

import { base64ToBuffer, Mote, parseCheckpoint, Tokenizer } from '../engine/index.js';
import { createAboutView } from './about-view.js';
import { createChatView } from './chat-view.js';
import { createCodeView } from './code-view.js';
import { createPlansView } from './plans.js';
import { $, fetchJson, store } from './dom.js';
import { createExamView } from './exam-view.js';
import { createInspector } from './inspector.js';
import { createLabView } from './lab-view.js';

// ---------- theme: the host may set data-theme; the button overrides it ----------
const root = document.documentElement;
const saved = store.get('theme', null);
if (saved) root.setAttribute('data-theme', saved);
const current = () => root.getAttribute('data-theme') || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
function syncThemeButton() {
  const other = current() === 'dark' ? 'light' : 'dark';
  $('theme-toggle-text').textContent = other === 'dark' ? 'Dark' : 'Light';
  $('theme-toggle').setAttribute('aria-label', `Switch to ${other} theme`);
}
$('theme-toggle').addEventListener('click', () => {
  root.setAttribute('data-theme', current() === 'dark' ? 'light' : 'dark');
  store.set('theme', current());
});
new MutationObserver(syncThemeButton).observe(root, { attributes: true, attributeFilter: ['data-theme'] });
syncThemeButton();

// ---------- views: one per plain #name ----------
const VIEWS = ['chat', 'exam', 'lab', 'code', 'plans', 'about'];
function showView() {
  const name = VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : 'chat';
  for (const view of VIEWS) $(`view-${view}`).hidden = view !== name;
  $('app').setAttribute('data-view', name);
  for (const link of document.querySelectorAll('.nav a')) {
    if (link.getAttribute('href') === `#${name}`) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
}
addEventListener('hashchange', showView);
showView();

// ---------- the model ----------
async function loadModel() {
  const wrapper = await fetchJson('model/mote.json');
  const { config, vocab, params, meta } = parseCheckpoint(base64ToBuffer(wrapper.data));
  return { model: new Mote(config, params), tokenizer: new Tokenizer(vocab), meta, bytes: wrapper.bytes };
}

async function optional(path) {
  try {
    return await fetchJson(path);
  } catch {
    return null;                                       // a missing extra only hides its section
  }
}

async function start() {
  const lab = createLabView();
  createCodeView();
  createPlansView();
  const inspector = createInspector();
  const chat = createChatView({ inspector });
  const exam = createExamView({ tryInChat: (testCase) => chat.prefill(testCase.user, testCase.calc) });

  const [evalset, trainlog, results] = await Promise.all(
    ['data/evalset.json', 'data/trainlog.json', 'data/results.json'].map(optional));

  let loaded;
  try {
    loaded = await loadModel();
  } catch (error) {
    $('load-bar').remove();
    $('load-status').textContent = `The model did not load (${error.message}). Serve this folder over http and reload.`;
    $('load-status').classList.add('load-failed');
    return;
  }
  const { model } = loaded;
  $('bar-params').textContent = model.numParams().toLocaleString('en-US');
  $('bar-layers').textContent = model.config.n_layer;
  $('bar-heads').textContent = model.config.n_head;
  $('bar-vocab').textContent = model.config.vocab_size;
  chat.setModel(loaded);
  exam.setData(loaded, evalset);
  createAboutView(loaded, trainlog, results);
  lab.ready(loaded.tokenizer.tokens);
}

start();
