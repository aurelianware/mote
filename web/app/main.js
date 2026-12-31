// Boot: theme, the four views, loading the model, and wiring the parts together.

import { base64ToBuffer, Mote, parseCheckpoint, Tokenizer } from '../engine/index.js';
import { createAboutView } from './about-view.js';
import { createChatView } from './chat-view.js';
import { createCodeView } from './code-view.js';
import { allowed, chosenModel, MODELS } from './models.js';
import { createPlansView } from './plans.js';
import { $, fetchJson, h, store } from './dom.js';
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
async function loadModel(folder) {
  const wrapper = await fetchJson(`${folder}model/mote.json`);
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

/** Everything the page shows about one model: its weights, its exam and its school record. */
async function loadAll({ folder }) {
  const [loaded, evalset, trainlog, results] = await Promise.all([
    loadModel(folder),
    ...['evalset', 'trainlog', 'results'].map((name) => optional(`${folder}data/${name}.json`)),
  ]);
  return { loaded, evalset, trainlog, results };
}

function start() {
  const lab = createLabView();
  createCodeView();
  const inspector = createInspector();
  const chat = createChatView({ inspector });
  const exam = createExamView({ tryInChat: (testCase) => chat.prefill(testCase.user, testCase.calc) });
  const picker = $('model-pick'), note = $('model-note');
  let active = null, loading = false;

  function renderPicker() {
    picker.replaceChildren(...MODELS.map((m) => h('option', { value: m.id, disabled: !allowed(m) },
      allowed(m) ? m.name : `${m.name} (needs ${m.needs})`)));
    picker.value = (active ?? chosenModel()).id;
    picker.disabled = loading;
  }

  function show(entry, { loaded, evalset, trainlog, results }) {
    const { model } = loaded;
    $('bar-params').textContent = model.numParams().toLocaleString('en-US');
    $('bar-layers').textContent = model.config.n_layer;
    $('bar-heads').textContent = model.config.n_head;
    $('bar-vocab').textContent = model.config.vocab_size;
    chat.setModel(loaded);
    exam.setData(loaded, evalset);
    createAboutView(loaded, trainlog, results);
    if (!active) lab.ready(loaded.tokenizer.tokens);
    active = entry;
  }

  /** Load whichever model is chosen now, unless it is already running. */
  async function useChosen() {
    if (loading) return;
    loading = true;
    let failed = '';
    // The plan may change during a download, so look again after each one.
    while (chosenModel() !== active && !failed) {
      const entry = chosenModel();
      renderPicker();
      picker.value = entry.id;
      note.textContent = `Loading ${entry.name}…`;
      chat.pause();
      exam.stop();
      try {
        const files = await loadAll(entry);
        if (entry === chosenModel()) show(entry, files);
      } catch (error) {
        failed = `${entry.name} did not load (${error.message}).`;
      }
    }
    loading = false;
    if (failed && !active) {
      $('load-bar')?.remove();
      if ($('load-status')) {
        $('load-status').textContent = `${failed} Serve this folder over http and reload.`;
        $('load-status').classList.add('load-failed');
      }
    } else if (failed) {
      // Go back to the model that still works, if the plan allows it.
      if (allowed(active)) {
        store.set('model', active.id);
        chat.resume();
      }
    }
    note.textContent = failed;
    renderPicker();
  }

  picker.addEventListener('change', () => {
    if (chat.isBusy()) {
      renderPicker();
      note.textContent = 'Mote is still writing. Try again in a moment.';
      return;
    }
    store.set('model', picker.value);
    useChosen();
  });
  createPlansView({ onChange: () => { renderPicker(); useChosen(); } });
  useChosen();
}

start();
