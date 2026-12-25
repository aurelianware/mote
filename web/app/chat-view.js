// The chat: each reply is a "slide" that shows what Mote thought, which tools it used, what it
// wrote in its notebook, and the answer, one selectable character at a time.

import { Chat, Memory, MEMORY_KEYS, MEMORY_LABELS, normalize } from '../runtime/index.js';
import { $, glyph, h, store } from './dom.js';

const DEFAULT_EXAMPLES = [
  'my name is Sam', 'what is 4827 * 1956?', 'reverse banana', "how many s's in mississippi?", 'tell me a joke',
  'what time is it?',
];
const KEPT_SESSIONS = 6;                               // turns whose attention stays in memory for the inspector
const TOOL_NAMES = { calc: 'Calculator', clock: 'Clock', rand: 'Dice' };
const STOPPED = {
  max_tokens: 'Stopped: the reply grew too long.',
  context: 'Stopped: out of room to read.',
  max_calls: 'Stopped: too many tool calls.',
};

export function createChatView({ inspector }) {
  const input = $('message'), transcript = $('transcript'), calculator = $('calculator'), temperature = $('temperature');
  const turns = [];
  let chat = null, busy = false, examples = DEFAULT_EXAMPLES, pending = null;

  // ---------- settings ----------
  calculator.checked = store.get('calculator', true);
  $('show-thinking').checked = store.get('showThinking', true);
  temperature.value = store.get('temperature', 0.5);
  const showTemperature = () => { $('temperature-value').textContent = Number(temperature.value).toFixed(1); };
  const showThinking = () => transcript.classList.toggle('hide-thinking', !$('show-thinking').checked);
  calculator.addEventListener('change', () => store.set('calculator', calculator.checked));
  $('show-thinking').addEventListener('change', () => { store.set('showThinking', $('show-thinking').checked); showThinking(); });
  temperature.addEventListener('input', () => { showTemperature(); store.set('temperature', Number(temperature.value)); });
  showTemperature();
  showThinking();

  // ---------- notebook ----------
  function savedMemory() {
    try {
      return new Memory(store.get('notebook', []));
    } catch {
      return new Memory();
    }
  }
  const memory = savedMemory();

  function renderNotebook() {
    const count = memory.entries().length;
    $('notebook-count').textContent = `${count} of ${MEMORY_KEYS.length}`;
    $('slots-more').textContent = `${count} of ${MEMORY_KEYS.length} filled`;
    $('slots').replaceChildren(...MEMORY_KEYS.map((key) => {
      const value = memory.get(key);
      return h('li', { class: value === undefined ? 'slot' : 'slot is-filled' },
        h('span', { class: 'slot-k', title: MEMORY_LABELS[key] }, key),
        value !== undefined && h('span', { class: 'slot-v' }, value),
        value !== undefined && h('button', {
          type: 'button', class: 'slot-x', 'aria-label': `Forget ${MEMORY_LABELS[key]}`,
          onclick: () => { if (!busy) { memory.apply(`${key}=`); saveMemory(); } },
        }, '×'));
    }));
  }
  function saveMemory() {
    store.set('notebook', memory.entries());
    renderNotebook();
  }
  renderNotebook();

  // ---------- examples and composer ----------
  let shown = 0;
  function renderChips() {
    const picks = Array.from({ length: Math.min(5, examples.length) }, (_, i) => examples[(shown + i) % examples.length]);
    $('chips').replaceChildren(
      h('span', { class: 'lab' }, 'Try'),
      ...picks.map((text) => h('button', { type: 'button', class: 'chip', onclick: () => ask(text) }, text)),
      examples.length > 5 && h('button', {
        type: 'button', class: 'chip', 'aria-label': 'Show other examples', onclick: () => { shown += 5; renderChips(); },
      }, 'more…'));
  }
  renderChips();

  const showCount = () => { $('message-count').textContent = input.value.length; };
  input.addEventListener('input', showCount);
  $('composer').addEventListener('submit', (event) => {
    event.preventDefault();
    if (!busy && normalize(input.value)) {
      const text = input.value;
      input.value = '';
      showCount();
      ask(text);
    }
  });

  // ---------- one turn ----------
  const atBottom = () => transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight < 60;

  function createTurn(text, usesCalculator) {
    const number = turns.length + 1;
    const body = h('div', { class: 'slide-body' });
    const count = h('span');
    const slide = h('div', { class: 'slide' },
      h('div', { class: 'slide-label' }, h('b', {}, String(number).padStart(2, '0')), count), body);
    const element = h('article', { class: 'turn', 'aria-label': `Turn ${number}` },
      h('div', { class: 'asked' }, h('p', { class: 'said' }, text), !usesCalculator && h('span', { class: 'flag' }, 'calculator off')),
      slide);
    return {
      number, element, slide, body, count, text, usesCalculator, log: [], events: [], byIndex: new Map(), done: null,
      ids: [], session: null,
    };
  }

  /** Builds the slide as tokens arrive. */
  function renderer(turn) {
    let sink = null, answer = null, slip = null;
    const add = (node) => turn.body.append(node);
    const cell = (label, content, extra = '') => h('span', { class: `slip-cell ${extra}` }, h('span', { class: 'slip-k' }, label), content);

    function character(event) {
      const span = h('span', { class: 'ch', 'data-index': event.index }, glyph(event.text).label);
      if (!sink) {
        if (!answer) add((answer = h('p', { class: 'cells answer' })));
        answer.append(span);
      } else {
        sink.append(span);
      }
    }
    function open(name, container) {
      slip = h('div', { class: 'slip' }, h('span', { class: 'slip-name lab' }, name), container);
      answer = null;
      add(slip);
    }

    return (event) => {
      turn.log.push(event);                            // kept so the slide can be redrawn
      if (event.type === 'token') {
        turn.byIndex.set(event.index, turn.events.length);
        turn.events.push(event);
        if (event.span !== 'tag') character(event);
        else if (event.text === '<think>') {
          sink = h('p', { class: 'cells' });
          answer = null;
          add(h('details', { class: 'thinking', open: true }, h('summary', {}, 'Thinking'), sink));
        } else if (event.text === '<call>') {
          sink = h('span', { class: 'slip-v' });
          open('Tool', cell('Mote asked', sink));
        } else if (event.text === '<note>') {
          sink = h('span', { class: 'slip-v' });
          open('Notebook', cell('Mote wrote', sink));
        } else if (event.text.startsWith('</')) {
          sink = null;
        }
      } else if (event.type === 'tool') {
        slip.firstChild.textContent = event.name === 'rand' && event.arg === 'coin' ? 'Coin' : TOOL_NAMES[event.name] ?? 'Tool';
        slip.append(cell('it returned', h('output', { class: 'slip-v' }, event.result), 'is-returned'));
      } else if (event.type === 'note') {
        if (!event.ok) slip.append(cell('', h('span', { class: 'slip-v' }, 'not saved'), 'is-returned'));
        saveMemory();
      }
    };
  }

  function select(turn, index) {
    for (const node of transcript.querySelectorAll('.is-selected')) node.classList.remove('is-selected');
    for (const node of transcript.querySelectorAll('.is-under-lens')) node.classList.remove('is-under-lens');
    turn.slide.classList.add('is-under-lens');
    turn.body.querySelector(`[data-index="${index}"]`)?.classList.add('is-selected');
  }
  inspector.onSelect(select);

  /** The character Mote was least sure of in its answer: the most interesting one to look at. */
  function interesting(turn) {
    const written = turn.events.filter((e) => e.span === 'text');
    const pool = written.length ? written : turn.events;
    return pool.reduce((best, e) => (e.p < best.p ? e : best), pool[0])?.index;
  }

  function finish(turn, done, seconds) {
    turn.done = done;
    turn.count.replaceChildren(String(done.tokens), h('br'), 'tokens');
    if (STOPPED[done.reason]) turn.body.append(h('p', { class: 'stopped' }, STOPPED[done.reason]));
    turn.body.append(h('button', {
      type: 'button', class: 'linkish inspect-turn',
      onclick: () => inspector.show(turn, interesting(turn), { open: true }),
    }, 'Look inside'));
    if (seconds > 0.005) {
      $('bar-speed').hidden = false;
      $('bar-speed').querySelector('b').textContent = Math.round(done.tokens / seconds);
    }
    turns.push(turn);
    if (turns.length > KEPT_SESSIONS) turns[turns.length - 1 - KEPT_SESSIONS].session = null;
    saveMemory();
    inspector.show(turn, interesting(turn), { open: false });
    busy = false;
    $('send').disabled = false;
  }

  function ask(text) {
    if (!chat || busy || !normalize(text)) {
      if (!chat) pending = text;
      return;
    }
    busy = true;
    $('send').disabled = true;
    $('welcome')?.remove();
    const usesCalculator = calculator.checked, heat = Number(temperature.value);
    const turn = createTurn(text, usesCalculator);
    turn.temperature = heat;
    $('turns').append(turn.element);
    transcript.scrollTop = transcript.scrollHeight;

    const run = chat.respond(text, { temperature: heat, topP: 0.9, calculator: usesCalculator });
    const render = renderer(turn);
    const instant = matchMedia('(prefers-reduced-motion: reduce)').matches;
    let seconds = 0;

    // Run the model a couple of characters per frame, so the reply can be watched being written.
    const tick = () => {
      const follow = atBottom();
      try {
        for (let written = 0; written < (instant ? 400 : 2);) {
          const before = performance.now();
          const { value, done } = run.next();
          seconds += (performance.now() - before) / 1000;
          if (done) return;
          if (value.type === 'context') {
            turn.ids = chat.lastIds;
            turn.session = chat.lastSession;
          } else if (value.type === 'done') {
            finish(turn, value, seconds);
            if (follow) transcript.scrollTop = transcript.scrollHeight;
            return;
          } else {
            render(value);
            if (value.type === 'token') written++;
          }
        }
      } catch (error) {
        turn.body.append(h('p', { class: 'stopped' }, `Something broke: ${error.message}`));
        busy = false;
        $('send').disabled = false;
        return;
      }
      if (follow) transcript.scrollTop = transcript.scrollHeight;
      setTimeout(tick, 16);
    };
    setTimeout(tick, 0);
  }

  // Clicking any character Mote wrote puts it under the lens.
  transcript.addEventListener('click', (event) => {
    const character = event.target.closest('.ch');
    if (!character) return;
    const turn = turns.find((t) => t.element.contains(character));
    if (turn) inspector.show(turn, Number(character.dataset.index), { open: true });
  });

  // An update to a published page reloads it: keep the conversation and the half-typed message.
  const hot = globalThis.claude?.hot;
  hot?.snapshot?.(() => ({
    draft: input.value,
    turns: turns.slice(-8).map(({ text, usesCalculator, temperature: heat, ids, log, done }) =>
      ({ text, usesCalculator, heat, ids, log, done })),
  }));
  function restore(state) {
    for (const saved of state?.turns ?? []) {
      const turn = createTurn(saved.text, saved.usesCalculator);
      $('welcome')?.remove();
      $('turns').append(turn.element);
      Object.assign(turn, { temperature: saved.heat, ids: saved.ids });
      saved.log.forEach(renderer(turn));
      finish(turn, saved.done, 0);
    }
    if (state?.draft) {
      input.value = state.draft;
      showCount();
    }
  }
  if (hot?.ready) hot.ready(restore);
  else restore(hot?.data);

  return {
    setExamples(data) {
      if (data?.families?.length) {
        const extra = data.families.flatMap((f) => f.examples);
        examples = [...DEFAULT_EXAMPLES, ...extra.filter((e) => !DEFAULT_EXAMPLES.includes(e))];
        renderChips();
      }
    },
    setModel({ model, tokenizer }) {
      chat = new Chat({ model, tokenizer, memory, seed: (Date.now() >>> 0) || 1 });
      inspector.setModel({ model, tokenizer });
      input.disabled = false;
      $('send').disabled = false;
      $('load-bar')?.remove();
      const status = $('load-status');
      if (status) {
        status.textContent = `${model.numParams().toLocaleString('en-US')} parameters, loaded and running in this tab. ` +
          'Try a sum, a word game, or tell it your name.';
      }
      if (pending) ask(pending);
    },
    /** Put a question in the box (from the exam's list of misses). */
    prefill(text, usesCalculator) {
      location.hash = '#chat';
      calculator.checked = usesCalculator;
      input.value = text;
      showCount();
      input.focus();
    },
  };
}
