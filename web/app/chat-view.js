// The chat: each reply is a "slide" that shows what Mote thought, which tools it used, what it
// wrote in its notebook, and the answer, one selectable character at a time.

import { Chat, isDoubtful, Memory, MEMORY_KEYS, MEMORY_LABELS, normalize } from '../runtime/index.js';
import { $, glyph, h, store } from './dom.js';
import { chosenEffort, EFFORTS, limitReached, recordMessage } from './plans.js';

const UNSURE = "I'm not sure about this one, so please check it.";
const KEPT_SESSIONS = 6;                               // turns whose attention stays in memory for the inspector
const TOOL_NAMES = { calc: 'Calculator', clock: 'Clock', rand: 'Dice', sort: 'Sorter' };
const STOPPED = {
  max_tokens: 'Stopped: the reply grew too long.',
  context: 'Stopped: out of room to read.',
  max_calls: 'Stopped: too many tool calls.',
};

/** What someone typed, in the form SPEC section 4 gives for this key. */
function canonicalValue(key, typed) {
  const value = typed.normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/[\u2018\u2019]/g, "'")
    .replace(/\s+/g, ' ').trim().toLowerCase();
  return ['name', 'city', 'pet'].includes(key) ? value.replace(/(^| )[a-z]/g, (c) => c.toUpperCase()) : value;
}
const isValidEntry = (key, value) =>
  (key === 'age' ? /^[1-9]\d{0,2}$/.test(value) && Number(value) <= 120 : new Memory().apply(`${key}=${value}`).ok);

export function createChatView({ inspector }) {
  const input = $('message'), transcript = $('transcript'), calculator = $('calculator'), temperature = $('temperature');
  const turns = [];
  let chat = null, loaded = null, busy = false, paused = true;
  let conversations = [], activeId = null, armed = false;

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

  const effortNote = () => { $('effort-note').textContent = chosenEffort().note; };
  $('effort-pick').replaceChildren(...EFFORTS.map((e) => h('option', { value: e.id, disabled: Boolean(e.soon) },
    e.soon ? `${e.name} (coming soon)` : `${e.name} (${Math.round(e.cost * 100)}% usage)`)));
  $('effort-pick').value = chosenEffort().id;
  $('effort-pick').addEventListener('change', () => { store.set('effort', $('effort-pick').value); effortNote(); });
  effortNote();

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

  // Writing in the notebook by hand. Values take the same form Mote was trained to read.
  const fields = new Map(MEMORY_KEYS.map((key) => [key, h('input', {
    type: 'text', id: `note-${key}`, maxlength: 16, inputmode: key === 'age' ? 'numeric' : undefined,
  })]));
  $('notebook-fields').append(...MEMORY_KEYS.map((key) =>
    h('label', { class: 'notebook-field', for: `note-${key}` }, h('span', {}, MEMORY_LABELS[key]), fields.get(key))));

  function openNotebook(open) {
    $('notebook-form').hidden = !open;
    $('notebook-open').setAttribute('aria-expanded', String(open));
    $('notebook-open').textContent = open ? 'Close' : 'Write in it';
    $('notebook-problem').textContent = '';
    if (open) for (const [key, field] of fields) field.value = memory.get(key) ?? '';
  }
  $('notebook-open').addEventListener('click', () => openNotebook($('notebook-form').hidden));
  $('notebook-form').addEventListener('submit', (event) => {
    event.preventDefault();
    const problem = $('notebook-problem');
    if (busy) {
      problem.textContent = 'Mote is still writing. Try again in a moment.';
      return;
    }
    const values = [...fields].map(([key, field]) => [key, canonicalValue(key, field.value)]);
    const wrong = values.find(([key, value]) => value !== '' && !isValidEntry(key, value));
    if (wrong) {
      problem.textContent = wrong[0] === 'age'
        ? 'Age must be a whole number from 1 to 120.'
        : `Mote can't read that ${MEMORY_LABELS[wrong[0]]}. Use only letters, numbers, spaces, ' and -.`;
      fields.get(wrong[0]).focus();
      return;
    }
    for (const [key, value] of values) memory.apply(`${key}=${value}`);
    saveMemory();
    openNotebook(false);
  });

  // ---------- composer ----------
  const showCount = () => { $('message-count').textContent = input.value.length; };
  input.addEventListener('input', showCount);
  $('composer').addEventListener('submit', (event) => {
    event.preventDefault();
    if (!busy && !paused && normalize(input.value)) {
      const text = input.value;
      input.value = '';
      showCount();
      ask(text);
    }
  });

  // ---------- one turn ----------
  const atBottom = () => transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight < 60;

  function createTurn(text, usesCalculator, number = document.querySelectorAll('#turns .turn').length + 1) {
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

  /** Inspect a turn with the model that wrote it, which may not be the one picked now. */
  function look(turn, index, options) {
    inspector.setModel(turn.loaded);
    inspector.show(turn, index, options);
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
    turn.doubtful = isDoubtful(turn.events, done.answer, turn.effort);
    if (turn.doubtful) turn.body.append(h('p', { class: 'doubt' }, UNSURE));
    turn.body.append(h('button', {
      type: 'button', class: 'linkish inspect-turn',
      onclick: () => look(turn, interesting(turn), { open: true }),
    }, 'Look inside'));
    if (seconds > 0.005) {
      $('bar-speed').hidden = false;
      $('bar-speed').querySelector('b').textContent = Math.round(done.tokens / seconds);
    }
    turns.push(turn);
    if (turns.length > KEPT_SESSIONS) turns[turns.length - 1 - KEPT_SESSIONS].session = null;
    saveMemory();
    recordTurn(turn, done);
    look(turn, interesting(turn), { open: false });
    busy = false;
    $('send').disabled = paused;
  }

  function ask(text) {
    if (!chat || busy || paused || !normalize(text)) return;
    const effort = chosenEffort();
    const blocked = limitReached(effort.cost);
    if (blocked) {
      $('turns').append(h('p', { class: 'stopped' }, blocked));
      return;
    }
    recordMessage(effort.cost);
    busy = true;
    $('send').disabled = true;
    $('welcome')?.remove();
    $('turns').querySelector('.new-chat-note')?.remove();
    const usesCalculator = calculator.checked, heat = Number(temperature.value);
    const turn = createTurn(text, usesCalculator);
    turn.temperature = heat;
    turn.effort = effort.id;
    turn.loaded = loaded;
    $('turns').append(turn.element);
    transcript.scrollTop = transcript.scrollHeight;

    const run = chat.respond(text, { temperature: heat, topP: 0.9, calculator: usesCalculator, effort: effort.id });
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
        $('send').disabled = paused;
        return;
      }
      if (follow) transcript.scrollTop = transcript.scrollHeight;
      setTimeout(tick, 16);
    };
    setTimeout(tick, 0);
  }

  // ---------- saved chats: each has its own messages; the notebook is shared ----------
  function activeConversation() {
    return conversations.find((c) => c.id === activeId) ?? conversations[0];
  }

  function saveConversations() {
    store.set('conversations', conversations);
    store.set('activeChat', activeId);
  }

  function renderPicker() {
    const select = $('chat-pick');
    select.replaceChildren(...conversations.map((c) => h('option', { value: c.id }, c.title || 'New chat')));
    select.value = activeId;
    $('chat-delete').textContent = armed ? 'Tap again to delete' : 'Delete chat';
  }

  /** A saved reply, shown as plain text (its inspector data is not saved). */
  function replay(record, number) {
    const turn = createTurn(record.text, record.usesCalculator, number);
    turn.body.append(h('p', { class: 'cells answer' }, record.answer));
    if (record.stopped) turn.body.append(h('p', { class: 'stopped' }, record.stopped));
    if (record.doubtful) turn.body.append(h('p', { class: 'doubt' }, UNSURE));
    turn.count.replaceChildren(String(record.tokens), h('br'), 'tokens');
    return turn.element;
  }

  function showConversation(id) {
    activeId = id;
    turns.length = 0;
    const conversation = activeConversation();
    saveConversations();
    renderPicker();
    if (conversation.turns.length) {
      $('turns').replaceChildren(...conversation.turns.map((record, i) => replay(record, i + 1)));
    } else {
      $('turns').replaceChildren(h('p', { class: 'new-chat-note' }, 'A new chat. Say something small to a small mind.'));
    }
    transcript.scrollTop = transcript.scrollHeight;
  }

  function recordTurn(turn, done) {
    const conversation = activeConversation();
    conversation.turns.push({
      text: turn.text, usesCalculator: turn.usesCalculator, answer: done.answer, tokens: done.tokens,
      stopped: STOPPED[done.reason] ?? '', doubtful: turn.doubtful,
    });
    if (conversation.title === 'New chat' || !conversation.title) conversation.title = turn.text.slice(0, 32);
    saveConversations();
    renderPicker();
  }

  function newConversation() {
    if (busy) return;
    const id = `c${Date.now().toString(36)}`;
    conversations.push({ id, title: 'New chat', turns: [] });
    showConversation(id);
  }

  // Deleting takes two taps, so one wrong tap does not remove a chat.
  function deleteConversation() {
    if (busy) return;
    if (!armed) {
      armed = true;
      renderPicker();
      setTimeout(() => { armed = false; renderPicker(); }, 4000);
      return;
    }
    armed = false;
    conversations = conversations.filter((c) => c.id !== activeId);
    if (!conversations.length) conversations.push({ id: `c${Date.now().toString(36)}`, title: 'New chat', turns: [] });
    showConversation(conversations[0].id);
  }

  $('chat-pick').addEventListener('change', (event) => {
    if (busy) renderPicker();
    else showConversation(event.target.value);
  });
  $('chat-new').addEventListener('click', newConversation);
  $('chat-delete').addEventListener('click', deleteConversation);

  conversations = store.get('conversations', null) ?? [];
  if (!conversations.length) conversations = [{ id: 'c1', title: 'New chat', turns: [] }];
  activeId = conversations.some((c) => c.id === store.get('activeChat', null)) ? store.get('activeChat', null) : conversations[0].id;
  saveConversations();
  renderPicker();
  if (activeConversation().turns.length) showConversation(activeId);

  // Clicking any character Mote wrote puts it under the lens.
  transcript.addEventListener('click', (event) => {
    const character = event.target.closest('.ch');
    if (!character) return;
    const turn = turns.find((t) => t.element.contains(character));
    if (turn) look(turn, Number(character.dataset.index), { open: true });
  });


  return {
    isBusy: () => busy,
    /** No sending while another model loads. */
    pause() {
      paused = true;
      $('send').disabled = true;
    },
    resume() {
      paused = false;
      $('send').disabled = busy;
    },
    setModel({ model, tokenizer }) {
      loaded = { model, tokenizer };
      chat = new Chat({ model, tokenizer, memory, seed: (Date.now() >>> 0) || 1 });
      input.disabled = false;
      this.resume();
      $('load-bar')?.remove();
      const status = $('load-status');
      if (status) {
        status.textContent = `${model.numParams().toLocaleString('en-US')} parameters, loaded and running in this tab. ` +
          'Try a sum, a word game, or tell it your name.';
      }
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
