// The inspector: one generated token under the lens. What else was likely, how the guess
// formed layer by layer (each layer's output read straight out, the "logit lens"), and where
// each attention head was looking when it wrote it.

import { softmax, topTokens } from '../engine/index.js';
import { $, glyph, h, percent, spoken } from './dom.js';

const PARTS = { text: 'answer', think: 'thinking', call: 'tool call', note: 'notebook', tag: 'marker' };

export function createInspector() {
  const scope = $('inspector'), app = $('app');
  let model = null, tokenizer = null, turn = null, at = 0, head = null, selectListener = null;

  // ---------- controls ----------
  $('close-inspector').addEventListener('click', () => app.classList.remove('is-inspecting'));
  for (const tab of scope.querySelectorAll('.fig-tabs button')) {
    tab.addEventListener('click', () => {
      scope.setAttribute('data-fig', tab.dataset.fig);
      for (const other of scope.querySelectorAll('.fig-tabs button')) other.setAttribute('aria-selected', String(other === tab));
    });
  }
  const step = (by) => {
    if (!turn) return;
    const next = Math.min(turn.events.length - 1, Math.max(0, at + by));
    if (next !== at) {
      at = next;
      render();
    }
  };
  $('step-back').addEventListener('click', () => step(-1));
  $('step-on').addEventListener('click', () => step(1));
  scope.addEventListener('keydown', (event) => {
    if (event.target.closest('input, .plate')) return;
    if (event.key === 'ArrowLeft') step(-1);
    if (event.key === 'ArrowRight') step(1);
  });
  $('att-average').addEventListener('click', () => {
    head = null;
    render();
  });

  // ---------- pieces ----------
  function stripItem(event) {
    const { label, kind } = glyph(event.text);
    return h('li', { class: kind, onclick: () => { at = turn.byIndex.get(event.index); render(); } },
      h('b', {}, label), h('i', {}, String(event.index)));
  }

  function renderStage(event) {
    $('strip-before').replaceChildren(...turn.events.slice(Math.max(0, at - 7), at).map(stripItem));
    $('strip-after').replaceChildren(...turn.events.slice(at + 1, at + 7).map(stripItem));
    const cell = (e, here) => {
      const g = e ? glyph(e.text) : { label: '', kind: '' };
      return h('b', { class: here ? 'is-here' : '', style: g.kind === 'sp' ? 'font-size:13px' : '' }, g.label);
    };
    $('lens-field').replaceChildren(cell(turn.events[at - 1]), cell(event, true), cell(turn.events[at + 1]));
    $('lens').setAttribute('aria-label', `Under the lens: ${spoken(event.text)} at position ${event.index}`);
    $('step-back').disabled = at === 0;
    $('step-on').disabled = at === turn.events.length - 1;
  }

  function renderReadout(event) {
    const item = (label, value, extra = '') =>
      h('div', { class: extra }, h('dt', { class: 'lab' }, label), h('dd', {}, value));
    $('readout').replaceChildren(
      item('Part', PARTS[event.span]),
      item('Position', String(event.index)),
      item('Confidence', percent(event.p)),
      item('Picked', event.greedy ? 'top guess' : `sampled at ${turn.temperature.toFixed(1)}`, 'readout-temp'));
  }

  function renderCandidates(event) {
    const list = event.top.slice();
    if (!list.some((c) => c.id === event.id)) list[list.length - 1] = { id: event.id, text: event.text, p: event.p };
    $('cands').replaceChildren(...list.map((c) => {
      const g = glyph(c.text);
      return h('li', { class: c.id === event.id ? 'is-chosen' : '', title: `${spoken(c.text)}: ${percent(c.p)}` },
        h('span', { class: 'glyph', style: g.kind === 'sp' ? 'font-size:8px' : '' }, c.text === ' ' ? '␣' : g.label),
        h('span', { class: 'cand-track' }, h('span', { class: 'cand-bar', style: `--p:${(100 * c.p).toFixed(2)}` })),
        h('span', { class: 'cand-p' }, percent(c.p)));
    }));
    const rest = Math.max(0, 1 - list.reduce((sum, c) => sum + c.p, 0));
    const likeliest = event.top[0].id === event.id;
    $('cands-caption').replaceChildren(
      "Mote's likeliest tokens for this spot. It wrote ", h('b', {}, spoken(event.text)),
      likeliest ? '' : ', not its top guess: the temperature let it take a chance',
      `. The other ${model.config.vocab_size - list.length} share ${percent(rest)}.`);
  }

  function renderLayers(event) {
    const { n_layer: L, d_model: d } = model.config;
    const residuals = turn.session.residuals[event.index - 1];
    const guesses = [];
    for (let l = 1; l <= L; l++) {
      const probs = softmax(turn.session.logitsFromResidual(residuals.subarray(l * d, (l + 1) * d)));
      guesses.push(topTokens(probs, 1)[0]);
    }
    $('layers').style.setProperty('--layers', L);
    $('layers').replaceChildren(...guesses.map((guess, i) => {
      const text = tokenizer.token(guess.id);
      const g = glyph(text);
      return h('li', { class: guess.id === event.id ? 'is-final' : '', title: `After layer ${i + 1}: ${spoken(text)}, ${percent(guess.p)}` },
        h('span', { class: 'glyph', style: g.kind === 'sp' ? 'font-size:8px' : '' }, text === ' ' ? '␣' : g.label),
        h('span', { class: 'tube', style: `--p:${(100 * guess.p).toFixed(1)}` }, h('i')),
        h('span', { class: 'layer-foot' }, `${Math.round(100 * guess.p)}%`, h('small', {}, `L${i + 1}`)));
    }));
    let settled = L;
    while (settled > 0 && guesses[settled - 1].id === event.id) settled--;
    $('layers-caption').replaceChildren(
      'Its best guess if it had stopped after each layer. ',
      ...(settled === L ? ['The final layer prefers something else.']
        : settled === 0 ? [h('b', {}, spoken(event.text)), ' leads from the first layer.']
          : [h('b', {}, spoken(event.text)), ` takes the lead at layer ${settled + 1}.`]));
  }

  /** What a context position is, for the attention figure. */
  function segments(upto) {
    const parts = [];
    let part = null, open = 'Answer';
    for (let i = 0; i < upto; i++) {
      const token = tokenizer.token(turn.ids[i]);
      let name;
      if (token === '<bos>' || token === '<nocalc>' || token === '<mem>') { open = 'Notebook'; }
      if (token === '<user>') open = 'You';
      if (token === '<mote>') {
        // The marker belongs with whatever Mote wrote first.
        const next = i + 1 < turn.ids.length ? tokenizer.token(turn.ids[i + 1]) : '';
        open = { '<think>': 'Thinking', '<call>': 'Tool', '<note>': 'Note' }[next] ?? 'Answer';
      }
      if (token === '<think>') open = 'Thinking';
      if (token === '<call>') open = 'Tool';
      if (token === '<note>') open = 'Note';
      name = open;
      if (token === '</think>' || token === '</result>' || token === '</note>') open = 'Answer';
      if (part?.name !== name) parts.push((part = { name, cells: [] }));
      part.cells.push({ index: i, token });
    }
    return parts;
  }

  function renderAttention(event) {
    const { n_layer: L, n_head: H } = model.config;
    const attention = turn.session.attention[event.index - 1];   // [layer][head][source]
    const sources = event.index;
    const at_ = (l, j, s) => attention[(l * H + j) * sources + s];
    const weights = new Float32Array(sources);
    for (let s = 0; s < sources; s++) {
      if (head) weights[s] = at_(head.layer, head.head, s);
      else {
        let sum = 0;
        for (let l = 0; l < L; l++) for (let j = 0; j < H; j++) sum += at_(l, j, s);
        weights[s] = sum / (L * H);
      }
    }
    const max = weights.reduce((a, b) => Math.max(a, b), 0) || 1;

    // The plate: one well per head, heads down and layers across.
    const plate = [h('span', { class: 'ax ax-corner' }), h('span', { class: 'ax ax-title ax-layer' }, 'Layer'),
      h('span', { class: 'ax ax-corner' }), ...Array.from({ length: L }, (_, l) => h('span', { class: 'ax' }, String(l + 1))),
      h('span', { class: 'ax ax-title ax-head', style: `grid-row:3/span ${H}` }, 'Head')];
    for (let j = 0; j < H; j++) {
      plate.push(h('span', { class: 'ax', style: 'grid-column:2' }, String(j + 1)));
      for (let l = 0; l < L; l++) {
        let strongest = 0;
        for (let s = 0; s < sources; s++) strongest = Math.max(strongest, at_(l, j, s));
        const chosen = head?.layer === l && head?.head === j;
        plate.push(h('button', {
          type: 'button', class: 'well', role: 'radio', 'aria-checked': String(chosen), style: `--a:${strongest.toFixed(2)}`,
          title: `Layer ${l + 1}, head ${j + 1}. Strongest look: ${percent(strongest, 0)}`,
          'aria-label': `Layer ${l + 1}, head ${j + 1}`,
          onclick: () => { head = chosen ? null : { layer: l, head: j }; render(); },
        }));
      }
    }
    $('plate').style.gridTemplateColumns = `10px 10px repeat(${L}, var(--well, 20px))`;
    $('plate').replaceChildren(...plate);
    $('att-name').textContent = head ? `Layer ${head.layer + 1}, head ${head.head + 1}` : `Average of all ${L * H}`;
    $('att-average').hidden = !head;

    let strongest = 0;
    for (let s = 1; s < sources; s++) if (weights[s] > weights[strongest]) strongest = s;
    const segs = segments(sources);
    const where = { Notebook: 'its notebook', You: 'your message', Thinking: 'its own thinking', Tool: 'the tool call', Note: 'its note', Answer: 'its own answer' };
    const home = segs.find((p) => p.cells.some((c) => c.index === strongest));
    const target = tokenizer.token(turn.ids[strongest]);
    $('att-caption').replaceChildren(
      'While writing this ', h('b', {}, spoken(event.text)), `, ${head ? 'this head' : 'the average head'} gave ${percent(weights[strongest], 0)} of its attention to `,
      target.length > 1 && target !== '\n' ? 'the marker ' : 'the ', h('b', {}, spoken(target)), ` in ${where[home.name]}.`);
    $('att-scale').replaceChildren(h('span', {}, '0%'), h('i', { class: 'scale-bar' }), h('span', {}, `${percent(max, 0)} of the attention`));

    const cellFor = ({ index, token }) => {
      const a = weights[index] / max;
      const g = glyph(token);
      const marker = token.length > 1;
      return h('span', {
        class: `c ${marker ? 'sp' : g.kind}${a > 0.62 ? ' hot' : ''}`, style: `--a:${a.toFixed(3)}`,
        title: `${spoken(token)}, position ${index}: ${percent(weights[index])}`,
      }, marker ? token.slice(1, -1) : token === ' ' ? '' : g.label);
    };
    const rows = segs.map((part) => ({ name: part.name, nodes: part.cells.map(cellFor) }));
    const now = h('span', { class: `c now ${event.text.length > 1 ? 'sp' : glyph(event.text).kind}`, title: 'the token being written' },
      event.text === ' ' ? '' : glyph(event.text).label);
    rows[rows.length - 1].nodes.push(now);
    $('context').replaceChildren(...rows.map((row) => h('div', { class: 'ctx-seg' },
      h('span', { class: 'seg-name lab' }, row.name), h('div', { class: 'seg-cells' }, row.nodes))));
  }

  function render() {
    const event = turn.events[at];
    $('scope-empty').hidden = true;
    $('scope-body').hidden = false;
    $('scope-where').replaceChildren(`reply ${turn.number}, `, h('b', {}, spoken(event.text)), ` at position ${event.index}`);
    renderStage(event);
    renderReadout(event);
    renderCandidates(event);
    if (turn.session) {
      renderLayers(event);
      renderAttention(event);
    } else {
      const gone = 'This reply is too old: its attention was let go to save memory. Ask again to look inside.';
      $('layers').replaceChildren();
      $('plate').replaceChildren();
      $('context').replaceChildren();
      $('att-scale').replaceChildren();
      $('att-name').textContent = '';
      $('layers-caption').textContent = gone;
      $('att-caption').textContent = gone;
    }
    selectListener?.(turn, event.index);
  }

  return {
    setModel(loaded) {
      ({ model, tokenizer } = loaded);
    },
    onSelect(listener) {
      selectListener = listener;
    },
    /** Put the token at context position `index` of `nextTurn` under the lens. */
    show(nextTurn, index, { open = false } = {}) {
      if (!nextTurn.byIndex.has(index)) return;
      turn = nextTurn;
      at = turn.byIndex.get(index);
      if (open) app.classList.add('is-inspecting');
      render();
    },
  };
}
