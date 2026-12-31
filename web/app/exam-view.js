// The exam: questions set aside before training, asked and marked here in the browser.

import { runCase } from '../runtime/index.js';
import { $, h } from './dom.js';

const FAMILIES = {
  chat: 'Small talk', self: 'About itself', help: 'Help', facts: 'Facts', meaning: 'What words mean', fun: 'Jokes and stories',
  calc: 'Calculator sums', mental: 'Sums in its head', word: 'Word problems', str: 'Letters and words',
  num: 'Numbers', mem: 'Notebook', tool: 'Clock and dice', fallback: 'Knowing its limits',
};
const SHOWN_MISSES = 4;

export function createExamView({ tryInChat }) {
  const button = $('exam-run');
  let deps = null, cases = [], running = null, results = [], openFamily = null, allMisses = false;

  function tally(filter) {
    const chosen = results.filter(filter);
    return { right: chosen.filter((r) => r.pass).length, total: chosen.length };
  }

  function renderTally(seconds) {
    const heldout = tally((r) => r.testCase.heldout), fixed = tally((r) => !r.testCase.heldout);
    const rate = heldout.total ? (100 * heldout.right) / heldout.total : 0;
    const fact = (label, value) => h('div', {}, h('dt', { class: 'lab' }, label), h('dd', {}, value));
    $('tally').hidden = false;
    $('tally').replaceChildren(
      h('div', { class: 'tally-hero' }, h('span', { class: 'lab' }, 'Unseen questions right'),
        h('strong', {}, rate.toFixed(1), h('small', {}, '%'))),
      h('dl', { class: 'tally-facts' },
        fact('Unseen', `${heldout.right} of ${heldout.total}`),
        fact('Fixed phrases', `${fixed.right} of ${fixed.total}`),
        fact('Skills', String(new Set(results.map((r) => r.testCase.skill)).size)),
        fact('Time', `${seconds.toFixed(0)} s`)),
      h('div', { class: 'meter', style: `--p:${rate.toFixed(1)}`, role: 'img', 'aria-label': `${heldout.right} of ${heldout.total} unseen questions right` }, h('i')));
  }

  function renderTable() {
    const skills = new Map();
    for (const { testCase, pass } of results) {
      const entry = skills.get(testCase.skill) ?? { right: 0, total: 0 };
      entry.right += pass;
      entry.total++;
      skills.set(testCase.skill, entry);
    }
    const families = new Map();
    for (const [name, entry] of skills) {
      const family = name.split('.')[0];
      if (!families.has(family)) families.set(family, []);
      families.get(family).push({ name, ...entry });
    }
    const rows = [];
    for (const [family, list] of [...families].sort((a, b) => (FAMILIES[a[0]] ?? a[0]).localeCompare(FAMILIES[b[0]] ?? b[0]))) {
      const right = list.reduce((sum, s) => sum + s.right, 0), total = list.reduce((sum, s) => sum + s.total, 0);
      const open = openFamily === family;
      const toggle = () => {
        openFamily = open ? null : family;
        renderTable();
      };
      rows.push(h('tr', { class: open ? 'is-open' : '' },
        h('th', { scope: 'row' }, h('button', { type: 'button', class: 'fam-button', 'aria-expanded': String(open), onclick: toggle },
          h('span', { class: 'fam' }, h('b', {}, FAMILIES[family] ?? family), h('code', {}, family)))),
        h('td', { class: 'wells-cell' }, h('span', { class: 'wells' }, list.map((s) => {
          const missed = s.total - s.right;
          return missed
            ? h('i', { class: 'w', 'data-miss': true, style: `--m:${Math.min(missed, 6)}`, title: `${s.name} ${s.right}/${s.total}` }, String(missed))
            : h('i', { class: 'w', title: `${s.name} ${s.right}/${s.total}` });
        }))),
        h('td', { class: 'num' }, h('b', {}, String(right)), `/${total}`),
        h('td', { class: 'num' }, `${((100 * right) / total).toFixed(0)}%`)));
      if (open) {
        rows.push(h('tr', { class: 'detail' }, h('td', { colspan: '4' }, h('ul', { class: 'skills' }, list.map((s) =>
          h('li', {}, h('code', {}, s.name),
            h('span', { class: s.right === s.total ? 'm full' : 'm', style: `--p:${((100 * s.right) / s.total).toFixed(0)}` }, h('i')),
            h('span', {}, `${s.right} / ${s.total}`)))))));
      }
    }
    $('assay').replaceChildren(...rows);
  }

  /** Raw output with its tags marked, and everything from the first difference highlighted. */
  function raw(text, differsAt) {
    const node = h('code');
    let position = 0;
    for (const piece of text.split(/(<\/?(?:think|call|result|note)>|<eot>)/)) {
      if (!piece) continue;
      const start = position;
      position += piece.length;
      if (/^<.*>$/.test(piece)) {
        if (piece !== '<eot>') node.append(h('s', {}, piece.slice(1, -1)));
      } else if (position <= differsAt) {
        node.append(piece);
      } else {
        const cut = Math.max(0, differsAt - start);
        node.append(piece.slice(0, cut), h('mark', {}, piece.slice(cut)));
      }
    }
    return node;
  }

  function renderMisses() {
    const misses = results.filter((r) => !r.pass);
    $('misses-note').textContent = misses.length
      ? `${misses.length} ${misses.length === 1 ? 'miss' : 'misses'}. The marked part is where Mote's answer first left the expected one.`
      : results.length ? 'Nothing, so far.' : '';
    const shown = allMisses ? misses : misses.slice(0, SHOWN_MISSES);
    $('misses').replaceChildren(...shown.map(({ testCase, raw: got }) => {
      const wanted = testCase.accept[0] ?? '';
      let differsAt = 0;
      while (differsAt < wanted.length && wanted[differsAt] === got[differsAt]) differsAt++;
      return h('article', { class: 'missed' },
        h('header', { class: 'missed-head' }, h('code', {}, testCase.skill),
          !testCase.calc && h('span', { class: 'flag' }, 'calculator off'),
          testCase.mem.length > 0 && h('span', { class: 'flag' }, `notebook: ${testCase.mem.map(([k, v]) => `${k}=${v}`).join('; ')}`)),
        h('p', { class: 'missed-q' }, testCase.user),
        h('div', { class: 'align' },
          wanted && h('div', { class: 'align-row' }, h('span', { class: 'lab' }, 'Expected'), raw(wanted, wanted.length)),
          h('div', { class: 'align-row' }, h('span', { class: 'lab' }, 'Mote wrote'), raw(got, testCase.pattern ? got.length : differsAt))),
        h('div', { class: 'missed-foot' }, h('span'),
          h('button', { type: 'button', class: 'linkish', onclick: () => tryInChat(testCase) }, 'Try it in chat')));
    }));
    $('misses-all').hidden = misses.length <= SHOWN_MISSES;
    $('misses-all').textContent = allMisses ? 'Show fewer' : `Show all ${misses.length} misses`;
  }

  function renderAll(seconds) {
    $('exam-grid').hidden = false;
    renderTally(seconds);
    renderTable();
    renderMisses();
  }

  $('misses-all').addEventListener('click', () => {
    allMisses = !allMisses;
    renderMisses();
  });

  button.addEventListener('click', () => {
    if (running) {
      running.stop = true;
      return;
    }
    const run = (running = { stop: false });
    results = [];
    openFamily = null;
    button.textContent = 'Stop';
    const started = performance.now();
    let next = 0, drawn = 0;
    // A few questions, then give the page a turn, so it stays responsive.
    const work = () => {
      if (run.dropped) return;
      const slice = performance.now();
      try {
        while (next < cases.length && !run.stop && performance.now() - slice < 60) {
          const testCase = cases[next++];
          results.push({ testCase, ...runCase(deps, testCase) });
        }
      } catch (error) {
        $('exam-info').textContent = `The exam stopped: ${error.message}`;
        run.stop = true;
      }
      const seconds = (performance.now() - started) / 1000;
      const finished = next >= cases.length || run.stop;
      if (finished || performance.now() - drawn > 600) {
        renderAll(seconds);
        drawn = performance.now();
      }
      if (!finished) {
        const left = (seconds / next) * (cases.length - next);
        $('exam-info').textContent = `${next} of ${cases.length}, about ${Math.ceil(left)} s left`;
        setTimeout(work, 0);
        return;
      }
      running = null;
      button.textContent = 'Run the exam again';
      $('exam-info').textContent = next >= cases.length
        ? `Finished in ${seconds.toFixed(0)} s` : `Stopped after ${next} of ${cases.length}`;
    };
    setTimeout(work, 0);
  });

  return {
    /** Another model is coming: drop this one's exam. */
    stop() {
      if (running) running.stop = running.dropped = true;
      running = null;
      button.disabled = true;
      button.textContent = 'Run the exam';
      $('exam-info').textContent = '';
    },
    setData(loaded, evalset) {
      results = [];
      $('exam-grid').hidden = true;
      $('tally').hidden = true;
      deps = loaded;
      cases = evalset?.cases ?? [];
      if (!cases.length) {
        $('exam-lead').textContent = 'The question file did not load, so there is no exam to sit.';
        return;
      }
      const unseen = cases.filter((c) => c.heldout).length;
      $('exam-lead').textContent = `${cases.length.toLocaleString('en-US')} questions. ` +
        `${unseen.toLocaleString('en-US')} are built from sums, words and names that never appeared in training; ` +
        'the rest are the fixed phrases of small talk. Your browser asks each one and checks the answer character for character.';
      button.disabled = false;
    },
  };
}
