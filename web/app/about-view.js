// The about view: what the model is, and how its training went.

import { lineChart } from './chart.js';
import { $, h } from './dom.js';

export function createAboutView({ model, bytes }, trainlog, results) {
  const { n_layer, n_head, d_model, max_seq } = model.config;
  const meta = trainlog?.model;
  const fields = [
    ['Parameters', model.numParams().toLocaleString('en-US')],
    ['Layers', String(n_layer)],
    ['Heads per layer', String(n_head)],
    ['Width', String(d_model)],
    ['Reads at once', `${max_seq} tokens`],
    ['File size', `${(bytes / 1e6).toFixed(1)} MB`],
  ];
  if (meta) fields.push(['Practice', `${(meta.tokens / 1e6).toFixed(0)}M characters`], ['Skills', String(meta.skills)]);
  if (results) {
    const { right, total } = results.heldout;
    fields.push(['Unseen questions', `${((100 * right) / total).toFixed(1)}% right`]);
  }
  $('label-fields').replaceChildren(...fields.map(([label, value]) =>
    h('div', {}, h('dt', { class: 'lab' }, label), h('dd', {}, value))));

  $('school').hidden = !trainlog?.losses?.length;
  if (!trainlog?.losses?.length) return;
  $('school-note').textContent = `From random numbers to this in ${Math.round(meta.minutes)} minutes on a four-core computer, ` +
    `${meta.steps.toLocaleString('en-US')} steps.` +
    (results ? ` Measured afterwards in JavaScript: ${results.heldout.right} of ${results.heldout.total} unseen questions right.` : '');
  const millions = (tokens) => tokens / 1e6;
  $('school-loss').replaceChildren(lineChart(trainlog.losses.map(([, tokens, loss]) => [millions(tokens), loss]),
    { label: 'Loss against millions of characters of practice', xUnit: 'M chars', yMax: 3, width: 560 }));
  $('school-accuracy').replaceChildren(lineChart(trainlog.evals.map((e) => [millions(e.tokens), 100 * e.mean]),
    { label: 'Accuracy against millions of characters of practice', xUnit: 'M chars', yMax: 100, format: (v) => `${Math.floor(v * 10) / 10}%`, width: 560 }));
}
