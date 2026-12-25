// The lab view: pick a task, watch a brand-new tiny transformer learn it.

import { drive, LabRun, LAB_MODEL } from '../lab/runner.js';
import { SAMPLE_TEXT, TASKS } from '../lab/tasks.js';
import { lineChart } from './chart.js';
import { $, h, percent } from './dom.js';

/** Train in a Web Worker if the browser allows it, otherwise on the page in slices. */
function openChannel(onMessage) {
  let worker = null, driver = null, lastStart = null;
  const local = (message) => {
    if (message.type === 'start') {
      driver?.stop();
      try {
        driver = drive(new LabRun(message.options), onMessage);
      } catch (error) {
        onMessage({ type: 'error', message: error.message });
      }
    } else driver?.[message.type]?.();
  };
  const fallBack = () => {
    worker?.terminate();
    worker = null;
    if (lastStart) local(lastStart);
  };
  try {
    worker = new Worker(new URL('../lab/worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = ({ data }) => { if (data.type !== 'ready') onMessage(data); };
    worker.onerror = fallBack;
  } catch {
    worker = null;
  }
  return {
    send(message) {
      if (message.type === 'start') lastStart = message;
      if (worker) worker.postMessage(message);
      else local(message);
    },
    close() {
      worker?.terminate();
      driver?.stop();
    },
  };
}

export function createLabView() {
  const start = $('lab-start');
  let vocab = null, channel = null, state = 'idle', chosen = 'reverse', losses = [], scores = [], first = null;

  $('lab-tasks').append(...Object.entries(TASKS).map(([id, task]) => h('label', {},
    h('input', { type: 'radio', name: 'lab-task', value: id, checked: id === chosen, onchange: () => { chosen = id; reset(); } }),
    h('span', {}, task.label))));
  $('lab-text').value = SAMPLE_TEXT;

  function charts() {
    const unit = 'steps', xMax = TASKS[chosen].steps;
    $('lab-loss-chart').replaceChildren(lineChart(losses, { label: 'Loss by training step', xMax, xUnit: unit }));
    $('lab-acc-chart').replaceChildren(lineChart(scores, {
      label: 'Accuracy by training step', xMax, yMax: 100, xUnit: unit, format: (v) => `${Math.round(v)}%`,
    }));
  }

  function reset() {
    channel?.close();
    channel = null;
    state = 'idle';
    losses = [];
    scores = [];
    first = null;
    start.textContent = 'Start training';
    start.disabled = !vocab;
    $('lab-own').hidden = chosen !== 'text';
    $('lab-step').textContent = '0';
    for (const id of ['lab-speed', 'lab-loss', 'lab-accuracy']) $(id).textContent = '–';
    $('lab-time').textContent = '0 s';
    $('lab-progress').style.setProperty('--p', 0);
    $('lab-acc-note').textContent = TASKS[chosen].note;
    $('lab-samples').replaceChildren();
    $('lab-samples-note').textContent = chosen === 'text' ? 'Continuing the opening of your text.' : 'Questions it has never trained on.';
    charts();
  }

  function verdict(ok) {
    return h('span', { class: `verdict ${ok ? 'ok' : 'no'}` }, ok ? '✓ right' : '✗ wrong');
  }

  function renderSamples(evaluation, step) {
    $('lab-samples-note').textContent = chosen === 'text' ? 'Continuing the opening of your text.' : 'Questions it has never trained on.';
    if (chosen === 'text') {
      first ??= { step, text: evaluation.samples[0] };
      $('lab-samples').replaceChildren(
        h('p', { class: 'lab' }, `At step ${first.step}`), h('pre', { class: 'lab-text-sample then' }, first.text),
        h('p', { class: 'lab' }, `At step ${step}`), h('pre', { class: 'lab-text-sample' }, evaluation.samples[0]));
      return;
    }
    first ??= { step, samples: evaluation.samples };
    $('lab-samples').replaceChildren(h('table', { class: 'samples' },
      h('thead', {}, h('tr', {}, ...['Question', `Step ${first.step}`, 'Now', ''].map((t) => h('th', { scope: 'col' }, t)))),
      h('tbody', {}, ...evaluation.samples.map((s, i) => h('tr', {},
        h('th', { scope: 'row' }, s.prompt),
        h('td', { class: 'then' }, first.samples[i].got || '–'),
        h('td', {}, s.got || '–'),
        h('td', {}, verdict(s.got === s.expected)))))));
  }

  function onMessage(message) {
    if (message.type === 'error') {
      state = 'idle';
      start.textContent = 'Start training';
      $('lab-samples-note').textContent = `Could not train: ${message.message}.`;
      return;
    }
    if (message.type !== 'progress' || state === 'idle') return;
    const { step, total, loss, seconds, evaluation, finished, parameters } = message;
    $('lab-step').replaceChildren(step.toLocaleString('en-US'), ' ', h('small', {}, `of ${total.toLocaleString('en-US')}`));
    $('lab-speed').replaceChildren((step / Math.max(seconds, 1e-9)).toFixed(0), ' ', h('small', {}, 'steps a second'));
    $('lab-loss').textContent = loss.toFixed(2);
    $('lab-time').textContent = `${seconds.toFixed(0)} s`;
    $('lab-progress').style.setProperty('--p', (100 * step) / total);
    $('lab-size').textContent = `${parameters.toLocaleString('en-US')} parameters, ${LAB_MODEL.n_layer} layers, ${LAB_MODEL.n_head} heads`;
    losses.push([step, loss]);
    if (evaluation) {
      scores.push([step, 100 * evaluation.accuracy]);
      $('lab-accuracy').textContent = percent(evaluation.accuracy, 0);
      renderSamples(evaluation, step);
    }
    charts();
    if (finished) {
      state = 'done';
      start.textContent = 'Train again';
    }
  }

  start.addEventListener('click', () => {
    if (state === 'running') {
      channel.send({ type: 'pause' });
      state = 'paused';
      start.textContent = 'Resume';
    } else if (state === 'paused') {
      channel.send({ type: 'resume' });
      state = 'running';
      start.textContent = 'Pause';
    } else {
      reset();
      state = 'running';
      start.textContent = 'Pause';
      $('lab-samples-note').textContent = 'Starting from random numbers…';
      channel = openChannel(onMessage);
      channel.send({ type: 'start', options: { vocab, task: chosen, text: $('lab-text').value, seed: (Date.now() % 100000) + 1 } });
    }
  });
  $('lab-reset').addEventListener('click', reset);
  reset();

  return {
    ready(tokens) {
      vocab = tokens;
      start.disabled = false;
    },
  };
}
