// One training run of the lab's tiny model, on the same engine that runs Mote. Nothing here
// touches the page, so it works in a Web Worker and on the main thread alike.

import { AdamW, clipGradNorm, lrSchedule, Mote, RNG, sample, Tokenizer } from '../engine/index.js';
import { isHeldOut, TASKS } from './tasks.js';

export const LAB_MODEL = { d_model: 64, n_layer: 2, n_head: 4, mlp_hidden: 128, max_seq: 80 };
const BATCH = 32;
const TEXT_WINDOW = 48, TEXT_BATCH = 12;
const EVAL_EVERY = 100;

export class LabRun {
  /** @param {{vocab: string[], task: string, text?: string, seed?: number}} options */
  constructor({ vocab, task, text = '', seed = 1 }) {
    this.tokenizer = new Tokenizer(vocab);
    this.task = TASKS[task];
    this.kind = task;
    this.rng = new RNG(seed);
    this.model = Mote.init({ vocab_size: vocab.length, rope_base: 10000, norm_eps: 1e-5, ...LAB_MODEL }, seed);
    this.optimizer = new AdamW(this.model, { lr: 5e-3, weightDecay: 0.01 });
    this.total = this.task.steps;
    this.steps = 0;
    this.loss = null;
    this.seconds = 0;
    this.newline = this.tokenizer.id('\n');
    if (task === 'text') {
      const unknown = this.tokenizer.id('<unk>');
      this.data = this.tokenizer.encodeText(text.replace(/\r/g, '')).filter((id) => id !== unknown);
      if (this.data.length < 200) throw new Error('give it at least 200 characters of plain text');
      this.split = Math.floor(this.data.length * 0.9);
    } else {
      const fixed = new RNG(12345);
      this.held = [];
      const seen = new Set();
      while (this.held.length < 100) {
        const example = this.task.make(fixed);
        if (isHeldOut(example.prompt) && !seen.has(example.prompt)) {
          seen.add(example.prompt);
          this.held.push(example);
        }
      }
    }
  }

  get finished() {
    return this.steps >= this.total;
  }

  _train() {
    const out = [];
    while (out.length < BATCH) {
      const example = this.task.make(this.rng);
      if (!isHeldOut(example.prompt)) out.push(example);
    }
    return out;
  }

  /** Prompt + answer rows; only the answer is supervised. */
  _batch(examples) {
    const rows = examples.map(({ prompt, answer }) => ({
      ids: this.tokenizer.encodeText(prompt).concat([...answer].map((c) => (c === '\n' ? this.newline : this.tokenizer.id(c)))),
      from: prompt.length,
    }));
    const T = Math.max(...rows.map((r) => r.ids.length)) - 1;
    const idx = new Int32Array(rows.length * T), targets = new Int32Array(rows.length * T).fill(-1);
    rows.forEach(({ ids, from }, b) => {
      for (let t = 0; t + 1 < ids.length; t++) {
        idx[b * T + t] = ids[t];
        if (t + 1 >= from) targets[b * T + t] = ids[t + 1];
      }
    });
    return { idx, targets, B: rows.length, T };
  }

  _windows(from, to, count, rng) {
    const T = Math.min(TEXT_WINDOW, to - from - 1);
    const idx = new Int32Array(count * T), targets = new Int32Array(count * T);
    for (let b = 0; b < count; b++) {
      const start = from + rng.int(to - from - T);
      for (let t = 0; t < T; t++) {
        idx[b * T + t] = this.data[start + t];
        targets[b * T + t] = this.data[start + t + 1];
      }
    }
    return { idx, targets, B: count, T };
  }

  step() {
    const started = performance.now();
    const batch = this.kind === 'text' ? this._windows(0, this.split, TEXT_BATCH, this.rng) : this._batch(this._train());
    const { loss, grads } = this.model.lossAndGrad(batch.idx, batch.targets, batch.B, batch.T);
    clipGradNorm(grads, 1.0);
    this.optimizer.step(grads, lrSchedule(this.steps + 1, { peak: 5e-3, warmup: 60, total: this.total, minRatio: 0.15 }));
    this.steps++;
    this.loss = this.loss === null ? loss : 0.95 * this.loss + 0.05 * loss;
    this.seconds += (performance.now() - started) / 1000;
    return loss;
  }

  /** True when it is time to measure again. */
  get due() {
    return this.steps % EVAL_EVERY === 0 || this.finished || this.steps === 1;
  }

  _generate(ids, { max, temperature = 0, stop = null }) {
    const session = this.model.newSession();
    let logits = null;
    for (const id of ids) logits = session.append(id);
    const out = [];
    const mask = new Uint8Array(this.tokenizer.vocabSize).fill(1, 17);
    mask[this.newline] = 1;
    while (out.length < max) {
      const next = sample(logits, { temperature, rng: this.rng, mask });
      if (next === stop) break;
      out.push(next);
      if (session.length >= this.model.config.max_seq) break;
      logits = session.append(next);
    }
    return out;
  }

  /** Held-out score and a few things to read. */
  evaluate() {
    const { tokenizer, newline } = this;
    const text = (ids) => ids.map((id) => tokenizer.token(id)).join('');
    if (this.kind === 'text') {
      const probe = this._windows(this.split - TEXT_WINDOW, this.data.length, 12, new RNG(7));
      const { logits } = this.model.forward(probe.idx, probe.B, probe.T);
      const V = tokenizer.vocabSize;
      let right = 0;
      for (let p = 0; p < probe.targets.length; p++) {
        let best = 0;
        for (let v = 1; v < V; v++) if (logits[p * V + v] > logits[p * V + best]) best = v;
        right += best === probe.targets[p];
      }
      const opening = this.data.slice(0, 12);
      return {
        accuracy: right / probe.targets.length,
        samples: [text(opening) + text(this._generate(opening, { max: 60, temperature: 0.7 }))],
      };
    }
    const outputs = this.held.map(({ prompt, answer }) => {
      const got = text(this._generate(tokenizer.encodeText(prompt), { max: 8, stop: newline }));
      return { prompt: prompt.slice(0, -1), expected: answer.trimEnd(), got };
    });
    return {
      accuracy: outputs.filter((o) => o.got === o.expected).length / outputs.length,
      samples: outputs.slice(0, 7),
    };
  }
}

/** Run a LabRun in slices, reporting through `report`; returns {pause, resume, stop}. */
export function drive(run, report) {
  let paused = false, stopped = false, measured = null;
  const slice = () => {
    if (paused || stopped) return;
    const started = performance.now();
    try {
      do {
        run.step();
        if (run.due) measured = run.evaluate();
      } while (!run.finished && !run.due && performance.now() - started < 250);
    } catch (error) {
      report({ type: 'error', message: error.message });
      return;
    }
    report({
      type: 'progress', step: run.steps, total: run.total, loss: run.loss, seconds: run.seconds,
      parameters: run.model.numParams(), evaluation: measured, finished: run.finished,
    });
    measured = null;
    if (!run.finished) setTimeout(slice, 0);
  };
  setTimeout(slice, 0);
  return {
    pause() { paused = true; },
    resume() {
      if (!paused || stopped) return;
      paused = false;
      setTimeout(slice, 0);
    },
    stop() { stopped = true; },
  };
}
