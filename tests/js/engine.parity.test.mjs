// The JavaScript engine against the PyTorch reference model (shared/fixtures/parity).
// The reference values were computed in float64; see the README in that folder.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { AdamW, Mote, paramSpec, parseCheckpoint } from '../../web/engine/index.js';

const DIR = new URL('../../shared/fixtures/parity/', import.meta.url);
const bytes = (name) => {
  const b = readFileSync(new URL(name, DIR));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
};
const floats = (name) => new Float32Array(bytes(name));
const json = (name) => JSON.parse(readFileSync(new URL(name, DIR), 'utf8'));

const batch = json('case.json');
const { B, T } = batch;
const idx = Int32Array.from(batch.idx);
const targets = Int32Array.from(batch.targets);

const load = (name = 'tiny.mote') => {
  const ckpt = parseCheckpoint(bytes(name));
  return new Mote(ckpt.config, ckpt.params);
};

const maxAbs = (a) => a.reduce((m, x) => Math.max(m, Math.abs(x)), 0);
function maxDiff(a, b) {
  assert.equal(a.length, b.length);
  let worst = 0;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]));
  return worst;
}

test('logits, attention and loss agree with PyTorch', () => {
  const model = load();
  const { logits, attention } = model.forward(idx, B, T, { attention: true });
  const want = floats('logits.bin');
  assert.ok(maxDiff(logits, want) <= 2e-4 * maxAbs(want), `logits differ by ${maxDiff(logits, want)}`);

  const reference = floats('attention.bin'); // [layer][B][head][T][T]
  const perLayer = reference.length / attention.length;
  attention.forEach((layer, l) => {
    const diff = maxDiff(layer, reference.subarray(l * perLayer, (l + 1) * perLayer));
    assert.ok(diff <= 1e-4, `attention of layer ${l} differs by ${diff}`);
  });

  const { loss, count } = model.lossAndGrad(idx, targets, B, T);
  assert.equal(count, batch.count);
  assert.ok(Math.abs(loss - batch.loss) <= 1e-5, `loss ${loss} vs ${batch.loss}`);
});

test('every gradient agrees with PyTorch', () => {
  const { grads } = load().lossAndGrad(idx, targets, B, T);
  const reference = parseCheckpoint(bytes('grads.mote')).params;
  assert.deepEqual([...grads.keys()].sort(), [...reference.keys()].sort());
  for (const [name, want] of reference) {
    const got = grads.get(name);
    let diff = 0;
    let norm = 0;
    for (let i = 0; i < want.length; i++) {
      diff += (got[i] - want[i]) ** 2;
      norm += want[i] ** 2;
    }
    const relative = Math.sqrt(diff / norm);
    assert.ok(relative <= 1e-3, `gradient of ${name}: relative error ${relative}`);
  }
});

test('three AdamW steps land where PyTorch lands', () => {
  const model = load();
  const { lr, beta1, beta2, eps, weight_decay: weightDecay, steps } = batch.adamw;
  const optimizer = new AdamW(model, { lr, beta1, beta2, eps, weightDecay });
  for (let step = 0; step < steps; step++) {
    const { loss, grads } = model.lossAndGrad(idx, targets, B, T);
    assert.ok(Math.abs(loss - batch.losses[step]) <= 1e-4, `loss before step ${step + 1}: ${loss} vs ${batch.losses[step]}`);
    optimizer.step(grads);
  }
  for (const [name, want] of parseCheckpoint(bytes('after_adamw.mote')).params) {
    const got = model.params.get(name);
    let total = 0;
    for (let i = 0; i < want.length; i++) total += Math.abs(got[i] - want[i]);
    assert.ok(maxDiff(got, want) <= 1e-4, `${name}: largest deviation ${maxDiff(got, want)}`);
    assert.ok(total / want.length <= 1e-6, `${name}: mean deviation ${total / want.length}`);
  }
});

test('incremental decoding with the KV cache agrees with a full PyTorch pass', () => {
  const { ids, logits_last: last, logits_at: at } = json('session.json');
  const session = load().newSession();
  const tolerance = 2e-4 * maxAbs(last);
  let logits;
  ids.forEach((id, position) => {
    logits = session.append(id);
    const want = at[String(position)];
    if (want) assert.ok(maxDiff(logits, want) <= tolerance, `position ${position}: ${maxDiff(logits, want)}`);
  });
  assert.ok(maxDiff(logits, last) <= tolerance, `last position: ${maxDiff(logits, last)}`);
  assert.equal(session.length, ids.length);
});

test('f16 and q8 checkpoints written by Python decode to the f32 weights', () => {
  const exact = parseCheckpoint(bytes('tiny.mote')).params;
  for (const [file, bound] of [
    ['tiny.f16.mote', (value) => Math.max(2 ** -11 * Math.abs(value), 2 ** -25)],
    // q8: at most half a quantisation step of the row, plus float32 rounding.
    ['tiny.q8.mote', (value, rowMax) => (rowMax / 254) * 1.0001],
  ]) {
    const { config, params } = parseCheckpoint(bytes(file));
    for (const { name, shape } of paramSpec(config)) {
      const want = exact.get(name);
      const got = params.get(name);
      const width = shape.length === 2 ? shape[1] : 0; // 0: a gain vector
      for (let i = 0; i < want.length; i++) {
        const rowMax = width ? maxAbs(want.subarray(i - (i % width), i - (i % width) + width)) : 0;
        // In a q8 file the 1-D tensors are stored as f32 and must be exact.
        const allowed = file.includes('q8') && !width ? 0 : bound(want[i], rowMax);
        const error = Math.abs(got[i] - want[i]);
        assert.ok(error <= allowed, `${file} ${name}[${i}]: error ${error}`);
      }
    }
  }
});
