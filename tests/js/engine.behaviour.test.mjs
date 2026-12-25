// Engine behaviour that PyTorch parity does not cover: sampling, the training helpers,
// checkpoint writing, sessions, and whether training actually learns.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  AdamW, Mote, RNG, base64ToBuffer, bufferToBase64, clipGradNorm, lrSchedule, parseCheckpoint,
  sample, serializeCheckpoint, softmax, topTokens,
} from '../../web/engine/index.js';

const MICRO = { vocab_size: 12, d_model: 16, n_layer: 2, n_head: 2, mlp_hidden: 24, max_seq: 32, rope_base: 10000, norm_eps: 1e-5 };
const close = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) <= eps, `${a} is not within ${eps} of ${b}`);

test('greedy, masked, top-k and top-p sampling follow SPEC 6.4', () => {
  const logits = Float32Array.from([1, 3, 3, 0.5]);
  const rng = new RNG(1);
  assert.equal(sample(logits, { temperature: 0, rng }), 1, 'ties go to the lowest id');
  assert.equal(sample(logits, { temperature: 0, rng, mask: Uint8Array.from([1, 0, 0, 1]) }), 0);
  for (let i = 0; i < 200; i++) {
    assert.ok([1, 2].includes(sample(logits, { temperature: 1, topK: 2, rng })));
    assert.equal(sample(logits, { temperature: 1, topK: 1, rng }), 1);
    assert.equal(sample(logits, { temperature: 1, topP: 0.01, rng }), 1);
    assert.equal(sample(logits, { temperature: 1, rng, mask: Uint8Array.from([0, 0, 0, 1]) }), 3);
  }
});

test('sampled frequencies match the softmax, and a seed reproduces them', () => {
  const logits = Float32Array.from([0, 1, 2]);
  const probabilities = softmax(logits);
  const run = () => {
    const rng = new RNG(42);
    return Array.from({ length: 20000 }, () => sample(logits, { temperature: 1, rng }));
  };
  const draws = run();
  assert.deepEqual(draws, run());
  probabilities.forEach((p, id) => close(draws.filter((d) => d === id).length / draws.length, p, 0.01));
  assert.deepEqual(topTokens(probabilities, 2).map((t) => t.id), [2, 1]);
});

test('learning-rate schedule: linear warm-up, then cosine to the floor', () => {
  const options = { peak: 1, warmup: 10, total: 110, minRatio: 0.1 };
  assert.equal(lrSchedule(0, options), 0);
  close(lrSchedule(5, options), 0.5);
  close(lrSchedule(10, options), 1);
  close(lrSchedule(60, options), 0.55);
  close(lrSchedule(110, options), 0.1);
});

test('gradient clipping rescales to the requested global norm and reports the old one', () => {
  const grads = new Map([['a', Float32Array.from([3, 0])], ['b', Float32Array.from([4])]]);
  close(clipGradNorm(grads, 1), 5);
  close(grads.get('a')[0], 0.6);
  close(grads.get('b')[0], 0.8);
  close(clipGradNorm(grads, 10), 1);
  close(grads.get('b')[0], 0.8);
});

test('checkpoints survive a round trip through every dtype and the base64 wrapper', () => {
  const model = Mote.init(MICRO, 5);
  const vocab = Array.from({ length: MICRO.vocab_size }, (_, i) => `t${i}`);
  const exact = model.params;
  for (const [dtype, tolerance] of [['f32', 0], ['f16', 1e-3], ['q8', 1e-2]]) {
    const buffer = serializeCheckpoint({ config: MICRO, vocab, params: exact, meta: { note: dtype } }, dtype);
    const restored = parseCheckpoint(base64ToBuffer(bufferToBase64(buffer)));
    assert.deepEqual(restored.config, MICRO);
    assert.deepEqual(restored.vocab, vocab);
    assert.equal(restored.meta.note, dtype);
    for (const [name, want] of exact) {
      const got = restored.params.get(name);
      const scale = want.reduce((m, x) => Math.max(m, Math.abs(x)), 1e-12);
      want.forEach((value, i) => assert.ok(Math.abs(got[i] - value) <= tolerance * scale, `${dtype} ${name}[${i}]`));
    }
  }
});

test('a session matches the full forward pass and can be rewound', () => {
  const model = Mote.init(MICRO, 9);
  const ids = [1, 4, 7, 2, 2, 9, 11, 0, 5];
  const full = model.forward(Int32Array.from(ids), 1, ids.length).logits;
  const at = (t) => full.subarray(t * MICRO.vocab_size, (t + 1) * MICRO.vocab_size);
  const session = model.newSession();
  ids.forEach((id, t) => session.append(id).forEach((x, v) => close(x, at(t)[v], 1e-5)));
  session.truncate(4);
  assert.equal(session.length, 4);
  session.append(ids[4]).forEach((x, v) => close(x, at(4)[v], 1e-5));
});

test('training a micro model on a fixed batch drives the loss towards zero', () => {
  const model = Mote.init(MICRO, 3);
  const optimizer = new AdamW(model, { lr: 0.02, weightDecay: 0 });
  const B = 2;
  const T = 8;
  const rng = new RNG(4);
  const idx = Int32Array.from({ length: B * T }, () => rng.int(MICRO.vocab_size));
  const targets = Int32Array.from({ length: B * T }, () => rng.int(MICRO.vocab_size));
  const first = model.lossAndGrad(idx, targets, B, T).loss;
  let loss = first;
  for (let step = 0; step < 250; step++) {
    const result = model.lossAndGrad(idx, targets, B, T);
    loss = result.loss;
    clipGradNorm(result.grads, 1);
    optimizer.step(result.grads);
  }
  assert.ok(first > 2 && loss < 0.05, `loss went from ${first} to ${loss}`);
});
