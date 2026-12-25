// Benchmark of the JavaScript engine.
//
//   node tools/bench-engine.mjs
//
// (a) Inference: tokens per second of Session.append for the shipped configuration with
//     random weights over a 300-token context, with and without recording.
// (b) Training: steps and tokens per second of a full training step (lossAndGrad, gradient
//     clipping, AdamW) for the model sizes of the in-browser lab.
//
// Timings are medians over several runs; the best run is shown too, because on a shared
// machine the median includes whatever else was running.

import os from 'node:os';
import { Mote, RNG, AdamW, clipGradNorm } from '../web/engine/index.js';

const SHIPPED = { vocab_size: 113, d_model: 128, n_layer: 6, n_head: 4, mlp_hidden: 352, max_seq: 512 };
const CONTEXT = 300;
const LAB = [
  { d_model: 48, n_layer: 2, n_head: 2, mlp_hidden: 128, T: 32, B: 32 },
  { d_model: 64, n_layer: 2, n_head: 4, mlp_hidden: 176, T: 32, B: 32 },
  { d_model: 96, n_layer: 3, n_head: 4, mlp_hidden: 256, T: 48, B: 16 },
];

const median = (values) => values.slice().sort((a, b) => a - b)[Math.floor(values.length / 2)];
const best = (values) => Math.min(...values);

/** Milliseconds per pass of `CONTEXT` appends, for several passes. */
function timeInference(model, ids, options, passes) {
  const session = model.newSession(options);
  const times = [];
  for (let pass = -1; pass < passes; pass++) {   // pass -1 warms up the JIT
    session.truncate(0);
    const start = performance.now();
    for (let i = 0; i < ids.length; i++) session.append(ids[i]);
    if (pass >= 0) times.push(performance.now() - start);
  }
  return times;
}

function benchInference() {
  const model = Mote.init(SHIPPED, 1);
  const rng = new RNG(2);
  const ids = Int32Array.from({ length: CONTEXT }, () => 17 + rng.int(SHIPPED.vocab_size - 17));
  console.log(`Inference: Session.append, shipped config (d=128, 6 layers, 4 heads, hidden=352, ${model.numParams().toLocaleString('en-US')} parameters),`);
  console.log(`random weights, ${CONTEXT}-token context\n`);
  const variants = [
    ['recording off', {}],
    ['recording attention + residuals', { recordAttention: true, recordResiduals: true }],
  ];
  for (const [label, options] of variants) {
    const times = timeInference(model, ids, options, 5);
    const perSecond = (ms) => (CONTEXT / ms) * 1000;
    console.log(`  ${label.padEnd(34)}${perSecond(median(times)).toFixed(0).padStart(6)} tokens/s`
      + `   (${(median(times) / CONTEXT).toFixed(2)} ms/token; best run ${perSecond(best(times)).toFixed(0)} tokens/s)`);
  }
}

function benchTraining() {
  console.log('\nTraining: lossAndGrad + clipGradNorm + AdamW.step on a random batch (V=113)\n');
  console.log(`  ${'config'.padEnd(40)}${'steps/s'.padStart(9)}${'tokens/s'.padStart(10)}${'ms/step'.padStart(10)}${'best steps/s'.padStart(14)}${'params'.padStart(10)}`);
  for (const { B, T, ...shape } of LAB) {
    const config = { vocab_size: 113, max_seq: 64, ...shape };
    const model = Mote.init(config, 1);
    const optimizer = new AdamW(model, { lr: 1e-3 });
    const rng = new RNG(3);
    const idx = Int32Array.from({ length: B * T }, () => rng.int(config.vocab_size));
    const targets = Int32Array.from({ length: B * T }, () => rng.int(config.vocab_size));
    const step = () => {
      const { grads } = model.lossAndGrad(idx, targets, B, T);
      clipGradNorm(grads, 1);
      optimizer.step(grads);
    };
    for (let i = 0; i < 3; i++) step();          // warm up the JIT and allocate the workspace
    const times = [];
    const deadline = performance.now() + 3000;
    while (times.length < 8 || (performance.now() < deadline && times.length < 200)) {
      const start = performance.now();
      step();
      times.push(performance.now() - start);
    }
    const ms = median(times);
    const label = `d=${shape.d_model} L=${shape.n_layer} H=${shape.n_head} hidden=${shape.mlp_hidden} T=${T} B=${B}`;
    console.log(`  ${label.padEnd(40)}${(1000 / ms).toFixed(2).padStart(9)}${((1000 / ms) * B * T).toFixed(0).padStart(10)}`
      + `${ms.toFixed(1).padStart(10)}${(1000 / best(times)).toFixed(2).padStart(14)}${model.numParams().toLocaleString('en-US').padStart(10)}`);
  }
}

const cpu = os.cpus()[0]?.model ?? 'unknown CPU';
console.log(`Mote engine benchmark: Node ${process.version}, ${cpu} (${os.cpus().length} cores),`
  + ` load average ${os.loadavg()[0].toFixed(2)} at start\n`);
benchInference();
benchTraining();
