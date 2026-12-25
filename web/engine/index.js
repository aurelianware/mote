// Mote's engine: a small transformer, from scratch, in plain JavaScript.
// Zero dependencies; the same files run in browsers, Web Workers and Node.
//
//   rng.js         seeded random numbers (mulberry32)
//   tokenizer.js   character-level tokenizer
//   checkpoint.js  the .mote file format (f32 / f16 / q8) and base64 helpers
//   config.js      model configuration and the canonical parameter list
//   kernels.js     the matrix-product kernels every hot loop runs through
//   ops.js         RMSNorm, RoPE, attention, SwiGLU, cross-entropy, each with its derivative
//   model.js       Mote: batched forward pass and manual backpropagation
//   session.js     Session: token-by-token inference with a KV cache
//   sample.js      softmax, top tokens, temperature / top-k / top-p sampling
//   trainer.js     AdamW, gradient clipping, learning-rate schedule

export { RNG } from './rng.js';
export { Tokenizer } from './tokenizer.js';
export { parseCheckpoint, serializeCheckpoint, base64ToBuffer, bufferToBase64 } from './checkpoint.js';
export { paramSpec, Mote, Session } from './model.js';
export { softmax, topTokens, sample } from './sample.js';
export { AdamW, clipGradNorm, lrSchedule } from './trainer.js';
