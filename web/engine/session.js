// Incremental inference with a KV cache.
//
// Generating token t with the batched forward pass would recompute positions 0..t-1 every
// time. But in a causal transformer nothing at an earlier position depends on a later one,
// so the only things position t needs from the past are the keys and values that each
// attention layer has already computed. A Session keeps those and runs the network for one
// new position per `append`: the cost per token is one row of each linear layer plus an
// attention scan over the cache, instead of a full forward pass over the whole context.
//
// The math is the same as in model.js and the same functions are used, summing in the same
// order, so the logits agree with Mote.forward to the last bit.
//
// Cache layout, per layer:
//   keys    [head][position][Dh]   one row per position: the scores are "every cached key
//                                  row dotted with the query", a matrix-vector product
//   values  [head][Dh][position]   transposed, one row per feature: the output is "every
//                                  feature row dotted with the attention weights", the same
//                                  matrix-vector product (see kernels.js: rows are cheap)

import { addMatVec } from './kernels.js';
import { rmsnorm, rope, softmaxRow } from './ops.js';

export class Session {
  /** Use `model.newSession(options)`. */
  constructor(model, { recordAttention = false, recordResiduals = false } = {}) {
    const { vocab_size: V, d_model: d, n_layer: L, n_head: H, mlp_hidden: h, max_seq: maxSeq } = model.config;
    this._model = model;

    /** Number of tokens appended so far. */
    this.length = 0;
    /** If recorded: attention[i] = Float32Array(L*H*(i+1)), layout [layer][head][source 0..i]; else null. */
    this.attention = recordAttention ? [] : null;
    /** If recorded: residuals[i] = Float32Array((L+1)*d): the stream entering block 0, then after each block; else null. */
    this.residuals = recordResiduals ? [] : null;

    this._keys = [];
    this._values = [];
    for (let l = 0; l < L; l++) {
      this._keys.push(new Float32Array(maxSeq * d));
      this._values.push(new Float32Array(maxSeq * d));
    }
    // Scratch for one position.
    this._x = new Float32Array(d);          // residual stream
    this._n = new Float32Array(d);          // normalised stream
    this._inv = new Float32Array(1);        // RMSNorm scale (unused here, the op records it)
    this._q = new Float32Array(d);
    this._k = new Float32Array(d);
    this._v = new Float32Array(d);
    this._o = new Float32Array(d);          // attention output
    this._att = new Float32Array(maxSeq);   // scores, then weights, of one head
    this._gate = new Float32Array(h);
    this._up = new Float32Array(h);
    this._logits = new Float32Array(V);
  }

  /**
   * Feed one token and return the logits for the next one.
   * @param {number} id token id
   * @returns {Float32Array} V logits. The buffer is reused by the next call: copy it to keep it.
   */
  append(id) {
    const model = this._model;
    const { vocab_size: V, d_model: d, n_layer: L, n_head: H, mlp_hidden: h, max_seq: maxSeq, norm_eps: eps } = model.config;
    const t = this.length;
    if (t >= maxSeq) throw new RangeError(`the context is full (max_seq = ${maxSeq})`);
    if (!Number.isInteger(id) || id < 0 || id >= V) throw new RangeError(`${id} is not a token id (0..${V - 1})`);

    const Dh = d / H, scale = 1 / Math.sqrt(Dh), seen = t + 1;
    const { cos, sin } = model._rope;
    const x = this._x, n = this._n, inv = this._inv, q = this._q, k = this._k, v = this._v, o = this._o;
    const att = this._att, gate = this._gate, up = this._up, logits = this._logits;
    const attentionRecord = this.attention !== null ? new Float32Array(L * H * seen) : null;
    const residualRecord = this.residuals !== null ? new Float32Array((L + 1) * d) : null;

    const emb = model._emb;
    for (let i = 0; i < d; i++) x[i] = emb[id * d + i];
    if (residualRecord !== null) residualRecord.set(x);

    for (let l = 0; l < L; l++) {
      const w = model._blocks[l], keys = this._keys[l], values = this._values[l];

      // Attention branch.
      rmsnorm(n, x, w.n1, inv, 1, d, eps);
      q.fill(0); addMatVec(q, 0, n, 0, w.wq, 0, d, d, d);
      k.fill(0); addMatVec(k, 0, n, 0, w.wk, 0, d, d, d);
      v.fill(0); addMatVec(v, 0, n, 0, w.wv, 0, d, d, d);
      rope(q, 0, cos, sin, t, H, Dh, 1);
      rope(k, 0, cos, sin, t, H, Dh, 1);
      o.fill(0);
      for (let j = 0; j < H; j++) {
        const head = j * Dh;
        // Remember this position: its key as a row, its value as a column.
        const keyRows = j * maxSeq * Dh, valueRows = head * maxSeq;
        for (let c = 0; c < Dh; c++) {
          keys[keyRows + t * Dh + c] = k[head + c];
          values[valueRows + c * maxSeq + t] = v[head + c];
        }
        att.fill(0, 0, seen);
        addMatVec(att, 0, q, head, keys, keyRows, Dh, Dh, seen);         // scores[u] = q · k_u
        softmaxRow(att, 0, seen, seen, scale);
        if (attentionRecord !== null) attentionRecord.set(att.subarray(0, seen), (l * H + j) * seen);
        addMatVec(o, head, att, 0, values, valueRows, maxSeq, seen, Dh); // out = sum_u att[u] * v_u
      }
      addMatVec(x, 0, o, 0, w.wo, 0, d, d, d);                           // x += wo·o

      // MLP branch.
      rmsnorm(n, x, w.n2, inv, 1, d, eps);
      gate.fill(0); addMatVec(gate, 0, n, 0, w.wg, 0, d, d, h);
      up.fill(0); addMatVec(up, 0, n, 0, w.wu, 0, d, d, h);
      for (let i = 0; i < h; i++) {
        const z = gate[i];
        gate[i] = z * (1 / (1 + Math.exp(-z))) * up[i];                  // silu(z) * up
      }
      addMatVec(x, 0, gate, 0, w.wd, 0, h, h, d);                        // x += wd·act
      if (residualRecord !== null) residualRecord.set(x, (l + 1) * d);
    }

    rmsnorm(n, x, model._nf, inv, 1, d, eps);
    logits.fill(0); addMatVec(logits, 0, n, 0, emb, 0, d, d, V);

    if (attentionRecord !== null) this.attention.push(attentionRecord);
    if (residualRecord !== null) this.residuals.push(residualRecord);
    this.length = seen;
    return logits;
  }

  /**
   * The "logit lens": what the model would predict if `vec` (a d-vector, for example one
   * slice of a recorded residual) were the final residual stream. Applies the final norm
   * and the unembedding. Returns a new Float32Array(V).
   */
  logitsFromResidual(vec) {
    const { vocab_size: V, d_model: d, norm_eps: eps } = this._model.config;
    if (vec.length !== d) throw new RangeError(`expected a vector of ${d} numbers, got ${vec.length}`);
    const normed = new Float32Array(d), out = new Float32Array(V);
    rmsnorm(normed, vec, this._model._nf, this._inv, 1, d, eps);
    addMatVec(out, 0, normed, 0, this._model._emb, 0, d, d, V);
    return out;
  }

  /** Forget positions >= n; the next `append` continues at position n. */
  truncate(n) {
    if (!Number.isInteger(n) || n < 0 || n > this.length) {
      throw new RangeError(`cannot truncate a session of length ${this.length} to ${n}`);
    }
    this.length = n;
    // The cache needs no clearing: entries beyond `length` are never read and get overwritten.
    if (this.attention !== null) this.attention.length = n;
    if (this.residuals !== null) this.residuals.length = n;
  }
}
