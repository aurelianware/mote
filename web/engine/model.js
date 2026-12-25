// The Mote transformer (SPEC section 6): batched forward pass and hand-written backward pass.
//
//     x = emb[idx]
//     for each block:
//         a = rmsnorm(x, n1)
//         q, k, v = a·wqᵀ, a·wkᵀ, a·wvᵀ            split into heads; RoPE on q and k
//         x = x + causal_attention(q, k, v)·woᵀ
//         m = rmsnorm(x, n2)
//         x = x + (silu(m·wgᵀ) * (m·wuᵀ))·wdᵀ
//     logits = rmsnorm(x, nf)·embᵀ                  (the output layer is the embedding, tied)
//
// There is no autograd here. `lossAndGrad` runs the forward pass, keeps every intermediate
// result, and then walks the same steps backwards, applying the derivative of each one
// (ops.js holds the operations with their derivatives, kernels.js the matrix products).
//
// Memory: all buffers live in a workspace that is allocated once per (B, T) shape and then
// reused, so a training loop produces no garbage. The model keeps one workspace for
// inference and one for training (the most recent shape of each).

import { RNG } from './rng.js';
import { normalizeConfig, paramSpec, shapeSize } from './config.js';
import { addMatMulT, transpose } from './kernels.js';
import {
  embed, embedBackward, rmsnorm, rmsnormBackward, ropeTables, ropeRows,
  attentionForward, attentionBackward, swigluGate, swigluGateBackward,
  countTargets, crossEntropy,
} from './ops.js';
import { Session } from './session.js';

export { paramSpec } from './config.js';
export { Session } from './session.js';

const INIT_STD = 0.02;

/** Y[n, nout] += X[n, nin] · W[nout, nin]ᵀ for densely stored matrices. */
function linear(Y, X, W, n, nin, nout) {
  addMatMulT(Y, 0, nout, X, 0, nin, W, 0, nin, n, nin, nout);
}

/**
 * Backward pass of the linear layer Y = X·Wᵀ (n rows, W is [nout, nin]) given dY:
 *
 *     gW  = dYᵀ·X     (overwritten)
 *     dX += dY·W
 *
 * Both products pair columns, so each gets a transposed operand and then runs through the
 * same rows-times-rows kernel as the forward pass. `xT` must already hold Xᵀ ([nin, n]):
 * layers that share an input (wq/wk/wv and wg/wu) transpose it once.
 */
function linearBackward(gW, dX, dY, W, xT, ws, n, nin, nout) {
  transpose(ws.yT, dY, 0, nout, n, nout);
  gW.fill(0);
  addMatMulT(gW, 0, nin, ws.yT, 0, n, xT, 0, n, nout, n, nin);
  transpose(ws.wT, W, 0, nin, nout, nin);
  addMatMulT(dX, 0, nin, dY, 0, nout, ws.wT, 0, nout, n, nout, nin);
}

/**
 * All buffers for one (B, T) shape.
 *
 * For training every block needs its own record of activations, because the backward pass
 * reads them again. For inference one record is shared by all blocks and the residual
 * stream is updated in place, which keeps the memory independent of the depth.
 */
function createWorkspace(config, B, T, training) {
  const { vocab_size: V, d_model: d, n_layer: L, n_head: H, mlp_hidden: h } = config;
  const N = B * T, Dh = d / H;
  const rowsOf = (width) => new Float32Array(N * width);

  const ws = {
    B, T,
    x0: rowsOf(d),              // embedded tokens: the residual stream entering block 0
    layers: [],
    xFinal: null,               // residual stream leaving the last block (set by the forward pass)
    hf: rowsOf(d),              // final RMSNorm output
    rf: new Float32Array(N),    // ... and its per-row scale
    logits: rowsOf(V),
    z: rowsOf(h),               // gate pre-activation (only needed until the gate is applied)
    vT: new Float32Array(Dh * T),
  };
  const record = (xmid, xout) => ({
    r1: new Float32Array(N), a: rowsOf(d),                  // first norm: scale, output
    q: rowsOf(d), k: rowsOf(d), v: rowsOf(d),               // projections (q and k rotated)
    att: new Float32Array(B * H * T * T),                   // attention weights [B, H, T, T]
    o: rowsOf(d),                                           // attention output, heads side by side
    xmid,                                                   // stream after the attention branch
    r2: new Float32Array(N), m: rowsOf(d),                  // second norm: scale, output
    up: rowsOf(h), silu: rowsOf(h), dsilu: rowsOf(h),       // SwiGLU: up projection, silu(z), silu'(z)
    act: rowsOf(h),                                         // silu(z) * up
    xout,                                                   // stream after the MLP branch
  });

  if (!training) {
    const shared = record(ws.x0, ws.x0);
    for (let l = 0; l < L; l++) ws.layers.push(shared);
    return ws;
  }

  for (let l = 0; l < L; l++) ws.layers.push(record(rowsOf(d), rowsOf(d)));
  Object.assign(ws, {
    dx: rowsOf(d),                                  // dLoss/d(residual stream), updated block by block
    dn: rowsOf(d),                                  // dLoss/d(output of a norm)
    dO: rowsOf(d), dQ: rowsOf(d), dK: rowsOf(d), dV: rowsOf(d),
    dz: rowsOf(h), du: rowsOf(h),                   // dLoss/d(gate), dLoss/d(up)
    xT: rowsOf(Math.max(d, h)),                     // transposed layer input
    yT: rowsOf(Math.max(d, h, V)),                  // transposed output gradient
    wT: new Float32Array(Math.max(V, h, d) * d),    // transposed weight matrix
    attention: {
      dS: new Float32Array(T * T), dST: new Float32Array(T * T), pT: new Float32Array(T * T),
      kT: new Float32Array(Dh * T), qT: new Float32Array(Dh * T), oT: new Float32Array(Dh * T),
    },
  });
  return ws;
}

export class Mote {
  /**
   * @param {object} config SPEC section 6 config (snake_case keys)
   * @param {Map<string, Float32Array>} params canonical name -> weights. The arrays are used
   *   as they are (not copied) and captured here once: update them in place (as AdamW does)
   *   rather than replacing them in the Map.
   */
  constructor(config, params) {
    this.config = normalizeConfig(config);
    if (!(params instanceof Map)) throw new TypeError('params must be a Map of canonical name -> Float32Array');
    this.params = new Map();
    for (const { name, shape } of paramSpec(this.config)) {
      const data = params.get(name);
      if (!(data instanceof Float32Array) || data.length !== shapeSize(shape)) {
        throw new Error(`parameter ${name} must be a Float32Array of shape [${shape}]`);
      }
      this.params.set(name, data);
    }

    // Direct references to the weights, so that no hot path goes through the Map.
    const { d_model: d, n_layer: L, n_head: H, max_seq: maxSeq, rope_base: ropeBase } = this.config;
    this._emb = this.params.get('emb');
    this._nf = this.params.get('nf');
    this._blocks = [];
    for (let l = 0; l < L; l++) this._blocks.push(blockTensors(this.params, l));
    this._rope = ropeTables(maxSeq, d / H, ropeBase);

    this._inference = null;   // workspaces, created on first use
    this._training = null;
    this._grads = null;       // gradient Map and per-block references into it, created on first use
    this._gradBlocks = null;
  }

  /** A randomly initialised model (SPEC 6.1), reproducible from `seed`. */
  static init(config, seed) {
    const cfg = normalizeConfig(config);
    const rng = new RNG(seed);
    const residualStd = INIT_STD / Math.sqrt(2 * cfg.n_layer);
    const params = new Map();
    for (const { name, shape } of paramSpec(cfg)) {
      const data = new Float32Array(shapeSize(shape));
      if (shape.length === 1) {
        data.fill(1);                                         // RMSNorm gains
      } else {
        // The two matrices that write into the residual stream start smaller, so that the
        // stream's variance does not grow with depth at the start of training.
        const std = name.endsWith('.wo') || name.endsWith('.wd') ? residualStd : INIT_STD;
        for (let i = 0; i < data.length; i++) data[i] = rng.normal() * std;
      }
      params.set(name, data);
    }
    return new Mote(cfg, params);
  }

  /** Number of scalar parameters (the tied embedding counts once). */
  numParams() {
    let n = 0;
    for (const data of this.params.values()) n += data.length;
    return n;
  }

  /**
   * Logits for a batch of token ids.
   * @param {Int32Array} idx B*T token ids, sequence after sequence
   * @returns {{logits: Float32Array, attention?: Float32Array[]}} logits [B, T, V]; with
   *   `attention: true` also the attention weights of every layer, each [B, H, T, T].
   *   All returned arrays are fresh copies.
   */
  forward(idx, B, T, { attention = false } = {}) {
    this._checkBatch(idx, null, B, T);
    const ws = this._workspace(B, T, false);
    const maps = attention ? [] : null;
    this._forward(ws, idx, maps);
    const logits = ws.logits.slice();
    return attention ? { logits, attention: maps } : { logits };
  }

  /**
   * Mean cross-entropy over the supervised positions, without gradients (about a third of
   * the cost of `lossAndGrad`; meant for validation).
   * @returns {{loss: number, count: number}}
   */
  loss(idx, targets, B, T) {
    this._checkBatch(idx, targets, B, T);
    const ws = this._workspace(B, T, false);
    this._forward(ws, idx, null);
    const count = countTargets(targets, B * T);
    return { loss: crossEntropy(ws.logits, targets, B * T, this.config.vocab_size, count, false), count };
  }

  /**
   * Loss and its gradient with respect to every parameter.
   * @param {Int32Array} idx B*T token ids
   * @param {Int32Array} targets B*T target ids; a negative target (-1) marks an unsupervised position
   * @returns {{loss: number, count: number, grads: Map<string, Float32Array>}} mean
   *   cross-entropy over the `count` supervised positions (0 if there are none) and
   *   dLoss/dParameter under the canonical names. The Map and its arrays belong to the model
   *   and are overwritten by the next call: copy what you need to keep.
   */
  lossAndGrad(idx, targets, B, T) {
    this._checkBatch(idx, targets, B, T);
    const ws = this._workspace(B, T, true);
    this._forward(ws, idx, null);
    const count = countTargets(targets, B * T);
    const loss = crossEntropy(ws.logits, targets, B * T, this.config.vocab_size, count, true);
    this._backward(ws, idx);   // ws.logits now holds dLoss/dlogits
    return { loss, count, grads: this._grads };
  }

  /** Start an incremental (token by token) inference session with a KV cache. */
  newSession({ recordAttention = false, recordResiduals = false } = {}) {
    return new Session(this, { recordAttention, recordResiduals });
  }

  // -------------------------------------------------------------------------------------

  _checkBatch(idx, targets, B, T) {
    const { vocab_size: V, max_seq: maxSeq } = this.config;
    if (!Number.isInteger(B) || !Number.isInteger(T) || B < 1 || T < 1) {
      throw new RangeError(`B and T must be positive integers, got B=${B}, T=${T}`);
    }
    if (T > maxSeq) throw new RangeError(`sequence length ${T} exceeds max_seq=${maxSeq}`);
    const N = B * T;
    if (idx.length !== N) throw new RangeError(`idx has ${idx.length} entries, expected B*T = ${N}`);
    for (let i = 0; i < N; i++) {
      const id = idx[i];
      if (!(id >= 0 && id < V) || id !== Math.floor(id)) throw new RangeError(`idx[${i}] = ${id} is not a token id (0..${V - 1})`);
    }
    if (targets === null) return;
    if (targets.length !== N) throw new RangeError(`targets has ${targets.length} entries, expected B*T = ${N}`);
    for (let i = 0; i < N; i++) {
      const target = targets[i];
      if (!(target < V) || target !== Math.floor(target)) throw new RangeError(`targets[${i}] = ${target} is not a token id or -1`);
    }
  }

  _workspace(B, T, training) {
    const slot = training ? '_training' : '_inference';
    const current = this[slot];
    if (current !== null && current.B === B && current.T === T) return current;
    return (this[slot] = createWorkspace(this.config, B, T, training));
  }

  /** Forward pass into `ws`, up to and including the logits. Appends a copy of each layer's attention to `maps` if given. */
  _forward(ws, idx, maps) {
    const { vocab_size: V, d_model: d, n_layer: L, n_head: H, mlp_hidden: h, norm_eps: eps } = this.config;
    const { B, T } = ws, N = B * T, Dh = d / H;
    const { cos, sin } = this._rope;

    embed(ws.x0, this._emb, idx, N, d);
    let x = ws.x0;
    for (let l = 0; l < L; l++) {
      const w = this._blocks[l], a = ws.layers[l];

      // Attention branch.
      rmsnorm(a.a, x, w.n1, a.r1, N, d, eps);
      a.q.fill(0); linear(a.q, a.a, w.wq, N, d, d);
      a.k.fill(0); linear(a.k, a.a, w.wk, N, d, d);
      a.v.fill(0); linear(a.v, a.a, w.wv, N, d, d);
      ropeRows(a.q, cos, sin, B, T, H, Dh, 1);
      ropeRows(a.k, cos, sin, B, T, H, Dh, 1);
      attentionForward(a.o, a.att, a.q, a.k, a.v, ws.vT, B, T, H, Dh);
      if (maps !== null) maps.push(a.att.slice());
      if (a.xmid !== x) a.xmid.set(x);
      linear(a.xmid, a.o, w.wo, N, d, d);               // xmid = x + o·woᵀ

      // MLP branch.
      rmsnorm(a.m, a.xmid, w.n2, a.r2, N, d, eps);
      ws.z.fill(0); linear(ws.z, a.m, w.wg, N, d, h);
      a.up.fill(0); linear(a.up, a.m, w.wu, N, d, h);
      swigluGate(a.act, a.silu, a.dsilu, ws.z, a.up, N * h);
      if (a.xout !== a.xmid) a.xout.set(a.xmid);
      linear(a.xout, a.act, w.wd, N, h, d);             // xout = xmid + act·wdᵀ
      x = a.xout;
    }
    ws.xFinal = x;
    rmsnorm(ws.hf, x, this._nf, ws.rf, N, d, eps);
    ws.logits.fill(0); linear(ws.logits, ws.hf, this._emb, N, d, V);
  }

  /**
   * Backward pass: the forward pass in reverse. On entry ws.logits holds dLoss/dlogits.
   * `dx` carries dLoss/d(residual stream) down through the blocks; each branch adds its
   * contribution to it, which is all a residual connection needs.
   */
  _backward(ws, idx) {
    const { vocab_size: V, d_model: d, n_layer: L, n_head: H, mlp_hidden: h } = this.config;
    const { B, T, dx, dn, dO, dQ, dK, dV, dz, du, xT } = ws, N = B * T, Dh = d / H;
    const { cos, sin } = this._rope;
    const grads = this._gradients();

    // logits = hf·embᵀ
    transpose(xT, ws.hf, 0, d, N, d);
    dn.fill(0);
    linearBackward(grads.emb, dn, ws.logits, this._emb, xT, ws, N, d, V);
    // hf = rmsnorm(xFinal, nf)
    dx.fill(0);
    rmsnormBackward(dx, grads.nf, dn, ws.xFinal, this._nf, ws.rf, N, d);

    for (let l = L - 1; l >= 0; l--) {
      const w = this._blocks[l], g = grads.blocks[l], a = ws.layers[l];
      const xin = l === 0 ? ws.x0 : ws.layers[l - 1].xout;

      // MLP branch: xout = xmid + act·wdᵀ, act = silu(m·wgᵀ) * (m·wuᵀ), m = rmsnorm(xmid, n2)
      transpose(xT, a.act, 0, h, N, h);
      dz.fill(0);
      linearBackward(g.wd, dz, dx, w.wd, xT, ws, N, h, d);        // dz = dLoss/dact for now
      swigluGateBackward(dz, du, dz, a.silu, a.dsilu, a.up, N * h);
      transpose(xT, a.m, 0, d, N, d);
      dn.fill(0);
      linearBackward(g.wg, dn, dz, w.wg, xT, ws, N, d, h);
      linearBackward(g.wu, dn, du, w.wu, xT, ws, N, d, h);
      rmsnormBackward(dx, g.n2, dn, a.xmid, w.n2, a.r2, N, d);     // dx is now dLoss/dxmid

      // Attention branch: xmid = xin + o·woᵀ, o = attention(q, k, v), a = rmsnorm(xin, n1)
      transpose(xT, a.o, 0, d, N, d);
      dO.fill(0);
      linearBackward(g.wo, dO, dx, w.wo, xT, ws, N, d, d);
      attentionBackward(dQ, dK, dV, dO, a.att, a.q, a.k, a.v, ws.attention, B, T, H, Dh);
      ropeRows(dQ, cos, sin, B, T, H, Dh, -1);
      ropeRows(dK, cos, sin, B, T, H, Dh, -1);
      transpose(xT, a.a, 0, d, N, d);
      dn.fill(0);
      linearBackward(g.wq, dn, dQ, w.wq, xT, ws, N, d, d);
      linearBackward(g.wk, dn, dK, w.wk, xT, ws, N, d, d);
      linearBackward(g.wv, dn, dV, w.wv, xT, ws, N, d, d);
      rmsnormBackward(dx, g.n1, dn, xin, w.n1, a.r1, N, d);        // dx is now dLoss/dxin
    }

    // x0 = emb[idx]: the embedding collects a second gradient, on top of the output layer's.
    embedBackward(grads.emb, dx, idx, N, d);
  }

  /** The gradient buffers, allocated on first use: {emb, nf, blocks[]} referencing the arrays of this._grads. */
  _gradients() {
    if (this._grads === null) {
      this._grads = new Map();
      for (const [name, data] of this.params) this._grads.set(name, new Float32Array(data.length));
      this._gradBlocks = {
        emb: this._grads.get('emb'),
        nf: this._grads.get('nf'),
        blocks: this._blocks.map((_, l) => blockTensors(this._grads, l)),
      };
    }
    return this._gradBlocks;
  }
}

/** The nine tensors of block `l`, looked up once by their canonical names. */
function blockTensors(tensors, l) {
  const get = (suffix) => tensors.get(`b${l}.${suffix}`);
  return {
    n1: get('n1'), wq: get('wq'), wk: get('wk'), wv: get('wv'), wo: get('wo'),
    n2: get('n2'), wg: get('wg'), wu: get('wu'), wd: get('wd'),
  };
}
