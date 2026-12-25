// Optimisation: AdamW, gradient clipping and the learning-rate schedule (SPEC 6.3).

import { paramSpec } from './config.js';

/**
 * AdamW with decoupled weight decay, PyTorch semantics. At step t (1-based), for every
 * parameter p with gradient g:
 *
 *     p -= lr * wd * p                      (matrices only; RMSNorm gains are not decayed)
 *     m = b1 * m + (1 - b1) * g
 *     v = b2 * v + (1 - b2) * g^2
 *     p -= lr * (m / (1 - b1^t)) / (sqrt(v / (1 - b2^t)) + eps)
 */
export class AdamW {
  /**
   * @param {{config: object, params: Map<string, Float32Array>}} model the parameters are updated in place
   */
  constructor(model, { lr = 1e-3, beta1 = 0.9, beta2 = 0.95, eps = 1e-8, weightDecay = 0.1 } = {}) {
    this.lr = lr;
    this.beta1 = beta1;
    this.beta2 = beta2;
    this.eps = eps;
    this.weightDecay = weightDecay;
    /** Number of steps taken so far. */
    this.t = 0;
    this._slots = paramSpec(model.config).map(({ name, shape }) => {
      const param = model.params.get(name);
      return {
        name,
        param,
        decay: shape.length === 2,
        m: new Float32Array(param.length),   // running mean of the gradient
        v: new Float32Array(param.length),   // running mean of its square
      };
    });
  }

  /**
   * Apply one update.
   * @param {Map<string, Float32Array>} grads gradients under the canonical names (as returned by lossAndGrad)
   * @param {number} lr learning rate for this step (pass the scheduled value; defaults to the constructor's)
   */
  step(grads, lr = this.lr) {
    const t = ++this.t;
    const { beta1, beta2, eps } = this;
    const stepSize = lr / (1 - Math.pow(beta1, t));              // lr with the bias correction of m folded in
    const vScale = 1 / Math.sqrt(1 - Math.pow(beta2, t));        // sqrt(v / (1 - b2^t)) = sqrt(v) * vScale
    for (const slot of this._slots) {
      const grad = grads.get(slot.name);
      if (grad === undefined || grad.length !== slot.param.length) throw new Error(`AdamW.step: no gradient for ${slot.name}`);
      const keep = slot.decay ? 1 - lr * this.weightDecay : 1;
      adamUpdate(slot.param, grad, slot.m, slot.v, keep, stepSize, vScale, beta1, beta2, eps);
    }
  }
}

function adamUpdate(param, grad, m, v, keep, stepSize, vScale, beta1, beta2, eps) {
  for (let i = 0; i < param.length; i++) {
    const g = grad[i];
    const mi = beta1 * m[i] + (1 - beta1) * g;
    const vi = beta2 * v[i] + (1 - beta2) * g * g;
    m[i] = mi;
    v[i] = vi;
    param[i] = param[i] * keep - (stepSize * mi) / (Math.sqrt(vi) * vScale + eps);
  }
}

/**
 * Clip the gradients to a global L2 norm of at most `maxNorm` (scales all tensors in place
 * by the same factor) and return the norm before clipping.
 */
export function clipGradNorm(grads, maxNorm) {
  let sumSquares = 0;
  for (const grad of grads.values()) {
    for (let i = 0; i < grad.length; i++) sumSquares += grad[i] * grad[i];
  }
  const norm = Math.sqrt(sumSquares);
  if (norm > maxNorm) {
    const scale = maxNorm / norm;
    for (const grad of grads.values()) {
      for (let i = 0; i < grad.length; i++) grad[i] *= scale;
    }
  }
  return norm;
}

/**
 * Learning rate at `step` (0-based): linear warmup from 0 to `peak` over `warmup` steps,
 * then cosine decay to `minRatio * peak` at step `total`, constant afterwards.
 */
export function lrSchedule(step, { peak, warmup, total, minRatio = 0.1 }) {
  if (step < warmup) return (peak * step) / warmup;
  const progress = Math.min(1, (step - warmup) / Math.max(1, total - warmup));
  const floor = minRatio * peak;
  return floor + 0.5 * (peak - floor) * (1 + Math.cos(Math.PI * progress));
}
