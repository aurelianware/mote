// The building blocks of the model besides the linear layers, each next to its hand-written
// derivative: embedding lookup, RMSNorm, rotary position embedding, causal attention, the
// SwiGLU gate and the cross-entropy loss.
//
// Conventions
//  * Activations are row-major Float32Arrays [rows, width] with rows = B * T: row b*T + t is
//    position t of sequence b.
//  * A backward function receives dOut = dLoss/dOutput and produces dLoss/dInput. "dX +="
//    means the function adds to what is already there (that is how the two branches of a
//    residual connection merge); parameter gradients are overwritten.
//  * The same forward functions serve the batched pass (model.js) and the incremental
//    pass (session.js, rows = 1), which is why the two agree to the last bit.

import { addMatMulT, transpose } from './kernels.js';

// ---------------------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------------------

/** X[r, :] = emb[idx[r], :] */
export function embed(X, emb, idx, rows, d) {
  for (let r = 0; r < rows; r++) {
    const src = idx[r] * d, dst = r * d;
    for (let i = 0; i < d; i++) X[dst + i] = emb[src + i];
  }
}

/** A row that was read in the forward pass receives that position's gradient: gEmb[idx[r], :] += dX[r, :] */
export function embedBackward(gEmb, dX, idx, rows, d) {
  for (let r = 0; r < rows; r++) {
    const dst = idx[r] * d, src = r * d;
    for (let i = 0; i < d; i++) gEmb[dst + i] += dX[src + i];
  }
}

// ---------------------------------------------------------------------------------------
// RMSNorm:  y = x * gain * s   with   s = 1 / sqrt(mean(x^2) + eps)
// ---------------------------------------------------------------------------------------

/** Normalises each row of X into Y and keeps s per row in `inv` for the backward pass. */
export function rmsnorm(Y, X, gain, inv, rows, d, eps) {
  for (let r = 0; r < rows; r++) {
    const o = r * d;
    let sumSquares = 0;
    for (let i = 0; i < d; i++) { const x = X[o + i]; sumSquares += x * x; }
    const s = 1 / Math.sqrt(sumSquares / d + eps);
    inv[r] = s;
    for (let i = 0; i < d; i++) Y[o + i] = X[o + i] * gain[i] * s;
  }
}

/**
 * dX += backward(dY), gGain = dLoss/dGain.
 *
 * y_i depends on x_j directly (i = j) and through s, with ds/dx_j = -s^3 x_j / d:
 *     dx_j = s * gain_j * dy_j  -  x_j * (s^3 / d) * sum_i(dy_i * gain_i * x_i)
 *     dgain_i = sum over rows of dy_i * x_i * s
 */
export function rmsnormBackward(dX, gGain, dY, X, gain, inv, rows, d) {
  gGain.fill(0);
  for (let r = 0; r < rows; r++) {
    const o = r * d, s = inv[r];
    let dot = 0;
    for (let i = 0; i < d; i++) {
      const xdy = X[o + i] * dY[o + i];
      gGain[i] += xdy * s;
      dot += xdy * gain[i];
    }
    const pull = (dot * s * s * s) / d;
    for (let i = 0; i < d; i++) dX[o + i] += dY[o + i] * gain[i] * s - X[o + i] * pull;
  }
}

// ---------------------------------------------------------------------------------------
// Rotary position embedding (RoPE)
// ---------------------------------------------------------------------------------------

/**
 * cos and sin of every rotation angle: table[t * half + i] for position t and pair i, with
 * angle = t * base^(-2i / Dh). Angles are computed in float64 and rounded once.
 */
export function ropeTables(maxSeq, Dh, base) {
  const half = Dh / 2;
  const cos = new Float32Array(maxSeq * half), sin = new Float32Array(maxSeq * half);
  for (let i = 0; i < half; i++) {
    const theta = Math.pow(base, (-2 * i) / Dh);
    for (let t = 0; t < maxSeq; t++) {
      cos[t * half + i] = Math.cos(t * theta);
      sin[t * half + i] = Math.sin(t * theta);
    }
  }
  return { cos, sin };
}

/**
 * Rotate, in place, the dimension pairs of one row (H heads of width Dh starting at `off`)
 * by the angles of position `pos`. dir = +1 is the forward rotation. A rotation matrix is
 * orthogonal, so its backward pass is the rotation by the opposite angle: dir = -1.
 */
export function rope(X, off, cos, sin, pos, H, Dh, dir) {
  const half = Dh / 2, table = pos * half;
  for (let h = 0; h < H; h++) {
    const base = off + h * Dh;
    for (let i = 0; i < half; i++) {
      const c = cos[table + i], s = dir * sin[table + i];
      const p = base + 2 * i;
      const a = X[p], b = X[p + 1];
      X[p] = a * c - b * s;
      X[p + 1] = a * s + b * c;
    }
  }
}

/** `rope` for every row of a [B*T, H*Dh] matrix: row b*T + t sits at position t. */
export function ropeRows(X, cos, sin, B, T, H, Dh, dir) {
  const d = H * Dh;
  for (let b = 0; b < B; b++) {
    for (let t = 0; t < T; t++) rope(X, (b * T + t) * d, cos, sin, t, H, Dh, dir);
  }
}

// ---------------------------------------------------------------------------------------
// Causal attention
// ---------------------------------------------------------------------------------------

/**
 * In-place softmax of one row of attention scores: entries [0, n) become
 * softmax(scale * score), entries [n, width) (the future) become 0.
 */
export function softmaxRow(A, off, n, width, scale) {
  let max = A[off];
  for (let u = 1; u < n; u++) if (A[off + u] > max) max = A[off + u];
  let sum = 0;
  for (let u = 0; u < n; u++) {
    const e = Math.exp((A[off + u] - max) * scale);
    A[off + u] = e;
    sum += e;
  }
  const norm = 1 / sum;
  for (let u = 0; u < n; u++) A[off + u] *= norm;
  for (let u = n; u < width; u++) A[off + u] = 0;
}

// Queries are processed four at a time so that the products run through the blocked kernel.
// Queries t0..t0+3 may look at keys 0..t0+3; the few entries of that block that lie in the
// future (key index above the query's own) are computed needlessly and then zeroed.
const QUERY_BLOCK = 4;

/**
 * Causal multi-head attention over a batch.
 *
 *   att[b, h, t, u] = softmax over u <= t of (q_t · k_u) / sqrt(Dh)
 *   O[b*T + t, head h] = sum_u att[b, h, t, u] * v_u
 *
 * Q, K, V, O are [B*T, H*Dh] with head h in columns [h*Dh, (h+1)*Dh); Q and K are already
 * rotated. att is [B, H, T, T] (zero above the diagonal). vT is scratch of size Dh*T.
 */
export function attentionForward(O, att, Q, K, V, vT, B, T, H, Dh) {
  const d = H * Dh, scale = 1 / Math.sqrt(Dh);
  att.fill(0);
  O.fill(0);
  for (let b = 0; b < B; b++) {
    for (let h = 0; h < H; h++) {
      const base = b * T * d + h * Dh;   // row 0 of this (sequence, head) inside Q, K, V and O; row stride d
      const abase = (b * H + h) * T * T; // its T x T attention matrix
      transpose(vT, V, base, d, T, Dh);  // vT[c, u] = v_u[c]: lets "sum over u" run along a row
      for (let t0 = 0; t0 < T; t0 += QUERY_BLOCK) {
        const rows = Math.min(QUERY_BLOCK, T - t0), keys = t0 + rows;
        const arow = abase + t0 * T;
        addMatMulT(att, arow, T, Q, base + t0 * d, d, K, base, d, rows, Dh, keys);   // scores = q · k
        for (let r = 0; r < rows; r++) softmaxRow(att, arow + r * T, t0 + r + 1, keys, scale);
        addMatMulT(O, base + t0 * d, d, att, arow, T, vT, 0, T, rows, keys, Dh);     // out = att · v
      }
    }
  }
}

/**
 * Backward pass of `attentionForward`: from dO to dQ, dK, dV (all overwritten).
 *
 * With P = att and S = the scaled scores, for one (sequence, head):
 *   dP[t, u] = dO_t · v_u
 *   dS[t, u] = P[t, u] * (dP[t, u] - sum_w P[t, w] * dP[t, w])        (softmax)
 *   dQ_t = scale * sum_u dS[t, u] * k_u         dK_u = scale * sum_t dS[t, u] * q_t
 *   dV_u = sum_t P[t, u] * dO_t
 * The sums over t (a column of dS or P) are the "transposed" products, so dS and P are also
 * kept transposed (dST, pT). `s` holds scratch: dS, dST, pT of size T*T and kT, qT, oT of
 * size Dh*T. dST must start zeroed; only its causal entries are ever written.
 */
export function attentionBackward(dQ, dK, dV, dO, att, Q, K, V, s, B, T, H, Dh) {
  const d = H * Dh, scale = 1 / Math.sqrt(Dh);
  const { dS, dST, pT, kT, qT, oT } = s;
  dQ.fill(0);
  dK.fill(0);
  dV.fill(0);
  for (let b = 0; b < B; b++) {
    for (let h = 0; h < H; h++) {
      const base = b * T * d + h * Dh;
      const abase = (b * H + h) * T * T;
      transpose(kT, K, base, d, T, Dh);
      transpose(qT, Q, base, d, T, Dh);
      transpose(oT, dO, base, d, T, Dh);
      transpose(pT, att, abase, T, T, T);  // pT[u, t] = P[t, u]
      dS.fill(0);

      // Query side, four queries at a time (mirrors the forward pass).
      for (let t0 = 0; t0 < T; t0 += QUERY_BLOCK) {
        const rows = Math.min(QUERY_BLOCK, T - t0), keys = t0 + rows;
        const srow = t0 * T;
        addMatMulT(dS, srow, T, dO, base + t0 * d, d, V, base, d, rows, Dh, keys);   // dP = dO · v
        for (let r = 0; r < rows; r++) {
          softmaxRowBackward(dS, srow + r * T, dST, t0 + r, T, att, abase + srow + r * T, keys, scale);
        }
        addMatMulT(dQ, base + t0 * d, d, dS, srow, T, kT, 0, T, rows, keys, Dh);     // dQ = dS · k
      }

      // Key side, four keys at a time. Key u is seen by the queries t >= u only, so the sums
      // start at column u0 of the transposed matrices; entries with t < u are zero anyway.
      for (let u0 = 0; u0 < T; u0 += QUERY_BLOCK) {
        const rows = Math.min(QUERY_BLOCK, T - u0), queries = T - u0;
        const first = u0 * T + u0;
        addMatMulT(dK, base + u0 * d, d, dST, first, T, qT, u0, T, rows, queries, Dh); // dK = dSᵀ · q
        addMatMulT(dV, base + u0 * d, d, pT, first, T, oT, u0, T, rows, queries, Dh);  // dV = Pᵀ · dO
      }
    }
  }
}

/**
 * One row of the softmax backward pass. On entry D[off + u] = dP[t, u]; on exit it holds
 * dLoss/d(q_t · k_u), i.e. dS[t, u] * scale, for u <= t and 0 for the rest of the block.
 * The same numbers are written to column t of the transposed matrix DT.
 */
function softmaxRowBackward(D, off, DT, t, T, P, poff, width, scale) {
  let mean = 0;
  for (let u = 0; u <= t; u++) mean += P[poff + u] * D[off + u];
  for (let u = 0; u <= t; u++) {
    const g = P[poff + u] * (D[off + u] - mean) * scale;
    D[off + u] = g;
    DT[u * T + t] = g;
  }
  for (let u = t + 1; u < width; u++) D[off + u] = 0;
}

// ---------------------------------------------------------------------------------------
// SwiGLU gate:  act = silu(z) * u   with   silu(z) = z * sigmoid(z)
// ---------------------------------------------------------------------------------------

/**
 * Computes act and keeps silu(z) and silu'(z) for the backward pass
 * (silu'(z) = sigmoid(z) * (1 + z * (1 - sigmoid(z)))), so that the exponential is
 * evaluated only once per element.
 */
export function swigluGate(act, silu, dsilu, Z, U, n) {
  for (let i = 0; i < n; i++) {
    const z = Z[i];
    const sigmoid = 1 / (1 + Math.exp(-z));
    const f = z * sigmoid;
    silu[i] = f;
    dsilu[i] = sigmoid * (1 + z * (1 - sigmoid));
    act[i] = f * U[i];
  }
}

/** dZ = dAct * u * silu'(z),  dU = dAct * silu(z). dZ may be the same array as dAct. */
export function swigluGateBackward(dZ, dU, dAct, silu, dsilu, U, n) {
  for (let i = 0; i < n; i++) {
    const g = dAct[i];
    dU[i] = g * silu[i];
    dZ[i] = g * U[i] * dsilu[i];
  }
}

// ---------------------------------------------------------------------------------------
// Cross-entropy
// ---------------------------------------------------------------------------------------

/** Number of supervised positions (target >= 0). */
export function countTargets(targets, rows) {
  let count = 0;
  for (let r = 0; r < rows; r++) if (targets[r] >= 0) count++;
  return count;
}

/**
 * Mean cross-entropy over the supervised rows (target >= 0); 0 if there are none.
 * With `backward`, each row of `logits` is overwritten by dLoss/dlogits:
 * (softmax - onehot(target)) / count for supervised rows, 0 for ignored rows.
 */
export function crossEntropy(logits, targets, rows, V, count, backward) {
  const weight = count > 0 ? 1 / count : 0;
  let total = 0;
  for (let r = 0; r < rows; r++) {
    const o = r * V, target = targets[r];
    if (target < 0) {
      if (backward) logits.fill(0, o, o + V);
      continue;
    }
    let max = logits[o];
    for (let j = 1; j < V; j++) if (logits[o + j] > max) max = logits[o + j];
    const targetLogit = logits[o + target];
    let sum = 0;
    if (backward) {
      for (let j = 0; j < V; j++) {
        const e = Math.exp(logits[o + j] - max);
        logits[o + j] = e;
        sum += e;
      }
      const norm = weight / sum;
      for (let j = 0; j < V; j++) logits[o + j] *= norm;
      logits[o + target] -= weight;
    } else {
      for (let j = 0; j < V; j++) sum += Math.exp(logits[o + j] - max);
    }
    total += Math.log(sum) + max - targetLogit;   // -log softmax(target)
  }
  return total * weight;
}
