// The numeric kernels: the only place in the engine where multiply-adds happen in bulk.
//
// ONE PRODUCT SHAPE
// Every large product in a transformer can be phrased as "rows of X dotted with rows of W":
//
//     Y[r, o] += sum_i X[r, i] * W[o, i]            (Y += X · Wᵀ)
//
// A linear layer y = W x over a batch is exactly this. Whenever the math wants columns
// instead (the backward pass does: dX = dY · W and dW = dYᵀ · X), the caller transposes the
// operand first with `transpose` and then calls the same kernel. Copying a matrix costs one
// load and one store per element; the product costs `width` multiply-adds per element, so
// the copies are noise, and every hot loop in the engine ends up being this one.
//
// WHY THE LOOPS LOOK THE WAY THEY DO
// JavaScript engines do not vectorise, and every typed-array read pays for a bounds check
// and a float32 -> float64 conversion. The reads, not the arithmetic, are the cost. So:
//
//  * Register blocking. The main loop takes four rows of X and two rows of W at once and
//    keeps the eight running sums in local variables: 6 loads feed 8 multiply-adds, where a
//    plain dot product needs 2 loads per multiply-add. (Larger blocks were measured and are
//    slower: the JIT runs out of machine registers and starts spilling the sums to memory.)
//    The eight sums are also independent addition chains, so the CPU can overlap them
//    instead of waiting for one long chain of additions.
//  * `| 0` on every index. It tells the JIT that offsets are 32-bit integers; without it each
//    `offset + i` carries an overflow check. This alone is worth about 1.5x.
//  * Range masks in the single-row kernel. There every multiply-add needs a read of its own,
//    so the index arithmetic matters even more. `& 0xffffff` on the sizes and `& 0xfffffff`
//    on the offsets change no value that can occur, but they prove to the JIT that every
//    index is a small non-negative integer, and it then drops the sign extension in front of
//    each read as well (80 machine instructions per 8 multiply-adds instead of 95). Measured:
//    25% more tokens per second. The same change makes the blocked kernel slightly slower,
//    which is why the two loops are written differently. Nothing here was guessed: each form
//    is the fastest of the variants that were timed.
//  * All operands are rows: memory is walked strictly forward, so caches and prefetchers
//    are happy without any explicit cache blocking.
//  * Sums are accumulated in float64 (JS numbers) and rounded to float32 once, on the final
//    store. That is slightly more accurate than float32 arithmetic and costs nothing.
//  * The kernels accumulate (`+=`) instead of assigning. That makes residual connections
//    (x += W·h) and summed gradients free; callers that want a plain product zero Y first.
//
// Matrices are addressed BLAS-style as (array, offset, stride): row r starts at
// offset + r * stride. That is what lets the same kernel run on a sub-block such as "the
// keys of head 2 in batch row 5" without copying it out first.
//
// Y must not overlap X or W.

/**
 * Y[r, o] += sum_i X[r, i] * W[o, i]   for r < n, o < nout, i < nin.
 *
 * @param {Float32Array} Y  output rows:  Y[yo + r * ys + o]
 * @param {Float32Array} X  left rows:    X[xo + r * xs + i]
 * @param {Float32Array} W  right rows:   W[wo + o * ws + i]
 */
export function addMatMulT(Y, yo, ys, X, xo, xs, W, wo, ws, n, nin, nout) {
  const blockedRows = n - (n % 4);
  const pairedCols = nout - (nout % 2);
  let r = 0;
  for (; r < blockedRows; r += 4) {
    const x0 = (xo + r * xs) | 0, x1 = (x0 + xs) | 0, x2 = (x1 + xs) | 0, x3 = (x2 + xs) | 0;
    const y0 = (yo + r * ys) | 0, y1 = (y0 + ys) | 0, y2 = (y1 + ys) | 0, y3 = (y2 + ys) | 0;
    let o = 0;
    for (; o < pairedCols; o += 2) {
      const w0 = (wo + o * ws) | 0, w1 = (w0 + ws) | 0;
      let s00 = Y[y0 + o], s01 = Y[y0 + o + 1];
      let s10 = Y[y1 + o], s11 = Y[y1 + o + 1];
      let s20 = Y[y2 + o], s21 = Y[y2 + o + 1];
      let s30 = Y[y3 + o], s31 = Y[y3 + o + 1];
      for (let i = 0; i < nin; i = (i + 1) | 0) {
        const a = W[(w0 + i) | 0], b = W[(w1 + i) | 0];
        let x = X[(x0 + i) | 0]; s00 += x * a; s01 += x * b;
        x = X[(x1 + i) | 0]; s10 += x * a; s11 += x * b;
        x = X[(x2 + i) | 0]; s20 += x * a; s21 += x * b;
        x = X[(x3 + i) | 0]; s30 += x * a; s31 += x * b;
      }
      Y[y0 + o] = s00; Y[y0 + o + 1] = s01;
      Y[y1 + o] = s10; Y[y1 + o + 1] = s11;
      Y[y2 + o] = s20; Y[y2 + o + 1] = s21;
      Y[y3 + o] = s30; Y[y3 + o + 1] = s31;
    }
    if (o < nout) {
      // Odd number of W rows: the last one meets the four X rows on its own.
      const w0 = (wo + o * ws) | 0;
      let s0 = Y[y0 + o], s1 = Y[y1 + o], s2 = Y[y2 + o], s3 = Y[y3 + o];
      for (let i = 0; i < nin; i = (i + 1) | 0) {
        const a = W[(w0 + i) | 0];
        s0 += X[(x0 + i) | 0] * a;
        s1 += X[(x1 + i) | 0] * a;
        s2 += X[(x2 + i) | 0] * a;
        s3 += X[(x3 + i) | 0] * a;
      }
      Y[y0 + o] = s0; Y[y1 + o] = s1; Y[y2 + o] = s2; Y[y3 + o] = s3;
    }
  }
  // Up to three leftover rows of X.
  for (; r < n; r++) addMatVec(Y, yo + r * ys, X, xo + r * xs, W, wo, ws, nin, nout);
}

/**
 * The single-row case, y += W · x:   Y[yo + o] += sum_i X[xo + i] * W[wo + o * ws + i].
 *
 * This is the workhorse of token-by-token inference, where there is only one row of X and
 * so nothing to share between rows. Each weight must be read once per token no matter what;
 * the best one can do is share the reads of x, here across eight rows of W at a time. The
 * index `p` steps from one row of W to the next.
 *
 * Requires nin and ws below 2^24 and all offsets below 2^28 (see the note on range masks).
 */
export function addMatVec(Y, yo, X, xo, W, wo, ws, nin, nout) {
  nin = nin & 0xffffff;
  ws = ws & 0xffffff;
  xo = xo & 0xfffffff;
  const blockedCols = nout - (nout % 8);
  let o = 0;
  for (; o < blockedCols; o += 8) {
    const w0 = (wo + o * ws) & 0xfffffff;
    const y = (yo + o) | 0;
    let s0 = Y[y], s1 = Y[y + 1], s2 = Y[y + 2], s3 = Y[y + 3];
    let s4 = Y[y + 4], s5 = Y[y + 5], s6 = Y[y + 6], s7 = Y[y + 7];
    for (let i = 0; i < nin; i++) {
      const x = X[xo + i];
      let p = w0 + i;
      s0 += x * W[p]; p += ws;
      s1 += x * W[p]; p += ws;
      s2 += x * W[p]; p += ws;
      s3 += x * W[p]; p += ws;
      s4 += x * W[p]; p += ws;
      s5 += x * W[p]; p += ws;
      s6 += x * W[p]; p += ws;
      s7 += x * W[p];
    }
    Y[y] = s0; Y[y + 1] = s1; Y[y + 2] = s2; Y[y + 3] = s3;
    Y[y + 4] = s4; Y[y + 5] = s5; Y[y + 6] = s6; Y[y + 7] = s7;
  }
  // Up to seven leftover rows of W.
  for (; o < nout; o++) {
    const w = (wo + o * ws) | 0;
    let s = Y[yo + o];
    for (let i = 0; i < nin; i = (i + 1) | 0) s += X[(xo + i) | 0] * W[(w + i) | 0];
    Y[yo + o] = s;
  }
}

/**
 * D = Sᵀ for a rows x cols block of S:   D[c * rows + r] = S[so + r * ss + c].
 * D is written densely from index 0 as a cols x rows matrix. Four source rows are read
 * side by side, so the four values written per column land next to each other.
 */
export function transpose(D, S, so, ss, rows, cols) {
  const blockedRows = rows - (rows % 4);
  let r = 0;
  for (; r < blockedRows; r += 4) {
    const s0 = (so + r * ss) | 0, s1 = (s0 + ss) | 0, s2 = (s1 + ss) | 0, s3 = (s2 + ss) | 0;
    for (let c = 0, d = r; c < cols; c = (c + 1) | 0, d = (d + rows) | 0) {
      D[d] = S[(s0 + c) | 0];
      D[(d + 1) | 0] = S[(s1 + c) | 0];
      D[(d + 2) | 0] = S[(s2 + c) | 0];
      D[(d + 3) | 0] = S[(s3 + c) | 0];
    }
  }
  for (; r < rows; r++) {
    const s = (so + r * ss) | 0;
    for (let c = 0, d = r; c < cols; c = (c + 1) | 0, d = (d + rows) | 0) D[d] = S[(s + c) | 0];
  }
}
