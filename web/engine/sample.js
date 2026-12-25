// Turning logits into a token (SPEC 6.4).

/**
 * Probabilities softmax(logits / temperature) as a new Float32Array.
 * A temperature <= 0 gives the limit: all the mass on the largest logit (lowest id on ties).
 */
export function softmax(logits, temperature = 1) {
  const n = logits.length;
  const probs = new Float32Array(n);
  let best = 0;
  for (let i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
  if (!(temperature > 0)) {
    probs[best] = 1;
    return probs;
  }
  const max = logits[best];     // subtracting the maximum keeps exp() from overflowing
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp((logits[i] - max) / temperature);
    probs[i] = e;
    sum += e;
  }
  for (let i = 0; i < n; i++) probs[i] /= sum;
  return probs;
}

/** The k most probable tokens as [{id, p}], sorted by p descending (ties: lower id first). */
export function topTokens(probs, k) {
  const limit = Math.min(k, probs.length);
  const top = [];
  if (limit <= 0) return top;
  for (let id = 0; id < probs.length; id++) {
    const p = probs[id];
    if (top.length === limit && !(p > top[limit - 1].p)) continue;
    // Insert below every entry that is at least as probable: earlier (lower) ids win ties.
    let pos = top.length;
    while (pos > 0 && top[pos - 1].p < p) pos--;
    top.splice(pos, 0, { id, p });
    if (top.length > limit) top.pop();
  }
  return top;
}

/**
 * Choose a token id from logits.
 *
 * 1. Tokens with mask[id] == 0 are removed.
 * 2. temperature <= 0: the allowed token with the highest logit (ties: lowest id).
 * 3. Otherwise the candidates are ranked by logit / temperature, descending (ties: lower id
 *    first). topK > 0 keeps the first topK. After the softmax, 0 < topP < 1 keeps the
 *    shortest prefix of the ranking whose probability mass reaches topP. One uniform number
 *    from `rng` then picks a token by walking the kept tokens in ranking order.
 *
 * Ranking by logit is ranking by probability (the softmax is monotonic). The walk always
 * follows the ranking, with or without topK / topP, so a seed gives the same token whether
 * or not a filter happens to be switched on but inactive.
 *
 * @param {ArrayLike<number>} logits
 * @param {{temperature?: number, topK?: number, topP?: number, rng?: {next(): number}, mask?: ArrayLike<number>|null}} options
 * @returns {number} token id
 */
export function sample(logits, { temperature = 1, topK = 0, topP = 1, rng, mask = null } = {}) {
  const ranked = [];
  for (let id = 0; id < logits.length; id++) {
    if (mask === null || mask[id]) ranked.push(id);
  }
  if (ranked.length === 0) throw new Error('sample: the mask allows no token');

  if (!(temperature > 0)) {
    let best = ranked[0];
    for (const id of ranked) if (logits[id] > logits[best]) best = id;
    return best;
  }
  if (!rng) throw new TypeError('sample: an rng is required when temperature > 0');

  ranked.sort((a, b) => logits[b] - logits[a] || a - b);
  if (topK > 0 && topK < ranked.length) ranked.length = topK;

  // Unnormalised probabilities of the candidates, in ranking order.
  const weights = new Float64Array(ranked.length);
  const max = logits[ranked[0]];
  let total = 0;
  for (let j = 0; j < ranked.length; j++) {
    weights[j] = Math.exp((logits[ranked[j]] - max) / temperature);
    total += weights[j];
  }

  let kept = ranked.length;
  if (topP > 0 && topP < 1) {
    let mass = 0;
    kept = 0;
    while (kept < ranked.length && mass < topP * total) mass += weights[kept++];
    total = mass;   // renormalise over the nucleus
  }

  const target = rng.next() * total;
  let cumulative = 0;
  for (let j = 0; j < kept; j++) {
    cumulative += weights[j];
    if (target < cumulative) return ranked[j];
  }
  return ranked[kept - 1];   // reachable only through floating-point rounding
}
