// Model configuration and the canonical parameter list (SPEC section 6).
//
// A config is a plain object with the snake_case keys used in checkpoint headers:
//   { vocab_size, d_model, n_layer, n_head, mlp_hidden, max_seq, rope_base, norm_eps }

const INTEGER_KEYS = ['vocab_size', 'd_model', 'n_layer', 'n_head', 'mlp_hidden', 'max_seq'];
const FLOAT_DEFAULTS = { rope_base: 10000, norm_eps: 1e-5 };

/**
 * Validate a config and return a frozen copy with exactly the eight keys of the SPEC.
 * `rope_base` and `norm_eps` may be omitted and take their SPEC defaults.
 */
export function normalizeConfig(config) {
  if (config === null || typeof config !== 'object') throw new TypeError('config must be an object');
  const out = {};
  for (const key of INTEGER_KEYS) {
    const value = config[key];
    if (!Number.isInteger(value) || value < 1) {
      throw new RangeError(`config.${key} must be a positive integer, got ${value}`);
    }
    out[key] = value;
  }
  for (const [key, fallback] of Object.entries(FLOAT_DEFAULTS)) {
    const value = config[key] ?? fallback;
    if (!(typeof value === 'number' && value > 0 && Number.isFinite(value))) {
      throw new RangeError(`config.${key} must be a positive number, got ${value}`);
    }
    out[key] = value;
  }
  if (out.d_model % out.n_head !== 0) {
    throw new RangeError(`d_model=${out.d_model} is not divisible by n_head=${out.n_head}`);
  }
  if ((out.d_model / out.n_head) % 2 !== 0) {
    throw new RangeError(`d_model / n_head = ${out.d_model / out.n_head} must be even: RoPE rotates pairs of dimensions`);
  }
  return Object.freeze(out);
}

/**
 * Canonical tensor names and shapes, in canonical order (SPEC 6.1).
 * Matrices are [out, in] (y = W x), stored row-major.
 */
export function paramSpec(config) {
  const { vocab_size: V, d_model: d, n_layer: L, mlp_hidden: h } = normalizeConfig(config);
  const spec = [{ name: 'emb', shape: [V, d] }];
  for (let l = 0; l < L; l++) {
    spec.push(
      { name: `b${l}.n1`, shape: [d] },    // RMSNorm gain before attention
      { name: `b${l}.wq`, shape: [d, d] },
      { name: `b${l}.wk`, shape: [d, d] },
      { name: `b${l}.wv`, shape: [d, d] },
      { name: `b${l}.wo`, shape: [d, d] },
      { name: `b${l}.n2`, shape: [d] },    // RMSNorm gain before the MLP
      { name: `b${l}.wg`, shape: [h, d] }, // SwiGLU gate projection
      { name: `b${l}.wu`, shape: [h, d] }, // SwiGLU up projection
      { name: `b${l}.wd`, shape: [d, h] }, // SwiGLU down projection
    );
  }
  spec.push({ name: 'nf', shape: [d] });   // final RMSNorm gain
  return spec;
}

/** Number of scalars in a tensor of the given shape. */
export function shapeSize(shape) {
  let n = 1;
  for (const dim of shape) n *= dim;
  return n;
}
