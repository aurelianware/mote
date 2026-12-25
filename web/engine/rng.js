// Seeded random numbers: mulberry32 (SPEC 6.4).
//
// The whole state is one uint32, so a seed reproduces a run exactly on every machine,
// and the generator is trivial to port (the arithmetic is plain 32-bit wrap-around).

const TWO_PI = 2 * Math.PI;

export class RNG {
  /** @param {number} seed any number; it is truncated to a uint32 */
  constructor(seed = 0) {
    this.state = seed >>> 0;
  }

  /** Uniform float in [0, 1) with 32 bits of resolution. */
  next() {
    // `| 0` keeps the state an exact 32-bit integer; without it the sum would
    // silently lose precision once it grew past 2^53.
    let t = (this.state = (this.state + 0x6d2b79f5) | 0);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** Uniform integer in 0..n-1. */
  int(n) {
    return Math.floor(this.next() * n);
  }

  /**
   * Standard normal variate (Box-Muller). Each call consumes exactly two uniforms and
   * keeps no hidden state, so the stream stays easy to reason about when calls are mixed.
   */
  normal() {
    const radius = Math.sqrt(-2 * Math.log(1 - this.next())); // 1 - u is in (0, 1]: the log is finite
    return radius * Math.cos(TWO_PI * this.next());
  }
}
