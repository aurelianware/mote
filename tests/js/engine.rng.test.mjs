// RNG: mulberry32 known answers, determinism, and the derived distributions.
//
//   node --test tests/js/engine.rng.test.mjs

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { RNG } from '../../web/engine/index.js';

// mulberry32 as it is usually published (Tommy Ettinger, public domain): the oracle.
function mulberry32(a) {
  return function () {
    let t = (a += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// First outputs as uint32, cross-checked with an arbitrary-precision implementation.
const KNOWN = new Map([
  [0, [1144304738, 1416247, 958946056, 627933444]],
  [1, [2693262067, 11749833, 2265367787, 4213581821]],
  [42, [2581720956, 1925393290, 3661312704, 2876485805]],
  [0xffffffff, [3850105811, 813802916, 3073704848, 4054706436]],
]);

test('next() reproduces the mulberry32 known answers', () => {
  for (const [seed, expected] of KNOWN) {
    const rng = new RNG(seed);
    assert.deepEqual(expected.map(() => rng.next() * 4294967296), expected, `seed ${seed}`);
  }
});

test('next() follows the reference implementation for a long stretch', () => {
  for (const seed of [0, 7, 123456789, 0x80000000, 0xfffffffe]) {
    const rng = new RNG(seed), reference = mulberry32(seed);
    for (let i = 0; i < 20000; i++) assert.equal(rng.next(), reference(), `seed ${seed}, draw ${i}`);
  }
});

test('the seed is a uint32: other numbers are truncated to one', () => {
  const first = (seed) => new RNG(seed).next();
  assert.equal(first(2 ** 32 + 5), first(5));
  assert.equal(first(-1), first(0xffffffff));
  assert.equal(first(3.9), first(3));
  assert.equal(new RNG().next(), first(0));
});

test('next() stays in [0, 1) and equal seeds give equal streams', () => {
  const a = new RNG(99), b = new RNG(99), c = new RNG(100);
  let differs = false;
  for (let i = 0; i < 50000; i++) {
    const u = a.next();
    assert.ok(u >= 0 && u < 1);
    assert.equal(u, b.next());
    if (u !== c.next()) differs = true;
  }
  assert.ok(differs, 'different seeds give different streams');
});

test('int(n) is floor(next() * n): in range, and uniform', () => {
  const a = new RNG(5), b = new RNG(5);
  for (let i = 0; i < 1000; i++) assert.equal(a.int(10), Math.floor(b.next() * 10));

  const rng = new RNG(2024), n = 7, draws = 70000, counts = new Array(n).fill(0);
  for (let i = 0; i < draws; i++) {
    const k = rng.int(n);
    assert.ok(Number.isInteger(k) && k >= 0 && k < n);
    counts[k]++;
  }
  // Each count is binomial(70000, 1/7): mean 10000, standard deviation 93.
  for (const count of counts) assert.ok(Math.abs(count - draws / n) < 5 * 93, `counts ${counts}`);
  assert.equal(new RNG(1).int(1), 0);
});

test('normal() has the moments of a standard normal and uses two uniforms per call', () => {
  const rng = new RNG(31337), n = 200000;
  let sum = 0, sum2 = 0, sum3 = 0, sum4 = 0, beyond2 = 0;
  for (let i = 0; i < n; i++) {
    const z = rng.normal();
    assert.ok(Number.isFinite(z));
    sum += z; sum2 += z * z; sum3 += z ** 3; sum4 += z ** 4;
    if (Math.abs(z) > 2) beyond2++;
  }
  const mean = sum / n, variance = sum2 / n - mean * mean;
  assert.ok(Math.abs(mean) < 0.01, `mean ${mean}`);
  assert.ok(Math.abs(variance - 1) < 0.02, `variance ${variance}`);
  assert.ok(Math.abs(sum3 / n) < 0.05, `third moment ${sum3 / n}`);
  assert.ok(Math.abs(sum4 / n - 3) < 0.1, `fourth moment ${sum4 / n}`);
  assert.ok(Math.abs(beyond2 / n - 0.0455) < 0.003, `P(|z| > 2) = ${beyond2 / n}`);

  // Box-Muller from two consecutive uniforms; nothing is cached between calls.
  const a = new RNG(8), b = new RNG(8);
  for (let i = 0; i < 100; i++) {
    const u1 = b.next(), u2 = b.next();
    assert.equal(a.normal(), Math.sqrt(-2 * Math.log(1 - u1)) * Math.cos(2 * Math.PI * u2));
  }
});
