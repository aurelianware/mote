// Usage counting: efforts cost parts of a message, and messages saved by older versions still count.

import test from 'node:test';
import assert from 'node:assert/strict';

const saved = new Map();
globalThis.localStorage = {
  getItem: (k) => saved.get(k) ?? null, setItem: (k, v) => saved.set(k, String(v)), removeItem: (k) => saved.delete(k),
};
const { EFFORTS, limitReached, recordMessage, usage } = await import('../../web/app/plans.js');

test('the five efforts cost what was decided', () => {
  assert.deepEqual(EFFORTS.map((e) => [e.id, e.cost]), [['low', 0.7], ['medium', 1], ['high', 1.5], ['extra', 2.2], ['max', 3]]);
});

test('effort costs add up, next to old whole messages', () => {
  const now = Date.now();
  saved.set('mote.sent', JSON.stringify([now - 1000, now - 6 * 3600e3, now - 8 * 24 * 3600e3]));
  for (const { cost } of EFFORTS) recordMessage(cost);
  assert.deepEqual(usage(), { window: 9.4, week: 10.4 });
  assert.equal(limitReached(3), 'This effort uses 3 messages and you have 0.6 left. Pick a lower effort.');
  recordMessage(0.7);
  assert.match(limitReached(0.7), /used your 10 messages/);
});

test('low effort stretches the Free limit to 14 messages', () => {
  saved.clear();
  let sent = 0;
  while (!limitReached(0.7)) { recordMessage(0.7); sent++; }
  assert.equal(sent, 14);
});
