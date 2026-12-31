// "Am I sure?": which replies get a warning at the higher efforts.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { isDoubtful } from '../../web/runtime/index.js';

const written = (...ps) => ps.map((p) => ({ type: 'token', p }));

test('each effort above medium is harder to please', () => {
  const flagged = (p) => ['low', 'medium', 'high', 'extra', 'max'].filter((e) => isDoubtful(written(1, p, 1), '4*7 = 21.', e));
  assert.deepEqual(flagged(0.95), []);
  assert.deepEqual(flagged(0.8), ['max']);
  assert.deepEqual(flagged(0.6), ['extra', 'max']);
  assert.deepEqual(flagged(0.4), ['high', 'extra', 'max']);
});

test('free choices and honest "I don\'t know" replies are never doubted', () => {
  for (const answer of ['Hi there!', 'Hello, Sam!', 'I saw an egg today.', 'Once a sleepy fox lived in a tower.', "I don't know what zib means yet."]) {
    assert.equal(isDoubtful(written(0.1), answer, 'max'), false, answer);
  }
  assert.equal(isDoubtful(written(0.1), 'Hi there! 5 is bigger.', 'max'), true);
});
