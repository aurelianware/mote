// The held-out exam (SPEC 11): the same questions Python set aside and never trained on,
// marked in the browser with greedy decoding and scripted tool results.

import { Chat } from './chat.js';
import { Memory } from './memory.js';

/**
 * Run one case. `deps` is {model, tokenizer}.
 * @returns {{pass: boolean, raw: string, reason: string}}
 */
export function runCase({ model, tokenizer }, testCase) {
  const chat = new Chat({ model, tokenizer, memory: new Memory(testCase.mem) });
  const results = [...testCase.results];
  let unscripted = false;
  const tool = () => {
    if (results.length === 0) {
      unscripted = true;                               // a call nobody expected: the case fails
      return 'error:tool';
    }
    return results.shift();
  };
  let done = null;
  const options = { temperature: 0, calculator: testCase.calc, tool, record: false };
  for (const event of chat.respond(testCase.user, options)) if (event.type === 'done') done = event;
  const matches = testCase.pattern
    ? new RegExp(`^(?:${testCase.pattern})$`).test(done.raw)
    : testCase.accept.includes(done.raw);
  return { pass: matches && !unscripted, raw: done.raw, reason: done.reason };
}

/**
 * Run many cases. `onProgress(done, total, {testCase, result})` is called after each.
 * @returns {{passed: number, total: number, bySkill: Object<string, {passed: number, total: number}>}}
 */
export function runExam(deps, cases, onProgress) {
  const bySkill = {};
  let passed = 0;
  cases.forEach((testCase, i) => {
    const result = runCase(deps, testCase);
    const tally = (bySkill[testCase.skill] ??= { passed: 0, total: 0 });
    tally.total++;
    if (result.pass) {
      tally.passed++;
      passed++;
    }
    onProgress?.(i + 1, cases.length, { testCase, result });
  });
  return { passed, total: cases.length, bySkill };
}
