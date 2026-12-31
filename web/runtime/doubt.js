// "Am I sure?" (SPEC 9): the higher efforts look back over a reply for the character Mote was least sure
// of. A small model that is wrong usually hesitated somewhere, so a low probability is a good warning.

import { FREE_REPLIES } from './free-replies.js';

/** How sure Mote must be of every character, per effort. Low and medium do not check. */
export const SURE_ENOUGH = { low: 0, medium: 0, high: 0.5, extra: 0.7, max: 0.9 };

const FREE = new RegExp(`^(?:${FREE_REPLIES.join('|')})$`);
const ADMITS = /^(?:I don't know|I can only|That's too)/;

/**
 * Whether the reply deserves a warning. `events` are the turn's events and `answer` its visible text.
 * Replies that were a free choice (a joke, a greeting) or already admit defeat are never doubted.
 */
export function isDoubtful(events, answer, effort) {
  const bar = SURE_ENOUGH[effort];
  if (!bar || ADMITS.test(answer) || FREE.test(answer)) return false;
  return events.some((e) => e.type === 'token' && e.p < bar);
}
