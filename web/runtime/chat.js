// The agent loop (SPEC 3): build the context, let the model write one token at a time under
// the output grammar, run its tool calls, apply its notes, and report everything it did.

import { RNG } from '../engine/rng.js';
import { sample, softmax, topTokens } from '../engine/sample.js';
import { MAX_VALUE_CHARS, Memory } from './memory.js';
import { normalize } from './normalize.js';
import { fixSortCopy, runTool } from './tools.js';

const CHARS_FROM = 17;                                 // ids below are special tokens
const MAX_CALLS = 3;
const ASKS_TO_FORGET = /\b(forget|clear|erase|delete|remove|reset|wipe|empty)\b/i;
const CLOSERS = { think: '</think>', call: '</call>', note: '</note>' };
const OPENERS = { '<think>': 'think', '<call>': 'call', '<note>': 'note' };

// How much effort to put into the answer: tokens right after `<bos>[<nocalc>]` (SPEC 3). At low effort the
// model skips its scratchpad. The levels above medium answer as medium does, and then check (doubt.js).
export const EFFORT_FLAGS = { low: ['</think>'], medium: [], high: [], extra: [], max: [] };

/**
 * The prompt `<bos>[<nocalc>][EFFORT]<mem>MEMORY</mem><user>USER<mote>`.
 * `memory` is a Memory or its serialized string; `user` must already be normalized.
 */
export function buildContext(tokenizer, { memory, calculator = true, user, effort = 'medium' }) {
  const id = (token) => tokenizer.id(token);
  const notebook = typeof memory === 'string' ? memory : memory.serialize();
  return [
    id('<bos>'), ...(calculator ? [] : [id('<nocalc>')]), ...EFFORT_FLAGS[effort].map(id),
    id('<mem>'), ...tokenizer.encodeText(notebook), id('</mem>'),
    id('<user>'), ...tokenizer.encodeText(user), id('<mote>'),
  ];
}

/** Which tokens the model may write: state is 'top', 'think', 'call' or 'note'. */
export function allowedMask(tokenizer, state) {
  const mask = new Uint8Array(tokenizer.vocabSize);
  mask.fill(1, CHARS_FROM);
  const extra = state === 'top' ? ['<think>', '<call>', '<note>', '<eot>'] : [CLOSERS[state]];
  for (const token of extra) mask[tokenizer.id(token)] = 1;
  return mask;
}

function argmax(logits, mask) {
  let best = -1;
  for (let i = 0; i < logits.length; i++) if (mask[i] && (best < 0 || logits[i] > logits[best])) best = i;
  return best;
}

export class Chat {
  constructor({ model, tokenizer, memory = new Memory(), seed = 1 }) {
    this.model = model;
    this.tokenizer = tokenizer;
    this.memory = memory;
    this.rng = new RNG(seed);
    this.lastSession = null;                           // the Session of the last turn (for the inspector)
    this.lastIds = [];                                 // every token id of the last turn
    this._masks = Object.fromEntries(['top', 'think', 'call', 'note'].map((s) => [s, allowedMask(tokenizer, s)]));
    const only = (ok) => this._masks.note.map((allowed, id) => (allowed && ok(tokenizer.token(id)) ? 1 : 0));
    this._noteValue = only((t) => t === '</note>' || /^[A-Za-z0-9 '-]$/.test(t));
    this._noteEnd = only((t) => t === '</note>');
  }

  /**
   * Answer one message. A synchronous generator of events: 'context', then 'token' for every
   * generated token (with 'tool' after a call and 'note' after a note), and finally 'done'.
   * See SPEC 9 for the fields.
   */
  *respond(userText, {
    temperature = 0.8, topP = 0.9, topK = 0, calculator = true, maxNewTokens = 320, now = undefined,
    tool = undefined, record = true, effort = 'medium',
  } = {}) {
    const { model, tokenizer, memory, rng } = this;
    const maxSeq = model.config.max_seq;
    const user = normalize(userText);
    const ids = buildContext(tokenizer, { memory, calculator, user, effort });
    const session = model.newSession({ recordAttention: record, recordResiduals: record });
    this.lastSession = session;
    this.lastIds = ids;

    let logits = null;
    for (const id of ids.slice(0, maxSeq)) logits = session.append(id);
    yield { type: 'context', ids: ids.slice(), user };

    const thinks = [], calls = [], notes = [];
    let answer = '', raw = '', buffer = '', state = 'top', tokens = 0, reason = null;

    while (reason === null) {
      if (tokens >= maxNewTokens) { reason = 'max_tokens'; break; }
      if (ids.length >= maxSeq) { reason = 'context'; break; }

      let mask = this._masks[state];
      if (state === 'note' && buffer.includes('=')) {  // never let a value run on past what the notebook can hold
        mask = buffer.length - buffer.indexOf('=') > MAX_VALUE_CHARS ? this._noteEnd : this._noteValue;
      }
      const greedy = state !== 'top' || !(temperature > 0);
      const id = greedy ? argmax(logits, mask) : sample(logits, { temperature, topK, topP, rng, mask });
      const probs = softmax(logits, 1);
      const text = tokenizer.token(id);
      const isChar = id >= CHARS_FROM;
      yield {
        type: 'token', id, text, span: isChar ? (state === 'top' ? 'text' : state) : 'tag', index: ids.length,
        p: probs[id], top: topTokens(probs, 5).map((t) => ({ id: t.id, text: tokenizer.token(t.id), p: t.p })), greedy,
      };
      ids.push(id);
      tokens++;
      raw += text;

      let injected = [];
      if (isChar) {
        if (state === 'top') answer += text;
        else buffer += text;
      } else if (text === '<eot>') {
        reason = 'eot';
        break;
      } else if (state === 'top') {
        if (text === '<call>' && calls.length >= MAX_CALLS) { reason = 'max_calls'; break; }
        state = OPENERS[text];
        buffer = '';
      } else {                                         // the closing tag of the open span
        if (state === 'think') {
          thinks.push(buffer);
        } else if (state === 'note') {
          // Erasing needs the user to ask for it: a tiny model can mistake "do you remember me?" for "forget me".
          const outcome = buffer.endsWith('=') && !ASKS_TO_FORGET.test(user)
            ? { ok: false, op: 'invalid' } : memory.apply(buffer);
          notes.push({ text: buffer, ...outcome });
          yield { type: 'note', text: buffer, ...outcome };
        } else {
          const colon = buffer.indexOf(':');
          const name = colon < 0 ? buffer : buffer.slice(0, colon);
          let arg = colon < 0 ? '' : buffer.slice(colon + 1);
          if (name === 'sort') {
            arg = fixSortCopy(arg, user);
            buffer = `sort:${arg}`;
          }
          let result = tool?.(name, arg, buffer);
          if (result === undefined) {
            const u = name === 'rand' ? rng.next() : 0;
            result = runTool(buffer, { now: now ?? new Date(), u, calculator });
          }
          injected = [tokenizer.id('<result>'), ...tokenizer.encodeText(result), tokenizer.id('</result>')];
          calls.push({ call: buffer, name, arg, result });
          yield { type: 'tool', call: buffer, name, arg, result, ids: injected };
          raw += `<result>${result}</result>`;
        }
        state = 'top';
      }

      for (const next of [id, ...injected]) {
        if (next !== id) {
          if (ids.length >= maxSeq) { reason = 'context'; break; }
          ids.push(next);
        }
        logits = session.append(next);
      }
    }

    yield { type: 'done', reason, answer, raw, thinks, calls, notes, tokens };
  }
}
