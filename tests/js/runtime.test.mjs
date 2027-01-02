// The agent runtime: it must reproduce every shared vector written by the Python side, and
// the chat loop must obey the output grammar whatever the model would like to say.

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { Tokenizer } from '../../web/engine/index.js';
import {
  allowedMask, buildContext, calc, Chat, clock, fixSortCopy, Memory, MEMORY_KEYS, normalize, rand, runCase, runExam, runTool,
} from '../../web/runtime/index.js';

const read = (path) => JSON.parse(readFileSync(new URL(`../../shared/${path}`, import.meta.url), 'utf8'));
const vectors = (name) => read(`vectors/${name}.json`).cases;
const tokenizer = new Tokenizer(read('vocab.json').tokens);

test('normalize matches every shared vector and is idempotent', () => {
  for (const c of vectors('normalize')) {
    assert.equal(normalize(c.in), c.out, JSON.stringify(c.in));
    assert.equal(normalize(c.out), c.out);
  }
});

test('calc matches every shared vector', () => {
  const cases = vectors('calc');
  assert.ok(cases.length > 500);
  for (const c of cases) assert.equal(calc(c.expr), c.result, c.expr);
});

test('clock, rand and tool dispatch match the shared vectors', () => {
  for (const c of vectors('clock')) {
    const now = new Date(c.y, c.m - 1, c.d, c.H, c.M);
    assert.equal(clock('time', now), c.time);
    assert.equal(clock('date', now), c.date);
  }
  for (const c of vectors('rand')) assert.equal(rand(c.arg, c.u), c.result, `${c.arg} u=${c.u}`);
  for (const c of vectors('run_tool')) {
    const [y, m, d, H, M] = c.now;
    const got = runTool(c.call, { now: new Date(y, m - 1, d, H, M), u: c.u, calculator: c.calculator });
    assert.equal(got, c.result, JSON.stringify(c));
  }
});

test('the memory notebook matches the shared vectors', () => {
  for (const c of vectors('memory')) {
    const memory = new Memory(c.start);
    assert.deepEqual(c.ops.map((op) => memory.apply(op)), c.results, JSON.stringify(c.ops));
    assert.deepEqual(memory.entries(), c.final);
    assert.equal(memory.serialize(), c.serialized);
  }
  assert.equal(MEMORY_KEYS.length, 8);
  assert.throws(() => new Memory([['shoe', '9']]));
});

test('prompts match the shared vectors', () => {
  for (const c of vectors('context')) {
    const ids = buildContext(tokenizer, { memory: new Memory(c.mem), calculator: c.calc, user: c.user });
    assert.deepEqual(ids, c.ids, c.user);
  }
});

test('the mask follows the output grammar', () => {
  const allowed = (state) => new Set([...allowedMask(tokenizer, state)].flatMap((ok, id) => (ok ? [id] : [])));
  const chars = 113 - 17;
  assert.equal(allowed('top').size, chars + 4);
  for (const state of ['think', 'call', 'note']) {
    assert.equal(allowed(state).size, chars + 1);
    assert.ok(allowed(state).has(tokenizer.id(`</${state}>`)));
    assert.ok(!allowed(state).has(tokenizer.id('<eot>')));
  }
  for (const never of ['<pad>', '<bos>', '<user>', '<mote>', '<result>', '</result>', '<mem>', '<nocalc>', '<unk>']) {
    for (const state of ['top', 'think', 'call', 'note']) assert.ok(!allowed(state).has(tokenizer.id(never)), never);
  }
});

// A stand-in for the network that wants to write a fixed text. It always prefers <pad>
// even more, which the runtime must never let through.
function scripted(output, maxSeq = 512) {
  const wanted = [];
  for (let i = 0; i < output.length;) {
    const tag = /^<\/?(think|call|note)>|^<eot>/.exec(output.slice(i));
    wanted.push(tag ? tokenizer.id(tag[0]) : tokenizer.encodeText(output[i])[0]);
    i += tag ? tag[0].length : 1;
  }
  return {
    config: { max_seq: maxSeq },
    newSession() {
      let written = -1, injecting = false;              // -1: still reading the prompt
      const logits = new Float32Array(113);
      return {
        length: 0,
        append(id) {
          assert.ok(this.length < maxSeq, 'appended past max_seq');
          this.length++;
          if (id === tokenizer.id('<mote>')) written = 0;
          else if (id === tokenizer.id('<result>')) injecting = true;
          else if (id === tokenizer.id('</result>')) injecting = false;
          else if (written >= 0 && !injecting) written++;
          logits.fill(0);
          logits[tokenizer.id('<pad>')] = 20;
          if (written >= 0 && written < wanted.length) logits[wanted[written]] = 10;
          return logits;
        },
      };
    },
  };
}

const run = (chat, user, options) => [...chat.respond(user, options)];
const chatFor = (output, maxSeq) => new Chat({ model: scripted(output, maxSeq), tokenizer });

test('a turn with thinking, a tool call, a note and an answer', () => {
  const chat = chatFor('<think>add</think><call>calc:2+3</call><note>name=Ada</note>It is 5.<eot>');
  const events = run(chat, '  What is 2+3?? ', { temperature: 0 });
  const done = events.at(-1);
  assert.equal(events[0].user, 'what is 2+3');
  assert.equal(done.reason, 'eot');
  assert.equal(done.answer, 'It is 5.');
  assert.deepEqual(done.thinks, ['add']);
  assert.deepEqual(done.calls, [{ call: 'calc:2+3', name: 'calc', arg: '2+3', result: '5' }]);
  assert.deepEqual(done.notes, [{ text: 'name=Ada', ok: true, op: 'set', key: 'name', value: 'Ada' }]);
  assert.equal(done.raw, '<think>add</think><call>calc:2+3</call><result>5</result><note>name=Ada</note>It is 5.<eot>');
  assert.equal(chat.memory.serialize(), 'name=Ada');
  const tokens = events.filter((e) => e.type === 'token');
  assert.equal(tokens.length, done.tokens);
  assert.equal(tokens[0].span, 'tag');
  assert.equal(tokens[1].span, 'think');
  assert.equal(tokens.at(-2).span, 'text');
  assert.equal(chat.lastIds.length, events[0].ids.length + done.tokens + 3);   // <result>5</result>
});

test('the calculator switch and tool overrides reach the tools', () => {
  const off = run(chatFor('<call>calc:1+1</call><eot>'), 'x', { temperature: 0, calculator: false }).at(-1);
  assert.equal(off.calls[0].result, 'error:off');
  const dice = run(chatFor('<call>rand:1-6</call><eot>'), 'x', { temperature: 0, tool: () => '6' }).at(-1);
  assert.equal(dice.calls[0].result, '6');
});

test('turns end cleanly at the limits', () => {
  const many = run(chatFor('<call>calc:1</call>'.repeat(4)), 'x', { temperature: 0 }).at(-1);
  assert.equal(many.reason, 'max_calls');
  assert.equal(many.calls.length, 3);
  const long = run(chatFor('aaaaaaaaaaaaaaaaaaaa<eot>'), 'x', { temperature: 0, maxNewTokens: 5 }).at(-1);
  assert.deepEqual([long.reason, long.answer, long.tokens], ['max_tokens', 'aaaaa', 5]);
  const full = run(chatFor('aaaaaaaaaaaaaaaaaaaa<eot>', 16), 'x', { temperature: 0 }).at(-1);
  assert.equal(full.reason, 'context');
});

test('notes are only erased when the user asks', () => {
  for (const [note, user, left] of [
    ['*=', 'do you remember me?', 'name=Ada'], ['name=', 'do you remember my name?', 'name=Ada'],
    ['*=', 'Forget everything', ''], ['name=', 'delete my name', ''],
  ]) {
    const chat = chatFor(`<note>${note}</note>Done.<eot>`);
    chat.memory.apply('name=Ada');
    for (const _ of chat.respond(user)) ;
    assert.equal(chat.memory.serialize(), left, user);
  }
});

test('a note that runs on past what the notebook can hold is closed', () => {
  const chat = chatFor('<note>hobby=playing the drums. One day</note>Got it.<eot>');
  for (const _ of chat.respond('i love playing the drums')) ;
  assert.ok(chat.lastIds.filter((id) => tokenizer.token(id) === '</note>').length > 0);
  assert.ok(chat.memory.serialize().length <= 30);
});

test('exam cases are marked by raw output, pattern and scripted results', () => {
  const output = '<call>rand:1-6</call><result>4</result>I rolled a 4.<eot>';
  const deps = { model: scripted('<call>rand:1-6</call>I rolled a 4.<eot>'), tokenizer };
  const base = { skill: 'tool.dice', mem: [], calc: true, user: 'roll a die', accept: [output], results: ['4'], pattern: null };
  assert.equal(runCase(deps, base).pass, true);
  assert.equal(runCase(deps, { ...base, accept: ['I rolled a 4.<eot>'] }).pass, false);
  assert.equal(runCase(deps, { ...base, results: [] }).pass, false);
  assert.equal(runCase(deps, { ...base, accept: [], pattern: '<call>rand:1-6</call><result>\\d</result>I rolled a \\d\\.<eot>' }).pass, true);
  const report = runExam(deps, [base, { ...base, accept: [] }]);
  assert.deepEqual(report, { passed: 1, total: 2, bySkill: { 'tool.dice': { passed: 1, total: 2 } } });
});

test('a sort call that repeats or drops one of the typed numbers gets them back', () => {
  assert.equal(fixSortCopy('down 610,152,63,63,69,21,23', 'sort 610 152 63 69 21 23'), 'down 610,152,63,69,21,23');
  assert.equal(fixSortCopy('up 5,2,9', 'sort 5 5 2 9'), 'up 5,5,2,9');
  assert.equal(fixSortCopy('up 5,5,2,9', 'sort 5 5 2 9'), 'up 5,5,2,9');
  assert.equal(fixSortCopy('up 4,19,7', 'sort 3 numbers: 4 19 7'), 'up 4,19,7');
  assert.equal(fixSortCopy('up 4,91,7', 'sort 4 19 7'), 'up 4,91,7');
});
