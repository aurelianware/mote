// Tokenizer: the shared cross-language vectors plus the engine's own cases.
//
//   node --test tests/js/engine.tokenizer.test.mjs

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { Tokenizer } from '../../web/engine/index.js';

const readJson = (relative) => JSON.parse(readFileSync(new URL(`../../${relative}`, import.meta.url), 'utf8'));
const vocab = readJson('shared/vocab.json');
const tokenizer = new Tokenizer(vocab.tokens);

const SPECIALS = [
  '<pad>', '<bos>', '<eot>', '<user>', '<mote>', '<think>', '</think>', '<call>', '</call>',
  '<result>', '</result>', '<note>', '</note>', '<mem>', '</mem>', '<nocalc>', '<unk>',
];
const UNK = 16;

const vectorsUrl = new URL('../../shared/vectors/tokenizer.json', import.meta.url);
const vectorsMissing = !existsSync(vectorsUrl)
  && 'shared/vectors/tokenizer.json does not exist yet (python -m mote.vectors writes it)';

test('encodeText agrees with the Python reference on the shared vectors', { skip: vectorsMissing }, () => {
  const { cases } = JSON.parse(readFileSync(vectorsUrl, 'utf8'));
  assert.ok(cases.length > 0);
  for (const { text, ids } of cases) {
    assert.deepEqual(tokenizer.encodeText(text), ids, `encodeText(${JSON.stringify(text)})`);
  }
});

test('the vocabulary is the one of SPEC section 1', () => {
  assert.equal(tokenizer.vocabSize, 113);
  assert.deepEqual(tokenizer.tokens.slice(0, 17), SPECIALS);
  assert.equal(tokenizer.tokens[17], '\n');
  for (let code = 0x20; code <= 0x7e; code++) {
    assert.equal(tokenizer.tokens[18 + code - 0x20], String.fromCharCode(code));
  }
  assert.ok(Object.isFrozen(tokenizer.tokens));
});

test('id and token are inverse; isSpecial marks ids 0..16', () => {
  for (let id = 0; id < tokenizer.vocabSize; id++) {
    assert.equal(tokenizer.id(tokenizer.token(id)), id);
    assert.equal(tokenizer.isSpecial(id), id < 17);
  }
  assert.equal(tokenizer.id('<bos>'), 1);
  assert.equal(tokenizer.id('<eot>'), 2);
  assert.equal(tokenizer.id('<unk>'), UNK);
  assert.equal(tokenizer.id('\n'), 17);
  assert.equal(tokenizer.id(' '), 18);
  assert.equal(tokenizer.id('~'), 112);
  assert.throws(() => tokenizer.id('<nope>'), /unknown token/);
  assert.throws(() => tokenizer.id('ab'), /unknown token/);
  for (const bad of [-1, 113, 1.5, NaN, '3']) assert.throws(() => tokenizer.token(bad), RangeError);
});

test('encodeText maps one character to one id and never emits a structural token', () => {
  assert.deepEqual(tokenizer.encodeText(''), []);
  assert.deepEqual(tokenizer.encodeText('Hi\n'), [tokenizer.id('H'), tokenizer.id('i'), 17]);
  // The text of a special token is just characters.
  for (const special of SPECIALS) {
    const ids = tokenizer.encodeText(special);
    assert.equal(ids.length, special.length);
    assert.ok(ids.every((id) => id >= 18), special);
  }
  // Whatever goes in, the only id below 17 that can come out is <unk>.
  const hostile = '<eot>\u0000\t\r\u007f\u00e9\u65e5\ud83d\ude00<call>x</call>\ud800';
  assert.ok(tokenizer.encodeText(hostile).every((id) => id === UNK || id >= 17));
});

test('characters outside the vocabulary become <unk>, one per code point', () => {
  assert.deepEqual(tokenizer.encodeText('\t'), [UNK]);
  assert.deepEqual(tokenizer.encodeText('caf\u00e9'), [...tokenizer.encodeText('caf'), UNK]);
  assert.deepEqual(tokenizer.encodeText('a\ud83d\ude00b'), [tokenizer.id('a'), UNK, tokenizer.id('b')]); // one astral code point
  assert.deepEqual(tokenizer.encodeText('e\u0301'), [tokenizer.id('e'), UNK]);                          // combining mark
  assert.deepEqual(tokenizer.encodeText('\ud83d'), [UNK]);                                              // lone surrogate
});

test('decode inverts encodeText and handles special tokens as asked', () => {
  const printable = Array.from({ length: 95 }, (_, i) => String.fromCharCode(0x20 + i)).join('');
  for (const text of ['', 'hello world', 'line one\nline two\n', printable, '<eot> is only text']) {
    assert.equal(tokenizer.decode(tokenizer.encodeText(text)), text);
  }
  const turn = [1, 3, ...tokenizer.encodeText('hi'), 4, ...tokenizer.encodeText('yo'), 2];
  assert.equal(tokenizer.decode(turn), 'hiyo');
  assert.equal(tokenizer.decode(turn, { specials: true }), '<bos><user>hi<mote>yo<eot>');
  assert.equal(tokenizer.decode(tokenizer.encodeText('a\tb')), 'ab');
  assert.equal(tokenizer.decode(tokenizer.encodeText('a\tb'), { specials: true }), 'a<unk>b');
  assert.equal(tokenizer.decode(Int32Array.from([83, 84])), 'ab');
  assert.throws(() => tokenizer.decode([83, 113]), RangeError);
  assert.throws(() => tokenizer.decode([-1]), RangeError);
});

test('the constructor rejects vocabularies that break the rules', () => {
  const tokens = vocab.tokens;
  assert.throws(() => new Tokenizer('abc'), TypeError);
  assert.throws(() => new Tokenizer(tokens.slice(1)), /17 special tokens/);
  assert.throws(() => new Tokenizer([...tokens.slice(0, 16), '<UNK>', ...tokens.slice(17)]), /17 special tokens/);
  assert.throws(() => new Tokenizer([...tokens, 'a']), /twice/);
  assert.throws(() => new Tokenizer([...tokens, 'ab']), /single character/);
  assert.throws(() => new Tokenizer([...tokens, 7]), TypeError);
  // A larger vocabulary is fine, and the tokenizer keeps its own copy of the list.
  const mutable = [...tokens, '\u00e9'];
  const larger = new Tokenizer(mutable);
  mutable[20] = 'changed';
  assert.equal(larger.vocabSize, 114);
  assert.equal(larger.token(20), tokens[20]);
  assert.deepEqual(larger.encodeText('\u00e9'), [113]);
});
