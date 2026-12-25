// Character-level tokenizer (SPEC section 1).
//
// The vocabulary is 17 special tokens that give a conversation turn its structure
// (<bos>, <user>, <call> ...) followed by newline and the 95 printable ASCII characters.
// A token id is the token's index in shared/vocab.json.
//
// Two rules matter:
//  * encodeText never produces a structural token. The five characters "<eot>" typed by a
//    user become five character tokens, so text can never forge structure. Special tokens
//    enter a context only through code that places them deliberately (see `id`).
//  * A "character" is a Unicode code point. Anything outside the vocabulary becomes <unk>.

const SPECIAL_TOKENS = [
  '<pad>', '<bos>', '<eot>', '<user>', '<mote>', '<think>', '</think>', '<call>', '</call>',
  '<result>', '</result>', '<note>', '</note>', '<mem>', '</mem>', '<nocalc>', '<unk>',
];
const N_SPECIAL = SPECIAL_TOKENS.length; // 17: ids below this are special
const UNK = SPECIAL_TOKENS.indexOf('<unk>');

export class Tokenizer {
  /** @param {string[]} tokens the `tokens` list of shared/vocab.json (or of a checkpoint header) */
  constructor(tokens) {
    if (!Array.isArray(tokens)) throw new TypeError('Tokenizer needs the array of token strings from vocab.json');
    for (let id = 0; id < N_SPECIAL; id++) {
      if (tokens[id] !== SPECIAL_TOKENS[id]) {
        throw new Error('vocabulary must start with the 17 special tokens of SPEC section 1');
      }
    }
    this.tokens = Object.freeze(tokens.slice());
    this.vocabSize = this.tokens.length;

    this._ids = new Map();      // every token string -> id
    this._charIds = new Map();  // character tokens only: this is what keeps encodeText free of specials
    for (let id = 0; id < this.vocabSize; id++) {
      const token = this.tokens[id];
      if (typeof token !== 'string') throw new TypeError(`token ${id} is not a string`);
      if (this._ids.has(token)) throw new Error(`vocabulary contains the token ${JSON.stringify(token)} twice`);
      this._ids.set(token, id);
      if (id >= N_SPECIAL) {
        if ([...token].length !== 1) throw new Error(`token ${id} must be a single character`);
        this._charIds.set(token, id);
      }
    }
  }

  /** Id of an exact token string such as "<eot>" or "a". Throws if the token is unknown. */
  id(token) {
    const id = this._ids.get(token);
    if (id === undefined) throw new Error(`unknown token ${JSON.stringify(token)}`);
    return id;
  }

  /** Token string of an id. Throws if the id is out of range. */
  token(id) {
    if (!Number.isInteger(id) || id < 0 || id >= this.vocabSize) {
      throw new RangeError(`token id ${id} is outside 0..${this.vocabSize - 1}`);
    }
    return this.tokens[id];
  }

  /** True for the 17 structural tokens (<pad> .. <unk>). */
  isSpecial(id) {
    return id < N_SPECIAL;
  }

  /** One id per character (code point); characters outside the vocabulary become <unk>. */
  encodeText(text) {
    const ids = [];
    for (const char of text) {
      const id = this._charIds.get(char);
      ids.push(id === undefined ? UNK : id);
    }
    return ids;
  }

  /**
   * Concatenate token strings. Special tokens are skipped, or with `specials: true` written
   * out as their names. Throws if an id is out of range.
   */
  decode(ids, { specials = false } = {}) {
    let text = '';
    for (const id of ids) {
      const token = this.token(id);
      if (specials || id >= N_SPECIAL) text += token;
    }
    return text;
  }
}
