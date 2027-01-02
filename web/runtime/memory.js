// The memory notebook (SPEC 4), the twin of py/mote/memory.py. It is all Mote carries from
// one turn to the next: the runtime shows it to the model as <mem>key=value;...</mem>, and
// the model edits it by writing <note>key=value</note>.

export const MEMORY_KEYS = Object.freeze(['name', 'age', 'city', 'job', 'pet', 'color', 'food', 'hobby']);

export const MEMORY_LABELS = Object.freeze({
  name: 'name', age: 'age', city: 'city', job: 'job', pet: 'pet',
  color: 'favorite color', food: 'favorite food', hobby: 'hobby',
});

export const MAX_VALUE_CHARS = 24;
// Words of letters, digits, apostrophes and hyphens, separated by single spaces. The
// alphabet excludes ';' and '=', so a value can never break the serialized form.
const VALUE = /^[A-Za-z0-9'-]+(?: [A-Za-z0-9'-]+)*$/;

const isValidValue = (s) => typeof s === 'string' && s.length <= MAX_VALUE_CHARS && VALUE.test(s);

export class Memory {
  /** @param {Array<[string, string]>} entries initial [key, value] pairs, in order */
  constructor(entries = []) {
    this._entries = new Map();                        // a Map keeps insertion order
    for (const [key, value] of entries) {
      if (!MEMORY_KEYS.includes(key)) throw new Error(`unknown memory key: ${key}`);
      if (this._entries.has(key)) throw new Error(`duplicate memory key: ${key}`);
      if (!isValidValue(value)) throw new Error(`invalid memory value for ${key}: ${value}`);
      this._entries.set(key, value);
    }
  }

  /** All [key, value] pairs in insertion order (a copy). */
  entries() {
    return [...this._entries].map(([key, value]) => [key, value]);
  }

  get(key) {
    return this._entries.get(key);
  }

  /** "name=Mark;age=34", or "" when the notebook is empty. */
  serialize() {
    return [...this._entries].map(([key, value]) => `${key}=${value}`).join(';');
  }

  /**
   * Apply the text of one <note>: "*=" clears, "key=" deletes, "key=value" sets (an existing
   * key keeps its place). Anything else changes nothing.
   * @returns {{ok: boolean, op: 'clear'|'delete'|'set'|'invalid', key?: string, value?: string}}
   */
  apply(noteText) {
    if (noteText === '*=') {
      this._entries.clear();
      return { ok: true, op: 'clear' };
    }
    const at = noteText.indexOf('=');
    const key = noteText.slice(0, at), value = noteText.slice(at + 1);
    if (at >= 0 && MEMORY_KEYS.includes(key)) {
      if (value === '') {
        this._entries.delete(key);
        return { ok: true, op: 'delete', key };
      }
      if (isValidValue(value)) {
        this._entries.set(key, value);
        return { ok: true, op: 'set', key, value };
      }
    }
    return { ok: false, op: 'invalid' };
  }
}
