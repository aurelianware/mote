// User-text normalization (SPEC 2). The twin of py/mote/normalize.py: both must give the
// same result for every string, because the model only ever saw normalized text.

export const MAX_USER_CHARS = 96;

// Typographic characters with an obvious ASCII meaning. Anything not listed here and
// outside printable ASCII is deleted.
const TYPOGRAPHY = {
  '\u2018': "'", '\u2019': "'", '\u201a': "'", '\u2032': "'",
  '\u201c': '"', '\u201d': '"', '\u201e': '"', '\u2033': '"',
  '\u2013': '-', '\u2014': '-', '\u2212': '-',
  '\u00d7': '*', '\u2715': '*', '\u00f7': '/', '\u2026': '...',
  '\u00a0': ' ', '\t': ' ', '\r': ' ', '\n': ' ', '\f': ' ', '\v': ' ',
};
const TYPOGRAPHY_CHARS = new RegExp(`[${Object.keys(TYPOGRAPHY).join('')}]`, 'g');

/** Canonical form of a user message: lowercase printable ASCII, at most 96 characters. */
export function normalize(text) {
  return String(text)
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')                  // accents: "José" -> "Jose"
    .replace(TYPOGRAPHY_CHARS, (c) => TYPOGRAPHY[c])
    .replace(/[^\x20-\x7e]/g, '')
    .replace(/[A-Z]/g, (c) => c.toLowerCase())
    .replace(/ {2,}/g, ' ')
    .replace(/^ | $/g, '')
    .slice(0, MAX_USER_CHARS)
    .replace(/[?!. ]+$/, '');
}
