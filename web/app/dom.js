// Small DOM helpers. Text always goes in as text, never as HTML.

export const $ = (id) => document.getElementById(id);

/** h('p', {class: 'x', title: 'y', onclick}, 'text', child) */
export function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (key === 'style') node.style.cssText = value;
    else node.setAttribute(key, value === true ? '' : value);
  }
  node.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

export const percent = (p, digits = 1) => `${(100 * p).toFixed(digits)}%`;

/** Settings kept in this browser only; the page must work without them. */
export const store = {
  get(key, fallback) {
    try {
      const value = localStorage.getItem(`mote.${key}`);
      return value === null ? fallback : JSON.parse(value);
    } catch {
      return fallback;
    }
  },
  set(key, value) {
    try {
      localStorage.setItem(`mote.${key}`, JSON.stringify(value));
    } catch { /* private window or storage blocked: nothing to do */ }
  },
};

/** How a token is printed in the inspector. */
export function glyph(text) {
  if (text === ' ') return { label: ' ', kind: 'spc' };
  if (text === '\n') return { label: '↵', kind: '' };
  if (text.length === 1) return { label: text, kind: '' };
  return { label: text === '<eot>' ? 'end' : text.slice(1, -1), kind: 'sp' };
}

/** A token in words, for sentences and titles. */
export const spoken = (text) => (text === ' ' ? 'space' : text === '\n' ? 'line break' : text === '<eot>' ? 'end' : text);

export async function fetchJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response.json();
}
