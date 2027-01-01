// Mote's tools (SPEC 5), the twin of py/mote/tools.py: an exact calculator, a clock, a
// random number source and a sorter. The calculator works on BigInt fractions, so 0.1+0.2 is 0.3 and
// nothing is ever passed to eval.

const ERROR_TOOL = 'error:tool';
const ERROR_OFF = 'error:off';
const MAX_EXPR_CHARS = 48;
const MAX_NUMBER_DIGITS = 12;
const MAX_EXPONENT = 64n;
const MAX_MAGNITUDE = 10n ** 40n;
const UNIT = 10000n;                                   // 4 decimal places

class CalcError extends Error {}                       // message: syntax | big | div0 | pow

// ----------------------------------------------------------------------------
// calc: parse the whole expression first (so syntax errors win), then evaluate.
//   expr := term (('+'|'-') term)*        unary := '-' unary | power
//   term := unary (('*'|'/') unary)*      power := atom ('^' unary)?
//   atom := NUMBER | '(' expr ')'         NUMBER := DIGITS ('.' DIGITS)?
// ----------------------------------------------------------------------------

function parse(text) {
  let pos = 0;
  const peek = () => text[pos] ?? '';
  const digits = () => {
    const start = pos;
    while (peek() >= '0' && peek() <= '9') pos++;
    if (pos === start) throw new CalcError('syntax');
  };
  const atom = () => {
    if (peek() === '(') {
      pos++;
      const node = expr();
      if (peek() !== ')') throw new CalcError('syntax');
      pos++;
      return node;
    }
    const start = pos;
    digits();
    if (peek() === '.') {
      pos++;
      digits();
    }
    return ['num', text.slice(start, pos)];
  };
  const power = () => {
    const base = atom();
    if (peek() !== '^') return base;
    pos++;
    return ['^', base, unary()];                       // right-associative, binds tighter than a leading '-'
  };
  const unary = () => {
    if (peek() !== '-') return power();
    pos++;
    return ['neg', unary()];
  };
  const chain = (next, operators) => () => {
    let node = next();
    while (peek() !== '' && operators.includes(peek())) {
      const operator = text[pos++];
      node = [operator, node, next()];
    }
    return node;
  };
  const term = chain(unary, '*/');
  const expr = chain(term, '+-');

  const tree = expr();
  if (pos !== text.length) throw new CalcError('syntax');
  return tree;
}

const abs = (n) => (n < 0n ? -n : n);

/** p/q in lowest terms with q > 0. */
function fraction(p, q) {
  if (q < 0n) [p, q] = [-p, -q];
  let a = abs(p), b = q;
  while (b !== 0n) [a, b] = [b, a % b];
  return a > 1n ? [p / a, q / a] : [p, q];
}

function evaluate(node) {
  const [kind] = node;
  if (kind === 'num') {
    const [whole, decimals = ''] = node[1].split('.');
    if (whole.length + decimals.length > MAX_NUMBER_DIGITS) throw new CalcError('big');
    return fraction(BigInt(whole + decimals), 10n ** BigInt(decimals.length));
  }
  if (kind === 'neg') {
    const [p, q] = evaluate(node[1]);
    return [-p, q];
  }
  const [a, b] = evaluate(node[1]);
  const [c, d] = evaluate(node[2]);
  let value;
  if (kind === '+') value = fraction(a * d + c * b, b * d);
  else if (kind === '-') value = fraction(a * d - c * b, b * d);
  else if (kind === '*') value = fraction(a * c, b * d);
  else if (kind === '/') {
    if (c === 0n) throw new CalcError('div0');
    value = fraction(a * d, b * c);
  } else {
    if (d !== 1n || c < 0n || c > MAX_EXPONENT) throw new CalcError('pow');
    value = [a ** c, b ** c];                          // already in lowest terms; 0^0 = 1
  }
  if (abs(value[0]) > MAX_MAGNITUDE || value[1] > MAX_MAGNITUDE) throw new CalcError('big');
  return value;
}

/** Integers print exactly; everything else is rounded half up (on the magnitude) to 4 places. */
function format([p, q]) {
  if (q === 1n) return p.toString();
  const scaled = (2n * abs(p) * UNIT + q) / (2n * q);
  if (scaled === 0n) return '0';
  const decimals = (scaled % UNIT).toString().padStart(4, '0').replace(/0+$/, '');
  const text = (scaled / UNIT).toString() + (decimals ? `.${decimals}` : '');
  return p < 0n ? `-${text}` : text;
}

/** calc("10/4") -> "2.5", or "error:syntax" | "error:big" | "error:div0" | "error:pow". */
export function calc(expr) {
  try {
    if (expr.length > MAX_EXPR_CHARS) throw new CalcError('syntax');
    return format(evaluate(parse(expr)));
  } catch (error) {
    if (error instanceof CalcError) return `error:${error.message}`;
    throw error;
  }
}

// ----------------------------------------------------------------------------
// clock and rand
// ----------------------------------------------------------------------------

const WEEKDAYS = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September',
  'October', 'November', 'December'];

const two = (n) => String(n).padStart(2, '0');

/** clock("time", now) -> "14:32"; clock("date", now) -> "Friday, December 25, 2026" (local time). */
export function clock(arg, now) {
  if (arg === 'time') return `${two(now.getHours())}:${two(now.getMinutes())}`;
  if (arg === 'date') return `${WEEKDAYS[now.getDay()]}, ${MONTHS[now.getMonth()]} ${now.getDate()}, ${now.getFullYear()}`;
  return ERROR_TOOL;
}

/** rand("1-6", u) -> an integer in 1..6; rand("coin", u) -> "heads" or "tails". u is in [0, 1). */
export function rand(arg, u) {
  if (arg === 'coin') return u < 0.5 ? 'heads' : 'tails';
  const match = /^([0-9]{1,4})-([0-9]{1,4})$/.exec(arg);
  if (match) {
    const low = Number(match[1]), high = Number(match[2]);
    if (low <= high) return String(low + Math.floor(u * (high - low + 1)));
  }
  return ERROR_TOOL;
}

/**
 * A sort call whose numbers are the ones the person typed, but with one repeated or left out by
 * mistake ("sort 63 69" copied as "63,63,69"), gets the person's numbers back. Anything else is kept.
 */
export function fixSortCopy(arg, userText) {
  const match = /^(up|down) (.+)$/.exec(arg);
  const typed = userText.match(/\d+/g);
  if (!match || !typed || typed.length < 2) return arg;
  const copied = match[2].split(',');
  const key = (list) => [...new Set(list.map(Number))].sort((a, b) => a - b).join();
  const same = (x, y) => x.length === y.length && x.every((v, i) => Number(v) === Number(y[i]));
  if (same(copied, typed) || key(copied) !== key(typed)) return arg;
  return `${match[1]} ${typed.join(',')}`;
}

/** sort("up 42,7,19") -> "7, 19, 42"; "down" puts the largest first. */
export function sort(arg) {
  const match = /^(up|down) ([0-9]{1,12}(?:,[0-9]{1,12})*)$/.exec(arg);
  if (!match) return ERROR_TOOL;
  const sign = match[1] === 'down' ? -1 : 1;
  return match[2].split(',').map(Number).sort((a, b) => sign * (a - b)).join(', ');
}

/** Run "name:arg". Every failure is a short "error:..." string the model has learned to explain. */
export function runTool(callText, { now = new Date(), u = Math.random(), calculator = true } = {}) {
  const colon = callText.indexOf(':');
  if (colon < 0) return ERROR_TOOL;
  const name = callText.slice(0, colon), arg = callText.slice(colon + 1);
  if (name === 'calc') return calculator ? calc(arg) : ERROR_OFF;
  if (name === 'clock') return clock(arg, now);
  if (name === 'rand') return rand(arg, u);
  if (name === 'sort') return sort(arg);
  return ERROR_TOOL;
}
