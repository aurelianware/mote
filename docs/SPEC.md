# Mote: technical specification

Mote is a miniature AI: a ~1.2M-parameter decoder-only transformer trained from scratch on a
synthetic curriculum, plus a zero-dependency JavaScript engine that runs (and trains) the same
architecture in a browser, a small agent runtime (tools, memory, constrained decoding), and a web UI.

This document is the contract between the Python side (reference model, curriculum, trainer) and
the JavaScript side (engine, runtime, UI). Where two implementations exist, they must agree exactly
as described here; shared test vectors under `shared/` enforce that.

## 0. Layout and commands

```
shared/vocab.json            token list (single source of truth)
shared/vectors/*.json        cross-language test vectors (written by Python, read by JS tests)
shared/fixtures/parity/*     model parity fixtures (written by PyTorch, read by JS tests)
py/mote/                     Python package (tokenizer, normalize, tools, memory, model, checkpoint, curriculum/, train, ...)
py/tests/                    pytest
web/engine/                  JS engine (model, tokenizer, sampler, optimizer, checkpoint)
web/runtime/                 JS agent runtime (normalize, memory, tools, chat loop, exam)
web/app/, web/index.html     UI
web/lab/                     in-browser training lab
web/model/mote.json          shipped checkpoint (base64 wrapper)
web/data/                    evalset.json, examples.json, trainlog.json
tests/js/                    node --test
tools/                       node CLIs
runs/                        training outputs
```

All commands run from the repository root.

- Python: `. .venv/bin/activate` then `PYTHONPATH=py python -m pytest py/tests -q`
- JS (Node 22, ES modules, no dependencies): `node --test tests/js/*.test.mjs`
- All JS under `web/` must run unchanged in browsers, Web Workers and Node (no DOM, no Node APIs in `web/engine` and `web/runtime`).

## 1. Vocabulary

`shared/vocab.json` = `{"version":1,"n_special":17,"tokens":[...113 strings...]}`. Token id = index.

| id | token | role |
|---|---|---|
| 0 | `<pad>` | batch padding (never generated) |
| 1 | `<bos>` | start of context |
| 2 | `<eot>` | end of Mote's turn |
| 3 | `<user>` | start of the user message |
| 4 | `<mote>` | start of Mote's output |
| 5, 6 | `<think>` `</think>` | reasoning scratchpad |
| 7, 8 | `<call>` `</call>` | tool call |
| 9, 10 | `<result>` `</result>` | tool result (injected by the runtime, never generated) |
| 11, 12 | `<note>` `</note>` | memory write |
| 13, 14 | `<mem>` `</mem>` | memory block (written by the runtime) |
| 15 | `<nocalc>` | flag: the calculator tool is switched off |
| 16 | `<unk>` | any character outside the vocabulary |
| 17 | `\n` | newline |
| 18..112 | U+0020..U+007E | the 95 printable ASCII characters, in code order |

Text is tokenized one character per token. `encode_text` never produces a special token: the
string `<eot>` typed by a user becomes five character tokens. Characters outside the vocabulary
become `<unk>`.

## 2. User-text normalization

`normalize(text) -> string`, identical in Python (`mote.normalize.normalize`) and JS
(`web/runtime/normalize.js`). Steps, in order:

1. Unicode NFD, then delete U+0300..U+036F (combining marks). (`José` -> `Jose`)
2. Map: `‘ ’ ‚ ′` -> `'`; `“ ” „ ″` -> `"`; `– — −` -> `-`; `× ✕` -> `*`; `÷` -> `/`; `…` -> `...`;
   U+00A0, tab, CR, LF, FF, VT -> space.
3. Delete every character outside U+0020..U+007E.
4. Lowercase `A-Z`.
5. Collapse runs of spaces to one space; trim both ends.
6. If longer than 96 characters, keep the first 96.
7. Repeatedly delete a trailing character that is one of `?`, `!`, `.`, or space.

The result may be empty (callers do not send empty messages). `normalize` is idempotent.
Examples: `"  What's 2+2???  "` -> `"what's 2+2"`; `"Hello!!!"` -> `"hello"`; `"3 × 4 = ?"` -> `"3 * 4 ="`.

Every user string the curriculum generates must be a fixed point of `normalize`.

## 3. Context format and generation

One turn is one independent context (Mote is stateless between turns except for its memory notebook):

```
<bos>[<nocalc>][EFFORT]<mem>MEMORY</mem><user>USER<mote>OUTPUT<eot>
```

- `<nocalc>` is present iff the calculator is switched off.
- `EFFORT` is `</think>` for low effort (never use the scratchpad) and nothing for every other level. Every shipped model was
  taught it; a model trained before that would not understand it, so the app can keep a level locked (`soon`).
- High, extra high and maximum effort write the same reply as medium and then check it: if any token had a probability
  below 0.5, 0.7 or 0.9, the app warns that Mote is not sure (`isDoubtful` in `web/runtime/doubt.js`). Replies that were a
  free choice between good ones (listed in `free-replies.js`, written by `python -m mote.free_replies`) and replies that
  already say "I don't know" are not doubted.
- `MEMORY` is the notebook serialized as `key=value` entries joined by `;` (empty string when empty).
- `USER` is the normalized user text (1..96 characters).
- `OUTPUT` is produced by the model, following this grammar:

```
OUTPUT := ( TEXT | THINK | CALL | NOTE )*
THINK  := <think> chars </think>
CALL   := <call> chars </call> <result> chars </result>     (the <result>…</result> part is injected by the runtime)
NOTE   := <note> chars </note>
TEXT   := chars
```

`chars` are character tokens (ids >= 17). Spans do not nest.

### 3.1 Runtime generation loop (JS `Chat.respond`)

1. Feed the context up to and including `<mote>`.
2. Repeatedly choose the next token:
   - **Constrained decoding.** Tokens never allowed: `<pad> <bos> <user> <mote> <result> </result> <mem> </mem> <nocalc> <unk>`.
     At top level, allowed: character tokens, `<think>`, `<call>`, `<note>`, `<eot>`.
     Inside a think/call/note span, allowed: character tokens and that span's closing token only.
   - **Sampling policy.** Inside think/call/note spans (and for their closing tokens) decoding is greedy.
     At top level the user's temperature / top-k / top-p apply.
3. On `</call>`: the text of the span is the call (`name:arg`). The runtime executes it (section 5) and
   appends `<result>` + result characters + `</result>` to the context, then generation continues.
   At most 3 calls per turn; a 4th `<call>` ends the turn with reason `max_calls`.
4. On `</note>`: the text of the span is applied to the memory notebook immediately (section 4).
   It affects the *next* turn's `<mem>` block, not the current context.
5. Stop on `<eot>` (reason `eot`), after `maxNewTokens` generated tokens (default 320, injected result tokens
   not counted; reason `max_tokens`), or when the context reaches `max_seq` tokens (reason `context`).

The visible answer is the concatenation of TEXT characters. The *raw* output is the string of token
strings in order, including tags and injected results, ending with `<eot>`, e.g.
`<call>calc:2+2</call><result>4</result>2+2 = 4.<eot>`.

### 3.2 Training targets

A training sequence is the full context of one turn. Supervised positions (loss mask = 1) are exactly the
tokens the model must generate: everything after `<mote>` up to and including `<eot>`, except
`<result>`, the result characters and `</result>`. Everything else (header, memory, user text, results) is
context only.

## 4. Memory notebook

An ordered map with at most 8 entries. Keys (fixed set, with their labels used in sentences):

| key | label | canonical value form |
|---|---|---|
| `name` | name | Title Case (`mark` -> `Mark`, `mary ann` -> `Mary Ann`) |
| `age` | age | integer 1..120, digits only |
| `city` | city | Title Case |
| `job` | job | lowercase as typed |
| `pet` | pet | Title Case (the pet's name) |
| `color` | favorite color | lowercase |
| `food` | favorite food | lowercase |
| `hobby` | hobby | lowercase |

Title Case = uppercase the first letter of each space-separated word, leave the rest unchanged.

`apply(note_text)`:
- `*=` -> clear everything. Result `{ok:true, op:"clear"}`.
- `key=` (known key, empty value) -> delete that key (ok even if absent). `{ok:true, op:"delete", key}`.
- `key=value` with a known key and a valid value -> set. An existing key keeps its position and gets the new
  value; a new key is appended. `{ok:true, op:"set", key, value}`.
- anything else -> no change. `{ok:false, op:"invalid"}`.

A valid value is 1..16 characters from `[A-Za-z0-9 '-]`, with no leading/trailing space and no double space.
`serialize()` = entries joined as `key=value` with `;` in insertion order (`""` when empty).
Because there are 8 keys and 8 slots, eviction never happens.

## 5. Tools

A call is `name:arg`. `run_tool(call_text, env)` dispatches; an unknown name, a missing `:` or a malformed
argument gives `error:tool`. All tool results are strings.

### 5.1 `calc:EXPR` (exact rational arithmetic)

Grammar (no spaces allowed; any other character is `error:syntax`):

```
expr   := term (('+'|'-') term)*
term   := unary (('*'|'/') unary)*
unary  := '-' unary | power
power  := atom ('^' unary)?
atom   := NUMBER | '(' expr ')'
NUMBER := DIGITS | DIGITS '.' DIGITS         (at most 12 digits in total, else error:big)
```

- The whole input must be consumed; empty input, trailing garbage, unbalanced parentheses -> `error:syntax`.
  Input longer than 48 characters -> `error:syntax`.
- All arithmetic is exact (rationals; Python `fractions.Fraction`, JS `BigInt` numerator/denominator in lowest terms).
- `/` by zero -> `error:div0`.
- `a^b`: `b` must be an integer with 0 <= b <= 64, otherwise `error:pow`. `0^0 = 1`.
- After every operation, if |numerator| or denominator (lowest terms) exceeds 10^40 -> `error:big`.
- Error precedence: the first error raised during left-to-right recursive-descent evaluation wins;
  a syntax error anywhere takes precedence over evaluation errors (parse fully first, then evaluate).
- Formatting the result p/q (lowest terms, q > 0):
  - q == 1 -> decimal integer (`-` prefix if negative).
  - otherwise: let n = |p|, `scaled = (2*n*10^4 + q) // (2*q)` (round half up on the magnitude, 4 decimals).
    If `scaled == 0` -> `0`. Else integer part `scaled // 10^4`, fractional part `scaled % 10^4` as 4 digits with
    trailing zeros removed; print `int` or `int.frac`; prefix `-` if p < 0.
- If the calculator is switched off (`env.calculator == false`), `calc:` returns `error:off` without evaluating.

Examples: `2+2` -> `4`; `10/4` -> `2.5`; `1/3` -> `0.3333`; `2/3` -> `0.6667`; `-1/3` -> `-0.3333`; `1/32` -> `0.0313`;
`0.1+0.2` -> `0.3`; `2^10` -> `1024`; `2^3^2` -> `512`; `-2^2` -> `-4`; `2*-3` -> `-6`; `(2+3)*4` -> `20`;
`5/0` -> `error:div0`; `2+` -> `error:syntax`; `2^-1` -> `error:pow`; `2^0.5` -> `error:pow`; `1/100000` -> `0`;
`4827*1956` -> `9441612`.

### 5.2 `clock:time`, `clock:date`

`clock(arg, now)` where `now` is a local date-time (Python `datetime`, JS `Date`, local time zone).
- `time` -> `HH:MM`, 24-hour, zero padded (`07:05`, `14:32`).
- `date` -> `Weekday, Month D, YYYY` with English names and no zero padding of the day (`Friday, December 25, 2026`).
- anything else -> `error:tool`.

### 5.3 `rand:A-B`, `rand:coin`

`rand(arg, u)` where `u` is a uniform float in [0, 1).
- `A-B` with decimal integers 0 <= A <= B <= 9999 (no signs, no spaces, at most 4 digits each) -> `str(A + floor(u*(B-A+1)))`.
- `coin` -> `heads` if u < 0.5 else `tails`.
- anything else -> `error:tool`.

### 5.4 `sort:up A,B,...`, `sort:down A,B,...`

Sorts whole numbers, smallest first (`up`) or largest first (`down`); see `sort` in `tools.py` and the shared vectors for
the accepted forms. Anything else -> `error:tool`. Used by `num.sort` and `num.minmax`.

## 6. Model

Decoder-only transformer, pre-norm, RMSNorm, rotary position embeddings, SwiGLU MLP, tied embeddings.
No biases, no dropout, no absolute position embedding.

Config (shipped model): `vocab_size=113, d_model=128, n_layer=6, n_head=4, mlp_hidden=352, max_seq=512,
rope_base=10000, norm_eps=1e-5` -> 1,220,352 parameters. `d_model / n_head` must be even.

### 6.1 Parameters (canonical names, shapes, order)

Matrices use the `[out, in]` convention (`y = W x`), stored row-major.

```
emb            [V, d]
for l in 0..L-1:
  b{l}.n1      [d]        RMSNorm gain before attention
  b{l}.wq      [d, d]
  b{l}.wk      [d, d]
  b{l}.wv      [d, d]
  b{l}.wo      [d, d]
  b{l}.n2      [d]        RMSNorm gain before the MLP
  b{l}.wg      [h, d]     SwiGLU gate projection   (h = mlp_hidden)
  b{l}.wu      [h, d]     SwiGLU up projection
  b{l}.wd      [d, h]     SwiGLU down projection
nf             [d]        final RMSNorm gain
```

Initialization: `emb, wq, wk, wv, wg, wu ~ N(0, 0.02^2)`; `wo, wd ~ N(0, (0.02/sqrt(2L))^2)`; gains = 1.

### 6.2 Forward pass

For token ids `idx[b, t]`, t = 0..T-1 (t is the absolute position in the context, starting at 0):

```
x = emb[idx]                                              # [B, T, d]
for each block l:
    a = rmsnorm(x, n1)
    q = a @ wq^T ;  k = a @ wk^T ;  v = a @ wv^T          # [B, T, d]
    split q, k, v into n_head heads: head j owns dims [j*Dh, (j+1)*Dh), Dh = d / n_head
    q = rope(q, t) ; k = rope(k, t)                       # per head, per position
    s[t, u] = (q_t . k_u) / sqrt(Dh)   for u <= t ;  att[t, :] = softmax over u <= t
    o_t = sum_u att[t, u] * v_u ; concatenate heads -> [B, T, d]
    x = x + o @ wo^T
    m = rmsnorm(x, n2)
    x = x + ( silu(m @ wg^T) * (m @ wu^T) ) @ wd^T        # silu(z) = z * sigmoid(z)
h = rmsnorm(x, nf)
logits = h @ emb^T                                        # [B, T, V]
```

- `rmsnorm(x, g) = x * g / sqrt(mean(x^2 over the last dim) + norm_eps)`.
- `rope(x, t)`: for i in 0..Dh/2-1, `theta_i = rope_base^(-2i/Dh)`, `ang = t * theta_i`,
  `(x[2i], x[2i+1]) -> (x[2i]*cos(ang) - x[2i+1]*sin(ang), x[2i]*sin(ang) + x[2i+1]*cos(ang))`.
- Loss: mean cross-entropy over supervised positions (target id >= 0). Ignored targets are -1 in JS and in
  the fixture files (the PyTorch code may use -100 internally).

### 6.3 Optimizer (used by both trainers; parity-tested)

AdamW with decoupled weight decay, PyTorch semantics: for each parameter p with gradient g at step t (1-based):
`p -= lr*wd*p` (only for tensors with 2 dimensions, including `emb`; gains are not decayed);
`m = b1*m + (1-b1)*g`; `v = b2*v + (1-b2)*g^2`; `p -= lr * (m/(1-b1^t)) / (sqrt(v/(1-b2^t)) + eps)`.
Defaults: `b1=0.9, b2=0.95, eps=1e-8, wd=0.1`. Gradient clipping: global L2 norm, applied before the step.
Schedule helper: linear warmup from 0 to peak over `warmup` steps, then cosine decay to `min_ratio*peak`.

### 6.4 Sampling

`sample(logits, {temperature, topK, topP, rng, mask})`:
1. Disallowed tokens (mask[i] == 0) are removed.
2. `temperature <= 0` -> return the allowed token with the highest logit (ties -> lowest id).
3. Otherwise divide logits by temperature; if `topK > 0` keep the topK highest (ties -> lower id first);
   softmax; if `0 < topP < 1` sort by probability descending (ties -> lower id first) and keep the shortest prefix
   whose cumulative probability >= topP; renormalize; draw with `u = rng.next()` by walking the kept tokens in
   that sorted order.

`RNG` is mulberry32 (uint32 seed): `next()` returns a float in [0, 1).

## 7. Checkpoint file (`.mote`)

Little-endian.

```
bytes 0..3    "MOTE"
bytes 4..7    uint32 version = 1
bytes 8..11   uint32 N = header length in bytes
bytes 12..    N bytes of UTF-8 JSON (header)
              zero padding up to the next multiple of 8  -> data_start
data_start.. tensor data; each tensor at data_start + tensor.offset (offsets are multiples of 8)
```

Header: `{"config":{...section 6 config...}, "vocab":[...tokens...], "tensors":[{"name","shape","dtype","offset","nbytes"}...], "meta":{...}}`.
Tensors appear in the canonical order of 6.1.

dtype:
- `f32`: IEEE float32.
- `f16`: IEEE float16 (round to nearest even).
- `q8`: only for 2-D tensors `[R, C]`: R float32 row scales, then R*C int8 values. `value[r,c] = int8[r,c] * scale[r]`,
  `scale[r] = max|row r| / 127` (1.0 for an all-zero row), `int8 = clamp(round_half_away_from_zero(value/scale), -127, 127)`.
  In a `q8` checkpoint 1-D tensors are stored as `f32`.

Web wrapper (`web/model/mote.json`): `{"format":"mote-ckpt-b64","version":1,"bytes":<n>,"data":"<base64 of the .mote file>"}`.

## 8. JavaScript engine API (`web/engine/index.js` re-exports all of this)

```js
// rng.js
export class RNG { constructor(seed); next(); /* [0,1) */ int(n); /* 0..n-1 */ normal(); /* N(0,1) */ }

// tokenizer.js
export class Tokenizer {
  constructor(tokens)                 // string[] from vocab.json
  tokens; vocabSize
  id(token)                           // exact token string -> id (throws if unknown)
  token(id)
  isSpecial(id)                       // id < 17
  encodeText(text)                    // number[]; one id per character; unknown -> <unk>; never a special
  decode(ids, {specials = false} = {})// specials printed literally when specials=true, skipped otherwise
}

// checkpoint.js
export function parseCheckpoint(arrayBuffer)      // -> {config, vocab, params: Map<string, Float32Array>, meta}
export function serializeCheckpoint({config, vocab, params, meta}, dtype = 'f32')   // -> ArrayBuffer ('f32'|'f16'|'q8')
export function base64ToBuffer(b64)  ;  export function bufferToBase64(arrayBuffer)

// model.js
export function paramSpec(config)                 // [{name, shape}] in canonical order
export class Mote {
  constructor(config, params)                     // params: Map<string, Float32Array>
  static init(config, seed)                       // random init per 6.1
  config; params
  numParams()
  forward(idx, B, T, {attention = false} = {})    // idx: Int32Array(B*T) -> {logits: Float32Array(B*T*V), attention?: Float32Array[] (per layer, [B,H,T,T])}
  lossAndGrad(idx, targets, B, T)                 // targets: Int32Array(B*T), -1 = ignore -> {loss, count, grads: Map<string, Float32Array>}
  newSession({recordAttention = false, recordResiduals = false} = {})
}
export class Session {                            // incremental inference with a KV cache
  length                                          // tokens appended so far
  append(id)                                      // -> Float32Array(V): logits for the NEXT token (reused buffer: copy to keep)
  attention                                       // if recorded: attention[i] = Float32Array(L*H*(i+1)), layout [layer][head][source 0..i]
  residuals                                       // if recorded: residuals[i] = Float32Array((L+1)*d): stream at block 0 input, then after each block
  logitsFromResidual(vec)                         // final norm + unembedding of a d-vector -> new Float32Array(V)   (logit lens)
  truncate(n)                                     // forget positions >= n
}

// sample.js
export function softmax(logits, temperature = 1)  // new Float32Array
export function topTokens(probs, k)               // [{id, p}] sorted by p descending (ties -> lower id)
export function sample(logits, {temperature = 1, topK = 0, topP = 1, rng, mask = null})   // -> id

// trainer.js
export class AdamW { constructor(model, {lr = 1e-3, beta1 = 0.9, beta2 = 0.95, eps = 1e-8, weightDecay = 0.1} = {}); step(grads, lr = this.lr) }
export function clipGradNorm(grads, maxNorm)      // scales in place, returns the pre-clip global norm
export function lrSchedule(step, {peak, warmup, total, minRatio = 0.1})
```

## 9. JavaScript runtime API (`web/runtime/index.js` re-exports all of this)

```js
export function normalize(text)
export const MEMORY_KEYS            // ['name','age','city','job','pet','color','food','hobby']
export const MEMORY_LABELS          // {name:'name', ..., color:'favorite color', food:'favorite food', ...}
export class Memory {
  constructor(entries = [])         // [[key, value], ...]
  entries()                         // [[key, value], ...] in order (a copy)
  get(key)
  serialize()
  apply(noteText)                   // -> {ok, op, key?, value?}
}
export function calc(expr)                          // section 5.1 (does not know about the on/off switch)
export function clock(arg, now)                     // now: Date
export function rand(arg, u)                        // u: float in [0,1)
export function runTool(callText, {now = new Date(), u = Math.random(), calculator = true} = {})
export function buildContext(tokenizer, {memory, calculator = true, user})   // -> number[] ending with <mote>; user must already be normalized
export function allowedMask(tokenizer, state)       // state: 'top'|'think'|'call'|'note' -> Uint8Array(V)
export class Chat {
  constructor({model, tokenizer, memory = new Memory(), seed = 1})
  memory
  lastSession ; lastIds                             // Session (with attention + residual records) and all token ids of the last turn
  *respond(userText, {temperature = 0.8, topP = 0.9, topK = 0, calculator = true, maxNewTokens = 320,
                      now = undefined, tool = undefined /* (name, arg, callText) => string | undefined overrides a tool result */,
                      record = true} = {})
}
```

`respond` is a synchronous generator (the caller paces it for streaming). It normalizes `userText` itself.
Events, in order:

- `{type:'context', ids, user}`: the prompt (normalized user text, prompt token ids).
- `{type:'token', id, text, span, index, p, top, greedy}` for every generated token. `span` is `'text'|'think'|'call'|'note'`
  for characters and `'tag'` for special tokens; `index` is the token's position in the context; `p` is the model's
  probability for the chosen token and `top` the 5 most likely tokens `[{id, text, p}]`, both at temperature 1 before masking;
  `greedy` tells whether the token was chosen greedily.
- `{type:'tool', call, name, arg, result, ids}` after each call (ids = the injected `<result>…</result>` tokens).
- `{type:'note', text, ok, op, key, value}` after each note.
- `{type:'done', reason, answer, raw, thinks, calls, notes, tokens}` at the end. `answer` is the visible text,
  `raw` the raw output string (3.1), `tokens` the number of generated tokens.

`web/runtime/exam.js`: `runCase({model, tokenizer}, testCase) -> {pass, raw, reason}` runs one eval case
(section 11) with greedy decoding and scripted tool results; `runExam(deps, cases, onProgress)` aggregates per skill.

## 10. Curriculum (Python, `py/mote/curriculum/`)

### 10.1 Core API (`core.py`)

```python
@dataclass
class Sample:
    skill: str                                   # e.g. "calc.symbolic"
    user: str                                    # normalized user text
    segments: list[tuple[str, str]]              # ("text"|"think"|"call"|"result"|"note", content), in order
    mem: list[tuple[str, str]]                   # notebook BEFORE the turn
    calc: bool = True                            # calculator switched on?
    accept: list[list[tuple[str, str]]] | None = None   # every acceptable segments list for this exact input (None = only `segments`)
    pattern: str | None = None                   # generative skills only: regex that the raw output must fully match
    def raw(self) -> str                         # raw output string ending in <eot>
    def prompt(self) -> str                      # "<bos>[<nocalc>]<mem>…</mem><user>…<mote>" as a string of token strings

def skill(name, *, weight=1.0, examples=())      # decorator registering  gen(rng: random.Random, split: str) -> Sample
REGISTRY: dict[str, SkillInfo]                   # name -> (fn, weight, family, examples)
def generate(rng, split="train", weights=None) -> Sample
def encode(sample, tokenizer) -> tuple[list[int], list[int]]     # ids, loss mask (section 3.2)
def background_mem(rng, split) -> list[tuple[str, str]]          # random unrelated notebook content (often empty)
def background_calc(rng) -> bool                                 # calculator flag for skills that do not care
def decorate(rng, text, kind) -> str             # optional address/politeness wrappers; kind in {"question","command","statement","social"}
def is_heldout(key: str) -> bool                 # zlib.crc32(key) % 10 == 0
```

- A "result" segment must directly follow a "call" segment and must equal what the tool returns for that call
  (for `calc`), or be a valid sampled value (for `clock`, `rand`).
- **Split.** `split="train"` never yields a sample whose *open-class argument* is held out; `split="eval"` yields only
  held-out arguments. The open-class argument is the free variable of the task: the word for string skills, the operand
  tuple for arithmetic, the name/value for memory skills, and so on (`is_heldout` of a canonical string form of it).
  Canned skills (fixed question -> fixed answers) ignore the split.
- **Determinism.** A sample's content depends only on `rng` and `split`.
- **Limits.** `user` is 1..96 characters and a fixed point of `normalize`; encoded samples are at most 400 tokens;
  all characters are in the vocabulary; outputs are plain ASCII.
- **accept.** When the model may legitimately answer in several ways (random choice among canned variants), `accept`
  lists every acceptable segments list for that exact (user, mem, calc) input and `segments` is one of them chosen
  uniformly. Deterministic skills leave `accept=None`.
- **No conflicts.** The same user text must never be produced by two different skills, unless their inputs can
  never coincide: the two see opposite calculator states, or one sees only an empty notebook and the other never does.
- **Family modules.** `mote.curriculum` imports `core` and then the family modules `talk` (chat, self, help, fallback),
  `knowledge` (facts, fun), `arith` (calc, mental, word, tool), `symbols` (str, num), `memory_skills` (mem). The environment
  variable `MOTE_FAMILIES` (comma-separated module names) restricts which family modules are imported.

Sentence style for all outputs: short, friendly, plain; sentence case; ends with `.`, `!` or `?`.

### 10.2 Skill catalog

Notation: `U` = user text, `A` = raw output without the final `<eot>`. `[calc]` = calculator on, `[nocalc]` = off.
"Phrasings" are examples; families add natural paraphrases, but output formats are fixed as written here.
Unless a skill depends on them, `mem` is `background_mem` and `calc` is `background_calc`.

**chat.*** (canned small talk; 2-3 answer variants each; uses the name when the notebook has one)
- `chat.greet`: hi / hello / hey / good morning ... -> `Hello!` variants; with `name=N`: `Hello, N!` variants.
- `chat.bye`, `chat.thanks`, `chat.howareyou`, `chat.feelings` (i'm happy/sad/tired/bored ...), `chat.compliment`,
  `chat.insult` (stay kind), `chat.laugh`, `chat.love`, `chat.yesno` (yes/no/ok/maybe), `chat.sorry`, ...

**self.*** (canned; honest self-description and a tiny AI glossary)
- who/what are you, who made you, how do you work, how were you trained, how big are you / how many parameters,
  are you alive / conscious / human, do you have feelings, are you chatgpt / claude / gpt, where do you live,
  what is a neural network / transformer / attention / token / parameter / training / temperature / language model / ai.
- Facts to state truthfully: name Mote; a miniature AI; a transformer neural network with about 1.2 million parameters,
  6 layers, 4 attention heads per layer; reads and writes one character at a time; trained from scratch on practice
  conversations; runs entirely in the browser; built with Claude Code; not conscious, no feelings; many thousands of
  times smaller than the big assistants.

**help.*** `help.skills`: help / what can you do / show examples -> one canned overview of the skills with example prompts.

**facts.*** (canned knowledge, ~200 facts): capitals, opposites, animal sounds, number of legs, colors of things,
time units (days in a week ...), planets, hello/thank you in a few languages.
- Unknown member of an open category: `U: what is the capital of zubrowka` -> `I don't know the capital of Zubrowka.`
  (same idea for opposites: `I don't know the opposite of X.`), so the model learns the boundary of its knowledge.

**fun.***
- `fun.joke`: tell me a joke ... -> one of ~20 short original jokes (accept = all).
- `fun.fact`: tell me a fun fact ... -> one of ~15 true fun facts (accept = all).
- `fun.story`: tell me a story [about a/an/the X] -> a 2-3 sentence story from a small grammar with random hero name,
  adjective, place, object and ending; with a topic X (one word) the hero is an X. `pattern` validates the shape.

**calc.*** `[calc]` (every arithmetic request goes through the tool)
- `calc.symbolic`: `U` = optional lead-in (what is / what's / calculate / compute / solve ...) + an expression with
  integers or decimals, operators `+ - * / ^`, parentheses, optional spaces, optional ` x ` for times, optional
  thousands commas, optional trailing `=`. `E` = the expression in calc syntax (spaces and commas removed, `x` -> `*`).
  `A: <call>calc:E</call><result>R</result>E = R.`
- `calc.words`: `a plus b`, `add a and b`, `a minus b`, `subtract b from a` (-> `a-b`), `a times b`, `multiply a by b`,
  `a divided by b`, `divide a by b`, `p percent of a` / `p% of a` (-> `a*p/100`), `a squared` (-> `a^2`), `a cubed` (-> `a^3`),
  `a to the power of b` (-> `a^b`), `double a` (-> `a*2`), `half of a` (-> `a/2`). Same output format.
- `calc.error`: results `error:div0` -> `I can't divide by zero.`; `error:syntax` -> `I couldn't read that as a math problem.`;
  `error:big` -> `That number is too big for me.`; `error:pow` -> `I can only do whole-number powers up to 64.`
  (after the call and result, the answer is just that sentence). `error:tool` and `error:off` can only arise when the
  model itself misbehaves; they exist in the runtime but are not part of the curriculum.
- `calc.unsupported`: square roots, sin/cos, logarithms, factorials ... -> `I can only add, subtract, multiply, divide and take powers.`

**mental.*** `[nocalc]` (the same requests as calc.symbolic / calc.words, answered without the tool)
- `mental.add`: `a+b` with 0 <= a, b <= 9999. Column addition right to left; a missing digit is 0; a carry is written `+1`.
  `U: what is 4827+1956` -> `A: <think>7+6=13, 2+5+1=8, 8+9=17, 4+1+1=6</think>4827+1956 = 6783.`
  `4827+56` -> think `7+6=13, 2+5+1=8, 8+0=8, 4+0=4`; `9999+1` -> think `9+1=10, 9+0+1=10, 9+0+1=10, 9+0+1=10`, answer `10000`.
- `mental.sub`: `a-b` with 0 <= a, b <= 9999. If a >= b: column subtraction right to left over the digits of a; a missing digit
  of b is 0; borrow-in is written `-1`; when the top digit is too small it is written with a leading 1 (borrowing ten).
  `4827-1956` -> `<think>7-6=1, 12-5=7, 18-9-1=8, 4-1-1=2</think>4827-1956 = 2871.` Leading zeros of the result are dropped
  (`1000-999` -> think `10-9=1, 10-9-1=0, 10-9-1=0, 1-0-1=0`, answer `1`). If a < b: the think starts with `flip, ` followed by
  the steps for `b-a`, and the answer is negative: `5-9` -> `<think>flip, 9-5=4</think>5-9 = -4.`
- `mental.times`: `a*b` with 0 <= a, b <= 12 -> direct answer `7*8 = 56.` (no think); a two-digit times a one-digit number
  is worked out in steps: `<think>30*6=180, 4*6=24, 180+24=204</think>34*6 = 204.`
- `mental.toohard`: anything else arithmetic (an operand above 9999 for + or -, other products beyond 12x12, division, powers,
  decimals, parentheses, three or more operands, percent) -> `That's too hard to do in my head. Switch my calculator on and try again.`
- The echoed expression `E` follows the same rules as in calc.*.

**word.*** (word problems; four types with fixed rationales and answer sentences)

| type | rationale (think) | expression | answer |
|---|---|---|---|
| gain | `a and b more is a+b` | `a+b` | `That makes R.` |
| lose | `a take away b is a-b` | `a-b` | `That leaves R.` |
| groups | `a groups of b is a*b` | `a*b` | `That is R in total.` |
| share | `a split into b is a/b` | `a/b` | `Each one gets R.` |

- `[calc]`: `A: <think>5 and 7 more is 5+7</think><call>calc:5+7</call><result>12</result>That makes 12.`
- `[nocalc]`, expression within mental limits (+/- as mental.add/sub, * as mental.times):
  `+/-`: the steps follow the rationale inside the same think, after `. `:
  `<think>5 and 7 more is 5+7. 5+7=12</think>That makes 12.`; `*` within 12x12: `<think>3 groups of 4 is 3*4</think>That is 12 in total.`
- `[nocalc]`, otherwise: `<think>rationale</think>That's too hard to do in my head. Switch my calculator on and try again.`

**str.*** (one word `w` of 2..12 letters a-z; dictionary words and random letter strings)
- `str.reverse`: reverse w / spell w backwards / w backwards -> `banana reversed is ananab.`
- `str.length`: how many letters in w / how long is the word w -> `<think>b1 a2 n3 a4 n5 a6</think>banana has 6 letters.`
- `str.count`: how many a's in w / how many times does a appear in w -> the think lists the letters separated by spaces,
  each match followed by the running count: `<think>b a1 n a2 n a3</think>There are 3 a's in banana.`
  (`There is 1 b in banana.`, `There are 0 z's in banana.`)
- `str.spell`: spell w -> `b-a-n-a-n-a.`
- `str.upper`: uppercase w / w in capitals / shout w -> `BANANA.`
- `str.first`, `str.last`: `The first letter of banana is b.` / `The last letter of banana is a.`
- `str.multi`: a string request with two or more words as the argument -> `I can only do that with one word at a time.`

**num.*** (integers, no think)
- `num.compare`: `which is bigger a or b` -> `X is bigger.` (or `They are equal.`); `which is smaller a or b` -> `X is smaller.`;
  `is a bigger than b` -> `Yes, a is bigger than b.` | `No, a is smaller than b.` | `No, they are equal.`;
  `is a smaller than b` -> `Yes, a is smaller than b.` | `No, a is bigger than b.` | `No, they are equal.` (0..99999)
- `num.sort`: sort 2..6 integers 0..999 (separated by `, ` or spaces) -> ascending `1, 5, 12, 40.`; descending when asked.
  The list goes through the tool: `<call>sort:up 40,1,12,5</call><result>…</result>`.
- `num.parity`: `is n even` -> `Yes, n is even.` | `No, n is odd.`; `is n odd` -> `Yes, n is odd.` | `No, n is even.`;
  `is n even or odd` -> `n is even.` | `n is odd.` (up to 9 digits)
- `num.minmax`: largest / smallest of a list (2..6 integers 0..999) -> `The largest is X.` | `The smallest is X.` (also through `sort`)
- `num.count`: `count from a to b` (up or down, at most 15 numbers, 0..100), `count to n` (from 1) -> `3, 4, 5, 6, 7, 8, 9.`;
  more than 15 numbers -> `That's too many to count. Ask me for 15 numbers or fewer.`
- `num.next`: `what comes after n` -> `After n comes n+1.`; `what comes before n` (n >= 1) -> `Before n comes n-1.` (0..99999)

**meaning.*** (words; `py/mote/curriculum/meaning.py`)
- `meaning.define`: `what does brave mean` -> `Brave means not letting fear stop you.`; `meaning.define_unknown` ->
  `I don't know what zorbak means yet.`
- `meaning.same`: `another word for big` -> `Another word for big is large.`; `meaning.same_unknown` -> `I don't know another word for pencil.`
- `meaning.kind`: `is a carrot a fruit` -> `No, a carrot is a vegetable, not a fruit.` | `Yes, a cat is an animal.`
- `meaning.which`: `which one is a color: dog, red, car` -> `Red is a color.`
- `meaning.read`: a sentence or two and a question about it -> a short answer.

**history.*, space.*, country.*, sent.*, math.*, code.*** (tables and generators in `topics.py`, `sentences.py`, `maths.py` and
`coding.py`): facts about history, space and countries; making, fixing and changing sentences; two-step stories, averages,
shapes and missing numbers; what coding words mean and small drawings for the page's Code tab.

**mem.*** (the notebook; labels from section 4)
- `mem.set.<key>`: the user states a fact -> note + acknowledgement.
  `U: my name is mark` -> `A: <note>name=Mark</note>Nice to meet you, Mark!`
  other keys: `<note>key=value</note>Got it, your LABEL is VALUE.` (`i live in new york` -> `<note>city=New York</note>Got it, your city is New York.`)
  Typical phrasings: name: my name is X / call me X / i'm X / i am X; age: i am N / i'm N years old / my age is N;
  city: i live in X / i'm from X; job: i am a X / i work as a X / my job is X; pet: my dog is called X / my pet's name is X;
  color: my favorite color is X; food: my favorite food is X; hobby: my hobby is X.
  (`i'm X`: a number is an age, `a/an X` is a job, a known feeling word is chat.feelings, anything else is a name.)
- `mem.recall.<key>`: `what is my name` ... -> `Your LABEL is VALUE.`; when the key is absent: `I don't know your LABEL yet.`
- `mem.list`: what do you know about me / what do you remember -> `I remember: LABEL is VALUE, LABEL is VALUE.` in notebook
  order (`I remember: name is Mark, favorite color is blue.`); empty notebook: `My notebook is empty. Tell me about yourself!`
- `mem.forget`: forget my name -> `<note>name=</note>OK, I forgot your name.`
- `mem.clear`: forget everything / clear your memory -> `<note>*=</note>Done. My notebook is empty now.`
- `mem.age_math`: `how old will i be in n years` (age in notebook) -> `[calc]` `<call>calc:AGE+n</call><result>R</result>In n years you will be R.`;
  `how old was i n years ago` -> `calc:AGE-n` and `n years ago you were R.`; `[nocalc]` the same with mental.add/sub think instead of the call;
  no age in the notebook -> `I don't know your age yet.`
- `mem.unsupported`: asked to remember something outside the eight keys -> `I can only remember your name, age, city, job, pet, favorite color, favorite food and hobby.`

**tool.*** (not affected by `<nocalc>`)
- `tool.time`: what time is it -> `<call>clock:time</call><result>14:32</result>It's 14:32.`
- `tool.date`: what's the date / what is today's date -> `<call>clock:date</call><result>Friday, December 25, 2026</result>Today is Friday, December 25, 2026.`
- `tool.weekday`: what day is it -> same call -> `Today is Friday.`; `tool.month`: what month is it -> `It's December.`; `tool.year`: what year is it -> `It's 2026.`
- `tool.dice`: roll a dice -> `<call>rand:1-6</call><result>4</result>You rolled a 4.`; `roll a d20` -> `rand:1-20`.
- `tool.coin`: flip a coin -> `<call>rand:coin</call><result>heads</result>It's heads.`
- `tool.pick`: pick a number between a and b -> `<call>rand:a-b</call><result>r</result>I pick r.`; no range given -> `rand:1-100`.

**fallback.***
- `fallback.unknown`: a question or request outside every skill -> a short honest refusal that says what Mote can do and suggests `help`.
- `fallback.gibberish`: keyboard mashing -> `I didn't understand that. Type "help" to see what I can do.`
- `fallback.number`: a bare integer and nothing else -> one fixed friendly answer suggesting what to do with a number.
  (A text is arithmetic only if it contains an operator or an arithmetic phrasing.)

## 11. Eval set (`web/data/evalset.json`)

Written by Python from `split="eval"` samples:

```json
{"version":1,"cases":[{"skill":"calc.symbolic","mem":[["name","Mark"]],"calc":true,"user":"what is 2+2",
  "accept":["<call>calc:2+2</call><result>4</result>2+2 = 4.<eot>"],"results":["4"],"pattern":null}]}
```

`accept` holds raw output strings; `results` the scripted tool results in call order (the exam feeds these instead of
running clock/rand; `calc` results are also listed and must equal the real tool's output). A case passes when greedy
decoding (temperature 0) with constrained decoding produces a raw output equal to one of `accept`, or, when `pattern`
is set, fully matching the regex. If the model issues a call but no scripted result is left, the case fails.
