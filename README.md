# Mote

A miniature AI: a transformer with about 1.2 million parameters, trained from scratch, that you can
talk to and look inside. Everything runs in the browser, with no server and no libraries.

> **Status: a trained model is in `web/model/`.** On the exam it gets 98.6% of 416 never-seen questions and all 416
> fixed phrases right. Freely worded messages go less well: see [How good is it](#how-good-is-it).

## What it can do

- **Chat**, one turn at a time: greetings, questions about itself, a few hundred facts, jokes and short stories.
- **Sums**, with an exact calculator it has to call, or in its head with a scratchpad you can read.
- **Word and number games**: reverse, spell, count letters, compare, sort.
- **Remember you**: it writes your name, age, city and so on into a small notebook, and uses it later.
- **Tools**: a clock and dice.
- **Say no**: when something is outside what it learned, it is trained to say so.

The page also has an **inspector** (for every character: what else it considered, its best guess after each layer,
and where each attention head looked), a held-out **exam** you can run yourself, and a **lab** that trains a brand-new
tiny transformer in your browser tab while you watch.

## How good is it

| Test | Result |
|---|---|
| Exam questions built from numbers, words and names never used in training | 410 of 416 (98.6%) |
| Exam questions that are fixed phrases, such as greetings, seen in training | 416 of 416 |
| 40 freely worded messages, written before the last round of fixes and read only after it | about 35 of 40 |

The exam reuses the sentence patterns Mote practised, so it shows that Mote learned the rules, not that it
understands any wording. None of the never-seen exam prompts turned up in a million freshly generated training
samples. Reword a request unusually and it may refuse, or misread it.

## What it is not

Mote is not a general assistant. It has a fixed set of skills, knows only what a program taught it, and is many
thousands of times smaller than the large language models people use every day.

## Run it

The page is plain files; it only needs to be served over HTTP.

```sh
python3 -m http.server -d web 8000     # then open http://localhost:8000
```

Or talk to it in a terminal (Node 22):

```sh
node tools/chat.mjs "my name is Sam" "what is 4827 * 1956?" "reverse banana"
node tools/exam.mjs                     # the held-out exam, as the browser runs it
```

## How it works

- **The model.** A decoder-only transformer (6 layers, 4 attention heads, 128 wide, SwiGLU, RMSNorm, rotary
  positions, tied embeddings), 1,220,352 parameters. One token is one character.
- **The agent runtime.** The model writes `<think>…</think>` to work something out, `<call>calc:12*34</call>` to use a
  tool, and `<note>city=Lisbon</note>` to remember something. Constrained decoding keeps its output well-formed. The
  notebook is all it carries from one turn to the next.
- **The engine.** Inference and training in plain JavaScript with hand-written backpropagation, checked against a
  PyTorch reference down to the gradients.
- **The curriculum.** Synthetic practice conversations covering 104 skills. For every skill with open-ended inputs
  (numbers, words, names) a tenth of the inputs is held out of training, so the exam measures whether Mote learned the
  rule and not just the examples. Fixed phrases such as "hello" have nothing to hold out, and the exam reports them
  separately.

## Train it yourself

Needs Python 3.13 (what it was built with) and a CPU; there is no GPU code.

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy pytest

PYTHONPATH=py python -m mote.train --out runs/mote --minutes 80 --optimizer muon --muon-lr 0.012
PYTHONPATH=py python -m mote.export runs/mote                # writes web/model and web/data
node tools/exam.mjs --write web/data/results.json
```

## Tests

```sh
PYTHONPATH=py python -m pytest py/tests -q
npm test                                # JavaScript engine and runtime
npm run e2e                             # the page in Chromium (needs Playwright and a trained model)
```

## Layout

| Path | Contents |
|---|---|
| `docs/SPEC.md` | The technical contract between the Python and JavaScript sides |
| `shared/` | Vocabulary, cross-language test vectors, PyTorch parity fixtures |
| `py/mote/` | Reference model, curriculum, trainer, export |
| `web/engine/` | JavaScript transformer: inference, backpropagation, optimizer |
| `web/runtime/` | JavaScript agent runtime: tools, notebook, constrained decoding, exam |
| `web/app/`, `web/lab/` | The page: chat, inspector, exam, about, and the training lab |
| `tools/` | Command-line chat and exam |
