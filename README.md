# Mote

A miniature AI: a transformer with about 1.2 million parameters, trained from scratch, that you can
talk to and look inside. Everything runs in the browser, with no server and no libraries.

**Try it: <https://aurelianware.com/mote/>**

> The trained model is in `web/model/`. It answers 97.6% of never-seen exam questions exactly, but freely worded
> messages go less well: see [How good is it](#how-good-is-it).

## What it can do

- **Chat**, one turn at a time: greetings, questions about itself, a few hundred facts, jokes and short stories.
- **Sums**, with an exact calculator it has to call, or in its head with a scratchpad you can read.
- **Words**: what about 550 words mean, words that mean the same, what kind of thing something is, and short questions
  about a sentence.
- **Word and number games**: reverse, spell, count letters, compare, sort.
- **Remember you**: it writes your name, age, city and so on into a small notebook, and uses it later.
- **Tools**: a sorter, a clock and dice.
- **Say no**: when something is outside what it learned, it is trained to say so.

The page also has an **inspector** (for every character: what else it considered, its best guess after each layer,
and where each attention head looked), a held-out **exam** you can run yourself, and a **lab** that trains a brand-new
tiny transformer in your browser tab while you watch.

## How good is it

Measured on the shipped model, in the JavaScript engine the page uses:

| Test | Result |
|---|---|
| Exam questions built from numbers, words and names never used in training | 445 of 456 (97.6%) |
| Exam questions that are fixed phrases, such as greetings, all seen in training | 440 of 440 |
| [40 freely worded messages](tests/freeform/3-third.txt), judged again after the word lessons | 31 of 40 |

The exam reuses the sentence patterns Mote practised, so it shows that Mote learned the rules behind them, not that
it understands any wording. (None of the never-seen exam prompts turned up in a million freshly generated training
samples.) The free-form messages were written and judged by hand, counting an honest "I don't know" as fine where
Mote has no such skill. Some of the failures:

- "i've got a cat called Pixel" notes "cat called" as **your** job.
- "i had a great day" gets the reply "No, had a great to here place."
- "put these in order: pear, apple, mango" gets the reply "Apple is apple."
- "ok bye then" is refused.

Two weak spots came with the word lessons. For a word it was never taught, a model sometimes makes up a meaning ("A bean
is an animal") instead of saying it does not know. And it can answer "No" to a true yes-or-no question ("is saturn a
planet"), when practice only ever showed it the wrong pairs for that word.

The word lessons did not move the free-form number. A model this small picks
up the phrasings it is shown more than it generalises to new ones.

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
- **The curriculum.** Synthetic practice conversations covering 112 skills. For every skill with open-ended inputs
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
# to carry on from a finished run, for example after changing the curriculum:
#   python -m mote.train --out runs/more --init runs/mote/ckpt.pt --minutes 20 --optimizer muon --muon-lr 0.005
PYTHONPATH=py python -m mote.export runs/mote                # writes web/model and web/data
node tools/exam.mjs --write web/data/results.json
```

The shipped model was made this way in stages on four CPU cores, about three hours of training in all.

### The four models

| Model | Plan (preview) | Parameters | Training | Unseen exam questions |
|---|---|---|---|---|
| Mote Mini | Free | 208,512 | 140 min | 552 of 664 (83.1%) |
| Mote | Pro, Max | 1,220,352 | 391 min | 605 of 632 (95.7%) |
| Mote Big | Ultra | 4,849,152 | 490 min | 622 of 664 (93.7%) |
| Mote Ultra | Ultra | 10,665,216 | 610 min | 632 of 664 (95.2%) |

All four also learned history, space, countries, coding and sentences, so the exam has more questions than before.
Before that last round, Mini, Mote and Big got 71.1%, 74.6% and 75.5% of this exam. Mote Ultra has the most
room to grow: it saw about as many examples as Big, with twice the parameters to fill.

All four have since had chat lessons, and their exams now have chat questions too. The lessons grew between runs, so the
rows are not quite comparable. Without those lessons Mini got 462 of the same 664 (69.6%), Big 529 (79.7%), Ultra 523 (78.8%) and Mote 530 of 632 (83.9%).
The chat lessons cost a little elsewhere: on the earlier exam Mini went from 492 to 476, Mote from 553 to 538, Big from 560 to 548 and Ultra from 555 to 533 of 568
(8 of those are only a reworded "I don't know").

Low effort skips the working out: on 552 unseen questions Mote got 504 right at Low and 537 at Medium.

Effort is picked next to the model. High, Extra high and Maximum look back over each reply and warn when Mote hesitated.
On two sets of about 1,400 unseen questions, asked of a test model, the three levels caught 14, 37 and 48 of 53 wrong answers, and doubted 35, 94
and 208 of about 2,770 right ones. Writing longer thoughts or voting between several tries did not make answers better.

Mini, Big and Ultra live in `web/models/`. `MOTE_SIZE` is what the model says about its own size, so set it for training
and for the export:

```sh
export PYTHONPATH=py MOTE_SIZE="209 thousand,4,4"
python -m mote.train --out runs/mini --minutes 25 --config d_model=64,n_layer=4,n_head=4,mlp_hidden=176 --optimizer muon --muon-lr 0.012
python -m mote.export runs/mini --web web/models/mini
export MOTE_SIZE="4.8 million,6,8"
python -m mote.train --out runs/big --minutes 150 --config d_model=256,n_layer=6,n_head=8,mlp_hidden=704 --optimizer muon --muon-lr 0.012 --probe-every-min 8 --eval-every-min 20
python -m mote.export runs/big --web web/models/big
export MOTE_SIZE="10.6 million,6,8"   # Mote Ultra: d_model=384,n_layer=6,n_head=8,mlp_hidden=1024, --muon-lr 0.0107, 420 min, then 80 min at 0.006
# each then had a second round for the word lessons, with --init, --peak-lr 0.002 and:
#   Mini 25 min at --muon-lr 0.010, Mote 60 min at 0.008, Big 110 min at 0.006
# in the last round each learned the topic lessons too, with --init, --peak-lr 0.002 and --probe-every-min 7:
#   Mini 50 min at --muon-lr 0.01, Mote 75 + 60 min at 0.012 then 0.01, Big 150 min at 0.008
# then, for each: node tools/exam.mjs --model <dir>/model/mote.json --cases <dir>/data/evalset.json --write <dir>/data/results.json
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
