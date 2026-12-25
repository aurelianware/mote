# Mote

A miniature AI: a transformer with about 1.2 million parameters, trained from scratch, that you can
talk to and look inside. Everything runs in the browser, with no server and no libraries.

> **Status: under construction.** On `main` now: the specification, the Python core and reference model, and the
> JavaScript engine, each with passing tests. Still to come: the skill curriculum, the trainer, the agent runtime
> and the web app, so some of what this page describes does not exist yet. There is no trained model yet, and no
> accuracy figures until there is one to measure.

## What it is

- **The model.** A decoder-only transformer (6 layers, 4 attention heads per layer, 1,220,352 parameters) that
  reads and writes one character at a time.
- **The agent runtime.** Mote can think step by step, call tools (a calculator, a clock, dice), and keep a small
  notebook of facts you tell it. Constrained decoding keeps its output well-formed.
- **The engine.** Inference and training in plain JavaScript, with hand-written backpropagation. It is checked
  against a PyTorch reference implementation, down to the gradients.
- **The curriculum.** Synthetic practice conversations covering about 70 skills. Part of every skill's inputs is
  held out of training, so the exam measures generalisation rather than recall.

## What it is not

Mote is not a general assistant. It has a fixed set of skills, knows only a small set of facts, and is many
thousands of times smaller than the large language models people use every day.

## Layout

| Path | Contents |
|---|---|
| `docs/SPEC.md` | The technical contract between the Python and JavaScript sides |
| `shared/` | Vocabulary, cross-language test vectors, PyTorch parity fixtures |
| `py/mote/` | Reference model, curriculum, trainer |
| `web/engine/` | JavaScript transformer: inference, backpropagation, optimizer |
| `web/runtime/` | JavaScript agent runtime: tools, notebook, constrained decoding |

## Running the tests

Needs Python 3.13 and Node 22. From the repository root:

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy pytest
PYTHONPATH=py python -m pytest py/tests -q

node --test tests/js/*.test.mjs
```
