"""The Python core: tokenizer, normalization, tools, memory notebook, curriculum machinery."""

from __future__ import annotations

import json
import random
import re
from datetime import datetime
from pathlib import Path

import pytest

from mote import vectors
from mote.curriculum import core
from mote.curriculum.check import check_sample
from mote.memory import Memory
from mote.normalize import normalize
from mote.tokenizer import Tokenizer, build_context
from mote.tools import calc, run_tool

ROOT = Path(__file__).resolve().parents[2]
TOKENIZER = Tokenizer()


def cases(name: str) -> list[dict]:
    return json.loads((ROOT / "shared" / "vectors" / f"{name}.json").read_text(encoding="utf-8"))["cases"]


def test_vocabulary_and_tokenizer():
    assert TOKENIZER.vocab_size == 113
    text = "<eot> costs 5€\n"
    ids = TOKENIZER.encode_text(text)
    assert len(ids) == len(text)
    # Typed text can never forge a structural token; the only special it yields is <unk>.
    assert [TOKENIZER.token(i) for i in ids if TOKENIZER.is_special(i)] == ["<unk>"]
    assert TOKENIZER.decode(ids) == "<eot> costs 5\n"  # decode skips specials, <unk> included
    for case in cases("tokenizer"):
        assert TOKENIZER.encode_text(case["text"]) == case["ids"]


def test_normalize_vectors_and_idempotency():
    for case in cases("normalize"):
        assert normalize(case["in"]) == case["out"], case["in"]
    rng = random.Random(1)
    alphabet = "aZ9 ?!.'\"-*/é’“×÷…\u00a0\t\n\u0301😀"
    for _ in range(3000):
        once = normalize("".join(rng.choice(alphabet) for _ in range(rng.randint(0, 130))))
        assert normalize(once) == once and len(once) <= 96


def test_calculator_on_the_spec_examples_and_vectors():
    spec = (ROOT / "docs" / "SPEC.md").read_text(encoding="utf-8")
    examples = re.findall(r"`([^`]+)` -> `([^`]+)`", spec[spec.index("Examples: `2+2`") : spec.index("### 5.2")])
    assert len(examples) >= 15
    for expression, result in examples:
        assert calc(expression) == result, expression
    for case in cases("calc"):
        assert calc(case["expr"]) == case["result"], case["expr"]


def test_tool_dispatch_vectors():
    for case in cases("run_tool"):
        now = datetime(*case["now"])
        assert run_tool(case["call"], now=now, u=case["u"], calculator=case["calculator"]) == case["result"], case


def test_memory_vectors():
    for case in cases("memory"):
        memory = Memory([tuple(entry) for entry in case["start"]])
        for note, want in zip(case["ops"], case["results"], strict=True):
            got = memory.apply(note)
            assert got == {key: value for key, value in want.items() if value is not None}, note
        assert memory.entries() == [tuple(entry) for entry in case["final"]]
        assert memory.serialize() == case["serialized"]


def test_context_vectors():
    for case in cases("context"):
        memory = Memory([tuple(entry) for entry in case["mem"]]).serialize()
        assert build_context(TOKENIZER, memory, case["user"], case["calc"]) == case["ids"]


def test_vectors_on_disk_are_what_the_generator_writes():
    for name, content in vectors.build_all().items():
        path = vectors.VECTORS_DIR / (name if name.endswith(".json") else f"{name}.json")
        assert path.read_text(encoding="utf-8") == content, name


@pytest.fixture
def toy_skill():
    """A string-reversal skill that exists only for the duration of one test."""
    name = "toy.reverse"

    @core.skill(name, examples=("reverse stone",))
    def reverse(rng, split):
        word = core.rand_word(rng, split)
        answer = [("think", "ok"), ("call", "calc:1+1"), ("result", "2"), ("text", f"{word[::-1]}.")]
        user = core.decorate(rng, f"reverse {word}", "command")
        return core.Sample(name, user, answer, core.background_mem(rng, split), True)

    yield name
    core.REGISTRY.pop(name)


def test_encode_supervises_exactly_what_the_model_has_to_write(toy_skill):
    sample = next(core.stream(toy_skill, "train", seed=3))
    ids, mask = core.encode(sample, TOKENIZER)
    assert check_sample(sample, TOKENIZER) == []
    written = TOKENIZER.decode([i for i, m in zip(ids, mask) if m], specials=True)
    word = sample.user.split("reverse ")[1].split()[0]
    assert written == f"<think>ok</think><call>calc:1+1</call>{word[::-1]}.<eot>"
    assert TOKENIZER.decode(ids, specials=True) == sample.prompt() + sample.raw()


def test_train_and_eval_never_share_an_argument(toy_skill):
    def words(split):
        stream = core.stream(toy_skill, split, seed=0)
        return {re.search(r"reverse ([a-z]+)", next(stream).user)[1] for _ in range(800)}

    train, held_out = words("train"), words("eval")
    assert not train & held_out
    assert all(core.is_heldout(word) for word in held_out)
    assert not any(core.is_heldout(word) for word in train)


def test_generation_is_deterministic(toy_skill):
    def draw_ten():
        rng = random.Random(7)
        return [core.generate(rng, "train", {toy_skill: 1.0}) for _ in range(10)]

    assert draw_ten() == draw_ten()
