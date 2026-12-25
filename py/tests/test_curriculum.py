"""The skill families: worked traces are correct, SPEC examples come out exactly, and all skills pass the checker."""

from __future__ import annotations

import random
import re

from mote.curriculum import core
from mote.curriculum.arith import mental_segments, word_segments
from mote.curriculum.check import check_all
from mote.curriculum.kit import add_trace, sub_trace
from mote.curriculum.memory_skills import age_segments
from mote.curriculum.symbols import compare_answer, count_sentence, count_trace, length_trace

STEP_ADD = re.compile(r"(\d+)\+(\d+)(\+1)?=(\d+)")
STEP_SUB = re.compile(r"(\d+)-(\d+)(-1)?=(\d+)")


def raw(segments):
    return core.raw_output(segments).removesuffix("<eot>")


def replay_add(trace: str) -> int:
    """Recompute a sum from its column trace, checking every step and carry."""
    digits, carry = [], 0
    for step in trace.split(", "):
        p, q, plus, total = STEP_ADD.fullmatch(step).groups()
        assert bool(plus) == bool(carry)
        assert int(p) + int(q) + carry == int(total)
        digits.append(int(total) % 10)
        carry = int(total) // 10
    return carry * 10 ** len(digits) + sum(d * 10**i for i, d in enumerate(digits))


def replay_sub(trace: str) -> int:
    digits, borrow = [], 0
    for step in trace.split(", "):
        top, q, minus, result = STEP_SUB.fullmatch(step).groups()
        assert bool(minus) == bool(borrow)
        assert int(top) - int(q) - borrow == int(result) and 0 <= int(result) <= 9
        borrow = int(top) >= 10
        digits.append(int(result))
    assert not borrow
    return sum(d * 10**i for i, d in enumerate(digits))


def test_column_traces_against_brute_force():
    rng = random.Random(0)
    values = [0, 1, 9, 10, 99, 100, 999, 1000, 9999] + [rng.randrange(10**rng.randint(1, 4)) for _ in range(400)]
    for a in values:
        for b in rng.sample(values, 25):
            assert replay_add(add_trace(a, b)) == a + b
            trace = sub_trace(a, b)
            assert trace.startswith("flip, ") == (a < b)
            assert replay_sub(trace.removeprefix("flip, ")) == abs(a - b)


def test_spec_examples_character_for_character():
    assert add_trace(4827, 1956) == "7+6=13, 2+5+1=8, 8+9=17, 4+1+1=6"
    assert add_trace(4827, 56) == "7+6=13, 2+5+1=8, 8+0=8, 4+0=4"
    assert add_trace(9999, 1) == "9+1=10, 9+0+1=10, 9+0+1=10, 9+0+1=10"
    assert sub_trace(4827, 1956) == "7-6=1, 12-5=7, 18-9-1=8, 4-1-1=2"
    assert sub_trace(1000, 999) == "10-9=1, 10-9-1=0, 10-9-1=0, 1-0-1=0"
    assert raw(mental_segments(5, 9, "-")) == "<think>flip, 9-5=4</think>5-9 = -4."
    assert raw(mental_segments(7, 8, "*")) == "7*8 = 56."
    assert raw(word_segments("gain", 5, 7, True)) == (
        "<think>5 and 7 more is 5+7</think><call>calc:5+7</call><result>12</result>That makes 12."
    )
    assert raw(word_segments("gain", 5, 7, False)) == "<think>5 and 7 more is 5+7. 5+7=12</think>That makes 12."
    assert raw(word_segments("groups", 3, 4, False)) == "<think>3 groups of 4 is 3*4</think>That is 12 in total."
    assert length_trace("banana") == "b1 a2 n3 a4 n5 a6"
    assert count_trace("banana", "a") == "b a1 n a2 n a3"
    assert count_sentence("banana", "a") == "There are 3 a's in banana."
    assert count_sentence("banana", "b") == "There is 1 b in banana."
    assert count_sentence("banana", "z") == "There are 0 z's in banana."
    assert compare_answer(3, 5, "is_bigger") == "No, 3 is smaller than 5."
    assert compare_answer(4, 4, "smaller") == "They are equal."
    assert raw(age_segments(34, 5, -1, False)) == "<think>14-5=9, 3-0-1=2</think>5 years ago you were 29."
    assert raw(age_segments(34, 1, 1, True)) == (
        "<call>calc:34+1</call><result>35</result>In 1 year you will be 35."
    )


def test_every_skill_passes_the_checker():
    reports, conflicts = check_all(n=120)
    assert len(reports) > 90
    assert conflicts == []
    assert {report.name: report.problems for report in reports if report.problems} == {}
