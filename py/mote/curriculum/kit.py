"""Helpers shared by the skill families: canned answers and the mental-arithmetic traces."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from .core import Sample, Segment, Work, background_calc, background_mem, decorate, skill

TOO_HARD = "That's too hard to do in my head. Switch my calculator on and try again."


def say(text: str) -> list[Segment]:
    return [("text", text)]


def canned(
    name: str,
    users: Sequence[str],
    answers: Sequence | Callable[[list[tuple[str, str]]], Sequence],
    *,
    weight: float,
    kind: str | None = "question",
    examples: Sequence[str] = (),
) -> None:
    """Register a skill with a fixed set of questions and a fixed set of acceptable answers.

    ``answers`` is a list (or a function of the notebook returning one) whose items are
    either plain strings or complete segment lists. ``kind`` selects the politeness
    wrappers of ``decorate``; ``None`` leaves the question as it is.
    """

    @skill(name, weight=weight, examples=examples, canned=True)
    def generate(rng, split):
        mem = background_mem(rng, split)
        options = answers(mem) if callable(answers) else answers
        accept = [say(option) if isinstance(option, str) else list(option) for option in options]
        user = rng.choice(users)
        if kind:
            user = decorate(rng, user, kind)
        chosen = rng.choice(accept)
        return Sample(name, user, chosen, mem, background_calc(rng), accept if len(accept) > 1 else None)


def parse_facts(text: str) -> list[tuple[list[str], str]]:
    """``question ; other wording => answer`` lines as (questions, answer) pairs."""
    table = []
    for line in filter(None, text.strip().split("\n")):
        questions, answer = line.split(" => ")
        table.append(([q.strip() for q in questions.split(" ; ")], answer.strip()))
    return table


def fact_table(name: str, table: list[tuple[list[str], str]], weight: float, examples: tuple[str, ...]) -> None:
    """One skill over a table of (acceptable questions, answer) facts.

    With more effort Mote first writes down which question it was asked, in its plainest wording.
    """

    @skill(name, weight=weight, examples=examples, canned=True)
    def generate(rng, split):
        questions, answer = rng.choice(table)
        other = rng.choice(table)[0][0]
        user = decorate(rng, rng.choice(questions), "question")
        return Sample(name, user, say(answer), background_mem(rng, split), background_calc(rng),
                      work=Work(f"asked: {questions[0]}", None if other == questions[0] else f"asked: {other}"))


def known(word: str) -> Work:
    return Work(f"{word}: i know it", f"{word}: not learned")


def not_known(word: str) -> Work:
    return Work(f"{word}: not learned", f"{word}: i know it")


# ----------------------------------------------------------------------------
# Mental arithmetic: column addition and subtraction, right to left (SPEC 10.2)
# ----------------------------------------------------------------------------


def add_trace(a: int, b: int) -> str:
    """``add_trace(4827, 1956)`` -> ``"7+6=13, 2+5+1=8, 8+9=17, 4+1+1=6"``."""
    x, y = str(a)[::-1], str(b)[::-1]
    steps, carry = [], 0
    for i in range(max(len(x), len(y))):
        p = int(x[i]) if i < len(x) else 0
        q = int(y[i]) if i < len(y) else 0
        total = p + q + carry
        steps.append(f"{p}+{q}{'+1' if carry else ''}={total}")
        carry = total // 10
    return ", ".join(steps)


def sub_trace(a: int, b: int) -> str:
    """``sub_trace(4827, 1956)`` -> ``"7-6=1, 12-5=7, 18-9-1=8, 4-1-1=2"``.

    For ``a < b`` the trace starts with ``flip, `` and works out ``b - a``.
    """
    if a < b:
        return "flip, " + sub_trace(b, a)
    x, y = str(a)[::-1], str(b)[::-1]
    steps, borrow = [], 0
    for i in range(len(x)):
        p = int(x[i])
        q = int(y[i]) if i < len(y) else 0
        top, needs = (p + 10, 1) if p - q - borrow < 0 else (p, 0)
        steps.append(f"{top}-{q}{'-1' if borrow else ''}={top - q - borrow}")
        borrow = needs
    return ", ".join(steps)
