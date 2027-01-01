"""Word games (str.*) and number games (num.*): the skills where Mote has to compute letter by letter.

Weights are roughly percentages of all training samples.
"""

from __future__ import annotations

import random

from .core import Sample, background_calc, background_mem, decorate, draw, rand_word, skill
from .kit import say
from ..tools import run_tool

# ----------------------------------------------------------------------------
# str.*
# ----------------------------------------------------------------------------


def length_trace(word: str) -> str:
    """``banana`` -> ``b1 a2 n3 a4 n5 a6``."""
    return " ".join(f"{letter}{i}" for i, letter in enumerate(word, 1))


def count_trace(word: str, letter: str) -> str:
    """``banana``, ``a`` -> ``b a1 n a2 n a3``: each match carries the running count."""
    seen, parts = 0, []
    for c in word:
        seen += c == letter
        parts.append(f"{c}{seen}" if c == letter else c)
    return " ".join(parts)


def count_sentence(word: str, letter: str) -> str:
    n = word.count(letter)
    return f"There is 1 {letter} in {word}." if n == 1 else f"There are {n} {letter}'s in {word}."


def _word_skill(name: str, frames: list[str], answer, weight: float, examples: tuple[str, ...]) -> None:
    @skill(name, weight=weight, examples=examples)
    def generate(rng, split):
        word = rand_word(rng, split)
        frame = rng.choice(frames)
        kind = "question" if frame.startswith(("what", "how")) else "command"
        return Sample(name, decorate(rng, frame.format(word), kind), answer(word),
                      background_mem(rng, split), background_calc(rng))


_word_skill(
    "str.reverse",
    ["reverse {}", "reverse {}", "reverse the word {}", "spell {} backwards", "say {} backwards", "{} backwards",
     "what is {} backwards"],
    lambda w: say(f"{w} reversed is {w[::-1]}."),
    4.0, ("Reverse banana", "Spell stressed backwards"),
)
_word_skill(
    "str.length",
    ["how many letters in {}", "how many letters are in {}", "how long is the word {}", "count the letters in {}",
     "length of {}"],
    lambda w: [("think", length_trace(w)), ("text", f"{w} has {len(w)} letters.")],
    2.0, ("How many letters in elephant?",),
)
_word_skill("str.spell", ["spell {}", "spell {}", "spell the word {}", "how do you spell {}", "spell out {}"],
            lambda w: say("-".join(w) + "."), 1.5, ("Spell giraffe",))
_word_skill("str.upper",
            ["uppercase {}", "{} in capitals", "shout {}", "write {} in capital letters", "make {} uppercase",
             "{} in uppercase"],
            lambda w: say(w.upper() + "."), 1.5, ("Shout hello", "Uppercase robot"))
_word_skill("str.first",
            ["what is the first letter of {}", "first letter of {}", "what letter does {} start with"],
            lambda w: say(f"The first letter of {w} is {w[0]}."), 0.5, ("First letter of zebra?",))
_word_skill("str.last",
            ["what is the last letter of {}", "last letter of {}", "what letter does {} end with"],
            lambda w: say(f"The last letter of {w} is {w[-1]}."), 0.7, ("Last letter of orange?",))


def _count_case(rng: random.Random, split: str) -> tuple[str, str]:
    word = rand_word(rng, split)
    repeated = sorted({c for c in word if word.count(c) > 1})
    roll = rng.random()
    if roll < 0.45 and repeated:
        return word, rng.choice(repeated)
    if roll < 0.75:
        return word, rng.choice(word)
    return word, rng.choice("abcdefghijklmnopqrstuvwxyz")


@skill("str.count", weight=3.5, examples=("How many a's in banana?", "How many s's in mississippi?"))
def _count(rng, split):
    word, letter = _count_case(rng, split)
    frame = rng.choice(["how many {c}'s in {w}", "how many {c}'s in {w}", "how many {c}'s are in {w}",
                        "how many times does {c} appear in {w}", "count the {c}'s in {w}", "how many {c} in {w}"])
    return Sample("str.count", decorate(rng, frame.format(c=letter, w=word), "question"),
                  [("think", count_trace(word, letter)), ("text", count_sentence(word, letter))],
                  background_mem(rng, split), background_calc(rng))


@skill("str.multi", weight=0.5, examples=("Reverse green apple",))
def _multi(rng, split):
    first, second = rand_word(rng, split, 2, 9), rand_word(rng, split, 2, 9)
    frame = rng.choice(["reverse {} {}", "spell {} {}", "uppercase {} {}", "how many letters in {} {}",
                        "what is the first letter of {} {}"])
    return Sample("str.multi", decorate(rng, frame.format(first, second), "command"),
                  say("I can only do that with one word at a time."), background_mem(rng, split), background_calc(rng))


# ----------------------------------------------------------------------------
# num.*
# ----------------------------------------------------------------------------


def _number(r: random.Random, digits: int) -> int:
    """A non-negative integer whose number of digits is uniform in 1..digits."""
    d = r.randint(1, digits)
    return r.randint(0 if d == 1 else 10 ** (d - 1), 10**d - 1)


def _close_pair(r: random.Random) -> tuple[int, int]:
    roll = r.random()
    a = _number(r, 5)
    if roll < 0.08:
        return a, a
    if roll < 0.35:  # same length, differing only in a late digit
        b = min(99999, a + r.choice([1, 2, 10, 100])) if r.random() < 0.5 else max(0, a - r.choice([1, 2, 10, 100]))
        return a, b
    if roll < 0.5:  # one starts like the other but is longer: 88 and 808, 12 and 120
        text = str(a)[:4]
        at = r.randint(1, len(text))
        pair = [int(text), int(text[:at] + r.choice(["0", "0", r.choice("123456789")]) + text[at:])]
        r.shuffle(pair)
        return pair[0], pair[1]
    return a, _number(r, 5)


def compare_answer(a: int, b: int, ask: str) -> str:
    if ask in ("bigger", "smaller"):
        if a == b:
            return "They are equal."
        return f"{max(a, b) if ask == 'bigger' else min(a, b)} is {ask}."
    wanted = "bigger" if ask == "is_bigger" else "smaller"
    if a == b:
        return "No, they are equal."
    actual = "bigger" if a > b else "smaller"
    return f"{'Yes' if actual == wanted else 'No'}, {a} is {actual} than {b}."


@skill("num.compare", weight=4.0, examples=("Which is bigger 4071 or 4017?", "Is 12 smaller than 9?"))
def _compare(rng, split):
    a, b = draw(rng, split, _close_pair)
    frame, ask = rng.choice([
        ("which is bigger {a} or {b}", "bigger"), ("which is larger {a} or {b}", "bigger"),
        ("what is bigger {a} or {b}", "bigger"), ("which is smaller {a} or {b}", "smaller"),
        ("which is bigger, {a} or {b}", "bigger"), ("which number is bigger, {a} or {b}", "bigger"),
        ("which is smaller, {a} or {b}", "smaller"), ("what is smaller, {a} or {b}", "smaller"),
        ("is {a} bigger than {b}", "is_bigger"), ("is {a} larger than {b}", "is_bigger"),
        ("is {a} smaller than {b}", "is_smaller"), ("is {a} less than {b}", "is_smaller"),
    ])
    return Sample("num.compare", decorate(rng, frame.format(a=a, b=b), "question"), say(compare_answer(a, b, ask)),
                  background_mem(rng, split), background_calc(rng))


def _numbers(r: random.Random) -> tuple[int, ...]:
    digits = r.choice([2, 3, 3, 4])
    values = [_number(r, digits) for _ in range(r.randint(2, 8))]
    if r.random() < 0.15 and len(values) > 2:
        values[0] = values[-1]  # a duplicate
    return tuple(values)


def _sorted(values, descending: bool) -> list:
    """The call that sorts them, and its result."""
    call = f"sort:{'down' if descending else 'up'} {','.join(map(str, values))}"
    return [("call", call), ("result", run_tool(call))]


def typed_list(r: random.Random, values) -> str:
    """``3, 1, 2`` / ``3 1 2`` / ``3, 1 and 2``."""
    words = [str(v) for v in values]
    separator = r.choice([", ", ", ", " "])
    if r.random() < 0.15:
        return separator.join(words[:-1]) + " and " + words[-1]
    return separator.join(words)


def _listing(values) -> str:
    return ", ".join(map(str, values)) + "."


@skill("num.sort", weight=2.5, examples=("Sort 42, 7, 19, 3", "Sort 5 90 11 from largest to smallest"))
def _sort(rng, split):
    values = draw(rng, split, _numbers)
    frame, descending = rng.choice([
        ("sort {}", False), ("sort {}", False), ("sort these numbers: {}", False),
        ("sort {} from smallest to largest", False), ("order {}", False), ("put {} in order", False),
        ("sort {} from largest to smallest", True), ("sort {} in descending order", True),
        ("sort {} high to low", True), ("sort {} from biggest to smallest", True), ("sort {} low to high", False),
        ("put {} in order from biggest to smallest", True), ("put {} in order from smallest to biggest", False),
        ("put these numbers in order: {}", False), ("order {} from largest to smallest", True),
        ("sort {} from big to small", True), ("sort these from big to small {}", True), ("sort big to small {}", True),
        ("put these biggest to least {}", True), ("put these from biggest to smallest: {}", True),
        ("sort from high to low: {}", True), ("sort {} from small to big", False), ("sort small to big {}", False),
        ("put these smallest to biggest {}", False), ("sort from low to high: {}", False),
    ])
    return Sample("num.sort", decorate(rng, frame.format(typed_list(rng, values)), "command"),
                  _sorted(values, descending) + say(_listing(sorted(values, reverse=descending))), background_mem(rng, split), background_calc(rng))


@skill("num.minmax", weight=1.2, examples=("Largest of 12, 80, 33",))
def _minmax(rng, split):
    values = draw(rng, split, _numbers)
    frame, choose = rng.choice([
        ("what is the largest of {}", max), ("largest of {}", max), ("which is the biggest: {}", max),
        ("what is the biggest number in {}", max), ("max of {}", max), ("smallest of {}", min),
        ("what is the smallest of {}", min), ("what is the smallest number in {}", min), ("min of {}", min),
    ])
    word = "largest" if choose is max else "smallest"
    return Sample("num.minmax", decorate(rng, frame.format(typed_list(rng, values)), "question"),
                  _sorted(values, choose is max) + say(f"The {word} is {choose(values)}."), background_mem(rng, split), background_calc(rng))


@skill("num.parity", weight=0.8, examples=("Is 4827 even or odd?",))
def _parity(rng, split):
    n = draw(rng, split, lambda r: _number(r, 9))
    frame, ask = rng.choice([
        ("is {} even", "even"), ("is {} odd", "odd"), ("is {} even or odd", "either"),
        ("is {} an even number", "even"), ("is {} an odd number", "odd"),
    ])
    actual = "odd" if n % 2 else "even"
    answer = f"{n} is {actual}." if ask == "either" else f"{'Yes' if ask == actual else 'No'}, {n} is {actual}."
    return Sample("num.parity", decorate(rng, frame.format(n), "question"), say(answer),
                  background_mem(rng, split), background_calc(rng))


def _count_range(r: random.Random) -> tuple[int, int, bool]:
    """(start, end, asked as "count to n")."""
    length = r.randint(1, 15) if r.random() < 0.75 else r.randint(16, 40)
    if r.random() < 0.3:
        return 1, length, True
    start = r.randint(0, 100 - (length - 1))
    end = start + length - 1
    return (end, start, False) if r.random() < 0.3 else (start, end, False)


@skill("num.count", weight=2.0, examples=("Count from 3 to 9",))
def _counting(rng, split):
    start, end, short = draw(rng, split, _count_range)
    user = f"count to {end}" if short else rng.choice(["count from {} to {}", "count {} to {}"]).format(start, end)
    step = 1 if end >= start else -1
    values = range(start, end + step, step)
    answer = _listing(values) if len(values) <= 15 else "That's too many to count. Ask me for 15 numbers or fewer."
    return Sample("num.count", decorate(rng, user, "command"), say(answer),
                  background_mem(rng, split), background_calc(rng))


def _neighbour(r: random.Random) -> tuple[int, bool]:
    after = r.random() < 0.5
    if r.random() < 0.25:  # carries and borrows
        n = 10 ** r.randint(1, 4) - (1 if after else 0)
    else:
        n = _number(r, 5)
    return (n if after else max(n, 1)), after


@skill("num.next", weight=1.0, examples=("What comes after 999?",))
def _next(rng, split):
    n, after = draw(rng, split, _neighbour)
    word = "after" if after else "before"
    frame = rng.choice(["what comes {} {}", "what number comes {} {}", "what is the number {} {}"])
    answer = f"{word.capitalize()} {n} comes {n + 1 if after else n - 1}."
    return Sample("num.next", decorate(rng, frame.format(word, n), "question"), say(answer),
                  background_mem(rng, split), background_calc(rng))
