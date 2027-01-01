"""Arithmetic with the calculator (calc.*), in the head (mental.*), in words (word.*), and the tools (tool.*).

With the calculator on, every sum goes through a ``calc`` call. With it off, small sums are
worked out column by column in a ``think`` trace and anything harder is politely declined.
Weights are roughly percentages of all training samples.
"""

from __future__ import annotations

import random
import re
from datetime import datetime, timedelta

from .. import tools
from ..normalize import MAX_USER_CHARS
from .core import Sample, background_calc, background_mem, decorate, draw, skill
from .kit import TOO_HARD, add_trace, canned, say, sub_trace
from .pools import NAMES, OBJECTS

# ----------------------------------------------------------------------------
# Numbers and the way people type them
# ----------------------------------------------------------------------------

LEADS = ["", "", "", "what is ", "what is ", "what's ", "whats ", "calculate ", "compute ", "solve ", "work out ",
         "how much is "]
NOUN_LEADS = ["", "", "what is ", "what's ", "calculate ", "how much is "]


def number(r: random.Random, digits: int = 9) -> int:
    """A non-negative integer whose number of digits is uniform in 1..digits."""
    d = r.randint(1, digits)
    return r.randint(0 if d == 1 else 10 ** (d - 1), 10**d - 1)


def decimal(r: random.Random) -> str:
    return f"{number(r, 3)}.{r.randint(1, 9 if r.random() < 0.5 else 99)}"


def surface(r: random.Random, tokens: list[str]) -> str:
    """Type an expression the way people do: maybe spaced, with ``x`` for times or thousands commas."""
    spaced = r.random() < 0.45
    if spaced and "*" in tokens and r.random() < 0.3:
        tokens = ["x" if t == "*" else t for t in tokens]
    if r.random() < 0.08:
        tokens = [f"{int(t):,}" if t.isdigit() and len(t) > 3 else t for t in tokens]
    if not spaced:
        return "".join(tokens)
    return " ".join(tokens).replace("( ", "(").replace(" )", ")")


def typed(r: random.Random, tokens: list[str]) -> str:
    """A whole request for a symbolic expression, with lead-in or a trailing ``=``."""
    lead = r.choice(LEADS)
    text = lead + surface(r, tokens)
    if not lead and r.random() < 0.15:
        text += r.choice(["=", " ="])
    return text


# ----------------------------------------------------------------------------
# calc.*
# ----------------------------------------------------------------------------


def _calc_segments(expression: str, say_result) -> list[tuple[str, str]]:
    result = tools.calc(expression)
    return [("call", f"calc:{expression}"), ("result", result), ("text", say_result(expression, result))]


def _equation(expression: str, result: str) -> str:
    return f"{expression} = {result}."


def _expression(r: random.Random) -> list[str]:
    ops = "+-*/"
    kind = r.random()
    if kind < 0.55:
        return [str(number(r)), r.choice(ops), str(number(r))]
    if kind < 0.75:
        return [str(number(r, 4)), r.choice(ops), str(number(r, 4)), r.choice(ops), str(number(r, 3))]
    if kind < 0.85:
        inner = ["(", str(number(r, 3)), r.choice("+-"), str(number(r, 3)), ")"]
        outer = [r.choice("*/+-"), str(number(r, 3))]
        return inner + outer if r.random() < 0.6 else [outer[1], outer[0]] + inner
    if kind < 0.95:
        return [decimal(r), r.choice(ops), decimal(r) if r.random() < 0.6 else str(number(r, 3))]
    return [str(r.randint(2, 30)), "^", str(r.randint(0, 6))] if r.random() < 0.6 else [str(number(r, 3)), "^", "2"]


def _valid_expression(r: random.Random) -> list[str]:
    while True:
        tokens = _expression(r)
        joined = "".join(tokens)
        if len(joined) <= 40 and not tools.calc(joined).startswith("error"):
            return tokens


@skill("calc.symbolic", weight=8.0, examples=("What is 4827 * 1956?", "(12+30)*7", "2^10"))
def _symbolic(rng, split):
    tokens = draw(rng, split, _valid_expression, key="".join)
    return Sample("calc.symbolic", decorate(rng, typed(rng, tokens), "question"),
                  _calc_segments("".join(tokens), _equation), background_mem(rng, split), True)


# phrase -> calculator expression.  {a}, {b} are operands and {p} a percentage.
BINARY_PHRASES = [
    ("{a} plus {b}", "{a}+{b}"), ("{a} minus {b}", "{a}-{b}"), ("{a} times {b}", "{a}*{b}"),
    ("{a} multiplied by {b}", "{a}*{b}"), ("{a} divided by {b}", "{a}/{b}"),
    ("{a} split by {b}", "{a}/{b}"), ("{a} shared by {b}", "{a}/{b}"),
]
COMMAND_PHRASES = [
    ("add {a} and {b}", "{a}+{b}"), ("subtract {b} from {a}", "{a}-{b}"), ("multiply {a} by {b}", "{a}*{b}"),
    ("divide {a} by {b}", "{a}/{b}"), ("split {a} by {b}", "{a}/{b}"),
]
OTHER_PHRASES = [
    ("{p} percent of {a}", "{a}*{p}/100"), ("{p}% of {a}", "{a}*{p}/100"), ("{a} squared", "{a}^2"),
    ("{a} cubed", "{a}^3"), ("{a} to the power of {e}", "{a}^{e}"), ("double {a}", "{a}*2"), ("half of {a}", "{a}/2"),
]


def _phrase(r: random.Random) -> tuple[str, str, str]:
    """(lead-in, request, expression) for a calculation in words."""
    group = r.random()
    phrase, expression = r.choice(BINARY_PHRASES if group < 0.45 else COMMAND_PHRASES if group < 0.7 else OTHER_PHRASES)
    while True:
        a = decimal(r) if r.random() < 0.05 else str(number(r))
        if "^" in expression:
            a = str(number(r, 3 if expression.endswith("^2") else 2) if "{e}" not in phrase else r.randint(2, 12))
        values = {"a": a, "b": str(number(r)), "p": str(r.randint(1, 200)), "e": str(r.randint(0, 6))}
        solved = expression.format(**values)
        if not tools.calc(solved).startswith("error"):
            lead = "" if (phrase, expression) in COMMAND_PHRASES else r.choice(NOUN_LEADS)
            return lead, phrase.format(**values), solved


@skill("calc.words", weight=5.0, examples=("Add 250 and 975", "What is 15 percent of 80?", "12 squared"))
def _words(rng, split):
    lead, request, expression = draw(rng, split, _phrase, key=lambda x: x[1])
    return Sample("calc.words", decorate(rng, lead + request, "question"), _calc_segments(expression, _equation),
                  background_mem(rng, split), True)


_ERRORS = {
    "error:div0": "I can't divide by zero.",
    "error:syntax": "I couldn't read that as a math problem.",
    "error:big": "That number is too big for me.",
    "error:pow": "I can only do whole-number powers up to 64.",
}


def _faulty(r: random.Random) -> tuple[str, str, str]:
    """(request, expression, expected error) for a calculation that cannot work."""
    a, b = str(number(r, 3)), str(number(r, 2))
    kind = r.choice(sorted(_ERRORS))
    if kind == "error:div0":
        expression = r.choice([f"{a}/0", f"{a}/({b}-{b})", f"({a}+{b})/0"])
        if r.random() < 0.4:
            return r.choice([f"divide {a} by 0", f"{a} divided by 0"]), f"{a}/0", kind
    elif kind == "error:syntax":
        expression = r.choice([f"{a}++{b}", f"({a}+{b}", f"{a}+{b})", f"{a}*", f"{a}+", f"{a}**{b}", f"{a}//{b}",
                               f"{a}+*{b}", f"()+{a}"])
    elif kind == "error:big":
        long = str(r.randint(10**12, 10**15 - 1))
        expression = r.choice([f"{long}+{a}", f"{long}*{b}", f"{r.randint(20, 999)}^{r.randint(30, 64)}"])
    else:
        expression = r.choice([f"{a}^-{r.randint(1, 9)}", f"{a}^0.{r.randint(1, 9)}", f"{b}^{r.randint(65, 300)}"])
    return r.choice(LEADS) + expression, expression, kind


def _faulty_checked(r: random.Random) -> tuple[str, str, str]:
    while True:
        request, expression, kind = _faulty(r)
        if tools.calc(expression) == kind:
            return request, expression, kind


@skill("calc.error", weight=1.5, examples=("What is 5/0?", "2^-1"))
def _error(rng, split):
    request, expression, kind = draw(rng, split, _faulty_checked, key=lambda x: x[1])
    return Sample("calc.error", decorate(rng, request, "question"),
                  _calc_segments(expression, lambda *_: _ERRORS[kind]), background_mem(rng, split), True)


_UNSUPPORTED = ["square root of {a}", "sqrt {a}", "what is the square root of {a}", "cube root of {a}", "sin of {a}",
                "cos of {a}", "tan of {a}", "log of {a}", "{a} factorial", "factorial of {a}", "{a} mod {b}", "{a} modulo {b}"]


def _unsupported_request(r: random.Random) -> str:
    a = number(r, 4)
    while a in _SQUARES:  # math.root knows these
        a = number(r, 4)
    return r.choice(_UNSUPPORTED).format(a=a, b=number(r, 3))


_SQUARES = {n * n for n in range(1, 31)}


@skill("calc.unsupported", weight=1.5, examples=("Square root of 144",))
def _unsupported(rng, split):
    text = draw(rng, split, _unsupported_request)
    return Sample("calc.unsupported", decorate(rng, text, "question"),
                  say("I can only add, subtract, multiply, divide and take powers."),
                  background_mem(rng, split), background_calc(rng))


# ----------------------------------------------------------------------------
# mental.*
# ----------------------------------------------------------------------------


def _mental_request(r: random.Random, a: int, b: int, op: str) -> str:
    worded = {"+": ["{a} plus {b}", "add {a} and {b}"], "-": ["{a} minus {b}", "subtract {b} from {a}"],
              "*": ["{a} times {b}", "multiply {a} by {b}"]}[op]
    if r.random() < 0.3:
        phrase = r.choice(worded)
        lead = r.choice(NOUN_LEADS) if phrase.startswith("{a}") else ""
        return lead + phrase.format(a=a, b=b)
    return typed(r, [str(a), op, str(b)])


def mental_segments(a: int, b: int, op: str) -> list[tuple[str, str]]:
    """The worked answer to ``a op b`` without a calculator (operands within the mental limits)."""
    if op == "+":
        return [("think", add_trace(a, b)), ("text", f"{a}+{b} = {a + b}.")]
    if op == "-":
        return [("think", sub_trace(a, b)), ("text", f"{a}-{b} = {a - b}.")]
    if is_long_times(a, b):
        return [("think", times_trace(a, b)), ("text", f"{a}*{b} = {a * b}.")]
    return [("text", f"{a}*{b} = {a * b}.")]


def _mental(name: str, op: str, operands, weight: float, examples: tuple[str, ...]) -> None:
    @skill(name, weight=weight, examples=examples)
    def generate(rng, split):
        a, b = draw(rng, split, operands, key=lambda pair: f"{op}:{pair[0]},{pair[1]}")
        return Sample(name, decorate(rng, _mental_request(rng, a, b, op), "question"), mental_segments(a, b, op),
                      background_mem(rng, split), False)


def _add_operands(r: random.Random) -> tuple[int, int]:
    if r.random() < 0.05:  # long carry chains
        return 10 ** r.randint(1, 4) - 1, r.randint(0, 9)
    return number(r, 4), number(r, 4)


def _sub_operands(r: random.Random) -> tuple[int, int]:
    kind = r.random()
    if kind < 0.05:  # long borrow chains
        a = 10 ** r.randint(1, 3)
        return a, a - r.randint(0, min(a, 20))
    if kind < 0.08:
        a = number(r, 4)
        return a, a
    a, b = number(r, 4), number(r, 4)
    low, high = sorted((a, b))
    return (low, high) if r.random() < 0.3 else (high, low)


_mental("mental.add", "+", _add_operands, 6.0, ("What is 4827+1956?", "58 plus 67"))
_mental("mental.sub", "-", _sub_operands, 6.0, ("What is 4827-1956?",))
def is_long_times(a: int, b: int) -> bool:
    """A two-digit times a one-digit number: too much at a glance, but not when worked out in steps."""
    return 13 <= max(a, b) <= 99 and 2 <= min(a, b) <= 9


def times_trace(a: int, b: int) -> str:
    """``times_trace(34, 6)`` and ``times_trace(6, 34)`` -> ``"30*6=180, 4*6=24, 180+24=204"``."""
    a, b = max(a, b), min(a, b)
    tens, ones = a // 10 * 10, a % 10
    return f"{tens}*{b}={tens * b}, {ones}*{b}={ones * b}, {tens * b}+{ones * b}={a * b}"


def _times_operands(r: random.Random) -> tuple[int, int]:
    if r.random() < 0.4:
        return r.randint(0, 12), r.randint(0, 12)
    a, b = r.sample([r.randint(13, 99), r.randint(2, 9)], 2)
    return a, b


_mental("mental.times", "*", _times_operands, 4.0, ("7 times 8", "What is 34 times 6?"))


def _too_hard(r: random.Random) -> str:
    kind = r.choice([0, 1, 1, 1, 2, 3, 4, 5, 6])
    if kind == 0:  # one operand just past, or far past, the column limit
        big = r.choice([10000, r.randint(10000, 10999), r.randint(10000, 999999999)])
        a, b = r.sample([big, number(r, 4)], 2)
        return _mental_request(r, a, b, r.choice("+-"))
    if kind == 1:  # beyond the 12 times table and long multiplication by one digit
        a = b = 2
        while is_long_times(a, b) or max(a, b) <= 12:
            big = r.choice([13, r.randint(13, 99), number(r, 6) + 13])
            a, b = r.sample([big, r.choice([r.randint(2, 9), r.randint(10, 99)])], 2)
        return _mental_request(r, a, b, "*")
    if kind == 2:
        a, b = number(r), number(r, 3) + 1
        return r.choice([typed(r, [str(a), "/", str(b)]), f"{a} divided by {b}", f"divide {a} by {b}"])
    if kind == 3:
        a, e = r.randint(2, 99), r.randint(0, 9)
        return r.choice([typed(r, [str(a), "^", str(e)]), f"what is {a} squared", f"{a} cubed",
                         f"{a} to the power of {e}"])
    if kind == 4:
        return typed(r, [decimal(r), r.choice("+-*"), str(number(r, 3))])
    if kind == 5:
        a, b, c = str(number(r, 3)), str(number(r, 3)), str(number(r, 2))
        tokens = [a, r.choice("+-*"), b, r.choice("+-*"), c]
        if r.random() < 0.4:
            tokens = ["(", a, r.choice("+-"), b, ")", r.choice("*+-"), c]
        return typed(r, tokens)
    a, p = number(r, 4), r.randint(1, 99)
    return r.choice([f"what is {p} percent of {a}", f"{p}% of {a}", f"double {a}", f"what is half of {a}"])


@skill("mental.toohard", weight=3.5, examples=("What is 123456 * 789?",))
def _toohard(rng, split):
    text = draw(rng, split, _too_hard)
    return Sample("mental.toohard", decorate(rng, text, "question"), say(TOO_HARD), background_mem(rng, split), False)


# ----------------------------------------------------------------------------
# word.*
# ----------------------------------------------------------------------------

WORD_PROBLEMS = {  # type -> (operator, rationale, answer, templates)
    "gain": ("+", "{a} and {b} more is {a}+{b}", "That makes {r}.", [
        "{n} has {a} {o} and gets {b} more. how many {o} does {n} have",
        "{n} had {a} {o} and found {b} more. how many does {n} have now",
        "there are {a} {o} and {b} more are added. how many {o} are there",
        "if i have {a} {o} and buy {b} more, how many do i have",
        "{n} picked {a} {o} and then {b} more. how many is that",
        "{n} has {a} {o}. a friend gives {n} {b} more. how many now",
    ]),
    "lose": ("-", "{a} take away {b} is {a}-{b}", "That leaves {r}.", [
        "{n} has {a} {o} and gives away {b}. how many {o} are left",
        "{n} had {a} {o} and lost {b}. how many does {n} have left",
        "there are {a} {o} and {b} are taken away. how many are left",
        "if i have {a} {o} and use {b}, how many remain",
        "{n} had {a} {o} and sold {b} of them. how many are left",
        "{n} has {a} {o} but {b} go missing. how many are left",
    ]),
    "groups": ("*", "{a} groups of {b} is {a}*{b}", "That is {r} in total.", [
        "there are {a} boxes with {b} {o} in each. how many {o} are there",
        "{n} buys {a} packs of {b} {o}. how many {o} is that",
        "{a} bags hold {b} {o} each. how many {o} in total",
        "each of {a} kids has {b} {o}. how many {o} altogether",
        "{n} fills {a} shelves with {b} {o} each. how many {o} are there",
        "what is {a} groups of {b} {o}",
    ]),
    "share": ("/", "{a} split into {b} is {a}/{b}", "Each one gets {r}.", [
        "{b} friends share {a} {o} equally. how many does each one get",
        "{n} splits {a} {o} between {b} friends. how many does each get",
        "{a} {o} are shared among {b} kids. how many does each kid get",
        "divide {a} {o} into {b} equal piles. how many in each",
        "{n} puts {a} {o} into {b} boxes equally. how many go in each box",
        "{b} people split {a} {o}. how many does each person get",
    ]),
}


def _word_operands(r: random.Random, op: str) -> tuple[int, int]:
    if op == "+":
        return number(r, 4) or 1, number(r, 4) or 1
    if op == "-":
        low, high = sorted((number(r, 4) or 1, number(r, 4) or 1))
        return high, low
    if op == "*":
        if r.random() < 0.5:
            return r.randint(2, 12), r.randint(2, 12)
        return r.randint(2, 99), r.randint(2, 999)
    groups = r.randint(2, 12 if r.random() < 0.7 else 99)
    total = groups * r.randint(1, 99) if r.random() < 0.7 else r.randint(groups, 999)
    return total, groups


def word_segments(kind: str, a: int, b: int, calculator: bool) -> list[tuple[str, str]]:
    op, rationale, sentence, _ = WORD_PROBLEMS[kind]
    expression = f"{a}{op}{b}"
    thought = rationale.format(a=a, b=b)
    result = tools.calc(expression)
    if calculator:
        return [("think", thought), ("call", f"calc:{expression}"), ("result", result),
                ("text", sentence.format(r=result))]
    if op in "+-":
        trace = add_trace(a, b) if op == "+" else sub_trace(a, b)
        return [("think", f"{thought}. {trace}"), ("text", sentence.format(r=result))]
    if op == "*" and a <= 12 and b <= 12:
        return [("think", thought), ("text", sentence.format(r=result))]
    if op == "*" and is_long_times(a, b):
        return [("think", f"{thought}. {times_trace(a, b)}"), ("text", sentence.format(r=result))]
    return [("think", thought), ("text", TOO_HARD)]


def _word_skill(kind: str, weight: float, examples: tuple[str, ...]) -> None:
    op, _, _, templates = WORD_PROBLEMS[kind]

    @skill(f"word.{kind}", weight=weight, examples=examples)
    def generate(rng, split):
        a, b = draw(rng, split, lambda r: _word_operands(r, op), key=lambda pair: f"{kind}:{pair[0]},{pair[1]}")
        while True:
            text = rng.choice(templates).format(a=a, b=b, n=rng.choice(NAMES), o=rng.choice(OBJECTS))
            if len(text) <= MAX_USER_CHARS:
                break
        calculator = rng.random() < 0.7
        return Sample(f"word.{kind}", text, word_segments(kind, a, b, calculator), background_mem(rng, split),
                      calculator)


_word_skill("gain", 1.5, ("Tom has 5 apples and gets 7 more. How many apples does Tom have?",))
_word_skill("lose", 1.5, ("Mia has 20 shells and gives away 8. How many shells are left?",))
_word_skill("groups", 1.5, ("There are 3 boxes with 12 pencils in each. How many pencils are there?",))
_word_skill("share", 1.5, ("4 friends share 36 cookies equally. How many does each one get?",))

# ----------------------------------------------------------------------------
# tool.*
# ----------------------------------------------------------------------------


def _moment(r: random.Random) -> datetime:
    return datetime(2020, 1, 1) + timedelta(minutes=r.randrange(16 * 365 * 24 * 60))


def _clock_skill(name: str, arg: str, users: list[str], sentence, weight: float, examples: tuple[str, ...]) -> None:
    @skill(name, weight=weight, examples=examples, canned=True)
    def generate(rng, split):
        result = tools.clock(arg, _moment(rng))
        segments = [("call", f"clock:{arg}"), ("result", result), ("text", sentence(result))]
        return Sample(name, decorate(rng, rng.choice(users), "question"), segments,
                      background_mem(rng, split), background_calc(rng))


_clock_skill("tool.time", "time",
             ["what time is it", "what's the time", "what is the time", "do you have the time", "current time",
              "what time is it now", "got the time", "can you tell me the time",
              "do you know the time", "what time do you have", "tell me the time", "what's the current time"],
             lambda r: f"It's {r}.", 0.8, ("What time is it?",))
_clock_skill("tool.date", "date",
             ["what's the date", "what is today's date", "what is the date today", "today's date", "what's the date today", "tell me today's date",
              "what's today", "what date is it", "what is the current date"],
             lambda r: f"Today is {r}.", 0.6, ("What's the date?",))
_clock_skill("tool.weekday", "date",
             ["what day is it", "what day is it today", "which day of the week is it", "what day of the week is it"],
             lambda r: f"Today is {r.split(',')[0]}.", 0.6, ("What day is it?",))
_clock_skill("tool.month", "date", ["what month is it", "which month is it", "what month are we in"],
             lambda r: f"It's {r.split(' ')[1]}.", 0.4, ("What month is it?",))
_clock_skill("tool.year", "date", ["what year is it", "which year is it", "what's the year", "what year are we in"],
             lambda r: f"It's {r.rsplit(' ', 1)[1]}.", 0.4, ("What year is it?",))


def _rand_segments(rng: random.Random, arg: str, sentence: str) -> list[tuple[str, str]]:
    result = tools.rand(arg, rng.random())
    return [("call", f"rand:{arg}"), ("result", result), ("text", sentence.format(result))]


@skill("tool.dice", weight=0.6, examples=("Roll a dice", "Roll a d20"), canned=True)
def _dice(rng, split):
    if rng.random() < 0.15:
        text = rng.choice(["roll two dice", "roll 2 dice", "roll a pair of dice", "roll two d6"])
        first, second = (tools.rand("1-6", rng.random()) for _ in range(2))
        segments = [("call", "rand:1-6"), ("result", first), ("call", "rand:1-6"), ("result", second),
                    ("text", f"You rolled a {first} and a {second}.")]
        return Sample("tool.dice", decorate(rng, text, "command"), segments,
                      background_mem(rng, split), background_calc(rng))
    if rng.random() < 0.35:
        sides, text = 6, rng.choice(["roll a dice", "roll a die", "roll the dice", "roll dice"])
    else:
        sides = rng.choice([4, 6, 8, 10, 12, 20, 100])
        text = rng.choice(["roll a d{}", "roll a {} sided die", "roll a {}-sided die"]).format(sides)
    return Sample("tool.dice", decorate(rng, text, "command"), _rand_segments(rng, f"1-{sides}", "You rolled a {}."),
                  background_mem(rng, split), background_calc(rng))


@skill("tool.coin", weight=0.4, examples=("Flip a coin",), canned=True)
def _coin(rng, split):
    text = rng.choice(["flip a coin", "toss a coin", "coin flip", "heads or tails"])
    return Sample("tool.coin", decorate(rng, text, "command"), _rand_segments(rng, "coin", "It's {}."),
                  background_mem(rng, split), background_calc(rng))


def _range(r: random.Random) -> tuple[int, int]:
    low, high = sorted((number(r, 4), number(r, 4)))
    return (low, high) if low < high else (low, low + 1) if low < 9999 else (low - 1, low)


@skill("tool.pick", weight=0.8, examples=("Pick a number between 1 and 50",))
def _pick_range(rng, split):
    low, high = draw(rng, split, _range, key=lambda x: f"pick:{x[0]},{x[1]}")
    frame = rng.choice(["pick a number between {} and {}", "choose a number from {} to {}",
                        "random number between {} and {}", "give me a number between {} and {}"])
    return Sample("tool.pick", decorate(rng, frame.format(low, high), "command"),
                  _rand_segments(rng, f"{low}-{high}", "I pick {}."), background_mem(rng, split), background_calc(rng))


@skill("tool.pick_any", weight=0.3, examples=("Pick a number",), canned=True)
def _pick_any(rng, split):
    text = rng.choice(["pick a number", "pick a random number", "give me a random number", "random number"])
    return Sample("tool.pick_any", decorate(rng, text, "command"), _rand_segments(rng, "1-100", "I pick {}."),
                  background_mem(rng, split), background_calc(rng))
