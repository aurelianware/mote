"""Mote's tools: an exact calculator, a clock, a random number source and a sorter (SPEC section 5).

The model asks for a tool by writing ``<call>name:arg</call>``; the runtime runs
the tool and injects ``<result>...</result>``. Every tool takes a string and
returns a string, and every failure is reported as a short ``error:...`` string
that the model has learned to explain to the user.

The calculator works on exact rationals (``fractions.Fraction``) so that
``0.1+0.2`` is ``0.3`` and ``1/3*3`` is ``1``. It is a hand-written
recursive-descent parser followed by an evaluator; nothing is ever passed to
``eval``. The JavaScript runtime (``web/runtime/tools.js``) implements the same
functions with BigInt fractions; ``shared/vectors/{calc,clock,rand,run_tool}.json``
hold the cases both sides must reproduce.
"""

from __future__ import annotations

import math
import random
import re
from datetime import datetime
from fractions import Fraction

ERROR_TOOL = "error:tool"  # unknown tool, missing ':' or malformed clock/rand argument
ERROR_OFF = "error:off"  # calc was called while the calculator is switched off

MAX_EXPR_CHARS = 48  # longer inputs are a syntax error
MAX_NUMBER_DIGITS = 12  # longer literals are "too big"
MAX_EXPONENT = 64  # a^b needs an integer 0 <= b <= 64
MAX_MAGNITUDE = 10**40  # numerators and denominators may not exceed this
DECIMALS = 4  # non-integer results are rounded to this many places


# ----------------------------------------------------------------------------
# calc
# ----------------------------------------------------------------------------


class _CalcError(Exception):
    """Raised inside calc with the error class ("syntax", "big", "div0", "pow") as message."""


class _Parser:
    """Recursive-descent parser for the grammar of SPEC 5.1.

        expr   := term (('+'|'-') term)*
        term   := unary (('*'|'/') unary)*
        unary  := '-' unary | power
        power  := atom ('^' unary)?
        atom   := NUMBER | '(' expr ')'
        NUMBER := DIGITS | DIGITS '.' DIGITS

    Each method parses one rule and returns a tree node:
    ``("num", literal)``, ``("neg", operand)`` or ``(operator, left, right)``.
    The parser never computes anything; that is how a syntax error anywhere in the
    input takes precedence over every evaluation error.
    """

    def __init__(self, text: str):
        self.text = text
        self.pos = 0

    def peek(self) -> str:
        """The next character, or "" at the end of the input."""
        return self.text[self.pos : self.pos + 1]

    def parse(self) -> tuple:
        node = self.expr()
        if self.pos != len(self.text):  # trailing garbage, e.g. "2+2)" or "2 2"
            raise _CalcError("syntax")
        return node

    def expr(self) -> tuple:
        node = self.term()
        while (operator := self.peek()) in ("+", "-"):
            self.pos += 1
            node = (operator, node, self.term())  # left-associative
        return node

    def term(self) -> tuple:
        node = self.unary()
        while (operator := self.peek()) in ("*", "/"):
            self.pos += 1
            node = (operator, node, self.unary())  # left-associative
        return node

    def unary(self) -> tuple:
        if self.peek() == "-":
            self.pos += 1
            return ("neg", self.unary())
        return self.power()

    def power(self) -> tuple:
        base = self.atom()
        if self.peek() == "^":
            self.pos += 1
            # The exponent is a `unary`, which makes ^ right-associative (2^3^2 = 2^9),
            # lets it take a sign (2^-1) and binds it tighter than a leading minus (-2^2 = -4).
            return ("^", base, self.unary())
        return base

    def atom(self) -> tuple:
        if self.peek() == "(":
            self.pos += 1
            node = self.expr()
            if self.peek() != ")":
                raise _CalcError("syntax")
            self.pos += 1
            return node
        return self.number()

    def number(self) -> tuple:
        start = self.pos
        self.digits()
        if self.peek() == ".":
            self.pos += 1
            self.digits()
        return ("num", self.text[start : self.pos])

    def digits(self) -> None:
        start = self.pos
        while "0" <= self.peek() <= "9":  # ASCII digits only; str.isdigit would accept "٣"
            self.pos += 1
        if self.pos == start:
            raise _CalcError("syntax")


def _evaluate(node: tuple) -> Fraction:
    """Evaluate a parse tree exactly, operands left to right; the first error wins."""
    kind = node[0]
    if kind == "num":
        whole, _, decimals = node[1].partition(".")
        if len(whole) + len(decimals) > MAX_NUMBER_DIGITS:
            raise _CalcError("big")
        return Fraction(int(whole + decimals), 10 ** len(decimals))
    if kind == "neg":
        return -_evaluate(node[1])

    left = _evaluate(node[1])
    right = _evaluate(node[2])
    if kind == "+":
        value = left + right
    elif kind == "-":
        value = left - right
    elif kind == "*":
        value = left * right
    elif kind == "/":
        if right == 0:
            raise _CalcError("div0")
        value = left / right
    else:  # "^"
        if right.denominator != 1 or not 0 <= right <= MAX_EXPONENT:
            raise _CalcError("pow")
        value = left ** right.numerator  # Fraction(0) ** 0 == 1, as the SPEC requires
    # Fractions are always in lowest terms, so this is the check "after every operation".
    if abs(value.numerator) > MAX_MAGNITUDE or value.denominator > MAX_MAGNITUDE:
        raise _CalcError("big")
    return value


def _format(value: Fraction) -> str:
    """Integers print exactly; everything else is rounded half up (on the magnitude) to 4 places."""
    p, q = value.numerator, value.denominator
    if q == 1:
        return str(p)
    unit = 10**DECIMALS
    scaled = (2 * abs(p) * unit + q) // (2 * q)  # round(|p/q| * 10^4), ties away from zero
    if scaled == 0:
        return "0"  # never "-0"
    whole, fraction = divmod(scaled, unit)
    text = str(whole)
    if fraction:
        text += "." + str(fraction).zfill(DECIMALS).rstrip("0")
    return "-" + text if p < 0 else text


def calc(expr: str) -> str:
    """Evaluate an arithmetic expression exactly: ``calc("10/4") == "2.5"``.

    Returns the formatted result, or ``error:syntax``, ``error:big``, ``error:div0``
    or ``error:pow``. This function does not know about the calculator on/off switch
    (see ``run_tool``).
    """
    try:
        if len(expr) > MAX_EXPR_CHARS:
            raise _CalcError("syntax")
        return _format(_evaluate(_Parser(expr).parse()))
    except _CalcError as error:
        return f"error:{error}"


# ----------------------------------------------------------------------------
# clock
# ----------------------------------------------------------------------------

# English names are spelled out here: strftime("%A") would follow the system locale.
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


def clock(arg: str, now: datetime) -> str:
    """``clock("time", now)`` -> ``"14:32"``; ``clock("date", now)`` -> ``"Friday, December 25, 2026"``.

    ``now`` is a local date-time. Any other argument gives ``error:tool``.
    """
    if arg == "time":
        return f"{now.hour:02d}:{now.minute:02d}"
    if arg == "date":
        return f"{_WEEKDAYS[now.weekday()]}, {_MONTHS[now.month - 1]} {now.day}, {now.year}"
    return ERROR_TOOL


# ----------------------------------------------------------------------------
# rand
# ----------------------------------------------------------------------------

_RANGE = re.compile(r"([0-9]{1,4})-([0-9]{1,4})")


def rand(arg: str, u: float) -> str:
    """``rand("1-6", u)`` -> an integer in 1..6; ``rand("coin", u)`` -> ``heads`` or ``tails``.

    ``u`` is a uniform random float in [0, 1); the same ``u`` always gives the same
    result, which keeps the tool testable. A range is ``A-B`` with 0 <= A <= B <= 9999,
    at most four ASCII digits each. Any other argument gives ``error:tool``.
    """
    if arg == "coin":
        return "heads" if u < 0.5 else "tails"
    match = _RANGE.fullmatch(arg)
    if match:
        low, high = int(match[1]), int(match[2])
        if low <= high:
            return str(low + math.floor(u * (high - low + 1)))
    return ERROR_TOOL


# ----------------------------------------------------------------------------
# sort
# ----------------------------------------------------------------------------

_SORT = re.compile(r"(up|down) ([0-9]{1,12}(?:,[0-9]{1,12})*)")


def sort(arg: str) -> str:
    """``sort("up 42,7,19")`` -> ``"7, 19, 42"``; ``down`` puts the largest first.

    Whole numbers of at most 12 ASCII digits, separated by commas. Leading zeros are dropped.
    Any other argument gives ``error:tool``.
    """
    match = _SORT.fullmatch(arg)
    if not match:
        return ERROR_TOOL
    return ", ".join(map(str, sorted(map(int, match[2].split(",")), reverse=match[1] == "down")))


# ----------------------------------------------------------------------------
# dispatch
# ----------------------------------------------------------------------------


def run_tool(call_text: str, now: datetime | None = None, u: float | None = None, calculator: bool = True) -> str:
    """Run a tool call ``name:arg`` and return its result string.

    The name is everything before the first ``:``; names are case-sensitive.
    ``now`` defaults to the current local time and ``u`` to a fresh random number;
    pass them explicitly for reproducible results. With ``calculator=False`` every
    ``calc:`` call returns ``error:off`` without being evaluated. An unknown name or
    a missing ``:`` gives ``error:tool``.
    """
    name, colon, arg = call_text.partition(":")
    if not colon:
        return ERROR_TOOL
    if name == "calc":
        return calc(arg) if calculator else ERROR_OFF
    if name == "clock":
        return clock(arg, datetime.now() if now is None else now)
    if name == "rand":
        return rand(arg, random.random() if u is None else u)
    if name == "sort":
        return sort(arg)
    return ERROR_TOOL
