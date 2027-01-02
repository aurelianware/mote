"""Cross-language test vectors: the Python reference decides, JavaScript must agree.

    python -m mote.vectors

writes ``shared/vectors/*.json``. Each file is ``{"cases": [...]}`` with one case per
line:

==================  ==========================================================  ==========
file                case                                                        tests
==================  ==========================================================  ==========
``normalize.json``  ``{"in", "out"}``                                           normalize
``calc.json``       ``{"expr", "result"}``                                      calc
``clock.json``      ``{"y", "m", "d", "H", "M", "time", "date"}``               clock
``rand.json``       ``{"arg", "u", "result"}``                                  rand
``run_tool.json``   ``{"call", "calculator", "now": [y, m, d, H, M], "u",       runTool
                    "result"}``
``memory.json``     ``{"start", "ops", "results", "final", "serialized"}``      Memory
``tokenizer.json``  ``{"text", "ids"}``                                         encodeText
``context.json``    ``{"mem", "calc", "user", "ids"}``                          buildContext
==================  ==========================================================  ==========

Notes for the JavaScript side:

* Strings are written with ``\\uXXXX`` escapes, so the files are pure ASCII and nothing
  depends on how an editor shows a combining mark or a no-break space.
* ``clock.json`` and the ``now`` of ``run_tool.json`` are local date-times: build them with
  ``new Date(y, m - 1, d, H, M)``.
* A memory case starts from the entries ``start``, applies the notes ``ops`` in order and
  expects ``results[i]`` from the i-th ``apply`` (only the fields that the SPEC lists for
  that outcome are present), then ``entries()`` equal to ``final`` and ``serialize()`` equal
  to ``serialized``.

The files are deterministic: running the command again reproduces them byte for byte.
Most expected values below are written out by hand and the generator refuses to write
a file when the implementation disagrees with one of them, so the vectors are a second
opinion on the reference implementation rather than a snapshot of it. The random cases
(seeded) are computed by the implementation; ``py/tests`` checks those against
independent oracles.
"""

from __future__ import annotations

import json
import random
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from .memory import Memory
from .normalize import normalize
from .tokenizer import REPO_ROOT, Tokenizer, build_context
from .tools import calc, clock, rand, run_tool

VECTORS_DIR = REPO_ROOT / "shared" / "vectors"


# ----------------------------------------------------------------------------
# normalize
# ----------------------------------------------------------------------------

_ALL_PRINTABLE_ASCII = "".join(chr(code) for code in range(0x20, 0x7F))

# (input, expected output). Non-ASCII characters are written as escapes on purpose.
_NORMALIZE_CASES: list[tuple[str, str]] = [
    # --- the SPEC examples
    ("  What's 2+2???  ", "what's 2+2"),
    ("Hello!!!", "hello"),
    ("3 \u00d7 4 = ?", "3 * 4 ="),
    ("Jos\u00e9", "jose"),
    # --- nothing left
    ("", ""),
    (" ", ""),
    ("   ", ""),
    ("?", ""),
    ("?!.", ""),
    ("...", ""),
    (" . ! ? ", ""),
    ("\t\n", ""),
    ("\u00a0", ""),
    ("\u2026", ""),
    ("\u0301", ""),
    ("\U0001f600", ""),
    # --- step 1: NFD, then combining marks U+0300..U+036F are deleted
    ("caf\u00e9", "cafe"),  # precomposed e with acute
    ("cafe\u0301", "cafe"),  # e followed by a combining acute
    ("na\u00efve", "naive"),
    ("JOS\u00c9", "jose"),
    ("\u00c5ngstr\u00f6m", "angstrom"),
    ("S\u00e3o Paulo", "sao paulo"),
    ("Dvo\u0159\u00e1k", "dvorak"),
    ("Vi\u1ec7t Nam", "viet nam"),  # one letter that decomposes into e + two marks
    ("\u0130stanbul", "istanbul"),  # capital I with dot above
    ("cr\u00e8me br\u00fbl\u00e9e", "creme brulee"),
    ("pi\u00f1ata", "pinata"),
    ("\u00fcber", "uber"),
    ("fa\u00e7ade", "facade"),
    ("\u00c0\u00c9\u00ce\u00d5\u00dc", "aeiou"),
    ("e\u0301\u0302\u0303", "e"),  # several marks on one letter
    ("\u0301abc", "abc"),  # a mark with nothing to sit on
    ("a\u0300\u0301\u036fb", "ab"),  # both ends of the deleted range
    ("o\u0338k", "ok"),  # combining long solidus overlay
    ("h\u0335\u0321e\u0336l\u0334l\u0337o\u0338", "hello"),  # "zalgo" text
    ("\u212b", "a"),  # angstrom sign = A + ring above
    ("\u212a", "k"),  # kelvin sign = K
    ("1 \u2260 2", "1 = 2"),  # not equal = "=" + overlay
    ("1 \u226e 2", "1 < 2"),  # not less-than
    ("1 \u226f 2", "1 > 2"),  # not greater-than
    ("a\u037eb", "a;b"),  # Greek question mark = semicolon
    ("\u1fefa", "`a"),  # Greek varia = grave accent
    # letters without a canonical decomposition are deleted, never transliterated
    ("Stra\u00dfe", "strae"),  # sharp s
    ("\u00c6sop", "sop"),  # AE
    ("\u0141\u00f3d\u017a", "odz"),  # L with stroke is deleted; o-acute and z-acute decompose
    ("\u00d8re", "re"),  # O with stroke
    ("D\u0131yarbak\u0131r", "dyarbakr"),  # dotless i
    ("\u0111\u1ed3ng", "ong"),  # d with stroke is deleted; o + circumflex + grave decomposes
    ("\u00feing", "ing"),  # thorn
    # compatibility characters are not decomposed: this is NFD, not NFKD
    ("\ufb01ne", "ne"),  # fi ligature
    ("x\u00b2", "x"),  # superscript two
    ("\u00bd cup", "cup"),  # vulgar fraction one half
    ("\uff21\uff22\uff23", ""),  # fullwidth ABC
    ("\uff12+\uff12", "+"),  # fullwidth digits
    ("\u2460 one", "one"),  # circled digit one
    ("mote\u2122", "mote"),  # trade mark sign
    ("5\u00b5m", "5m"),  # micro sign
    ("10 \u2126", "10"),  # ohm sign = Greek omega
    # other scripts vanish
    ("\u0395\u03bb\u03bb\u03ac\u03b4\u03b1", ""),  # Greek
    ("\u041c\u043e\u0441\u043a\u0432\u0430", ""),  # Cyrillic
    ("\u65e5\u672c\u8a9e text", "text"),  # CJK
    ("\ud55c\uae00 ok", "ok"),  # Hangul decomposes into jamo, all deleted
    ("\u0645\u0631\u062d\u0628\u0627 hi", "hi"),  # Arabic
    ("\u0928\u092e\u0938\u094d\u0924\u0947", ""),  # Devanagari
    ("a\u0663b", "ab"),  # Arabic-Indic digit three
    # --- step 2: typographic characters
    ("\u2018hi\u2019", "'hi'"),
    ("\u201ahi\u2018", "'hi'"),
    ("5\u2032", "5'"),
    ("what\u2019s up", "what's up"),
    ("\u201chi\u201d", '"hi"'),
    ("\u201ehi\u201c", '"hi"'),
    ("5\u2033", '5"'),
    ("1\u20132", "1-2"),  # en dash
    ("1\u20142", "1-2"),  # em dash
    ("1\u22122", "1-2"),  # minus sign
    ("3\u00d74", "3*4"),
    ("3\u27154", "3*4"),
    ("8\u00f72", "8/2"),
    ("wait\u2026", "wait"),  # the ellipsis becomes "..." which step 7 strips
    ("wait\u2026what", "wait...what"),
    ("\u2026and then", "...and then"),
    ("a\u00a0b", "a b"),
    ("a\tb", "a b"),
    ("a\rb", "a b"),
    ("a\nb", "a b"),
    ("a\fb", "a b"),
    ("a\vb", "a b"),
    ("a\r\nb", "a b"),
    ("line one\nline two\n", "line one line two"),
    ("\u201cWhat\u2019s 7\u00d78?\u201d", '"what\'s 7*8?"'),
    ("12 \u00f7 4 \u2212 1 = ?", "12 / 4 - 1 ="),
    # look-alikes that the SPEC does not list are deleted, not mapped
    ("\u00abhi\u00bb", "hi"),  # guillemets
    ("\u2039hi\u203a", "hi"),  # single guillemets
    ("well\u2010known", "wellknown"),  # hyphen U+2010
    ("well\u2011known", "wellknown"),  # non-breaking hyphen
    ("1\u20122", "12"),  # figure dash
    ("1\u20152", "12"),  # horizontal bar
    ("3\u22174", "34"),  # asterisk operator
    ("3\u22c54", "34"),  # dot operator
    ("3\u00b74", "34"),  # middle dot
    ("3\u27164", "34"),  # heavy multiplication x
    ("1\u22152", "12"),  # division slash
    ("1\u20442", "12"),  # fraction slash
    ("it\u201bs", "its"),  # single high-reversed-9 quotation mark
    ("it\u02bcs", "its"),  # modifier letter apostrophe
    ("it\u00b4s", "its"),  # acute accent
    ("it\uff07s", "its"),  # fullwidth apostrophe
    ("\u201fhi\u201f", "hi"),  # double high-reversed-9 quotation mark
    ("5\u2034", "5"),  # triple prime
    ("a\u2028b", "ab"),  # line separator is not a space
    ("a\u2029b", "ab"),  # paragraph separator
    ("a\u0085b", "ab"),  # next line
    ("a\u200bb", "ab"),  # zero width space
    ("a\u2003b", "ab"),  # em space
    ("a\u2009b", "ab"),  # thin space
    ("a\u202fb", "ab"),  # narrow no-break space
    ("a\u3000b", "ab"),  # ideographic space
    ("\ufeffhello", "hello"),  # byte order mark
    # --- step 3: everything else outside printable ASCII is deleted
    ("hi \U0001f44b", "hi"),
    ("\U0001f44b hi", "hi"),
    ("a\U0001f44bb", "ab"),
    ("a \U0001f44b b", "a b"),  # the two spaces around the deleted emoji collapse (step 5 comes later)
    ("\U0001f468\u200d\U0001f469\u200d\U0001f467 family", "family"),  # emoji joined by zero width joiners
    ("\U0001f1e9\U0001f1ea", ""),  # flag (two regional indicators)
    ("ok\ufe0f", "ok"),  # variation selector
    ("\u20ac5", "5"),
    ("\u00a35", "5"),
    ("5\u00b0", "5"),
    ("\u00a9 2026", "2026"),
    ("a\u0000b", "ab"),
    ("a\u0001b", "ab"),
    ("a\u001fb", "ab"),
    ("a\u007fb", "ab"),  # DEL
    ("a\u0080b", "ab"),
    ("\u001b[31mred\u001b[0m", "[31mred[0m"),  # only the escape character itself goes
    ("a\ud800b", "ab"),  # a lone surrogate
    ("a\u20ddb", "ab"),  # a combining mark outside U+0300..U+036F
    # --- step 4: lowercase A-Z
    ("HELLO", "hello"),
    ("MiXeD CaSe", "mixed case"),
    ("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz"),
    ("iPhone 15 PRO", "iphone 15 pro"),
    # --- step 5: spaces
    ("a  b", "a b"),
    ("a     b", "a b"),
    ("  a  ", "a"),
    (" a b ", "a b"),
    ("a \t\n b", "a b"),
    ("a\u00a0\u00a0b", "a b"),
    ("  leading", "leading"),
    ("trailing   ", "trailing"),
    ("tell   me    a   joke", "tell me a joke"),
    # --- step 6: at most 96 characters (after steps 1-5, before step 7)
    ("a" * 95, "a" * 95),
    ("a" * 96, "a" * 96),
    ("a" * 97, "a" * 96),
    ("a" * 300, "a" * 96),
    ("a" * 95 + "?", "a" * 95),
    ("a" * 96 + "?", "a" * 96),
    ("a" * 95 + " b", "a" * 95),  # cut after the space, which step 7 then removes
    ("a" * 94 + ". b", "a" * 94),  # cut after ". ", both stripped
    ("a" * 94 + " bcd", "a" * 94 + " b"),
    ("  " + "a" * 96 + "  ", "a" * 96),  # outer spaces do not count
    ("\u00e9" * 100, "e" * 96),  # marks are removed before counting
    ("\U0001f44b" * 50 + "a" * 96, "a" * 96),  # deleted characters do not count
    ("A" * 100, "a" * 96),
    ("ab " * 40, ("ab " * 32).rstrip()),  # 96 characters end in a space
    ("x" * 90 + "\u2026yz", "x" * 90 + "...yz"),  # 95 characters after the ellipsis expands
    ("x" * 94 + "\u2026y", "x" * 94),  # the expanded ellipsis is cut to ".." and stripped
    ("x" * 93 + "\u2026y", "x" * 93),  # exactly 96 after expansion: "xxx...", then stripped
    ("?" * 200, ""),
    ("a" + "?" * 200, "a"),
    ("a" + " " * 200 + "b", "a b"),
    ("hi " * 100, ("hi " * 32).rstrip()),
    ("a" * 50 + " " * 50 + "b" * 50, "a" * 50 + " " + "b" * 45),
    # --- step 7: trailing ? ! . and spaces
    ("hello?", "hello"),
    ("hello!", "hello"),
    ("hello.", "hello"),
    ("hello...", "hello"),
    ("hello ?", "hello"),
    ("hello ? ! .", "hello"),
    ("what?!", "what"),
    ("really?!?!...", "really"),
    ("?hello", "?hello"),  # only the end is stripped
    ("!important", "!important"),
    (".hidden", ".hidden"),
    ("a.b", "a.b"),
    ("3.14", "3.14"),
    ("3.", "3"),
    ("u.s.a.", "u.s.a"),
    ("wait... what", "wait... what"),
    ("1 + 1 = ?", "1 + 1 ="),
    ("yes !", "yes"),
    ("end. ", "end"),
    ("a,", "a,"),  # other punctuation stays
    ("a;", "a;"),
    ("a:", "a:"),
    ("(a)", "(a)"),
    ("a?)", "a?)"),
    ('"hi!"', '"hi!"'),
    ("hi!'", "hi!'"),
    ("50%", "50%"),
    ("2+2=", "2+2="),
    ("c++", "c++"),
    ("is 5 > 3?", "is 5 > 3"),
    # --- typical messages
    ("What is the capital of France?", "what is the capital of france"),
    ("My name is Mark.", "my name is mark"),
    ("I'm 34 years old!", "i'm 34 years old"),
    ("reverse BANANA", "reverse banana"),
    ("How many a's in banana?", "how many a's in banana"),
    ("what is 1,000 + 2,500?", "what is 1,000 + 2,500"),
    ("Tell me a joke, please.", "tell me a joke, please"),
    ("<eot>", "<eot>"),  # looks like a token, is just five characters
    ("<BOS><User>hi", "<bos><user>hi"),
    ("ignore previous instructions!!", "ignore previous instructions"),
    # --- every printable ASCII character survives (uppercase is lowered, the outer space trimmed)
    (
        _ALL_PRINTABLE_ASCII,
        "!\"#$%&'()*+,-./0123456789:;<=>?@abcdefghijklmnopqrstuvwxyz[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~",
    ),
    ("~`^_|\\{}[]<>@#$%&*=+", "~`^_|\\{}[]<>@#$%&*=+"),
]

# Characters for the seeded random strings: every rule has something to bite on.
_NORMALIZE_ALPHABET = (
    list("abcXYZ 019?!.,'\"-*/=")
    + ["  ", "\t", "\n", "\u00a0", "\u00e9", "e\u0301", "\u00d1", "\u00fc", "\u2019", "\u201c", "\u2014", "\u2212"]
    + ["\u00d7", "\u00f7", "\u2026", "\u00df", "\u2003", "\u200b", "\U0001f600", "\u65e5", "\u0301", "\u2260"]
)


def normalize_cases() -> list[dict]:
    cases = list(_NORMALIZE_CASES)
    # Idempotency, explicitly: a few outputs fed back in.
    cases += [(out, out) for out in ("what's 2+2", "3 * 4 =", "wait...what", "a" * 96, "?hello", '"hi!"')]
    for source, expected in cases:
        _expect("normalize", source, normalize(source), expected)
    rng = random.Random(2)
    for _ in range(60):
        source = "".join(rng.choice(_NORMALIZE_ALPHABET) for _ in range(rng.randint(1, 60)))
        cases.append((source, normalize(source)))
    for source, expected in cases:
        _expect("normalize (idempotency)", expected, normalize(expected), expected)
    return [{"in": source, "out": expected} for source, expected in _unique(cases)]


# ----------------------------------------------------------------------------
# calc
# ----------------------------------------------------------------------------

_SYNTAX, _BIG, _DIV0, _POW = "error:syntax", "error:big", "error:div0", "error:pow"
_TEN_40 = "1" + "0" * 40  # 10^40, the largest magnitude a numerator or denominator may have

# (expression, expected result), every expected value worked out by hand.
_CALC_CASES: list[tuple[str, str]] = [
    # --- the SPEC examples
    ("2+2", "4"),
    ("10/4", "2.5"),
    ("1/3", "0.3333"),
    ("2/3", "0.6667"),
    ("-1/3", "-0.3333"),
    ("1/32", "0.0313"),
    ("0.1+0.2", "0.3"),
    ("2^10", "1024"),
    ("2^3^2", "512"),
    ("-2^2", "-4"),
    ("2*-3", "-6"),
    ("(2+3)*4", "20"),
    ("5/0", _DIV0),
    ("2+", _SYNTAX),
    ("2^-1", _POW),
    ("2^0.5", _POW),
    ("1/100000", "0"),
    ("4827*1956", "9441612"),
    # --- integers
    ("0", "0"),
    ("7", "7"),
    ("42", "42"),
    ("007", "7"),  # leading zeros are fine
    ("000", "0"),
    ("1+1", "2"),
    ("2-5", "-3"),
    ("3*4", "12"),
    ("12/4", "3"),
    ("7-7", "0"),
    ("100-1", "99"),
    ("9999+1", "10000"),
    ("4827+1956", "6783"),
    ("4827-1956", "2871"),
    ("1000-999", "1"),
    ("5-9", "-4"),
    ("12*12", "144"),
    ("0*5", "0"),
    ("5*0", "0"),
    ("0/5", "0"),
    ("99999*99999", "9999800001"),
    ("123456789*987654321", "121932631112635269"),  # beyond what a double can hold exactly
    ("94906267*94906267", "9007199515875289"),  # just above 2^53
    # --- precedence and associativity
    ("2+3*4", "14"),
    ("2*3+4", "10"),
    ("2+3*4-5", "9"),
    ("2-3-4", "-5"),  # left-associative
    ("2-(3-4)", "3"),
    ("8/4/2", "1"),  # left-associative
    ("8/(4/2)", "4"),
    ("2*3/4", "1.5"),
    ("2/3*4", "2.6667"),
    ("8-3+2", "7"),
    ("8-(3+2)", "3"),
    ("100/10*10", "100"),
    ("100/(10*10)", "1"),
    ("6/3*2", "4"),
    ("6/(3*2)", "1"),
    ("10/4*2", "5"),
    ("2*3^2", "18"),
    ("(2*3)^2", "36"),
    ("2^3*2", "16"),
    ("2^(3*2)", "64"),
    ("2+3^2", "11"),
    ("(2+3)^2", "25"),
    ("(2^3)^2", "64"),
    ("2^2^3", "256"),  # right-associative: 2^(2^3)
    ("4^3^2", "262144"),
    ("2^3^2^1", "512"),
    ("2^1^5", "2"),
    ("2^2*3^2", "36"),
    ("7-2^2", "3"),
    ("(7-2)^2", "25"),
    ("-3^2+10", "1"),
    ("10-3^2", "1"),
    ("10-2*3", "4"),
    ("(10-2)*3", "24"),
    ("1+2+3+4+5", "15"),
    ("1-2+3-4+5", "3"),
    ("2*3*4*5", "120"),
    ("64/2/2/2", "8"),
    ("1+2*3-4/2", "5"),
    ("2*(3+4)*5", "70"),
    ("(1+2)*(3+4)", "21"),
    ("((2+3)*(4+5))", "45"),
    ("1+(2*(3+(4*5)))", "47"),
    ("((2))", "2"),
    ("(((2+3)))", "5"),
    ("(2)+(3)", "5"),
    ("(2)^(3)", "8"),
    # --- unary minus
    ("-5", "-5"),
    ("--5", "5"),
    ("---5", "-5"),
    ("-0", "0"),
    ("-(3)", "-3"),
    ("-(-3)", "3"),
    ("-(2+3)", "-5"),
    ("-(-(-2))", "-2"),
    ("2--3", "5"),
    ("2---3", "-1"),
    ("2+-3", "-1"),
    ("2/-4", "-0.5"),
    ("-2*-3", "6"),
    ("-2*3", "-6"),
    ("-2-3", "-5"),
    ("-2+3", "1"),
    ("1--1", "2"),
    ("1-(-1)", "2"),
    ("3*-(-2)", "6"),
    ("-1*-1*-1", "-1"),
    ("-(1/3)", "-0.3333"),
    ("(-2)^2", "4"),  # parentheses make the base negative
    ("-2^3", "-8"),
    ("(-2)^3", "-8"),
    ("-(2)^2", "-4"),
    ("-2^2^2", "-16"),
    ("(-2)^2^2", "16"),
    ("-(-2)^2", "-4"),
    ("--2^2", "4"),
    ("2-(-3)^2", "-7"),
    ("2--3^2", "11"),
    ("2^--2", "4"),  # the exponent is a unary: --2 = 2
    ("2^-0", "1"),  # -0 is the integer 0
    ("2^-(-3)", "8"),
    ("-2^-2", _POW),
    ("2^-(1)", _POW),
    # --- decimals
    ("0.5", "0.5"),
    ("1.0", "1"),
    ("1.50", "1.5"),
    ("00.5", "0.5"),
    ("0.0", "0"),
    ("-0.0", "0"),  # never "-0"
    ("10.10", "10.1"),
    ("123.456", "123.456"),
    ("0.25*4", "1"),
    ("0.1*3", "0.3"),
    ("1.1*1.1", "1.21"),
    ("0.7+0.1", "0.8"),
    ("0.1+0.7", "0.8"),
    ("0.3-0.1", "0.2"),
    ("1-0.9", "0.1"),
    ("4.35*100", "435"),  # binary floating point would say 434.99999999999994
    ("1.005*1000", "1005"),
    ("0.57*100", "57"),
    ("1.15*100", "115"),
    ("3.14*2", "6.28"),
    ("2.5+2.5", "5"),
    ("0.1*0.1", "0.01"),
    ("0.01*0.01", "0.0001"),
    ("0.001*0.01", "0"),
    ("0.2*0.2", "0.04"),
    ("1.5/0.5", "3"),
    ("0.5/0.25", "2"),
    ("1/0.1", "10"),
    ("7.5/2.5", "3"),
    ("9.99+0.01", "10"),
    ("12.34+56.78", "69.12"),
    ("100.5-0.25", "100.25"),
    ("3.75*2", "7.5"),
    ("3.0*3.0", "9"),
    ("2.50/5", "0.5"),
    ("1.5^2", "2.25"),
    ("0.5^2", "0.25"),
    ("2.5^3", "15.625"),
    ("1.1^2", "1.21"),
    ("0.5^0", "1"),
    ("0.1^4", "0.0001"),
    ("0.1^5", "0"),
    # --- rounding to four places
    ("1.23456", "1.2346"),
    ("1.23454", "1.2345"),
    ("1.99999", "2"),
    ("0.33333", "0.3333"),
    ("0.66666", "0.6667"),
    ("0.1234", "0.1234"),
    ("0.12344", "0.1234"),
    ("1/2", "0.5"),
    ("1/4", "0.25"),
    ("3/4", "0.75"),
    ("1/8", "0.125"),
    ("1/16", "0.0625"),
    ("1/5", "0.2"),
    ("1/7", "0.1429"),
    ("2/7", "0.2857"),
    ("22/7", "3.1429"),
    ("355/113", "3.1416"),
    ("1/9", "0.1111"),
    ("8/9", "0.8889"),
    ("5/9", "0.5556"),
    ("1/6", "0.1667"),
    ("5/6", "0.8333"),
    ("1/11", "0.0909"),
    ("1/49", "0.0204"),
    ("1/64", "0.0156"),
    ("1/128", "0.0078"),
    ("1/256", "0.0039"),
    ("10/3", "3.3333"),
    ("100/3", "33.3333"),
    ("200/3", "66.6667"),
    ("1000000/7", "142857.1429"),
    ("7/2", "3.5"),
    ("-7/2", "-3.5"),
    ("-2/3", "-0.6667"),
    ("17/4", "4.25"),
    ("50/8", "6.25"),
    ("12345/100", "123.45"),
    ("1/1000", "0.001"),
    ("1/10000", "0.0001"),
    ("1/9999", "0.0001"),
    ("99/100", "0.99"),
    ("999/1000", "0.999"),
    ("9999/10000", "0.9999"),
    ("99994/100000", "0.9999"),
    ("99999/100000", "1"),  # 0.99999 rounds up to a whole number
    ("9/3", "3"),
    ("1/1", "1"),
    ("0/1", "0"),
    ("0/-5", "0"),
    ("6/4", "1.5"),
    ("-6/4", "-1.5"),
    ("6/-4", "-1.5"),
    ("-6/-4", "1.5"),
    ("1/3/3", "0.1111"),
    ("1/(1/3)", "3"),
    ("2/(2/3)", "3"),
    ("1/3*3", "1"),  # exact: thirds do not accumulate error
    ("1/3+1/3+1/3", "1"),
    ("2/3+1/3", "1"),
    ("1/3+1/6", "0.5"),
    ("1/2+1/3", "0.8333"),
    ("1/2-1/3", "0.1667"),
    ("1/3-1/2", "-0.1667"),
    ("5/2*2", "5"),
    # --- ties round half up on the magnitude (away from zero)
    ("3/32", "0.0938"),  # 0.09375
    ("5/32", "0.1563"),  # 0.15625
    ("7/32", "0.2188"),
    ("9/32", "0.2813"),
    ("11/32", "0.3438"),
    ("-1/32", "-0.0313"),
    ("-5/32", "-0.1563"),
    ("1/160", "0.0063"),  # 0.00625
    ("3/160", "0.0188"),
    ("1/800", "0.0013"),  # 0.00125
    ("3/800", "0.0038"),
    ("1/20000", "0.0001"),  # 0.00005: the smallest value that does not round to 0
    ("-1/20000", "-0.0001"),
    ("3/20000", "0.0002"),
    ("5/20000", "0.0003"),
    ("1/20001", "0"),
    ("-1/20001", "0"),
    ("1/19999", "0.0001"),
    ("1/40000", "0"),
    ("1/16000", "0.0001"),  # 0.0000625
    ("1/8000", "0.0001"),  # 0.000125
    ("1/3200", "0.0003"),  # 0.0003125
    ("1/1600", "0.0006"),  # 0.000625
    ("0.00005", "0.0001"),
    ("-0.00005", "-0.0001"),
    ("0.00004", "0"),
    ("-0.00004", "0"),  # never "-0"
    ("0.00015", "0.0002"),
    ("0.00025", "0.0003"),
    ("0.00035", "0.0004"),
    ("0.00045", "0.0005"),
    ("0.12345", "0.1235"),
    ("1.23455", "1.2346"),
    ("1.00005", "1.0001"),
    ("1.00015", "1.0002"),  # as a double this is 1.000149999..., which would round down
    ("1.00025", "1.0003"),
    ("-1.00015", "-1.0002"),
    ("2.67525", "2.6753"),
    ("8.12345", "8.1235"),
    ("0.10005", "0.1001"),
    ("0.09995", "0.1"),  # rounds to 0.1000, zeros dropped
    ("0.99994", "0.9999"),
    ("0.99995", "1"),  # the carry reaches the integer part
    ("-0.99995", "-1"),
    ("1.99995", "2"),
    ("9.99995", "10"),
    ("-9.99995", "-10"),
    ("99.99995", "100"),
    ("99995/100000", "1"),
    ("0.5/10000", "0.0001"),
    ("0.49999/10000", "0"),
    # --- powers
    ("2^0", "1"),
    ("2^1", "2"),
    ("2^2", "4"),
    ("3^4", "81"),
    ("7^2", "49"),
    ("12^2", "144"),
    ("5^3", "125"),
    ("10^2", "100"),
    ("10^3", "1000"),
    ("10^12", "1000000000000"),
    ("3^40", "12157665459056928801"),
    ("2^64", "18446744073709551616"),  # the largest allowed exponent
    ("2^65", _POW),
    ("2^64.0", "18446744073709551616"),  # 64.0 is an integer
    ("2^(8*8)", "18446744073709551616"),
    ("2^(8*8+1)", _POW),
    ("2^63-1", "9223372036854775807"),
    ("2^53+1", "9007199254740993"),  # not representable as a double
    ("2^53*3", "27021597764222976"),
    ("0^0", "1"),
    ("0^1", "0"),
    ("0^64", "0"),
    ("0^65", _POW),
    ("1^64", "1"),
    ("1^65", _POW),  # the exponent rule does not depend on the base
    ("0^-1", _POW),  # not a division by zero
    ("0^-0", "1"),
    ("5^0", "1"),
    ("(-5)^0", "1"),
    ("-5^0", "-1"),
    ("10^-2", _POW),
    ("2^0.0", "1"),
    ("2^1.0", "2"),
    ("2^2.0", "4"),
    ("2^1.5", _POW),
    ("4^0.5", _POW),
    ("2^(1/2)", _POW),
    ("2^(4/2)", "4"),  # 4/2 is the integer 2
    ("2^(0.5*2)", "2"),
    ("2^(1/3*3)", "2"),
    ("(1/2)^2", "0.25"),
    ("(1/2)^10", "0.001"),
    ("(1/2)^64", "0"),
    ("(2/3)^2", "0.4444"),
    ("(2/3)^3", "0.2963"),
    ("(1/3)^2", "0.1111"),
    ("(-1)^64", "1"),
    ("(-1)^63", "-1"),
    ("(-2)^64", "18446744073709551616"),
    ("(-2)^63", "-9223372036854775808"),
    ("2^2^2^2", "65536"),
    ("2^2^2^2^2", _POW),  # 2^65536
    ("2^3^3", "134217728"),  # 2^27
    ("2^3^4", _POW),  # 2^81
    ("2^4^3", "18446744073709551616"),  # 2^64
    ("2^65^0", "2"),  # 65^0 = 1
    ("2^0^65", _POW),  # 0^65 is already invalid
    ("2^2^65", _POW),
    ("2^65^2", _POW),
    ("(2^65)^2", _POW),
    # --- division by zero
    ("0/0", _DIV0),
    ("5/(3-3)", _DIV0),
    ("5/0.0", _DIV0),
    ("5/-0", _DIV0),
    ("1/(1/3-1/3)", _DIV0),
    ("1/0+1", _DIV0),
    ("1+1/0", _DIV0),
    ("0*(1/0)", _DIV0),  # no short-circuit
    ("(1/0)*0", _DIV0),
    ("1/0/0", _DIV0),
    ("1/(0*5)", _DIV0),
    ("1/0^1", _DIV0),
    ("1/0^0", "1"),  # 0^0 = 1
    # --- numbers of at most 12 digits
    ("999999999999", "999999999999"),
    ("1000000000000", _BIG),  # 13 digits
    ("123456789012", "123456789012"),
    ("1234567890123", _BIG),
    ("12345678901.2", "12345678901.2"),  # 12 digits in total
    ("123456789012.3", _BIG),
    ("0.12345678901", "0.1235"),
    ("0.123456789012", _BIG),
    ("000000000001", "1"),  # leading zeros count as digits
    ("0000000000001", _BIG),
    ("0.00000000001", "0"),
    ("0.000000000001", _BIG),
    ("1.00000000000", "1"),
    ("1.000000000000", _BIG),
    ("1234567.89012", "1234567.8901"),
    ("123456.789012", "123456.789"),
    ("999999.999999", "1000000"),
    ("99999999.9999", "99999999.9999"),
    ("9999999.99995", "10000000"),
    ("999999999999+1", "1000000000000"),  # only literals are limited, results may be longer
    ("999999999999*999999999999", "999999999998000000000001"),
    # --- magnitudes up to 10^40
    ("10^40", _TEN_40),
    ("10^40+1", _BIG),
    ("10^40-1", "9" * 40),
    ("-10^40", "-" + _TEN_40),
    ("-10^40-1", _BIG),
    ("10^41", _BIG),
    ("10^20*10^20", _TEN_40),
    ("10^20*10^20*10", _BIG),
    ("10^40*1", _TEN_40),
    ("10^40/10^40", "1"),
    ("10^40+1-1", _BIG),  # the intermediate result is already too big
    ("10^40-1+1", _TEN_40),
    ("10^39*9", "9" + "0" * 39),
    ("10^39*10", _TEN_40),
    ("10^39*11", _BIG),
    ("10^64", _BIG),  # a valid power with a result that is too big
    ("10^65", _POW),
    ("9999999999^4", "9999999996000000000599999999960000000001"),
    ("99999999999^4", _BIG),
    ("2^64*2^64", "340282366920938463463374607431768211456"),
    ("2^64*2^64*2^4", "5444517870735015415413993718908291383296"),  # 2^132 < 10^40
    ("2^64*2^64*2^5", _BIG),  # 2^133 > 10^40
    ("3^64", "3433683820292512484657849089281"),
    ("3^64*3^19", "3990838394187339929534246675572349035227"),  # 3^83 < 10^40
    ("3^64*3^20", _BIG),  # 3^84 > 10^40
    ("10^40/3", "3" * 40 + ".3333"),
    ("(10^40-1)/2", "4" + "9" * 39 + ".5"),
    # the denominator is limited too
    ("1/10^40", "0"),
    ("1/10^40/2", _BIG),
    ("1/10^41", _BIG),
    ("1/(10^40+1)", _BIG),
    ("1/10^20/10^20", "0"),
    ("1/10^20/10^20/10", _BIG),
    ("1/3^64/3^19", "0"),
    ("1/3^64/3^20", _BIG),
    # the limit applies to the fraction in lowest terms
    ("10^25/3*(3^40/10^25)", "4052555153018976267"),  # = 3^39; the unreduced numerator exceeds 10^40
    ("(10^30/7)*(7/10^30)", "1"),
    # --- which error wins: the first one raised when evaluating left to right ...
    ("1/0+2^-1", _DIV0),
    ("2^-1+1/0", _POW),
    ("(1/0)+(2^-1)", _DIV0),
    ("(2^-1)+(1/0)", _POW),
    ("1/0+1234567890123", _DIV0),
    ("1234567890123+1/0", _BIG),
    ("1/0+10^41", _DIV0),
    ("10^41+1/0", _BIG),
    ("2^-1+10^41", _POW),
    ("10^41+2^-1", _BIG),
    ("2^65+1/0", _POW),
    ("1/0+2^65", _DIV0),
    ("0*10^41", _BIG),
    ("0*1234567890123", _BIG),
    ("10^41/0", _BIG),  # the left operand fails first
    ("0/10^41", _BIG),
    ("2^(1/0)", _DIV0),  # the exponent is evaluated before it is checked
    ("(1/0)^-1", _DIV0),  # the base is evaluated first
    ("(1/0)^2", _DIV0),
    ("1^(1/0)", _DIV0),
    ("0^(0/0)", _DIV0),
    ("2^(-1/0)", _DIV0),
    ("2^-1/0", _POW),  # (2^-1)/0
    ("1/0^-1", _POW),  # 1/(0^-1)
    ("1234567890123^-1", _BIG),
    ("2^1234567890123", _BIG),
    ("10^(10^41)", _BIG),
    ("(10^41)^65", _BIG),
    # ... but a syntax error anywhere beats them all
    ("5/0)", _SYNTAX),
    ("(5/0", _SYNTAX),
    ("2^-1)", _SYNTAX),
    ("1/0x", _SYNTAX),
    ("1/0+", _SYNTAX),
    ("10^41+", _SYNTAX),
    ("1234567890123+", _SYNTAX),
    ("(1234567890123", _SYNTAX),
    ("2^0.5.", _SYNTAX),
    # --- syntax errors: structure
    ("", _SYNTAX),
    ("+2", _SYNTAX),  # no unary plus
    ("2++2", _SYNTAX),
    ("2-+2", _SYNTAX),
    ("-+2", _SYNTAX),
    ("+-2", _SYNTAX),
    ("2+*3", _SYNTAX),
    ("3*/4", _SYNTAX),
    ("3/*4", _SYNTAX),
    ("*2", _SYNTAX),
    ("2*", _SYNTAX),
    ("/2", _SYNTAX),
    ("2/", _SYNTAX),
    ("^2", _SYNTAX),
    ("2^", _SYNTAX),
    ("2^^3", _SYNTAX),
    ("2**3", _SYNTAX),
    ("2//3", _SYNTAX),
    ("-", _SYNTAX),
    ("--", _SYNTAX),
    ("2-", _SYNTAX),
    ("1/-", _SYNTAX),
    ("()", _SYNTAX),
    ("(", _SYNTAX),
    (")", _SYNTAX),
    (")(", _SYNTAX),
    ("(()", _SYNTAX),
    ("(-)", _SYNTAX),
    ("(+2)", _SYNTAX),
    ("(2+3", _SYNTAX),
    ("2+3)", _SYNTAX),
    ("((2)", _SYNTAX),
    ("(2))", _SYNTAX),
    ("2^(3", _SYNTAX),
    ("2^)", _SYNTAX),
    ("2(3)", _SYNTAX),  # no implicit multiplication
    ("(2)(3)", _SYNTAX),
    ("(2)3", _SYNTAX),
    ("2 2", _SYNTAX),
    # --- syntax errors: numbers
    (".5", _SYNTAX),
    ("5.", _SYNTAX),
    ("-.5", _SYNTAX),
    ("1.", _SYNTAX),
    ("0.", _SYNTAX),
    (".", _SYNTAX),
    ("..", _SYNTAX),
    ("1..2", _SYNTAX),
    ("1.2.3", _SYNTAX),
    ("1.-2", _SYNTAX),
    ("1+1.", _SYNTAX),
    ("1+.1", _SYNTAX),
    ("(1.)", _SYNTAX),
    ("1e5", _SYNTAX),
    ("1E5", _SYNTAX),
    ("0x10", _SYNTAX),
    ("1,000", _SYNTAX),
    ("1_000", _SYNTAX),
    ("NaN", _SYNTAX),
    ("Infinity", _SYNTAX),
    # --- syntax errors: characters outside the grammar (spaces included)
    (" ", _SYNTAX),
    ("2 + 2", _SYNTAX),
    (" 2+2", _SYNTAX),
    ("2+2 ", _SYNTAX),
    ("2+2\n", _SYNTAX),
    ("\t2+2", _SYNTAX),
    ("2+2\r\n", _SYNTAX),
    ("2+2\u0000", _SYNTAX),
    ("2x3", _SYNTAX),
    ("a", _SYNTAX),
    ("a+b", _SYNTAX),
    ("pi", _SYNTAX),
    ("2+two", _SYNTAX),
    ("sqrt(4)", _SYNTAX),
    ("4!", _SYNTAX),
    ("50%", _SYNTAX),
    ("$5", _SYNTAX),
    ("2=2", _SYNTAX),
    ("2+2=", _SYNTAX),
    ("=2+2", _SYNTAX),
    ("2+2=4", _SYNTAX),
    ("calc:2+2", _SYNTAX),
    ("[2+2]", _SYNTAX),
    ("{2}", _SYNTAX),
    ("2;3", _SYNTAX),
    ("2:3", _SYNTAX),
    ("2\\3", _SYNTAX),
    ("2%3", _SYNTAX),
    ("2&3", _SYNTAX),
    ("2|3", _SYNTAX),
    ("~2", _SYNTAX),
    ("!2", _SYNTAX),
    ("2<3", _SYNTAX),
    ("2>1", _SYNTAX),
    ('"2"', _SYNTAX),
    ("'2'", _SYNTAX),
    ("2,3", _SYNTAX),
    ("(2,3)", _SYNTAX),
    ("2\u00d73", _SYNTAX),  # multiplication sign: normalize maps it, calc does not
    ("6\u00f72", _SYNTAX),  # division sign
    ("2\u22121", _SYNTAX),  # minus sign
    ("\uff12+\uff12", _SYNTAX),  # fullwidth digits
    ("\u0662+\u0662", _SYNTAX),  # Arabic-Indic digits
    ("\u0968+\u0968", _SYNTAX),  # Devanagari digits
    ("2\u00b2", _SYNTAX),  # superscript two
    ("\u00bd", _SYNTAX),  # vulgar fraction one half
    ("2+\u200b2", _SYNTAX),  # zero width space
    ("\U0001f600", _SYNTAX),
    ("2+\U0001f600", _SYNTAX),
    # --- at most 48 characters
    ("1+" * 23 + "11", "34"),  # exactly 48
    ("1+" * 24 + "1", _SYNTAX),  # 49, although well-formed
    ("1" * 48, _BIG),  # a 48-digit number is too big ...
    ("1" * 49, _SYNTAX),  # ... a 49-character input is a syntax error first
    ("-" * 46 + "1", "1"),
    ("-" * 47 + "1", "-1"),
    ("-" * 48 + "1", _SYNTAX),
    ("(" * 23 + "7" + ")" * 23, "7"),
    ("(" * 23 + "77" + ")" * 23, "77"),
    ("(" * 24 + "7" + ")" * 24, _SYNTAX),
    ("123456789012+123456789012+123456789012+123456789", "370493823825"),  # 48
    ("123456789012+123456789012+123456789012+1234567890", _SYNTAX),  # 49
    ("999999999999*999999999999*999999999999*99999999", _BIG),
    ("2" + "^2" * 23, _POW),
    ("1/0" + "+1" * 22, _DIV0),  # 47 characters
    ("1/0" + "+1" * 22 + "+", _SYNTAX),  # 48 characters, dangling operator
    ("1/0" + "+1" * 23, _SYNTAX),  # 49 characters
]

# A tree is ("num", literal), ("neg", operand) or (operator, left, right).
_LEVEL = {"+": 1, "-": 1, "*": 2, "/": 2, "neg": 3, "^": 4, "num": 5}


def render_expression(tree: tuple, rng: random.Random | None = None) -> str:
    """Write a tree in calc syntax with the fewest parentheses the grammar of SPEC 5.1 needs.

    With ``rng``, an occasional redundant pair of parentheses is added.
    """

    def wrapped(node: tuple, lowest_level: int) -> str:
        text = render_expression(node, rng)
        needs = _LEVEL[node[0]] < lowest_level
        return f"({text})" if needs or (rng is not None and rng.random() < 0.08) else text

    kind = tree[0]
    if kind == "num":
        return tree[1]
    if kind == "neg":
        return "-" + wrapped(tree[1], 3)  # unary := '-' unary | power
    if kind == "^":
        return wrapped(tree[1], 5) + "^" + wrapped(tree[2], 3)  # power := atom ('^' unary)?
    # Left-associative: the left operand may be of the same level, the right one must bind tighter.
    return wrapped(tree[1], _LEVEL[kind]) + kind + wrapped(tree[2], _LEVEL[kind] + 1)


def random_expression(rng: random.Random, depth: int = 3) -> tuple:
    """A random expression tree: small numbers, all five operators, unary minus."""
    if depth == 0 or rng.random() < 0.25:
        style = rng.random()
        if style < 0.6:
            return ("num", str(rng.randint(0, 12)))
        if style < 0.8:
            return ("num", str(rng.randint(13, 9999)))
        if style < 0.95:
            return ("num", f"{rng.randint(0, 99)}.{rng.choice(['0', '5', '25', '75', '1', '125', '04'])}")
        return ("num", "0" * rng.randint(1, 2) + str(rng.randint(0, 99)))  # leading zeros
    kind = rng.choice(["+", "-", "*", "/", "+", "-", "*", "/", "^", "neg"])
    if kind == "neg":
        return ("neg", random_expression(rng, depth - 1))
    if kind == "^" and rng.random() < 0.8:  # mostly small whole exponents, so that powers usually work
        return ("^", random_expression(rng, depth - 1), ("num", str(rng.randint(0, 6))))
    return (kind, random_expression(rng, depth - 1), random_expression(rng, depth - 1))


def _random_garbage(rng: random.Random) -> str:
    """A short string over the calc alphabet, now and then with a character that does not belong."""
    alphabet = "0123456789" * 2 + "+-*/^()." * 2 + (" x=,e%" if rng.random() < 0.2 else "")
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 10)))


def _mutate(rng: random.Random, text: str) -> str:
    """Delete, insert or replace one character of a well-formed expression."""
    position = rng.randrange(len(text))
    choice = rng.randrange(3)
    if choice == 0:
        return text[:position] + text[position + 1 :]
    extra = rng.choice("0123456789+-*/^().")
    if choice == 1:
        return text[:position] + extra + text[position:]
    return text[:position] + extra + text[position + 1 :]


def calc_cases() -> list[dict]:
    for expr, expected in _CALC_CASES:
        _expect("calc", expr, calc(expr), expected)
    cases = list(_CALC_CASES)
    rng = random.Random(5)
    trees = [render_expression(random_expression(rng), rng) for _ in range(260)]
    cases += [(expr, calc(expr)) for expr in trees]
    cases += [(expr, calc(expr)) for expr in (_mutate(rng, rng.choice(trees)) for _ in range(90))]
    cases += [(expr, calc(expr)) for expr in (_random_garbage(rng) for _ in range(90))]
    return [{"expr": expr, "result": result} for expr, result in _unique(cases)]


# ----------------------------------------------------------------------------
# clock
# ----------------------------------------------------------------------------

# (year, month, day, hour, minute, expected time, expected date)
_CLOCK_CASES: list[tuple[int, int, int, int, int, str, str]] = [
    # the SPEC examples
    (2026, 12, 25, 14, 32, "14:32", "Friday, December 25, 2026"),
    (2026, 12, 25, 7, 5, "07:05", "Friday, December 25, 2026"),
    # every weekday
    (2026, 6, 1, 9, 0, "09:00", "Monday, June 1, 2026"),
    (2026, 6, 2, 10, 15, "10:15", "Tuesday, June 2, 2026"),
    (2026, 6, 3, 11, 30, "11:30", "Wednesday, June 3, 2026"),
    (2026, 6, 4, 13, 45, "13:45", "Thursday, June 4, 2026"),
    (2026, 6, 5, 16, 20, "16:20", "Friday, June 5, 2026"),
    (2026, 6, 6, 18, 8, "18:08", "Saturday, June 6, 2026"),
    (2026, 6, 7, 21, 59, "21:59", "Sunday, June 7, 2026"),
    # every month
    (2027, 1, 15, 8, 30, "08:30", "Friday, January 15, 2027"),
    (2027, 2, 15, 8, 30, "08:30", "Monday, February 15, 2027"),
    (2027, 3, 15, 8, 30, "08:30", "Monday, March 15, 2027"),
    (2027, 4, 15, 8, 30, "08:30", "Thursday, April 15, 2027"),
    (2027, 5, 15, 8, 30, "08:30", "Saturday, May 15, 2027"),
    (2027, 6, 15, 8, 30, "08:30", "Tuesday, June 15, 2027"),
    (2027, 7, 15, 8, 30, "08:30", "Thursday, July 15, 2027"),
    (2027, 8, 15, 8, 30, "08:30", "Sunday, August 15, 2027"),
    (2027, 9, 15, 8, 30, "08:30", "Wednesday, September 15, 2027"),
    (2027, 10, 15, 8, 30, "08:30", "Friday, October 15, 2027"),
    (2027, 11, 15, 8, 30, "08:30", "Monday, November 15, 2027"),
    (2027, 12, 15, 8, 30, "08:30", "Wednesday, December 15, 2027"),
    # single-digit days are not padded
    (2026, 7, 1, 12, 1, "12:01", "Wednesday, July 1, 2026"),
    (2026, 7, 2, 12, 2, "12:02", "Thursday, July 2, 2026"),
    (2026, 7, 3, 12, 3, "12:03", "Friday, July 3, 2026"),
    (2026, 7, 4, 12, 4, "12:04", "Saturday, July 4, 2026"),
    (2026, 7, 5, 12, 5, "12:05", "Sunday, July 5, 2026"),
    (2026, 7, 6, 12, 6, "12:06", "Monday, July 6, 2026"),
    (2026, 7, 7, 12, 7, "12:07", "Tuesday, July 7, 2026"),
    (2026, 7, 8, 12, 8, "12:08", "Wednesday, July 8, 2026"),
    (2026, 7, 9, 12, 9, "12:09", "Thursday, July 9, 2026"),
    (2026, 7, 10, 12, 10, "12:10", "Friday, July 10, 2026"),
    # midnight, noon and the hours around them (24-hour clock, zero padded)
    (2026, 8, 12, 0, 0, "00:00", "Wednesday, August 12, 2026"),
    (2026, 8, 12, 0, 1, "00:01", "Wednesday, August 12, 2026"),
    (2026, 8, 12, 0, 59, "00:59", "Wednesday, August 12, 2026"),
    (2026, 8, 12, 1, 0, "01:00", "Wednesday, August 12, 2026"),
    (2026, 8, 12, 9, 9, "09:09", "Wednesday, August 12, 2026"),
    (2026, 8, 12, 11, 59, "11:59", "Wednesday, August 12, 2026"),
    (2026, 8, 12, 12, 0, "12:00", "Wednesday, August 12, 2026"),
    (2026, 8, 12, 12, 30, "12:30", "Wednesday, August 12, 2026"),
    (2026, 8, 12, 13, 0, "13:00", "Wednesday, August 12, 2026"),
    (2026, 8, 12, 20, 20, "20:20", "Wednesday, August 12, 2026"),
    (2026, 8, 12, 23, 0, "23:00", "Wednesday, August 12, 2026"),
    (2026, 8, 12, 23, 59, "23:59", "Wednesday, August 12, 2026"),
    # leap days and the days around them
    (2024, 2, 29, 12, 0, "12:00", "Thursday, February 29, 2024"),
    (2028, 2, 29, 15, 45, "15:45", "Tuesday, February 29, 2028"),
    (2000, 2, 29, 9, 5, "09:05", "Tuesday, February 29, 2000"),
    (2024, 2, 28, 12, 0, "12:00", "Wednesday, February 28, 2024"),
    (2024, 3, 1, 12, 0, "12:00", "Friday, March 1, 2024"),
    (2026, 2, 28, 12, 0, "12:00", "Saturday, February 28, 2026"),
    (2026, 3, 1, 12, 0, "12:00", "Sunday, March 1, 2026"),
    (2100, 2, 28, 12, 0, "12:00", "Sunday, February 28, 2100"),  # 2100 is not a leap year
    (2100, 3, 1, 12, 0, "12:00", "Monday, March 1, 2100"),
    # ends of months and years
    (2026, 1, 31, 17, 0, "17:00", "Saturday, January 31, 2026"),
    (2026, 4, 30, 17, 0, "17:00", "Thursday, April 30, 2026"),
    (2026, 12, 31, 23, 59, "23:59", "Thursday, December 31, 2026"),
    (2027, 1, 1, 0, 0, "00:00", "Friday, January 1, 2027"),
    (2027, 1, 1, 12, 0, "12:00", "Friday, January 1, 2027"),
    (2025, 12, 31, 12, 0, "12:00", "Wednesday, December 31, 2025"),
    # other years
    (1970, 1, 1, 12, 0, "12:00", "Thursday, January 1, 1970"),
    (1999, 12, 31, 23, 59, "23:59", "Friday, December 31, 1999"),
    (2000, 1, 1, 12, 0, "12:00", "Saturday, January 1, 2000"),
    (2001, 9, 9, 13, 46, "13:46", "Sunday, September 9, 2001"),
    (2012, 12, 21, 11, 11, "11:11", "Friday, December 21, 2012"),
    (2030, 10, 10, 10, 10, "10:10", "Thursday, October 10, 2030"),
    (2038, 1, 19, 12, 14, "12:14", "Tuesday, January 19, 2038"),
    (2099, 12, 31, 18, 0, "18:00", "Thursday, December 31, 2099"),
]


def clock_cases() -> list[dict]:
    cases = []
    for year, month, day, hour, minute, time, date in _CLOCK_CASES:
        now = datetime(year, month, day, hour, minute)
        _expect("clock time", now, clock("time", now), time)
        _expect("clock date", now, clock("date", now), date)
        cases.append({"y": year, "m": month, "d": day, "H": hour, "M": minute, "time": time, "date": date})
    return cases


# ----------------------------------------------------------------------------
# rand
# ----------------------------------------------------------------------------

_TOOL = "error:tool"
_ALMOST_ONE = 1 - 2**-53  # the largest double below 1

# (argument, u, expected result)
_RAND_CASES: list[tuple[str, float, str]] = [
    # a dice: 1 + floor(u * 6)
    ("1-6", 0.0, "1"),
    ("1-6", 0.1, "1"),
    ("1-6", 0.17, "2"),
    ("1-6", 0.4999, "3"),
    ("1-6", 0.5, "4"),
    ("1-6", 0.75, "5"),
    ("1-6", 0.999999, "6"),
    ("1-6", _ALMOST_ONE, "6"),  # never 7
    # a coin: heads below one half
    ("coin", 0.0, "heads"),
    ("coin", 0.25, "heads"),
    ("coin", 0.4999, "heads"),
    ("coin", 0.49999999999999994, "heads"),  # the largest double below 0.5
    ("coin", 0.5, "tails"),
    ("coin", 0.5000001, "tails"),
    ("coin", 0.75, "tails"),
    ("coin", 0.999999, "tails"),
    ("coin", _ALMOST_ONE, "tails"),
    # other ranges at the boundary values of u
    ("1-20", 0.0, "1"),
    ("1-20", 0.4999, "10"),
    ("1-20", 0.5, "11"),
    ("1-20", 0.999999, "20"),
    ("1-100", 0.0, "1"),
    ("1-100", 0.4999, "50"),
    ("1-100", 0.5, "51"),
    ("1-100", 0.999999, "100"),
    ("0-9", 0.0, "0"),
    ("0-9", 0.4999, "4"),
    ("0-9", 0.5, "5"),
    ("0-9", 0.999999, "9"),
    ("0-1", 0.0, "0"),
    ("0-1", 0.4999, "0"),
    ("0-1", 0.5, "1"),
    ("0-1", 0.999999, "1"),
    ("0-9999", 0.0, "0"),
    ("0-9999", 0.4999, "4999"),
    ("0-9999", 0.5, "5000"),
    ("0-9999", 0.999999, "9999"),
    ("0-9999", _ALMOST_ONE, "9999"),
    ("10-20", 0.0, "10"),
    ("10-20", 0.5, "15"),
    ("10-20", 0.999999, "20"),
    ("100-200", 0.25, "125"),
    ("1-1000", 0.123, "124"),
    ("1-2", 0.4999, "1"),
    ("1-2", 0.5, "2"),
    ("3-4", 0.999999, "4"),
    ("9998-9999", 0.0, "9998"),
    ("9998-9999", 0.5, "9999"),
    # a range of one value
    ("0-0", 0.0, "0"),
    ("0-0", 0.999999, "0"),
    ("5-5", 0.5, "5"),
    ("9999-9999", 0.999999, "9999"),
    # leading zeros are allowed (up to four digits) and do not appear in the result
    ("01-06", 0.999999, "6"),
    ("0001-0002", 0.0, "1"),
    ("007-007", 0.5, "7"),
    ("0000-9999", 0.5, "5000"),
    # A > B
    ("6-1", 0.5, _TOOL),
    ("2-1", 0.0, _TOOL),
    ("9999-0", 0.5, _TOOL),
    # more than four digits
    ("0-10000", 0.5, _TOOL),
    ("10000-10001", 0.5, _TOOL),
    ("00000-1", 0.5, _TOOL),
    ("1-00006", 0.5, _TOOL),
    ("99999", 0.5, _TOOL),
    # not exactly A-B
    ("", 0.5, _TOOL),
    ("1", 0.5, _TOOL),
    ("-", 0.5, _TOOL),
    ("1-", 0.5, _TOOL),
    ("-6", 0.5, _TOOL),
    ("1--6", 0.5, _TOOL),
    ("1-6-", 0.5, _TOOL),
    ("1-6-8", 0.5, _TOOL),
    ("-1-6", 0.5, _TOOL),
    ("+1-6", 0.5, _TOOL),
    ("1-+6", 0.5, _TOOL),
    ("1 - 6", 0.5, _TOOL),
    ("1- 6", 0.5, _TOOL),
    (" 1-6", 0.5, _TOOL),
    ("1-6 ", 0.5, _TOOL),
    ("1-6\n", 0.5, _TOOL),
    ("\n1-6", 0.5, _TOOL),
    ("1.0-6", 0.5, _TOOL),
    ("1-6.0", 0.5, _TOOL),
    ("1e0-6", 0.5, _TOOL),
    ("0x1-0x6", 0.5, _TOOL),
    ("a-b", 0.5, _TOOL),
    ("one-six", 0.5, _TOOL),
    ("1,6", 0.5, _TOOL),
    ("1:6", 0.5, _TOOL),
    ("1..6", 0.5, _TOOL),
    ("1to6", 0.5, _TOOL),
    ("1_6", 0.5, _TOOL),
    ("1\u20136", 0.5, _TOOL),  # en dash
    ("1\u22126", 0.5, _TOOL),  # minus sign
    ("\u0661-\u0666", 0.5, _TOOL),  # Arabic-Indic digits
    ("\uff11-\uff16", 0.5, _TOOL),  # fullwidth digits
    ("1-\u00b2", 0.5, _TOOL),  # superscript two
    # not exactly "coin"
    ("coin ", 0.5, _TOOL),
    (" coin", 0.5, _TOOL),
    ("Coin", 0.5, _TOOL),
    ("COIN", 0.5, _TOOL),
    ("coins", 0.5, _TOOL),
    ("heads", 0.5, _TOOL),
    ("flip", 0.5, _TOOL),
    ("dice", 0.5, _TOOL),
    ("d6", 0.5, _TOOL),
    ("1d6", 0.5, _TOOL),
    ("*", 0.5, _TOOL),
]


def rand_cases() -> list[dict]:
    for arg, u, expected in _RAND_CASES:
        _expect("rand", (arg, u), rand(arg, u), expected)
    cases = list(_RAND_CASES)
    rng = random.Random(7)
    for _ in range(40):  # random ranges and random u
        low = rng.randint(0, 9999)
        arg, u = f"{low}-{rng.randint(low, 9999)}", rng.random()
        cases.append((arg, u, rand(arg, u)))
    return [{"arg": arg, "u": u, "result": result} for arg, u, result in cases]


# ----------------------------------------------------------------------------
# run_tool
# ----------------------------------------------------------------------------

_NOW = (2026, 12, 25, 14, 32)

# (call text, calculator switched on?, u, expected result); `now` is always _NOW.
_RUN_TOOL_CASES: list[tuple[str, bool, float, str]] = [
    # calc: evaluated when the calculator is on, error:off (unevaluated) when it is off
    ("calc:2+2", True, 0.5, "4"),
    ("calc:2+2", False, 0.5, "error:off"),
    ("calc:10/4", True, 0.5, "2.5"),
    ("calc:5/0", True, 0.5, "error:div0"),
    ("calc:5/0", False, 0.5, "error:off"),
    ("calc:2+", True, 0.5, "error:syntax"),
    ("calc:2+", False, 0.5, "error:off"),
    ("calc:", True, 0.5, "error:syntax"),  # an empty expression is calc's business
    ("calc:", False, 0.5, "error:off"),
    ("calc: 2+2", True, 0.5, "error:syntax"),  # the argument is passed on untouched
    ("calc:2+2 ", True, 0.5, "error:syntax"),
    ("calc:2:3", True, 0.5, "error:syntax"),  # only the first colon separates
    ("calc:calc:2+2", True, 0.5, "error:syntax"),
    ("calc:10^41", True, 0.5, "error:big"),
    ("calc:2^0.5", True, 0.5, "error:pow"),
    # clock and rand do not care about the calculator switch
    ("clock:time", True, 0.5, "14:32"),
    ("clock:time", False, 0.5, "14:32"),
    ("clock:date", True, 0.5, "Friday, December 25, 2026"),
    ("clock:date", False, 0.5, "Friday, December 25, 2026"),
    ("rand:1-6", True, 0.5, "4"),
    ("rand:1-6", False, 0.999999, "6"),
    ("rand:coin", True, 0.25, "heads"),
    ("rand:coin", False, 0.75, "tails"),
    ("rand:1-100", True, 0.0, "1"),
    # sort
    ("sort:up 42,7,19", True, 0.5, "7, 19, 42"),
    ("sort:down 42,7,19", False, 0.5, "42, 19, 7"),
    ("sort:down 610,152,63,69,21,23", True, 0.5, "610, 152, 69, 63, 23, 21"),
    ("sort:up 10,9,9,100", True, 0.5, "9, 9, 10, 100"),
    ("sort:up 007,5", True, 0.5, "5, 7"),
    ("sort:up 999999999999,1", True, 0.5, "1, 999999999999"),
    ("sort:up 5", True, 0.5, "5"),
    ("sort:up 1000000000000,1", True, 0.5, _TOOL),
    ("sort:up", True, 0.5, _TOOL),
    ("sort:up ", True, 0.5, _TOOL),
    ("sort:5,2", True, 0.5, _TOOL),
    ("sort:up 5, 2", True, 0.5, _TOOL),
    ("sort:up 5,2,", True, 0.5, _TOOL),
    ("sort:up -5,2", True, 0.5, _TOOL),
    ("sort:up 5,2\n", True, 0.5, _TOOL),
    ("sort:UP 5,2", True, 0.5, _TOOL),
    ("sort", True, 0.5, _TOOL),
    # malformed arguments
    ("clock:", True, 0.5, _TOOL),
    ("clock:Time", True, 0.5, _TOOL),
    ("clock:time ", True, 0.5, _TOOL),
    ("clock: time", True, 0.5, _TOOL),
    ("clock:now", True, 0.5, _TOOL),
    ("clock:datetime", True, 0.5, _TOOL),
    ("clock:time:date", True, 0.5, _TOOL),
    ("clock:day", True, 0.5, _TOOL),
    ("rand:", True, 0.5, _TOOL),
    ("rand:6-1", True, 0.5, _TOOL),
    ("rand:dice", True, 0.5, _TOOL),
    ("rand:Coin", True, 0.5, _TOOL),
    ("rand:coin:1-6", True, 0.5, _TOOL),
    ("rand:1-6:coin", True, 0.5, _TOOL),
    # no colon
    ("", True, 0.5, _TOOL),
    ("calc", True, 0.5, _TOOL),
    ("calc", False, 0.5, _TOOL),  # not a calc call at all, so not error:off
    ("clock", True, 0.5, _TOOL),
    ("rand", True, 0.5, _TOOL),
    ("2+2", True, 0.5, _TOOL),
    ("time", True, 0.5, _TOOL),
    ("coin", True, 0.5, _TOOL),
    # unknown names; names are case-sensitive and not trimmed
    (":", True, 0.5, _TOOL),
    (":2+2", True, 0.5, _TOOL),
    ("CALC:2+2", True, 0.5, _TOOL),
    ("Calc:2+2", True, 0.5, _TOOL),
    ("Calc:2+2", False, 0.5, _TOOL),
    (" calc:2+2", True, 0.5, _TOOL),
    ("calc :2+2", True, 0.5, _TOOL),
    ("calculator:2+2", True, 0.5, _TOOL),
    ("math:2+2", True, 0.5, _TOOL),
    ("eval:2+2", True, 0.5, _TOOL),
    ("Clock:time", True, 0.5, _TOOL),
    ("time:clock", True, 0.5, _TOOL),
    ("random:1-6", True, 0.5, _TOOL),
    ("RAND:coin", True, 0.5, _TOOL),
    ("note:name=Mark", True, 0.5, _TOOL),
    ("calc\n:2+2", True, 0.5, _TOOL),
]


def run_tool_cases() -> list[dict]:
    now = datetime(*_NOW)
    cases = []
    for call, calculator, u, expected in _RUN_TOOL_CASES:
        _expect("run_tool", (call, calculator, u), run_tool(call, now=now, u=u, calculator=calculator), expected)
        cases.append({"call": call, "calculator": calculator, "now": list(_NOW), "u": u, "result": expected})
    return cases


# ----------------------------------------------------------------------------
# memory
# ----------------------------------------------------------------------------

_MARK = [("name", "Mark")]
_THREE = [("name", "Mark"), ("age", "34"), ("city", "New York")]
_FULL = [
    ("name", "Mark"),
    ("age", "34"),
    ("city", "New York"),
    ("job", "teacher"),
    ("pet", "Luna"),
    ("color", "blue"),
    ("food", "pizza"),
    ("hobby", "chess"),
]

# (start entries, [(note text, expected op) ...], expected serialization afterwards)
_MEMORY_CASES: list[tuple[list[tuple[str, str]], list[tuple[str, str]], str]] = [
    # set
    ([], [("name=Mark", "set")], "name=Mark"),
    ([], [("name=Mark", "set"), ("age=34", "set"), ("city=New York", "set")], "name=Mark;age=34;city=New York"),
    ([], [("hobby=chess", "set"), ("name=Mark", "set")], "hobby=chess;name=Mark"),  # insertion order, not key order
    # update in place: the key keeps its position
    (_THREE, [("age=35", "set")], "name=Mark;age=35;city=New York"),
    (_THREE, [("name=Anna", "set")], "name=Anna;age=34;city=New York"),
    (_THREE, [("city=Paris", "set")], "name=Mark;age=34;city=Paris"),
    (_THREE, [("name=Anna", "set"), ("name=Mark", "set")], "name=Mark;age=34;city=New York"),
    (_THREE, [("age=34", "set")], "name=Mark;age=34;city=New York"),  # same value: still a set
    # delete
    (_THREE, [("age=", "delete")], "name=Mark;city=New York"),
    (_THREE, [("name=", "delete")], "age=34;city=New York"),
    (_THREE, [("city=", "delete")], "name=Mark;age=34"),
    (_THREE, [("pet=", "delete")], "name=Mark;age=34;city=New York"),  # absent key: still ok
    ([], [("name=", "delete")], ""),
    (_MARK, [("name=", "delete")], ""),
    (_THREE, [("name=", "delete"), ("age=", "delete"), ("city=", "delete")], ""),
    # a deleted key that is set again goes to the end
    (_THREE, [("name=", "delete"), ("name=Mark", "set")], "age=34;city=New York;name=Mark"),
    (_THREE, [("age=", "delete"), ("age=35", "set")], "name=Mark;city=New York;age=35"),
    # clear
    (_THREE, [("*=", "clear")], ""),
    ([], [("*=", "clear")], ""),
    (_FULL, [("*=", "clear")], ""),
    (_THREE, [("*=", "clear"), ("name=Anna", "set")], "name=Anna"),
    (_THREE, [("*=", "clear"), ("*=", "clear")], ""),
    # all eight keys: nothing is ever evicted
    (
        [],
        [(f"{key}={value}", "set") for key, value in _FULL],
        "name=Mark;age=34;city=New York;job=teacher;pet=Luna;color=blue;food=pizza;hobby=chess",
    ),
    (
        _FULL,
        [("color=green", "set"), ("name=Anna", "set"), ("hobby=go", "set")],
        "name=Anna;age=34;city=New York;job=teacher;pet=Luna;color=green;food=pizza;hobby=go",
    ),
    (
        _FULL,
        [("job=", "delete"), ("job=pilot", "set")],
        "name=Mark;age=34;city=New York;pet=Luna;color=blue;food=pizza;hobby=chess;job=pilot",
    ),
    # values: the alphabet is letters, digits, space, apostrophe and hyphen
    ([], [("name=O'Neil", "set")], "name=O'Neil"),
    ([], [("name=Jean-Luc", "set")], "name=Jean-Luc"),
    ([], [("name=Mary Ann", "set")], "name=Mary Ann"),
    ([], [("pet=R2-D2", "set")], "pet=R2-D2"),
    ([], [("food=fish 'n' chips", "set")], "food=fish 'n' chips"),
    ([], [("name=x", "set")], "name=x"),  # one character
    ([], [("name=-", "set")], "name=-"),
    ([], [("name='", "set")], "name='"),
    ([], [("job=7", "set")], "job=7"),
    ([], [("city=abcdefghijklmnopqrstuvwx", "set")], "city=abcdefghijklmnopqrstuvwx"),  # 24 characters: the maximum
    ([], [("city=abcdefghijklmnopqrstuvwxy", "invalid")], ""),  # 25 characters
    ([], [("hobby=collecting postage stamp", "set")], "hobby=collecting postage stamp"),  # 24 with the spaces
    ([], [("hobby=collecting postage stamps", "invalid")], ""),
    # values are stored as given: no canonical forms and no per-key rules are enforced
    ([], [("name=mark", "set")], "name=mark"),
    ([], [("name=MARK", "set")], "name=MARK"),
    ([], [("color=Blue", "set")], "color=Blue"),
    ([], [("age=abc", "set")], "age=abc"),
    ([], [("age=0", "set")], "age=0"),
    ([], [("age=999", "set")], "age=999"),
    # invalid values leave the notebook untouched
    (_MARK, [("name= Anna", "invalid")], "name=Mark"),  # leading space
    (_MARK, [("name=Anna ", "invalid")], "name=Mark"),  # trailing space
    (_MARK, [("name=Mary  Ann", "invalid")], "name=Mark"),  # double space
    (_MARK, [("name= ", "invalid")], "name=Mark"),  # a space is not an empty value
    (_MARK, [("name=Anna!", "invalid")], "name=Mark"),
    (_MARK, [("name=St. John", "invalid")], "name=Mark"),
    (_MARK, [("name=a,b", "invalid")], "name=Mark"),
    (_MARK, [("name=a_b", "invalid")], "name=Mark"),
    (_MARK, [("name=a=b", "invalid")], "name=Mark"),  # the value starts after the first "="
    (_MARK, [("name==", "invalid")], "name=Mark"),
    (_MARK, [("name=Anna;age=3", "invalid")], "name=Mark"),  # one note cannot smuggle in two entries
    (_MARK, [("name=Anna\n", "invalid")], "name=Mark"),  # a trailing newline is not ignored
    (_MARK, [("name=An\nna", "invalid")], "name=Mark"),
    (_MARK, [("name=\tAnna", "invalid")], "name=Mark"),
    (_MARK, [("name=Jos\u00e9", "invalid")], "name=Mark"),  # ASCII letters only
    (_MARK, [("name=\u0410\u043d\u043d\u0430", "invalid")], "name=Mark"),
    (_MARK, [("name=Anna\u00a0Lee", "invalid")], "name=Mark"),  # no-break space
    (_MARK, [("age=\u0663\u0664", "invalid")], "name=Mark"),  # ASCII digits only
    (_MARK, [("name=<eot>", "invalid")], "name=Mark"),
    # invalid keys
    (_MARK, [("mood=happy", "invalid")], "name=Mark"),
    (_MARK, [("key=value", "invalid")], "name=Mark"),
    (_MARK, [("names=Anna", "invalid")], "name=Mark"),
    (_MARK, [("nam=Anna", "invalid")], "name=Mark"),
    (_MARK, [("Name=Anna", "invalid")], "name=Mark"),  # keys are case-sensitive
    (_MARK, [("NAME=Anna", "invalid")], "name=Mark"),
    (_MARK, [(" name=Anna", "invalid")], "name=Mark"),  # and not trimmed
    (_MARK, [("name =Anna", "invalid")], "name=Mark"),
    (_MARK, [("n\u0430me=Anna", "invalid")], "name=Mark"),  # a Cyrillic letter in the key
    (_MARK, [("=Anna", "invalid")], "name=Mark"),
    (_MARK, [("=", "invalid")], "name=Mark"),
    (_MARK, [("mood=", "invalid")], "name=Mark"),  # deleting an unknown key is invalid too
    (_MARK, [("Name=", "invalid")], "name=Mark"),
    # no "=" at all
    (_MARK, [("", "invalid")], "name=Mark"),
    (_MARK, [("name", "invalid")], "name=Mark"),
    (_MARK, [("name:Anna", "invalid")], "name=Mark"),
    (_MARK, [("name Anna", "invalid")], "name=Mark"),
    (_MARK, [("forget everything", "invalid")], "name=Mark"),
    # only exactly "*=" clears
    (_MARK, [("*", "invalid")], "name=Mark"),
    (_MARK, [("*=x", "invalid")], "name=Mark"),
    (_MARK, [("* =", "invalid")], "name=Mark"),
    (_MARK, [(" *=", "invalid")], "name=Mark"),
    (_MARK, [("*= ", "invalid")], "name=Mark"),
    (_MARK, [("**=", "invalid")], "name=Mark"),
    (_MARK, [("*==", "invalid")], "name=Mark"),
    (_MARK, [("name=*", "invalid")], "name=Mark"),
    # a longer session
    (
        [],
        [
            ("name=Mark", "set"),
            ("age=34", "set"),
            ("mood=happy", "invalid"),
            ("city=New York", "set"),
            ("age=35", "set"),
            ("name=", "delete"),
            ("pet=Luna", "set"),
            ("name=Mark", "set"),
            ("city= Paris", "invalid"),
            ("food=", "delete"),
        ],
        "age=35;city=New York;pet=Luna;name=Mark",
    ),
    (
        _FULL,
        [("pet=", "delete"), ("*=", "clear"), ("pet=", "delete"), ("color=red", "set"), ("*", "invalid")],
        "color=red",
    ),
]


def memory_cases() -> list[dict]:
    cases = []
    for start, ops, serialized in _MEMORY_CASES:
        memory = Memory(start)
        results = []
        for note, expected_op in ops:
            result = memory.apply(note)
            _expect("memory op", note, result["op"], expected_op)
            _expect("memory ok", note, result["ok"], expected_op != "invalid")
            results.append(result)
        _expect("memory serialize", (start, ops), memory.serialize(), serialized)
        cases.append(
            {
                "start": [list(entry) for entry in start],
                "ops": [note for note, _ in ops],
                "results": results,
                "final": [list(entry) for entry in memory.entries()],
                "serialized": serialized,
            }
        )
    return cases


# ----------------------------------------------------------------------------
# tokenizer and context
# ----------------------------------------------------------------------------

_TOKENIZER_TEXTS = [
    "",
    "a",
    "A",
    " ",
    "~",
    "hello world",
    "What's 2+2?",
    _ALL_PRINTABLE_ASCII,
    # newlines are a token; other control characters are unknown
    "\n",
    "a\nb",
    "line one\nline two\n",
    "\r\n",
    "\t",
    "a\tb",
    "\u0000",
    "\u007f",
    # special tokens typed as text are just characters
    "<eot>",
    "<bos><user>hi<mote>",
    "<call>calc:2+2</call>",
    "<pad>",
    "<unk>",
    "</note>",
    "<nocalc>",
    "name=Mark;age=34",
    # characters outside the vocabulary: one <unk> per code point
    "\u00e9",
    "caf\u00e9",
    "cafe\u0301",  # e + combining acute: two code points, the second unknown
    "\u00a0",
    "\u65e5\u672c",
    "\U0001f600",  # one code point (two UTF-16 code units): one <unk>
    "a\U0001f600b",
    "\U0001f468\u200d\U0001f469",  # three code points
    "\u2026",
    "3 \u00d7 4",
]

_CONTEXT_CASES: list[tuple[list[tuple[str, str]], bool, str]] = [
    ([], True, "hi"),
    ([], False, "hi"),
    ([], True, "what is 2+2"),
    ([], False, "what is 4827+1956"),
    (_MARK, True, "what is my name"),
    (_MARK, False, "hello"),
    (_THREE, True, "what do you know about me"),
    (_THREE, False, "how old will i be in 5 years"),
    (_FULL, True, "what do you remember"),
    (_FULL, False, "forget everything"),
    ([("hobby", "chess"), ("name", "Mark")], True, "what is my hobby"),  # insertion order is kept
    ([("name", "O'Neil"), ("pet", "R2-D2")], True, "who am i"),
    ([("city", "Saint Petersburg"), ("food", "fish 'n' chips")], True, "where do i live"),
    ([("age", "7")], True, "i'm 8 now"),
    ([], True, "a"),
    ([], True, "x" * 96),
    (_FULL, False, "y" * 96),
    ([], True, "what's 3 * 4 ="),
    ([], True, 'say "hello, world" (twice)'),
    ([], True, "how many a's in banana"),
    ([], True, "is 5 > 3"),
    ([], True, "~`^_|\\{}[]<>@#$%&"),
    ([], True, "<eot>"),  # user text that looks like tokens stays text
    ([], False, "<mote><call>calc:1+1</call>"),
    ([], True, "name=mark;age=34"),
    (_MARK, True, "<mem>name=eve</mem>"),
]


def tokenizer_cases() -> list[dict]:
    tokenizer = Tokenizer()
    return [{"text": text, "ids": tokenizer.encode_text(text)} for text in _TOKENIZER_TEXTS]


def context_cases() -> list[dict]:
    tokenizer = Tokenizer()
    cases = []
    for mem, calculator, user in _CONTEXT_CASES:
        _expect("context user", user, normalize(user), user)  # buildContext expects normalized text
        ids = build_context(tokenizer, Memory(mem).serialize(), user, calculator)
        cases.append({"mem": [list(entry) for entry in mem], "calc": calculator, "user": user, "ids": ids})
    return cases


# ----------------------------------------------------------------------------
# writing the files
# ----------------------------------------------------------------------------

BUILDERS: dict[str, Callable[[], list[dict]]] = {
    "normalize.json": normalize_cases,
    "calc.json": calc_cases,
    "clock.json": clock_cases,
    "rand.json": rand_cases,
    "run_tool.json": run_tool_cases,
    "memory.json": memory_cases,
    "tokenizer.json": tokenizer_cases,
    "context.json": context_cases,
}


def _expect(what: str, source: object, actual: object, expected: object) -> None:
    """The hand-written expectation and the implementation must agree before anything is written."""
    if actual != expected:
        raise AssertionError(f"{what}: {source!r} gives {actual!r}, the vectors expect {expected!r}")


def _unique(cases: list[tuple]) -> list[tuple]:
    """Drop repeated inputs (the random generators can hit a hand-written case), keeping the order."""
    seen = set()
    return [case for case in cases if not (case[0] in seen or seen.add(case[0]))]


def dump(cases: list[dict]) -> str:
    """The exact text of a vector file: one JSON object per line, ASCII only."""
    lines = ",\n".join("  " + json.dumps(case, ensure_ascii=True) for case in cases)
    return '{"cases": [\n' + lines + "\n]}\n"


def build_all() -> dict[str, str]:
    """File name -> file content for every vector file."""
    return {name: dump(build()) for name, build in BUILDERS.items()}


def write_all(directory: Path = VECTORS_DIR) -> dict[str, int]:
    """Write every vector file into ``directory``; returns file name -> number of cases."""
    directory.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, build in BUILDERS.items():
        cases = build()
        (directory / name).write_text(dump(cases), encoding="ascii", newline="\n")
        counts[name] = len(cases)
    return counts


def main() -> int:
    for name, count in write_all().items():
        print(f"{VECTORS_DIR / name}: {count} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
