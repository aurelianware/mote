"""User-text normalization (SPEC section 2).

Everything a user types passes through ``normalize`` before the model sees it.
The model was trained on lowercase printable ASCII without trailing punctuation,
so ``"  What's 2+2???  "``, ``"what's 2+2"`` and ``"WHAT’S 2+2!"`` must all become
the same 10 characters. The JavaScript runtime implements the identical seven
steps (``web/runtime/normalize.js``); ``shared/vectors/normalize.json`` keeps the
two in lockstep.
"""

from __future__ import annotations

import re
import unicodedata

MAX_USER_CHARS = 96

_COMBINING_MARKS = re.compile("[\u0300-\u036f]")
_OUTSIDE_PRINTABLE_ASCII = re.compile("[^\u0020-\u007e]")
_SPACE_RUNS = re.compile(" {2,}")

# Step 2: typographic characters with an obvious ASCII meaning. Only the characters
# listed in the SPEC are mapped; look-alikes that are not listed are deleted by step 3.
_TYPOGRAPHY = str.maketrans(
    {
        "\u2018": "'",  # left single quotation mark
        "\u2019": "'",  # right single quotation mark
        "\u201a": "'",  # single low-9 quotation mark
        "\u2032": "'",  # prime
        "\u201c": '"',  # left double quotation mark
        "\u201d": '"',  # right double quotation mark
        "\u201e": '"',  # double low-9 quotation mark
        "\u2033": '"',  # double prime
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2212": "-",  # minus sign
        "\u00d7": "*",  # multiplication sign
        "\u2715": "*",  # multiplication x
        "\u00f7": "/",  # division sign
        "\u2026": "...",  # horizontal ellipsis
        "\u00a0": " ",  # no-break space
        "\t": " ",
        "\r": " ",
        "\n": " ",
        "\f": " ",
        "\v": " ",
    }
)


def normalize(text: str) -> str:
    """Canonical form of a user message: lowercase printable ASCII, at most 96 characters.

    The result may be empty. ``normalize`` is idempotent.
    """
    # 1. Decompose accented letters and drop the accents: "José" -> "Jose".
    text = _COMBINING_MARKS.sub("", unicodedata.normalize("NFD", text))
    # 2. Typographic quotes, dashes, math signs and whitespace -> ASCII.
    text = text.translate(_TYPOGRAPHY)
    # 3. Delete everything that is still outside printable ASCII.
    text = _OUTSIDE_PRINTABLE_ASCII.sub("", text)
    # 4. Lowercase A-Z (only ASCII is left, so str.lower touches nothing else).
    text = text.lower()
    # 5. Collapse runs of spaces and trim both ends.
    text = _SPACE_RUNS.sub(" ", text).strip(" ")
    # 6. Keep at most the first 96 characters.
    text = text[:MAX_USER_CHARS]
    # 7. Drop trailing sentence punctuation (and a space that step 6 may have exposed).
    return text.rstrip("?!. ")
