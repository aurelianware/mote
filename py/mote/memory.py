"""Mote's memory notebook (SPEC section 4).

Mote is stateless between turns except for this notebook: a small ordered map
with a fixed set of eight keys. The runtime shows it to the model at the start of
every turn (``<mem>name=Mark;age=34</mem>``) and the model edits it by writing
notes: ``<note>city=Paris</note>`` sets a value, ``<note>city=</note>`` deletes
one and ``<note>*=</note>`` clears the notebook.

The notebook itself only enforces *validity* (a known key, a short value from a
safe alphabet). The *canonical forms* of the SPEC table (names in Title Case, ages
as digits ...) are what the model is trained to write; ``apply`` stores values
exactly as given. The JavaScript runtime mirrors this module in
``web/runtime/memory.js``; ``shared/vectors/memory.json`` keeps them in lockstep.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

KEYS = ("name", "age", "city", "job", "pet", "color", "food", "hobby")

# How each key is called in a sentence: "Your favorite color is blue."
LABELS = {
    "name": "name",
    "age": "age",
    "city": "city",
    "job": "job",
    "pet": "pet",
    "color": "favorite color",
    "food": "favorite food",
    "hobby": "hobby",
}

MAX_VALUE_CHARS = 16

# Words made of letters, digits, apostrophes and hyphens, separated by single spaces.
# The alphabet excludes ';' and '=', so a value can never break the serialized form.
_VALUE = re.compile(r"[A-Za-z0-9'-]+(?: [A-Za-z0-9'-]+)*")


def title_case(s: str) -> str:
    """Uppercase the first letter of each space-separated word; leave the rest unchanged.

    ``mark`` -> ``Mark``, ``mary ann`` -> ``Mary Ann``, ``jean-luc`` -> ``Jean-luc``.
    Only ASCII letters are affected, so Python and JavaScript always agree.
    """
    return " ".join(word[:1].upper() + word[1:] if "a" <= word[:1] <= "z" else word for word in s.split(" "))


def is_valid_value(s: str) -> bool:
    """A valid value is 1..16 characters from ``[A-Za-z0-9 '-]``, no leading/trailing/double space."""
    return isinstance(s, str) and len(s) <= MAX_VALUE_CHARS and _VALUE.fullmatch(s) is not None


def serialize(entries: Iterable[tuple[str, str]]) -> str:
    """``key=value`` entries joined by ``;`` (the text between ``<mem>`` and ``</mem>``)."""
    return ";".join(f"{key}={value}" for key, value in entries)


class Memory:
    """The notebook: an ordered map from the eight ``KEYS`` to valid values.

    ``Memory([("name", "Mark"), ("age", "34")])`` starts with the given entries, in
    order. Because there are eight keys and eight slots, nothing is ever evicted.
    """

    def __init__(self, entries: Iterable[tuple[str, str]] = ()):
        self._entries: dict[str, str] = {}  # dicts keep insertion order
        for key, value in entries:
            if key not in KEYS:
                raise ValueError(f"unknown memory key: {key!r}")
            if key in self._entries:
                raise ValueError(f"duplicate memory key: {key!r}")
            if not is_valid_value(value):
                raise ValueError(f"invalid memory value for {key}: {value!r}")
            self._entries[key] = value

    def entries(self) -> list[tuple[str, str]]:
        """All ``(key, value)`` pairs in insertion order (a copy)."""
        return list(self._entries.items())

    def get(self, key: str) -> str | None:
        """The value stored under ``key``, or None."""
        return self._entries.get(key)

    def serialize(self) -> str:
        """``name=Mark;age=34`` (the empty string for an empty notebook)."""
        return serialize(self._entries.items())

    def apply(self, note_text: str) -> dict:
        """Apply the text of one ``<note>`` and report what happened.

        * ``*=`` clears everything: ``{"ok": True, "op": "clear"}``.
        * ``key=`` deletes that key, which is fine even if it is absent:
          ``{"ok": True, "op": "delete", "key": key}``.
        * ``key=value`` sets the value. An existing key keeps its position, a new
          key is appended: ``{"ok": True, "op": "set", "key": key, "value": value}``.
        * Anything else changes nothing: ``{"ok": False, "op": "invalid"}``.

        The key is everything before the first ``=`` and must be one of ``KEYS``
        exactly; the value must satisfy ``is_valid_value``.
        """
        if note_text == "*=":
            self._entries.clear()
            return {"ok": True, "op": "clear"}
        key, equals, value = note_text.partition("=")
        if equals and key in KEYS:
            if value == "":
                self._entries.pop(key, None)
                return {"ok": True, "op": "delete", "key": key}
            if is_valid_value(value):
                self._entries[key] = value  # assigning to an existing key keeps its position
                return {"ok": True, "op": "set", "key": key, "value": value}
        return {"ok": False, "op": "invalid"}

    def __len__(self) -> int:
        return len(self._entries)

    def __repr__(self) -> str:
        return f"Memory({self.entries()!r})"
