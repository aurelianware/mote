"""Character-level tokenizer and context layout (SPEC sections 1 and 3).

Mote reads and writes one character at a time. The vocabulary is tiny: 17 special
tokens that structure a conversation turn (``<bos>``, ``<user>``, ``<call>`` ...)
followed by newline and the 95 printable ASCII characters. The token id is simply
the index into ``shared/vocab.json``, the single source of truth that the Python
and the JavaScript side both load.

Two rules are worth remembering:

* ``encode_text`` never produces a special token. The five characters ``<eot>``
  typed by a user are five character tokens, so user text can never forge
  structure. Special tokens only enter a context through code that places them
  deliberately (``build_context`` here, ``mote.curriculum.core.encode`` for
  training sequences).
* A "character" is a Unicode code point. Anything outside the vocabulary becomes
  ``<unk>``; in practice user text is normalized to printable ASCII first.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from pathlib import Path

# py/mote/tokenizer.py -> repository root is two directories above the package.
REPO_ROOT = Path(__file__).resolve().parents[2]
VOCAB_PATH = REPO_ROOT / "shared" / "vocab.json"

# Special token ids (SPEC section 1). The Tokenizer constructor verifies that the
# vocabulary it loads really assigns these ids, so the constants are always safe to use.
PAD = 0  # batch padding (never generated)
BOS = 1  # start of context
EOT = 2  # end of Mote's turn
USER = 3  # start of the user message
MOTE = 4  # start of Mote's output
THINK, END_THINK = 5, 6  # reasoning scratchpad
CALL, END_CALL = 7, 8  # tool call
RESULT, END_RESULT = 9, 10  # tool result (injected by the runtime, never generated)
NOTE, END_NOTE = 11, 12  # memory write
MEM, END_MEM = 13, 14  # memory block (written by the runtime)
NOCALC = 15  # flag: the calculator tool is switched off
UNK = 16  # any character outside the vocabulary
NEWLINE = 17  # the first character token
N_SPECIAL = 17  # ids below this are special tokens

SPECIAL_TOKENS = (
    "<pad>", "<bos>", "<eot>", "<user>", "<mote>", "<think>", "</think>", "<call>", "</call>",
    "<result>", "</result>", "<note>", "</note>", "<mem>", "</mem>", "<nocalc>", "<unk>",
)


class Tokenizer:
    """Maps between text and token ids, one id per character.

    ``Tokenizer()`` loads ``shared/vocab.json``. Pass a path to load another
    vocabulary file, or a sequence of token strings (for example the ``vocab``
    list stored in a checkpoint header) to use it directly.
    """

    def __init__(self, vocab: str | os.PathLike[str] | Sequence[str] | None = None):
        if vocab is None:
            vocab = VOCAB_PATH
        if isinstance(vocab, (str, os.PathLike)):
            tokens = json.loads(Path(vocab).read_text(encoding="utf-8"))["tokens"]
        else:
            tokens = vocab
        self.tokens: tuple[str, ...] = tuple(tokens)
        self.vocab_size: int = len(self.tokens)
        self._ids = {token: index for index, token in enumerate(self.tokens)}
        self._validate()
        # Only character tokens take part in text encoding: this is what keeps
        # encode_text from ever emitting a special token.
        self._char_ids = {token: index for index, token in enumerate(self.tokens) if index >= N_SPECIAL}

    def _validate(self) -> None:
        if self.tokens[:N_SPECIAL] != SPECIAL_TOKENS:
            raise ValueError("vocabulary must start with the 17 special tokens of SPEC section 1")
        if len(self._ids) != self.vocab_size:
            raise ValueError("vocabulary contains duplicate tokens")
        if any(len(token) != 1 for token in self.tokens[N_SPECIAL:]):
            raise ValueError("every non-special token must be a single character")

    def id(self, token: str) -> int:
        """Id of an exact token string such as ``"<eot>"`` or ``"a"`` (KeyError if unknown)."""
        return self._ids[token]

    def token(self, id: int) -> str:
        """Token string of an id (IndexError if out of range)."""
        if not 0 <= id < self.vocab_size:
            raise IndexError(f"token id {id} is outside 0..{self.vocab_size - 1}")
        return self.tokens[id]

    def is_special(self, id: int) -> bool:
        """True for the 17 structural tokens (``<pad>`` .. ``<unk>``)."""
        return id < N_SPECIAL

    def encode_text(self, text: str) -> list[int]:
        """One id per character; unknown characters become ``<unk>``; never a special token."""
        char_ids = self._char_ids
        return [char_ids.get(char, UNK) for char in text]

    def decode(self, ids: Iterable[int], specials: bool = False) -> str:
        """Concatenate token strings; special tokens are printed literally or skipped."""
        tokens = self.tokens
        return "".join(tokens[id] for id in ids if specials or id >= N_SPECIAL)


# How much effort to put into the answer, as tokens right after ``<bos>[<nocalc>]``. They reuse the
# thinking tags, which never occur in a prompt otherwise, so the vocabulary stays the same.
EFFORT_FLAGS = {"low": ("</think>",), "medium": (), "high": ("<think>",), "extra": ("<think>",) * 2, "max": ("<think>",) * 3}


def build_context(tokenizer: Tokenizer, memory: str, user: str, calculator: bool = True,
                  effort: str = "medium") -> list[int]:
    """Token ids of a prompt: ``<bos>[<nocalc>][EFFORT]<mem>MEMORY</mem><user>USER<mote>`` (SPEC section 3).

    ``memory`` is the serialized notebook (``Memory.serialize()``, possibly empty) and
    ``user`` the already normalized user text. The model continues from ``<mote>``.
    This is the Python twin of the JavaScript runtime's ``buildContext``.
    """
    ids = [BOS] if calculator else [BOS, NOCALC]
    ids.extend(tokenizer.id(flag) for flag in EFFORT_FLAGS[effort])
    ids.append(MEM)
    ids.extend(tokenizer.encode_text(memory))
    ids.append(END_MEM)
    ids.append(USER)
    ids.extend(tokenizer.encode_text(user))
    ids.append(MOTE)
    return ids
