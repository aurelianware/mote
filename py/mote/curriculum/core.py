"""Curriculum core: what a training sample is and how skills are registered (SPEC 10.1).

Mote learns everything from synthetic conversations. A *skill* is a small generator
function that takes a random number generator and a split and returns one ``Sample``:
a user message, the notebook and calculator state before the turn, and the output Mote
should produce. This module holds the shared machinery; the skills themselves live in
the family modules (``talk``, ``knowledge``, ``arith``, ``symbols``, ``memory_skills``).

Writing a skill
---------------
::

    from .core import Sample, skill, rand_word, decorate, background_mem, background_calc

    @skill("str.reverse", weight=1.0, examples=("reverse banana",))
    def reverse(rng, split):
        word = rand_word(rng, split)
        user = decorate(rng, f"reverse {word}", "command")
        answer = [("text", f"{word} reversed is {word[::-1]}.")]
        return Sample("str.reverse", user, answer, background_mem(rng, split), background_calc(rng))

* The name is ``family.skill`` (more dots are fine: ``mem.set.name``); the family is the
  part before the first dot. ``weight`` is the relative sampling frequency in ``generate``.
  ``examples`` are a few user messages that show the skill to people (documentation, UI);
  they are not used for training. ``canned=True`` marks a skill that asks fixed questions
  (see "The train/eval split").
* Use ``rng`` for every random choice: a sample may depend on nothing but ``rng`` and
  ``split``. Generation should be fast (the trainer draws hundreds of samples per second).
* ``user`` must be a fixed point of ``mote.normalize.normalize`` (lowercase ASCII, no
  trailing ``?!.``), 1 to 96 characters.
* ``segments`` is the output in order. ``("text", s)`` is what the user sees, ``("think", s)``
  a scratchpad, ``("call", "calc:2+2")`` a tool call that must be followed directly by its
  ``("result", "4")``, and ``("note", "name=Mark")`` a notebook write. ``Sample.raw()`` shows
  the string this stands for; a ``calc`` result must equal ``mote.tools.calc`` of the argument.
* ``mem`` is the notebook before the turn and ``calc`` the calculator switch. A skill that
  does not care about them passes ``background_mem(rng, split)`` and ``background_calc(rng)``.
* When several answers are equally right (canned variants), put every acceptable segments
  list in ``accept`` and choose ``segments`` among them uniformly. The same (user, mem, calc)
  input must always come with the same ``accept``.
* When the output is generative (a story), set ``pattern`` instead: a regular expression that
  the whole raw output, *including the final* ``<eot>``, must match (``re.fullmatch`` here,
  ``new RegExp("^(?:" + pattern + ")$")`` in the browser). Keep to the syntax that Python and
  JavaScript share and build literal parts with ``regex_literal``, not ``re.escape``.
* Outputs are short, friendly, plain sentences in sentence case that end with ``.``, ``!``
  or ``?``. A whole encoded sample has at most 400 tokens, at most 320 of them generated.
* The same user text must never be produced by two different skills, unless their inputs
  can never coincide: one skill only runs with the calculator on and the other with it off
  (``calc.*`` and ``mental.*``), or one only with an empty notebook and the other only with a
  filled one (``mem.recall_empty`` and ``mem.recall.*``).

The train/eval split
--------------------
Every skill has an *open-class argument*, the free variable of the task: the word for a
string skill, the operands for arithmetic, the name or value for a memory skill.
``split="train"`` must never produce an argument for which ``is_heldout(canonical string)``
is true; ``split="eval"`` must produce only such arguments. Three helpers implement the rule:

* ``pick(rng, pool, split)`` chooses an item of a pool (or of a ``range``),
* ``rand_word(rng, split)`` gives a dictionary word or a random letter string,
* ``draw(rng, split, make)`` calls ``make(rng)`` until the result is on the right side,
  for everything else: ``a, b = draw(rng, split, lambda r: (r.randint(0, 99), r.randint(0, 99)))``.

``in_split(key, split)`` is the bare test. A fixed question ("how are you", "what time is
it", "what is the capital of france") has no open-class argument and appears in both
splits. Register a skill that asks such questions, always or only in one of its branches,
with ``@skill(..., canned=True)``. For every other skill the checker insists that train and
eval never share a (user, mem, calc) input.

Other helpers
-------------
``background_mem`` and ``background_calc`` (state for skills that do not depend on it),
``decorate`` (optional "hey mote, ..." / "... please" wrappers), ``rand_value`` and
``canonical`` (notebook values as typed and as stored), ``article`` (a/an), ``regex_literal``,
``raw_output`` and ``stream`` (a reproducible stream of samples of one skill). The word pools
are in ``pools.py``.

Checking your work
------------------
``MOTE_FAMILIES`` restricts which family modules are imported, so a sibling's half-written
file cannot break your run::

    MOTE_FAMILIES=symbols python -m mote.curriculum.inspect --skill str. --n 5
    MOTE_FAMILIES=symbols python -m mote.curriculum.check --skill str.

``inspect`` prints samples; ``check`` generates a few hundred per skill and verifies every
rule above. Both use ``stream`` with the same seed, so ``inspect --split eval --n 20`` shows
exactly the first 20 eval samples that ``check`` looked at. Run ``check`` without
``MOTE_FAMILIES`` before you finish: collisions between skills of different families only
show up when all of them are loaded.
"""

from __future__ import annotations

import functools
import math
import random
import re
import string
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

from ..memory import KEYS, serialize, title_case
from ..normalize import MAX_USER_CHARS, normalize
from ..tokenizer import (
    CALL,
    END_CALL,
    END_NOTE,
    END_RESULT,
    EFFORT_FLAGS,
    END_THINK,
    EOT,
    NOTE,
    RESULT,
    THINK,
    Tokenizer,
    build_context,
)
from .pools import CITIES, COLORS, FOODS, HOBBIES, JOBS, NAMES, PET_NAMES, RESERVED, WORDS

Segment = tuple[str, str]  # (kind, content)

SEGMENT_KINDS = ("text", "think", "call", "result", "note")
EFFORTS = ("low", "medium", "high", "extra", "max")
SPLITS = ("train", "eval")

# Every kind except "text" is wrapped in a pair of special tokens.
_TAGS = {
    "think": ("<think>", "</think>"),
    "call": ("<call>", "</call>"),
    "result": ("<result>", "</result>"),
    "note": ("<note>", "</note>"),
}
_TAG_IDS = {
    "think": (THINK, END_THINK),
    "call": (CALL, END_CALL),
    "result": (RESULT, END_RESULT),
    "note": (NOTE, END_NOTE),
    "slip": (THINK, END_THINK),  # a planted mistake: context only, never something to imitate
}


# ----------------------------------------------------------------------------
# Samples
# ----------------------------------------------------------------------------


@dataclass
class Work:
    """How Mote works a question out when it is asked for more effort."""

    think: str  # what it writes in its scratchpad before answering
    slip: str | None = None  # the same with a mistake in it, for learning to catch mistakes
    segments: list[Segment] | None = None  # the answer after thinking, when it differs from the quick one


@dataclass
class Sample:
    """One training or evaluation example: a single, independent conversation turn."""

    skill: str  # e.g. "calc.symbolic"
    user: str  # normalized user text
    segments: list[Segment]  # ("text"|"think"|"call"|"result"|"note", content), in order
    mem: list[tuple[str, str]]  # notebook BEFORE the turn
    calc: bool = True  # calculator switched on?
    accept: list[list[Segment]] | None = None  # every acceptable output (None = only `segments`)
    pattern: str | None = None  # generative skills: regex the raw output must fully match
    work: Work | None = None  # how to think it through; see with_effort
    effort: str = "medium"  # one of EFFORTS

    def raw(self) -> str:
        """The raw output string, ending in ``<eot>``."""
        return raw_output(self.segments)

    def prompt(self) -> str:
        """The context the model is given: ``<bos>[<nocalc>][EFFORT]<mem>...</mem><user>...<mote>``."""
        nocalc = "" if self.calc else "<nocalc>"
        return f"<bos>{nocalc}{''.join(EFFORT_FLAGS[self.effort])}<mem>{serialize(self.mem)}</mem><user>{self.user}<mote>"


def raw_output(segments: Sequence[Segment]) -> str:
    """Segments as the string of token strings the runtime would report (SPEC 3.1).

    ``[("call", "calc:2+2"), ("result", "4"), ("text", "2+2 = 4.")]`` becomes
    ``<call>calc:2+2</call><result>4</result>2+2 = 4.<eot>``.
    """
    parts = []
    for kind, content in segments:
        if kind == "text":
            parts.append(content)
        elif kind == "slip":
            parts.append(f"<think>{content}</think>")
        elif kind in _TAGS:
            open_tag, close_tag = _TAGS[kind]
            parts.append(open_tag + content + close_tag)
        else:
            raise ValueError(f"unknown segment kind: {kind!r}")
    parts.append("<eot>")
    return "".join(parts)


def encode(sample: Sample, tokenizer: Tokenizer) -> tuple[list[int], list[int]]:
    """Token ids of the full turn and the loss mask (SPEC 3.2).

    Both lists have the same length. ``mask[i] == 1`` means that ``ids[i]`` is a token the
    model must *produce*: everything after ``<mote>`` up to and including ``<eot>``, except
    the injected ``<result>...</result>`` spans. The prompt and the results are context only
    (mask 0). A trainer shifts by one: the input is ``ids[:-1]`` and the target at input
    position ``i`` is ``ids[i + 1]`` where ``mask[i + 1] == 1`` and "ignore" elsewhere.
    """
    ids = build_context(tokenizer, serialize(sample.mem), sample.user, sample.calc, sample.effort)
    mask = [0] * len(ids)
    for kind, content in sample.segments:
        tokens = tokenizer.encode_text(content)
        if kind != "text":
            if kind not in _TAG_IDS:
                raise ValueError(f"unknown segment kind: {kind!r}")
            open_id, close_id = _TAG_IDS[kind]
            tokens = [open_id, *tokens, close_id]
        ids.extend(tokens)
        mask.extend([0 if kind in ("result", "slip") else 1] * len(tokens))
    ids.append(EOT)
    mask.append(1)
    return ids, mask


SLIP_PROBABILITY = 0.35  # how often the first thought is a planted mistake, when a check follows
_EFFORT_MIX = (("low", 10), ("medium", 45), ("high", 15), ("extra", 15), ("max", 15))


def with_effort(sample: Sample, effort: str, rng: random.Random) -> Sample:
    """The sample as it should be answered with this much effort.

    ``low`` never writes in the scratchpad, ``medium`` is the sample as it is. ``high`` thinks
    first, ``extra`` thinks and then works it out again, ``max`` works it out twice more. In the
    last two an earlier thought is sometimes a planted mistake that the model is not trained to
    make, only to put right. A sample without ``work`` is answered in the same way at every level.
    """
    if effort not in EFFORTS:
        raise ValueError(f"effort must be one of {', '.join(EFFORTS)}, got {effort!r}")
    if effort == "medium":
        return sample
    if effort == "low":
        def quick(segments):
            return [s for s in segments if s[0] != "think"]

        accept = sample.accept and [quick(s) for s in sample.accept]
        return replace(sample, segments=quick(sample.segments), accept=accept, effort=effort)
    work = sample.work or _own_work(sample, rng)
    if work is None:
        return replace(sample, effort=effort)
    thoughts = [("think", work.think)] + [("think", f"again: {work.think}")] * {"high": 0, "extra": 1, "max": 2}[effort]
    if work.slip and len(thoughts) > 1 and rng.random() < SLIP_PROBABILITY:
        wrong = rng.randrange(len(thoughts) - 1)
        for i in range(wrong + 1):  # a mistake stays until it is caught
            thoughts[i] = ("slip", ("again: " if i else "") + work.slip)
    after = [s for s in (work.segments or sample.segments) if s[0] != "think"]
    return replace(sample, segments=thoughts + after, accept=None, effort=effort)


def _own_work(sample: Sample, rng: random.Random) -> Work | None:
    """The scratchpad a sample already starts with, and the same with one digit wrong."""
    kind, trace = sample.segments[0]
    if kind != "think" or sample.accept:
        return None
    places = [i for i, char in enumerate(trace) if char.isdigit()]
    if not places:
        return Work(trace)
    i = rng.choice(places)
    return Work(trace, trace[:i] + rng.choice([d for d in string.digits if d != trace[i]]) + trace[i + 1:])


def random_effort(sample: Sample, rng: random.Random) -> Sample:
    """The sample at a random effort level, for training."""
    levels, weights = zip(*_EFFORT_MIX)
    return with_effort(sample, rng.choices(levels, weights)[0], rng)


# ----------------------------------------------------------------------------
# Skill registry
# ----------------------------------------------------------------------------


class SkillInfo(NamedTuple):
    """What the registry knows about a skill."""

    fn: Callable[[random.Random, str], Sample]  # the generator: fn(rng, split) -> Sample
    weight: float  # relative sampling frequency
    family: str  # the part of the name before the first dot, e.g. "calc"
    examples: tuple[str, ...]  # a few user messages that show the skill to people


REGISTRY: dict[str, SkillInfo] = {}
CANNED: set[str] = set()  # names of the skills registered with canned=True

_SKILL_NAME = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)+")


def skill(name: str, *, weight: float = 1.0, examples: Sequence[str] = (), canned: bool = False) -> Callable:
    """Decorator that registers ``gen(rng: random.Random, split: str) -> Sample`` under ``name``.

    ``canned=True`` declares that the skill asks fixed questions, inputs without an
    open-class argument, which appear in train and eval alike; the checker then does not
    hold the skill to the split rule. The function itself is returned unchanged, so it can
    still be called directly.
    """
    if not _SKILL_NAME.fullmatch(name):
        raise ValueError(f"skill name must look like 'family.skill', got {name!r}")
    if name in REGISTRY:
        raise ValueError(f"skill {name!r} is already registered")
    if not (math.isfinite(weight) and weight > 0):
        raise ValueError(f"skill {name!r}: weight must be a positive number, got {weight!r}")
    if isinstance(examples, str):
        raise TypeError(f"skill {name!r}: examples must be a sequence of strings, not one string")

    def register(fn: Callable[[random.Random, str], Sample]) -> Callable[[random.Random, str], Sample]:
        REGISTRY[name] = SkillInfo(fn, float(weight), name.split(".", 1)[0], tuple(examples))
        if canned:
            CANNED.add(name)
        return fn

    return register


def skill_names(prefix: str = "") -> list[str]:
    """Registered skill names that start with ``prefix``, sorted."""
    return sorted(name for name in REGISTRY if name.startswith(prefix))


def stream(name: str, split: str = "train", seed: int = 0) -> Iterator[Sample]:
    """An endless, reproducible stream of samples of one skill.

    The stream depends only on (name, split, seed), not on which other skills exist.
    ``inspect`` and ``check`` both read it; it is also the natural source for a fixed
    evaluation set: ``itertools.islice(stream(name, "eval", seed), n)``.
    """
    _wants_heldout(split)
    fn = REGISTRY[name].fn
    rng = random.Random(f"{seed}/{split}/{name}")  # string seeds are hashed reproducibly
    while True:
        yield fn(rng, split)


def generate(rng: random.Random, split: str = "train", weights: Mapping[str, float] | None = None) -> Sample:
    """Draw one sample: choose a skill in proportion to its weight, then run its generator.

    ``weights`` (skill name -> weight) replaces the registered weights entirely: only the
    skills it lists can be drawn. Use it to focus on a few skills or to reweight the mix.
    """
    _wants_heldout(split)  # validates the split name
    if weights is None:
        names = sorted(REGISTRY)  # sorted: the draw must not depend on import order
        chances = [REGISTRY[name].weight for name in names]
    else:
        names = sorted(weights)
        unknown = [name for name in names if name not in REGISTRY]
        if unknown:
            raise KeyError(f"unknown skills in weights: {', '.join(unknown)}")
        chances = [weights[name] for name in names]
        if min(chances, default=0.0) < 0:
            raise ValueError("weights must not be negative")
    if not names:
        raise RuntimeError("no skills to generate from (is a family module missing?)")
    name = rng.choices(names, weights=chances)[0]
    sample = REGISTRY[name].fn(rng, split)
    if sample.skill != name:
        raise ValueError(f"skill {name!r} returned a sample labelled {sample.skill!r}")
    return sample


# ----------------------------------------------------------------------------
# The train/eval split
# ----------------------------------------------------------------------------


_DRAW_TRIES = 100_000  # draw: give up (loudly) instead of looping forever
_PICK_TRIES = 32  # pick: rejection attempts before falling back to a scan of the pool


def is_heldout(key: str) -> bool:
    """True for the tenth of all strings that is reserved for evaluation."""
    return zlib.crc32(key.encode("utf-8")) % 10 == 0


def _wants_heldout(split: str) -> bool:
    if split not in SPLITS:
        raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
    return split == "eval"


def in_split(key: str, split: str) -> bool:
    """May an open-class argument with canonical string form ``key`` appear in ``split``?"""
    return is_heldout(key) == _wants_heldout(split)


def draw(rng: random.Random, split: str, make: Callable[[random.Random], Any], key: Callable[[Any], str] = str) -> Any:
    """Call ``make(rng)`` until it yields an argument that belongs to ``split``.

    ``key`` turns the argument into its canonical string form (default ``str``, which is
    fine for numbers and tuples of numbers). About one candidate in ten is held out, so
    ``split="eval"`` needs about ten calls on average.
    """
    wanted = _wants_heldout(split)
    for _ in range(_DRAW_TRIES):
        value = make(rng)
        if is_heldout(key(value)) == wanted:
            return value
    raise RuntimeError(f"draw: no candidate belongs to split {split!r} (does make() ever vary?)")


def pick(rng: random.Random, pool: Sequence[Any], split: str) -> Any:
    """A uniformly random item of ``pool`` that belongs to ``split``.

    The split is decided by ``is_heldout(str(item))``, so ``pick(rng, range(1, 121), split)``
    works as well as ``pick(rng, NAMES, split)``.
    """
    wanted = _wants_heldout(split)
    for _ in range(_PICK_TRIES):  # fast path: rejection sampling, no scan of the pool
        item = rng.choice(pool)
        if is_heldout(str(item)) == wanted:
            return item
    candidates = [item for item in pool if is_heldout(str(item)) == wanted]
    if not candidates:
        raise ValueError(f"pick: the pool has no item for split {split!r}")
    return rng.choice(candidates)


# ----------------------------------------------------------------------------
# Words
# ----------------------------------------------------------------------------

MIN_WORD_LEN, MAX_WORD_LEN = 2, 12
DICTIONARY_SHARE = 0.7  # rand_word: dictionary word vs. random letter string

_VOWELS = "aeiou"
_CONSONANTS = "bcdfghjklmnprstvwz"
# Random letter strings end up in front of people (examples, the eval set), so the few that
# would contain something rude are thrown away.
_UNWANTED = (
    "ass", "cock", "cum", "cunt", "dick", "fag", "fuc", "fuk", "kkk", "nazi", "nig", "piss", "porn", "rape",
    "sex", "shit", "slut", "tit",
)


@functools.lru_cache(maxsize=None)
def _dictionary(heldout: bool, min_len: int, max_len: int) -> tuple[str, ...]:
    return tuple(word for word in WORDS if min_len <= len(word) <= max_len and is_heldout(word) == heldout)


def _letter_string(rng: random.Random, length: int) -> str:
    if rng.random() < 0.5:  # pronounceable: consonants and vowels alternate ("zubora", "akepo")
        vowel_first = rng.random() < 0.3
        return "".join(rng.choice(_VOWELS if (i % 2 == 0) == vowel_first else _CONSONANTS) for i in range(length))
    return "".join(rng.choices(string.ascii_lowercase, k=length))  # anything goes ("xqzvkj")


def rand_word(rng: random.Random, split: str, min_len: int = MIN_WORD_LEN, max_len: int = MAX_WORD_LEN) -> str:
    """A word of ``min_len..max_len`` letters a-z for string skills, honouring the split.

    About 70% of the time it is a dictionary word (uniform over ``pools.WORDS`` in the length
    range, so mostly 4 to 8 letters); otherwise a random letter string whose length is
    uniform over the range, half of them pronounceable. The split is decided by
    ``is_heldout(word)``. Never returns a word in ``pools.RESERVED``.
    """
    if not MIN_WORD_LEN <= min_len <= max_len <= MAX_WORD_LEN:
        raise ValueError(f"rand_word: need {MIN_WORD_LEN} <= min_len <= max_len <= {MAX_WORD_LEN}")
    wanted = _wants_heldout(split)
    if rng.random() < DICTIONARY_SHARE:
        words = _dictionary(wanted, min_len, max_len)
        if words:  # very narrow ranges may have no dictionary word on one side of the split
            return rng.choice(words)
    while True:
        word = _letter_string(rng, rng.randint(min_len, max_len))
        if is_heldout(word) == wanted and word not in RESERVED and not any(bad in word for bad in _UNWANTED):
            return word


def article(word: str) -> str:
    """``"an"`` before a vowel letter, otherwise ``"a"``.

    This plain rule is right for every item of ``pools.ANIMALS`` and ``pools.JOBS`` and for
    most words; the pools avoid the exceptions ("a unicorn", "an hour").
    """
    return "an" if word.startswith(("a", "e", "i", "o", "u")) else "a"


# ----------------------------------------------------------------------------
# Notebook values and background state
# ----------------------------------------------------------------------------

# Where the values of each notebook key come from (as the user would type them).
VALUE_POOLS: dict[str, Sequence[Any]] = {
    "name": NAMES,
    "age": range(1, 121),
    "city": CITIES,
    "job": JOBS,
    "pet": PET_NAMES,
    "color": COLORS,
    "food": FOODS,
    "hobby": HOBBIES,
}
_TITLE_CASE_KEYS = frozenset({"name", "city", "pet"})

BACKGROUND_MEM_EMPTY = 0.45  # background_mem: share of empty notebooks
BACKGROUND_CALC_ON = 0.85  # background_calc: share of turns with the calculator on


def rand_value(rng: random.Random, key: str, split: str) -> str:
    """A random value for a notebook key as a user would type it: ``"new york"``, ``"34"``."""
    return str(pick(rng, VALUE_POOLS[key], split))


def canonical(key: str, value: str) -> str:
    """The form in which a typed value is stored in the notebook (SPEC section 4).

    Names, cities and pet names are written in Title Case (``new york`` -> ``New York``);
    everything else is stored as typed.
    """
    return title_case(value) if key in _TITLE_CASE_KEYS else value


def background_mem(rng: random.Random, split: str) -> list[tuple[str, str]]:
    """Random notebook content for skills that do not depend on the notebook.

    Empty about 45% of the time; otherwise 1 to 8 entries (uniformly) over distinct keys in
    random order, with canonical values from the pools. The values honour the split, so
    eval notebooks only hold values that training never showed. A full notebook can take
    up to 140 tokens: skills with long outputs can keep just ``background_mem(...)[:3]``.
    """
    if rng.random() < BACKGROUND_MEM_EMPTY:
        return []
    keys = rng.sample(KEYS, rng.randint(1, len(KEYS)))
    return [(key, canonical(key, rand_value(rng, key, split))) for key in keys]


def background_calc(rng: random.Random) -> bool:
    """Calculator switch for skills that do not care about it: on about 85% of the time."""
    return rng.random() < BACKGROUND_CALC_ON


# ----------------------------------------------------------------------------
# Politeness and address wrappers
# ----------------------------------------------------------------------------

DECORATE_PROBABILITY = 0.4
STACK_PROBABILITY = 0.3  # of those, how often a lead-in and an ending come together

# (prefix, suffix) pairs: the ways people pad a request. The model has to learn to look
# through every one of them for every skill.
_ADDRESS = (("hey mote ", ""), ("hey mote, ", ""), ("mote, ", ""), ("ok mote, ", ""), ("hi mote, ", ""))
_OPENERS = (("so ", ""), ("ok ", ""), ("um ", ""), ("hey, ", ""))
WRAPPERS: dict[str, tuple[tuple[str, str], ...]] = {
    # "what is the capital of france", "how many a's in banana"
    "question": _ADDRESS + _OPENERS
    + (("tell me ", ""), ("can you tell me ", ""), ("do you know ", ""), ("please tell me ", ""))
    + (("", " mote"), ("", " please"), ("", " right now"), ("", " for me")),
    # "reverse banana", "tell me a joke", "forget my name"
    "command": _ADDRESS + _OPENERS
    + (("please ", ""), ("can you ", ""), ("could you ", ""), ("can you please ", ""), ("could you please ", ""))
    + (("", " please"), ("", " mote"), ("", " for me"), ("", " now")),
    # "my name is mark", "i'm tired": no suffixes, a trailing word could be taken for part of the value
    "statement": _ADDRESS + (("by the way ", ""), ("just so you know, ", ""), ("so ", ""), ("ok so ", ""), ("well ", "")),
    # "hello", "thanks", "good job"
    "social": (("", " mote"), ("hey mote, ", ""), ("mote, ", ""), ("oh ", ""), ("ok ", ""), ("well ", "")),
}

_WORD = re.compile(r"[a-z]+")


def decorate(rng: random.Random, text: str, kind: str) -> str:
    """Sometimes wrap a user text in an address or politeness phrase.

    Now and then a wrapper of ``WRAPPERS[kind]`` is applied (sometimes a lead-in and an ending), e.g.
    ``"reverse banana"`` -> ``"hey mote, reverse banana"`` or ``"reverse banana please"``.
    ``kind`` says what is grammatical: ``"question"``, ``"command"`` or ``"statement"``
    (use ``"statement"`` whenever the text ends in a value the user states, such as a name).
    The text is returned unchanged if the wrapped text would be longer than 96 characters,
    would not be a ``normalize`` fixed point, or would repeat a word the text already
    contains ("please please help", "hey mote, hey").
    """
    if kind not in WRAPPERS:
        raise ValueError(f"decorate: kind must be one of {', '.join(WRAPPERS)}, got {kind!r}")
    if rng.random() >= DECORATE_PROBABILITY:
        return text
    prefix, suffix = rng.choice(WRAPPERS[kind])
    others = [w for w in WRAPPERS[kind] if bool(w[0]) != bool(prefix)]
    if others and rng.random() < STACK_PROBABILITY:
        second = rng.choice(others)
        both = (prefix or second[0], suffix or second[1])
        if set(_WORD.findall(both[0])).isdisjoint(_WORD.findall(both[1])):
            prefix, suffix = both
    if not set(_WORD.findall(prefix + suffix)).isdisjoint(_WORD.findall(text)):
        return text
    wrapped = prefix + text + suffix
    if len(wrapped) > MAX_USER_CHARS or normalize(wrapped) != wrapped:
        return text
    return wrapped


# ----------------------------------------------------------------------------
# Patterns
# ----------------------------------------------------------------------------

_REGEX_SPECIAL = re.compile(r"[\\^$.|?*+()\[\]{}]")


def regex_literal(text: str) -> str:
    """Escape ``text`` for use inside a ``Sample.pattern``.

    Unlike ``re.escape`` this escapes only the characters that are special in both Python
    and JavaScript regular expressions, so the pattern stays valid in the browser's exam.
    """
    return _REGEX_SPECIAL.sub(r"\\\g<0>", text)
