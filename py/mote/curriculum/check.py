"""Verify the curriculum against the rules of SPEC 10.1.

    python -m mote.curriculum.check [--n 300] [--skill PREFIX] [--seed 0]

For every registered skill (or those whose name starts with PREFIX) this generates N
train and N eval samples from ``core.stream`` and verifies, for every sample:

* **user**: a ``normalize`` fixed point of 1..96 characters.
* **mem**: known keys, no duplicates, valid values in the canonical form of SPEC section 4.
* **segments**: valid kinds, non-empty contents, only vocabulary characters, no special
  token strings; every result directly follows a call and every call is followed by a
  result; at most 3 calls; a calc result equals ``tools.calc`` of the argument; a clock or
  rand result is a value that tool can return for that call; no calc call while the
  calculator is off; every note applies cleanly to the notebook and stores a canonical
  value; the visible text is not empty, does not start with whitespace and ends with
  ``.``, ``!`` or ``?``.
* **accept** (when set): contains ``segments``, has no duplicates, and every variant obeys
  the segment rules.
* **pattern** (when set): compiles, keeps to the regex syntax shared with JavaScript, and
  fully matches ``raw()``, that is the raw output *including* the final ``<eot>``.
* **tokens**: at most 400 in total and at most 320 generated; the ids spell
  ``prompt() + raw()``; the loss mask of ``encode`` covers exactly the tokens of SPEC 3.2.

For every skill:

* **determinism**: the same seed gives the same samples.
* **split**: train and eval never share a (user, mem, calc) input, and from the same random
  state the two splits never get the same input (which catches a generator that does not
  pass ``split`` on, however large its argument space). Canned skills are exempt: those
  registered with ``canned=True`` and those that produce fewer than 50 distinct user texts.
* **consistency**: the same input with the same tool results always comes with the same
  set of acceptable outputs (skills that set ``pattern`` are exempt).
* **examples**: the registered example messages normalize to 1..96 characters.

Across skills:

* **conflict**: no user text is produced by two different skills. One case is allowed,
  because the calculator switch tells the two apart: a skill that was only ever generated
  with the calculator on may share texts with one that was only generated with it off,
  and likewise for skills that only ever see an empty or only ever a filled notebook.

The command prints one table row per skill (the ``split`` column says whether the split
rule was checked or the skill counts as canned), then every problem, and exits with status 1
if there is any. A problem ends with the place it was found, e.g. ``[eval #17: 'reverse
kiwi']``; ``python -m mote.curriculum.inspect --skill NAME --split eval --n 18`` shows that
very sample last. All checks are plain functions so that tests can call them.
"""

from __future__ import annotations

import argparse
import itertools
import random
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from .. import tools
from ..memory import KEYS, Memory, is_valid_value
from ..normalize import MAX_USER_CHARS, normalize
from ..tokenizer import END_RESULT, EOT, MOTE, RESULT, SPECIAL_TOKENS, UNK, Tokenizer
from .core import (
    CANNED,
    REGISTRY,
    SEGMENT_KINDS,
    SPLITS,
    Sample,
    Segment,
    canonical,
    encode,
    raw_output,
    skill_names,
    stream,
)

MAX_TOKENS = 400  # SPEC 10.1: length limit of an encoded sample
MAX_GENERATED_TOKENS = 320  # SPEC 3.1: the runtime stops after this many generated tokens
MAX_CALLS = 3  # SPEC 3.1: a fourth call ends the turn
CANNED_USER_TEXTS = 50  # a skill with fewer distinct user texts is treated as canned
DETERMINISM_SAMPLES = 25  # how many samples per split are generated a second time
SPLIT_TRIALS = 50  # how many times train and eval are generated from the same random state


# ----------------------------------------------------------------------------
# One sample
# ----------------------------------------------------------------------------


def _is_pairs(value: object) -> bool:
    """True for a list (or tuple) of 2-item sequences of strings."""
    return isinstance(value, (list, tuple)) and all(
        isinstance(pair, (list, tuple)) and len(pair) == 2 and all(isinstance(item, str) for item in pair)
        for pair in value
    )


def check_shape(sample: Sample) -> list[str]:
    """Field types. When this fails, the other checks cannot run."""
    problems = []
    if not isinstance(sample.user, str):
        problems.append("user: must be a string")
    if not _is_pairs(sample.mem):
        problems.append("mem: must be a list of (key, value) string pairs")
    if not _is_pairs(sample.segments):
        problems.append("segments: must be a list of (kind, content) string pairs")
    if not isinstance(sample.calc, bool):
        problems.append("calc: must be a bool")
    if sample.accept is not None and not (
        isinstance(sample.accept, (list, tuple)) and all(_is_pairs(variant) for variant in sample.accept)
    ):
        problems.append("accept: must be None or a list of segment lists")
    if sample.pattern is not None and not isinstance(sample.pattern, str):
        problems.append("pattern: must be None or a string")
    return problems


def check_user(user: str) -> list[str]:
    """The user text is 1..96 characters and a fixed point of ``normalize``."""
    if not 1 <= len(user) <= MAX_USER_CHARS:
        return [f"user: length {len(user)} is outside 1..{MAX_USER_CHARS}"]
    if normalize(user) != user:
        return [f"user: not a normalize fixed point (normalize gives {normalize(user)!r})"]
    return []


def is_canonical(key: str, value: str) -> bool:
    """Is ``value`` written the way SPEC section 4 stores values of ``key``?

    Ages are integers 1..120 in plain digits; names, cities and pet names are Title Case
    of lowercase text; everything else is lowercase.
    """
    if key == "age":
        return value.isascii() and value.isdigit() and value == str(int(value)) and 1 <= int(value) <= 120
    return value == canonical(key, value.lower())


def check_mem(mem: Sequence[tuple[str, str]]) -> list[str]:
    """The notebook before the turn: known keys, no duplicates, valid canonical values."""
    problems = []
    seen = set()
    for key, value in mem:
        if key not in KEYS:
            problems.append(f"mem: unknown key {key!r}")
        elif key in seen:
            problems.append(f"mem: duplicate key {key!r}")
        elif not is_valid_value(value):
            problems.append(f"mem: invalid value {key}={value!r}")
        elif not is_canonical(key, value):
            problems.append(f"mem: value is not in canonical form: {key}={value!r}")
        seen.add(key)
    return problems


_CLOCK_TIME = re.compile(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]")
_CLOCK_DATE = re.compile(r"[A-Z][a-z]+, [A-Z][a-z]+ ([1-9][0-9]?), ([0-9]{1,4})")
_ALMOST_ONE = 1 - 2**-53  # the largest float below 1


def _is_clock_date(text: str) -> bool:
    """Could ``clock("date", now)`` return ``text`` for some ``now``? (Checks the weekday too.)"""
    match = _CLOCK_DATE.fullmatch(text)
    if not match:
        return False
    day, year = int(match[1]), int(match[2])
    for month in range(1, 13):
        try:
            candidate = datetime(year, month, day)
        except ValueError:  # no such day in this month (or year 0)
            continue
        if tools.clock("date", candidate) == text:
            return True
    return False


def check_result(call: str, result: str, calc_on: bool) -> str | None:
    """Is ``result`` what the runtime could inject after ``call``? Returns a problem or None."""
    name, colon, arg = call.partition(":")
    if not colon or name not in ("calc", "clock", "rand", "sort"):
        return f"call {call!r} is not calc:..., clock:..., rand:... or sort:..."
    if name == "sort":
        expected = tools.sort(arg)
        if expected == tools.ERROR_TOOL:
            return f"malformed call {call!r}"
        return None if result == expected else f"result of {call!r} must be {expected!r}, not {result!r}"
    if name == "calc":
        if not calc_on:
            return f"call {call!r} while the calculator is off"
        expected = tools.calc(arg)
        return None if result == expected else f"result of {call!r} must be {expected!r}, not {result!r}"
    if name == "clock":
        if arg not in ("time", "date"):
            return f"malformed call {call!r}"
        well_formed = _CLOCK_TIME.fullmatch(result) is not None if arg == "time" else _is_clock_date(result)
        return None if well_formed else f"{result!r} is not a possible result of {call!r}"
    # rand: ask the tool itself for the smallest and the largest possible result
    low, high = tools.rand(arg, 0.0), tools.rand(arg, _ALMOST_ONE)
    if low == tools.ERROR_TOOL:
        return f"malformed call {call!r}"
    if arg == "coin":
        possible = result in (low, high)
    else:
        is_plain_integer = result.isascii() and result.isdigit() and result == str(int(result))
        possible = is_plain_integer and int(low) <= int(result) <= int(high)
    return None if possible else f"{result!r} is not a possible result of {call!r}"


def check_segments(
    segments: Sequence[Segment], mem: Sequence[tuple[str, str]], calc: bool, tokenizer: Tokenizer
) -> list[str]:
    """Everything that must hold for one output (``sample.segments`` or a variant in ``accept``)."""
    if not segments:
        return ["segments: the output is empty"]
    problems = []
    try:
        memory = Memory(mem)
    except ValueError:  # reported by check_mem; notes are still checked against an empty notebook
        memory = Memory()
    calls = 0
    previous_kind, previous_content = "", ""
    for kind, content in segments:
        if kind not in SEGMENT_KINDS:
            problems.append(f"segments: unknown kind {kind!r}")
            continue
        if not content:
            problems.append(f"segments: empty {kind} segment")
        if UNK in tokenizer.encode_text(content):
            outside = "".join(sorted({char for char in content if tokenizer.encode_text(char) == [UNK]}))
            problems.append(f"segments: characters outside the vocabulary: {outside!r}")
        if any(token in content for token in SPECIAL_TOKENS):
            problems.append(f"segments: a special token string inside a {kind} segment: {content!r}")

        if previous_kind == "call" and kind != "result":
            problems.append(f"segments: call {previous_content!r} is not followed by its result")
        if kind == "result":
            if previous_kind != "call":
                problems.append(f"segments: result {content!r} does not follow a call")
            else:
                problem = check_result(previous_content, content, calc)
                if problem:
                    problems.append(f"segments: {problem}")
        elif kind == "call":
            calls += 1
        elif kind == "note":
            outcome = memory.apply(content)
            if not outcome["ok"]:
                problems.append(f"segments: note {content!r} is not a valid notebook write")
            elif outcome["op"] == "set" and not is_canonical(outcome["key"], outcome["value"]):
                problems.append(f"segments: note {content!r} does not store a canonical value")
        previous_kind, previous_content = kind, content
    if previous_kind == "call":
        problems.append(f"segments: call {previous_content!r} is not followed by its result")
    if calls > MAX_CALLS:
        problems.append(f"segments: {calls} calls, the runtime allows {MAX_CALLS} per turn")

    visible = "".join(content for kind, content in segments if kind == "text")
    if not visible:
        problems.append("segments: no visible text")
    else:
        if visible[0].isspace():
            problems.append(f"segments: the visible text starts with whitespace: {visible!r}")
        if visible[-1] not in ".!?":
            problems.append(f"segments: the visible text does not end with '.', '!' or '?': {visible!r}")
    return problems


def check_accept(sample: Sample, tokenizer: Tokenizer) -> list[str]:
    """``accept`` lists every acceptable output, ``segments`` among them, each one well-formed."""
    if sample.accept is None:
        return []
    if not sample.accept:
        return ["accept: is empty (use None when only `segments` is acceptable)"]
    problems = []
    raws = [_raw(variant) for variant in sample.accept]
    own = _raw(sample.segments)
    if own not in raws:
        problems.append("accept: does not contain `segments`")
    if len(set(raws)) < len(raws):
        problems.append("accept: lists the same output more than once")
    for variant, raw in zip(sample.accept, raws):
        if raw != own:  # `segments` itself is checked by check_sample
            problems.extend(
                f"accept: variant {raw!r}: {problem}"
                for problem in check_segments(variant, sample.mem, sample.calc, tokenizer)
            )
    return problems


def _raw(segments: Sequence[Segment]) -> str:
    """``raw_output`` that tolerates unknown kinds (they are reported by check_segments)."""
    return raw_output([(kind if kind in SEGMENT_KINDS else "text", content) for kind, content in segments])


# Escapes that mean the same in Python's `re` and in JavaScript (with or without the u flag).
_PORTABLE_ESCAPES = frozenset("\\^$.|?*+()[]{}/dDwWsSbBnrtfv123456789")
_PORTABLE_REPEAT = re.compile(r"\{[0-9]+(?:,[0-9]*)?\}")  # {3} {3,} {3,5}; not Python's {,5}


def unportable_regex_syntax(pattern: str) -> list[str]:
    """Constructs in ``pattern`` that Python accepts but a JavaScript RegExp may not.

    This is a lint, not a parser: it flags escapes of ordinary characters (``re.escape``
    writes ``\\ `` for a space), group syntax other than ``(...)``, ``(?:...)`` and
    lookarounds (so ``(?P<name>...)`` and inline flags), possessive quantifiers, braces
    that are not a ``{m}``, ``{m,}`` or ``{m,n}`` repeat, and character classes that start
    with ``]``.
    """
    findings = []
    in_class = False
    previous = ""
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "\\":
            escaped = pattern[index + 1 : index + 2]
            if escaped not in _PORTABLE_ESCAPES and not (in_class and escaped == "-"):
                findings.append(f"the escape \\{escaped}")
            index += 2
            previous = "\\"
            continue
        if in_class:
            in_class = char != "]"
        elif char == "[":
            in_class = True
            if pattern[index + 1 : index + 2] == "]" or pattern[index + 1 : index + 3] == "^]":
                findings.append("a character class that starts with ]")
        elif char == "(" and pattern[index + 1 : index + 2] == "?":
            if pattern[index + 2 : index + 3] not in (":", "=", "!") and pattern[index + 2 : index + 4] not in ("<=", "<!"):
                findings.append(f"the group {pattern[index : index + 4]}...")
        elif char == "+" and previous in ("*", "+", "?", "}"):
            findings.append(f"the possessive quantifier {previous}+")
        elif char == "{" and not _PORTABLE_REPEAT.match(pattern, index):
            findings.append("a brace that is not a {m}, {m,} or {m,n} repeat")
        elif char == "}" and not _PORTABLE_REPEAT.search(pattern[: index + 1] + "$"):
            findings.append("an unescaped }")
        previous = char
        index += 1
    return findings


def check_pattern(sample: Sample) -> list[str]:
    """``pattern`` is a portable regex that fully matches the raw output including ``<eot>``."""
    if sample.pattern is None:
        return []
    try:
        compiled = re.compile(sample.pattern)
    except re.error as error:
        return [f"pattern: does not compile: {error}"]
    problems = [f"pattern: {finding} is not portable to JavaScript" for finding in unportable_regex_syntax(sample.pattern)]
    if not compiled.fullmatch(_raw(sample.segments)):
        problems.append("pattern: does not fully match raw() (the raw output including the final <eot>)")
    return problems


def supervised_mask(ids: Sequence[int]) -> list[int]:
    """The loss mask of SPEC 3.2, derived from the token ids alone.

    A token is supervised when it comes after ``<mote>``, up to and including ``<eot>``,
    and is not part of an injected ``<result>...</result>`` span.
    """
    mask = []
    generating = in_result = False
    for token in ids:
        if token == RESULT:
            in_result = True
        mask.append(1 if generating and not in_result else 0)
        if token == END_RESULT:
            in_result = False
        elif token == MOTE:
            generating = True
        elif token == EOT:
            generating = False
    return mask


def check_tokens(sample: Sample, tokenizer: Tokenizer) -> tuple[list[str], int, int]:
    """Encode the sample; return (problems, number of tokens, number of supervised tokens)."""
    ids, mask = encode(sample, tokenizer)
    generated = sum(mask)
    problems = []
    if len(ids) > MAX_TOKENS:
        problems.append(f"tokens: {len(ids)} tokens, the limit is {MAX_TOKENS}")
    if generated > MAX_GENERATED_TOKENS:
        problems.append(f"tokens: {generated} generated tokens, the runtime stops after {MAX_GENERATED_TOKENS}")
    if UNK in ids:
        problems.append("tokens: the sample contains characters outside the vocabulary")
    elif tokenizer.decode(ids, specials=True) != sample.prompt() + sample.raw():
        problems.append("tokens: the ids do not spell prompt() + raw()")
    if mask != supervised_mask(ids):
        problems.append("tokens: the loss mask does not cover exactly the tokens of SPEC 3.2")
    return problems, len(ids), generated


def _examine(sample: Sample, tokenizer: Tokenizer) -> tuple[list[str], int, int]:
    """All checks of a sample whose fields have the right types (see ``check_shape``).

    Returns (problems, number of tokens, number of supervised tokens).
    """
    problems = check_user(sample.user)
    problems += check_mem(sample.mem)
    problems += check_segments(sample.segments, sample.mem, sample.calc, tokenizer)
    problems += check_accept(sample, tokenizer)
    problems += check_pattern(sample)
    if any(kind not in SEGMENT_KINDS for kind, _ in sample.segments):
        return problems, 0, 0  # cannot be encoded
    token_problems, tokens, generated = check_tokens(sample, tokenizer)
    return problems + token_problems, tokens, generated


def check_sample(sample: Sample, tokenizer: Tokenizer | None = None) -> list[str]:
    """Every problem of one sample, as readable strings (empty when the sample is fine)."""
    return check_shape(sample) or _examine(sample, tokenizer or Tokenizer())[0]


# ----------------------------------------------------------------------------
# One skill
# ----------------------------------------------------------------------------


@dataclass
class SkillReport:
    """What ``check_skill`` found out about one skill."""

    name: str
    weight: float
    samples: int = 0
    tokens: int = 0  # summed over all samples
    max_tokens: int = 0
    supervised: int = 0  # summed over all samples
    texts: set[str] = field(default_factory=set)  # distinct user texts
    calc_flags: set[bool] = field(default_factory=set)  # calculator states the skill was seen with
    mem_flags: set[bool] = field(default_factory=set)  # notebooks seen: non-empty (True), empty (False)
    canned: bool = False  # exempt from the split rule (declared, or too few distinct user texts)
    problems: list[str] = field(default_factory=list)

    @property
    def mean_tokens(self) -> float:
        return self.tokens / self.samples if self.samples else 0.0

    @property
    def mean_supervised(self) -> float:
        return self.supervised / self.samples if self.samples else 0.0


def _input_key(sample: Sample) -> tuple:
    """What the model sees before it answers."""
    return (sample.user, tuple(map(tuple, sample.mem)), sample.calc)


def is_canned(name: str, texts: int, samples: int) -> bool:
    """Is the skill exempt from the split rule?

    Yes when it was registered with ``canned=True``, and also when it looks canned: fewer
    than 50 distinct user texts, each of them seen twice on average (without the second
    condition a run with a small ``--n`` would make every skill look canned).
    """
    return name in CANNED or (texts < CANNED_USER_TEXTS and 2 * texts <= samples)


_SPLIT_HINT = (
    "(draw every open-class argument with pick, rand_word or draw; "
    "a skill that asks fixed questions is registered with canned=True)"
)


def check_split(train: Iterable[Sample], evals: Iterable[Sample]) -> list[str]:
    """No eval sample has a (user, mem, calc) input that also occurs in a train sample."""
    seen_in_train = {_input_key(sample) for sample in train}
    shared = sorted({sample.user for sample in evals if _input_key(sample) in seen_in_train})
    if not shared:
        return []
    return [f"split: {len(shared)} user texts occur with the same mem and calc in train and eval, e.g. {shared[0]!r} {_SPLIT_HINT}"]


def check_split_effect(name: str, seed: int = 0, trials: int = SPLIT_TRIALS) -> list[str]:
    """Started from the same random state, train and eval never get the same input.

    A held-out argument can never equal one that is not held out, so an identical pair
    means that this sample did not depend on ``split``. Unlike ``check_split`` this does
    not rely on two random streams colliding: it also catches a generator (or one branch
    of it) that ignores the split while drawing from a huge argument space.
    """
    fn = REGISTRY[name].fn
    same = []
    for trial in range(trials):
        state = f"{seed}/{name}/trial {trial}"
        train, evals = fn(random.Random(state), "train"), fn(random.Random(state), "eval")
        if _input_key(train) == _input_key(evals):
            same.append(train.user)
    if not same:
        return []
    return [f"split: {len(same)} of {trials} same-seed trials give train and eval the same input, e.g. {same[0]!r} {_SPLIT_HINT}"]


def check_consistency(samples: Iterable[Sample]) -> list[str]:
    """The same input (and tool results) always comes with the same acceptable outputs."""
    problems = []
    outputs_by_input: dict[tuple, frozenset[str]] = {}
    reported = set()
    for sample in samples:
        if sample.pattern is not None:
            continue  # generative skills answer the same input in many ways by design
        results = tuple(content for kind, content in sample.segments if kind == "result")
        key = (*_input_key(sample), results)
        outputs = frozenset(_raw(variant) for variant in (sample.accept or [sample.segments]))
        known = outputs_by_input.setdefault(key, outputs)
        if known != outputs and key not in reported:
            reported.add(key)
            example = min(known ^ outputs)
            problems.append(
                f"consistency: the input {sample.user!r} does not always come with the same acceptable outputs "
                f"({example!r} is accepted only sometimes); list every variant in `accept`"
            )
    return problems


def check_examples(name: str) -> list[str]:
    """The example messages registered with the skill are usable user messages."""
    problems = []
    for example in REGISTRY[name].examples:
        if not isinstance(example, str) or len(example) > MAX_USER_CHARS or not normalize(example):
            problems.append(f"examples: {example!r} is not a user message of 1..{MAX_USER_CHARS} characters")
    return problems


def _collect(name: str, split: str, n: int, seed: int, report: SkillReport) -> list[Sample]:
    """The first ``n`` samples of the skill's stream; failures become problems of the report."""
    samples: list[Sample] = []
    try:
        for sample in itertools.islice(stream(name, split, seed), n):
            if not isinstance(sample, Sample):
                raise TypeError(f"the generator returned {type(sample).__name__}, not a Sample")
            samples.append(sample)
        replay = list(itertools.islice(stream(name, split, seed), min(n, DETERMINISM_SAMPLES)))
        if replay != samples[: len(replay)]:
            report.problems.append(f"determinism: {split} samples differ between two runs with the same seed")
    except Exception as error:  # a crashing generator is a finding, not a reason to stop checking
        report.problems.append(f"generate: {split} sample #{len(samples)} failed with {type(error).__name__}: {error}")
    return samples


def check_skill(name: str, n: int = 300, seed: int = 0, tokenizer: Tokenizer | None = None) -> SkillReport:
    """Generate ``n`` train and ``n`` eval samples of one skill and check all of them."""
    tokenizer = tokenizer or Tokenizer()
    report = SkillReport(name, REGISTRY[name].weight)
    report.problems += check_examples(name)
    sound: dict[str, list[Sample]] = {}  # samples whose fields have the right types
    for split in SPLITS:
        sound[split] = []
        for index, sample in enumerate(_collect(name, split, n, seed, report)):
            where = f"[{split} #{index}: {sample.user!r}]"
            if sample.skill != name:
                report.problems.append(f"skill: the sample is labelled {sample.skill!r} {where}")
            report.samples += 1
            problems = check_shape(sample)
            if not problems:
                problems, tokens, generated = _examine(sample, tokenizer)
                report.tokens += tokens
                report.max_tokens = max(report.max_tokens, tokens)
                report.supervised += generated
                report.texts.add(sample.user)
                report.calc_flags.add(sample.calc)
                report.mem_flags.add(bool(sample.mem))
                sound[split].append(sample)
            report.problems += [f"{problem} {where}" for problem in problems]
    report.canned = is_canned(name, len(report.texts), report.samples)
    # The split rule needs complete, well-formed streams; whatever broke them is already reported.
    if not report.canned and len(sound["train"]) == len(sound["eval"]) == n:
        report.problems += check_split(sound["train"], sound["eval"])
        report.problems += check_split_effect(name, seed)
    report.problems += check_consistency(sound["train"] + sound["eval"])
    return report


# ----------------------------------------------------------------------------
# All skills
# ----------------------------------------------------------------------------


def check_conflicts(reports: Iterable[SkillReport]) -> list[str]:
    """User texts produced by two different skills, one problem per (skill pair, text)."""
    producers: dict[str, list[SkillReport]] = defaultdict(list)
    for report in reports:
        for text in report.texts:
            producers[text].append(report)
    problems = []
    for text in sorted(producers):
        for first, second in itertools.combinations(sorted(producers[text], key=lambda report: report.name), 2):
            # Two skills may share a text if their inputs still differ: one only ever runs with the
            # calculator on and the other with it off (calc.* and mental.*), or one only with an
            # empty notebook and the other only with a filled one (mem.recall_empty and mem.recall.*).
            if first.calc_flags & second.calc_flags and first.mem_flags & second.mem_flags:
                problems.append(f"conflict: {first.name} and {second.name} both produce the user text {text!r}")
    return problems


def check_all(n: int = 300, prefix: str = "", seed: int = 0) -> tuple[list[SkillReport], list[str]]:
    """Check every registered skill whose name starts with ``prefix``.

    Returns the per-skill reports (each with its own problems) and the conflicts between skills.
    """
    tokenizer = Tokenizer()
    reports = [check_skill(name, n, seed, tokenizer) for name in skill_names(prefix)]
    return reports, check_conflicts(reports)


def format_table(reports: Sequence[SkillReport]) -> str:
    """One row per skill: weight, share of the mix, token statistics, distinct user texts."""
    total_weight = sum(report.weight for report in reports) or 1.0

    def row(name: str, weight: float, tokens: float, max_tokens: int, supervised: float, texts: int, split: str, problems: int):
        share = f"{weight / total_weight:.1%}"
        return (name, f"{weight:.2f}", share, f"{tokens:.1f}", str(max_tokens), f"{supervised:.1f}", str(texts), split, str(problems))

    rows = [("skill", "weight", "share", "mean tok", "max tok", "mean sup", "texts", "split", "problems")]
    for report in reports:
        rows.append(
            row(
                report.name,
                report.weight,
                report.mean_tokens,
                report.max_tokens,
                report.mean_supervised,
                len(report.texts),
                "canned" if report.canned else "checked",
                len(report.problems),
            )
        )
    rows.append(
        row(
            "all (weighted mean)",
            total_weight,
            sum(report.weight * report.mean_tokens for report in reports) / total_weight,
            max((report.max_tokens for report in reports), default=0),
            sum(report.weight * report.mean_supervised for report in reports) / total_weight,
            sum(len(report.texts) for report in reports),
            "",
            sum(len(report.problems) for report in reports),
        )
    )
    widths = [max(len(cells[column]) for cells in rows) for column in range(len(rows[0]))]
    return "\n".join(
        "  ".join(cell.ljust(width) if column == 0 else cell.rjust(width) for column, (cell, width) in enumerate(zip(cells, widths)))
        for cells in rows
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mote.curriculum.check", description="Verify the curriculum against the rules of SPEC 10.1."
    )
    parser.add_argument("--n", type=int, default=300, help="train samples and eval samples per skill (default 300)")
    parser.add_argument("--skill", default="", metavar="PREFIX", help="only skills whose name starts with PREFIX")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", type=int, default=10, metavar="K", help="problems printed per skill (default 10)")
    args = parser.parse_args(argv)

    reports, conflicts = check_all(args.n, args.skill, args.seed)
    if not reports:
        print(f"no registered skill starts with {args.skill!r}", file=sys.stderr)
        return 1
    print(format_table(reports))
    failed = [report for report in reports if report.problems]
    for report in failed:
        print(f"\n{report.name}: {len(report.problems)} problems")
        for problem in report.problems[: args.show]:
            print(f"  {problem}")
        if len(report.problems) > args.show:
            print(f"  ... and {len(report.problems) - args.show} more (--show {len(report.problems)} prints all)")
    if conflicts:
        print(f"\n{len(conflicts)} conflicts between skills")
        for conflict in conflicts:
            print(f"  {conflict}")
    if failed or conflicts:
        print(f"\nFAILED: {len(failed)} of {len(reports)} skills have problems, {len(conflicts)} conflicts between skills")
        return 1
    print(f"\nOK: {len(reports)} skills, {sum(report.samples for report in reports)} samples, no problems")
    return 0


if __name__ == "__main__":
    sys.exit(main())
