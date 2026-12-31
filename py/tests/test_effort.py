"""Low effort, the one level the model itself is taught: a different prompt and no scratchpad."""

import itertools
import re

from mote.curriculum import core
from mote.tokenizer import Tokenizer, build_context

TOKENIZER = Tokenizer()


def test_low_has_its_own_prompt_and_medium_is_the_plain_one():
    plain = build_context(TOKENIZER, "", "hi")
    assert build_context(TOKENIZER, "", "hi", True, "medium") == plain != build_context(TOKENIZER, "", "hi", True, "low")


def test_low_never_thinks_and_everything_fits():
    for name in core.skill_names():
        for sample in itertools.islice(core.stream(name, "train", 7), 12):
            for effort in core.EFFORTS:
                done = core.with_effort(sample, effort)
                ids, mask = core.encode(done, TOKENIZER)
                assert len(ids) <= 512 and sum(mask) <= 320, name
                assert done.segments[-1] == sample.segments[-1]
                assert effort == "medium" or all(kind != "think" for kind, _ in done.segments), name


def test_long_multiplication_is_worked_out_in_true_steps():
    seen = 0
    for sample in itertools.islice(core.stream("mental.times", "train", 3), 200):
        for a, op, b, result in re.findall(r"(\d+)([*+])(\d+)=(\d+)", sample.segments[0][1]):
            assert int(result) == (int(a) * int(b) if op == "*" else int(a) + int(b))
            seen += 1
    assert seen > 200
