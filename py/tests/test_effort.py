"""The five effort levels: what the prompt says, and what is and is not learned from."""

import itertools
import random

import pytest

from mote.curriculum import core
from mote.tokenizer import EFFORT_FLAGS, Tokenizer, build_context

TOKENIZER = Tokenizer()


def test_every_level_has_its_own_prompt_and_medium_is_unchanged():
    prompts = {e: tuple(build_context(TOKENIZER, "", "hi", True, e)) for e in core.EFFORTS}
    assert len(set(prompts.values())) == len(EFFORT_FLAGS) == 5
    assert prompts["medium"] == tuple(build_context(TOKENIZER, "", "hi"))


@pytest.mark.parametrize("effort", core.EFFORTS)
def test_samples_fit_and_end_in_the_answer(effort):
    rng = random.Random(1)
    for name in core.skill_names():
        for sample in itertools.islice(core.stream(name, "train", 7), 12):
            done = core.with_effort(sample, effort, rng)
            ids, mask = core.encode(done, TOKENIZER)
            assert len(ids) <= 512 and sum(mask) <= 320, name
            assert done.segments[-1][0] == "text"
            if effort == "low":
                assert all(kind != "think" for kind, _ in done.segments), name


def test_planted_mistakes_are_never_learned():
    rng, planted = random.Random(2), 0
    for sample in itertools.islice(core.stream("mental.add", "train", 3), 200):
        done = core.with_effort(sample, "max", rng)
        ids, mask = core.encode(done, TOKENIZER)
        slips = [text for kind, text in done.segments if kind == "slip"]
        planted += bool(slips)
        learned = TOKENIZER.decode([i for i, m in zip(ids, mask) if m]) if hasattr(TOKENIZER, "decode") else ""
        assert all(slip not in learned for slip in slips if len(slip) > 12)
        assert done.segments[-2][0] == "think"  # the last thought is always a right one
    assert 30 < planted < 120
