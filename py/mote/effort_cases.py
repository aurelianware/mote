"""Questions for tools/effort.mjs: held-out questions with the right visible answer at each effort level.

    python -m mote.effort_cases --per-skill 8 > cases.json
"""

import argparse
import itertools
import json
import random

from .curriculum import core

SEED = 77  # its own stream, not the one the exam or the trainer uses


def visible(segments) -> str:
    return "".join(text for kind, text in segments if kind == "text")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--per-skill", type=int, default=8)
    args = parser.parse_args()
    cases = []
    for name in core.skill_names():
        if core.REGISTRY[name].family in ("chat", "self", "tool", "fun", "help"):
            continue  # nothing to think through, or the answer is a matter of chance
        for sample in itertools.islice(core.stream(name, "eval", SEED), args.per_skill):
            answers = {}
            for effort in core.EFFORTS:
                done = core.with_effort(sample, effort, random.Random(0))
                answers[effort] = [visible(s) for s in (done.accept or [done.segments])]
            cases.append({"skill": name, "mem": sample.mem, "calc": sample.calc, "user": sample.user, "answers": answers})
    print(json.dumps(cases))


if __name__ == "__main__":
    main()
