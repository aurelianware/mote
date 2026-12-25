"""Print samples of the curriculum, to see what a skill really generates.

    python -m mote.curriculum.inspect [--skill PREFIX] [--n 5] [--split train|eval] [--seed 0]

For every registered skill whose name starts with PREFIX (all skills by default) this
prints the first N samples of ``core.stream(skill, split, seed)``. A sample takes three
lines, the skill, the prompt and the raw output, and is followed by a blank line::

    calc.symbolic
    <bos><mem>name=Mark</mem><user>what is 2+2<mote>
    <call>calc:2+2</call><result>4</result>2+2 = 4.<eot>

A newline inside an output is shown as ``\\n`` so that every sample stays on three lines.
Set ``MOTE_FAMILIES`` to load only some of the family modules (see ``mote.curriculum``).

Always run this with ``-m`` from outside this directory: the file shares its name with a
standard-library module.
"""

from __future__ import annotations

import argparse
import itertools
import sys

from .core import SPLITS, Sample, skill_names, stream


def format_sample(sample: Sample) -> str:
    """The three lines shown for one sample."""
    lines = (sample.skill, sample.prompt(), sample.raw())
    return "\n".join(line.replace("\n", "\\n") for line in lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mote.curriculum.inspect", description="Print samples of the curriculum."
    )
    parser.add_argument("--skill", default="", metavar="PREFIX", help="only skills whose name starts with PREFIX")
    parser.add_argument("--n", type=int, default=5, help="samples per skill (default 5)")
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    names = skill_names(args.skill)
    if not names:
        print(f"no registered skill starts with {args.skill!r}", file=sys.stderr)
        return 1
    for name in names:
        for sample in itertools.islice(stream(name, args.split, args.seed), args.n):
            print(format_sample(sample), end="\n\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
