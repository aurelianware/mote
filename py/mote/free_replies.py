"""Replies that Mote may choose between freely, for the "am I sure?" check in web/runtime/doubt.js.

When several replies are equally good ("Hi there!", "Hello!"), a low probability is a free choice and
not a doubt. This writes them down as regular expressions:

    python -m mote.free_replies        # rewrites web/runtime/free-replies.js
"""

import itertools
import json
import re
from pathlib import Path

from .curriculum import core
from .curriculum.sentences import _MAKE

TARGET = Path(__file__).parents[2] / "web" / "runtime" / "free-replies.js"
_NAME = "[A-Z][A-Za-z '-]*"


def patterns() -> list[str]:
    replies = set()
    for name in core.skill_names():
        if core.REGISTRY[name].family not in ("chat", "fun", "fallback"):
            continue
        for sample in itertools.islice(core.stream(name, "train", 5), 600):
            if not sample.accept or len(sample.accept) < 2:
                continue
            known = core.title_case(dict(sample.mem).get("name", ""))
            for segments in sample.accept:
                text = re.escape("".join(t for kind, t in segments if kind == "text")).replace(r"\ ", " ")
                replies.add(text.replace(re.escape(known).replace(r"\ ", " "), _NAME) if known else text)
    made = {re.escape(s).replace(r"\ ", " ").replace(r"\{a\}", "an? [a-z ]+").replace(r"\{w\}", "[a-z ]+") for s in _MAKE}
    return sorted(replies) + sorted(made) + ["Once an? .*"]


def source() -> str:
    lines = "".join(f"  {json.dumps(p)},\n" for p in patterns())
    return f"// Written by `python -m mote.free_replies`; do not edit.\nexport const FREE_REPLIES = [\n{lines}];\n"


if __name__ == "__main__":
    TARGET.write_text(source())
