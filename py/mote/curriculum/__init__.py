"""Mote's synthetic curriculum (SPEC section 10).

``core`` defines samples, the skill registry and the helpers every skill uses; the
family modules register the skills themselves:

==================  =====================================
module              skill families
==================  =====================================
``talk``            chat, self, help, fallback
``knowledge``       facts, fun
``topics``          history, space, country
``meaning``         meaning
``sentences``       sent
``arith``           calc, mental, word, tool
``symbols``         str, num
``maths``           math
``coding``          code
``memory_skills``   mem
==================  =====================================

Importing this package imports ``core`` and then every family module that exists.
The environment variable ``MOTE_FAMILIES`` (comma-separated module names, e.g.
``MOTE_FAMILIES=symbols,arith``; empty for none) restricts which family modules are
imported. A family author sets it so that a sibling's half-written file cannot break
their runs.
"""

from __future__ import annotations

import importlib
import os

from . import core
from .core import (
    CANNED,
    REGISTRY,
    Sample,
    SkillInfo,
    background_calc,
    background_mem,
    decorate,
    encode,
    generate,
    is_heldout,
    skill,
    skill_names,
    stream,
)

__all__ = [
    "CANNED",
    "FAMILY_MODULES",
    "REGISTRY",
    "Sample",
    "SkillInfo",
    "background_calc",
    "background_mem",
    "core",
    "decorate",
    "encode",
    "generate",
    "is_heldout",
    "load_families",
    "skill",
    "skill_names",
    "stream",
]

FAMILY_MODULES = ("talk", "knowledge", "topics", "meaning", "sentences", "arith", "maths", "symbols", "coding", "memory_skills")


def _selected_families() -> tuple[str, ...]:
    """The family modules to import: all of them, or the ones named by ``MOTE_FAMILIES``."""
    wanted = os.environ.get("MOTE_FAMILIES")
    if wanted is None:
        return FAMILY_MODULES
    names = {name.strip() for name in wanted.split(",")} - {""}
    unknown = sorted(names - set(FAMILY_MODULES))
    if unknown:
        raise ValueError(
            f"MOTE_FAMILIES names unknown family modules: {', '.join(unknown)} "
            f"(known: {', '.join(FAMILY_MODULES)})"
        )
    return tuple(name for name in FAMILY_MODULES if name in names)  # always in canonical order


def load_families(names: tuple[str, ...] | None = None) -> list[str]:
    """Import family modules (default: the selection above) and return those that exist.

    A family module that does not exist yet is skipped: families are written in
    parallel. Every other failure surfaces, including an import error *inside* a
    family. When a family fails halfway, the skills it had already registered are
    removed again, so that a later import attempt reports the same original error
    rather than "already registered".
    """
    loaded = []
    for name in _selected_families() if names is None else names:
        qualified = f"{__name__}.{name}"
        registered_before = set(REGISTRY)
        try:
            importlib.import_module(qualified)
        except BaseException as error:
            for skill_name in set(REGISTRY) - registered_before:
                del REGISTRY[skill_name]
                CANNED.discard(skill_name)
            if isinstance(error, ModuleNotFoundError) and error.name == qualified:
                continue  # the family module itself is missing: fine
            raise
        loaded.append(name)
    return loaded


LOADED_FAMILIES = tuple(load_families())
