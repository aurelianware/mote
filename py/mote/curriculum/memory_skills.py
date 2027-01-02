"""The notebook (mem.*): learning facts about the user, recalling, forgetting and using them.

Weights are roughly percentages of all training samples.
"""

from __future__ import annotations

import random

from .. import tools
from ..memory import KEYS, LABELS
from .core import (
    Sample, article, background_calc, background_mem, canonical, decorate, draw, encode, pick, rand_value, skill,
)
from .kit import add_trace, canned, say, sub_trace
from .pools import FEELINGS, NAMES, RESERVED, WORDS
from ..tokenizer import Tokenizer

_TOKENIZER = Tokenizer()
_NOT_A_NAME = frozenset(FEELINGS) | frozenset(RESERVED) | frozenset(WORDS)

# ----------------------------------------------------------------------------
# Learning facts
# ----------------------------------------------------------------------------

SET_FRAMES = {
    "name": ["my name is {v}", "my name is {v}", "call me {v}", "i'm {v}", "i am {v}", "my name's {v}",
             "you can call me {v}", "i'm called {v}", "i am called {v}", "people call me {v}", "they call me {v}"],
    "age": ["i am {v}", "i'm {v}", "i'm {v} years old", "i am {v} years old", "my age is {v}"],
    "city": ["i live in {v}", "i'm from {v}", "i am from {v}", "my city is {v}", "i moved to {v}"],
    "job": ["i am {a} {v}", "i'm {a} {v}", "i work as {a} {v}", "my job is {v}"],
    "pet": ["my dog is called {v}", "my cat is called {v}", "my pet's name is {v}", "my pet is called {v}",
            "my dog's name is {v}", "i have a cat called {v}", "i have a dog named {v}", "i've got a dog called {v}",
            "i've got a cat named {v}", "i have a pet named {v}", "we have a dog called {v}"],
    "color": ["my favorite color is {v}", "my favourite colour is {v}", "i love the color {v}"],
    "food": ["my favorite food is {v}", "my favourite food is {v}", "i love eating {v}", "i love {v}", "i like {v}",
             "i really like eating {v}"],
    "hobby": ["my hobby is {v}", "my favorite hobby is {v}", "in my free time i enjoy {v}", "i love {v}", "i like {v}",
              "i really like {v}"],
}


def _invented(r: random.Random) -> str:
    """A pronounceable made-up name, so that names are copied rather than memorised."""
    while True:
        name = "".join(r.choice("bdfghjklmnprstvz") + r.choice("aeiou") for _ in range(r.randint(1, 3)))
        name += r.choice(["", "n", "l", "r", "s"])
        if 3 <= len(name) <= 9 and name not in _NOT_A_NAME:
            return name


def _value(rng: random.Random, key: str, split: str) -> str:
    """A value as the user would type it."""
    roll = rng.random()
    if key == "name" and roll < 0.33:
        if roll < 0.08:
            return f"{pick(rng, NAMES, split)} {pick(rng, NAMES, split)}"[:16].rstrip()
        return draw(rng, split, _invented)
    if key == "city" and roll < 0.2:
        return draw(rng, split, _invented)
    if key == "pet" and roll < 0.3:
        return pick(rng, NAMES, split)
    return rand_value(rng, key, split)


def _set_skill(key: str) -> None:
    @skill(f"mem.set.{key}", weight=0.6, examples=(
        {"name": "My name is Sam", "age": "I'm 34", "city": "I live in Lisbon", "job": "I work as a nurse",
         "pet": "My dog is called Biscuit", "color": "My favorite color is teal",
         "food": "My favorite food is ramen", "hobby": "My hobby is chess"}[key],))
    def generate(rng, split):
        value = _value(rng, key, split)
        frame = rng.choice(SET_FRAMES[key])
        user = decorate(rng, frame.format(v=value, a=article(value)), "statement")
        stored = canonical(key, value)
        reply = f"Nice to meet you, {stored}!" if key == "name" else f"Got it, your {LABELS[key]} is {stored}."
        return Sample(f"mem.set.{key}", user, [("note", f"{key}={stored}"), ("text", reply)],
                      background_mem(rng, split), background_calc(rng))


for _key in KEYS:
    _set_skill(_key)

# ----------------------------------------------------------------------------
# Recalling
# ----------------------------------------------------------------------------

RECALL_FRAMES = {
    "name": ["what is my name", "what's my name", "do you know my name", "who am i", "say my name"],
    "age": ["how old am i", "what is my age", "what's my age", "do you know my age"],
    "city": ["where do i live", "what city do i live in", "what is my city", "where am i from"],
    "job": ["what is my job", "what's my job", "what do i do for work", "do you know my job"],
    "pet": ["what is my pet's name", "what's my pet called", "what is my pet called", "what's my dog's name"],
    "color": ["what is my favorite color", "what's my favourite colour", "which color do i like best"],
    "food": ["what is my favorite food", "what food do i like best", "what do i like to eat", "what's my favorite food"],
    "hobby": ["what is my hobby", "what's my hobby", "what do i like doing", "what hobby do i have"],
}


for _k in KEYS:  # asking is not forgetting: "do you remember my name" must never delete it
    RECALL_FRAMES[_k] += [f"do you remember my {LABELS[_k]}", f"do you know my {LABELS[_k]}", f"can you remember my {LABELS[_k]}"]
RECALL_FRAMES["pet"] += ["what did i say my dog was called", "what did i say my pet was called", "what is my dog called", "what is my cat called"]


def _others(rng: random.Random, split: str, without: str) -> list[tuple[str, str]]:
    return [entry for entry in background_mem(rng, split) if entry[0] != without]


def _with_entry(rng: random.Random, split: str, key: str, value: str) -> list[tuple[str, str]]:
    mem = _others(rng, split, key)
    mem.insert(rng.randint(0, len(mem)), (key, value))
    return mem


def _recall_skill(key: str) -> None:
    @skill(f"mem.recall.{key}", weight=0.5, examples=(
        {"name": "What's my name?", "age": "How old am I?", "city": "Where do I live?", "job": "What is my job?",
         "pet": "What's my pet called?", "color": "What is my favorite color?",
         "food": "What is my favorite food?", "hobby": "What is my hobby?"}[key],))
    def generate(rng, split):
        user = decorate(rng, rng.choice(RECALL_FRAMES[key]), "question")
        if rng.random() < 0.65:
            value = canonical(key, _value(rng, key, split))
            mem = _with_entry(rng, split, key, value)
            reply = f"Your {LABELS[key]} is {value}."
        else:
            mem = []
            while not mem:  # the empty notebook has a skill of its own, below
                mem = _others(rng, split, key)
            reply = f"I don't know your {LABELS[key]} yet."
        return Sample(f"mem.recall.{key}", user, say(reply), mem, background_calc(rng))


for _key in KEYS:
    _recall_skill(_key)


def _empty_notebook(name: str, cases: list[tuple[str, str]], weight: float, examples: tuple[str, ...]) -> None:
    """(question, answer) pairs asked while the notebook is empty, as on a first visit."""

    @skill(name, weight=weight, examples=examples, canned=True)
    def generate(rng, split):
        question, answer = rng.choice(cases)
        return Sample(name, decorate(rng, question, "question"), say(answer), [], background_calc(rng))


_empty_notebook(
    "mem.recall_empty",
    [(frame, f"I don't know your {LABELS[key]} yet.") for key in KEYS for frame in RECALL_FRAMES[key]],
    0.6, (),
)

LIST_FRAMES = ["what do you know about me", "what do you remember", "what do you remember about me",
               "show my notebook", "what's in your notebook", "tell me what you know about me",
               "do you remember me", "do you know me", "remember me", "do you still remember me", "do you know who i am"]


@skill("mem.list", weight=1.0, examples=("What do you know about me?",))
def _list(rng, split):
    user = decorate(rng, rng.choice(LIST_FRAMES), "question")
    while True:
        mem = [(key, canonical(key, _value(rng, key, split)))
               for key in rng.sample(KEYS, rng.randint(1, len(KEYS)))]
        facts = ", ".join(f"{LABELS[key]} is {value}" for key, value in mem)
        sample = Sample("mem.list", user, say(f"I remember: {facts}."), mem, background_calc(rng))
        if len(encode(sample, _TOKENIZER)[0]) <= 400:  # SPEC 10.1: the length limit
            return sample


_empty_notebook("mem.list_empty",
                [(frame, "My notebook is empty. Tell me about yourself!") for frame in LIST_FRAMES], 0.3, ())

# ----------------------------------------------------------------------------
# Forgetting
# ----------------------------------------------------------------------------


# Other ways of naming what to forget.
_FORGET_ALSO = {
    "name": ["what my name is", "what i'm called"], "age": ["how old i am"],
    "city": ["where i live", "where i am from", "where i'm from"], "job": ["what i do for work", "what my job is"],
    "pet": ["about my pet"], "color": ["what color i like"], "food": ["what i like to eat"],
    "hobby": ["what i do for fun"],
}


@skill("mem.forget", weight=0.8, examples=("Forget my name",), canned=True)
def _forget(rng, split):
    key = rng.choice(KEYS)
    frame = rng.choice(["forget my {}", "forget my {}", "delete my {}", "remove my {}"])
    user = frame.format(LABELS[key]) if rng.random() < 0.6 else f"forget {rng.choice(_FORGET_ALSO[key])}"
    return Sample("mem.forget", decorate(rng, user, "command"),
                  [("note", f"{key}="), ("text", f"OK, I forgot your {LABELS[key]}.")],
                  background_mem(rng, split), background_calc(rng))


canned(
    "mem.clear",
    ["forget everything", "clear your memory", "erase your notebook", "forget everything about me",
     "reset your memory", "wipe your memory", "clear your notebook"],
    [[("note", "*="), ("text", "Done. My notebook is empty now.")]],
    weight=0.3, kind="command", examples=("Forget everything",),
)

# ----------------------------------------------------------------------------
# Using a remembered fact: arithmetic on the age
# ----------------------------------------------------------------------------

AGE_FRAMES = {+1: "how old will i be in {}", -1: "how old was i {} ago"}


def _years(n: int) -> str:
    return "1 year" if n == 1 else f"{n} years"


def age_segments(age: int, n: int, direction: int, calculator: bool) -> list[tuple[str, str]]:
    result = age + direction * n
    sentence = (f"In {_years(n)} you will be {result}." if direction > 0
                else f"{_years(n)} ago you were {result}.")
    if calculator:
        expression = f"{age}{'+' if direction > 0 else '-'}{n}"
        return [("call", f"calc:{expression}"), ("result", tools.calc(expression)), ("text", sentence)]
    trace = add_trace(age, n) if direction > 0 else sub_trace(age, n)
    return [("think", trace), ("text", sentence)]


def _age_case(r: random.Random) -> tuple[int, int, int]:
    age = r.randint(1, 120)
    direction = r.choice([1, -1])
    return age, r.randint(1, 60 if direction > 0 else min(age, 60)), direction


@skill("mem.age_math", weight=1.0, examples=("How old will I be in 10 years?",))
def _age_math(rng, split):
    age, n, direction = draw(rng, split, _age_case)
    user = decorate(rng, AGE_FRAMES[direction].format(_years(n)), "question")
    if rng.random() < 0.85:
        calculator = rng.random() < 0.7
        return Sample("mem.age_math", user, age_segments(age, n, direction, calculator),
                      _with_entry(rng, split, "age", str(age)), calculator)
    mem = []
    while not mem:
        mem = _others(rng, split, "age")
    return Sample("mem.age_math", user, say("I don't know your age yet."), mem, background_calc(rng))


_empty_notebook(
    "mem.age_empty",
    [(AGE_FRAMES[direction].format(_years(n)), "I don't know your age yet.")
     for direction in AGE_FRAMES for n in (1, 2, 3, 5, 7, 10, 15, 20, 30, 50)],
    0.2, (),
)

# ----------------------------------------------------------------------------
# Things the notebook cannot hold
# ----------------------------------------------------------------------------

_THINGS = ["phone number", "address", "password", "birthday", "shoe size", "height", "car", "zip code", "blood type",
           "email", "salary", "pin"]
_FAVORITES = ["movie", "song", "book", "sport", "team", "number", "animal", "season", "band", "game", "flower",
              "drink"]
_RELATIVES = ["sister", "brother", "mother", "father", "friend", "partner", "boss", "teacher", "grandma", "uncle",
              "neighbor", "cousin"]
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december"]


def _unsupported_text(r: random.Random) -> str:
    word = r.choice(WORDS)
    name = r.choice(NAMES)
    return r.choice([
        lambda: f"remember that my {r.choice(_THINGS)} is {r.randint(10, 999999)}",
        lambda: f"remember my {r.choice(_THINGS)} is {word}",
        lambda: f"my {r.choice(_THINGS)} is {r.randint(10, 999999)}",
        lambda: f"my favorite {r.choice(_FAVORITES)} is {word}",
        lambda: f"remember that my favorite {r.choice(_FAVORITES)} is {word}",
        lambda: f"my {r.choice(_RELATIVES)} is called {name}",
        lambda: f"my {r.choice(_RELATIVES)}'s name is {name}",
        lambda: f"remember my birthday is {r.choice(_MONTHS)} {r.randint(1, 28)}",
        lambda: f"what is my {r.choice(_THINGS)}",
        lambda: f"what's my favorite {r.choice(_FAVORITES)}",
        lambda: f"what is my {r.choice(_RELATIVES)}'s name",
        lambda: f"remember to {word} the {r.choice(WORDS)}",
    ])()


@skill("mem.unsupported", weight=0.8, examples=("My favorite movie is Alien",))
def _unsupported(rng, split):
    text = draw(rng, split, _unsupported_text)
    return Sample("mem.unsupported", decorate(rng, text, "statement"),
                  say("I can only remember your name, age, city, job, pet, favorite color, favorite food and hobby."),
                  background_mem(rng, split), background_calc(rng))
