"""More maths (math.*): two-step stories, averages, shapes, missing numbers, square roots and maths words.

The sums go through the calculator; with it off Mote says that they are too hard to do in its head.
Weights are roughly percentages of all training samples.
"""

from __future__ import annotations

import random

from .. import tools
from .core import Sample, Work, background_calc, background_mem, decorate, draw, skill
from .kit import TOO_HARD, fact_table, parse_facts, say
from .pools import NAMES, OBJECTS

fact_table("math.word", parse_facts("""
what is a prime number => A prime number can only be divided evenly by 1 and itself, like 7.
what is an even number => An even number can be split into two equal parts, like 8.
what is an odd number => An odd number has 1 left over when you split it in two, like 7.
what is a fraction => A fraction is a part of a whole, like 1/2.
what is a percent ; what is a percentage ; what does percent mean => Percent means out of 100, so 50% is half.
what is an average ; what is the mean ; how do i find an average => Add the numbers up and divide by how many there are.
what is addition => Addition is putting numbers together, like 2+3 = 5.
what is subtraction => Subtraction is taking one number away from another, like 5-3 = 2.
what is multiplication => Multiplication is adding equal groups, like 3*4 = 12.
what is division => Division is splitting into equal groups, like 12/3 = 4.
what is a square root => The square root of a number times itself gives that number. The square root of 9 is 3.
what is pi => Pi is about 3.14159. It is the distance around a circle divided by the distance across.
what is an angle => An angle is how far one line turns from another.
what is a right angle => A right angle is a square corner of 90 degrees.
what is area ; how do i find the area of a rectangle => Area is the space inside a shape. For a rectangle it is length times width.
what is perimeter ; how do i find the perimeter => Perimeter is the distance around a shape. Add up all the sides.
what is the radius of a circle ; what is a radius => The radius is the distance from the middle of a circle to its edge.
what is the diameter of a circle ; what is a diameter => The diameter is the distance across a circle through the middle.
what is a decimal => A decimal is a number with a point in it, like 2.5.
what is algebra => Algebra uses letters for numbers you don't know yet.
what is geometry => Geometry is the maths of shapes, lines and angles.
what is a negative number => A negative number is less than zero, like -3.
what is infinity => Infinity means going on forever. It is not a number you can count to.
how many sides does a triangle have => A triangle has 3 sides.
how many sides does a square have => A square has 4 equal sides.
how many sides does a pentagon have => A pentagon has 5 sides.
how many sides does a hexagon have => A hexagon has 6 sides.
how many sides does an octagon have => An octagon has 8 sides.
how many degrees are in a circle => There are 360 degrees in a circle.
how many centimeters are in a meter => There are 100 centimeters in a meter.
how many meters are in a kilometer => There are 1000 meters in a kilometer.
how many grams are in a kilogram => There are 1000 grams in a kilogram.
how many inches are in a foot => There are 12 inches in a foot.
"""), weight=2.5, examples=("What is a prime number?",))

fact_table("math.root", [([f"square root of {n * n}", f"what is the square root of {n * n}", f"sqrt {n * n}"],
                          f"The square root of {n * n} is {n}.") for n in range(1, 31)],
           weight=1.0, examples=("Square root of 144",))


def _solved(rng, split, name, user, why, slip, expression, answer, kind="question"):
    """A question that takes one calculation, after writing down which one."""
    calc, mem = background_calc(rng), background_mem(rng, split)
    if not calc:
        return Sample(name, decorate(rng, user, kind), say(TOO_HARD), mem, False)
    result = tools.calc(expression)
    think = f"{why} is {expression}"
    segments = [("think", think), ("call", f"calc:{expression}"), ("result", result), ("text", answer.format(r=result))]
    return Sample(name, decorate(rng, user, kind), segments, mem, True, work=Work(think, f"{why} is {slip}"))


_STORIES = [  # (story, rationale, expression, a wrong expression, answer)
    ("{n} has {a} {o}, gets {b} more and gives away {c}. how many now", "{a} and {b} more take away {c}", "{a}+{b}-{c}", "{a}+{b}+{c}", "That leaves {{r}}."),
    ("{n} had {a} {o}, lost {c} and then found {b}. how many now", "{a} take away {c} and {b} more", "{a}-{c}+{b}", "{a}-{c}-{b}", "That makes {{r}}."),
    ("{n} has {b} bags of {c} {o} and {a} more. how many {o}", "{b} groups of {c} and {a} more", "{b}*{c}+{a}", "{b}+{c}+{a}", "That is {{r}} in total."),
    ("{n} buys {b} packs of {c} {o} and uses {d}. how many are left", "{b} groups of {c} take away {d}", "{b}*{c}-{d}", "{b}*{c}+{d}", "That leaves {{r}}."),
    ("one of the {o} costs {b} dollars. how much do {c} cost", "{c} groups of {b}", "{c}*{b}", "{c}+{b}", "That is {{r}} dollars."),
    ("{n} has {a} dollars and spends {c}. how much is left", "{a} take away {c}", "{a}-{c}", "{a}+{c}", "That leaves {{r}} dollars."),
    ("{n} reads {b} pages a day. how many pages in {c} days", "{c} groups of {b}", "{c}*{b}", "{c}+{b}", "That is {{r}} pages."),
    ("{n} drives {b} miles an hour for {c} hours. how far is that", "{c} groups of {b}", "{c}*{b}", "{b}-{c}", "That is {{r}} miles."),
]


def _story(r: random.Random) -> tuple[str, ...]:
    c, b = r.randint(2, 12), r.randint(2, 60)
    v = {"n": r.choice(NAMES), "o": r.choice(OBJECTS), "a": r.randint(13, 200), "b": b, "c": c, "d": r.randint(1, b * c - 1)}
    return tuple(part.format(**v) for part in r.choice(_STORIES))


@skill("math.story", weight=4.0, examples=("Mia has 12 pens, gets 5 more and gives away 3. How many now?",))
def _two_steps(rng, split):
    text, why, expression, slip, answer = draw(rng, split, _story, key=lambda s: s[2])
    return _solved(rng, split, "math.story", text, why, slip, expression, answer)


@skill("math.average", weight=1.5, examples=("What is the average of 4, 8 and 12?",))
def _average(rng, split):
    v = draw(rng, split, lambda r: [r.randint(0, 100) for _ in range(r.randint(2, 4))])
    listed = ", ".join(map(str, v[:-1])) + f" and {v[-1]}"
    total = "+".join(map(str, v))
    return _solved(rng, split, "math.average", rng.choice(["what is the average of {}", "average of {}", "find the average of {}"]).format(listed),
                   f"add {len(v)} numbers and divide by {len(v)}", total, f"({total})/{len(v)}", "The average is {r}.")


@skill("math.shape", weight=2.0, examples=("Area of a 4 by 6 rectangle",))
def _shape(rng, split):
    a, b = draw(rng, split, lambda r: (r.randint(1, 60), r.randint(1, 60)), key=lambda p: str(p[0]))
    kind = rng.randrange(5)
    if kind == 0:
        user, why, e, slip, say_ = f"what is the area of a {a} by {b} rectangle", "area of a rectangle", f"{a}*{b}", f"2*({a}+{b})", "The area is {r}."
    elif kind == 1:
        user, why, e, slip, say_ = f"what is the perimeter of a {a} by {b} rectangle", "around a rectangle", f"2*({a}+{b})", f"{a}*{b}", "The perimeter is {r}."
    elif kind == 2:
        user, why, e, slip, say_ = f"what is the area of a square with sides of {a}", "area of a square", f"{a}*{a}", f"4*{a}", "The area is {r}."
    elif kind == 3:
        user, why, e, slip, say_ = f"what is the perimeter of a square with sides of {a}", "around a square", f"4*{a}", f"{a}*{a}", "The perimeter is {r}."
    else:
        user, why, e, slip, say_ = f"what is the area of a triangle with base {a} and height {b}", "area of a triangle", f"{a}*{b}/2", f"{a}*{b}", "The area is {r}."
    if rng.random() < 0.4:
        user = user.removeprefix("what is the ")
    return _solved(rng, split, "math.shape", user, why, slip, e, say_)


@skill("math.missing", weight=1.5, examples=("What plus 5 is 12?",))
def _missing(rng, split):
    a, b = draw(rng, split, lambda r: (r.randint(1, 200), r.randint(1, 200)))
    m = rng.randint(2, 12)
    kind = rng.randrange(3)
    if kind == 0:
        user, e, slip = rng.choice([f"what plus {a} is {a + b}", f"what number plus {a} makes {a + b}", f"x + {a} = {a + b}. what is x"]), f"{a + b}-{a}", f"{a + b}+{a}"
    elif kind == 1:
        user, e, slip = rng.choice([f"what minus {a} is {b}", f"what number minus {a} makes {b}", f"x - {a} = {b}. what is x"]), f"{b}+{a}", f"{b}-{a}"
    else:
        user, e, slip = rng.choice([f"what times {m} is {a * m}", f"what number times {m} makes {a * m}", f"x * {m} = {a * m}. what is x"]), f"{a * m}/{m}", f"{a * m}*{m}"
    return _solved(rng, split, "math.missing", user, "going back", slip, e, "It is {r}.")


@skill("math.prime", weight=1.0, examples=("Is 17 prime?",), canned=True)
def _prime(rng, split):
    n = rng.randint(2, 150)
    factor = next((d for d in range(2, n) if n % d == 0), None)
    answer = f"Yes, {n} is prime." if factor is None else f"No, {n} is {factor}*{n // factor}, so it is not prime."
    frame = rng.choice(["is {} prime", "is {} a prime number", "is {} a prime"])
    return Sample("math.prime", decorate(rng, frame.format(n), "question"), say(answer), background_mem(rng, split),
                  background_calc(rng))
