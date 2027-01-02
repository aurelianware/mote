"""Coding (code.*): what the words mean, what a line of code shows, and drawings for the page's Code tab.

The Code tab runs JavaScript once per frame with a canvas: ``ctx`` draws, ``t`` is the time in seconds and
``W`` and ``H`` are the canvas size. Weights are roughly percentages of all training samples.
"""

from __future__ import annotations

import random

from .. import tools
from .core import Sample, background_calc, background_mem, decorate, draw, pick, skill
from .kit import fact_table, parse_facts, say
from .pools import RESERVED, WORDS

WORDS_OF_CODE = {
    "a variable": "A variable is a name for a value your code keeps, like let score = 5.",
    "a function": "A function is a named set of steps you can run whenever you like.",
    "a loop": "A loop runs the same steps again and again.",
    "a for loop": "A for loop repeats steps a set number of times.",
    "a while loop": "A while loop repeats steps as long as something is true.",
    "an if statement": "An if statement runs steps only when something is true.",
    "a string": "A string is text in quotes, like 'hello'.",
    "an array": "An array is a list of values, like [1, 2, 3].",
    "a boolean": "A boolean is a value that is either true or false.",
    "an integer": "An integer is a whole number, like 7.",
    "a bug": "A bug is a mistake in code that makes it do the wrong thing.",
    "debugging": "Debugging is finding and fixing mistakes in code.",
    "a comment in code": "A comment is a note in code that the computer skips. In JavaScript it starts with //.",
    "an algorithm": "An algorithm is a list of steps for solving a problem.",
    "coding": "Coding is writing instructions for a computer.",
    "a program": "A program is a set of instructions a computer follows.",
    "a programming language": "A programming language is a language for writing instructions for computers.",
    "javascript": "JavaScript is the programming language of web pages. My Code tab uses it.",
    "python": "Python is a programming language that is easy to read.",
    "html": "HTML is the language that says what is on a web page.",
    "css": "CSS is the language that says how a web page looks.",
    "a syntax error": "A syntax error means the code is written in a way the computer can't read.",
    "an object in code": "An object is a set of named values kept together, like {name: 'Sam'}.",
    "a parameter in code": "A parameter is a value you hand to a function.",
    "a return value": "A return value is what a function gives back.",
    "a canvas in code": "A canvas is a space on a web page that code can draw on.",
    "a pixel": "A pixel is one tiny dot on a screen.",
    "binary": "Binary is writing numbers with only 0 and 1.",
    "a browser": "A browser is a program that shows web pages.",
    "a website": "A website is a set of pages you open in a browser.",
    "a file": "A file is a named piece of saved data.",
    "a server": "A server is a computer that sends things to other computers.",
}
HOW_TO = parse_facts("""
how do i make a variable ; how do you make a variable ; how do i make a variable in javascript => Write let score = 5; and then use the name score.
how do i write a comment in code ; how do i make a comment in javascript => Start the line with // and write your note.
how do i make a function ; how do you make a function in javascript => Write function sayHi() { } and put your steps between the braces.
how do i use an if statement ; how do i write an if statement => Write if (score > 10) { } and put your steps between the braces.
how do i make a list in javascript ; how do i make an array => Write let pets = ['cat', 'dog']; with a comma between the items.
how do i start coding ; how do i learn coding ; how do i learn to code => Open the Code tab, change a number and press Run. Small changes teach you a lot.
how do i fix my code ; my code doesn't work ; my code is broken ; how do i fix a bug => Read the error message, check your brackets and quotes, and change one thing at a time.
what does = mean in code => One = puts a value into a variable.
what does === mean ; what does === mean in code => In JavaScript === checks if two values are the same.
what does ! mean in code => In code ! means not. It turns true into false.
what does && mean ; what does && mean in code => In code && means and. Both sides must be true.
what does || mean ; what does || mean in code => In code || means or. One side being true is enough.
what does % mean in code => In code % gives what is left over after dividing.
what does * mean in code => In code * means times.
what does i++ mean ; what does i++ do => It adds 1 to i.
can you code ; do you know how to code ; can you write code ; can you help me code => A little! Try "code for a red circle" and paste it in the Code tab.
what is ctx ; what does ctx mean => In the Code tab ctx is the pen that draws on the canvas.
what is t in the code tab ; what does t mean in the code tab => In the Code tab t is the time in seconds.
what is w in the code tab ; what is h in the code tab => In the Code tab W is the width of the canvas and H is the height.
""")

def bare(term: str) -> str:
    """``"a loop"`` -> ``"loop"``."""
    return term.removeprefix("a ").removeprefix("an ")


fact_table("code.word",
           [([f"what is {w}", f"what's {w}", f"explain {w}"] + [f.format(bare(w)) for f in (
               "what does {} mean in coding", "what does {} mean", "define {}", "what does a {} do") if "in code" not in w], a)
            for w, a in WORDS_OF_CODE.items()], weight=3.5, examples=("What is a variable?", "What is a loop?"))
fact_table("code.howto", HOW_TO, weight=2.5, examples=("How do I make a variable?",))

# ----------------------------------------------------------------------------
# code.draw: something to paste in the Code tab
# ----------------------------------------------------------------------------

_COLORS = "red blue green yellow purple pink black orange brown gray gold teal".split()
_BACKGROUND = "ctx.clearRect(0, 0, W, H);"
_SHAPES = {  # drawn around the point (x, y) with size s
    "circle": "ctx.beginPath();\nctx.arc(x, y, s, 0, 7);\nctx.fill();",
    "square": "ctx.fillRect(x - s, y - s, 2 * s, 2 * s);",
    "rectangle": "ctx.fillRect(x - 2 * s, y - s, 4 * s, 2 * s);",
    "triangle": "ctx.beginPath();\nctx.moveTo(x, y - s);\nctx.lineTo(x + s, y + s);\nctx.lineTo(x - s, y + s);\nctx.fill();",
}
_MOVES = {  # how it is asked for -> (x, y, s)
    "": ("W / 2", "H / 2", "80"),
    "moving": ("(t * 200) % W", "H / 2", "80"),
    "falling": ("W / 2", "(t * 200) % H", "80"),
    "bouncing": ("W / 2", "H / 2 + 150 * Math.sin(t * 3)", "80"),
    "growing": ("W / 2", "H / 2", "(t * 50) % 200"),
    "big": ("W / 2", "H / 2", "200"),
    "small": ("W / 2", "H / 2", "20"),
}


def drawing(color: str, shape: str, move: str) -> str:
    x, y, s = _MOVES[move]
    return f"{_BACKGROUND}\nctx.fillStyle = '{color}';\nconst x = {x}, y = {y}, s = {s};\n{_SHAPES[shape]}"


def paste(code: str) -> str:
    return f"In the Code tab, paste:\n{code}\nand press Run."


def _picture(r: random.Random) -> tuple[str, str, str]:
    return r.choice(_COLORS), r.choice(sorted(_SHAPES)), r.choice(["", "", *_MOVES])


def _article(word: str) -> str:
    return "an" if word[0] in "aeiou" else "a"


@skill("code.draw", weight=6.0, examples=("Code for a red circle", "Code a bouncing blue square"))
def _draw(rng, split):
    color, shape, move = draw(rng, split, _picture, key=" ".join)
    thing = " ".join(filter(None, (move, color, shape)))
    a = _article(thing)
    frame = rng.choice(["code for {a} {t}", "write code for {a} {t}", "code {a} {t}", "make {a} {t} in code",
                        "write code to draw {a} {t}", "how do i code {a} {t}", "code that draws {a} {t}",
                        "give me code for {a} {t}", "write code that makes {a} {t}"])
    return Sample("code.draw", decorate(rng, frame.format(a=a, t=thing), "command"),
                  say(paste(drawing(color, shape, move))), background_mem(rng, split)[:3], background_calc(rng))


_PRINTABLE = [w for w in WORDS if w not in RESERVED]


@skill("code.text", weight=2.0, examples=("Write code that shows hello",))
def _text(rng, split):
    word = pick(rng, _PRINTABLE, split)
    frame = rng.choice(["write code that shows {}", "write code to show the word {}", "code that writes {}",
                        "code to print {}", "write code to print {}"])
    code = f"{_BACKGROUND}\nctx.fillStyle = 'black';\nctx.font = '60px sans-serif';\nctx.fillText('{word}', 100, 200);"
    return Sample("code.text", decorate(rng, frame.format(word), "command"), say(paste(code)),
                  background_mem(rng, split), background_calc(rng))


# ----------------------------------------------------------------------------
# code.loop and code.shows
# ----------------------------------------------------------------------------


@skill("code.loop", weight=2.0, examples=("Write a loop that counts from 1 to 5",))
def _loop(rng, split):
    a, b = draw(rng, split, lambda r: (lambda s: (s, s + r.randint(1, 60)))(r.randint(0, 40)))
    frame = rng.choice(["write a loop that counts from {} to {}", "write a loop from {} to {}",
                        "code a loop from {} to {}", "loop from {} to {} in code"])
    return Sample("code.loop", decorate(rng, frame.format(a, b), "command"),
                  say(f"for (let i = {a}; i <= {b}; i++) {{ console.log(i); }}\nIt counts from {a} to {b}."),
                  background_mem(rng, split), background_calc(rng))


def _line(r: random.Random) -> tuple[str, str]:
    """(expression in a console.log, the sum the calculator does)"""
    a, b, c = r.randint(1, 99), r.randint(1, 99), r.randint(2, 12)
    kind = r.randrange(4)
    if kind == 0:
        e = f"{a} + {b}"
    elif kind == 1:
        e = f"{max(a, b)} - {min(a, b)}"
    elif kind == 2:
        e = f"{a} * {c}"
    else:
        e = f"{a} + {b} * {c}"
    return e, e.replace(" ", "")


@skill("code.shows", weight=2.5, examples=("What does console.log(3 + 4) show?",))
def _shows(rng, split):
    if rng.random() < 0.3:  # text is shown as it is
        word = pick(rng, _PRINTABLE, split)
        twice = rng.random() < 0.4
        text, shown = (f"'{word}' + '{word}'", word * 2) if twice else (f"'{word}'", word)
        answer, calc = say(f"It shows {shown}."), background_calc(rng)
    else:
        text, sum_ = draw(rng, split, _line, key=lambda pair: pair[1])
        result = tools.calc(sum_)
        answer, calc = [("call", f"calc:{sum_}"), ("result", result), ("text", f"It shows {result}.")], True
    frame = rng.choice(["what does console.log({}) show", "what does console.log({}) do", "what will console.log({}) show",
                        "what does this code show: console.log({})"])
    return Sample("code.shows", decorate(rng, frame.format(text), "question"), answer, background_mem(rng, split), calc)
