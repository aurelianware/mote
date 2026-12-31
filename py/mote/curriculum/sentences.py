"""Sentences (sent.*): making, fixing and changing them, naming their parts, rhymes, and words in order.

Weights are roughly percentages of all training samples.
"""

from __future__ import annotations

import random

from ..memory import title_case
from .core import Sample, Work, article, background_calc, background_mem, decorate, draw, pick, regex_literal, skill
from .kit import fact_table, say
from .meaning import THINGS
from .pools import NAMES, RESERVED, WORDS

# verb: (i ..., he ..., yesterday ..., what can follow it)
_VERBS = {
    "walk": ("walks", "walked", ["to school", "to the park", "home"]),
    "play": ("plays", "played", ["a game", "in the garden", "with the dog"]),
    "eat": ("eats", "ate", ["an apple", "lunch", "some cake"]),
    "go": ("goes", "went", ["to the shop", "to school", "home"]),
    "see": ("sees", "saw", ["a bird", "a red car", "the moon"]),
    "run": ("runs", "ran", ["to the bus", "home", "in the park"]),
    "write": ("writes", "wrote", ["a letter", "a story", "a song"]),
    "read": ("reads", "read", ["a book", "a map", "a story"]),
    "make": ("makes", "made", ["a cake", "a kite", "some tea"]),
    "drink": ("drinks", "drank", ["some milk", "cold water", "hot cocoa"]),
    "buy": ("buys", "bought", ["a hat", "some bread", "a new bike"]),
    "find": ("finds", "found", ["a coin", "the key", "a shell"]),
    "have": ("has", "had", ["a red hat", "a big dog", "a cold"]),
    "take": ("takes", "took", ["the bus", "a photo", "a nap"]),
    "swim": ("swims", "swam", ["in the lake", "in the sea"]),
    "ride": ("rides", "rode", ["a horse", "a bike"]),
    "sing": ("sings", "sang", ["a song", "in the car"]),
    "draw": ("draws", "drew", ["a cat", "a big house"]),
    "help": ("helps", "helped", ["a friend", "in the kitchen"]),
    "open": ("opens", "opened", ["the door", "a box"]),
    "watch": ("watches", "watched", ["a film", "the birds"]),
    "clean": ("cleans", "cleaned", ["the room", "the car"]),
    "jump": ("jumps", "jumped", ["over the wall", "in the pool"]),
    "cook": ("cooks", "cooked", ["some rice", "dinner"]),
    "give": ("gives", "gave", ["me a pen", "the dog a bone"]),
    "sleep": ("sleeps", "slept", ["in a tent", "on the sofa"]),
}
_MANY, _ONE = ["i", "we", "they", "you"], ["he", "she", "it"]


def _who(r: random.Random) -> tuple[str, bool]:
    """(who does it, "he/she/it" kind)."""
    roll = r.random()
    if roll < 0.4:
        return r.choice(NAMES), True
    return (r.choice(_ONE[:2]), True) if roll < 0.65 else (r.choice(_MANY), False)


def _capital(who: str) -> str:
    return title_case(who)


def _clause(r: random.Random) -> tuple[str, bool, str, str]:
    who, one = _who(r)
    verb = r.choice(sorted(_VERBS))
    return who, one, verb, r.choice(_VERBS[verb][2])


@skill("sent.past", weight=2.5, examples=("Put in the past tense: I walk to school",))
def _past(rng, split):
    who, one, verb, rest = draw(rng, split, _clause)
    now = _VERBS[verb][0] if one else verb
    frame = rng.choice(["put in the past tense: {}", "change to past tense: {}", "past tense of: {}",
                        "make this past tense: {}", "say it like it was yesterday: {}"])
    return Sample("sent.past", decorate(rng, frame.format(f"{who} {now} {rest}"), "command"),
                  say(f"{_capital(who)} {_VERBS[verb][1]} {rest}."), background_mem(rng, split), background_calc(rng),
                  work=Work(f"{now} -> {_VERBS[verb][1]}", f"{now} -> {now}"))


fact_table("sent.past_word",
           [([f"what is the past tense of {v}", f"past tense of {v}", f"what's the past tense of {v}"],
             f"The past tense of {v} is {p}.") for v, (_, p, _) in _VERBS.items()], weight=0.8,
           examples=("What is the past tense of go?",))


def _broken(r: random.Random) -> tuple[str, str, str]:
    """(sentence with a mistake, the right sentence, what was changed)"""
    kind = r.randrange(5)
    who, one, verb, rest = _clause(r)
    W = _capital(who)
    right = _VERBS[verb][0] if one else verb
    if kind <= 1:  # he go / they goes
        wrong = verb if one else _VERBS[verb][0]
        return f"{who} {wrong} {rest}", f"{W} {right} {rest}.", f"{wrong} -> {right}"
    word = r.choice("happy sad tired hungry cold late ready funny kind sick busy sleepy".split())
    if kind == 2:  # is / are / am
        good = "am" if who == "i" else "is" if one else "are"
        bad = r.choice([w for w in ("am", "is", "are") if w != good])
        return f"{who} {bad} {word}", f"{W} {good} {word}.", f"{bad} -> {good}"
    if kind == 3:  # was / were
        good = "was" if one or who == "i" else "were"
        bad = "were" if good == "was" else "was"
        return f"{who} {bad} {word}", f"{W} {good} {word}.", f"{bad} -> {good}"
    thing = r.choice([t for t in THINGS if not t.startswith("u")])
    good = article(thing)
    bad = "a" if good == "an" else "an"
    return f"{who} saw {bad} {thing}", f"{W} saw {good} {thing}.", f"{bad} {thing} -> {good} {thing}"


@skill("sent.fix", weight=5.0, examples=("Fix this sentence: he go to school",))
def _fix(rng, split):
    wrong, right, change = draw(rng, split, _broken, key=lambda b: b[0])
    frame = rng.choice(["fix this sentence: {}", "fix: {}", "correct this sentence: {}", "fix my sentence: {}",
                        "correct this: {}", "what is wrong with this sentence: {}", "is this right: {}"])
    bad = change.split(" -> ")[0]
    return Sample("sent.fix", decorate(rng, frame.format(wrong), "command") if frame.startswith(("fix", "correct")) else frame.format(wrong),
                  say(right), background_mem(rng, split), background_calc(rng), work=Work(change, f"{bad} -> {bad}"))


_ORDER_PEOPLE = [n for n in NAMES if " " not in n]


@skill("sent.order", weight=2.5, examples=("Put these words in order: home walked tom",))
def _order(rng, split):
    def make(r):
        return r.choice(_ORDER_PEOPLE), r.choice(sorted(_VERBS)), r.random()

    who, verb, _ = draw(rng, split, make, key=lambda c: f"{c[0]} {c[1]}")
    words = [who, _VERBS[verb][1], *rng.choice(_VERBS[verb][2]).split()]
    mixed = words[:]
    while mixed == words:
        rng.shuffle(mixed)
    frame = rng.choice(["make a sentence from these words: {}", "put these words in order: {}", "unscramble: {}",
                        "put these words into a sentence: {}"])
    return Sample("sent.order", frame.format(" ".join(mixed)), say(f"{title_case(who)} {' '.join(words[1:])}."),
                  background_mem(rng, split), background_calc(rng),
                  work=Work(f"who: {who}, did: {words[1]}", f"who: {words[1]}, did: {who}"))


_NOUNS = "dog cat bird horse teacher doctor farmer king robot monkey baby pirate".split()
_THINGS_DONE = "ball book cake door box hat drum kite boat song letter apple".split()
_ADJECTIVES = "big small red happy old new tiny funny brave loud green tall".split()
_ACTIONS = "kicked found opened made liked saw took dropped painted carried".split()


@skill("sent.part", weight=2.5, examples=("What is the verb in: the dog kicked the ball",))
def _part(rng, split):
    adjective, noun, verb, thing = draw(rng, split, lambda r: (r.choice(_ADJECTIVES), r.choice(_NOUNS), r.choice(_ACTIONS), r.choice(_THINGS_DONE)), key=" ".join)
    ask, answer, other = rng.choice([("verb", verb, noun), ("adjective", adjective, verb), ("subject", noun, thing)])
    frame = rng.choice(["what is the {} in: {}", "find the {} in: {}", "which word is the {} in: {}"])
    return Sample("sent.part", frame.format(ask, f"the {adjective} {noun} {verb} the {thing}"),
                  say(f"The {ask} is {answer}."), background_mem(rng, split), background_calc(rng),
                  work=Work(f"{ask}: {answer}", f"{ask}: {other}"))


# ----------------------------------------------------------------------------
# Making sentences
# ----------------------------------------------------------------------------

_MAKE = ["I saw {a} today.", "There is {a} in my story.", "My friend drew {a}.", "We found {a} by the road.",
         "I want to know more about the {w}.", "Look at that {w}!"]


@skill("sent.make", weight=3.0, examples=("Use castle in a sentence",))
def _make(rng, split):
    word = pick(rng, sorted(THINGS), split)
    a = f"{article(word)} {word}"
    accept = [say(s.format(a=a, w=word)) for s in _MAKE]
    frame = rng.choice(["use {w} in a sentence", "make a sentence with {w}", "write a sentence with the word {w}",
                        "write a sentence about {a}", "make a sentence about {a}", "give me a sentence with {w}",
                        "use the word {w} in a sentence"])
    return Sample("sent.make", decorate(rng, frame.format(a=a, w=word), "command"), rng.choice(accept),
                  background_mem(rng, split), background_calc(rng), accept)


# ----------------------------------------------------------------------------
# Words: plurals, rhymes, ABC order, grammar words
# ----------------------------------------------------------------------------

PLURALS = dict(p.split("/") for p in """
cat/cats dog/dogs car/cars tree/trees book/books apple/apples house/houses child/children mouse/mice foot/feet
tooth/teeth goose/geese man/men woman/women person/people sheep/sheep fish/fish box/boxes bus/buses fox/foxes
dish/dishes baby/babies city/cities story/stories party/parties berry/berries leaf/leaves wolf/wolves knife/knives
life/lives potato/potatoes tomato/tomatoes hero/heroes day/days key/keys toy/toys boy/boys girl/girls star/stars
cherry/cherries puppy/puppies watch/watches peach/peaches bench/benches class/classes glass/glasses deer/deer
ox/oxen half/halves shelf/shelves thief/thieves country/countries family/families lady/ladies bird/birds
""".split())
RHYMES = """
cat hat bat rat mat|dog fog log frog|sun run fun bun|tree bee sea key|car star jar far|cake lake snake make
light night kite bite|moon spoon soon balloon|ball tall wall fall|red bed head bread|blue shoe two zoo
king ring sing wing|boat goat coat note|rain train plane brain|bear chair hair pear|fish dish wish
house mouse|day play say way|book look cook hook|pen ten hen men|big pig dig wig|box fox socks rocks
ice mice rice nice|rock clock sock lock|snow go toe slow|sky fly high pie|cold gold old hold|ship trip lip chip
hot pot dot lot|bug hug mug rug|game name same flame|sand hand land band|nose rose toes|green queen bean seen
"""
_RHYMES = [(w, group.split()[(i + 1) % len(group.split())])
           for group in RHYMES.replace("\n", "|").split("|") if group for i, w in enumerate(group.split())]
RHYMED = frozenset(w for w, _ in _RHYMES)

fact_table("sent.plural", [([f"what is the plural of {a}", f"plural of {a}", f"what's the plural of {a}",
                             f"what do you call more than one {a}"], f"The plural of {a} is {b}.") for a, b in PLURALS.items()],
           weight=1.5, examples=("What is the plural of mouse?",))
fact_table("sent.rhyme", [([f"what rhymes with {w}", f"rhyme with {w}", f"give me a rhyme for {w}", f"what word rhymes with {w}"],
                           f"{x.capitalize()} rhymes with {w}.") for w, x in _RHYMES],
           weight=2.5, examples=("What rhymes with cat?",))
fact_table("sent.grammar", [
    (["what is a noun"], "A noun is a word for a person, place or thing, like dog."),
    (["what is a verb"], "A verb is a doing word, like run."),
    (["what is an adjective"], "An adjective is a word that describes something, like big."),
    (["what is an adverb"], "An adverb tells how something is done, like quickly."),
    (["what is a pronoun"], "A pronoun stands in for a name, like he, she or it."),
    (["what is a sentence", "what makes a sentence"], "A sentence is a group of words that says a whole idea."),
    (["what is a paragraph"], "A paragraph is a group of sentences about one idea."),
    (["what is a vowel", "what are the vowels"], "The vowels are a, e, i, o and u."),
    (["what is a consonant"], "A consonant is any letter that is not a vowel, like b or t."),
    (["what is a comma", "when do i use a comma"], "A comma is a small mark that shows a short pause."),
    (["what is a question mark"], "A question mark goes at the end of a question."),
    (["what is a synonym"], "A synonym is a word that means the same as another word."),
    (["what is an antonym"], "An antonym is a word that means the opposite of another word."),
    (["what is past tense", "what is the past tense"], "Past tense is how we talk about things that already happened."),
    (["what is a rhyme"], "A rhyme is when words end with the same sound, like cat and hat."),
    (["what is a plural"], "A plural is the word for more than one, like cats."),
    (["when do i use a capital letter", "when do you use capital letters"],
     "Use a capital letter to start a sentence and for names."),
    (["how do i write a good sentence", "how do i write a sentence"],
     "Say who and what they do, start with a capital letter and end with a period."),
    (["how many letters are in the alphabet"], "There are 26 letters in the alphabet."),
], weight=1.5, examples=("What is a verb?",))

_SORTABLE = [w for w in WORDS if w not in RESERVED and 3 <= len(w) <= 8]


@skill("sent.abc", weight=2.5, examples=("Put these in order: pear, apple, mango",))
def _abc(rng, split):
    def make(r):
        words, first, size = [], set(), r.choice([2, 3, 3, 4])
        while len(words) < size:
            w = r.choice(_SORTABLE)
            if w[0] not in first:
                words.append(w)
                first.add(w[0])
        return words

    words = draw(rng, split, make, key=" ".join)
    frame = rng.choice(["put these in order: {}", "sort these words: {}", "put these words in abc order: {}",
                        "alphabetical order: {}", "sort {}", "put {} in alphabetical order"])
    ordered = sorted(words)
    letters = " ".join(w[0] for w in ordered)
    return Sample("sent.abc", decorate(rng, frame.format(", ".join(words)), "command"), say(f"{', '.join(ordered).capitalize()}."),
                  background_mem(rng, split), background_calc(rng),
                  work=Work(f"abc: {letters}", f"abc: {' '.join(w[0] for w in words)}" if words != ordered else None))
