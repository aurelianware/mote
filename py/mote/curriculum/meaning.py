"""What words mean (meaning.*): definitions, kinds of things, synonyms, and one-line reading questions.

Weights are roughly percentages of all training samples.
"""

from __future__ import annotations

import random

from ..memory import title_case
from .core import Sample, Work, article, background_calc, background_mem, decorate, draw, pick, skill
from .kit import known, not_known, say
from .knowledge import CAPITALS
from .pools import ANIMALS, NAMES, RESERVED, WORDS

# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------

# Things you can put "a" in front of: "What is a castle?" -> "A castle is a big stone home for a king or queen."
THINGS = dict(line.split(": ") for line in """
apple: a round fruit that grows on trees
baby: a very young child
bag: something you carry things in
ball: a round toy you can throw or kick
banana: a long yellow fruit
bed: a soft place to sleep
bee: an insect that makes honey
bell: a metal thing that rings
bike: something with two wheels that you ride
bird: an animal with wings and feathers
boat: something that carries people on water
book: pages with words to read
bottle: a tall container for drinks
box: a container with flat sides
bridge: a road that goes over water or a gap
bus: a big car that carries many people
cake: a sweet food for birthdays
camera: a machine that takes pictures
candle: a stick of wax that burns to give light
car: a machine with four wheels that you drive
carrot: a long orange vegetable
castle: a big stone home for a king or queen
cat: a small furry pet that says meow
chair: a seat for one person
child: a young person
circle: a perfectly round shape
city: a very large town
clock: a thing that shows the time
cloud: tiny drops of water floating in the sky
coat: a warm thing to wear outside
coin: a small round piece of metal money
computer: a machine that follows instructions
cook: a person who makes food
cow: a farm animal that gives milk
cup: a small thing you drink from
desert: a dry place with very little rain
desk: a table for working
dictionary: a book that tells you what words mean
doctor: a person who helps sick people
dog: a friendly pet that barks
door: something you open to go into a room
dragon: a made-up animal that breathes fire
dream: a story your mind makes while you sleep
drum: an instrument you hit
egg: a thing baby birds hatch from
elephant: a huge animal with a long trunk
family: a group of people who belong together
farm: a place where food is grown
farmer: a person who grows food
fish: an animal that lives in water
flower: the pretty part of a plant
forest: a place with many trees
fork: a tool with points for eating
friend: a person you like and trust
frog: a small animal that jumps and says ribbit
game: something you play for fun
garden: a place where plants are grown
gift: something you give to someone
giraffe: a tall animal with a very long neck
guitar: an instrument with strings
hammer: a tool for hitting nails
hat: something you wear on your head
hill: a small mountain
holiday: a special day with no work
horse: a big animal that people can ride
hospital: a place where sick people get help
house: a building people live in
island: land with water all around it
key: a small thing that opens a lock
king: a man who rules a country
kitchen: a room where food is cooked
kitten: a baby cat
ladder: a thing with steps for climbing
lake: a lot of water with land all around it
lamp: a thing that gives light
leaf: a flat green part of a plant
letter: a mark used to write words
library: a place full of books to borrow
lion: a big wild cat that roars
map: a picture that shows where places are
mirror: a glass that shows you yourself
monkey: a clever animal that climbs trees
mountain: a very high piece of land
mouse: a tiny animal with a long tail
museum: a place that shows old or special things
nest: a home that a bird makes
nurse: a person who takes care of sick people
ocean: a huge body of salty water
painting: a picture made with paint
parent: a mother or a father
park: a green place where people play
party: a time when people meet for fun
pen: a tool for writing with ink
pencil: a tool for writing and drawing
piano: a big instrument with black and white keys
pillow: a soft thing to rest your head on
pilot: a person who flies planes
pirate: a robber who sails the sea
pizza: a flat round bread with cheese on top
plane: a machine that flies
planet: a big round world that goes around a star
plant: a living thing that grows in soil
pond: a very small lake
puppy: a baby dog
puzzle: a problem you solve for fun
queen: a woman who rules a country
question: something you ask to find an answer
rabbit: a small animal with long ears that hops
rainbow: a band of colors in the sky after rain
restaurant: a place where you pay to eat
river: a long stream of water that flows to the sea
road: a path for cars
robot: a machine that can do jobs by itself
rock: a hard piece of stone
rocket: a machine that flies into space
school: a place where children learn
seed: a small thing that grows into a plant
shark: a big fish with sharp teeth
sheep: a farm animal that gives wool
ship: a very big boat
shirt: something you wear on your chest and arms
shoe: something you wear on your foot
shop: a place where you buy things
snake: a long animal with no legs
sock: a soft thing you wear on your foot
song: music with words
spider: a small animal with eight legs
spoon: a tool for eating soup
square: a shape with four equal sides
star: a giant ball of hot gas in space
storm: bad weather with strong wind and rain
story: something told about people or events
street: a road in a town
student: a person who is learning
table: a flat top with legs
teacher: a person who helps you learn
telescope: a tool for seeing things far away
tent: a cloth shelter for camping
tiger: a big wild cat with stripes
tool: something that helps you do a job
town: a place where many people live
toy: a thing children play with
train: a line of cars that runs on tracks
treasure: a pile of gold or special things
tree: a tall plant with a trunk
triangle: a shape with three sides
truck: a big car that carries heavy things
umbrella: a thing that keeps rain off you
valley: low land between hills
village: a very small town
volcano: a mountain that can throw out hot rock
wall: a side of a room or building
whale: a huge animal that lives in the sea
wheel: a round thing that rolls
window: a glass opening in a wall
wizard: a man in stories who does magic
""".strip().splitlines())

# Things without "a": "What is water?" -> "Water is ..."
STUFF = dict(line.split(": ") for line in """
air: what we breathe
bread: a food baked from flour
breakfast: the first meal of the day
cheese: a food made from milk
dinner: the big meal in the evening
fire: hot, bright flames
gold: a shiny yellow metal
grass: a green plant that covers the ground
honey: a sweet food made by bees
ice: frozen water
lunch: the meal in the middle of the day
milk: a white drink from cows
money: what you use to buy things
music: sounds that are nice to hear
rain: water that falls from clouds
sand: tiny bits of rock on a beach
snow: soft white ice that falls from the sky
soup: a hot food you eat with a spoon
sugar: the sweet stuff in candy
summer: the hottest part of the year
water: a clear liquid that we drink
weather: what it is like outside, such as sunny or rainy
wind: air that is moving
winter: the coldest part of the year
wood: what trees are made of
""".strip().splitlines())

# Describing and doing words: "What does brave mean?" -> "Brave means not letting fear stop you."
WORDS_MEAN = dict(line.split(": ") for line in """
afraid: feeling scared
ancient: very, very old
angry: feeling mad
arrive: to get to a place
ask: to say something to get an answer
awake: not sleeping
beautiful: very nice to look at
begin: to start
big: large in size
borrow: to take something and give it back later
bored: having nothing fun to do
brave: not letting fear stop you
break: to make something fall into pieces
bright: full of light
build: to make something by putting parts together
buy: to get something by paying for it
calm: quiet and not upset
careful: trying not to make a mistake
catch: to grab something that is moving
choose: to pick one
clean: not dirty
clever: quick to learn and understand
climb: to go up using hands and feet
cold: not warm
confused: not able to understand
cry: to have tears come from your eyes
curious: wanting to know more
cute: sweet and pretty
dangerous: able to hurt you
dark: with little or no light
delicious: tasting very good
difficult: hard to do
dirty: not clean
draw: to make a picture with a pen or pencil
dry: not wet
early: before the usual time
easy: not hard to do
eat: to put food in your mouth and swallow it
empty: with nothing inside
enormous: very, very big
excited: very happy about something coming
explain: to make something easy to understand
explore: to look around a new place
famous: known by many people
fast: able to move quickly
finish: to get to the end
fix: to make something work again
fly: to move through the air
forget: to not remember
fragile: easy to break
friendly: kind and nice to others
full: with no space left
funny: making you laugh
generous: happy to share
gentle: soft and kind
giant: very, very big
give: to let someone have something
glad: happy
grow: to get bigger
happy: feeling good
hate: to really not like
heavy: hard to lift
help: to make a job easier for someone
hide: to go where no one can see you
honest: telling the truth
hot: very warm
huge: very, very big
hungry: wanting food
hurry: to go fast
imagine: to make a picture in your mind
important: mattering a lot
invent: to make something new for the first time
jump: to push off the ground into the air
kind: nice and caring
late: after the right time
laugh: to make happy sounds at something funny
lazy: not wanting to work
learn: to get to know something new
listen: to pay attention to sounds
lonely: sad about being alone
lose: to not win, or to not be able to find something
loud: making a lot of noise
love: to like very, very much
lucky: having good things happen by chance
mean: not kind
narrow: not wide
nervous: a little scared about something coming
new: just made or just bought
nice: kind and pleasant
noisy: making a lot of sound
old: having been around for a long time
patient: able to wait without getting upset
polite: having good manners
poor: having very little money
pretend: to act like something is true when it is not
pretty: nice to look at
promise: to say you will surely do something
proud: happy about something you did
pull: to move something toward you
push: to move something away from you
quick: fast
quiet: making little or no noise
read: to look at words and understand them
remember: to keep something in your mind
rescue: to save someone from danger
rich: having a lot of money
run: to move fast on your feet
sad: feeling unhappy
safe: not in danger
scared: feeling afraid
secret: known by only a few people
selfish: not wanting to share
share: to let others use or have some too
sharp: able to cut
short: not long or tall
shy: nervous around other people
sick: not healthy
silly: funny and not serious
simple: easy to understand
sing: to make music with your voice
sleep: to rest with your eyes closed
slow: not fast
small: little in size
smart: good at learning and thinking
smile: to turn up your mouth when you are happy
soft: nice to touch and not hard
strange: not normal
strong: having a lot of power
surprised: feeling that you did not expect something
swim: to move through water
tall: high from bottom to top
teach: to help someone learn
thirsty: wanting a drink
throw: to send something through the air with your hand
tiny: very, very small
tired: needing rest or sleep
travel: to go from place to place
true: right and real
ugly: not nice to look at
visit: to go and see someone or some place
wait: to stay until something happens
walk: to move on your feet
warm: a little hot
weak: not strong
wet: covered with water
wide: big from side to side
win: to come first in a game
wise: knowing a lot about life
worried: thinking something bad may happen
write: to put words on paper
young: not old
""".strip().splitlines())

SYNONYMS = dict(pair.split("/") for pair in """
big/large small/little happy/glad sad/unhappy fast/quick quick/fast smart/clever clever/smart scared/afraid
afraid/scared angry/mad mad/angry begin/start start/begin end/finish finish/end pretty/beautiful beautiful/pretty
hard/difficult difficult/hard easy/simple simple/easy large/big little/small glad/happy huge/enormous enormous/huge
giant/huge tiny/small sick/ill ill/sick quiet/silent silent/quiet loud/noisy noisy/loud rich/wealthy
wealthy/rich strange/odd odd/strange tired/sleepy sleepy/tired funny/silly silly/funny nice/kind kind/nice
gift/present present/gift jump/leap leap/jump shout/yell yell/shout talk/speak speak/talk look/watch
close/shut shut/close rock/stone stone/rock road/street street/road home/house shop/store store/shop
kid/child child/kid correct/right wrong/incorrect choose/pick pick/choose build/make fix/repair repair/fix
help/assist brave/bold bold/brave tasty/delicious delicious/tasty bright/shiny hop/jump sprint/run
wet/damp damp/wet old/ancient ancient/old
""".split())

# Kind -> its members. Things that could be argued about (orange, tomato, chicken) are left out.
_NOT_JUST_ANIMALS = {"turkey", "chicken", "crane", "bat", "mole", "seal"}
KINDS = {
    "animal": [a for a in ANIMALS if a not in _NOT_JUST_ANIMALS],
    "fruit": "apple banana pear grape lemon mango peach plum cherry strawberry melon kiwi blueberry".split(),
    "vegetable": "carrot potato onion cabbage broccoli spinach celery cauliflower".split(),
    "color": "red blue green yellow purple pink black white brown gray".split(),
    "vehicle": "car bus truck train plane boat ship bike van tractor helicopter taxi".split(),
    "instrument": "piano guitar drum violin flute trumpet harp banjo".split(),
    "shape": "circle square triangle rectangle oval".split(),
    "tool": "hammer saw shovel wrench screwdriver drill rake".split(),
    "planet": "mercury venus mars jupiter saturn uranus neptune".split(),
    "day": "monday tuesday wednesday thursday friday saturday sunday".split(),
    "month": "january february april june july august september october november december".split(),
    "country": [c for c in CAPITALS if c not in ("turkey", "jordan", "georgia")],
}
_BARE = {"broccoli", "spinach", "celery", "cauliflower"}  # vegetables without "a"
_BARE_KINDS = {"color", "planet", "day", "month", "country"}
_CAPITAL_KINDS = {"planet", "day", "month", "country"}
MEMBERS = [(item, kind) for kind, items in KINDS.items() for item in items]


def _named(item: str, kind: str) -> str:
    """The item as a user writes it in a sentence: "a cat", "red", "mars"."""
    return item if kind in _BARE_KINDS or item in _BARE else f"{article(item)} {item}"


def _start(item: str, kind: str) -> str:
    """The same at the start of an answer: "A cat", "Red", "South Korea"."""
    return title_case(item) if kind in _CAPITAL_KINDS else _named(item, kind).capitalize()


def _a(noun: str) -> str:
    return f"{article(noun)} {noun}"


# ----------------------------------------------------------------------------
# meaning.define
# ----------------------------------------------------------------------------

_MEAN_FRAMES = ["what does {} mean", "what does the word {} mean", "define {}", "what is the meaning of {}",
                "meaning of {}", "{} means what"]


def _definitions() -> list[tuple[str, list[str], str]]:
    table = []
    for word, text in THINGS.items():
        frames = [f.format(word) for f in _MEAN_FRAMES] + [f"what is {_a(word)}", f"what's {_a(word)}"] * 3
        table.append((word, frames, f"{_a(word).capitalize()} is {text}."))
    for word, text in STUFF.items():
        frames = [f.format(word) for f in _MEAN_FRAMES] + [f"what is {word}", f"what's {word}"] * 3
        table.append((word, frames, f"{word.capitalize()} is {text}."))
    for word, text in WORDS_MEAN.items():
        table.append((word, [f.format(word) for f in _MEAN_FRAMES], f"{word.capitalize()} means {text}."))
    # Everything else it knows the kind of.
    for word, kind in MEMBERS:
        if word in THINGS or word in STUFF or word in WORDS_MEAN:
            continue
        frames = [f"what is {_named(word, kind)}", f"what's {_named(word, kind)}", f"what does {word} mean"]
        table.append((word, frames, f"{_start(word, kind)} is {_a(kind)}."))
    return table


_DEFINITIONS = _definitions()
DEFINED = frozenset(word for word, _, _ in _DEFINITIONS)


@skill("meaning.define", weight=9.0, examples=("What does brave mean?", "What is a castle?"), canned=True)
def _define(rng, split):
    word, frames, answer = rng.choice(_DEFINITIONS)
    return Sample("meaning.define", decorate(rng, rng.choice(frames), "question"), say(answer),
                  background_mem(rng, split), background_calc(rng), work=known(word))


# Words that other lessons explain ("what is a loop"), so Mote must not say that it does not know them.
_TAUGHT_ELSEWHERE = set("""loop function variable string array bug program file server browser binary pixel canvas code coding
noun verb adjective adverb pronoun vowel comma rhyme plural sentence paragraph fraction percent average angle area radius
decimal prime galaxy comet asteroid meteor orbit gravity eclipse satellite universe astronaut space mummy pharaoh gladiator
continent history algebra geometry website python object parameter""".split())
_UNDEFINED = [w for w in WORDS if w not in DEFINED and w not in RESERVED and w not in _TAUGHT_ELSEWHERE]


def _made_up(r: random.Random) -> str:
    return "".join(r.choice("bdfgklmnprstvz") + r.choice("aeiou") for _ in range(r.randint(2, 4))) + r.choice(["", "n", "k", "b"])


@skill("meaning.define_unknown", weight=5.0, examples=("What does zorbak mean?",))
def _define_unknown(rng, split):
    known = lambda w: w in DEFINED or w in RESERVED
    word = pick(rng, _UNDEFINED, split) if rng.random() < 0.5 else draw(
        rng, split, lambda r: next(w for w in iter(lambda: _made_up(r), None) if not known(w)))
    return Sample("meaning.define_unknown", decorate(rng, rng.choice(_MEAN_FRAMES).format(word), "question"),
                  say(f"I don't know what {word} means yet."), background_mem(rng, split), background_calc(rng),
                  work=not_known(word))


# ----------------------------------------------------------------------------
# meaning.same
# ----------------------------------------------------------------------------

_SAME_FRAMES = ["what is another word for {}", "another word for {}", "what's another word for {}",
                "give me another word for {}", "what is a synonym for {}", "find me a synonym for {}",
                "what word means the same as {}", "whats a word that means the same as {}"]


@skill("meaning.same", weight=2.5, examples=("What is another word for big?",), canned=True)
def _same(rng, split):
    word = rng.choice(sorted(SYNONYMS))
    return Sample("meaning.same", decorate(rng, rng.choice(_SAME_FRAMES).format(word), "question"),
                  say(f"Another word for {word} is {SYNONYMS[word]}."), background_mem(rng, split), background_calc(rng),
                  work=known(word))


@skill("meaning.same_unknown", weight=1.5, examples=("Another word for pencil?",))
def _same_unknown(rng, split):
    word = pick(rng, _NO_SYNONYM, split)
    return Sample("meaning.same_unknown", decorate(rng, rng.choice(_SAME_FRAMES).format(word), "question"),
                  say(f"I don't know another word for {word}."), background_mem(rng, split), background_calc(rng),
                  work=not_known(word))


_NO_SYNONYM = [w for w in WORDS if w not in SYNONYMS and w not in RESERVED]


# ----------------------------------------------------------------------------
# meaning.kind and meaning.which: held-out pairs and lists, so memorizing the question does not help
# ----------------------------------------------------------------------------


def _member(r: random.Random, but: str = "") -> tuple[str, str]:
    kind = r.choice([k for k in KINDS if k != but])
    return r.choice(KINDS[kind]), kind


def _wrong_kind(r: random.Random) -> tuple[str, str, str]:
    item, kind = _member(r)
    return item, kind, r.choice([k for k in KINDS if k != kind])


def _kind_sample(name, rng, split, item, kind, asked):
    answer = f"{title_case(item) if kind in _CAPITAL_KINDS else _named(item, kind)} is {_a(kind)}"
    answer = f"Yes, {answer}." if asked == kind else f"No, {answer}, not {_a(asked)}."
    other = rng.choice([k for k in KINDS if k != kind])
    return Sample(name, decorate(rng, f"is {_named(item, kind)} {_a(asked)}", "question"), say(answer),
                  background_mem(rng, split), background_calc(rng),
                  work=Work(f"{item}: {kind}, asked: {asked}", f"{item}: {other}, asked: {asked}"))


# Every true pair is practised. Were some held out, Mote would only ever see those words with a "No".
@skill("meaning.is", weight=3.0, examples=("Is a cat an animal?",), canned=True)
def _is(rng, split):
    item, kind = _member(rng)
    return _kind_sample("meaning.is", rng, split, item, kind, kind)


@skill("meaning.kind", weight=3.0, examples=("Is a carrot a fruit?",))
def _kind(rng, split):
    return _kind_sample("meaning.kind", rng, split, *draw(rng, split, _wrong_kind))


def _which_question(r: random.Random) -> tuple[tuple[tuple[str, str], ...], str, str]:
    """(the words and their kinds, the one that fits, the kind asked for)."""
    item, kind = _member(r)
    words = [(item, kind)]
    while len(words) < 3:
        other = _member(r, but=kind)
        if other not in words:
            words.append(other)
    r.shuffle(words)
    return tuple(words), item, kind


@skill("meaning.which", weight=2.5, examples=("Which one is a color: dog, red, car",))
def _which(rng, split):
    pairs, item, kind = draw(rng, split, _which_question, key=lambda q: str((tuple(w for w, _ in q[0]), q[1], q[2])))
    words = [word for word, _ in pairs]
    kinds = [k for _, k in pairs]
    mixed = kinds[1:] + kinds[:1]
    frame = rng.choice(["which one is {}: {}", "which of these is {}: {}", "which word is {}: {}", "which is {}: {}"])
    return Sample("meaning.which", decorate(rng, frame.format(_a(kind), ", ".join(words)), "question"),
                  say(f"{_start(item, kind)} is {_a(kind)}."), background_mem(rng, split), background_calc(rng),
                  work=Work(", ".join(f"{w} {k}" for w, k in zip(words, kinds)),
                            ", ".join(f"{w} {k}" for w, k in zip(words, mixed))))


# ----------------------------------------------------------------------------
# meaning.read: a sentence or two, then a question about it
# ----------------------------------------------------------------------------

_COLORS = KINDS["color"]
_HAVE = "ball hat kite book bag car boat cup box bike drum lamp shirt coat balloon toy pen key".split()
_PLACES = "park beach zoo library school farm shop lake forest museum market castle city river garden".split()
_PETS = "cat dog bird mouse rabbit frog snake fox duck hamster monkey turtle".split()
_WHERE = ["under the {}", "on the {}", "behind the {}", "next to the {}", "in front of the {}"]
_SPOTS = "table chair bed tree box house door car wall bench sofa bridge".split()
_FEEL = "happy sad tired hungry angry scared cold sick excited bored thirsty sleepy".split()
_LOOK = "tall short fast slow strong old young kind funny quiet loud brave".split()
_EAT = "pizza soup rice cake bread pasta cheese salad toast an_apple a_banana a_sandwich".split()
_DRINK = "milk water juice tea lemonade cocoa".split()
_WHY = ["it was raining", "the toy broke", "the dog ran away", "the game was over", "it was a birthday",
        "the food was cold", "the sun came out", "the bus was late", "the music was loud", "the test was hard",
        "the race was long", "the team won", "the ice cream fell", "a friend came to visit", "it was very late"]


_DONE = ["ate lunch", "played a game", "read a book", "cleaned the room", "fed the cat", "called a friend",
         "washed the car", "painted a picture", "took a nap", "baked a cake", "watched a film", "did the homework"]


def two_ing(done: str) -> str:
    """``"ate lunch"`` -> ``"eating lunch"``."""
    verb, rest = done.split(" ", 1)
    return {"ate": "eating", "played": "playing", "read": "reading", "cleaned": "cleaning", "fed": "feeding",
            "called": "calling", "washed": "washing", "painted": "painting", "took": "taking", "baked": "baking",
            "watched": "watching", "did": "doing"}[verb] + " " + rest


def _reading(r: random.Random) -> tuple[str, str]:
    """(text and question, answer)"""
    first, second = (n for n in r.sample(NAMES, 2))
    A, B = title_case(first), title_case(second)
    form = r.randrange(13)
    if form == 0:
        color, thing = r.choice(_COLORS), r.choice(_HAVE)
        text = f"{first} has a {color} {thing}"
        return r.choice([
            (f"{text}. what color is the {thing}", f"The {thing} is {color}."),
            (f"{text}. who has the {thing}", f"{A} has the {thing}."),
            (f"{text}. what does {first} have", f"{A} has a {color} {thing}."),
        ])
    if form == 1:  # two owners: the question picks one
        (c1, c2), (t1, t2) = r.sample(_COLORS, 2), r.sample(_HAVE, 2)
        text = f"{first} has a {c1} {t1} and {second} has a {c2} {t2}"
        who, name, color, thing = r.choice([(first, A, c1, t1), (second, B, c2, t2)])
        return r.choice([
            (f"{text}. what color is the {thing}", f"The {thing} is {color}."),
            (f"{text}. who has the {thing}", f"{name} has the {thing}."),
            (f"{text}. what does {who} have", f"{name} has a {color} {thing}."),
        ])
    if form == 2:
        place = r.choice(_PLACES)
        text = f"{first} went to the {place} with {second}"
        return r.choice([
            (f"{text}. where did {first} go", f"{A} went to the {place}."),
            (f"{text}. who went with {first}", f"{B} went with {A}."),
            (f"{text}. who went to the {place}", f"{A} and {B} went to the {place}."),
        ])
    if form == 3:  # two trips
        p1, p2 = r.sample(_PLACES, 2)
        text = f"{first} went to the {p1} and {second} went to the {p2}"
        who, name, place = r.choice([(first, A, p1), (second, B, p2)])
        return r.choice([
            (f"{text}. where did {who} go", f"{name} went to the {place}."),
            (f"{text}. who went to the {place}", f"{name} went to the {place}."),
        ])
    if form == 4:
        pet, spot = r.choice(_PETS), r.choice(_WHERE).format(r.choice(_SPOTS))
        text = f"the {pet} is {spot}"
        return r.choice([
            (f"{text}. where is the {pet}", f"The {pet} is {spot}."),
            (f"{text}. what is {spot}", f"The {pet} is {spot}."),
        ])
    if form == 5:
        w1, w2 = r.sample(_FEEL + _LOOK, 2)
        text = f"{first} is {w1} and {second} is {w2}"
        name, word = r.choice([(A, w1), (B, w2)])
        return f"{text}. who is {word}", f"{name} is {word}."
    if form == 6:
        food, drink = r.choice(_EAT).replace("_", " "), r.choice(_DRINK)
        text = f"{first} ate {food} and drank {drink}"
        return r.choice([
            (f"{text}. what did {first} eat", f"{A} ate {food}."),
            (f"{text}. what did {first} drink", f"{A} drank {drink}."),
        ])
    if form == 7:
        thing = r.choice(_HAVE)
        text = f"{first} gave {second} a {thing}"
        return r.choice([
            (f"{text}. who got the {thing}", f"{B} got the {thing}."),
            (f"{text}. who gave the {thing}", f"{A} gave the {thing}."),
            (f"{text}. what did {first} give {second}", f"{A} gave {B} a {thing}."),
        ])
    if form == 8:  # "her dog" becomes the name's dog
        place, pet, their = r.choice(_PLACES), r.choice(_PETS), r.choice(["her", "his"])
        text = f"{first} went to the {place} with {their} {pet}"
        return r.choice([
            (f"{text}. who went to the {place}", f"{A} and {their} {pet} went to the {place}."),
            (f"{text}. where did {first} go", f"{A} went to the {place}."),
            (f"{text}. what did {first} take to the {place}", f"{A} took {their} {pet}."),
        ])
    if form == 9:  # what came first
        one, two = r.sample(_DONE, 2)
        word = r.choice(["before", "after"])
        text = f"{first} {one} {word} {two_ing(two)}"
        early, late = (one, two) if word == "before" else (two, one)
        return r.choice([(f"{text}. what did {first} do first", f"{A} {early} first."),
                         (f"{text}. what did {first} do last", f"{A} {late} last.")])
    if form == 10:  # who is the most
        third = r.choice([n for n in NAMES if n not in (first, second)])
        word = r.choice("taller older faster stronger".split())
        text = f"{first} is {word} than {second} and {second} is {word} than {third}"
        most, least = {"taller": ("tallest", "shortest"), "older": ("oldest", "youngest"),
                       "faster": ("fastest", "slowest"), "stronger": ("strongest", "weakest")}[word]
        return r.choice([(f"{text}. who is the {most}", f"{A} is the {most}."),
                         (f"{text}. who is the {least}", f"{title_case(third)} is the {least}.")])
    if form == 11:  # true or not
        color, thing = r.choice(_COLORS), r.choice(_HAVE)
        asked = color if r.random() < 0.5 else r.choice([c for c in _COLORS if c != color])
        yes = "Yes" if asked == color else "No"
        return f"{first} has a {color} {thing}. is the {thing} {asked}", f"{yes}, the {thing} is {color}."
    word, why = r.choice(_FEEL), r.choice(_WHY)
    text = f"{first} was {word} because {why}"
    return r.choice([
        (f"{text}. why was {first} {word}", f"Because {why}."),
        (f"{text}. how did {first} feel", f"{A} felt {word}."),
        (f"{text}. who was {word}", f"{A} was {word}."),
    ])


def _short_reading(r: random.Random) -> tuple[str, str]:
    while True:
        text, answer = _reading(r)
        if len(text) <= 96:
            return text, answer


@skill("meaning.read", weight=9.0, examples=("Tom has a red ball. What color is the ball?",))
def _read(rng, split):
    text, answer = draw(rng, split, _short_reading, key=lambda pair: pair[0])
    story, question = text.split(". ")
    parts = story.split(" and ")
    told = max(parts, key=lambda p: len(set(p.split()) & set((question + " " + answer.lower().rstrip(".")).split())))
    other = next((p for p in parts if p != told), None)
    return Sample("meaning.read", text, say(answer), background_mem(rng, split), background_calc(rng),
                  work=Work(f"told: {told}", other and f"told: {other}"))
