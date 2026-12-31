"""A small set of facts (facts.*) and a little fun (fun.*).

Every fact here is meant to be true and uncontroversial. Weights are roughly
percentages of all training samples.
"""

from __future__ import annotations

import random

from ..memory import title_case
from .core import (
    Sample, article, background_calc, background_mem, decorate, draw, pick, regex_literal, skill,
)
from .kit import canned, fact_table, not_known, say
from .pools import ANIMALS, NAMES, RESERVED, WORDS

# ----------------------------------------------------------------------------
# facts.*
# ----------------------------------------------------------------------------

# country|capital|where|languages|money. Only the most widely spoken languages are listed.
COUNTRIES = {
    country: tuple(rest)
    for country, *rest in (line.split("|") for line in """
france|Paris|Europe|French|euro
germany|Berlin|Europe|German|euro
italy|Rome|Europe|Italian|euro
spain|Madrid|Europe|Spanish|euro
portugal|Lisbon|Europe|Portuguese|euro
japan|Tokyo|Asia|Japanese|yen
china|Beijing|Asia|Mandarin_Chinese|yuan
india|New Delhi|Asia|Hindi+English|rupee
russia|Moscow|Europe and Asia|Russian|ruble
canada|Ottawa|North America|English+French|Canadian_dollar
brazil|Brasilia|South America|Portuguese|real
mexico|Mexico City|North America|Spanish|peso
egypt|Cairo|Africa|Arabic|Egyptian_pound
greece|Athens|Europe|Greek|euro
norway|Oslo|Europe|Norwegian|krone
sweden|Stockholm|Europe|Swedish|krona
finland|Helsinki|Europe|Finnish|euro
denmark|Copenhagen|Europe|Danish|krone
austria|Vienna|Europe|German|euro
poland|Warsaw|Europe|Polish|zloty
ireland|Dublin|Europe|English+Irish|euro
iceland|Reykjavik|Europe|Icelandic|krona
cuba|Havana|North America|Spanish|Cuban_peso
peru|Lima|South America|Spanish|sol
chile|Santiago|South America|Spanish|Chilean_peso
argentina|Buenos Aires|South America|Spanish|Argentine_peso
colombia|Bogota|South America|Spanish|Colombian_peso
kenya|Nairobi|Africa|Swahili+English|Kenyan_shilling
thailand|Bangkok|Asia|Thai|baht
vietnam|Hanoi|Asia|Vietnamese|dong
south korea|Seoul|Asia|Korean|won
australia|Canberra|Australia|English|Australian_dollar
new zealand|Wellington|the South Pacific|English+Maori|New_Zealand_dollar
england|London|Europe|English|pound
hungary|Budapest|Europe|Hungarian|forint
belgium|Brussels|Europe|Dutch+French|euro
iran|Tehran|Asia|Persian|rial
iraq|Baghdad|Asia|Arabic+Kurdish|Iraqi_dinar
turkey|Ankara|Europe and Asia|Turkish|lira
morocco|Rabat|Africa|Arabic+Berber|Moroccan_dirham
nepal|Kathmandu|Asia|Nepali|Nepalese_rupee
ukraine|Kyiv|Europe|Ukrainian|hryvnia
romania|Bucharest|Europe|Romanian|leu
croatia|Zagreb|Europe|Croatian|euro
ethiopia|Addis Ababa|Africa|Amharic+Oromo|birr
ghana|Accra|Africa|English+Akan|cedi
philippines|Manila|Asia|Filipino+English|Philippine_peso
jamaica|Kingston|North America|English+Patois|Jamaican_dollar
uruguay|Montevideo|South America|Spanish|Uruguayan_peso
jordan|Amman|Asia|Arabic|Jordanian_dinar
united states|Washington|North America|English+Spanish|dollar
netherlands|Amsterdam|Europe|Dutch|euro
switzerland|Bern|Europe|German+French|Swiss_franc
czech republic|Prague|Europe|Czech|koruna
scotland|Edinburgh|Europe|English+Scots|pound
wales|Cardiff|Europe|English+Welsh|pound
serbia|Belgrade|Europe|Serbian|Serbian_dinar
slovakia|Bratislava|Europe|Slovak|euro
slovenia|Ljubljana|Europe|Slovenian|euro
estonia|Tallinn|Europe|Estonian|euro
latvia|Riga|Europe|Latvian|euro
lithuania|Vilnius|Europe|Lithuanian|euro
albania|Tirana|Europe|Albanian|lek
malta|Valletta|Europe|Maltese+English|euro
saudi arabia|Riyadh|Asia|Arabic|riyal
qatar|Doha|Asia|Arabic|Qatari_riyal
oman|Muscat|Asia|Arabic|Omani_rial
pakistan|Islamabad|Asia|Urdu+Punjabi|Pakistani_rupee
bangladesh|Dhaka|Asia|Bengali|taka
indonesia|Jakarta|Asia|Indonesian|rupiah
mongolia|Ulaanbaatar|Asia|Mongolian|tugrik
laos|Vientiane|Asia|Lao|kip
venezuela|Caracas|South America|Spanish|bolivar
ecuador|Quito|South America|Spanish|US_dollar
paraguay|Asuncion|South America|Spanish+Guarani|guarani
costa rica|San Jose|North America|Spanish|colon
nigeria|Abuja|Africa|English+Hausa|naira
uganda|Kampala|Africa|English+Swahili|Ugandan_shilling
tanzania|Dodoma|Africa|Swahili+English|Tanzanian_shilling
senegal|Dakar|Africa|French+Wolof|CFA_franc
rwanda|Kigali|Africa|Kinyarwanda|Rwandan_franc
zambia|Lusaka|Africa|English+Bemba|kwacha
angola|Luanda|Africa|Portuguese|kwanza
botswana|Gaborone|Africa|English+Setswana|pula
libya|Tripoli|Africa|Arabic|Libyan_dinar
tunisia|Tunis|Africa|Arabic|Tunisian_dinar
algeria|Algiers|Africa|Arabic+Berber|Algerian_dinar
fiji|Suva|the South Pacific|English+Fijian|Fijian_dollar
""".split("\n") if line)
}
THE_COUNTRIES = {"united states", "netherlands", "czech republic", "philippines"}  # written with "the"
CAPITALS = {country: row[0] for country, row in COUNTRIES.items()}

OPPOSITE_PAIRS = [
    tuple(pair.split("/"))
    for pair in """
hot/cold big/small up/down left/right fast/slow happy/sad day/night light/dark open/closed high/low long/short
new/old good/bad wet/dry full/empty hard/soft rich/poor strong/weak early/late loud/quiet clean/dirty near/far
inside/outside push/pull win/lose start/stop love/hate buy/sell give/take easy/difficult thick/thin wide/narrow
deep/shallow safe/dangerous always/never more/less first/last true/false front/back sweet/sour smooth/rough
north/south east/west in/out yes/no over/under
""".split()
]
OPPOSITES = {a: b for a, b in OPPOSITE_PAIRS} | {b: a for a, b in OPPOSITE_PAIRS}

SOUNDS = {
    "dog": "woof", "cat": "meow", "cow": "moo", "sheep": "baa", "pig": "oink", "duck": "quack", "lion": "roar",
    "snake": "hiss", "bee": "buzz", "frog": "ribbit", "horse": "neigh", "owl": "hoot", "wolf": "howl",
}
LEGS = {
    "spider": 8, "ant": 6, "bee": 6, "butterfly": 6, "ladybug": 6, "dog": 4, "cat": 4, "horse": 4, "cow": 4,
    "elephant": 4, "frog": 4, "chicken": 2, "duck": 2, "penguin": 2, "snake": 0,
}
COLOURS_OF = {
    "banana": "yellow", "strawberry": "red", "lemon": "yellow", "tomato": "red", "carrot": "orange",
    "pumpkin": "orange", "flamingo": "pink", "fire truck": "red", "snowman": "white", "crow": "black",
    "leaf": "green", "polar bear": "white",
}
TIME_UNITS = {  # question stem -> answer
    "days are in a week": "There are 7 days in a week.",
    "hours are in a day": "There are 24 hours in a day.",
    "minutes are in an hour": "There are 60 minutes in an hour.",
    "seconds are in a minute": "There are 60 seconds in a minute.",
    "months are in a year": "There are 12 months in a year.",
    "days are in a year": "There are 365 days in a year.",
    "days are in a leap year": "There are 366 days in a leap year.",
    "weeks are in a year": "There are about 52 weeks in a year.",
    "years are in a decade": "There are 10 years in a decade.",
    "years are in a century": "There are 100 years in a century.",
    "seconds are in an hour": "There are 3600 seconds in an hour.",
    "days are in february": "February has 28 days, or 29 in a leap year.",
}
PLANETS = [  # (questions, answer)
    (["which planet is closest to the sun", "what is the closest planet to the sun"],
     "Mercury is the closest planet to the Sun."),
    (["what is the largest planet", "which is the biggest planet"], "Jupiter is the largest planet."),
    (["what is the smallest planet", "which is the smallest planet"], "Mercury is the smallest planet."),
    (["which planet is the hottest", "what is the hottest planet"], "Venus is the hottest planet."),
    (["which planet is called the red planet", "what is the red planet"], "Mars is called the red planet."),
    (["which planet has big rings", "which planet is famous for its rings"], "Saturn is famous for its big rings."),
    (["which planet is farthest from the sun", "what is the farthest planet"],
     "Neptune is the farthest planet from the Sun."),
    (["what planet do we live on", "which planet are we on"], "We live on Earth."),
    (["how many planets are there", "how many planets are in the solar system"],
     "There are 8 planets in our solar system."),
    (["what is the second planet from the sun"], "Venus is the second planet from the Sun."),
    (["what is the third planet from the sun"], "Earth is the third planet from the Sun."),
]
PHRASES = {
    "spanish": {"hello": "hola", "thank you": "gracias", "goodbye": "adios"},
    "french": {"hello": "bonjour", "thank you": "merci", "goodbye": "au revoir"},
    "german": {"hello": "hallo", "thank you": "danke", "goodbye": "auf wiedersehen"},
    "italian": {"hello": "ciao", "thank you": "grazie", "goodbye": "arrivederci"},
}


fact_table(
    "facts.capital",
    [([q for n in ([c, f"the {c}"] if c in THE_COUNTRIES else [c])
       for q in (f"what is the capital of {n}", f"what's the capital of {n}", f"capital of {n}",
                 f"what is {n}'s capital", f"which city is the capital of {n}")],
      f"The capital of {'the ' if c in THE_COUNTRIES else ''}{title_case(c)} is {k}.") for c, k in CAPITALS.items()],
    weight=3.5, examples=("What is the capital of France?", "Capital of Japan?"),
)
fact_table(
    "facts.opposite",
    [([f"what is the opposite of {w}", f"what's the opposite of {w}", f"opposite of {w}",
       f"give me the opposite of {w}"], f"The opposite of {w} is {o}.") for w, o in OPPOSITES.items()],
    weight=2.0, examples=("What is the opposite of hot?",),
)
fact_table(
    "facts.sound",
    [([f"what sound does {article(a)} {a} make", f"what does {article(a)} {a} say",
       f"what noise does {article(a)} {a} make"], f"{article(a).capitalize()} {a} says {s}.") for a, s in SOUNDS.items()],
    weight=0.6, examples=("What sound does a cow make?",),
)
fact_table(
    "facts.legs",
    [([f"how many legs does {article(a)} {a} have", f"how many legs has {article(a)} {a}",
       f"legs on {article(a)} {a}"],
      f"{article(a).capitalize()} {a} has {n} legs." if n else f"{article(a).capitalize()} {a} has no legs.")
     for a, n in LEGS.items()],
    weight=0.6, examples=("How many legs does a spider have?",),
)
fact_table(
    "facts.color",
    [([f"what color is {article(t)} {t}", f"what colour is {article(t)} {t}", f"what is the color of {article(t)} {t}"],
      f"{article(t).capitalize()} {t} is {c}.") for t, c in COLOURS_OF.items()]
    + [([f"what color is {t}", f"what colour is {t}", f"what is the color of {t}"], f"{t.capitalize()} is {c}.")
       for t, c in [("the sky", "blue"), ("grass", "green"), ("snow", "white"), ("blood", "red"), ("coal", "black")]],
    weight=0.6, examples=("What color is a banana?",),
)
fact_table(
    "facts.time",
    [([f"how many {stem}", "how many " + stem.replace(" are in ", " in ")], a) for stem, a in TIME_UNITS.items()],
    weight=0.7, examples=("How many days are in a week?",),
)
fact_table("facts.planet", PLANETS, weight=0.6, examples=("Which planet is closest to the Sun?",))
fact_table(
    "facts.language",
    [([f"how do you say {p} in {lang}", f"what is {p} in {lang}", f"{p} in {lang}", f"say {p} in {lang}"],
      f"{p.capitalize()} in {lang.capitalize()} is {word}.")
     for lang, phrases in PHRASES.items() for p, word in phrases.items()],
    weight=0.7, examples=("How do you say hello in Spanish?",),
)

_OTHER_COUNTRIES = """
bhutan yemen mali togo benin samoa tonga cyprus armenia moldova bolivia guyana suriname honduras panama gabon
namibia malawi eritrea somalia sudan
""".split()


def _unknown_country(r: random.Random) -> str:
    if r.random() < 0.3:
        return r.choice(_OTHER_COUNTRIES)
    syllables = "".join(r.choice("bdfgklmnprstvz") + r.choice("aeiou") for _ in range(r.randint(1, 3)))
    name = syllables + r.choice(["ia", "land", "stan", "nia", "via", "ka", "ovia", "ubia"])
    return name if name not in CAPITALS else "zubrowka"


@skill("facts.capital_unknown", weight=0.8, examples=("What is the capital of Zubrowka?",))
def _capital_unknown(rng, split):
    country = draw(rng, split, _unknown_country)
    frame = rng.choice(["what is the capital of {}", "what's the capital of {}", "capital of {}",
                        "which city is the capital of {}"])
    return Sample("facts.capital_unknown", decorate(rng, frame.format(country), "question"),
                  say(f"I don't know the capital of {title_case(country)}."),
                  background_mem(rng, split), background_calc(rng), work=not_known(country))


_NO_OPPOSITE = [w for w in WORDS if w not in OPPOSITES and w not in RESERVED]


@skill("facts.opposite_unknown", weight=0.8, examples=("What is the opposite of pencil?",))
def _opposite_unknown(rng, split):
    word = pick(rng, _NO_OPPOSITE, split)
    frame = rng.choice(["what is the opposite of {}", "what's the opposite of {}", "opposite of {}",
                        "give me the opposite of {}"])
    return Sample("facts.opposite_unknown", decorate(rng, frame.format(word), "question"),
                  say(f"I don't know the opposite of {word}."), background_mem(rng, split), background_calc(rng),
                  work=not_known(word))


# ----------------------------------------------------------------------------
# fun.*
# ----------------------------------------------------------------------------

JOKES = [
    "Why did the computer go to the doctor? It had a virus.",
    "Why was the math book sad? It had too many problems.",
    "What do you call a sleeping dinosaur? A dino-snore.",
    "Why don't eggs tell jokes? They'd crack each other up.",
    "What do you call a fish with no eyes? A fsh.",
    "Why did the banana go to the doctor? It wasn't peeling well.",
    "What did the zero say to the eight? Nice belt!",
    "Why can't a bicycle stand up on its own? It's two tired.",
    "What do you call cheese that isn't yours? Nacho cheese.",
    "Why did the scarecrow win a prize? He was outstanding in his field.",
    "What kind of tree fits in your hand? A palm tree.",
    "Why did the robot take a nap? It needed to recharge.",
    "What did one wall say to the other? Meet you at the corner!",
    "What do you call a bear with no teeth? A gummy bear.",
    "How does the ocean say hello? It waves.",
    "What has hands but can't clap? A clock.",
]
FUN_FACTS = [
    "Octopuses have three hearts and blue blood.",
    "A group of flamingos is called a flamboyance.",
    "Bananas are berries, but strawberries are not.",
    "Sharks have been around longer than trees.",
    "A day on Venus is longer than its year.",
    "Sea otters sometimes hold hands while they sleep.",
    "The Eiffel Tower grows a little taller on hot days.",
    "Hummingbirds can fly backwards.",
    "Butterflies taste with their feet.",
    "Sunlight takes about 8 minutes to reach Earth.",
    "The unicorn is the national animal of Scotland.",
    "All the other planets could fit inside Jupiter.",
    "Wombats make cube-shaped droppings.",
]
canned(
    "fun.joke",
    ["tell me a joke", "joke", "tell a joke", "make me laugh", "say something funny", "tell me another joke",
     "got any jokes", "do you know any jokes", "another joke", "one more joke", "tell me one more"],
    JOKES, weight=1.0, kind="command", examples=("Tell me a joke",),
)
canned(
    "fun.fact",
    ["tell me a fun fact", "fun fact", "tell me a fact", "give me a fun fact", "tell me something interesting",
     "share a fact"],
    FUN_FACTS, weight=0.8, kind="command", examples=("Tell me a fun fact",),
)

_ADJECTIVES = ["brave", "tiny", "sleepy", "curious", "clever", "gentle", "happy", "shy", "kind", "friendly",
               "quiet", "merry", "little", "jolly", "lucky", "sneaky"]
_PLACES = ["near a quiet lake", "in a tall tower", "by the sea", "in a deep forest", "on a green hill",
           "in a busy town", "under an old bridge", "in a cozy cave"]
_OBJECTS = ["a golden key", "a magic map", "a lost kitten", "a shiny coin", "a blue feather", "a tiny door",
            "a silver bell", "a warm pie"]
_ENDINGS = ["From then on, {name} was never lonely again.", "{name} shared it with everyone. The end.",
            "It led {name} to a brand new friend.", "That night, {name} had the best dream ever.",
            "After that, every day felt like an adventure."]
_TOPICS = sorted(set(ANIMALS) | {"dragon", "robot", "wizard", "knight", "pirate", "princess", "giant", "witch",
                                 "fairy", "alien", "monster", "ninja", "king", "queen", "farmer", "baker"})


def _alternatives(options) -> str:
    return "(?:" + "|".join(regex_literal(o) for o in options) + ")"


def _story(rng: random.Random, hero: str | None) -> tuple[str, str]:
    """A story and the pattern that matches every story of the same shape."""
    animal = hero or rng.choice(ANIMALS)
    name = rng.choice(NAMES).capitalize()
    text = (f"Once a {rng.choice(_ADJECTIVES)} {animal} named {name} lived {rng.choice(_PLACES)}. "
            f"One day {name} found {rng.choice(_OBJECTS)}. {rng.choice(_ENDINGS).format(name=name)}")
    endings = "|".join(regex_literal(e.format(name="~")).replace("~", "\\1") for e in _ENDINGS)
    pattern = (f"Once a {_alternatives(_ADJECTIVES)} {regex_literal(hero) if hero else _alternatives(ANIMALS)} "
               f"named ([A-Z][a-z]+) lived {_alternatives(_PLACES)}\\. "
               f"One day \\1 found {_alternatives(_OBJECTS)}\\. (?:{endings})<eot>")
    return text, pattern


@skill("fun.story", weight=0.6, examples=("Tell me a story",), canned=True)
def _any_story(rng, split):
    users = ["tell me a story", "tell a story", "story time", "tell me a short story", "write me a story"]
    text, pattern = _story(rng, None)
    return Sample("fun.story", decorate(rng, rng.choice(users), "command"), say(text),
                  background_mem(rng, split)[:2], background_calc(rng), pattern=pattern)


@skill("fun.story_about", weight=0.9, examples=("Tell me a story about a dragon",))
def _story_about(rng, split):
    topic = pick(rng, _TOPICS, split)
    frame = rng.choice(["tell me a story about {} {}", "story about {} {}", "write a short story about {} {}",
                        "tell me a story about the {1}"])
    text, pattern = _story(rng, topic)
    return Sample("fun.story_about", decorate(rng, frame.format(article(topic), topic), "command"), say(text),
                  background_mem(rng, split)[:2], background_calc(rng), pattern=pattern)
