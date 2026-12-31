"""History, space and countries (history.*, space.*, country.*): facts that are true and uncontroversial.

Each line of a table is ``question ; other wording => answer``. Weights are roughly percentages of all samples.
"""

from __future__ import annotations

from ..memory import title_case
from .kit import fact_table, parse_facts
from .knowledge import COUNTRIES, THE_COUNTRIES

HISTORY = parse_facts("""
who was the first person on the moon ; who was the first person to walk on the moon ; who walked on the moon first => Neil Armstrong was the first person to walk on the Moon, in 1969.
when did people first land on the moon ; what year was the moon landing ; when was the moon landing => People first landed on the Moon in 1969.
who was the first person in space ; who went to space first => Yuri Gagarin was the first person in space, in 1961.
who was the first woman in space => Valentina Tereshkova was the first woman in space, in 1963.
who was the first president of the united states ; who was the first us president ; who was the first american president => George Washington was the first president of the United States.
who was george washington => George Washington was the first president of the United States.
who was abraham lincoln ; who was lincoln => Abraham Lincoln was the US president who helped end slavery in America.
who was martin luther king ; who was martin luther king jr => Martin Luther King Jr. led peaceful marches for equal rights in America.
who was rosa parks => Rosa Parks refused to give up her bus seat and helped start a fight for equal rights.
who was nelson mandela => Nelson Mandela helped end apartheid and became president of South Africa.
who was gandhi ; who was mahatma gandhi => Gandhi led India to independence with peaceful protest.
who was cleopatra => Cleopatra was a queen of ancient Egypt.
who was tutankhamun ; who was king tut => Tutankhamun was a young king of ancient Egypt with a famous gold mask.
what is a pharaoh ; what was a pharaoh => A pharaoh was a ruler of ancient Egypt.
who built the pyramids ; who made the pyramids => The ancient Egyptians built the pyramids of Egypt.
how old are the pyramids ; when were the pyramids built => The great pyramids of Egypt are about 4500 years old.
why were the pyramids built ; what were the pyramids for => The pyramids were built as tombs for the kings of Egypt.
what is a mummy ; what was a mummy => A mummy is a body that was dried and wrapped so it would last.
what are hieroglyphs ; what is a hieroglyph => Hieroglyphs are the picture writing of ancient Egypt.
who was julius caesar => Julius Caesar was a famous Roman general and leader.
who were the romans => The Romans built a huge empire around the Mediterranean Sea, with roads, baths and arenas.
what was the colosseum ; what is the colosseum => The Colosseum is a huge arena in Rome where gladiators fought.
what was a gladiator ; what is a gladiator => A gladiator was a fighter in the arenas of ancient Rome.
when did rome fall ; when did the roman empire fall => The western Roman Empire fell in the year 476.
who were the vikings => The Vikings were sailors and raiders from Norway, Sweden and Denmark.
who were the aztecs => The Aztecs built a great empire in Mexico about 600 years ago.
who were the incas ; who were the inca => The Incas built a great empire in the mountains of South America.
who were the maya ; who were the mayans => The Maya built cities and pyramids in Central America.
where did the olympics start ; who started the olympics ; who invented the olympics => The Olympics started in ancient Greece.
when were the first olympics ; when did the olympics start => The first known Olympics were in 776 BC, in Greece.
who was alexander the great => Alexander the Great was a king who built a huge empire from Greece to India.
what was the trojan horse => The Trojan Horse is a story about soldiers who hid inside a wooden horse.
who was genghis khan => Genghis Khan started the Mongol Empire, one of the largest empires ever.
who was marco polo => Marco Polo was a traveler from Venice who wrote about his trip to China.
who built the great wall of china ; why was the great wall of china built => Chinese emperors built the Great Wall to keep out attackers.
who was christopher columbus ; who was columbus => Christopher Columbus sailed from Spain to the Americas in 1492.
when did columbus sail to america ; what happened in 1492 => Columbus sailed to the Americas in 1492.
who was the first to sail around the world ; whose ship first sailed around the world => Magellan's crew was the first to sail around the world, in 1522.
who was leonardo da vinci => Leonardo da Vinci was an artist and inventor who painted the Mona Lisa.
who painted the mona lisa => Leonardo da Vinci painted the Mona Lisa.
who was william shakespeare ; who was shakespeare => William Shakespeare was an English writer of famous plays.
who wrote romeo and juliet ; who wrote hamlet => William Shakespeare wrote it.
who was isaac newton ; who was newton => Isaac Newton was a scientist who explained gravity.
who was galileo => Galileo was a scientist who used a telescope to study the sky.
who was albert einstein ; who was einstein => Albert Einstein was a scientist famous for his theory of relativity.
who was marie curie => Marie Curie was a scientist who studied radioactivity and won two Nobel Prizes.
who was charles darwin ; who was darwin => Charles Darwin was a scientist who explained evolution.
who was ada lovelace => Ada Lovelace wrote one of the first computer programs, in the 1840s.
who was alan turing => Alan Turing was a computer pioneer who helped break secret codes in World War 2.
who invented the telephone => Alexander Graham Bell got the first patent for the telephone, in 1876.
who invented the light bulb => Thomas Edison made one of the first light bulbs that worked well, in 1879.
who invented the airplane ; who made the first airplane => The Wright brothers flew the first airplane in 1903.
when was the first airplane flight ; when did the first airplane fly ; what happened in 1903 => The first airplane flight was in 1903.
who invented the printing press => Johannes Gutenberg built his famous printing press in Europe around 1440.
who invented the world wide web ; who invented the web => Tim Berners-Lee invented the World Wide Web in 1989.
who invented paper ; where was paper invented => Paper was invented in China about 2000 years ago.
who was amelia earhart => Amelia Earhart was the first woman to fly alone across the Atlantic Ocean.
who was the first to climb mount everest ; who climbed mount everest first ; who was the first person to climb everest => Edmund Hillary and Tenzing Norgay were the first to reach the top of Everest, in 1953.
when did world war 1 start ; when did the first world war start ; what happened in 1914 => World War 1 started in 1914.
when did world war 1 end ; when did the first world war end ; what happened in 1918 => World War 1 ended in 1918.
when did world war 2 start ; when did the second world war start ; what happened in 1939 => World War 2 started in 1939.
when did world war 2 end ; when did the second world war end ; what happened in 1945 => World War 2 ended in 1945.
who won world war 2 => The Allies won World War 2, including Britain, America and the Soviet Union.
when did the titanic sink ; what happened in 1912 => The Titanic sank in 1912.
what was the titanic ; why did the titanic sink => The Titanic was a huge ship that hit an iceberg and sank.
when did america become independent ; when was the declaration of independence ; what happened in 1776 => America declared independence in 1776.
when did the french revolution start ; what happened in 1789 => The French Revolution started in 1789.
who was napoleon => Napoleon was a French general who became emperor of France.
when did the berlin wall fall ; what happened in 1989 => The Berlin Wall fell in 1989.
what happened in 1969 => People walked on the Moon for the first time in 1969.
what happened in 1066 ; when was the battle of hastings => In 1066 William the Conqueror won the Battle of Hastings and became king of England.
who was queen victoria => Queen Victoria ruled Britain for more than 63 years.
who was joan of arc => Joan of Arc was a teenager who led French soldiers about 600 years ago.
what were the middle ages ; when were the middle ages => The Middle Ages were the time in Europe from about 500 to 1500.
what was the stone age => The Stone Age was the long time when people made tools from stone.
what was the renaissance => The Renaissance was a time of new art and ideas in Europe, starting about 600 years ago.
what was the industrial revolution => The Industrial Revolution was when machines and factories changed how people worked.
what was the cold war => The Cold War was a long standoff between the United States and the Soviet Union.
what is history => History is the story of what people did in the past.
what killed the dinosaurs ; how did the dinosaurs die ; why did the dinosaurs die => A giant asteroid hit Earth and most dinosaurs died out.
when did the dinosaurs die ; how long ago did the dinosaurs live ; when did dinosaurs die out => The dinosaurs died out about 66 million years ago.
who was anne frank => Anne Frank was a Jewish girl who wrote a famous diary while hiding in World War 2.
""")

SPACE = parse_facts("""
how far is the moon ; how far away is the moon ; how far is the moon from earth => The Moon is about 384,000 kilometers away.
how far is the sun ; how far away is the sun ; how far is the sun from earth => The Sun is about 150 million kilometers away.
how hot is the sun => The surface of the Sun is about 5,500 degrees Celsius.
how big is the sun => The Sun is so big that about one million Earths could fit inside.
how old is the sun => The Sun is about 4.6 billion years old.
how old is the earth ; how old is earth => Earth is about 4.5 billion years old.
how old is the universe => The universe is about 13.8 billion years old.
is the sun a star ; is the sun a planet ; what kind of thing is the sun => The Sun is a star.
what is a galaxy => A galaxy is a huge group of stars, gas and dust.
what is the milky way ; what galaxy do we live in ; which galaxy are we in => The Milky Way is the galaxy we live in.
what is a black hole => A black hole is a place where gravity is so strong that even light can't escape.
what is a comet => A comet is a ball of ice and dust that grows a tail near the Sun.
what is an asteroid => An asteroid is a big rock that goes around the Sun.
what is a meteor ; what is a shooting star => A shooting star is a small space rock burning up in the air.
what is a meteorite => A meteorite is a space rock that lands on the ground.
what is the solar system => The solar system is the Sun and everything that goes around it.
what is an orbit => An orbit is the path of one thing around another in space.
what is gravity => Gravity is the pull that keeps us on the ground and planets around the Sun.
what is an eclipse => An eclipse is when the Moon, Earth and Sun line up and one hides another.
what is a solar eclipse => In a solar eclipse the Moon blocks the light of the Sun.
what is a lunar eclipse => In a lunar eclipse the Moon moves through Earth's shadow.
what is a light year => A light year is how far light goes in one year.
what is a supernova => A supernova is the huge explosion of a star.
what is a nebula => A nebula is a giant cloud of gas and dust in space.
what is a satellite => A satellite is something that goes around a planet, like the Moon or a machine.
what is the universe => The universe is everything there is: all space, stars and planets.
what is the big bang ; how did the universe start => The Big Bang is the start of the universe, when it began to spread out.
what is an astronaut ; who goes to space => An astronaut is a person who travels to space.
what is the international space station ; what is the space station => The space station is a home and lab for astronauts that circles Earth.
what is nasa => NASA is the space agency of the United States.
what is space => Space is everything beyond Earth's air. It is dark, cold and almost empty.
is there air in space ; can you breathe in space => There is no air to breathe in space.
is there sound in space ; can you hear in space => Sound can't travel through empty space.
why is the sky blue => The air spreads blue light from the Sun more than other colors.
why does the moon change shape ; why does the moon shine => The Moon shines with sunlight, and we see different parts lit up.
how long does the moon take to go around earth ; how long does the moon take to orbit earth => The Moon takes about 27 days to go around Earth.
how long does earth take to go around the sun ; how long does it take earth to orbit the sun => Earth takes about 365 days to go around the Sun.
why do we have day and night ; what makes day and night => Earth spins, so we turn toward the Sun and away from it.
why do we have seasons ; what makes the seasons => Earth is tilted, so each half gets more sunlight for part of the year.
what is the closest star to earth ; what is the nearest star => The Sun is the closest star to Earth.
what is the closest star after the sun ; what is proxima centauri => Proxima Centauri is the closest star after the Sun.
is pluto a planet ; what is pluto => Pluto is a dwarf planet.
why is mars red => Mars is red because of rust in its soil.
which planet has the most moons ; what planet has the most moons => Saturn has the most moons of any planet.
how many moons does earth have => Earth has 1 moon.
how many moons does mars have => Mars has 2 moons.
how many moons does venus have ; how many moons does mercury have => It has no moons.
is there life on mars ; are there aliens ; is there life in space => Nobody has found life beyond Earth yet.
how many people have walked on the moon => 12 people have walked on the Moon.
what is the biggest volcano in space ; what is olympus mons => Olympus Mons on Mars is the tallest volcano we know of.
what is the great red spot => The Great Red Spot is a giant storm on Jupiter.
what was the first satellite ; what was sputnik => Sputnik was the first satellite, launched in 1957.
what does a telescope do ; how do we see far into space => A telescope makes faraway things look closer.
which planets are made of gas ; what are the gas giants => Jupiter and Saturn are the gas giants.
which planets are rocky ; what are the rocky planets => Mercury, Venus, Earth and Mars are the rocky planets.
name the planets ; what are the planets ; list the planets ; what are the names of the planets => Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus and Neptune.
can anything go faster than light ; what is the fastest thing in the universe => Nothing travels through space faster than light.
how fast is light ; what is the speed of light => Light goes about 300,000 kilometers every second.
what is the first planet from the sun => Mercury is the first planet from the Sun.
what is the fourth planet from the sun => Mars is the fourth planet from the Sun.
what is the fifth planet from the sun => Jupiter is the fifth planet from the Sun.
what is the sixth planet from the sun => Saturn is the sixth planet from the Sun.
what is the seventh planet from the sun => Uranus is the seventh planet from the Sun.
what is the eighth planet from the sun ; what is the last planet from the sun => Neptune is the eighth planet from the Sun.
tell me about mercury => Mercury is the smallest planet and the closest to the Sun.
tell me about venus => Venus is the hottest planet, with thick clouds.
tell me about earth => Earth is our home and the only planet known to have life.
tell me about mars => Mars is a cold red planet with the tallest volcano we know of.
tell me about jupiter => Jupiter is the largest planet, with a giant red storm.
tell me about saturn => Saturn is a gas giant with big bright rings of ice and rock.
tell me about uranus => Uranus is a cold blue-green planet that spins on its side.
tell me about neptune => Neptune is a cold, dark, windy planet, the farthest from the Sun.
""")

WORLD = parse_facts("""
what is the biggest country ; what is the largest country ; which country is the biggest => Russia is the biggest country in the world.
what is the smallest country ; which country is the smallest => Vatican City is the smallest country in the world.
which country has the most people ; what country has the most people => India has the most people of any country.
how many continents are there ; name the continents ; what are the continents => There are 7 continents: Africa, Antarctica, Asia, Australia, Europe, North America and South America.
what is the biggest continent ; what is the largest continent => Asia is the biggest continent.
what is the smallest continent => Australia is the smallest continent.
what is the coldest continent => Antarctica is the coldest continent.
how many oceans are there ; what are the oceans ; name the oceans => There are 5 oceans: Pacific, Atlantic, Indian, Southern and Arctic.
what is the biggest ocean ; what is the largest ocean => The Pacific is the biggest ocean.
what is the longest river ; what is the longest river in the world => The Nile is usually called the longest river in the world.
what is the tallest mountain ; what is the highest mountain => Mount Everest is the highest mountain in the world.
where is mount everest => Mount Everest is between Nepal and China.
what is the biggest desert ; what is the largest hot desert => The Sahara in Africa is the biggest hot desert.
where is the eiffel tower => The Eiffel Tower is in Paris, France.
where is the great wall => The Great Wall is in China.
where are the pyramids => The great pyramids are in Egypt.
where is the taj mahal => The Taj Mahal is in India.
where is the statue of liberty => The Statue of Liberty is in New York, in the United States.
where is big ben => Big Ben is in London, England.
where is machu picchu => Machu Picchu is in Peru.
where is the colosseum => The Colosseum is in Rome, Italy.
what is a continent => A continent is one of the biggest pieces of land on Earth.
what is a capital city => A capital city is the city where a country's government works.
how many countries are there ; how many countries are there in the world ; how many countries are in the world => There are about 195 countries in the world.
""")

fact_table("history.fact", HISTORY, weight=8.0, examples=("Who was Cleopatra?", "When did World War 2 end?"))
fact_table("space.fact", SPACE, weight=7.0, examples=("What is a black hole?", "How far is the moon?"))
fact_table("country.world", WORLD, weight=2.5, examples=("What is the biggest country?",))


def _the(country: str) -> str:
    return f"the {country}" if country in THE_COUNTRIES else country


def _The(country: str) -> str:
    return f"the {title_case(country)}" if country in THE_COUNTRIES else title_case(country)


def _start(text: str) -> str:
    return text[0].upper() + text[1:]


def _in(place: str) -> str:
    return place.replace("_", " ")


_WHERE, _LANGUAGE, _MONEY, _ABOUT, _REVERSE = [], [], [], [], []
for _c, (_city, _place, _tongue, _coin) in COUNTRIES.items():
    _n, _N, _p = _the(_c), _The(_c), _in(_place)
    _t = " and ".join(_tongue.replace("_", " ").split("+"))
    _WHERE.append(([f"where is {_n}", f"what continent is {_n} in", f"which continent is {_n} in", f"where can i find {_n}"],
                   _start(f"{_N} is in {_p}.")))
    _LANGUAGE.append(([f"what language do they speak in {_n}", f"what do people speak in {_n}",
                       f"what is the language of {_n}", f"which language is spoken in {_n}"],
                      f"In {_N} many people speak {_t}."))
    _MONEY.append(([f"what money do they use in {_n}", f"what is the currency of {_n}", f"what currency does {_n} use",
                    f"what is the money in {_n}"], _start(f"{_N} uses the {_coin.replace('_', ' ')}.")))
    _ABOUT.append(([f"tell me about {_n}", f"what do you know about {_n}", f"describe {_n}"],
                   _start(f"{_N} is a country in {_p}. Its capital is {_city}, and many people there speak {_t}.")))
    if _city.lower() not in COUNTRIES:
        _REVERSE.append(([f"what country is {_city.lower()} in", f"which country is {_city.lower()} in",
                          f"{_city.lower()} is the capital of what country", f"where is {_city.lower()}"],
                         f"{_city} is the capital of {_N}."))

fact_table("country.where", _WHERE, weight=2.0, examples=("What continent is Kenya in?",))
fact_table("country.language", _LANGUAGE, weight=2.5, examples=("What language do they speak in Brazil?",))
fact_table("country.money", _MONEY, weight=2.5, examples=("What money do they use in Japan?",))
fact_table("country.about", _ABOUT, weight=3.0, examples=("Tell me about France",))
fact_table("country.city", _REVERSE, weight=2.0, examples=("What country is Lisbon in?",))
