"""Word pools shared by all skill families.

Everything in this module is lowercase ASCII, exactly as it would appear in a
normalized user message. Skills draw from the pools with ``core.pick`` and
``core.rand_word``, which honour the train/eval split (``core.is_heldout``).

* ``NAMES``, ``CITIES``, ``JOBS``, ``PET_NAMES``, ``COLORS``, ``FOODS``, ``HOBBIES`` hold values for
  the notebook keys (the eighth key, ``age``, is a number). In canonical form
  (``core.canonical``) every item is a valid notebook value of at most 24 characters.
* ``ANIMALS`` and ``OBJECTS`` are for stories and word problems.
* ``FEELINGS`` is what a user may say after "i'm" without it being a name.
* ``WORDS`` is the dictionary behind ``core.rand_word``.
* ``RESERVED`` is the vocabulary that ``core.rand_word`` never returns.

Invariants (enforced by ``py/tests/test_curriculum_core.py``): no pool has duplicates;
``NAMES`` shares no item with any other pool, with ``WORDS`` or with ``RESERVED``;
``PET_NAMES`` shares no item with ``FEELINGS`` or ``RESERVED``; ``WORDS`` shares no item with
``RESERVED``; and every pool has both held-out and non-held-out items.
"""

from __future__ import annotations


def _words(text: str) -> tuple[str, ...]:
    """A pool of single words, written as whitespace-separated text."""
    return tuple(text.split())


def _items(text: str) -> tuple[str, ...]:
    """A pool whose items may contain a space, written as comma-separated text."""
    return tuple(" ".join(item.split()) for item in text.split(",") if item.strip())


# First names from many languages, 2-10 letters. None of them is a common English word, a feeling,
# a color, an animal or a city, so "i'm X" with a name is never ambiguous.
NAMES = _words(
    """
    aarav abdul abena adaeze adam aditi aditya adjoa agnieszka ahanu ahmed aiko aino akash akemi
    akira akua alan alba albert alejandro alessia alex alfred ali alice alicia alma alvaro amal
    amanda amara amelia amelie amina amir amit amy ana anan ananya anders andrea andrei andres
    andrew angela anh anil anita anjali anke anna anouk anthony antoine antonio anwar aoife
    arash arjun arnav aroha arthit arthur arturo asha ashley astrid asuka attila aurora ayo ayse
    ayu ayumi aziz babak baptiste baraka barbara bashir beatriz bela ben benjamin bilal binh
    bjorn bo bogdan bram brenda brian bronwen bruce bruna bruno budi burak camila camille carla
    carlos carmen catalina catherine cecilia celine cem cesar chantal charles chen chiara chidi
    chinwe chioma chloe christina cian ciara citlali claire clara colette colin connor cristina
    cyrus daan dagny daiki dalia dan daniel daniela darius david dayo deborah deepak deniz
    dennis devi dewi dhruv diana diego dieter dimitri dina divya dmitri dolores donald dorothy
    douglas dragan duc dylan ed eduardo edward eero efua ekow eleanor elena eleni elias elif
    elijah elizabeth ella ellen elodie emeka emi emilio emily emine emma emre enrique enzo eric
    erik erin esi esteban eszter ethan etienne eugene eva evelyn ewa fabio fadi farah farid
    fatima felipe felix femi femke fernanda fernando fiona folake frances francesco francisco
    francois franz freya fritz gabriel gabriela gareth gary gaurav genevieve george gerald
    gerard gianni ginevra giorgos giovanni giselle gita giulia gloria gonzalo goran gordon
    gregory greta guadalupe guillermo gunnar gwen habib hadi hakon hala hamza hana hanh hanna
    hannah hans harish harold haruka haruto hassan hector heidi heinz helen helga henri henrik
    henry hikaru hiro hiroshi hoa howard huda hugo hui huong hussein ian ibrahim idris ife
    ignacio igor ilmari imani imran indah indira ines ingrid inti ioana isaac isabel isabella
    ishaan istvan itzel ivan jabari jacob jacques jakub jamal james jamila jan jane janet jason
    javier jeffrey jelena jennifer jeremy jessica jiho jim jimena jing jiwoo jo joan joao
    joaquin joel johan john jomo jonas jonathan jorge jose joseph joshua juan juana judith jules
    julia julian julie julio jun jurgen justin kagiso kaisa kaito kalani kamau kanya kaori
    kareem karen karim karin karl kasia katarina katherine kathleen katya kaveh kavya kazuki
    keanu keiko keith kelly kenji kenneth kenta kerem kevin khalid khanh kian kimberly kiran
    kiri klaus kofi kostas krishna kwabena kwame kwesi kyle laila lakshmi lan larissa larry lars
    laszlo lata laura lauren laurent lawrence layla lea leah lei leif leila leilani lena leon
    leonard leonardo lerato leticia li liam lin lina linda ling linh linnea lisa logan lorena
    lorenzo lotte louis luc luca lucas lucia lucy luis luisa luiza luka lukas luke madison magda
    magnus mahmoud mai makena makoa malee malia malik manaia mandla manish manon manuel marcio
    marco marcos marcus marek margaret margot maria mariam mariana marie marilyn mario mark
    marta martha martin mary mateo mathieu matias matteo matthew matthias mbali meera megan
    mehmet mei mele melissa mercedes michael michelle miguel mihai mikhail miki mikko milos mina
    ming minh minho minjun misaki miyu mohamed mohan mona monica murat mustafa nabil nadia naima
    nalani naledi nanami nancy naoki naoko nasser natalia natalie natasha nathan navid nayeli
    neema neha neil ngoc ngozi nia niamh nicholas nicolas nicole nikau nikhil niko nikola
    nikolai nils ning nisha nkechi nnamdi noah noe noor nora nour obinna odette oisin ola olaf
    olga oliver olivia oluchi olumide omar omari oscar osman otieno otto owen pablo pamela paola
    paolo parisa pascal patricia patrick paul paula pavel pedro petar peter philip phuong pierre
    pieter pilar piotr pooja pradeep priya putri qiang quang rachel radu rafael rahul raj rajesh
    rakesh ralph ramesh ramon rani rania rashid raul ravi raymond rebecca reem remy ren renata
    reza rhys ricardo richard riko rima rin rizky robert roberto rocio rodrigo roger rohan
    ronald rosa roya ruben rui ruth ryan ryo saeed sakura salim salma sam samir samuel sanaa
    sandra sanjay sanna sanne saoirse sarah sarita sasha satoshi scott sean sebastian selim
    selin sem seojun sergei sergio shanti sharon shirin shota shreya sigrid silvia simon sinead
    siobhan sione sipho sita siti sofia somchai sophia soraya soren soyeon stephen steven stig
    sunhee sunil sunita suresh susan sven svetlana sylvie takashi takoda takumi tane tanvi tao
    tarek tariq tatiana tendai teresa tevita thabo thandi thanh thao theo theodore thiago thomas
    tiago tim timothy tolga tom tomas tomasz tomoko tove trang tuan tunde tuomas tyler ulf
    ulrich uma uzoma valentina valeria varun vera veronica vicente victor vijay vikram vincent
    vinh vivek vlad walter wanjiru wayan wayne wei wen william wiremu wolfgang xia ximena xin
    xiu xochitl yan yannis yara yash yasmin ying yolanda yong youssef yu yui yuki yun yuna yuri
    yusuf yuto yves yvette zachary zahra zaid zainab zeynep zhen zofia zola zoran zsofia zuri
    """
)

# Names people give their pets (single words).
PET_NAMES = _words(
    """
    ace arrow aspen bagel bailey bandit bear bella biscuit blaze blue boba bolt boots brownie
    bubbles buddy bunny caramel charlie chase chili cloud clover coco cocoa comet cookie cooper
    cupcake dash diesel dory duke dumpling dusty fido flash fluffy fudge ginger gizmo goose
    hachi honey jasper juniper kiki kiwi latte loki lola luna mango maple maru milo miso misty
    mittens mocha mochi momo moose muffin nacho nala nemo noodle nori nova nugget onyx opal oreo
    pancake patches peanut pearl pebbles pepper pickles pixel polly poppy pretzel pudding
    pumpkin rex rocket rocky rosie rover rusty sadie salsa scout shadow simba smokey snoopy
    snowball socks sparky spot storm stormy sugar sunny taco taro teddy thunder tigger toffee
    tofu tucker turbo tweety waffles whiskers willow wonton yoshi ziggy zoom
    """
)

# Cities of the world, one or two words.
CITIES = _items(
    """
    abidjan, abu dhabi, accra, addis ababa, adelaide, ahmedabad, alexandria, algiers, almaty,
    amman, amsterdam, anchorage, ankara, antwerp, asuncion, athens, atlanta, auckland, austin,
    baghdad, baku, bamako, bandung, bangalore, bangkok, barcelona, beijing, beirut, belgrade,
    belo horizonte, bergen, berlin, birmingham, bogota, boston, brasilia, brisbane, brussels,
    bucharest, budapest, buenos aires, busan, cairo, calgary, cali, canberra, cancun, cape town,
    caracas, casablanca, cebu, chengdu, chennai, chiang mai, chicago, christchurch, cologne,
    colombo, copenhagen, cordoba, curitiba, cusco, dakar, dalian, dallas, damascus, davao,
    delhi, denver, detroit, dhaka, doha, dubai, dublin, edinburgh, edmonton, florence,
    fortaleza, frankfurt, fukuoka, gaborone, gdansk, geneva, glasgow, gothenburg, guadalajara,
    guangzhou, halifax, hamburg, hanoi, harare, havana, helsinki, hiroshima, hobart, hong kong,
    honolulu, houston, hyderabad, incheon, islamabad, istanbul, jakarta, jeddah, jerusalem,
    jinan, johannesburg, kabul, kampala, kansas city, karachi, kathmandu, khartoum, kigali,
    kingston, kinshasa, kobe, kolkata, krakow, kuala lumpur, kuwait city, kyiv, kyoto, la paz,
    lagos, lahore, las vegas, lima, lisbon, liverpool, london, los angeles, luanda, lusaka,
    lyon, madrid, manchester, manila, maputo, marrakech, marseille, medan, medellin, melbourne,
    mexico city, miami, milan, minneapolis, minsk, mombasa, monterrey, montevideo, montreal,
    moscow, mumbai, munich, muscat, nagoya, nairobi, nanjing, naples, nashville, new orleans,
    new york, oaxaca, osaka, oslo, ottawa, panama city, paris, penang, perth, philadelphia,
    phnom penh, phoenix, port moresby, portland, porto, porto alegre, prague, pune, qingdao,
    quebec city, quito, rabat, recife, reykjavik, riga, riyadh, rome, rotterdam,
    saint petersburg, salvador, salzburg, san antonio, san diego, san francisco, san jose,
    san juan, santiago, sao paulo, sapporo, seattle, seoul, seville, shanghai, shenzhen,
    singapore, stockholm, stuttgart, surabaya, surat, suva, sydney, taipei, tallinn, tashkent,
    tbilisi, tehran, tel aviv, thimphu, tianjin, timbuktu, tokyo, toronto, tripoli, tunis,
    turin, ulaanbaatar, valencia, valparaiso, vancouver, venice, vienna, vientiane, vilnius,
    warsaw, washington, wellington, windhoek, winnipeg, wuhan, yangon, yerevan, yokohama,
    zagreb, zanzibar, zurich
    """
)

# Occupations, one or two words. The plain vowel rule of core.article() is right for all of them.
JOBS = _items(
    """
    accountant, actor, animator, architect, art teacher, artist, astronaut, athlete, babysitter,
    baker, bank teller, banker, barber, barista, bartender, beekeeper, biologist, blacksmith,
    bookkeeper, bricklayer, broker, bus driver, butcher, carpenter, cashier, chef, chemist,
    civil engineer, cleaner, clerk, clown, coach, composer, conductor, cook, courier,
    crane operator, curator, dancer, data analyst, dental assistant, dentist, designer,
    detective, developer, diplomat, doctor, dog walker, driver, drummer, economist, editor,
    electrician, engineer, event planner, farmer, fashion designer, film director, firefighter,
    fisherman, flight attendant, florist, game designer, gardener, geologist, graphic designer,
    guitarist, hairdresser, historian, illustrator, interpreter, inventor, janitor, jeweler,
    journalist, judge, lab technician, lawyer, lecturer, librarian, lifeguard, locksmith,
    magician, mail carrier, makeup artist, manager, math teacher, mechanic, midwife, miner,
    music teacher, musician, nanny, news anchor, novelist, nurse, optician, painter, paramedic,
    park ranger, pet groomer, pharmacist, photographer, physicist, pianist, piano tuner, pilot,
    plumber, poet, police officer, potter, product manager, professor, programmer,
    project manager, psychologist, puppeteer, radio host, ranger, receptionist, referee,
    reporter, researcher, sailor, sales manager, salesperson, scientist, sculptor, secretary,
    security guard, shepherd, ship captain, shopkeeper, singer, social worker, soldier, student,
    stuntman, surgeon, tailor, tattoo artist, taxi driver, teacher, test pilot, tour guide,
    train driver, translator, travel agent, truck driver, tutor, umpire, usher, vet,
    veterinarian, violinist, voice actor, waiter, weaver, web developer, wedding planner,
    welder, writer, yoga teacher, zookeeper
    """
)

# Color names.
COLORS = _words(
    """
    amber aqua beige black blue bronze brown burgundy coral crimson cyan gold gray green grey
    indigo ivory khaki lavender lilac lime magenta maroon mint navy olive orange peach pink
    purple red scarlet silver tan teal turquoise violet white yellow
    """
)

# Dishes and foods, one or two words.
FOODS = _items(
    """
    adobo, apple pie, apples, arepas, avocado, bacon, bagels, baklava, banana bread, bananas,
    beans, bibimbap, biryani, blueberries, borscht, bread, broccoli, brownies, bruschetta,
    burgers, burritos, butter chicken, carrot cake, carrots, cereal, ceviche, chapati, cheese,
    cheesecake, cherries, chicken soup, chocolate, churros, clam chowder, cookies, corn,
    couscous, crab cakes, crepes, croissants, croquettes, curry, dal, dim sum, donuts, dosa,
    dumplings, egg rolls, empanadas, enchiladas, falafel, fish curry, fish tacos, fondue,
    french fries, fried chicken, fried noodles, fried rice, garlic bread, gelato, gnocchi,
    goulash, granola, grapes, grilled cheese, guacamole, hot dogs, hummus, ice cream, idli,
    injera, jollof rice, kebab, kimchi, laksa, lasagna, lentil soup, lentils, lobster, lumpia,
    macaroni, mangoes, mashed potatoes, meatballs, miso soup, moussaka, muffins, mushrooms,
    naan, nachos, noodles, oatmeal, omelette, pad thai, paella, pancakes, pasta, pavlova,
    peaches, peanut butter, pelmeni, pesto, pho, pierogi, pineapple, pizza, popcorn, potatoes,
    poutine, pretzels, pumpkin pie, quesadillas, quiche, ramen, ratatouille, ravioli, rendang,
    rice, risotto, roast chicken, salad, salmon, samosas, satay, sausages, schnitzel,
    scrambled eggs, shawarma, shrimp, soup, souvlaki, spaghetti, spinach, spring rolls, steak,
    strawberries, sushi, sweet potatoes, tabbouleh, tacos, tagine, tamales, tempura, teriyaki,
    tikka masala, tiramisu, toast, tofu, tomato soup, tomatoes, tzatziki, udon, waffles,
    watermelon, yogurt
    """
)

# Pastimes, one or two words.
HOBBIES = _items(
    """
    acting, animation, antiquing, archery, astronomy, badminton, baking, ballet, baseball,
    basketball, beekeeping, bird watching, blogging, board games, bonsai, bowling, boxing,
    bread baking, cake decorating, calligraphy, camping, candle making, canoeing, card games,
    chess, climbing, coding, coin collecting, cooking, crochet, crosswords, cycling, dancing,
    drawing, drumming, embroidery, fencing, filmmaking, fishing, flower arranging, football,
    foraging, gaming, gardening, geocaching, golf, hiking, horse riding, horseback riding,
    ice skating, improv, jewelry making, jigsaw puzzles, journaling, judo, juggling, karaoke,
    karate, kayaking, kite flying, knitting, lego building, line dancing, magic tricks,
    meditation, metal detecting, model trains, mountain biking, origami, painting, parkour,
    people watching, photography, pilates, playing chess, playing guitar, playing piano,
    podcasting, poetry, pottery, puzzles, quilting, reading, robotics, rock climbing,
    rollerblading, rowing, running, sailing, salsa dancing, scrapbooking, scuba diving, sewing,
    singing, skateboarding, skating, skiing, snowboarding, soap making, soccer,
    stamp collecting, stargazing, storytelling, sudoku, surfing, swimming, table tennis,
    tap dancing, tea tasting, tennis, thrifting, trail running, traveling, video games,
    volleyball, volunteering, weightlifting, wood carving, woodworking, writing, yoga,
    playing the drums, playing the guitar, playing the piano, playing the violin, playing the trumpet,
    playing video games, playing with my dog, playing basketball, playing football, playing soccer,
    playing minecraft, playing roblox, riding my bike, making videos, watching cartoons, building with lego,
    collecting stickers, making paper planes, reading comic books, watching funny videos
    """
)

# Animals (single words, singular).
ANIMALS = _words(
    """
    alligator ant antelope armadillo badger bat bear beaver bee beetle bison buffalo butterfly
    camel cat caterpillar cheetah chicken chipmunk cow crab cricket crocodile crow deer dog
    dolphin donkey dragonfly duck eagle elephant emu falcon ferret firefly flamingo fox frog
    gazelle gecko giraffe goat goldfish goose gorilla grasshopper hamster hawk hedgehog heron
    hippo horse hummingbird hyena iguana jaguar jellyfish kangaroo koala ladybug lemur leopard
    lion lizard llama lobster lynx meerkat mole monkey moose moth mouse mule octopus ostrich
    otter owl panda parrot peacock pelican penguin pig pigeon platypus pony porcupine puma
    rabbit raccoon rat rhino robin salmon seagull seahorse seal shark sheep shrimp sloth snail
    snake sparrow spider squirrel starfish stork swan tiger toad trout turkey turtle walrus wasp
    whale wolf wombat woodpecker worm zebra
    """
)

# Everyday countable things in the plural, for word problems ("5 apples and 7 more").
OBJECTS = _words(
    """
    acorns apples badges bags balloons balls bananas baskets beads berries bikes blankets blocks
    boats books bottles bowls boxes bracelets bricks brushes buckets buttons cakes candies
    candles cans cards carrots cars chairs cherries coins comics cookies crayons cupcakes cups
    cushions dolls donuts eggs envelopes erasers feathers flowers forks gloves grapes hammers
    hats jars keys kites ladders lamps lanterns leaves lemons magazines magnets mangoes marbles
    markers medals melons muffins nails necklaces notebooks nuts onions oranges paintings
    peaches pears pebbles pencils pens photos pies pillows pizzas planes plates plums postcards
    potatoes pretzels pumpkins puzzles ribbons rings robots rocks sandwiches scarves seeds
    shells shirts shoes shovels socks spoons stamps stickers sticks stones tickets tomatoes
    towels toys trains trees trophies
    """
)

# What a user may say after "i'm" that is not a name. "i'm X" is read as: a number is an age,
# "a/an X" is a job, one of these words belongs to chat.feelings, anything else is a name.
# The three groups differ in the kind of reply they deserve.
FEELINGS_GOOD = _words(
    """
    happy good great fine ok okay well glad excited awesome alright calm proud lucky better
    amazing wonderful fantastic relaxed cheerful
    """
)
FEELINGS_BAD = _words(
    """
    sad sick angry upset scared afraid nervous worried lonely stressed confused mad bad unhappy
    ill anxious annoyed terrible grumpy hurt
    """
)
FEELINGS_STATES = _words(
    """
    tired sleepy bored hungry thirsty cold hot busy exhausted sorry back ready here home done
    late lost curious shy awake
    """
)
FEELINGS = FEELINGS_GOOD + FEELINGS_BAD + FEELINGS_STATES

# The dictionary behind core.rand_word: common, harmless English words of 2 to 12 letters,
# grouped by length and alphabetical within a group. None of them is in NAMES or RESERVED.
WORDS = _words(
    """
    ad ah ax go id oh ox pi

    ace act air ant ape arm art ash bag bar bat bay bed bee bet bib bin bit bow box boy bud bug
    bun bus cab cap car cat cob cod cot cow cub cup cut dad dam den dew dig dim dip dog dot dry
    ear eat eel egg elf elm era eve eye fan far fax fee fig fin fir fit fix fly fog fox fry fur
    gap gas gem gum gym hat hay hen hip hop hug hut ice ink inn ivy jam jar jaw jet jig jog joy
    jug key kid kit lab lap law lid lip log lot map mat mix mop mud mug nap net new nod nut oak
    oar oat oil owl pad pan paw pea pen pie pig pin pit pod pot rag ram rat raw ray red rib rim
    rod row rub rug run sap saw sea sew sip sit ski sky son sow soy spa spy sun tab tag tan tap
    tar tax tea tie tin tip toe top toy tub tug van vet vow wax web wig win wit yak yam zip zoo

    acid arch area atom aunt baby bake ball band bank barn base bath beam bean bear beef bell
    belt bend bike bird bite blue boat body bold bolt bone book boot boss bowl bulb bump bush
    cafe cage cake camp card care cart case cash cave chef chin chip clay clip club coal coat
    code cola comb cone cook cord cork corn cost crab crew crop crow curl dark dart dash dawn
    deck deer desk dial diet dirt dish dock doll dome door dove drum duck dune dusk dust duty
    east echo edge exit face fair fall farm fast fern film fire fish flag flat flea flow foam
    fold folk font fork form fort frog fuel gain game gate gear gift glow glue goal goat gold
    golf gown grab gray grid grin grip gulf hair hall hand harp hawk heat heel herd hero hill
    hive hold hole hood hook hope horn hose host idea inch iron isle item jazz jeep join jump
    jury keen kelp kick kind king kite kiwi knee knit knot lace lake lamb lamp land lane lava
    lawn leaf lean left lens lift lime line link lion loaf lock loft loop luck lung mail main
    mall mask mast maze meal meat melt menu mild mile milk mill mind mint mist moon moss moth
    myth nail navy neat neck nest news noon nose oath oven pace pack page pail pair palm park
    part past path peak pear pine pink pipe plan play plot plum poem poet pole pond pony pool
    port post pump pure quiz race raft rail rain rake ramp rare reef rest rice ride ring rise
    road rock roof room rope rose ruby rule rust sack safe sage sail salt sand seal seat seed
    self ship shoe shop silk sink site skin slab sled slim slip slow snow soap sock sofa soil
    song soup spin spot star stem step stew swan swim tail tall tank tape task team tent test
    tide tile tiny toad toll tone tool tour town tray tree trip tube tuna tune twin vase vast
    veil vest view vine vote wage walk wall wand warm wasp wave weed west wide wild wind wing
    wire wise wish wolf wood wool yard yarn yoga zone

    acorn actor adult agent alarm album alley angel angle ankle apple apron arrow atlas attic
    badge bagel baker basil basin beach beard beast bench berry bison blank blaze blend bloom
    board bonus boost booth brain brake brand brass brave bread brick bride brief broom brush
    bunch cabin cable camel candy canoe cargo carol cedar chain chair chalk charm chart chase
    cheek chess chest chief child chili choir cider civic claim class clerk cliff climb cloak
    cloth cloud clown coach coast cocoa comet comic coral couch court cover craft crane crate
    cream crest crisp crowd crown crumb curve daily dairy daisy dance delta denim depot diary
    diner dough dozen draft drain drama dream dress drift drink drive dryer eagle earth easel
    elbow ember entry event extra fable fairy feast fence ferry fiber field flame flash fleet
    flint float flock flood floor flour fluid flute focus forge forum frame fresh front frost
    fruit giant glass globe glove grace grade grain grape graph grass gravy green grill grove
    guard guest guide habit hazel heart hedge honey horse hotel house ivory jelly jewel juice
    kayak kiosk koala label ladle lemon level light lilac linen llama lodge lotus lunch magic
    mango maple march marsh medal melon merit metal meter money moose motor mount mouse mouth
    movie music noble north novel nurse oasis ocean olive onion opera orbit organ otter paint
    panda panel paper party pasta patch peach pearl pedal penny perch petal phone photo piano
    pilot pixel pizza place plain plane plant plate plaza point polar porch pouch pound press
    price pride prize proof pulse puppy quail queen quest quiet quilt radio rally ranch rapid
    raven realm relay ridge river robin roost round route royal rugby ruler salad sauce scale
    scarf scene scent scone scout shade shape shark sheep sheet shelf shell shine shirt shore
    skate skirt slate sleep slice slide slope smile smoke snack snail solar south space spark
    spice spoon sport spray squad stack staff stage stair stamp stand steam steel stick stone
    stool storm stove straw study sugar swamp sweet swing table teeth thumb tiger toast torch
    tower track trade trail train treat trend tribe trick trout truck trunk tulip tunic uncle
    valve vapor vault video villa vinyl viola visit voice wagon waist watch water whale wheat
    wheel white world wrist yacht youth zebra

    alcove almond anchor animal anthem arcade archer artist aspect atrium author autumn avenue
    badger bakery ballet bamboo banana banner barber barley barrel basket beacon beaver bishop
    blazer bottle bounce branch breeze bridge bright bronze bubble bucket buckle budget buffet
    bundle burrow butter button cactus camera campus candle canopy canvas canyon carbon career
    carpet carrot castle cattle cellar cereal chance chapel cheese cherry chorus church cinema
    circle circus citrus client clinic closet clover cocoon coffee collar colony column comedy
    copper corner cotton county couple cousin cradle crayon credit cruise custom dancer debate
    decade degree desert design detail dinner doctor dollar donkey dragon drawer driver editor
    effort empire energy engine estate fabric falcon family farmer faucet fellow ferret fiddle
    figure finger flavor flight flower forest fossil frozen future galaxy gallon garage garden
    garlic gentle ginger glider goblet gravel grocer ground guitar hamlet hammer handle harbor
    helmet hermit hollow hornet humble icicle insect island jacket jaguar jersey jigsaw jungle
    junior kernel kettle kitten ladder lagoon laptop launch lawyer leader league legend lesson
    lizard locket lumber magnet mammal manner mantle marble margin market marvel mascot meadow
    melody member mentor method middle mirror mitten modest moment monkey mosaic mother motion
    muffin muscle museum mussel mutual napkin nation nature needle nephew noodle normal notice
    novice nugget nutmeg object office orange orchid origin outfit oyster paddle palace pallet
    pantry parade parcel parent parrot pastry patrol pebble pencil pepper person pickle picnic
    pigeon pillow plaque pocket poetry pollen potato powder praise prince profit public puddle
    pulley puppet purple puzzle quarry rabbit racket radish raisin ravine recipe region remedy
    rescue resort reward rhythm ribbon riddle ripple rocket roller rubber saddle safari sailor
    salmon sample sandal saucer school script season secret seller sesame shadow shield shovel
    shrimp signal silver simple singer sister sketch slogan smooth soccer socket sodium spider
    spirit splash sponge spring sprout stable statue steady stream street string stripe studio
    summer summit sunset supper switch symbol system tablet talent target temple tennis thread
    throne ticket timber tissue toffee tomato tongue travel trophy tunnel turkey turnip turtle
    tuxedo umpire valley velvet vessel violet violin vision voyage waffle walnut walrus wealth
    weasel weight willow window winner winter wisdom wizard wombat wonder wooden worker writer
    yellow yogurt zipper

    airport almanac amateur ancient antique apricot aquatic archive athlete auction avocado
    balance balcony balloon bandage banquet bargain barista battery bedroom beehive bicycle
    biscuit blanket blossom bonfire boulder bouquet brother buffalo builder cabbage cabinet
    caboose calcium captain caramel caravan careful carrier cartoon cashier catalog ceiling
    central ceramic certain chamber channel chapter charity cheetah chicken chimney circuit
    citizen classic climate cluster coconut collage college comfort command company compass
    concert contest costume cottage council counter courage cracker crystal cuisine culture
    cupcake current curtain cushion cyclone decimal delight dentist dessert diamond digital
    diploma display dolphin doorway drawing drizzle dynamic earring eclipse economy edition
    elastic element emerald emperor exhibit explore express eyebrow factory fantasy fashion
    feather feature fiction firefly fitness flannel florist flutter foliage forever formula
    fortune forward freedom freight fritter furnace gallery gazelle general genuine giraffe
    glacier gondola gorilla grammar granite gravity grocery gymnast habitat hammock hamster
    harmony harvest heather highway history holiday horizon iceberg jewelry journal journey
    justice kingdom kitchen ladybug lantern laundry leather lecture leopard lettuce liberty
    library lobster luggage machine magenta mailbox mammoth mansion measure meeting message
    mineral miracle mission mixture monarch monitor monsoon mustard mystery natural nursery
    oatmeal octopus opinion orchard organic ostrich outdoor outline package painter pajamas
    pancake panther parsley partner passage pasture pattern peacock pelican penguin perfume
    physics pianist picture pioneer plastic platter popcorn portion postage pottery prairie
    premium present pretzel printer process project promise protein pudding pumpkin pyramid
    quality raccoon railway rainbow reading rhubarb rooster routine sailing sandbox sardine
    satchel sausage scholar science scooter seafood seagull seaside service shelter sherbet
    shuttle silence skyline slipper snowman society soprano speaker special spinach stadium
    station stomach student surface sweater teacher texture theater thimble thunder toaster
    tornado tourist traffic trolley trumpet vanilla variety vehicle village vinegar visitor
    vitamin volcano weather wedding weekend western whisker whistle

    aircraft airplane alphabet anteater antelope appetite aquarium armchair asteroid audience
    backpack backyard ballroom barbecue baseball basement bathroom beverage birthday blizzard
    bookcase boundary bracelet brochure building bulletin bullfrog business calendar campfire
    cardigan carnival carousel cauldron ceremony champion chestnut children chipmunk cinnamon
    clarinet clothing concerto confetti cookbook corridor creature crescent crossing cucumber
    cupboard currency customer cylinder daffodil darkness daughter daydream daylight designer
    dialogue diameter dinosaur diplomat director discount distance district doorbell doorknob
    doorstep downtown dumpling eggplant eggshell electric elephant elevator engineer envelope
    exercise explorer farewell farmland festival fishbowl flagpole flamingo folklore football
    footpath footstep forecast forehead fountain friction frontier gardener gemstone geometry
    goldfish grandson guardian handbook headline hedgehog heritage highland hometown homework
    honeybee hospital humidity hyacinth hydrogen illusion industry inventor kangaroo keyboard
    kilogram kindness landmark lavender lemonade limerick location lollipop magazine magician
    mahogany mainland mandolin marathon marigold material mattress mechanic medicine merchant
    meringue midnight moisture molecule monument mosquito mountain mushroom musician mustache
    necklace neighbor nutrient obstacle omelette ornament overcoat painting paradise parakeet
    parallel particle passport password pavement pedestal pendulum pharmacy pipeline platform
    platinum platypus porridge portrait postcard practice princess progress property province
    raincoat rainfall reindeer relative research rosemary sailboat sandwich sapphire scissors
    seashell seashore sheepdog shepherd shoelace shoulder sidewalk skeleton snowball snowfall
    software souvenir spectrum squirrel starfish strategy strength stroller suitcase sunshine
    surprise symphony tapestry teaspoon telegram textbook tortoise treasure triangle trombone
    tropical trousers umbrella vacation velocity vineyard wardrobe wildlife windmill woodland
    workshop yearbook zucchini

    accordion adventure alligator ambulance apartment architect artichoke astronaut avalanche
    badminton beanstalk billboard birdhouse blackbird blueberry bookshelf boulevard breakfast
    briefcase broadcast butterfly cardboard carpenter cartwheel centipede challenge chemistry
    chocolate classmate classroom clipboard coastline community companion conductor container
    continent courtyard cranberry crocodile crosswalk crossword curiosity detective direction
    discovery dragonfly driftwood education equipment escalator evergreen fairytale farmhouse
    fingertip fireplace fireworks fisherman flowerbed flowerpot footprint fortnight furniture
    generator geography guidebook gymnasium hairbrush hamburger handshake happiness harmonica
    honeycomb horseshoe houseboat hurricane invention jellyfish knowledge landscape lawnmower
    librarian lifeguard limestone marmalade milkshake moonlight mousetrap newspaper nutrition
    orchestra paperback paperclip parachute passenger patchwork persimmon pineapple porcupine
    portfolio professor publisher quicksand raspberry rectangle reservoir riverbank sandpaper
    sandstone satellite saxophone scarecrow scientist sculpture secretary shoreline signature
    snowboard snowflake spaceship spaghetti spotlight stagehand staircase starlight stopwatch
    storybook submarine sunflower tangerine telephone telescope territory timetable toothpick
    turntable turquoise vegetable volunteer waterfall whirlpool workbench wristband xylophone
    yardstick

    accountant atmosphere babysitter background basketball blackboard bloodhound bookkeeper
    brainstorm bricklayer buttermilk cantaloupe centimeter chalkboard chandelier cheesecake
    chimpanzee collection conference connection decoration dictionary dishwasher enthusiasm
    exhibition expedition experience experiment fingernail flashlight foundation friendship
    generation generosity gingersnap goalkeeper grapefruit greenhouse gymnastics helicopter
    hemisphere houseplant ingredient instrument invitation journalist kingfisher laboratory
    leadership lighthouse literature locomotive lumberjack meadowlark metropolis microphone
    microscope motorcycle navigation needlework newsletter occupation paintbrush pathfinder
    peppermint percussion photograph pillowcase playground playwright population profession
    rainforest recreation reflection relaxation restaurant roundabout sandcastle scoreboard
    seamstress shopkeeper skateboard sketchbook skyscraper snowmobile stagecoach stationery
    strawberry summertime sunglasses sweatshirt tablecloth tablespoon tambourine technology
    television thermostat toothbrush toothpaste tournament trampoline typewriter volleyball
    wallflower watercolor watermelon wheelchair wilderness windowsill woodpecker

    agriculture anniversary archipelago arrangement bookkeeping candlelight candlestick
    caterpillar celebration centerpiece cheerleader cobblestone combination competition
    composition cornerstone countryside electrician electricity engineering entertainer
    environment exploration fingerprint firecracker gingerbread grandfather grandmother
    grasshopper hairdresser handicrafts handwriting honeysuckle horseradish hummingbird
    illustrator imagination information kitchenware loudspeaker marketplace marshmallow
    masterpiece measurement merchandise mountaintop nightingale noticeboard observation
    observatory paperweight partnership performance perspective photography planetarium
    pomegranate preparation quarterback rattlesnake refreshment restoration scholarship
    screwdriver sightseeing silversmith spreadsheet springboard steamroller stonecutter
    storyteller supermarket switchboard thermometer thunderbolt trailblazer tranquility
    translation underground weathervane wheelbarrow windbreaker wintergreen woodcarving
    woodworking workstation

    acquaintance afterthought amphitheater announcement appreciation architecture bibliography
    birdwatching breakthrough broadcasting butterscotch cabinetmaker carbohydrate cartographer
    championship checkerboard cheeseburger choreography civilization commonwealth conservation
    constitution construction contribution conversation encyclopedia entrepreneur extravaganza
    friendliness glockenspiel handkerchief headquarters hippopotamus horsemanship housekeeping
    illustration independence installation intermission introduction kaleidoscope kindergarten
    microbiology mountainside musicianship neighborhood nutritionist organization photographer
    prescription presentation productivity pumpernickel quarterfinal refrigerator registration
    relationship satisfaction screenwriter shipbuilding significance skateboarder snowboarding
    steeplechase storytelling subscription thanksgiving thunderstorm togetherness transmission
    trigonometry veterinarian videographer weightlifter
    """
)

# Words that have a job in some skill's phrasing: function words and the command vocabulary of
# the skill catalog ("reverse", "spell", "plus", "forget" ...). Together with the feelings they
# form RESERVED, the set of words that core.rand_word never returns, neither from the dictionary
# nor as a random letter string. This is what keeps "<word> backwards" from colliding with
# "spell <word>", and "reverse <word> please" from looking like a two-word argument.
_COMMAND_WORDS = _words(
    """
    a about all also am an and any are as at be been being both but by can could did do does
    done each eight every few five for four from had has have he her here hers him his how
    hundred i if in into is it its just less many may me might million mine more most much must
    my nine no not of on one only onto or our over seven shall she should six so some ten than
    that the their them then there these they this those thousand three to too two under us very
    was way we were what when where which who whom whose why will with would yes you your yours
    zero

    afternoon bye cheers clever cool doing dumb evening example examples feel feeling give going
    goodbye haha hate hello help hey hi know later let like lol love make maybe mean morning
    mote need nice night nope ok okay oops please say see show smart sorry stupid sup sure tell
    thank thanks think want welcome well wow yeah yep yo

    age anything call called change city clear color colour delete erase everything favorite
    favourite food forget hobby job keep learn list live memory myself name names note notebook
    nothing old pet record remember remove reset save set something store teach update wipe work
    write yourself

    between choose clock coin date day days dice die flip guess heads hour hours minute minutes
    month months now number numbers pick random range roll second seconds tails time today
    tomorrow toss week weekday weeks year years yesterday

    another capital country fact facts fun funny joke jokes language legs opposite planet
    planets sound stories story tale

    appear appears backward backwards begin begins capitalize capitals caps character characters
    count end ends final first initial last length letter letters long lowercase reverse
    reversed scream shout size spell spelled start starts times uppercase word words yell

    after arrange ascending before bigger biggest come comes descending down even follows
    greater greatest high higher highest larger largest least low lower lowest max maximum min
    minimum next odd order parity previous rank smaller smallest sort sorted through until up

    add answer calculate compute cube cubed difference divide divided double equal equals
    evaluate half math mathematics minus multiplied multiply percent plus power product quarter
    quotient raised result root solve square squared subtract sum third total triple twice

    ai alive artificial attention big bot built computer conscious created feelings human
    intelligence intelligent made model network neural parameter parameters program real robot
    small temperature token trained training transformer
    """
)
RESERVED = frozenset(_COMMAND_WORDS) | frozenset(FEELINGS)
