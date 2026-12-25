"""Made-up sentences for the observed word sense embedding.

Every sentence is built here from a template with one target slot {W}
and one filler slot {X}. Nothing comes from private data. The sense ids
and concepts are those of grammar_register.pl in
../wam_circuit_grammar_register (sense_of/4, sense_concept/2,
concept_anchor/2); tests/test_observed_word_sense.py checks that they
still agree.
"""

from __future__ import annotations

from dataclasses import dataclass

# word -> [(sense, concept), ...]
INVENTORY = {
    "sick": [("ill", "illness"), ("great", "praise")],
    "cool": [("chilly", "cold_temp"), ("excellent", "praise")],
    "can": [("container", "container"), ("able", "able")],
    "fly": [("insect", "insect"), ("travel_by_air", "travel_by_air")],
    "awesome": [("awesome_great", "praise")],
    "cold": [("cold_chilly", "cold_temp")],
}
CONCEPT_ANCHOR = {"praise": "awesome", "cold_temp": "cold"}
AMBIGUOUS = ("sick", "cool", "can", "fly")
ANCHORS = ("awesome", "cold")
# The senses whose concept has an anchor word, other than the anchors' own.
ANCHORED = (("sick", "great"), ("cool", "excellent"), ("cool", "chilly"))


def concept_of(word: str, sense: str) -> str:
    for s, c in INVENTORY[word]:
        if s == sense:
            return c
    raise KeyError((word, sense))


F, C = "formal", "casual"

# (word, sense, register, template, fillers)
_T = [
    # sick / ill: formal and casual, so register and sense come apart
    ("sick", "ill", F, "she was {W} for most of {X} and missed her classes.",
     ["the week", "january", "the term", "the spring"]),
    ("sick", "ill", F, "the doctor said he was too {W} to travel {X}.",
     ["this month", "abroad", "by train", "alone"]),
    ("sick", "ill", F, "my grandmother felt {W} after {X} and went to bed early.",
     ["dinner", "the flight", "the long drive", "the party"]),
    ("sick", "ill", F, "several workers were {W} with the flu {X}.",
     ["last winter", "this week", "in march", "during the outbreak"]),
    ("sick", "ill", F, "the {X} was {W} and stayed home from school.",
     ["boy", "girl", "child", "student"]),
    ("sick", "ill", F, "if you are {W}, please stay home and rest {X}.",
     ["today", "this week", "until friday", "for a few days"]),
    ("sick", "ill", C, "ugh i'm so {W} today lol, staying in with {X}.",
     ["soup", "tea", "netflix", "my cat"]),
    ("sick", "ill", C, "feeling {W} again, {X} is ruined lol.",
     ["my weekend", "the trip", "my birthday", "the holiday"]),
    ("sick", "ill", C, "got {W} after {X} smh.",
     ["the concert", "that buffet", "the camping trip", "the cruise"]),
    ("sick", "ill", C, "bro i was {W} all {X}, couldn't even get out of bed.",
     ["night", "weekend", "day", "week"]),
    # sick / great: casual
    ("sick", "great", C, "that {X} was so {W} lol.",
     ["concert", "trick", "goal", "song"]),
    ("sick", "great", C, "dude your new {X} is {W}!",
     ["bike", "car", "jacket", "board"]),
    ("sick", "great", C, "the drop in that {X} was {W}, played it ten times.",
     ["track", "song", "mix", "remix"]),
    ("sick", "great", C, "bro that {X} last night was {W} haha.",
     ["party", "show", "game", "gig"]),
    ("sick", "great", C, "ngl the graphics in this {X} are {W}.",
     ["game", "movie", "trailer", "demo"]),
    ("sick", "great", C, "she landed a {W} {X} at the skate park.",
     ["kickflip", "trick", "jump", "grind"]),
    ("sick", "great", C, "these {X} are {W}, where'd you get them?",
     ["shoes", "sneakers", "shades", "headphones"]),
    ("sick", "great", C, "lol that {X} was {W}, do it again.",
     ["move", "flip", "dunk", "save"]),
    ("sick", "great", C, "omg the {X} at the festival was {W}.",
     ["lineup", "light show", "sound", "crowd"]),
    ("sick", "great", C, "his {X} on the guitar was {W} tbh.",
     ["solo", "riff", "intro", "playing"]),
    # cool / chilly
    ("cool", "chilly", F, "the evening air was {W} and {X}.",
     ["damp", "still", "pleasant", "clear"]),
    ("cool", "chilly", F, "store the {X} in a {W}, dry place.",
     ["flour", "medicine", "wine", "seeds"]),
    ("cool", "chilly", F, "it was {W} outside, so she wore a {X}.",
     ["sweater", "jacket", "scarf", "coat"]),
    ("cool", "chilly", F, "the {X} stayed {W} even in july.",
     ["cellar", "cave", "basement", "church"]),
    ("cool", "chilly", F, "a {W} breeze came off the {X}.",
     ["lake", "sea", "river", "hills"]),
    ("cool", "chilly", F, "keep the {X} {W} until serving.",
     ["salad", "drinks", "dessert", "fruit"]),
    ("cool", "chilly", F, "the night was {W}, so we lit a {X}.",
     ["fire", "candle", "lamp", "stove"]),
    ("cool", "chilly", F, "mornings in {X} are {W} and foggy.",
     ["october", "the valley", "the mountains", "spring"]),
    ("cool", "chilly", C, "lol it's kinda {W} out tonight, bring a {X}.",
     ["hoodie", "jacket", "blanket", "sweater"]),
    ("cool", "chilly", F, "the water felt {W} on my {X}.",
     ["feet", "hands", "face", "skin"]),
    # cool / excellent
    ("cool", "excellent", C, "that {X} is really {W}, where did you find it?",
     ["poster", "lamp", "hat", "mug"]),
    ("cool", "excellent", C, "dude your {X} is so {W}.",
     ["car", "tattoo", "room", "bike"]),
    ("cool", "excellent", C, "it would be {W} if we could {X} together.",
     ["play", "travel", "study", "cook"]),
    ("cool", "excellent", C, "that's a {W} {X}, i love it.",
     ["idea", "design", "trick", "photo"]),
    ("cool", "excellent", C, "the new {X} looks {W} lol.",
     ["logo", "phone", "update", "trailer"]),
    ("cool", "excellent", C, "haha {W}, see you at the {X}.",
     ["party", "game", "show", "beach"]),
    ("cool", "excellent", F, "my brother has a {W} collection of {X}.",
     ["comics", "stamps", "cards", "records"]),
    ("cool", "excellent", F, "we saw a really {W} {X} at the museum.",
     ["robot", "exhibit", "dinosaur", "painting"]),
    ("cool", "excellent", C, "learning to {X} was {W}, ngl.",
     ["surf", "code", "juggle", "draw"]),
    ("cool", "excellent", C, "the {X} in that video was so {W}.",
     ["animation", "editing", "music", "effect"]),
    # can / container (positive control: noun)
    ("can", "container", F, "she opened a {W} of {X} for lunch.",
     ["soup", "beans", "tuna", "corn"]),
    ("can", "container", F, "throw the empty {W} in the {X} bin.",
     ["recycling", "blue", "metal", "kitchen"]),
    ("can", "container", F, "a {W} of {X} costs two dollars.",
     ["paint", "soda", "peaches", "beans"]),
    ("can", "container", F, "he kicked the {W} down the {X}.",
     ["street", "road", "hallway", "alley"]),
    ("can", "container", F, "the {W} was dented but the {X} inside was fine.",
     ["soup", "food", "juice", "paint"]),
    ("can", "container", C, "pass me that {W} of {X}.",
     ["beans", "soda", "tomatoes", "paint"]),
    ("can", "container", F, "we stacked every {W} on the {X}.",
     ["shelf", "table", "counter", "floor"]),
    ("can", "container", F, "the dog knocked over a {W} of {X}.",
     ["paint", "food", "cookies", "nails"]),
    ("can", "container", F, "she crushed the soda {W} with her {X}.",
     ["foot", "hand", "boot", "fist"]),
    ("can", "container", F, "there is one {W} of {X} left in the pantry.",
     ["soup", "beans", "corn", "tuna"]),
    # can / able (positive control: auxiliary)
    ("can", "able", F, "she {W} swim across the {X}.",
     ["lake", "river", "pool", "bay"]),
    ("can", "able", F, "we {W} meet you at the {X} tomorrow.",
     ["station", "cafe", "park", "library"]),
    ("can", "able", F, "he {W} play the {X} very well.",
     ["piano", "violin", "drums", "guitar"]),
    ("can", "able", F, "you {W} borrow my {X} if you need it.",
     ["car", "bike", "notes", "umbrella"]),
    ("can", "able", F, "i {W} finish the {X} by friday.",
     ["report", "essay", "project", "painting"]),
    ("can", "able", F, "they {W} see the {X} from their window.",
     ["ocean", "mountains", "river", "park"]),
    ("can", "able", F, "anyone {W} join the {X} club.",
     ["chess", "book", "running", "drama"]),
    ("can", "able", F, "birds {W} sleep in the {X}.",
     ["trees", "nest", "barn", "hedge"]),
    ("can", "able", F, "my sister {W} speak {X} fluently.",
     ["french", "spanish", "german", "japanese"]),
    ("can", "able", F, "the robot {W} lift a {X} with one arm.",
     ["box", "car", "chair", "crate"]),
    # fly / insect (positive control: noun)
    ("fly", "insect", F, "a {W} landed on my {X}.",
     ["sandwich", "arm", "nose", "plate"]),
    ("fly", "insect", F, "she swatted the {W} with a {X}.",
     ["newspaper", "book", "towel", "magazine"]),
    ("fly", "insect", F, "there is a {W} buzzing around the {X}.",
     ["kitchen", "lamp", "window", "fruit"]),
    ("fly", "insect", F, "the frog caught a {W} with its {X}.",
     ["tongue", "mouth", "sticky tongue", "long tongue"]),
    ("fly", "insect", F, "a dead {W} was floating in my {X}.",
     ["soup", "coffee", "tea", "drink"]),
    ("fly", "insect", F, "the spider wrapped the {W} in {X}.",
     ["silk", "web", "thread", "strands"]),
    ("fly", "insect", F, "one {W} kept bumping against the {X}.",
     ["window", "glass", "screen", "light"]),
    ("fly", "insect", F, "he used a {W} as bait for {X}.",
     ["trout", "fish", "bass", "perch"]),
    ("fly", "insect", F, "a tiny {W} crawled across the {X}.",
     ["table", "page", "screen", "wall"]),
    ("fly", "insect", F, "the cows were bothered by every {W} in the {X}.",
     ["barn", "field", "heat", "pasture"]),
    # fly / travel_by_air (positive control: verb)
    ("fly", "travel_by_air", F, "we {W} to {X} next week.",
     ["paris", "tokyo", "chicago", "denver"]),
    ("fly", "travel_by_air", F, "they will {W} home for the {X}.",
     ["holidays", "wedding", "funeral", "summer"]),
    ("fly", "travel_by_air", F, "i prefer to {W} rather than take the {X}.",
     ["train", "bus", "ferry", "car"]),
    ("fly", "travel_by_air", F, "she had to {W} out early for the {X}.",
     ["meeting", "conference", "interview", "trial"]),
    ("fly", "travel_by_air", F, "pilots {W} these {X} across the ocean.",
     ["jets", "planes", "cargo planes", "airliners"]),
    ("fly", "travel_by_air", C, "do you {W} often for {X}?",
     ["work", "business", "school", "family"]),
    ("fly", "travel_by_air", F, "we decided to {W} instead of driving to {X}.",
     ["boston", "seattle", "montreal", "dallas"]),
    ("fly", "travel_by_air", F, "he will {W} back from {X} on sunday.",
     ["london", "berlin", "madrid", "rome"]),
    ("fly", "travel_by_air", F, "it is cheaper to {W} in the {X}.",
     ["winter", "morning", "spring", "fall"]),
    ("fly", "travel_by_air", F, "my parents {W} to see us every {X}.",
     ["year", "summer", "christmas", "spring"]),
    # awesome: anchor of praise (own templates, none shared with the targets)
    ("awesome", "awesome_great", F, "the view from the {X} was {W}.",
     ["top", "summit", "bridge", "tower"]),
    ("awesome", "awesome_great", C, "that {X} was {W}, thanks for inviting me.",
     ["dinner", "trip", "concert", "hike"]),
    ("awesome", "awesome_great", F, "you did an {W} job on the {X}.",
     ["poster", "report", "garden", "cake"]),
    ("awesome", "awesome_great", C, "lol the {X} is {W}.",
     ["new album", "sequel", "update", "finale"]),
    ("awesome", "awesome_great", C, "we had an {W} time at the {X}.",
     ["beach", "fair", "wedding", "lake"]),
    ("awesome", "awesome_great", F, "his {X} was {W}, everyone cheered.",
     ["speech", "solo", "catch", "goal"]),
    ("awesome", "awesome_great", C, "this {X} tastes {W}.",
     ["pizza", "curry", "cake", "soup"]),
    ("awesome", "awesome_great", C, "the {X} looks {W} in blue.",
     ["car", "room", "logo", "dress"]),
    ("awesome", "awesome_great", F, "an {W} {X} appeared in the sky.",
     ["rainbow", "eclipse", "comet", "aurora"]),
    ("awesome", "awesome_great", C, "thanks, that's {W} news about the {X}.",
     ["job", "house", "baby", "scholarship"]),
    # cold: anchor of cold_temp
    ("cold", "cold_chilly", F, "the {X} was {W} and icy.",
     ["road", "lake", "wind", "morning"]),
    ("cold", "cold_chilly", C, "drink something hot, it's {W} in the {X}.",
     ["garage", "tent", "car", "office"]),
    ("cold", "cold_chilly", F, "she put on gloves because her {X} were {W}.",
     ["hands", "fingers", "ears", "toes"]),
    ("cold", "cold_chilly", F, "a {W} rain fell over the {X}.",
     ["city", "hills", "harbor", "fields"]),
    ("cold", "cold_chilly", F, "the soup went {W} while we {X}.",
     ["talked", "waited", "argued", "watched"]),
    ("cold", "cold_chilly", F, "winters in {X} are long and {W}.",
     ["canada", "norway", "alaska", "siberia"]),
    ("cold", "cold_chilly", F, "the {X} feels {W} without a fire.",
     ["cabin", "house", "room", "cottage"]),
    ("cold", "cold_chilly", C, "my {X} is {W}, can you close the window?",
     ["coffee", "tea", "neck", "back"]),
    ("cold", "cold_chilly", F, "the {W} {X} made the hike hard.",
     ["wind", "rain", "air", "fog"]),
    ("cold", "cold_chilly", F, "keep the {X} {W} in the fridge.",
     ["milk", "juice", "salad", "butter"]),
]


@dataclass(frozen=True)
class Item:
    word: str
    sense: str
    concept: str
    register: str
    template: str  # template id, word/sense/index
    filler: str
    text: str


def templates():
    """[(template_id, word, sense, register, template, fillers)]."""
    out, seen = [], {}
    for word, sense, reg, tpl, fillers in _T:
        k = (word, sense)
        seen[k] = seen.get(k, 0) + 1
        out.append((f"{word}/{sense}/{seen[k] - 1}", word, sense, reg, tpl, fillers))
    return out


def build_corpus():
    items = []
    for tid, word, sense, reg, tpl, fillers in templates():
        for x in fillers:
            text = tpl.replace("{X}", x).replace("{W}", word)
            items.append(Item(word, sense, concept_of(word, sense), reg, tid, x, text))
    return items


# Matched substitution (a diagnostic, not a gate): both anchors are put in
# the same neutral frames, so their masked vectors are identical frame by
# frame and the masked-only vector has no own-vs-other margin by
# construction. Frames share no template with the target words.
MATCHED_FRAMES = [
    ("the {X} was {W}.", ["weather", "lake", "party", "view"]),
    ("it felt {W} at the {X}.", ["beach", "cabin", "concert", "park"]),
    ("honestly the {X} was pretty {W}.", ["evening", "trip", "room", "game"]),
    ("we thought the {X} looked {W}.", ["sky", "water", "city", "garden"]),
    ("everyone said the {X} felt {W}.", ["morning", "hall", "show", "ride"]),
    ("that {X} was so {W}.", ["night", "wind", "movie", "swim"]),
    ("the {X} turned {W} by evening.", ["day", "weather", "mood", "air"]),
    ("my {X} was {W} today.", ["walk", "morning", "lunch", "run"]),
]


def build_matched():
    items = []
    for k, (tpl, fillers) in enumerate(MATCHED_FRAMES):
        for word in ANCHORS:
            sense = INVENTORY[word][0][0]
            for x in fillers:
                text = tpl.replace("{X}", x).replace("{W}", word)
                items.append(Item(word, sense, concept_of(word, sense), "neutral",
                                  f"frame/{k}", x, text))
    return items
