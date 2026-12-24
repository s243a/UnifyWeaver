# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Fresh made-up corpus for the masked-context sense mapping (draft).

docs/proposals/MASKED_CONTEXT_SENSE_MAPPING.md §3, with the widened
inventory dot cleared on Dec 24. Every sentence is built here from a
template with one target slot {W} and one filler slot {X}; nothing comes
from private data. A *family* is one template (or a cue-swapped group of
templates that must stay on one side of a split); its fillers are variants,
not independent samples.

Roles:
  primary praise transfer: sick, cool, wicked, sweet (held-out rare sick/great)
  second rare target:      cool/chilly, with the cold donors chilly, icy
  excluded (tokenizer):    frosty (frost ##y); rows kept, scored nowhere
  exploratory illness:     rough, green (and sick/ill)
  POS controls:            can, fly (outside every primary macro)

Status: written Dec 24 and model-reviewed once, blind (review_v1.jsonl):
three fresh model sessions labelled reading, naturalness and register for
every sentence, shown only the word and the two glosses below, not the
intended sense or role. The labels in _T are the writer's intent; support()
decides what survives. Model-reviewed, not human-checked.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

# word -> [(sense, concept)]
INVENTORY = {
    "sick": [("ill", "illness"), ("great", "praise")],
    "cool": [("chilly", "cold_temp"), ("excellent", "praise")],
    "wicked": [("evil", "evil"), ("great", "praise")],
    "sweet": [("sugary", "taste_sweet"), ("great", "praise")],
    "chilly": [("cold", "cold_temp"), ("unfriendly", "aloof")],
    "frosty": [("cold", "cold_temp"), ("unfriendly", "aloof")],
    "icy": [("cold", "cold_temp"), ("unfriendly", "aloof")],
    "rough": [("coarse", "texture"), ("unwell", "illness")],
    "green": [("colour", "colour"), ("nauseous", "illness")],
    "can": [("container", "container"), ("able", "able")],
    "fly": [("insect", "insect"), ("travel_by_air", "travel_by_air")],
}
# Declared before any run (Dec 24). ill is a known risk: it has a slang praise
# reading of its own; anchor quality is measured, not assumed.
CONCEPT_ANCHOR = {"praise": "awesome", "cold_temp": "cold", "illness": "ill"}
# Anchors withdrawn after the tokenizer preflight (bert-base-uncased @86b5e09,
# Dec 24), on the single-WordPiece rule alone, before any fit. dot: no new
# geometric choice; the aloof senses keep their ids and glosses and use the raw
# word direction, and no aloof-transfer claim is made.
RETIRED_ANCHORS = {"aloof": ("unfriendly", "un ##fr ##ien ##dly")}
# Words removed from the locked experiment on the same rule. Their rows and
# labels stay in the files; they are scored nowhere and get no replacement.
TOKENIZER_EXCLUDED = {"frosty": "frost ##y"}
SECONDARY_ANCHOR_CONTROLS = {"illness": "illness"}  # a different-POS control, never swapped in afterwards
PRIMARY_WORDS = ("sick", "cool", "wicked", "sweet")
COLD_DONORS = ("chilly", "icy")
EXPLORATORY_WORDS = ("rough", "green")
POS_CONTROLS = ("can", "fly")
RARE_TARGETS = (("sick", "great"), ("cool", "chilly"))
RARE_K = (0, 2, 6)

# The two glosses the blind reviewers saw for each word (options in name order).
REVIEW_GLOSS = {
    "can": {
        "able": "is able to",
        "container": "a metal container"
    },
    "chilly": {
        "cold": "cold (temperature)",
        "unfriendly": "unfriendly, cool in manner"
    },
    "cool": {
        "chilly": "somewhat cold (temperature)",
        "excellent": "slang: excellent, fashionable, impressive"
    },
    "fly": {
        "insect": "the insect",
        "travel_by_air": "to travel by plane"
    },
    "frosty": {
        "cold": "cold, covered in frost (temperature)",
        "unfriendly": "unfriendly, cold in manner"
    },
    "green": {
        "colour": "the colour green",
        "nauseous": "looking sick, nauseous"
    },
    "icy": {
        "cold": "cold, covered in ice (temperature)",
        "unfriendly": "unfriendly, hostile in manner"
    },
    "rough": {
        "coarse": "coarse, uneven surface or texture",
        "unwell": "feeling unwell, ill"
    },
    "sick": {
        "great": "slang: excellent, impressive",
        "ill": "physically ill, unwell"
    },
    "sweet": {
        "great": "slang: excellent, delightful news",
        "sugary": "tasting of sugar"
    },
    "wicked": {
        "evil": "morally bad, evil",
        "great": "slang: excellent"
    }
}

F, C = "formal", "casual"

# (word, sense, register, template, fillers). One row = one family unless it
# is listed in MINIMAL_PAIRS. Fillers never contain an inventory word.
_T = [
    # ---- sick / ill ----
    ("sick", "ill", F, "the patient in {X} was too {W} to answer questions.", ["room four", "the end bed", "ward six"]),
    ("sick", "ill", F, "half of the {X} felt {W} after the flu went around.", ["office", "choir", "class"]),
    ("sick", "ill", F, "the nurse noticed that the {X} looked {W} and pale.", ["boy", "old man", "visitor"]),
    ("sick", "ill", F, "he stayed in bed because he was {W} with a fever {X}.", ["all week", "again", "since monday"]),
    ("sick", "ill", F, "the vet said the {X} had been {W} for several days.", ["dog", "horse", "cat"]),
    ("sick", "ill", F, "she was {W} on the morning of the {X} and could not attend.", ["exam", "wedding", "interview"]),
    ("sick", "ill", F, "anyone who feels {W} should stay away from the {X}.", ["clinic", "kitchen", "nursery"]),
    ("sick", "ill", C, "ugh i've been {W} in bed with a fever all {X}.", ["weekend", "week", "day"]),
    ("sick", "ill", C, "my {X} is {W} again so i'm staying home with her.", ["kid", "daughter", "little sister"]),
    ("sick", "ill", C, "felt so {W} after the {X} i had to lie down.", ["flight", "boat trip", "long drive"]),
    ("sick", "ill", C, "bro i was so {W} after that {X}, couldn't even get up.", ["kebab", "night out", "flight"]),
    ("sick", "ill", C, "staying in tonight, i'm {W} and my {X} hurts.", ["throat", "head", "stomach"]),
    # ---- sick / great ----
    ("sick", "great", C, "dude that {X} you landed was {W}!", ["kickflip", "trick", "jump"]),
    ("sick", "great", C, "the guitar solo at the {X} was {W} lol.", ["gig", "show", "festival"]),
    ("sick", "great", C, "your new {X} is honestly {W}, where'd you get it?", ["jacket", "board", "bike"]),
    ("sick", "great", C, "ngl the graphics in that {X} are {W}.", ["game", "trailer", "demo"]),
    ("sick", "great", C, "bro the {X} last night was {W}, best one yet.", ["party", "match", "set"]),
    ("sick", "great", C, "that goal in the {X} was {W}, did you see it?", ["final", "second half", "derby"]),
    ("sick", "great", C, "the beat on this {X} is {W}, i keep replaying it.", ["track", "mixtape", "remix"]),
    ("sick", "great", C, "omg the view from the {X} was {W}!", ["rooftop", "summit", "ferris wheel"]),
    ("sick", "great", C, "the drop at the {X} was so {W}, crowd went wild.", ["rave", "concert", "club"]),
    ("sick", "great", C, "his {X} on the halfpipe was {W} haha.", ["run", "spin", "landing"]),
    # ---- cool / chilly ----
    ("cool", "chilly", F, "the {X} stays {W} even in the middle of summer.", ["cellar", "cave", "stone church"]),
    ("cool", "chilly", F, "keep the {X} in a {W}, dry place away from sunlight.", ["seeds", "flour", "medicine"]),
    ("cool", "chilly", F, "by evening the air over the {X} had turned {W}.", ["lake", "valley", "harbour"]),
    ("cool", "chilly", F, "the {X} felt {W} against her skin after the hot walk.", ["water", "breeze", "shade"]),
    ("cool", "chilly", F, "the forecast says tomorrow will be {W} and cloudy in the {X}.", ["north", "morning", "hills"]),
    ("cool", "chilly", F, "let the {X} rest until it is {W} enough to touch.", ["pan", "cake", "kettle"]),
    ("cool", "chilly", C, "it's kinda {W} out tonight, grab your {X}.", ["hoodie", "coat", "scarf"]),
    ("cool", "chilly", C, "the {X} was nice and {W} after the heatwave lol.", ["basement", "pool", "breeze"]),
    ("cool", "chilly", F, "a {W} wind came off the {X} before the rain.", ["sea", "mountains", "river"]),
    ("cool", "chilly", F, "the {X} were {W} to the touch in the early morning.", ["tiles", "railings", "benches"]),
    ("cool", "chilly", C, "ngl it's pretty {W} in the {X} today, bring a jacket.", ["park", "stadium", "garden"]),
    ("cool", "chilly", C, "lol the {X} got {W} fast once the sun went down.", ["patio", "campsite", "rooftop"]),
    ("cool", "chilly", C, "dude the {X} is {W} af, my hands are numb.", ["lake", "pool", "river"]),
    ("cool", "chilly", C, "it's way too {W} for shorts at the {X} rn.", ["beach", "pier", "skatepark"]),
    # ---- cool / excellent ----
    ("cool", "excellent", C, "your new {X} is really {W}, i love it.", ["haircut", "tattoo", "sticker"]),
    ("cool", "excellent", C, "that {X} you showed me was so {W}!", ["magic trick", "video", "drawing"]),
    ("cool", "excellent", C, "the museum had a {W} {X} about robots.", ["exhibit", "display", "workshop"]),
    ("cool", "excellent", C, "omg the ending of that {X} was {W}.", ["movie", "episode", "book"]),
    ("cool", "excellent", F, "the children thought the science {X} was very {W}.", ["fair", "show", "lesson"]),
    ("cool", "excellent", C, "dude, the {X} at the arcade is {W}, come try it.", ["racing game", "claw machine", "vr booth"]),
    ("cool", "excellent", C, "it was {W} to meet the {X} after the show.", ["band", "cast", "author"]),
    ("cool", "excellent", C, "my brother got a {W} {X} for his birthday.", ["drone", "skateboard", "telescope"]),
    ("cool", "excellent", F, "the students found the visiting {X} genuinely {W} and inspiring.", ["astronaut", "inventor", "pilot"]),
    ("cool", "excellent", C, "that {X} trick you did was {W} haha.", ["card", "yo-yo", "coin"]),
    # ---- wicked / evil ----
    ("wicked", "evil", F, "in the story, the {X} was {W} and cruel to everyone.", ["queen", "stepmother", "sorcerer"]),
    ("wicked", "evil", F, "the sermon warned that {W} deeds would be {X}.", ["punished", "judged", "remembered"]),
    ("wicked", "evil", F, "the villagers feared the {W} {X} who lived in the tower.", ["witch", "baron", "wizard"]),
    ("wicked", "evil", F, "it was a {W} thing to lie to the {X} like that.", ["children", "widow", "court"]),
    ("wicked", "evil", F, "the old {X} described the tyrant as truly {W}.", ["chronicle", "ballad", "legend"]),
    ("wicked", "evil", F, "the {X} called the scheme {W} and dishonest.", ["judge", "bishop", "council"]),
    ("wicked", "evil", F, "he had a {W} plan to ruin the {X}.", ["harvest", "festival", "family business"]),
    ("wicked", "evil", F, "the fairy tale ends when the {W} {X} is finally defeated.", ["giant", "king", "troll"]),
    ("wicked", "evil", F, "the prisoner admitted his {W} acts before the {X}.", ["tribunal", "priest", "jury"]),
    ("wicked", "evil", F, "the play's {W} {X} schemes against the young prince.", ["uncle", "duke", "advisor"]),
    ("wicked", "evil", C, "the {X} in that show is so {W} lol, i hate her.", ["villain", "stepmom", "queen"]),
    ("wicked", "evil", C, "ngl the {X} in that movie was {W}, he poisoned everyone.", ["sorcerer", "uncle", "king"]),
    ("wicked", "evil", C, "omg the {X} in chapter ten is so {W}, she lied to everyone.", ["witch", "aunt", "governess"]),
    # ---- wicked / great ----
    ("wicked", "great", C, "that {X} was {W}, mate, best one all year.", ["gig", "festival", "match"]),
    ("wicked", "great", C, "your new {X} looks {W}!", ["trainers", "bike", "phone case"]),
    ("wicked", "great", C, "the {X} at the skate park were {W} today.", ["tricks", "jumps", "ramps"]),
    ("wicked", "great", C, "we had a {W} time at the {X} last night.", ["party", "fair", "concert"]),
    ("wicked", "great", C, "ngl that {X} is {W}, lend it to me?", ["game", "jacket", "album"]),
    ("wicked", "great", C, "the {X} on that track is {W} haha.", ["bassline", "chorus", "drop"]),
    ("wicked", "great", C, "you got tickets to the {X}? that's {W}!", ["final", "premiere", "show"]),
    ("wicked", "great", C, "the fireworks over the {X} were {W}.", ["river", "pier", "castle"]),
    ("wicked", "great", C, "honestly the {X} he pulled off was {W}.", ["save", "header", "comeback"]),
    ("wicked", "great", C, "this {X} is {W}, we should come back next week.", ["arcade", "cafe", "water park"]),
    # ---- sweet / sugary ----
    ("sweet", "sugary", F, "the {X} tasted too {W} for most of the guests.", ["sauce", "punch", "icing"]),
    ("sweet", "sugary", F, "ripe {X} are naturally {W} and need no sugar.", ["figs", "mangoes", "dates"]),
    ("sweet", "sugary", F, "the recipe makes the {X} slightly {W} and sticky.", ["glaze", "bread", "rice"]),
    ("sweet", "sugary", F, "the chef said the {X} should be {W} but not heavy.", ["dessert", "syrup", "custard"]),
    ("sweet", "sugary", F, "the {X} from the orchard were {W} and juicy.", ["peaches", "apples", "pears"]),
    ("sweet", "sugary", F, "she found the {X} far too {W} to finish.", ["cake", "lemonade", "cocktail"]),
    ("sweet", "sugary", C, "this {X} is way too {W} lol, my teeth hurt.", ["milkshake", "cereal", "frosting"]),
    ("sweet", "sugary", C, "the {X} at the fair was super {W} and sticky.", ["candy floss", "fudge", "toffee"]),
    ("sweet", "sugary", F, "the wine was {W} rather than dry, which suited the {X}.", ["dessert", "cheese", "fruit"]),
    ("sweet", "sugary", F, "the {X} turned {W} as it caramelised in the pan.", ["onion", "sauce", "butter"]),
    ("sweet", "sugary", C, "ugh this {X} is too {W}, did you add extra sugar?", ["coffee", "tea", "smoothie"]),
    ("sweet", "sugary", C, "lol the {X} at that cafe is so {W} it hurts.", ["hot chocolate", "latte", "pancake syrup"]),
    ("sweet", "sugary", C, "these {X} are super {W}, want one?", ["cherries", "grapes", "strawberries"]),
    ("sweet", "sugary", C, "the {X} came out way too {W} again lol.", ["cookies", "brownies", "muffins"]),
    # ---- sweet / great ----
    ("sweet", "great", C, "you got the {X}? {W}, congrats!", ["job", "internship", "scholarship"]),
    ("sweet", "great", C, "that {X} you just did was {W} dude.", ["jump", "trick", "move"]),
    ("sweet", "great", C, "the new {X} looks {W}, nice work.", ["website", "logo", "poster"]),
    ("sweet", "great", C, "free {X} tonight? {W}!", ["pizza", "tickets", "drinks"]),
    ("sweet", "great", C, "we scored front-row seats at the {X}, so {W}.", ["concert", "game", "show"]),
    ("sweet", "great", C, "your {X} came out {W}, how'd you do that?", ["edit", "mix", "render"]),
    ("sweet", "great", C, "the ride on the new {X} was {W}, let's go again.", ["coaster", "zipline", "water slide"]),
    ("sweet", "great", C, "omg the {X} on that car is {W}.", ["paint job", "rims", "spoiler"]),
    ("sweet", "great", C, "dude the {X} we got is {W}, way better than last year.", ["campsite", "apartment", "booth"]),
    ("sweet", "great", C, "that last-minute {X} was {W}, we won!", ["goal", "basket", "catch"]),
    # ---- chilly / cold ----
    ("chilly", "cold", F, "the {X} was {W} before the heating came on.", ["hall", "classroom", "church"]),
    ("chilly", "cold", F, "it turned {W} once the sun went behind the {X}.", ["hills", "clouds", "trees"]),
    ("chilly", "cold", F, "bring a jumper, because the {X} gets {W} at night.", ["desert", "cabin", "coast"]),
    ("chilly", "cold", F, "the morning was {W} and damp along the {X}.", ["canal", "shore", "towpath"]),
    ("chilly", "cold", C, "it's so {W} in this {X}, shut the window pls.", ["room", "office", "car"]),
    ("chilly", "cold", F, "a {W} draught came under the {X}.", ["door", "floorboards", "window frame"]),
    ("chilly", "cold", C, "the {X} was {W} so we went in early lol.", ["beach", "picnic", "bonfire"]),
    ("chilly", "cold", F, "the {X} remained {W} well into the spring.", ["nights", "evenings", "mornings"]),
    # ---- chilly / unfriendly ----
    ("chilly", "unfriendly", F, "the {X} gave the newcomers a {W} reception.", ["committee", "neighbours", "staff"]),
    ("chilly", "unfriendly", F, "relations between the two {X} remained {W} for years.", ["families", "countries", "firms"]),
    ("chilly", "unfriendly", F, "her reply to the {X} was polite but {W}.", ["invitation", "apology", "request"]),
    ("chilly", "unfriendly", F, "the meeting with the {X} was {W} and short.", ["landlord", "director", "inspector"]),
    ("chilly", "unfriendly", C, "his {X} were so {W} to me at dinner, idk why.", ["parents", "cousins", "friends"]),
    ("chilly", "unfriendly", F, "the critic's {X} of the novel was distinctly {W}.", ["review", "assessment", "verdict"]),
    ("chilly", "unfriendly", F, "after the argument the {X} grew {W} between them.", ["silence", "mood", "atmosphere"]),
    ("chilly", "unfriendly", F, "the {X} received a {W} welcome from the locals.", ["tourists", "inspectors", "developers"]),
    # ---- frosty / cold ----
    ("frosty", "cold", F, "the {X} were {W} when we set out at dawn.", ["fields", "roads", "hedges"]),
    ("frosty", "cold", F, "a {W} morning left ice on the {X}.", ["windscreen", "pond", "path"]),
    ("frosty", "cold", F, "the {X} looked white and {W} in the moonlight.", ["lawn", "rooftops", "meadow"]),
    ("frosty", "cold", C, "it was super {W} out, the {X} was all white lol.", ["car", "grass", "pavement"]),
    ("frosty", "cold", F, "they walked across the {W} {X} towards the farm.", ["field", "pasture", "common"]),
    ("frosty", "cold", F, "the nights in the {X} were clear and {W}.", ["mountains", "valley", "north"]),
    ("frosty", "cold", F, "the {X} glittered on that {W} winter morning.", ["branches", "fences", "rooftops"]),
    ("frosty", "cold", F, "the glass of the {X} was {W} after the clear night.", ["greenhouse", "window", "car"]),
    # ---- frosty / unfriendly ----
    ("frosty", "unfriendly", F, "the {X} gave him a {W} look and turned away.", ["receptionist", "waiter", "clerk"]),
    ("frosty", "unfriendly", F, "talks between the {X} ended on a {W} note.", ["unions", "ministers", "rivals"]),
    ("frosty", "unfriendly", F, "her tone with the {X} was {W} after the delay.", ["courier", "builder", "agent"]),
    ("frosty", "unfriendly", C, "my {X} was kinda {W} with me today, did i do something?", ["boss", "roommate", "teacher"]),
    ("frosty", "unfriendly", F, "the {X} offered only a {W} greeting.", ["host", "ambassador", "neighbour"]),
    ("frosty", "unfriendly", F, "the {X} between the two leaders remained {W}.", ["relationship", "exchange", "handshake"]),
    ("frosty", "unfriendly", F, "the {X} met the proposal with a {W} silence.", ["board", "panel", "audience"]),
    ("frosty", "unfriendly", F, "the old {X} had been {W} ever since the dispute.", ["friends", "partners", "neighbours"]),
    # ---- icy / cold ----
    ("icy", "cold", F, "drivers were warned that the {X} would be {W} overnight.", ["roads", "bridges", "junctions"]),
    ("icy", "cold", F, "an {W} wind blew across the {X}.", ["moor", "harbour", "plain"]),
    ("icy", "cold", F, "the water in the {X} was {W} even in june.", ["lake", "stream", "fjord"]),
    ("icy", "cold", C, "the {X} was so {W} i nearly slipped lol.", ["sidewalk", "driveway", "parking lot"]),
    ("icy", "cold", F, "her hands were {W} after the walk along the {X}.", ["beach", "ridge", "pier"]),
    ("icy", "cold", F, "the {X} turned {W} after the overnight freeze.", ["steps", "path", "puddles"]),
    ("icy", "cold", F, "the climbers faced {W} conditions near the {X}.", ["summit", "glacier", "pass"]),
    ("icy", "cold", F, "the {X} was {W} and hard to stand on.", ["slope", "ramp", "deck"]),
    # ---- icy / unfriendly ----
    ("icy", "unfriendly", F, "the {X} replied with an {W} stare.", ["clerk", "headmaster", "guard"]),
    ("icy", "unfriendly", F, "her voice grew {W} when the {X} came up.", ["subject", "question", "rumour"]),
    ("icy", "unfriendly", F, "the {X} treated the reporters with {W} politeness.", ["minister", "manager", "spokesman"]),
    ("icy", "unfriendly", C, "the {X} was so {W} when we asked for a refund.", ["cashier", "manager", "receptionist"]),
    ("icy", "unfriendly", F, "the {X} fell into an {W} silence after the remark.", ["table", "room", "meeting"]),
    ("icy", "unfriendly", F, "the {X} sent an {W} reply to the complaint.", ["company", "council", "landlord"]),
    ("icy", "unfriendly", F, "there was an {W} distance between the {X}.", ["brothers", "colleagues", "rivals"]),
    ("icy", "unfriendly", F, "the {X} gave the latecomer an {W} welcome.", ["teacher", "host", "chairman"]),
    # ---- rough / coarse ----
    ("rough", "coarse", F, "the {X} felt {W} under her fingers.", ["bark", "stone", "fabric"]),
    ("rough", "coarse", F, "sand the {X} until it is no longer {W}.", ["table", "shelf", "frame"]),
    ("rough", "coarse", F, "the {X} was {W} and covered in splinters.", ["plank", "fence", "handle"]),
    ("rough", "coarse", F, "his hands were {W} from years of work on the {X}.", ["farm", "docks", "building sites"]),
    ("rough", "coarse", C, "this {X} is so {W} it scratches lol.", ["sweater", "towel", "blanket"]),
    ("rough", "coarse", F, "the path became {W} and stony near the {X}.", ["ridge", "quarry", "cliffs"]),
    ("rough", "coarse", F, "the {X} had a {W} surface that caught the light.", ["wall", "pot", "sculpture"]),
    ("rough", "coarse", F, "the cat's tongue felt {W} on the {X}.", ["hand", "cheek", "finger"]),
    # ---- rough / unwell ----
    ("rough", "unwell", C, "i feel {W} today, think i'm coming down with {X}.", ["something", "the flu", "a bug"]),
    ("rough", "unwell", C, "you look {W}, mate, maybe go home and {X}.", ["rest", "sleep", "lie down"]),
    ("rough", "unwell", F, "she felt {W} all morning and missed the {X}.", ["lecture", "meeting", "service"]),
    ("rough", "unwell", C, "been feeling pretty {W} since the {X}, might see a doctor.", ["weekend", "trip", "flight"]),
    ("rough", "unwell", F, "the {X} said he still felt {W} after the fever broke.", ["patient", "boy", "runner"]),
    ("rough", "unwell", C, "ugh i'm so {W} with this {X}.", ["chest infection", "sore throat", "stomach bug"]),
    ("rough", "unwell", F, "he looked {W} and pale when he came back from the {X}.", ["hospital", "clinic", "doctor"]),
    ("rough", "unwell", C, "my {X} felt {W} so she stayed off school.", ["daughter", "son", "niece"]),
    # ---- green / colour ----
    ("green", "colour", F, "the {X} were painted {W} to match the hedge.", ["shutters", "railings", "doors"]),
    ("green", "colour", F, "after the rain the {X} turned bright {W}.", ["hills", "lawn", "fields"]),
    ("green", "colour", F, "she wore a {W} dress to the {X}.", ["wedding", "gala", "dance"]),
    ("green", "colour", C, "his {X} is {W} now lol, he dyed it.", ["hair", "beard", "fringe"]),
    ("green", "colour", F, "the {X} had {W} leaves even in winter.", ["shrub", "hedge", "tree"]),
    ("green", "colour", F, "the {X} glowed {W} in the dark.", ["sign", "screen", "lamp"]),
    ("green", "colour", F, "the walls of the {X} were a pale {W}.", ["kitchen", "nursery", "study"]),
    ("green", "colour", C, "i bought a {W} {X} for the party.", ["hat", "shirt", "scarf"]),
    # ---- green / nauseous ----
    ("green", "nauseous", C, "he looked {W} after the {X} and had to sit down.", ["roller coaster", "boat ride", "spinning ride"]),
    ("green", "nauseous", F, "half the {X} turned {W} when the ferry hit the swell.", ["passengers", "class", "tour group"]),
    ("green", "nauseous", C, "you look a bit {W}, was it the {X}?", ["oysters", "curry", "car ride"]),
    ("green", "nauseous", F, "the {X} went {W} at the sight of the blood.", ["intern", "visitor", "student"]),
    ("green", "nauseous", C, "i went totally {W} on the {X} lol, never again.", ["teacups", "bus", "waltzer"]),
    ("green", "nauseous", F, "she felt {W} as the {X} pitched in the storm.", ["boat", "plane", "ship"]),
    ("green", "nauseous", C, "my {X} turned {W} halfway through the drive.", ["brother", "dog", "cousin"]),
    ("green", "nauseous", F, "the {X} looked {W} and asked to stop the car.", ["passenger", "child", "guest"]),
    # ---- can (POS control) ----
    ("can", "container", F, "she opened a {W} of {X} for lunch.", ["beans", "soup", "tuna"]),
    ("can", "container", F, "recycle the {W} after you rinse out the {X}.", ["sauce", "paint", "syrup"]),
    ("can", "container", C, "grab me a {W} of {X} from the fridge.", ["soda", "cola", "lemonade"]),
    ("can", "container", F, "the {W} of {X} had rusted at the edges.", ["paint", "oil", "polish"]),
    ("can", "container", F, "there was one {W} of {X} left in the cupboard.", ["peaches", "tomatoes", "corn"]),
    ("can", "container", F, "he kicked an empty {W} along the {X}.", ["street", "alley", "platform"]),
    ("can", "able", F, "the {X} {W} lift twice its own weight.", ["ant", "crane", "machine"]),
    ("can", "able", F, "only the {X} {W} approve the request.", ["manager", "director", "committee"]),
    ("can", "able", C, "my {X} {W} speak three languages lol.", ["cousin", "roommate", "neighbour"]),
    ("can", "able", F, "the {X} {W} hold up to fifty people.", ["hall", "boat", "lift"]),
    ("can", "able", F, "visitors {W} buy tickets at the {X}.", ["gate", "kiosk", "front desk"]),
    ("can", "able", F, "the {X} {W} run for hours without charging.", ["drone", "laptop", "radio"]),
    # ---- fly (POS control) ----
    ("fly", "insect", F, "a {W} landed on the {X}.", ["window", "jam", "table"]),
    ("fly", "insect", F, "the {W} kept buzzing around the {X}.", ["lamp", "fruit bowl", "kitchen"]),
    ("fly", "insect", C, "there's a {W} in my {X} ugh.", ["soup", "drink", "coffee"]),
    ("fly", "insect", F, "the spider caught a {W} in the {X}.", ["corner", "doorway", "garden"]),
    ("fly", "insect", F, "the cow flicked its tail at a {W} near the {X}.", ["fence", "trough", "gate"]),
    ("fly", "insect", F, "a single {W} crawled across the {X}.", ["ceiling", "page", "plate"]),
    ("fly", "travel_by_air", F, "we will {W} to {X} on friday.", ["madrid", "boston", "tokyo"]),
    ("fly", "travel_by_air", F, "the team will {W} home after the {X}.", ["final", "tournament", "conference"]),
    ("fly", "travel_by_air", C, "i'd rather {W} than take the {X} lol.", ["train", "bus", "ferry"]),
    ("fly", "travel_by_air", F, "the delegates {W} out of {X} tomorrow.", ["geneva", "nairobi", "lima"]),
    ("fly", "travel_by_air", F, "it is cheaper to {W} in the {X}.", ["winter", "off-season", "spring"]),
    ("fly", "travel_by_air", F, "the doctors will {W} the {X} to the city hospital.", ["patient", "child", "donor organ"]),
]

# Cue-swapped groups that must share a family (and so a split side): the same
# frame with one cue changed so the word's reading flips.
MINIMAL_PAIRS = [
    ("sick", [("ill", C, "ugh i'm so {W} today, fever and {X}.", ["chills", "a headache", "a cough"]),
              ("great", C, "omg that show was so {W} today, crowd and {X}.", ["lights", "music", "everything"])]),
    ("cool", [("chilly", F, "the evening by the {X} was {W}, so we wore coats.", ["lake", "river", "sea"]),
              ("excellent", C, "the evening by the {X} was {W}, best night ever.", ["lake", "river", "sea"])]),
    ("sweet", [("sugary", F, "the {X} was {W}, almost like candy.", ["tea", "wine", "sauce"]),
               ("great", C, "the {X} was {W}, we won tickets!", ["raffle", "contest", "draw"])]),
]

# Frames that fit both senses, for the abstention set only (never gold-labelled
# into training or the primary).
AMBIGUOUS = [
    ("sick", "honestly the whole {X} was pretty {W}.", ["weekend", "trip", "day"]),
    ("cool", "the {X} was {W}, i guess.", ["evening", "room", "place"]),
    ("wicked", "people said the {X} was {W}.", ["new owner", "headmaster", "film"]),
    ("sweet", "everyone agreed it was {W} of the {X}.", ["host", "neighbours", "staff"]),
    ("chilly", "the reception at the {X} was {W}.", ["hall", "embassy", "lodge"]),
    ("icy", "it was an {W} start at the {X}.", ["meeting", "match", "office"]),
]


# ---------------------------------------------------------------------------
# Version 2 additions (Dec 24, after the second blind pass and dot's rules).
# v1 rows and their labels stay untouched. Repairs get new family IDs and are
# reviewed again as whole families; nothing is rescued into a v1 family.

# v1 families taken out of the main corpus. They stay in the record.
# A v2 repair that turned out to repeat a v1 template word for word; its rows
# were reviewed in batch 2 but are not part of the corpus.
WITHDRAWN_V2 = {
    "the {X} tasted too {W} for most of the guests.": "repeats v1 sweet/sugary/0",
}

DROPPED_FAMILIES = {
    "cool/chilly/12": "slang frame ('af') fights the temperature reading; dot: drop from main, "
                      "cue conflicts go to the challenge set",
}

# (word, sense, register, template, fillers, replaces) -- replaces names the v1
# family a repair stands in for, or None for a new independent family.
_T_V2 = [
    # repairs of families that failed either blind pass
    ("chilly", "cold", C, "it got so {W} at the {X} that we went inside early lol.", ["campsite", "beach", "bus stop"], "chilly/cold/6"),
    ("chilly", "unfriendly", F, "the committee's {X} to the proposal was distinctly {W}.", ["response", "reply", "reaction"], "chilly/unfriendly/5"),
    ("frosty", "cold", F, "the {X} were {W} after the clear night.", ["car windows", "fields", "rooftops"], "frosty/cold/7"),
    ("sick", "ill", F, "he stayed in bed {X} because he was {W} with a fever.", ["all week", "for three days", "over the weekend"], "sick/ill/3"),
    ("sick", "ill", F, "staff who feel {W} are asked to stay away from the {X}.", ["office", "kitchen", "nursery"], "sick/ill/6"),
    ("sweet", "great", C, "you got front row seats for the {X}? {W}!", ["final", "concert", "premiere"], "sweet/great/5"),
    ("sweet", "great", C, "that {X} has {W} rims!", ["car", "truck", "motorbike"], "sweet/great/7"),
    ("sweet", "sugary", F, "the {X} turns {W} as the sugar caramelises.", ["onion", "sauce", "glaze"], "sweet/sugary/9"),
    ("wicked", "great", C, "your new {X} look {W}!", ["trainers", "boots", "headphones"], "wicked/great/1"),
    ("rough", "coarse", F, "the {X} had a {W} surface that scratched the skin.", ["old table", "bark", "stone wall"], "rough/coarse/6"),
    ("rough", "coarse", F, "the cat's tongue felt {W} against her {X}.", ["hand", "cheek", "arm"], "rough/coarse/7"),
    ("rough", "unwell", C, "ugh i feel {W} today, this {X} is killing me.", ["cough", "hangover", "sore throat"], "rough/unwell/5"),
    ("rough", "unwell", C, "my {X} felt {W} this morning so she stayed off school.", ["daughter", "sister", "niece"], "rough/unwell/7"),
    ("green", "nauseous", C, "halfway through the {X} he turned {W} and asked to stop.", ["drive", "boat trip", "bus ride"], "green/nauseous/6"),
    # new independent families where support was thin
    ("cool", "chilly", C, "ngl it's kinda {W} out tonight, bring a {X}.", ["hoodie", "jacket", "scarf"], None),
    ("cool", "chilly", C, "the {X} got really {W} after sunset lol.", ["beach", "desert", "park"], None),
    ("chilly", "cold", C, "omg it's so {W} in this {X}, my teeth are chattering.", ["classroom", "tent", "flat"], None),
    ("chilly", "cold", C, "ugh the {X} is {W} this morning, wear gloves.", ["walk to school", "bus stop", "platform"], None),
    ("frosty", "cold", C, "the {X} was all {W} this morning, had to scrape it lol.", ["windscreen", "car roof", "side mirror"], None),
    ("frosty", "cold", C, "it was {W} out, the {X} crunched under my boots.", ["grass", "path", "lawn"], None),
    ("icy", "cold", C, "careful, the {X} is super {W}, i nearly slipped.", ["driveway", "path", "sidewalk"], None),
    ("icy", "cold", C, "the {X} was {W} so we stayed in lol.", ["road", "pavement", "hill"], None),
    ("chilly", "unfriendly", C, "she was kinda {W} with me at the {X}, no idea why.", ["party", "office", "gym"], None),
    ("frosty", "unfriendly", C, "things got pretty {W} between them after the {X} lol.", ["breakup", "argument", "group chat drama"], None),
    ("icy", "unfriendly", C, "he gave me an {W} stare across the {X}, so awkward.", ["room", "table", "bar"], None),
    ("wicked", "great", C, "that {X} was {W}, we have to go again!", ["ride", "gig", "trip"], None),
    ("wicked", "great", C, "the {X} on that track is {W}.", ["bassline", "guitar riff", "chorus"], None),
    ("sweet", "great", C, "{W}, the {X} is on for tonight!", ["match", "party", "show"], None),
    ("sweet", "great", C, "got the {X} for half price, {W}!", ["tickets", "jacket", "console"], None),
    ("cool", "excellent", C, "your {X} is so {W}, where did you get it?", ["jacket", "hat", "phone case"], None),
    ("cool", "excellent", C, "that {X} was {W}, let's watch it again.", ["film", "episode", "trailer"], None),
    ("wicked", "evil", C, "the {X} in that show is so {W}, i hate her.", ["stepmother", "queen", "witch"], None),
    ("wicked", "evil", C, "that's a {W} thing to do to a {X} tbh.", ["kid", "puppy", "friend"], None),
]

# True matched frames: same word, same frame and register; only the clause
# that carries the sense changes. Each pair is one family.
MATCHED_V2 = [
    ("cool", C, [("chilly", "the {X} is so {W}, i need a jacket."), ("excellent", "the {X} is so {W}, i love it here.")],
     ["cabin", "lake house", "beach"]),
    ("sick", C, [("ill", "i was {W} at the {X}, threw up twice."), ("great", "i was {W} at the {X}, scored twice.")],
     ["match", "game", "tournament"]),
    ("wicked", C, [("evil", "the {X} was {W}, it ruined everyone's day."), ("great", "the {X} was {W}, it made everyone's day.")],
     ["prank", "joke", "surprise"]),
    ("sweet", C, [("sugary", "the {X} was {W}, like pure sugar."), ("great", "the {X} was {W}, we got it for free.")],
     ["lemonade", "cake", "fudge"]),
    ("frosty", F, [("cold", "the {X} was {W}, so the heating was turned up."), ("unfriendly", "the {X} was {W}, and the hosts barely spoke.")],
     ["dining room", "morning", "evening"]),
]

# Cue-conflict challenge set (dot): competing register and temperature cues.
# Never primary gold; reviewed independently; scored on its own.
CHALLENGE_V2 = [
    ("cool", "bro the {X} was {W}, i was literally shivering lol.", ["lake", "pool", "sea"]),
    ("cool", "this {X} is {W} af, perfect for a hot day.", ["pool", "drink", "shade"]),
    ("chilly", "the vibes at the {X} were {W} ngl, nobody talked and it was freezing.", ["party", "camp", "cabin"]),
]

# More frames meant to fit both senses, for the abstention set only.
AMBIGUOUS_V2 = [
    ("cool", "the {X} felt {W}.", ["morning", "room", "place"]),
    ("sick", "honestly that {X} was {W}.", ["night", "trip", "weekend"]),
    ("wicked", "the {X} was truly {W}.", ["twist", "ending", "grin"]),
    ("frosty", "things were {W} at the {X}.", ["lodge", "station", "camp"]),
    ("chilly", "the {X} felt {W} when we arrived.", ["house", "office", "party"]),
    ("icy", "it was an {W} {X}.", ["evening", "welcome", "night"]),
]


@dataclass(frozen=True)
class Item:
    word: str
    sense: str
    concept: str
    register: str
    family: str
    template: str
    filler: str
    text: str
    role: str


def concept_of(word, sense):
    for s, c in INVENTORY[word]:
        if s == sense:
            return c
    raise KeyError((word, sense))


def role_of(word):
    if word in PRIMARY_WORDS:
        return "primary"
    if word in TOKENIZER_EXCLUDED:
        return "excluded"
    if word in COLD_DONORS:
        return "cold_donor"
    if word in EXPLORATORY_WORDS:
        return "exploratory"
    if word in POS_CONTROLS:
        return "pos_control"
    raise KeyError(word)


def _fill(word, tpl, x):
    return tpl.replace("{X}", x).replace("{W}", word)


def build_corpus():
    items, seen = [], {}
    for word, sense, reg, tpl, fillers in _T:
        k = (word, sense)
        seen[k] = seen.get(k, 0) + 1
        fam = f"{word}/{sense}/{seen[k] - 1}"
        for x in fillers:
            items.append(Item(word, sense, concept_of(word, sense), reg, fam, tpl, x,
                              _fill(word, tpl, x), role_of(word)))
    for k, (word, variants) in enumerate(MINIMAL_PAIRS):
        fam = f"{word}/pair/{k}"
        for sense, reg, tpl, fillers in variants:
            for x in fillers:
                items.append(Item(word, sense, concept_of(word, sense), reg, fam, tpl, x,
                                  _fill(word, tpl, x), role_of(word)))
    return items


def build_ambiguous():
    out = []
    for k, (word, tpl, fillers) in enumerate(AMBIGUOUS):
        for x in fillers:
            out.append({"word": word, "family": f"{word}/ambiguous/{k}", "text": _fill(word, tpl, x)})
    return out


def check(items):
    """Refuse a target that is not exactly once, or another inventory word or
    anchor in the sentence (a cue the gate should not get for free)."""
    others = (set(INVENTORY) | set(CONCEPT_ANCHOR.values()) | set(SECONDARY_ANCHOR_CONTROLS.values())
              | {a for a, _ in RETIRED_ANCHORS.values()})
    for it in items:
        toks = re.findall(r"[a-z]+", it.text.lower())
        if toks.count(it.word) != 1:
            raise ValueError(f"{it.word!r} occurs {toks.count(it.word)} times in {it.text!r}")
        extra = (others - {it.word}) & set(toks)
        if extra:
            raise ValueError(f"other inventory words {sorted(extra)} in {it.text!r}")
    texts = [it.text for it in items]
    if len(set(texts)) != len(texts):
        raise ValueError("duplicate sentence")
    return True


def cell_counts(items):
    """(word, sense, register) -> number of families."""
    fams = {}
    for it in items:
        fams.setdefault((it.word, it.sense, it.register), set()).add(it.family)
    return {k: len(v) for k, v in sorted(fams.items())}


def manifest(items):
    rows = [{"word": it.word, "sense": it.sense, "concept": it.concept, "register": it.register,
             "family": it.family, "role": it.role, "text": it.text} for it in items]
    blob = json.dumps(rows, sort_keys=True).encode()
    return {"rows": rows, "sha256": hashlib.sha256(blob).hexdigest(),
            "inventory": INVENTORY, "anchors": CONCEPT_ANCHOR,
            "rare_targets": [list(r) for r in RARE_TARGETS], "rare_k": list(RARE_K)}


def load_review(path):
    """text -> the reviewer's label row (reading, natural, register, note)."""
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    out = {}
    for r in rows:
        if r["text"] in out:
            raise ValueError(f"duplicate review row {r['text']!r}")
        out[r["text"]] = r
    return out


def support(items, review):
    """Blind-review eligibility. A family counts for a (word, sense, register)
    cell only if every one of its sentences in that cell was read with the
    intended sense and labelled natural "yes". -> (table, failures) where table
    maps (word, sense, register) -> {"families", "surviving"}."""
    missing = [it.text for it in items if it.text not in review]
    if missing:
        raise ValueError(f"{len(missing)} sentences have no review row")
    cells = {}
    failures = []
    for it in items:
        r = review[it.text]
        ok = r["reading"] == it.sense and r["natural"] == "yes"
        cells.setdefault((it.word, it.sense, it.register), {}).setdefault(it.family, []).append(ok)
        if not ok:
            failures.append({"family": it.family, "text": it.text, "reading": r["reading"],
                             "natural": r["natural"], "note": r["note"]})
    table = {k: {"families": len(v), "surviving": sum(all(x) for x in v.values())}
             for k, v in sorted(cells.items())}
    return table, failures


def surviving_items(items, review):
    """Items whose family survives in its cell (whole families only)."""
    keep = {}
    for it in items:
        r = review[it.text]
        k = (it.word, it.sense, it.register, it.family)
        keep[k] = keep.get(k, True) and r["reading"] == it.sense and r["natural"] == "yes"
    return [it for it in items if keep[(it.word, it.sense, it.register, it.family)]]


def build_corpus_v2():
    """The main corpus after the second pass: v1 items minus DROPPED_FAMILIES,
    plus the v2 repairs, new families and matched frames (all with v2 IDs)."""
    items = [it for it in build_corpus() if it.family not in DROPPED_FAMILIES]
    seen = {}
    for word, sense, reg, tpl, fillers, _replaces in _T_V2:
        k = (word, sense)
        seen[k] = seen.get(k, 0) + 1
        fam = f"{word}/{sense}/v2/{seen[k] - 1}"
        for x in fillers:
            items.append(Item(word, sense, concept_of(word, sense), reg, fam, tpl, x,
                              _fill(word, tpl, x), role_of(word)))
    for k, (word, reg, variants, fillers) in enumerate(MATCHED_V2):
        fam = f"{word}/matched/v2/{k}"
        for sense, tpl in variants:
            for x in fillers:
                items.append(Item(word, sense, concept_of(word, sense), reg, fam, tpl, x,
                                  _fill(word, tpl, x), role_of(word)))
    return items


def v2_only(items):
    return [it for it in items if "/v2/" in it.family]


def build_challenge_v2():
    return [{"word": w, "family": f"{w}/challenge/v2/{k}", "text": _fill(w, t, x)}
            for k, (w, t, xs) in enumerate(CHALLENGE_V2) for x in xs]


def build_ambiguous_v2():
    out = [dict(r, version=1) for r in build_ambiguous()]
    for k, (w, t, xs) in enumerate(AMBIGUOUS_V2):
        for x in xs:
            out.append({"word": w, "family": f"{w}/ambiguous/v2/{k}", "text": _fill(w, t, x), "version": 2})
    return out


def binary_register(label):
    return "casual" if label == "casual" else "not_casual"


def consensus(items, reviews):
    """dot's gate for primary and donor rows: a family is kept only if every
    independent review read every one of its sentences as intended and natural
    "yes" (the intersection). Register is recoded from the blind labels as
    casual vs not_casual; rows the reviews split on are "disputed" and leave the
    within-register analysis only. -> (kept_items, register_by_text, table)."""
    for name, rv in reviews.items():
        missing = [it.text for it in items if it.text not in rv]
        if missing:
            raise ValueError(f"review {name}: {len(missing)} sentences unreviewed")
    fam_ok, reg = {}, {}
    for it in items:
        ok = all(rv[it.text]["reading"] == it.sense and rv[it.text]["natural"] == "yes"
                 for rv in reviews.values())
        fam_ok[it.family] = fam_ok.get(it.family, True) and ok
        labs = {binary_register(rv[it.text]["register"]) for rv in reviews.values()}
        reg[it.text] = labs.pop() if len(labs) == 1 else "disputed"
    kept = [it for it in items if fam_ok[it.family]]
    table = {}
    for it in kept:
        c = table.setdefault((it.word, it.sense), {"families": set(), "casual": set(),
                                                    "not_casual": set(), "disputed_rows": 0})
        c["families"].add(it.family)
        if reg[it.text] == "disputed":
            c["disputed_rows"] += 1
        else:
            c[reg[it.text]].add(it.family)
    table = {k: {"families": len(v["families"]), "casual_families": len(v["casual"]),
                 "not_casual_families": len(v["not_casual"]), "disputed_rows": v["disputed_rows"]}
             for k, v in sorted(table.items())}
    return kept, reg, table


def joint_ambiguous(rows, reviews):
    """Ambiguous rows every review read as both: the small gold abstention set."""
    return [r for r in rows if all(r["text"] in rv and rv[r["text"]]["reading"] == "both"
                                   for rv in reviews.values())]

