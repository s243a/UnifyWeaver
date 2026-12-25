# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Version 2 evaluation sets: crossed contexts (proposal §6, draft).

Each family is a 2x2 of one target word: two topics, each written once in the
rare sense and once in the common sense. Within a topic one cue reverses the
sense, so word identity and topic cannot separate the two readings.

  crossed pairs   (topic, rare) vs (topic, common)        sense detection
  crossed quads   q = (T1, s), p = (T2, s), d = (T1, s')   value geometry,
                  every cell as the query; rare-sense queries are the main
                  set, common-sense queries the mirror

Made-up sentences, written to the design and not selected on any model's
score. Two blind reviews (Claude, then Gemini) gate them like corpus_v2.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent

# word -> (rare sense, common sense)
TARGETS = {"sick": ("great", "ill"), "cool": ("chilly", "excellent")}

# word -> topics, each (topic, rare-sense text, common-sense text).
_TOPICS = {
    "sick": [
        ("surf", "the waves were sick today, best surf all year.",
         "the waves were huge today and i got sick on the paddle out."),
        ("concert", "that concert was sick, the light show blew us away.",
         "i was sick at that concert and missed half the set."),
        ("boat", "the boat ride past the cliffs was sick, we saw seals.",
         "the boat ride was so choppy that half of us got sick."),
        ("coaster", "the new coaster is sick, it drops straight down.",
         "the new coaster spun so much that my brother got sick."),
        ("burger", "the burger at that food truck is sick, get the spicy one.",
         "the burger from that food truck made me sick all night."),
        ("game", "the boss fight in this new game is sick.",
         "the motion blur in this new game makes me sick after ten minutes."),
        ("car", "your new car is sick, the paint looks unreal.",
         "the back seat of your car always makes me sick on long drives."),
        ("party", "the party last night was sick, the music never stopped.",
         "i was sick at the party last night and left early."),
        ("bus", "the bus ride through the mountains was sick, the views were unreal.",
         "the bus ride through the mountains was so twisty that i got sick."),
        ("camping", "the camping trip was sick, we saw the northern lights.",
         "i got sick on the camping trip from the lake water."),
        ("fireworks", "the fireworks show was sick, the whole sky lit up.",
         "the smoke from the fireworks made my little sister sick."),
        ("tacos", "the tacos at that stand by the station are sick.",
         "the tacos at that stand by the station made the whole team sick."),
        ("ski", "the fresh powder on the back run was sick.",
         "i was too sick to ski the back run today."),
        ("film", "the chase scene in that film was sick.",
         "the shaky camera in that film made me sick."),
        ("trail", "the downhill trail behind the school is sick.",
         "i got sick halfway up the trail behind the school and walked back."),
        ("drummer", "his drum solo was sick, the crowd went wild.",
         "the drummer was sick but still played the whole show."),
        ("hotel", "the pool at our hotel was sick, it had a huge slide.",
         "the water in our hotel pool made the kids sick."),
        ("plane", "the view of the glacier from the plane window was sick.",
         "the bumpy landing made me sick on the plane."),
        ("festival", "the festival lineup this year is sick.",
         "half our crew got sick at the festival from the heat."),
        ("tattoo", "your new tattoo looks sick, the shading is perfect.",
         "i felt sick watching the needle during my first tattoo."),
        ("haircut", "your haircut is sick, it really suits you.",
         "my barber was sick, so i had to skip my haircut."),
        ("phone", "the camera on your new phone is sick.",
         "reading on my phone in the car makes me sick."),
        ("dunk", "that dunk in the last minute was sick.",
         "our point guard was sick and missed the last game."),
        ("wedding", "your dance at the wedding was sick.",
         "i felt sick after all the spinning on the wedding dance floor."),
        ("zipline", "the zip line over the canyon was sick.",
         "the zip line over the canyon made my cousin sick."),
        ("ferry", "the ferry to the island was sick, dolphins followed us.",
         "the ferry to the island rocked so much that i got sick."),
        ("riff", "the guitar riff in the chorus is sick.",
         "the guitarist was sick, so the band played without a chorus."),
        ("snowboard", "her backflip on the snowboard was sick.",
         "she was sick all week and missed the snowboard trip."),
        ("roadtrip", "the road trip along the coast was sick.",
         "i got sick on the road trip from reading in the back."),
        ("waterpark", "the slides at the water park are sick.",
         "the kids got sick from the hot dogs at the water park."),
        ("bonfire", "the bonfire on the beach was sick.",
         "the smoke from the beach bonfire made me sick."),
        ("sushi", "the sushi at that new place is sick.",
         "the sushi at that new place made my dad sick."),
        ("drone", "the drone video of the waterfall is sick.",
         "watching the drone video spin around made me sick."),
        ("cruise", "the stop in the islands on our cruise was sick.",
         "a stomach bug went around and half the cruise got sick."),
        ("racing", "the lap he drove in the final was sick.",
         "he was sick during the final and drove slowly."),
        ("climbing", "the new climbing wall at the gym is sick.",
         "i was sick, so i skipped the climbing wall at the gym."),
        ("lasertag", "laser tag at the mall was sick.",
         "the strobe lights at laser tag made me sick."),
        ("parkour", "his parkour run across the rooftops was sick.",
         "he got sick after the parkour run in the heat."),
        ("museum", "the dinosaur hall at the museum is sick.",
         "my friend got sick on the class trip to the museum."),
        ("vr", "the vr racing game at the expo was sick.",
         "the vr headset at the expo made me sick."),
        ("milkshake", "the milkshake at that diner is sick.",
         "the milkshake at that diner made me sick."),
        ("beatbox", "his beatboxing in the cafeteria was sick.",
         "he was too sick to beatbox in the cafeteria."),
        ("spin", "the playlist at spin class was sick.",
         "i felt sick halfway through spin class."),
        ("dirtbike", "the jump he hit on his dirt bike was sick.",
         "the exhaust from his dirt bike made me sick."),
        ("karaoke", "your karaoke song last night was sick.",
         "i was sick, so i skipped karaoke last night."),
        ("hotsauce", "this hot sauce is sick, it goes on everything.",
         "this hot sauce made me sick for a whole day."),
        ("trampoline", "the flips you did on the trampoline were sick.",
         "bouncing on the trampoline after lunch made me sick."),
        ("bowling", "that last strike at the bowling alley was sick.",
         "the greasy fries at the bowling alley made me sick."),
    ],
    "cool": [
        ("lake", "the lake water felt cool on our feet this morning.",
         "the lake trip was so cool, we saw a moose on the shore."),
        ("basement", "the basement stays cool all summer, so we sleep down there.",
         "the basement den your uncle built is so cool, it has a projector."),
        ("museum", "the museum was cool inside, so i kept my jacket on.",
         "the robot exhibit at the museum was so cool."),
        ("cave", "past the entrance the cave air felt cool on my arms.",
         "the cave tour was so cool, the guide showed us glowing worms."),
        ("patio", "the patio gets cool after sunset, so bring a sweater.",
         "the patio lights you hung up look so cool."),
        ("beach", "at the beach the wind turned cool by four o'clock.",
         "the sandcastle the kids built at the beach was so cool."),
        ("car", "the car was nice and cool after i ran the fan for a bit.",
         "your new car is so cool, i love the color."),
        ("garden", "the shade under the oak in the garden is cool even at noon.",
         "the tire swing in your garden is so cool."),
        ("juice", "keep the juice in the fridge so it stays cool.",
         "the juice bar downtown is so cool, they make everything fresh."),
        ("library", "the library is always cool, even in july.",
         "the new library has a cool reading nook shaped like a whale."),
        ("bedroom", "my bedroom gets cool at night with the window open.",
         "your bedroom is so cool, i love the posters."),
        ("hilltop", "it was cool on the hilltop, so we zipped up our jackets.",
         "the hilltop picnic was so cool, we watched the balloons rise."),
        ("river", "dipping our feet in the cool river felt great after the hike.",
         "the river rafting trip was so cool."),
        ("rain", "after the rain the air felt cool and fresh.",
         "the rain jacket you found is so cool, it folds into its own pocket."),
        ("walk", "it was cool on my walk to school this morning.",
         "the shortcut you showed me on the walk to school is so cool."),
        ("stadium", "the stadium got cool once the sun dropped behind the stands.",
         "the stadium tour was so cool, we stood right on the field."),
        ("bench", "the metal bench felt cool against my legs.",
         "the bench your grandpa carved is so cool."),
        ("ferry", "the ferry deck was cool and windy on the way out.",
         "the ferry ride under the big bridge was so cool."),
        ("cabin", "the cabin was cool when we arrived, so we lit the stove.",
         "the cabin has a cool secret ladder up to the loft."),
        ("lemonade", "a glass of cool lemonade hit the spot after mowing.",
         "the lemonade stand the kids made is so cool, it has a sign and a bell."),
        ("ocean", "the ocean was cool for june, but we swam anyway.",
         "the ocean documentary was so cool, they filmed a giant squid."),
        ("train", "the train car was cool because the air was blasting.",
         "the old steam train was so cool, the whistle was huge."),
        ("subway", "the subway platform felt cool after the hot street.",
         "the subway map you drew is so cool."),
        ("shower", "i took a cool shower after the run.",
         "the rain shower head you put in is so cool."),
        ("bottle", "the steel bottle kept my water cool all day.",
         "the bottle with your name engraved on it is so cool."),
        ("sunrise", "it was still cool at sunrise when we started paddling.",
         "the sunrise paddle was so cool, the water turned pink."),
        ("pillow", "flip the pillow over to the cool side.",
         "the pillow fort you built in the living room is so cool."),
        ("grass", "the grass felt cool under our bare feet.",
         "the maze cut into the grass at the farm was so cool."),
        ("aquarium", "the aquarium was cool and dark inside.",
         "the shark tunnel at the aquarium was so cool."),
        ("field", "the wind across the field was cool and steady.",
         "the dragon kite you flew over the field was so cool."),
        ("waterfall", "the mist from the waterfall felt cool on our faces.",
         "the hidden path behind the waterfall was so cool."),
        ("cafe", "the cafe was cool inside, a nice break from the heat.",
         "the cafe has a cool wall covered in old records."),
        ("tunnel", "it was cool in the tunnel under the hill.",
         "the tunnel slide at the playground is so cool."),
        ("bikeride", "the night air was cool on the bike ride home.",
         "the glowing lights on your bike for the ride home were so cool."),
        ("lab", "keep the samples cool on the bench until class starts.",
         "the science lab has a cool robot arm that sorts beads."),
        ("barn", "the barn stays cool in the afternoon.",
         "the barn dance at the farm was so cool."),
        ("sand", "by evening the sand felt cool under our towels.",
         "the sand sculpture contest was so cool."),
        ("cloudy", "it was a cool, cloudy day, good for raking leaves.",
         "the cloud shaped like a whale over the park was so cool."),
        ("oldhouse", "the thick stone walls keep the old house cool.",
         "the old house has a cool hidden staircase."),
        ("towel", "a cool towel on my neck helped after the game.",
         "the towel trick you did after the game was so cool."),
        ("bus", "the bus was cool thanks to the air conditioning.",
         "the double decker bus tour was so cool."),
        ("orchard", "the orchard was cool under the trees.",
         "the corn maze next to the orchard was so cool, we got lost twice."),
        ("lobby", "the hotel lobby was cool and quiet.",
         "the hotel lobby had a cool waterfall wall."),
        ("rockpool", "the rock pools were cool and clear at low tide.",
         "the crabs in the rock pools were so cool."),
        ("planetarium", "the planetarium was cool and dark when we sat down.",
         "the planetarium show was so cool."),
        ("garage", "the underground garage stayed cool all afternoon.",
         "the underground garage has a cool mural of the whole city."),
        ("porchswing", "the evening breeze on the porch swing was cool.",
         "the porch swing your neighbor made is so cool."),
        ("tent", "the air in the shade tent at the fair felt cool.",
         "the light-up tent at the fair was so cool."),
    ],
}

SKIP_WORDS = None  # filled lazily from the inventory


@dataclass(frozen=True)
class Sent:
    word: str
    family: str
    topic: str
    sense: str
    rare: bool
    text: str


@dataclass(frozen=True)
class Quad:
    qid: str
    family: str
    word: str
    query: Sent
    positive: Sent
    distractor: Sent
    kind: str          # "main" (rare-sense query) or "mirror" (common-sense query)


def _families(topics=None, prefix="x"):
    """-> {family id: [(topic, rare text, common text), (topic, rare, common)]}"""
    out = {}
    for w, tops in (topics or _TOPICS).items():
        half = len(tops) // 2
        for i in range(half):
            out[f"{w}/{prefix}{i + 1:02d}"] = (w, [tops[i], tops[i + half]])
    return out


def sentences(topics=None, prefix="x"):
    out = []
    for fid, (w, tops) in _families(topics, prefix).items():
        rare, common = TARGETS[w]
        for topic, rt, ct in tops:
            out.append(Sent(w, fid, topic, rare, True, rt))
            out.append(Sent(w, fid, topic, common, False, ct))
    return out


def pairs(sents=None):
    """Crossed pairs: (rare, common) in one topic."""
    by = {}
    for s in (sentences() if sents is None else sents):
        by.setdefault((s.family, s.topic), {})[s.rare] = s
    return [(v[True], v[False]) for v in by.values()]


def quads(sents=None):
    out = []
    cells, fams = {}, {}
    for s in (sentences() if sents is None else sents):
        cells[(s.family, s.topic, s.rare)] = s
        fams.setdefault(s.family, (s.word, []))
        if s.topic not in fams[s.family][1]:
            fams[s.family][1].append(s.topic)
    for fid, (w, tops) in fams.items():
        t1, t2 = tops
        for qt, pt in ((t1, t2), (t2, t1)):
            for rare in (True, False):
                q = cells[(fid, qt, rare)]
                out.append(Quad(f"{fid}/{qt}/{'r' if rare else 'c'}", fid, w, q,
                                cells[(fid, pt, rare)], cells[(fid, qt, not rare)],
                                "main" if rare else "mirror"))
    return out


def masked(text, word):
    return re.sub(rf"\b{re.escape(word)}\b", "[MASK]", text)


def _blocked_words():
    import corpus_v2 as C
    words = set(C.INVENTORY) | set(C.CONCEPT_ANCHOR.values())
    words |= {a for a, _ in C.RETIRED_ANCHORS.values()}
    return words


def check(sents=None):
    """Refuse anything that breaks the design."""
    import corpus_v2 as C
    import ranking_v1 as R
    sents = sentences() if sents is None else sents
    blocked = _blocked_words()
    texts, ctx = set(), set()
    old = {it.text for it in C.build_corpus_v2()}
    old |= {r["text"] for r in C.build_challenge_v2() + C.build_ambiguous_v2()}
    old_ctx = {masked(it.text, it.word) for it in C.build_corpus_v2()}
    for _, _, w, _, t in R.sentences():
        old.add(t)
        old_ctx.add(masked(t, w))
    for s in sents:
        toks = re.findall(r"[a-z0-9]+", s.text)
        if toks.count(s.word) != 1:
            raise ValueError(f"{s.word!r} must occur once in {s.text!r}")
        other = sorted({t for t in toks if t in blocked and t != s.word})
        if other:
            raise ValueError(f"{s.text!r} uses other inventory or anchor words {other}")
        if s.text in texts:
            raise ValueError(f"duplicate text {s.text!r}")
        texts.add(s.text)
        m = masked(s.text, s.word)
        if m in ctx:
            raise ValueError(f"duplicate masked context {m!r}")
        ctx.add(m)
        if s.text in old or m in old_ctx:
            raise ValueError(f"{s.text!r} reuses a corpus_v2 or ranking_v1 sentence or context")
    fams = {}
    for s in sents:
        fams.setdefault(s.family, []).append(s)
    for f, ss in fams.items():
        if len(ss) != 4 or len({(s.topic, s.rare) for s in ss}) != 4:
            raise ValueError(f"family {f} is not a 2x2")
    return {"sentences": len(sents), "families": len(fams),
            "by_word": {w: sum(s.word == w for s in sents) for w in TARGETS}}


def digest(sents=None):
    sents = sentences() if sents is None else sents
    return hashlib.sha256(json.dumps([[s.family, s.topic, s.word, s.sense, s.text] for s in sents],
                                     sort_keys=True).encode()).hexdigest()
