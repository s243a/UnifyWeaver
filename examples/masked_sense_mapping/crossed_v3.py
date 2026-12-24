# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Crossed contexts, revision 3 (proposal §6, draft).

crossed_v2 passed the first blind reading review on 47 of 48 families, but
its masked contexts still split by register: the excellent side of cool used
"so [MASK]" and read casual, the temperature side read neutral, and about a
third of the sick pairs split the same way. Kept unchanged as an audit. This
revision rewrites every sentence whose masked context the v2 register pass
labelled neutral, in conversational style with sense-neutral fillers, under
new family ids (sick/zNN, cool/zNN). It is reviewed again from scratch.
"""

from __future__ import annotations

import crossed_v1 as V1
import crossed_v2 as V2

TARGETS = V1.TARGETS
PREFIX = "z"

# (word, topic, sense) -> new text
_REWRITE = {
    ("cool", "sunrise", "chilly"): "it was still kinda cool at sunrise when we started paddling, lol.",
    ("cool", "hilltop", "chilly"): "dude, it got so cool up on the hilltop we had to zip our jackets.",
    ("cool", "bedroom", "chilly"): "my room gets super cool at night if i leave the window open, so i sleep like a baby.",
    ("cool", "oldhouse", "chilly"): "those thick stone walls keep the old house so cool, even in a heat wave.",
    ("cool", "oldhouse", "excellent"): "the old house has this super cool hidden staircase, you gotta see it.",
    ("cool", "bus", "chilly"): "honestly the bus was so cool, the air conditioning was blasting.",
    ("cool", "bikeride", "chilly"): "the night air was kinda cool on the bike ride home, i should've brought a hoodie.",
    ("cool", "shower", "chilly"): "i took a nice cool shower after my run, felt amazing.",
    ("cool", "garage", "excellent"): "the underground garage has this super cool mural of the whole city.",
    ("cool", "garage", "chilly"): "the underground garage stayed nice and cool all afternoon, thank god.",
    ("cool", "field", "chilly"): "the wind across the field was pretty cool, so we kept our hoodies on.",
    ("cool", "stadium", "chilly"): "the stadium got kinda cool once the sun dropped behind the stands, so we grabbed blankets.",
    ("cool", "tunnel", "chilly"): "it's actually pretty cool in the tunnel under the hill, bring a sweater.",
    ("cool", "porchswing", "chilly"): "the breeze on the porch swing was so cool tonight, perfect after that heat.",
    ("cool", "waterfall", "chilly"): "the mist off the waterfall felt super cool on our faces after the climb.",
    ("cool", "tent", "chilly"): "the shade tent at the fair felt nice and cool compared to the sun, thank god.",
    ("cool", "planetarium", "chilly"): "the planetarium was kinda cool and dark when we sat down, i wished i'd brought a sweater.",
    ("cool", "bottle", "chilly"): "my steel bottle kept the water nice and cool all day, love it.",
    ("cool", "aquarium", "chilly"): "it's pretty cool and dark inside the aquarium, so bring a sweater.",
    ("cool", "subway", "chilly"): "the subway platform felt so cool after that hot street, honestly.",
    ("cool", "lab", "chilly"): "keep those samples cool on the bench till class starts, okay?",
    ("cool", "cafe", "chilly"): "the cafe was nice and cool inside, such a break from the heat.",
    ("cool", "garden", "chilly"): "the shade under the oak in your garden stays so cool, even at noon.",
    ("cool", "lobby", "chilly"): "the hotel lobby was nice and cool, finally.",
    ("cool", "grass", "chilly"): "the grass felt so cool under our bare feet, lol.",
    ("cool", "cloudy", "chilly"): "it's kinda cool and cloudy today, perfect for raking leaves i guess.",
    ("cool", "ocean", "chilly"): "the ocean was pretty cool for june, but we swam anyway lol.",
    ("cool", "cabin", "chilly"): "the cabin was super cool when we got there, so we lit the stove right away.",
    ("cool", "ferry", "chilly"): "the ferry deck was cool and windy on the way out, i was freezing lol.",
    ("cool", "rain", "chilly"): "after the rain the air felt so cool and fresh, i love that.",
    ("cool", "orchard", "chilly"): "it's nice and cool under the trees in the orchard, way better than the sun.",
    ("cool", "sand", "chilly"): "by evening the sand felt pretty cool under our towels, kinda nice.",
    ("cool", "rockpool", "chilly"): "the rock pools were nice and cool at low tide, perfect for our feet.",
    ("cool", "barn", "chilly"): "the barn stays nice and cool in the afternoon, so the dogs nap in there.",
    ("cool", "bench", "chilly"): "that metal bench felt so cool against my legs, lol.",
    ("cool", "cave", "chilly"): "once you're past the entrance, the cave air's super cool on your arms, bring a jacket.",
    ("cool", "pillow", "chilly"): "just flip your pillow to the cool side, trust me, it works.",
    ("cool", "towel", "chilly"): "a cool towel on my neck really helped after the game, not gonna lie.",
    ("cool", "library", "chilly"): "the library's always nice and cool, even in july, so i study there.",
    ("cool", "lake", "chilly"): "the lake was pretty cool this morning, so we didn't stay in long lol.",
    ("sick", "spin", "great"): "the playlist at spin class was sick today, no joke.",
    ("sick", "bonfire", "great"): "the bonfire on the beach last night was sick, you missed out.",
    ("sick", "bonfire", "ill"): "the smoke from the beach bonfire last night made me sick, you didn't miss much.",
    ("sick", "cruise", "great"): "the stop in the islands on our cruise was sick, honestly.",
    ("sick", "drone", "great"): "dude, your drone video of the waterfall is sick.",
    ("sick", "ski", "great"): "the fresh powder on the back run was sick today, dude.",
    ("sick", "trampoline", "great"): "the flips you did on the trampoline were sick, teach me!",
    ("sick", "dirtbike", "great"): "the jump he hit on his dirt bike was sick, did you see it?",
    ("sick", "parkour", "great"): "his parkour run across the rooftops was sick, i got chills.",
    ("sick", "bowling", "great"): "that last strike at the bowling alley was sick, you crushed it.",
    ("sick", "plane", "great"): "the view of the glacier from the plane was sick, not gonna lie.",
    ("sick", "wedding", "ill"): "i felt sick after all that spinning on the dance floor at the wedding, lol.",
    ("sick", "trampoline", "ill"): "bouncing on the trampoline right after lunch made me sick, big mistake.",
    ("sick", "haircut", "ill"): "my barber was sick, so i gotta skip my haircut this week.",
    ("sick", "dirtbike", "ill"): "the exhaust from his dirt bike made me sick, dude.",
    ("sick", "bowling", "ill"): "the greasy fries at the bowling alley made me sick, never again.",
    ("sick", "zipline", "ill"): "the zip line over the canyon made my cousin sick, so we only went once lol.",
    ("sick", "museum", "ill"): "my friend got sick on our class trip to the museum and had to go home, poor guy.",
    ("sick", "climbing", "ill"): "i was sick, so i skipped the climbing wall at the gym, bummer.",
    ("sick", "beatbox", "ill"): "he was way too sick to beatbox in the cafeteria today, bummer.",
    ("sick", "bus", "ill"): "the bus ride through the mountains was so twisty i got sick halfway up, no joke.",
    ("sick", "roadtrip", "ill"): "i got sick on the road trip along the coast from reading in the back, rookie mistake.",
    ("sick", "cruise", "ill"): "a stomach bug went around and like half our cruise got sick.",
    ("sick", "phone", "ill"): "reading on my phone in the car makes me sick every single time, i swear.",
    ("sick", "ferry", "ill"): "the ferry to the island was rocking so bad i was sick the whole way, lol.",
    ("sick", "riff", "ill"): "the guitarist was sick, so they skipped the song with the big riff, lame.",
    ("sick", "parkour", "ill"): "he got sick after his parkour run in the heat, dude.",
    ("sick", "trail", "ill"): "i got sick halfway up the trail behind the school, so i walked back, lame.",
    ("sick", "vr", "ill"): "the vr headset at the expo made me sick after like three minutes.",
    ("sick", "drone", "ill"): "watching your drone video spin around like that made me sick, dude.",
    ("sick", "waterpark", "ill"): "the kids got sick from the hot dogs at the water park, so we bailed early.",
}


def _topics():
    out, used = {}, set()
    for w, tops in V2._TOPICS.items():
        rare, common = TARGETS[w]
        rows = []
        for t, r, c in tops:
            r2 = _REWRITE.get((w, t, rare), r)
            c2 = _REWRITE.get((w, t, common), c)
            used |= {k for k in ((w, t, rare), (w, t, common)) if k in _REWRITE}
            rows.append((t, r2, c2))
        out[w] = rows
    missing = set(_REWRITE) - used
    if missing:
        raise ValueError(f"rewrites for unknown cells: {sorted(missing)}")
    return out


_TOPICS = _topics()


def sentences():
    return V1.sentences(_TOPICS, PREFIX)


def pairs():
    return V1.pairs(sentences())


def quads():
    return V1.quads(sentences())


def check():
    out = V1.check(sentences())
    out["rewritten_from_v2"] = len(_REWRITE)
    return out


def digest():
    return V1.digest(sentences())
