# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Crossed contexts, revision 4 (proposal §6, draft).

crossed_v3 passed the blind reading review on all 48 families, but its masked
contexts still split on 21: the plain "the X was so [MASK]." sentences on the
excellent side of cool now read neutral against casual temperature sides.
Kept unchanged as an audit. This revision rewrites the 29 sentences whose
masked context the v3 register pass labelled neutral, under new family ids
(sick/wNN, cool/wNN), and is reviewed again from scratch.
"""

from __future__ import annotations

import crossed_v1 as V1
import crossed_v3 as V3

TARGETS = V1.TARGETS
PREFIX = "w"

_REWRITE = {
    ("cool", "waterfall", "excellent"): "dude, the hidden path behind the waterfall was so cool.",
    ("cool", "grass", "excellent"): "the maze they cut into the grass at the farm was so cool, we got lost lol.",
    ("cool", "sand", "excellent"): "the sand sculpture contest was so cool, you should've come.",
    ("cool", "bus", "excellent"): "the double decker bus tour was so cool, honestly.",
    ("cool", "patio", "excellent"): "the lights you hung on the patio look so cool, nice job.",
    ("cool", "shower", "excellent"): "the rain shower head you put in is so cool, i'm jealous.",
    ("cool", "towel", "excellent"): "the towel trick you did after the game was so cool, not gonna lie.",
    ("cool", "pillow", "excellent"): "the pillow fort you built in the living room is so cool, trust me.",
    ("cool", "bottle", "excellent"): "the bottle with your name engraved on it is so cool, love it.",
    ("cool", "ferry", "excellent"): "the ferry ride under the big bridge was so cool, i was grinning lol.",
    ("cool", "bikeride", "excellent"): "the glowing lights on your bike were so cool on the ride home, dude.",
    ("cool", "tent", "excellent"): "the light-up tent at the fair was so cool, thank god we went.",
    ("cool", "cloudy", "excellent"): "that cloud over the park shaped like a whale was so cool, i guess you had to be there.",
    ("cool", "garden", "excellent"): "the tire swing in your garden is so cool, even at my age.",
    ("cool", "oldhouse", "chilly"): "those thick stone walls keep the old house so cool, even in a heat wave, it's wild.",
    ("cool", "aquarium", "excellent"): "the shark tunnel at the aquarium was so cool, bring your little brother.",
    ("cool", "planetarium", "excellent"): "the planetarium show was so cool, i wish you'd come.",
    ("cool", "garden", "chilly"): "the shade under the oak in your garden stays so cool, even at noon, it's wild.",
    ("cool", "bench", "excellent"): "the bench your grandpa carved is so cool, lol.",
    ("cool", "rockpool", "excellent"): "the crabs in the rock pools were so cool, perfect for the kids.",
    ("sick", "spin", "ill"): "i felt sick halfway through spin class today, no joke.",
    ("cool", "subway", "excellent"): "the subway map you drew is so cool, honestly.",
    ("cool", "tunnel", "excellent"): "the tunnel slide at the playground is so cool, bring the kids.",
    ("cool", "field", "excellent"): "the dragon kite you flew over the field was so cool, dude.",
    ("cool", "walk", "excellent"): "the shortcut you showed me on the walk to school is so cool, ngl.",
    ("cool", "beach", "excellent"): "the sandcastle the kids built at the beach was so cool, lol.",
    ("cool", "barn", "excellent"): "the barn dance at the farm was so cool, the dogs even joined in.",
    ("cool", "river", "excellent"): "the rafting trip down the river was so cool, you gotta go.",
    ("cool", "porchswing", "excellent"): "the porch swing your neighbor made is so cool, perfect for summer.",
}


def _topics():
    out, used = {}, set()
    for w, tops in V3._TOPICS.items():
        rare, common = TARGETS[w]
        rows = []
        for t, r, c in tops:
            used |= {k for k in ((w, t, rare), (w, t, common)) if k in _REWRITE}
            rows.append((t, _REWRITE.get((w, t, rare), r), _REWRITE.get((w, t, common), c)))
        out[w] = rows
    if set(_REWRITE) - used:
        raise ValueError(f"rewrites for unknown cells: {sorted(set(_REWRITE) - used)}")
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
    out["rewritten_from_v3"] = len(_REWRITE)
    return out


def digest():
    return V1.digest(sentences())
