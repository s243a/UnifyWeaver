# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Controlled sentence pairs for the visible-word sense test (draft, unscored).

docs/proposals/SUBSTITUTION_FRAMES_SENSE_TEST.md. Both sentences of a family
share every word up to and including the target: same subject, same verb, same
position. Only what follows the target differs, and only that settles the
sense. Families are the unit for the bootstrap.

The first draft of this set (review_pairs_v2_claude.jsonl, kept as an audit)
had literal cool endings that called for "cold", and endings whose tone split
between casual and neutral. This revision uses mild heat-relief endings and one
shared casual opener per family. It is the last revision before freezing.

Made-up text. No sentence was written, edited or dropped on any model score.
"""

from __future__ import annotations

import hashlib
import json
import re

import pairs_v1 as V1
import review

SENSES = V1.SENSES
MIN_FAMILIES = 16
# The designated passes. The table is frozen only when all of them exist.
PASSES = {"claude": "review_pairs_v3_claude.jsonl", "gemini": "review_pairs_v3_gemini.jsonl"}

# word -> [(topic, shared stem, literal ending, praise ending)]
TOPICS = {
    "cool": [
        ("treehouse", "dude, the treehouse is so cool,",
         "the heat never gets up there.", "it's got a rope bridge."),
        ("cave", "ngl, the cave was so cool,",
         "it felt great after that hot walk.", "the walls were full of crystals."),
        ("theater", "bro, the theater was so cool,",
         "such a nice break from the sun.", "the ceiling had fake stars all over it."),
        ("museum", "omg, the museum was so cool,",
         "we stayed in there till the heat let up.", "they had a real t rex."),
        ("boatdeck", "dude, the boat deck was so cool,",
         "the breeze never stopped.", "it had a big ship's wheel you could turn."),
        ("pool", "ngl, the pool was so cool,",
         "just what we needed in that heat.", "it had a secret tunnel."),
        ("basement", "bro, the basement is so cool,",
         "we sleep down there in july.", "he turned it into a mini arcade."),
        ("attic", "omg, the attic is so cool,",
         "the breeze goes straight through it.", "it's full of old spy gear."),
        ("train", "dude, the train was so cool,",
         "what a relief after that hot platform.", "it had a slide between the decks."),
        ("hotel", "ngl, our hotel room was so cool,",
         "we forgot all about the heat outside.", "it had a bed shaped like a ship."),
        ("castle", "bro, the castle was so cool,",
         "those thick walls keep the sun out.", "there was a trapdoor in every room."),
        ("tent", "omg, the tent was so cool,",
         "we slept great even in that heat.", "the whole roof was see-through."),
        ("library", "dude, the library is so cool,",
         "everybody hides in there when it's hot.", "it's got a robot that finds your books."),
        ("lake", "ngl, the lake was so cool,",
         "just right after that hot hike.", "you could see right to the bottom."),
        ("restaurant", "bro, the restaurant was so cool,",
         "it was way too hot to eat outside.", "a toy train brought our food."),
        ("aquarium", "omg, the aquarium was so cool,",
         "we hid in there from the heat.", "my little sister got to feed a stingray."),
        ("garage", "dude, his garage is so cool,",
         "he works in there when it's hot out.", "he's got a whole wall of old guitars."),
        ("market", "ngl, the night market was so cool,",
         "the heat was finally gone.", "we saw a guy breathe fire."),
        ("bus", "bro, the bus was so cool,",
         "i didn't sweat the whole ride.", "the seats lit up."),
        ("island", "omg, the island was so cool,",
         "nobody wore shorts all week.", "wild horses walked right past us."),
        ("barn", "dude, the barn was so cool,",
         "the cows nap in there when it's hot.", "they'd hung a big swing from the rafters."),
        ("office", "ngl, her office is so cool,",
         "she never needs a fan.", "there's a slide down to the lunch room."),
        ("observatory", "bro, the observatory was so cool,",
         "it was still hot outside at midnight.", "we saw the rings of saturn."),
        ("arcade", "omg, the arcade was so cool,",
         "the air conditioning was on full blast.", "every single game was free."),
        ("rooftop", "dude, the rooftop was so cool,",
         "there was a breeze all night.", "they'd built a mini golf course up there."),
        ("cellar", "ngl, the cellar is so cool,",
         "the butter never melts down there.", "there's a hidden door behind the shelves."),
        ("forest", "bro, the forest was so cool,",
         "the trees kept the sun off us.", "the mushrooms glowed in the dark."),
        ("car", "omg, his car was so cool,",
         "he'd parked it in the shade.", "the doors opened straight up."),
    ],
    "sick": [
        ("drummer", "dude, the drummer was so sick last night,",
         "he couldn't finish the set.", "he got three encores."),
        ("goalie", "ngl, our goalie was so sick in the final,",
         "she had to sit down between plays.", "she stopped every single shot."),
        ("skatepark", "bro, my brother was so sick at the skate park,",
         "we took him straight home.", "he landed every trick."),
        ("dj", "omg, the dj was so sick on friday,",
         "they sent her home early.", "nobody left the dance floor."),
        ("pointguard", "dude, our point guard was so sick tonight,",
         "he threw up at halftime.", "he scored forty points."),
        ("dance", "ngl, her dance partner was so sick at the contest,",
         "he had to lie down backstage.", "the judges stood up and clapped."),
        ("magician", "bro, the magician was so sick at my party,",
         "he kept running to the bathroom.", "he made a whole bike disappear."),
        ("surf", "omg, my cousin was so sick at the surf contest,",
         "a lifeguard had to look after her.", "she got a perfect ten."),
        ("guitarist", "dude, the guitarist was so sick on saturday,",
         "he played with a bucket next to him.", "he played the solo behind his back."),
        ("karaoke", "ngl, my roommate was so sick at karaoke,",
         "she barely made it to a chair.", "she hit every high note."),
        ("rapper", "bro, the rapper was so sick at the festival,",
         "they had to call a medic.", "the crowd knew every line."),
        ("acrobat", "omg, the acrobat was so sick in the show tonight,",
         "she needed help getting off the stage.", "she did four flips in a row."),
        ("pitcher", "dude, our pitcher was so sick on sunday,",
         "he had a fever the whole game.", "he struck out everyone."),
        ("gymnast", "ngl, the gymnast was so sick at the meet,",
         "her coach drove her to a doctor.", "she stuck every landing."),
        ("violinist", "bro, the violinist was so sick tonight,",
         "his hands were shaking from the fever.", "his hands were just a blur."),
        ("chef", "omg, the chef was so sick on opening night,",
         "he went home before dessert.", "he made ten dishes with one pan."),
        ("climbing", "dude, my sister was so sick at the climbing gym,",
         "she had to lie down on the mats.", "she got up the wall with one hand."),
        ("beatboxer", "ngl, the beatboxer was so sick at lunch,",
         "the nurse came to get him.", "he sounded like a whole band."),
        ("stunt", "bro, the stunt driver was so sick today,",
         "they had to cancel his jump.", "he jumped over six buses."),
        ("quarterback", "omg, our quarterback was so sick in that game,",
         "he asked to be taken out.", "he threw five touchdowns."),
        ("juggler", "dude, the juggler was so sick at the fair,",
         "he had stomach cramps all day.", "he had nine balls in the air."),
        ("skater", "ngl, the skater was so sick at the rink,",
         "she left halfway through, all pale.", "she spun so fast you couldn't see her face."),
        ("bowling", "bro, my uncle was so sick at bowling,",
         "he spent the night in the bathroom.", "he got nine strikes in a row."),
        ("pianist", "omg, the pianist was so sick at the recital,",
         "she had to stop and get some air.", "she played the whole thing from memory."),
        ("wrestler", "dude, the wrestler was so sick in round two,",
         "he couldn't keep any water down.", "he pinned a guy twice his size."),
        ("singer", "ngl, the singer was so sick on that tour,",
         "she missed ten shows with the flu.", "she sold out every show."),
        ("striker", "bro, our striker was so sick on tuesday,",
         "he had the flu the whole match.", "he scored from the halfway line."),
        ("bmx", "omg, the bmx rider was so sick at the finals,",
         "he got carried off with a fever.", "he did a double backflip."),
    ],
}

REFERENCES = V1.REFERENCES
# Version 1's frames, with its two rejected frames replaced.
REF_FRAMES = {w: list(f) for w, f in V1.REF_FRAMES.items()}
REF_FRAMES["cool"][2] = "the pool looked {W}."
REF_FRAMES["sick"][7] = "the coach felt {W} after lunch."


def pairs():
    out = []
    for word, tops in TOPICS.items():
        for topic, stem, lit, praise in tops:
            for side, sense, end in zip(("literal", "praise"), SENSES[word], (lit, praise)):
                out.append(dict(id=f"{word}/v3/{topic}/{side}", family=f"{word}/v3/{topic}", word=word,
                                side=side, sense=sense, text=f"{stem} {end}"))
    return out


def references():
    return V1.references(REF_FRAMES)


def check(earlier=()):
    out = V1.check(earlier, pairs())
    for word, tops in TOPICS.items():
        stems = [t[1] for t in tops]
        if len(set(stems)) != len(stems):
            raise ValueError("a stem repeats")
        if not all(re.search(rf"\b{word}\b", s) for s in stems):
            raise ValueError("the target must be in the shared stem")
    return {**out, "references": len(references())}


def digest():
    blob = json.dumps([pairs(), references()], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


if __name__ == "__main__":
    have = {k: p for k, p in PASSES.items() if (review.HERE / p).exists()}
    print(json.dumps({**check(), "sha256": digest(), "passes": sorted(have),
                      "final": set(have) == set(PASSES), "min_families": MIN_FAMILIES,
                      "support": review.support(pairs(), references(), have)}, indent=1))
