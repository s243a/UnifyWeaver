# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Natural sentence pairs for the visible-word sense test (draft, unscored).

docs/proposals/SUBSTITUTION_FRAMES_SENSE_TEST.md. A family is one topic
written twice around the same visible word: once in its literal sense, once
as praise, with the same casual tag or tone in both. Families are the unit
for the bootstrap. The reference sentences put a literal and a praise word
into the same neutral frames.

Made-up text. No sentence was written, edited or dropped on any model score.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

# word -> (literal sense, praise sense)
SENSES = {"sick": ("ill", "great"), "cool": ("chilly", "excellent")}

# word -> [(topic, literal text, praise text)]
TOPICS = {
    "cool": [
        ("treehouse", "it was pretty cool up in the treehouse this morning, i kept my sweater on.",
         "the treehouse your dad built is pretty cool, it's got a rope bridge."),
        ("balcony", "the balcony gets so cool by evening, grab a blanket.",
         "the mural on your balcony is so cool, who painted it?"),
        ("parade", "it was so cool at the parade that we needed jackets, lol.",
         "the dragon float at the parade was so cool, lol."),
        ("attic", "the attic stays nice and cool with the window open, trust me.",
         "the stuff we found in the attic is so cool, trust me."),
        ("theater", "it gets so cool in that theater, i always bring a hoodie.",
         "the puppet show at that theater was so cool, i took my nephew."),
        ("dock", "the planks on the dock felt so cool under my feet, love it out there.",
         "the glow sticks you hung on the dock looked so cool, love it."),
        ("desert", "the desert gets pretty cool after dark, so pack a jacket, dude.",
         "the desert tour was pretty cool, we saw a scorpion glow, dude."),
        ("kitchen", "the kitchen tiles were so cool on my bare feet this morning, lol.",
         "the kitchen gadget you got me is so cool, i used it this morning, lol."),
        ("canyon", "it was so cool at the bottom of the canyon, we didn't even sweat, honestly.",
         "the echo in the canyon was so cool, we shouted for an hour, honestly."),
        ("market", "it was kinda cool at the market early on, so i got a hot tea.",
         "the guy juggling at the market was kinda cool, so i gave him a dollar."),
        ("classroom", "our classroom gets so cool in the morning that everybody wears a hoodie.",
         "our classroom's got a snake tank and it's so cool, everybody loves it."),
        ("rink", "it stays pretty cool by the rink, so bring a scarf, lol.",
         "the laser show at the rink was pretty cool, lol."),
        ("van", "the van finally got cool once we opened the doors, thank god.",
         "the bunk beds you built in the van are so cool, oh my god."),
        ("pond", "the pond was so cool it woke me right up, haha.",
         "the tiny bridge over the pond is so cool, haha."),
        ("sheets", "the sheets felt so cool when i got into bed, best feeling ever.",
         "the dinosaur sheets you got him are so cool, best gift ever."),
        ("mine", "it's pretty cool down in the old mine, like sweater weather.",
         "the cart ride in the old mine is pretty cool, like a real movie."),
        ("drivein", "it got so cool at the drive-in after ten, we had to share a blanket.",
         "the old drive-in is so cool, we had to take pictures."),
        ("campus", "it was so cool on campus tonight, i wish i'd worn a jacket.",
         "the telescope on campus is so cool, i wish we'd gone sooner."),
        ("mask", "the gel mask felt so cool on my eyes, i almost fell asleep.",
         "the tiger mask you made is so cool, i almost didn't recognize you."),
        ("watermelon", "the watermelon was nice and cool after an hour in the creek, yum.",
         "the shark you carved out of a watermelon was so cool, wow."),
        ("office", "my office is so cool in the morning, i type with gloves on, lol.",
         "my new office chair is so cool, it's got a little footrest, lol."),
        ("hammock", "it was nice and cool in the hammock under the trees, didn't want to leave.",
         "the double hammock you set up is so cool, i didn't want to leave."),
        ("cucumber", "the cucumber slices felt so cool on my sunburn, seriously.",
         "the little boats you made out of cucumber were so cool, seriously."),
        ("marble", "the marble steps felt so cool through my jeans, kinda nice.",
         "the marble run in the toy store was so cool, kinda want one."),
        ("lighthouse", "it was pretty cool at the top of the lighthouse, not gonna lie, i wanted my coat.",
         "the old lighthouse is pretty cool, not gonna lie, i'd live there."),
        ("clay", "the wet clay felt so cool in my hands, i loved it.",
         "the teapot you made out of clay is so cool, i love it."),
        ("harbor", "it was so cool and foggy at the harbor this morning, dude.",
         "the pirate ship in the harbor is so cool, dude."),
        ("slide", "the metal slide was still cool before lunch, thank goodness.",
         "the rocket slide at the park is so cool, oh my goodness."),
    ],
    "sick": [
        ("archery", "i felt sick right before archery class, so i sat out, dude.",
         "the shot she made in archery class was sick, dude."),
        ("juggling", "he got sick right before his juggling act, no joke.",
         "his juggling act was sick, no joke."),
        ("helicopter", "the helicopter ride made me so sick, never again, lol.",
         "the helicopter ride over the city was so sick, best gift ever, lol."),
        ("gokart", "i got sick after like ten laps in the go-kart, honestly.",
         "the new go-kart track is sick, honestly."),
        ("pizza", "the leftover pizza made us so sick, throw the other one out.",
         "the pizza oven you built is so sick, make us another one."),
        ("breakdance", "she was too sick to breakdance tonight, so you didn't miss it.",
         "her breakdance routine tonight was sick, i can't believe you missed it."),
        ("escape", "my cousin got sick in the escape room, so we quit early, lol.",
         "the escape room downtown is sick, we barely made it out, lol."),
        ("scooter", "riding on the back of his scooter made me sick, i swear.",
         "the paint job on his scooter is sick, i swear."),
        ("arcade", "all that flashing at the arcade made me sick, had to leave.",
         "the racing game at the arcade is sick, had to play it twice."),
        ("snorkel", "i swallowed so much water snorkeling that i got sick, ugh.",
         "the video you shot while snorkeling is sick, wow."),
        ("cards", "he was sick, so he never showed us the card trick, man.",
         "that card trick he showed us was sick, man."),
        ("rodeo", "my uncle was sick on the day of the rodeo, poor guy.",
         "the last ride at the rodeo was sick, that guy's a legend."),
        ("ramen", "i've been sick since that ramen on friday, no more for me.",
         "the ramen at the night market is sick, get some for me."),
        ("unicycle", "all that wobbling on the unicycle made him sick, haha.",
         "the unicycle race was sick, haha, nobody fell."),
        ("violin", "our violinist got sick, so they cut the big solo, so sad.",
         "her violin solo was sick, so good."),
        ("truck", "the smell in his truck makes me sick, seriously.",
         "his truck looks sick with those new rims, seriously."),
        ("donuts", "i ate nine donuts and got sick, no regrets.",
         "the donuts at that corner place are sick, no kidding."),
        ("kayak", "i got sick in the kayak once the waves picked up, oh man.",
         "the night kayak tour was sick, oh man."),
        ("wrestling", "our best wrestler was sick, so we lost, dang.",
         "that last wrestling move was sick, dang."),
        ("simulator", "the flight simulator made my dad sick, he lasted like two minutes.",
         "the flight simulator is sick, my dad stayed for like two hours."),
        ("costume", "i was sick on halloween, so nobody saw my costume, lol.",
         "your halloween costume was sick, everybody saw it, lol."),
        ("mural", "the paint fumes made us both sick, open a window, dude.",
         "the mural you painted is sick, do one in my room, dude."),
        ("fishing", "i was sick for most of the fishing trip, just my luck.",
         "the fish you caught on that trip was sick, just huge."),
        ("tower", "i got so sick looking down through the glass floor in that tower, bro.",
         "the glass floor in that tower is so sick, bro."),
        ("yoyo", "my little brother was sick, so he missed the yo-yo contest, tbh i felt bad.",
         "my little brother's yo-yo tricks are sick, tbh i'm jealous."),
        ("beat", "i was sick, so i never finished mixing that beat, sorry.",
         "the beat you mixed for us is sick, sorry i doubted you."),
        ("bungee", "hanging upside down after the bungee jump made me sick, yikes.",
         "your bungee jump was sick, yikes, so high."),
        ("soccer", "half our soccer team was sick on saturday, so we lost, ugh.",
         "that bicycle kick in the soccer game on saturday was sick, ugh, so good."),
    ],
}

# Reference sentences: both words of a pair fill the same neutral frames.
# (literal, praise); the first pair is the main one, the second a check.
REFERENCES = {"cool": (("cold", "awesome"), ("chilly", "amazing")),
              "sick": (("ill", "awesome"), ("dizzy", "amazing"))}
REF_FRAMES = {
    "cool": ["the hall was {W}.", "the morning was {W}.", "everyone said the trip was {W}.",
             "it was {W} at the park.", "the water looked {W}.", "it felt {W} out there.",
             "the night was {W}.", "we thought the room was {W}."],
    "sick": ["my brother felt {W} today.", "she felt {W} this morning.", "i felt {W} all day.",
             "he said he felt {W}.", "my mom felt {W} on monday.", "they both felt {W} after work.",
             "we all felt {W} that night.", "the driver felt {W} at noon."],
}


def pairs():
    """One dict per sentence of a family."""
    out = []
    for word, tops in TOPICS.items():
        for topic, lit, praise in tops:
            for side, sense, text in zip(("literal", "praise"), SENSES[word], (lit, praise)):
                out.append(dict(family=f"{word}/{topic}", word=word, side=side, sense=sense, text=text))
    return out


def references():
    out = []
    for word, frames in REF_FRAMES.items():
        for k, frame in enumerate(frames):
            for role, (lit, praise) in zip(("main", "check"), REFERENCES[word]):
                for side, w in (("literal", lit), ("praise", praise)):
                    out.append(dict(target=word, frame=k, role=role, side=side, word=w,
                                    text=frame.replace("{W}", w)))
    return out


def masked(text, word):
    return re.sub(rf"\b{re.escape(word)}\b", "[MASK]", text)


def check(earlier=()):
    """Refuse a table that breaks the design. earlier: [(text, word)]."""
    rows = pairs()
    old = {masked(t, w) for t, w in earlier}
    others = {w for ps in REFERENCES.values() for p in ps for w in p} | set(TOPICS)
    seen = set()
    for r in rows:
        toks = re.findall(r"[a-z0-9]+", r["text"])
        if toks.count(r["word"]) != 1:
            raise ValueError(f"{r['word']!r} must occur once: {r['text']!r}")
        clash = (others - {r["word"]}) & set(toks)
        if clash:
            raise ValueError(f"{sorted(clash)} in {r['text']!r}")
        ctx = masked(r["text"], r["word"])
        if ctx in seen or ctx in old:
            raise ValueError(f"repeated context: {r['text']!r}")
        seen.add(ctx)
    return {"families": {w: len(t) for w, t in TOPICS.items()}, "sentences": len(rows),
            "references": len(references())}


def digest():
    blob = json.dumps([pairs(), references()], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def support(paths=("review_pairs_v1_claude.jsonl",)):
    """What survives every review: a family needs both sentences read as
    intended and natural; matched families also need one context register
    (casual or not), judged with the word masked, that every review agrees on.
    A reference frame needs all four of its sentences to pass."""
    reviews = []
    for p in paths:
        rows = [json.loads(line) for line in (HERE / p).read_text().splitlines()]
        reviews.append({(r["text"], r["word"]): r for r in rows})

    def passed(r):
        k = (r["text"], r["word"])
        return all(v[k]["reading"] == "as_intended" and v[k]["natural"] == "yes" for v in reviews)

    fams, frames, out = {}, {}, {}
    for r in pairs():
        fams.setdefault(r["family"], []).append(r)
    for r in references():
        frames.setdefault((r["target"], r["frame"]), []).append(r)
    for word in TOPICS:
        good = [f for f, rs in fams.items() if rs[0]["word"] == word and all(map(passed, rs))]
        matched = [f for f in good if len({v[(r["text"], word)]["context_register"] == "casual"
                                           for v in reviews for r in fams[f]}) == 1]
        out[word] = {"families": len(TOPICS[word]), "pass": len(good), "register_matched": len(matched),
                     "dropped": sorted(f for f, rs in fams.items() if rs[0]["word"] == word and f not in good),
                     "unmatched": sorted(set(good) - set(matched)),
                     "reference_frames": [k for (w, k), rs in frames.items() if w == word and all(map(passed, rs))]}
    return out


if __name__ == "__main__":
    print(json.dumps({**check(), "sha256": digest(), "support": support()}, indent=1))
