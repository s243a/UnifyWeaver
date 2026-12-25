# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Independent ranking triplets for Claim 3 of the masked-context sense mapping.

docs/proposals/MASKED_CONTEXT_SENSE_MAPPING.md §3 and §5, with dot's design
(Dec 24). Each triplet is a query sentence whose target word carries a rare
sense, a meaning-preserving positive that uses a different inventory word, and
a natural same-POS distractor. An evaluator sees only the emitted vectors for
the masked target in each sentence and must rank the positive above the
distractor. Primary: strict wins over all locked triplets (ties and abstentions
are not wins), learned vs halfway at k = 2 for sick/great.

Sets:
  rank       24 per rare sense: positive and distractor use different words.
  control    12 per rare sense: positive and distractor use the *same*
             candidate word in its two senses, so raw word vectors tie and only
             a sense-aware value can separate them.

Every sentence is made up and has exactly one inventory word. No geometry
anchor appears as a candidate, and no sentence reuses a corpus_v2 template or
an exact or masked corpus text. Status: written Dec 24, not yet reviewed.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

import corpus_v2 as C
import splits as S

# (id, (query word, sense, text), (positive ...), (distractor ...))
_RANK = [
    # ---- sick/great queries (casual) ----
    ("sg01", ("sick", "great", "that skate video you posted is sick, i watched it five times."),
     ("wicked", "great", "your skate clip is wicked, i've replayed it all morning."),
     ("rough", "unwell", "after that fall the skater looked rough and went home early.")),
    ("sg02", ("sick", "great", "dude the new album is sick, every track slaps."),
     ("cool", "excellent", "the new album is so cool, i love every song on it."),
     ("sweet", "sugary", "the new cereal is so sweet, it tastes like pure candy.")),
    ("sg03", ("sick", "great", "bro your tattoo came out sick."),
     ("sweet", "great", "your tattoo turned out sweet, the artist nailed it."),
     ("rough", "coarse", "the skin around your tattoo feels rough while it heals.")),
    ("sg04", ("sick", "great", "that dunk in the last quarter was sick!"),
     ("wicked", "great", "that slam dunk late in the game was wicked!"),
     ("icy", "unfriendly", "the coach gave the ref an icy look after the late call.")),
    ("sg05", ("sick", "great", "the fireworks last night were sick, the whole sky lit up."),
     ("cool", "excellent", "last night's fireworks were so cool, the sky was glowing."),
     ("chilly", "cold", "last night was chilly, so we watched the fireworks in coats.")),
    ("sg06", ("sick", "great", "ngl the boss fight in this game is sick."),
     ("wicked", "great", "the final boss battle in this game is wicked."),
     ("green", "nauseous", "after an hour of this game i feel green from the motion.")),
    ("sg07", ("sick", "great", "your new sneakers are sick, where'd you find them?"),
     ("cool", "excellent", "those new trainers are cool, where did you buy them?"),
     ("rough", "coarse", "your new boots feel rough on the inside, where did you buy them?")),
    ("sg08", ("sick", "great", "the view from the top of the climb was sick."),
     ("sweet", "great", "the view from the summit was sweet, totally worth the hike."),
     ("icy", "cold", "the path to the top of the climb was icy.")),
    ("sg09", ("sick", "great", "that drum solo was sick, the crowd lost it."),
     ("wicked", "great", "the drummer's solo was wicked, everyone went wild."),
     ("chilly", "unfriendly", "the crowd was chilly toward the opening band.")),
    ("sg10", ("sick", "great", "her new car is sick, it's all matte black."),
     ("sweet", "great", "her new ride is sweet, it's matte black all over."),
     ("icy", "cold", "her car was icy this morning, so she had to scrape it.")),
    ("sg11", ("sick", "great", "bro that trick shot was sick, how did you even do that."),
     ("cool", "excellent", "that trick shot was so cool, how did you pull it off."),
     ("wicked", "evil", "that prank was wicked, how could you do that to him.")),
    ("sg12", ("sick", "great", "the graffiti on that wall is sick."),
     ("wicked", "great", "that mural on the side of the shop is wicked."),
     ("rough", "coarse", "the brick on that wall is rough.")),
    ("sg13", ("sick", "great", "this beat is sick, send me the file."),
     ("cool", "excellent", "this track is really cool, send it over."),
     ("chilly", "unfriendly", "his reply was chilly, so i never sent the file.")),
    ("sg14", ("sick", "great", "the waves today were sick, best surf all year."),
     ("wicked", "great", "today's waves were wicked, the best surf this year."),
     ("chilly", "cold", "the water today was chilly, so we only surfed an hour.")),
    ("sg15", ("sick", "great", "your gaming setup is sick, those monitors are huge."),
     ("sweet", "great", "your gaming rig is sweet, the screens are massive."),
     ("rough", "coarse", "the edge of your desk is rough, mind your hands.")),
    ("sg16", ("sick", "great", "the light show at the festival was sick."),
     ("cool", "excellent", "the festival's light show was so cool."),
     ("green", "nauseous", "after the rides at the festival i felt green.")),
    ("sg17", ("sick", "great", "that comeback in the final round was sick."),
     ("wicked", "great", "the comeback in the last round was wicked."),
     ("icy", "unfriendly", "the handshake after the final round was icy.")),
    ("sg18", ("sick", "great", "his new haircut is sick, it really suits him."),
     ("cool", "excellent", "his new haircut is cool, it suits him well."),
     ("rough", "unwell", "he looks rough today, the late night didn't suit him.")),
    ("sg19", ("sick", "great", "the drop in that song is sick."),
     ("sweet", "great", "the bass drop in that track is sweet."),
     ("green", "colour", "the cover art on that record is green lol.")),
    ("sg20", ("sick", "great", "ngl your drawing is sick, you should post it."),
     ("wicked", "great", "your sketch is wicked, you should share it."),
     ("rough", "coarse", "the paper for your drawing is rough, it smudges.")),
    ("sg21", ("sick", "great", "the roller coaster was sick, let's ride it again."),
     ("cool", "excellent", "the roller coaster was so cool, i want another go."),
     ("green", "nauseous", "after the roller coaster he went green and sat down.")),
    ("sg22", ("sick", "great", "that goal from halfway was sick."),
     ("sweet", "great", "the strike from halfway was sweet, what a finish."),
     ("icy", "cold", "the pitch was icy, so the match was called off.")),
    ("sg23", ("sick", "great", "bro the new phone camera is sick."),
     ("wicked", "great", "the camera on the new phone is wicked."),
     ("chilly", "cold", "my phone died because it was so chilly out.")),
    ("sg24", ("sick", "great", "the costume you made is sick, everyone loved it."),
     ("cool", "excellent", "your homemade costume is so cool, everybody loved it."),
     ("sweet", "sugary", "the treats you made are so sweet, nobody could finish them.")),
    # ---- cool/chilly queries ----
    ("cc01", ("cool", "chilly", "the evening air was cool, so i grabbed a sweater."),
     ("chilly", "cold", "it was chilly outside tonight, so i put on a jumper."),
     ("rough", "unwell", "by evening i felt rough, so i grabbed a blanket.")),
    ("cc02", ("cool", "chilly", "it's always cool down in the basement, even in august."),
     ("chilly", "cold", "the basement is chilly all year round."),
     ("green", "colour", "the walls down in the basement are green.")),
    ("cc03", ("cool", "chilly", "the water in the lake was cool, so we didn't swim long."),
     ("chilly", "cold", "the lake water was chilly, so our swim was short."),
     ("green", "colour", "the lake water was green, so we didn't swim.")),
    ("cc04", ("cool", "chilly", "a cool breeze came off the sea in the afternoon."),
     ("chilly", "cold", "a chilly wind blew in from the sea that afternoon."),
     ("rough", "coarse", "the rough sand by the sea scraped our feet that afternoon.")),
    ("cc05", ("cool", "chilly", "it's a bit cool in the office today, i'm keeping my jacket on."),
     ("chilly", "cold", "the office is a little chilly today, so my coat stays on."),
     ("icy", "unfriendly", "my boss is a bit icy today, so i'm keeping my head down.")),
    ("cc06", ("cool", "chilly", "once the sun set, the desert night turned cool."),
     ("chilly", "cold", "after sunset the desert became chilly."),
     ("sick", "ill", "after sunset in the desert half the group got sick.")),
    ("cc07", ("cool", "chilly", "the morning was cool and misty by the river."),
     ("chilly", "cold", "it was a chilly, misty morning beside the river."),
     ("sick", "ill", "that morning by the river i felt sick from the boat.")),
    ("cc08", ("cool", "chilly", "the stone floor felt cool under my bare feet."),
     ("chilly", "cold", "the tiles felt chilly underfoot."),
     ("rough", "coarse", "the old stone floor felt rough and uneven underfoot.")),
    ("cc09", ("cool", "chilly", "the cave was cool and damp inside."),
     ("chilly", "cold", "inside, the cave was chilly and wet."),
     ("green", "colour", "inside, the cave walls were green and damp.")),
    ("cc10", ("cool", "chilly", "the autumn nights are getting cool now."),
     ("chilly", "cold", "the nights are turning chilly this autumn."),
     ("sweet", "sugary", "the autumn apples are getting sweet now.")),
    ("cc11", ("cool", "chilly", "the wind off the mountains was cool, even at noon."),
     ("icy", "cold", "the mountain wind was icy, even in the middle of the day."),
     ("rough", "unwell", "after the climb we felt rough, even at noon.")),
    ("cc12", ("cool", "chilly", "the room was cool because the heating was off."),
     ("chilly", "cold", "with the heating off, the room was chilly."),
     ("sick", "ill", "with the heating off, the children got sick.")),
    ("cc13", ("cool", "chilly", "the sea was cool this early in the season."),
     ("chilly", "cold", "this early in the year the sea is chilly."),
     ("green", "colour", "this early in the year the water near the harbour looks green.")),
    ("cc14", ("cool", "chilly", "the forest path was cool and shady."),
     ("chilly", "cold", "the shaded forest trail was chilly."),
     ("rough", "coarse", "the forest trail was rough and rocky.")),
    ("cc15", ("cool", "chilly", "the porch gets cool after dark, so bring a blanket."),
     ("chilly", "cold", "it gets chilly on the porch at night, so take a blanket."),
     ("wicked", "great", "the porch gets wicked after dark, everyone hangs out there.")),
    ("cc16", ("cool", "chilly", "the tent was cool by morning, and my sleeping bag was damp."),
     ("chilly", "cold", "by morning the tent was chilly and my sleeping bag was wet."),
     ("rough", "unwell", "by morning i felt rough and my sleeping bag was wet.")),
    ("cc17", ("cool", "chilly", "the spring rain made the day cool and grey."),
     ("chilly", "cold", "the spring rain left the day chilly and grey."),
     ("green", "colour", "the spring rain left the hills green and lush.")),
    ("cc18", ("cool", "chilly", "it's cool out, so the dog wants a longer walk."),
     ("chilly", "cold", "it's chilly out, so the dog is full of energy."),
     ("sick", "ill", "the dog is sick, so he wants a shorter walk.")),
    ("cc19", ("cool", "chilly", "the water from the spring was clear and cool."),
     ("icy", "cold", "the spring water was clear and icy."),
     ("green", "colour", "the water in the pond was murky and green.")),
    ("cc20", ("cool", "chilly", "a cool draft came in under the door."),
     ("chilly", "cold", "a chilly draught crept in under the door."),
     ("rough", "coarse", "the rough edge of the door scraped the floor.")),
    ("cc21", ("cool", "chilly", "the hills were cool and quiet at dawn."),
     ("chilly", "cold", "at dawn the hills were chilly and still."),
     ("green", "colour", "at dawn the grass on the hills looked green and fresh.")),
    ("cc22", ("cool", "chilly", "the market hall was cool compared to the street."),
     ("chilly", "cold", "compared with the street, the market hall was chilly."),
     ("rough", "coarse", "compared with the street, the market floor was rough.")),
    ("cc23", ("cool", "chilly", "the pool was cool first thing in the morning."),
     ("chilly", "cold", "first thing in the morning the pool was chilly."),
     ("green", "colour", "by the end of summer the pool had turned green.")),
    ("cc24", ("cool", "chilly", "the garage stays cool, so we keep the apples there."),
     ("chilly", "cold", "the garage is chilly, so the apples keep well there."),
     ("sweet", "sugary", "the garage apples are sweet, so we keep them there.")),
]

_CONTROL = [
    # sick/great query; the positive and distractor share one candidate word
    ("ks01", ("sick", "great", "that gig was sick, best night out in ages."),
     ("cool", "excellent", "the concert was really cool, i'd go again."),
     ("cool", "chilly", "the concert hall was really cool, i'd bring a jacket.")),
    ("ks02", ("sick", "great", "your new bike is sick."),
     ("cool", "excellent", "your new bike is so cool, i want one."),
     ("cool", "chilly", "the air on the bike ride was cool, i wanted gloves.")),
    ("ks03", ("sick", "great", "that magic trick was sick, how'd he do it."),
     ("cool", "excellent", "that magic trick was cool, how did he do it."),
     ("cool", "chilly", "the room for the magic show was cool, we kept our coats on.")),
    ("ks04", ("sick", "great", "the new trailer looks sick."),
     ("cool", "excellent", "the new trailer looks really cool."),
     ("cool", "chilly", "the new house is dark and feels cool inside.")),
    ("ks05", ("sick", "great", "ngl that jacket is sick."),
     ("cool", "excellent", "ngl that jacket is cool, it suits you."),
     ("cool", "chilly", "ngl it's cool out, you'll want that jacket.")),
    ("ks06", ("sick", "great", "the skate park they built is sick."),
     ("cool", "excellent", "the new skate park is so cool."),
     ("cool", "chilly", "the skate park gets cool in the evenings, bring a hoodie.")),
    ("ks07", ("sick", "great", "that ending was sick, didn't see it coming."),
     ("wicked", "great", "that ending was wicked, never saw it coming."),
     ("wicked", "evil", "the villain at the end was wicked, he betrayed everyone.")),
    ("ks08", ("sick", "great", "the trick she pulled on her board was sick."),
     ("wicked", "great", "her board trick was wicked."),
     ("wicked", "evil", "the trick she played on her brother was wicked and cruel.")),
    ("ks09", ("sick", "great", "the new arcade is sick."),
     ("wicked", "great", "the new arcade is wicked, let's go again."),
     ("wicked", "evil", "the owner of the new arcade is wicked to his staff.")),
    ("ks10", ("sick", "great", "you got the tickets? sick!"),
     ("sweet", "great", "we scored front row seats for the final? sweet, let's go!"),
     ("sweet", "sugary", "you got the cake? it's so sweet.")),
    ("ks11", ("sick", "great", "that pizza place is sick."),
     ("sweet", "great", "that pizza place is sweet, great deals every night."),
     ("sweet", "sugary", "the sauce at that pizza place is too sweet.")),
    ("ks12", ("sick", "great", "your treehouse is sick."),
     ("sweet", "great", "your treehouse is sweet, i'd live up there."),
     ("sweet", "sugary", "the lemonade you sell from the treehouse is sweet.")),
    # cool/chilly query; same candidate word in both senses
    ("kc01", ("cool", "chilly", "the lake was cool this morning."),
     ("chilly", "cold", "the lake was chilly at dawn."),
     ("chilly", "unfriendly", "the neighbours were chilly at the lake this morning.")),
    ("kc02", ("cool", "chilly", "it's cool in here, shut the window."),
     ("chilly", "cold", "it's chilly in here, close the window."),
     ("chilly", "unfriendly", "she's been chilly with me since the argument.")),
    ("kc03", ("cool", "chilly", "the evening was cool, so we lit a fire."),
     ("chilly", "cold", "the evening turned chilly, so we lit the fire."),
     ("chilly", "unfriendly", "the guests were chilly toward us, so we left early.")),
    ("kc04", ("cool", "chilly", "the cellar was cool and dry."),
     ("chilly", "cold", "the cellar was chilly and damp."),
     ("chilly", "unfriendly", "the welcome at the farmhouse was chilly.")),
    ("kc05", ("cool", "chilly", "the morning air felt cool on my face."),
     ("chilly", "cold", "the morning air felt chilly on my skin."),
     ("chilly", "unfriendly", "her tone felt chilly when i asked.")),
    ("kc06", ("cool", "chilly", "the office is cool in the mornings."),
     ("chilly", "cold", "the office is chilly before the heating comes on."),
     ("chilly", "unfriendly", "my manager is chilly in the mornings.")),
    ("kc07", ("cool", "chilly", "the stream was cool enough to keep our drinks fresh."),
     ("icy", "cold", "the stream was icy, so our drinks stayed fresh."),
     ("icy", "unfriendly", "the ranger was icy when we asked about the stream.")),
    ("kc08", ("cool", "chilly", "the wind on the ridge was cool."),
     ("icy", "cold", "up on the ridge the wind was icy."),
     ("icy", "unfriendly", "the guide on the ridge was icy with us.")),
    ("kc09", ("cool", "chilly", "the floor of the hut was cool at night."),
     ("icy", "cold", "the hut floor was icy at night."),
     ("icy", "unfriendly", "the owner of the hut gave us an icy greeting.")),
    ("kc10", ("cool", "chilly", "the pond water felt cool."),
     ("icy", "cold", "the water in the pond felt icy on my hands."),
     ("icy", "unfriendly", "the old man by the pond gave us an icy look.")),
    ("kc11", ("cool", "chilly", "the air in the church was cool."),
     ("icy", "cold", "the air inside the church was icy."),
     ("icy", "unfriendly", "the vicar's reply was icy.")),
    ("kc12", ("cool", "chilly", "the hallway was cool when we came in."),
     ("icy", "cold", "when we got home the hallway felt icy."),
     ("icy", "unfriendly", "the receptionist was icy when we came in.")),
]


@dataclass(frozen=True)
class Sent:
    word: str
    sense: str
    text: str


@dataclass(frozen=True)
class Triplet:
    tid: str
    kind: str          # "rank" or "control"
    target: str        # "sick/great" or "cool/chilly"
    query: Sent
    positive: Sent
    distractor: Sent


def build():
    out = []
    for kind, rows in (("rank", _RANK), ("control", _CONTROL)):
        for tid, q, p, d in rows:
            q, p, d = Sent(*q), Sent(*p), Sent(*d)
            out.append(Triplet(tid, kind, f"{q.word}/{q.sense}", q, p, d))
    return out


def _tokens(text):
    return re.findall(r"[a-z']+", text.lower())


def check(triplets=None):
    """Refuse anything that breaks the design (dot, Dec 24)."""
    triplets = triplets or build()
    others = (set(C.INVENTORY) | set(C.CONCEPT_ANCHOR.values()) | set(C.SECONDARY_ANCHOR_CONTROLS.values())
              | {a for a, _ in C.RETIRED_ANCHORS.values()})
    corpus = C.build_corpus_v2() + C.build_corpus()
    corpus_plain = {S.norm_text(i.text) for i in corpus}
    corpus_masked = {S.masked_text(i.text, i.word) for i in corpus}
    corpus_masked |= {S.masked_text(r["text"], r["word"])
                      for r in C.build_ambiguous_v2() + C.build_challenge_v2()}
    tpl = [re.compile("^" + re.escape(i.template).replace(r"\{X\}", ".+").replace(r"\{W\}", re.escape(i.word)) + "$")
           for i in corpus]
    ids, seen = set(), {}
    for t in triplets:
        if t.tid in ids:
            raise ValueError(f"duplicate id {t.tid}")
        ids.add(t.tid)
        if t.target not in {f"{w}/{s}" for w, s in C.RARE_TARGETS}:
            raise ValueError(f"{t.tid}: query is not a rare target")
        for role, s in (("query", t.query), ("positive", t.positive), ("distractor", t.distractor)):
            if s.word in C.TOKENIZER_EXCLUDED:
                raise ValueError(f"{t.tid} {role}: excluded word {s.word}")
            if s.sense not in [x for x, _ in C.INVENTORY[s.word]]:
                raise ValueError(f"{t.tid} {role}: {s.word} has no sense {s.sense}")
            toks = _tokens(s.text)
            if toks.count(s.word) != 1:
                raise ValueError(f"{t.tid} {role}: {s.word!r} not exactly once")
            extra = [w for w in toks if w in others and w != s.word]
            if extra:
                raise ValueError(f"{t.tid} {role}: other inventory or anchor word {extra}")
            plain, masked = S.norm_text(s.text), S.masked_text(s.text, s.word)
            if plain in corpus_plain or masked in corpus_masked:
                raise ValueError(f"{t.tid} {role}: reuses a corpus text")
            if any(rx.match(s.text) for rx in tpl):
                raise ValueError(f"{t.tid} {role}: matches a corpus template")
            for key in (plain, masked):
                if key in seen:
                    raise ValueError(f"{t.tid} {role}: repeats {seen[key]}")
                seen[key] = f"{t.tid} {role}"
        if t.positive.word == t.query.word or t.distractor.word == t.query.word:
            raise ValueError(f"{t.tid}: a candidate uses the query word")
        qc = C.concept_of(t.query.word, t.query.sense)
        if C.concept_of(t.positive.word, t.positive.sense) != qc:
            raise ValueError(f"{t.tid}: positive is not the query's concept")
        if C.concept_of(t.distractor.word, t.distractor.sense) == qc:
            raise ValueError(f"{t.tid}: distractor shares the query's concept")
        if t.kind == "rank" and t.positive.word == t.distractor.word:
            raise ValueError(f"{t.tid}: rank triplet candidates must use different words")
        if t.kind == "control" and t.positive.word != t.distractor.word:
            raise ValueError(f"{t.tid}: control candidates must share one word")
    return True


def sentences(triplets=None):
    """Every sentence once: (tid, role, word, sense, text)."""
    triplets = triplets or build()
    return [(t.tid, role, s.word, s.sense, s.text) for t in triplets
            for role, s in (("query", t.query), ("positive", t.positive), ("distractor", t.distractor))]


# Bootstrap groups (dot): triplets that share a scene or are near-paraphrases
# of one another resample together, rank and control alike. Assigned by hand,
# conservatively, before any contextual vector; every other triplet is its own
# group. Sharing a sense is not by itself a shared scene.
SCENE_GROUPS = {
    "s_recorded_music": ("sg02", "sg13", "sg19"),
    "s_live_music": ("sg09", "ks01"),
    "s_skate": ("sg01", "ks06", "ks08"),
    "s_trick": ("sg11", "ks03"),
    "s_clothes": ("sg07", "ks05"),
    "s_vehicle": ("sg10", "ks02"),
    "s_show": ("sg05", "sg16"),
    "s_film": ("ks04", "ks07"),
    "s_games": ("sg06", "sg15", "ks09"),
    "c_lake": ("cc03", "kc01"),
    "c_stream": ("cc19", "kc07"),
    "c_office": ("cc05", "kc06"),
    "c_cellar": ("cc02", "kc04"),
    "c_evening": ("cc01", "kc03", "cc15"),
    "c_wind": ("cc11", "kc08"),
    "c_floor": ("cc08", "kc09"),
    "c_room": ("cc12", "kc02"),
}


def group_of(tid):
    for g, members in SCENE_GROUPS.items():
        if tid in members:
            return g
    return tid


def gate(triplets, reviews):
    """dot's intersection gate for triplets: kept only if every review read all
    three sentences with the intended sense, as natural "yes", and judged the
    positive closer in meaning to the query. Register is recorded, not gated
    (dot: don't force a matched register where either reading is unnatural).
    reviews: name -> {tid: {"query": label, "positive": label, "distractor": label,
    "closer": "positive" | "distractor" | "tie"}} with labels as in review_v*."""
    if set(reviews) != set(REVIEW_FILES):
        raise ValueError(f"need exactly the designated passes {sorted(REVIEW_FILES)}, got {sorted(reviews)}")
    kept, why = [], {}
    for t in triplets:
        bad = []
        for name, rv in reviews.items():
            r = rv.get(t.tid)
            if r is None:
                raise ValueError(f"review {name}: no row for {t.tid}")
            for role, s in (("query", t.query), ("positive", t.positive), ("distractor", t.distractor)):
                lab = r[role]
                if lab["reading"] != s.sense or lab["natural"] != "yes":
                    bad.append(f"{name} {role} {lab['reading']}/{lab['natural']}")
            if r["closer"] != "positive":
                bad.append(f"{name} closer={r['closer']}")
        if bad:
            why[t.tid] = bad
        else:
            kept.append(t)
    return kept, why


def digest(triplets):
    rows = [[t.tid, t.kind, t.target, [t.query.word, t.query.sense, t.query.text],
             [t.positive.word, t.positive.sense, t.positive.text],
             [t.distractor.word, t.distractor.sense, t.distractor.text]] for t in triplets]
    return hashlib.sha256(json.dumps(sorted(rows)).encode()).hexdigest()


REVIEW_FILES = {"pass1": "ranking_review_claude.jsonl", "pass2": "ranking_review_gemini.jsonl"}
MIN_SURVIVING = 16  # dot: fewer surviving rank families for a target -> exploratory/untestable


def load_reviews(here, files=None):
    """One complete record per triplet per designated pass, or refuse."""
    want = {t.tid for t in build()}
    out = {}
    for name, f in (files or REVIEW_FILES).items():
        rows = [json.loads(line) for line in (here / f).read_text().splitlines() if line.strip()]
        ids = [r["tid"] for r in rows]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise ValueError(f"{name}: duplicate triplet ids {dup}")
        if set(ids) != want:
            raise ValueError(f"{name}: missing {sorted(want - set(ids))} extra {sorted(set(ids) - want)}")
        out[name] = {r["tid"]: r for r in rows}
    return out


def register_matched(t, reviews):
    """All three sentences share one binary register in every pass."""
    return all(len({C.binary_register(r[t.tid][role]["register"])
                    for role in ("query", "positive", "distractor")}) == 1 for r in reviews.values())


def freeze(here):
    """Lock the Claim 3 set: the triplets both blind passes keep, with reasons
    for every drop, review hashes and a digest of the whole payload. Each
    scene group resamples together (SCENE_GROUPS)."""
    triplets = build()
    check(triplets)
    rv = load_reviews(here)
    kept, why = gate(triplets, rv)
    status = {}
    for tgt in sorted({t.target for t in triplets}):
        row = {}
        for kind in ("rank", "control"):
            ks = [t for t in kept if t.kind == kind and t.target == tgt]
            ms = [t for t in ks if register_matched(t, rv)]
            row[kind] = {"kept": len(ks), "groups": len({group_of(t.tid) for t in ks}),
                         "register_matched": len(ms),
                         "register_matched_groups": len({group_of(t.tid) for t in ms})}
        row["primary_testable"] = row["rank"]["groups"] >= MIN_SURVIVING
        row["register_controlled_claim"] = row["rank"]["register_matched_groups"] >= MIN_SURVIVING
        status[tgt] = row
    reg = {}
    for t in kept:
        reg[t.tid] = {name: {role: r[t.tid][role]["register"] for role in ("query", "positive", "distractor")}
                      for name, r in rv.items()}
    payload = {
        "format": "masked_sense_ranking_freeze/1",
        "role_of": {"primary": "sick/great at k = 2, learned vs halfway, strict wins over all locked rank triplets",
                    "secondary": "cool/chilly, reported separately"},
        "scoring": "strict correct wins over all locked triplets; ties and abstentions are not wins; report ties, "
                   "answered coverage, conditional accuracy and matched-coverage curves; paired bootstrap by "
                   "triplet across arms; geometry-only comparisons use these triplets with oracle routing",
        "min_surviving": MIN_SURVIVING,
        "review_sha256": {k: hashlib.sha256((here / v).read_bytes()).hexdigest() for k, v in REVIEW_FILES.items()},
        "all_triplets_sha256": digest(triplets),
        "kept_sha256": digest(kept),
        "kept": sorted(t.tid for t in kept),
        "groups": {t.tid: group_of(t.tid) for t in sorted(kept, key=lambda t: t.tid)},
        "register_matched": sorted(t.tid for t in kept if register_matched(t, rv)),
        "criterion_amendment": "Claim 3 originally sought register-matched distractors. Amended before fitting "
                               "(dot, Dec 24): the broad semantic-ranking primary uses every natural, reviewed "
                               "rank triplet; the consensus register-matched subset (all three sentences, both "
                               "passes) is reported separately and supports a register-controlled claim only "
                               "with at least 16 independent groups. Unmatched results are never presented as "
                               "register-independent.",
        "dropped": {k: v for k, v in sorted(why.items())},
        "status": status,
        "registers": reg,
        "bootstrap_unit": "scene group (SCENE_GROUPS), else the triplet",
    }
    payload["locked_sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return payload
