# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Blind reviews of the development pool: the reading sheets and the gate.

docs/proposals/LAYERWISE_WORD_SENSE_PROJECTIONS.md D4. Three passes, each by a
reader who sees neither the intended sense nor the clue marks nor another pass:

  reading   the whole sentence, target in capitals: which sense, and is it natural
  clue      the target and ONE clue set, every other word a blank. Which sense, or
            "cannot tell". Also, once per family, only the words that both sense
            sentences share at the same positions. A reading there is a leaning of
            the scene, not evidence: the input is the same for both senses. It is
            reported and fails nothing
  blank     the target a blank: which words of a fixed list fit naturally, and the
            register, which the target itself could give away

Two smaller sheets fail no family by themselves: `words` asks of each new word whether
its anchored sense means what the anchor means, and `masked` is a fixed sample of actual masked
sentences, read to see how often the clue rule agrees with a person.

A pass is one JSONL file per reviewer. An item's id is a hash of what the reader
saw, so an edited sentence needs a new answer. The gate refuses missing, repeated
or extra items, and unknown labels.

    python3 examples/layerwise_word_sense/dev_review.py sheets OUTDIR
    python3 examples/layerwise_word_sense/dev_review.py gate [reviewer]
    python3 examples/layerwise_word_sense/dev_review.py freeze claude gemini
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dev_pool as P  # noqa: E402

BLANK = "___"
CANNOT = "cannot tell"
NATURAL = ("yes", "awkward", "no")
REGISTERS = ("formal", "casual", "neutral")
# What the readers are shown for each sense.
GLOSS = {
    "sick": {"great": "very good", "ill": "unwell"},
    "cool": {"excellent": "very good", "chilly": "low in temperature"},
    "wicked": {"great": "very good", "evil": "morally bad, evil"},
    "sweet": {"great": "very good", "sugary": "tasting of sugar"},
    "chilly": {"cold": "low in temperature", "unfriendly": "unfriendly"},
    "icy": {"cold": "very cold", "unfriendly": "unfriendly"},
    "green": {"nauseous": "looking unwell", "colour": "green in colour"},
    "rough": {"unwell": "unwell", "coarse": "not smooth to the touch"},
    "neat": {"great": "very good", "tidy": "tidy"},
    "solid": {"great": "very good", "firm": "firm, not soft or loose"},
    "brilliant": {"great": "very good", "bright": "giving strong light"},
    "bitter": {"cold": "very cold", "taste": "sharp in taste"},
    "crisp": {"cold": "cool and fresh, of weather", "crunchy": "crunchy"},
    "raw": {"cold": "cold and damp, of weather", "uncooked": "not cooked"},
    "faint": {"unwell": "weak and about to pass out", "dim": "hard to see, hear or smell"},
    "funny": {"unwell": "slightly unwell", "amusing": "making people laugh"},
}
WORD_LIST = tuple(sorted({*P.SENSES, *P.ANCHOR.values(), "great", "weak", "dizzy", "excellent", "terrible",
                          "hot", "warm", "quiet", "busy", "empty", "strange", "expensive", "late", "famous"}))
# New words only: a plain phrase per anchored sense, and one for the other sense.
PHRASES = {
    "neat": ("that was a neat idea", "a neat pile of papers"),
    "solid": ("she gave a solid performance", "a solid wooden table"),
    "brilliant": ("what a brilliant film", "a brilliant white light"),
    "bitter": ("a bitter wind", "a bitter cup of coffee"),
    "crisp": ("a crisp autumn morning", "a crisp cracker"),
    "raw": ("a raw winter morning", "a raw carrot"),
    "faint": ("he felt faint and sat down", "a faint sound upstairs"),
    "funny": ("my stomach feels funny", "a funny joke"),
}
MIN_KEPT, MIN_FAMILIES, MIN_ELIGIBLE = 96, 4, 0.9     # fixed in the design (D4) before any review
REVIEWERS = ("claude", "gemini")
SAMPLE = 24      # masked sentences per group
SHEETS = {"reading": 2, "clue": 2, "blank": 1}
KINDS = (*SHEETS, "words", "masked")


def item_id(kind, text):
    return hashlib.sha256(f"{kind}|{text}".encode()).hexdigest()[:10]


def options(word):
    """The two readings in an order that does not follow the table."""
    g = sorted(GLOSS[word].values(), key=lambda s: hashlib.sha256(f"{word}|{s}".encode()).hexdigest())
    return g


def show(row, visible=None, target=True):
    return " ".join((w.upper() if target else BLANK) if i == row.target else
                    w if visible is None or i in visible else BLANK for i, w in enumerate(row.words))


def views(f):
    """What the clue pass shows: {(sense, 0 or 1): text}, and {None: text} for the
    shared words, which look the same for both senses."""
    out = {(r.sense, k): show(r, set(c)) for r in f.rows for k, c in enumerate(r.clue_sets)}
    # One blank per WordPiece here: a blank per word would show how many words are
    # hidden, which can differ between the two sentences.
    hidden = set(P.differing(f))
    both = {show_masked(r, hidden).replace("[?][?]", "[?] [?]").replace("[?][?]", "[?] [?]").replace("[?]", BLANK)
            for r in f.rows}
    if len(both) != 1:
        raise ValueError(f"{f.fid}: the shared words look different in the two sentences")
    out[None] = both.pop()
    return out


def items(families=None):
    """{kind: [(sheet number, item)]}. A family's sentences are spread over the
    sheets of a pass as far as they go."""
    fams = P.load() if families is None else families
    out, seen = {k: [] for k in SHEETS}, set()

    def add(kind, sheet, text, **more):
        # Two sentences can look alike once their other words are blank: one item, one answer.
        i = item_id(kind, text)
        if i not in seen:
            seen.add(i)
            out[kind].append((sheet % SHEETS[kind], {"id": i, "text": text, **more}))
    for n, f in enumerate(fams):
        opts = options(f.word)
        for s, r in enumerate(f.rows):
            add("reading", n + s, show(r), word=r.word, options=opts)
            add("blank", n + s, show(r, target=False))
        for k, text in enumerate(views(f).values()):
            add("clue", n + k, text, word=f.word, options=[*opts, CANNOT])
        base = next(s for s, r in enumerate(f.rows) if r.clue_sets == f.neighbour.clue_sets
                    and r.words[:r.target] == f.neighbour.words[:r.target])
        add("reading", n + base + 1, show(f.neighbour), word=f.neighbour.word, options=None)
    return {k: sorted(v, key=lambda x: (x[0], x[1]["id"])) for k, v in out.items()}


def word_items():
    """Would the anchor say the same in this phrase? The other sense is the check
    that the reader does not simply agree."""
    out = []
    for w, ps in PHRASES.items():
        for p in ps:
            text = " ".join(x.upper() if x == w else x for x in p.split())
            out.append({"id": item_id("words", text), "text": text, "word": w,
                        "options": sorted(set(P.ANCHOR.values())) + ["none of these"]})
    return sorted(out, key=lambda x: x["id"])


def show_masked(r, hidden):
    """What BERT gets: every hidden WordPiece is one [?], also inside a word."""
    at, out = 0, []
    for i, w in enumerate(r.words):
        ps = P.wordpiece(w, P.vocabulary())
        t = "".join("[?]" if at + k in hidden else x.removeprefix("##") for k, x in enumerate(ps))
        out.append(t.upper() if i == r.target else t)
        at += len(ps)
    return " ".join(out)


def masked_sample(families=None, seed=0):
    """[(group, family, row, item)]: SAMPLE sense sentences each from C3 at 15% and
    50%, C4 at 30%, C5, and from all C3 and C4 masks that hide every marked clue.
    Every family appears at most once, so no item gives another away."""
    fams = P.load() if families is None else families
    rows = [r for f in fams for r in f.rows]
    tests = P.M.fixed_tests(rows, [P.pieces(r) for r in rows], seed, by_family=True)
    groups = {f"{c} {q}, clue left": [x for x in tests[(c, q)] if x.mask.clue_visible]
              for c, q in (("C3", 0.15), ("C3", 0.5), ("C4", 0.3))}
    groups["C5"] = tests[("C5", None)]
    groups["no marked clue"] = [x for (c, q), t in tests.items() if c in ("C3", "C4") for x in t
                                if not x.mask.clue_visible]
    by, out, used = {f.fid: f for f in fams}, [], set()
    for g, ts in reversed(groups.items()):       # the rarest group first
        n = 0
        for x in sorted(ts, key=lambda x: item_id(g, repr(x.key))):
            if x.row.family in used or n == SAMPLE:
                continue
            used.add(x.row.family)
            n += 1
            text = show_masked(x.row, set(x.mask.hidden))
            out.append((g, by[x.row.family], x.row,
                        {"id": item_id("masked", text), "text": text, "word": x.row.word,
                         "options": [*options(x.row.word), CANNOT]}))
    return out


def write_sheets(outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for kind, xs in items().items():
        for k in range(SHEETS[kind]):
            rows = [x for s, x in xs if s == k]
            (outdir / f"{kind}_{k + 1}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
            print(kind, k + 1, len(rows))
    small = {"words": word_items(),
             "masked": sorted({x["id"]: x for *_, x in masked_sample()}.values(), key=lambda x: x["id"])}
    for kind, rows in small.items():
        (outdir / f"{kind}_1.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
        print(kind, 1, len(rows))


def read_pass(path, kind, want):
    """{id: answer}, refusing anything that does not cover the items exactly."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        a = json.loads(line)
        if a["id"] in out:
            raise ValueError(f"{path}: {a['id']} is answered twice")
        if a["id"] not in want:
            raise ValueError(f"{path}: unknown item {a['id']}")
        x = want[a["id"]]
        if kind == "blank":
            if set(a["fits"]) - set(WORD_LIST) or a["register"] not in REGISTERS:
                raise ValueError(f"{path}: unknown word or register in {a['id']}")
        elif kind == "clue":
            if a["reading"] not in x["options"]:
                raise ValueError(f"{path}: unknown reading in {a['id']}")
        elif a["natural"] not in NATURAL or \
                (x["options"] and a["reading"] not in (*x["options"], "both", "neither")):
            raise ValueError(f"{path}: unknown label in {a['id']}")
        out[a["id"]] = a
    if set(out) != set(want):
        raise ValueError(f"{path}: {len(set(want) - set(out))} items have no answer")
    return out


def load_reviews(name, families=None):
    want = {k: {x["id"]: x for _, x in v} for k, v in items(families).items()}
    return {k: read_pass(HERE / f"dev_review_v1_{k}_{name}.jsonl", k, want[k]) for k in SHEETS}


def read_small(kind, name, xs):
    """One of the two smaller sheets, complete and with known labels only."""
    want, out = {x["id"]: x for x in xs}, {}
    for line in (HERE / f"dev_review_v1_{kind}_{name}.jsonl").read_text().splitlines():
        a = json.loads(line)
        if a["id"] in out or a["id"] not in want or a["reading"] not in want[a["id"]]["options"]:
            raise ValueError(f"{kind}: bad or repeated answer {a['id']}")
        out[a["id"]] = a
    if set(out) != set(want):
        raise ValueError(f"{kind}: {len(set(want) - set(out))} items have no answer")
    return out


def check_words(name):
    """{word: [what the anchored phrase and the other phrase were read as]}. A word
    holds if only its anchored phrase is read as its anchor."""
    a, out = read_small("words", name, word_items()), {}
    for w, ps in PHRASES.items():
        got = [next(a[x["id"]]["reading"] for x in word_items()
                    if x["text"] == " ".join(t.upper() if t == w else t for t in p.split())) for p in ps]
        anchor = next(P.ANCHOR[c] for c in P.SENSES[w].values() if c)
        out[w] = {"anchored": got[0], "other": got[1], "holds": got[0] == anchor and got[1] == "none of these"}
    return out


def score_masked(name, families=None):
    """{group: {right, wrong, cannot tell}} on the fixed sample of masked sentences."""
    sample, out = masked_sample(families), {}
    a = read_small("masked", name, [x for *_, x in sample])
    for g, f, row, x in sample:
        got = a[x["id"]]["reading"]
        k = CANNOT if got == CANNOT else "right" if got == GLOSS[f.word][row.sense] else "wrong"
        out.setdefault(g, dict.fromkeys(("right", "wrong", CANNOT), 0))[k] += 1
    return out


def judge(families, reviews):
    """{family: [reasons it fails]} for one reviewer. Register: both sense sentences
    must share one side of casual / not casual."""
    out = {}
    for f in families:
        bad, sides, gloss = [], set(), GLOSS[f.word]
        for r in f.rows:
            a = reviews["reading"][item_id("reading", show(r))]
            if a["reading"] != gloss[r.sense]:
                bad.append(f"{r.sense}: read as {a['reading']}")
            if a["natural"] != "yes":
                bad.append(f"{r.sense}: natural {a['natural']}")
            sides.add(reviews["blank"][item_id("blank", show(r, target=False))]["register"] == "casual")
        for key, text in views(f).items():
            c = reviews["clue"][item_id("clue", text)]["reading"]
            if key is not None and c != gloss[key[0]]:
                bad.append(f"{key[0]}: clue set {key[1] + 1} read as {c}")
        if len(sides) > 1:
            bad.append("register differs")
        if reviews["reading"][item_id("reading", show(f.neighbour))]["natural"] != "yes":
            bad.append(f"neighbour {f.neighbour.word}: not natural")
        out[f.fid] = bad
    return out


def freeze(names, families=None):
    """What both blind reviews leave, and the counts that decide whether to go on.
    A family needs every reviewer; a word needs every reviewer's meaning check, if it
    is new, and MIN_FAMILIES families. All counts are redone on what is kept."""
    fams = P.load() if families is None else families
    if sorted(names) != list(REVIEWERS):
        raise ValueError(f"two reviewers are needed, exactly {' and '.join(REVIEWERS)}")
    fails = {n: judge(fams, load_reviews(n, fams)) for n in names}
    words = {n: check_words(n) for n in names}
    off = sorted(w for w in PHRASES if not all(words[n][w]["holds"] for n in names))
    keep = [f for f in fams if f.word not in off and not any(fails[n][f.fid] for n in names)]
    count = Counter(f.word for f in keep)
    few = sorted(w for w in P.SENSES if w not in off and count[w] < MIN_FAMILIES)
    keep = [f for f in keep if f.word not in few]
    masks = P.mask_count(keep)
    share = masks["eligible_families"] / len(keep) if keep else 0
    files = [P.POOL, P.VOCAB] + [HERE / f"dev_review_v1_{k}_{n}.jsonl" for n in sorted(names) for k in KINDS]
    return {"reviewers": sorted(names), "pool_sha256": P.digest(fams),
            "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "families": [f.fid for f in keep], "words": dict(Counter(f.word for f in keep)),
            "dropped": {f.fid: {n: fails[n][f.fid] for n in names if fails[n][f.fid]}
                        for f in fams if any(fails[n][f.fid] for n in names)},
            "words_off_by_meaning": off, "words_with_too_few_families": few,
            "masks": masks, "masked_sample": {n: score_masked(n, fams) for n in names},
            "go_on": len(keep) >= MIN_KEPT and share >= MIN_ELIGIBLE}


if __name__ == "__main__":
    if sys.argv[1:2] == ["sheets"] and len(sys.argv) == 3:
        write_sheets(sys.argv[2])
    elif sys.argv[1:2] == ["gate"]:
        fams = P.load()
        for name in sys.argv[2:] or ("claude",):
            res = judge(fams, load_reviews(name, fams))
            print(json.dumps({"reviewer": name, "pass": sum(not v for v in res.values()),
                              "fail": {k: v for k, v in res.items() if v},
                              "words": {w: v["holds"] for w, v in check_words(name).items()},
                              "masked_sample": score_masked(name, fams)}, indent=1))
    elif sys.argv[1:2] == ["freeze"]:
        print(json.dumps(freeze(sys.argv[2:]), indent=1))
    else:
        raise SystemExit(__doc__)
