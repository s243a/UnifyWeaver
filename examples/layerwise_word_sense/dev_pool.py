# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The development pool: made-up sentences with clue marks (design doc, step 5a).

docs/proposals/LAYERWISE_WORD_SENSE_PROJECTIONS.md, "Development pool". For
development only: it sizes H1 and tests the writing rules. No sentence in it may
enter the locked test, and none was written, edited or dropped on any model score.

dev_pool_v1.txt holds one family per word and scene, with two sense sentences:

    cool/lighthouse
    excellent: ... raved^1 about ... so COOL that we [ begged^2 ... tour^2 ] .

The target is in capitals. ^1 and ^2 mark the two clue sets, [ ] the C5 phrase.
The third sentence of a family puts a neighbour word in the target's place, in
the sense sentence that carries the anchored concept. It has no weight in H1.
"~word" after the family's name picks that neighbour by hand.

Marks and evidence. A clue set is a set of words that settles the sense together
with the target. It is a promise in one direction only: with no clue set visible,
other words may still give the sense away. shared() gives the words that carry no
evidence for certain: where both sense sentences have the same WordPieces at the
same positions. With everything else hidden the two inputs are identical.

    python3 examples/layerwise_word_sense/dev_pool.py   # check every rule, count the masks
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import masking as M  # noqa: E402

POOL = HERE / "dev_pool_v1.txt"
VOCAB = HERE / "bert_base_uncased_vocab.txt"
MIN_PIECES, MAX_PIECES, MIN_SPLIT = 18, 26, 2
PER_WORD = 8

# word -> {sense: concept or None}. The plain senses keep the word's own direction.
SENSES = {
    "sick": {"great": "praise", "ill": "illness"},
    "cool": {"excellent": "praise", "chilly": "cold_temp"},
    "wicked": {"great": "praise", "evil": None},
    "sweet": {"great": "praise", "sugary": None},
    "chilly": {"cold": "cold_temp", "unfriendly": None},
    "icy": {"cold": "cold_temp", "unfriendly": None},
    "green": {"nauseous": "illness", "colour": None},
    "rough": {"unwell": "illness", "coarse": None},
    "neat": {"great": "praise", "tidy": None},
    "solid": {"great": "praise", "firm": None},
    "brilliant": {"great": "praise", "bright": None},
    "bitter": {"cold": "cold_temp", "taste": None},
    "crisp": {"cold": "cold_temp", "crunchy": None},
    "raw": {"cold": "cold_temp", "uncooked": None},
    "faint": {"unwell": "illness", "dim": None},
    "funny": {"unwell": "illness", "amusing": None},
}
ANCHOR = {"praise": "awesome", "cold_temp": "cold", "illness": "ill"}
# The other neighbour, used in every second family: a close word that fits there.
CLOSE = {"praise": "great", "cold_temp": "chilly", "illness": "sick"}
CLOSE_FOR = {("chilly", "cold_temp"): "icy", ("sick", "illness"): "dizzy", ("faint", "illness"): "weak"}


@dataclass(frozen=True)
class Family:
    fid: str
    word: str
    rows: tuple        # the two sense rows, masking.Row
    neighbour: M.Row   # a plain row: the neighbour word, no sense


def wordpiece(word, vocab):
    """Greedy longest match, as BERT's tokenizer does for one lower-case word."""
    out, start = [], 0
    while start < len(word):
        end = len(word)
        while end > start and ("##" if start else "") + word[start:end] not in vocab:
            end -= 1
        if end == start:
            return ["[UNK]"]
        out.append(("##" if start else "") + word[start:end])
        start = end
    return out


@lru_cache(maxsize=1)
def vocabulary():
    lines = VOCAB.read_text(encoding="utf-8").split("\n")
    return {t: i for i, t in enumerate(lines[:-1] if lines[-1] == "" else lines)}


def pieces(row, vocab=None):
    vocab = vocabulary() if vocab is None else vocab
    return tuple(len(wordpiece(w, vocab)) for w in row.words)


def parse_line(line, fid, word):
    sense, text = (x.strip() for x in line.split(":", 1))
    words, clues, span, target = [], {"1": [], "2": []}, [], []
    for tok in text.split():
        if tok in "[]":
            span.append(len(words))
            continue
        m = re.fullmatch(r"(.+)\^([12])", tok)
        if m:
            tok = m[1]
            clues[m[2]].append(len(words))
        if tok == word.upper():
            target.append(len(words))
        words.append(tok.lower())
    if len(target) != 1 or len(span) != 2:
        raise ValueError(f"{fid} {sense}: one target and one phrase are needed")
    return M.check_row(M.Row(f"{fid}/{sense}", tuple(words), target[0], word, sense, fid,
                             tuple(tuple(c) for c in clues.values()), (tuple(span),)))


def neighbour(fid, word, index, rows, by_hand=None):
    """Families 0, 2, 4, 6 of a word take the anchor, the others a close word. A
    word with two anchored senses gives each of them half of its families."""
    concepts = [(s, c) for s, c in SENSES[word].items() if c]
    sense, concept = concepts[(index // 2) % len(concepts)]
    new = ANCHOR[concept] if index % 2 == 0 else CLOSE_FOR.get((word, concept), CLOSE[concept])
    new = by_hand or new
    base = next(r for r in rows if r.sense == sense)
    words = tuple(new if i == base.target else w for i, w in enumerate(base.words))
    return M.check_row(M.Row(f"{fid}/~{new}", words, base.target, new, None, fid, base.clue_sets, base.phrases))


def load(path=POOL):
    out, fid, held, count, hand = [], None, [], {}, None

    def close():
        if fid is None:
            return
        word = fid.split("/")[0]
        if {r.sense for r in held} != set(SENSES[word]) or len(held) != 2:
            raise ValueError(f"{fid}: exactly one sentence per sense is needed")
        i = count.get(word, 0)
        count[word] = i + 1
        out.append(Family(fid, word, tuple(held), neighbour(fid, word, i, held, hand)))
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            close()
            fid, _, hand = line.partition(" ~")
            held, hand = [], hand.strip() or None
        else:
            held.append(parse_line(line, fid, fid.split("/")[0]))
    close()
    return out


def shared(f, vocab=None):
    """Per sense row, the words with the same WordPieces at the same positions in
    the other sense row: the target and what surrounds it, but no evidence."""
    vocab = vocabulary() if vocab is None else vocab
    split = [[wordpiece(w, vocab) for w in r.words] for r in f.rows]
    flat = [[p for w in s for p in w] for s in split]
    out = []
    for s, mine, other in zip(split, flat, reversed(flat)):
        keep, at = set(), 0
        for i, w in enumerate(s):
            if mine[at:at + len(w)] == other[at:at + len(w)]:
                keep.add(i)
            at += len(w)
        out.append(frozenset(keep))
    return tuple(out)


def earlier_texts():
    """Every sentence of Part A and its crossed sets, as word tuples."""
    sys.path.insert(0, str(HERE.parent / "masked_sense_mapping"))
    import corpus_v2 as C
    import crossed_v1, crossed_v2, crossed_v3, crossed_v4
    import dictionary_check as DC
    import ranking_v1 as R
    texts = [it.text for it in C.build_corpus_v2()]
    texts += [r["text"] for r in C.build_challenge_v2() + C.build_ambiguous_v2()]
    texts += [t for *_, t in R.sentences()]
    for X in (crossed_v1, crossed_v2, crossed_v3, crossed_v4):
        texts += [s.text for s in X.sentences()]
    return {tuple(DC.split_words(t)) for t in texts}


def problems(f, vocab=None):
    """What is wrong with one family, by the design's rules. Empty when it passes."""
    out, seen = [], []
    for r in (*f.rows, f.neighbour):
        p = pieces(r, vocab)
        start = sum(p[:r.target])
        (a, b), = r.phrases
        seen.append((sum(p), start, sum(p[:a]), sum(p[a:b])))
        if p[r.target] != 1:
            out.append(f"{r.rid}: the target is not one WordPiece")
        if not MIN_PIECES <= sum(p) <= MAX_PIECES:
            out.append(f"{r.rid}: {sum(p)} WordPieces")
        if sum(k > 1 for i, k in enumerate(p) if i != r.target) < MIN_SPLIT:
            out.append(f"{r.rid}: fewer than {MIN_SPLIT} split context words")
        if len(r.clue_sets) < 2 or set(r.clue_sets[0]) & set(r.clue_sets[1]):
            out.append(f"{r.rid}: two clue sets that share no word are needed")
        if all(any(a <= i < b for i in c) for c in r.clue_sets):
            out.append(f"{r.rid}: no clue set lies outside the phrase")
        if a <= r.target < b:
            out.append(f"{r.rid}: the phrase contains the target")
    for name, col in zip(("length", "target position", "phrase start", "phrase length"), zip(*seen)):
        if len(set(col)) != 1:
            out.append(f"{f.fid}: {name} differs {col}")
    return out


def check(families=None, vocab=None):
    """Refuse the pool if any rule is broken. -> a summary"""
    fams = load() if families is None else families
    bad = [p for f in fams for p in problems(f, vocab)]
    ids = [f.fid for f in fams]
    scenes = [f.fid.split("/")[1] for f in fams]
    if len(set(ids)) != len(ids) or len(set(scenes)) != len(scenes):
        bad.append("a family or scene appears twice")
    blocked = set(SENSES) | set(ANCHOR.values())
    texts = [r.words for f in fams for r in (*f.rows, f.neighbour)]
    if len(set(texts)) != len(texts):
        bad.append("a sentence appears twice")
    for f in fams:
        for r in (*f.rows, f.neighbour):
            other = sorted({w for i, w in enumerate(r.words) if i != r.target} & blocked)
            if other:
                bad.append(f"{r.rid}: other target or anchor words in the context: {other}")
    old = earlier_texts()
    bad += [f"repeats an earlier sentence: {' '.join(t)}" for t in texts if t in old]
    if bad:
        raise ValueError("\n".join(bad))
    by = {}
    for f in fams:
        by[f.word] = by.get(f.word, 0) + 1
    return {"families": len(fams), "sentences": len(texts), "by_word": by, "sha256": digest(fams)}


def digest(families):
    return hashlib.sha256(json.dumps([[r.rid, r.words, r.target, r.clue_sets, r.phrases]
                                      for f in families for r in (*f.rows, f.neighbour)]).encode()).hexdigest()


EVIDENCE = ("clue", "unknown", "indistinguishable")


def ids(r, vocab=None):
    vocab = vocabulary() if vocab is None else vocab
    return [vocab[t] for w in r.words for t in wordpiece(w, vocab)]


def differing(f):
    """The WordPiece positions at which the two sense sentences differ."""
    return tuple(i for i, (x, y) in enumerate(zip(*(ids(r) for r in f.rows))) if x != y)


def evidence(f, r, mask):
    """What a masked sense sentence still holds.

    indistinguishable   every WordPiece at which the two sense sentences differ is
                        hidden, so both give the same input. The shared words may
                        still favour one sense, but nothing says which sentence of
                        the pair this is. It comes first: a mark cannot overrule it
    clue                a marked clue set is whole
    unknown             anything between. The marks promise that a set is enough, not
                        that nothing is left without it
    """
    if set(differing(f)) <= set(mask.hidden):
        return "indistinguishable"
    return "clue" if mask.clue_visible else "unknown"


def encoded(r, hidden):
    """Everything BERT is given for one sentence, and where the target is read."""
    v = vocabulary()
    x = [v["[CLS]"], *(v["[MASK]"] if i in hidden else t for i, t in enumerate(ids(r))), v["[SEP]"]]
    return {"input_ids": x, "attention_mask": [1] * len(x), "token_type_ids": [0] * len(x),
            "position_ids": list(range(len(x))), "target": 1 + sum(pieces(r)[:r.target])}


def designed_pairs(families):
    """The abstention inputs, made on purpose: per family, hide every differing
    WordPiece (`differing`) or all context (`context`). Both sense sentences must
    then encode to the same input, or this stops. {(family, kind): (hidden, input)}

    A controlled test on balanced pairs, not a sample of naturally unclear text."""
    out = {}
    for f in families:
        n = sum(pieces(f.rows[0]))
        t = sum(pieces(f.rows[0])[:f.rows[0].target])
        for kind, hidden in (("differing", differing(f)), ("context", tuple(i for i in range(n) if i != t))):
            a, b = (encoded(r, set(hidden)) for r in f.rows)
            if a != b or t in hidden or not hidden:
                raise ValueError(f"{f.fid} {kind}: the two inputs are not the same")
            out[f.fid, kind] = (hidden, a)
    return out


def mask_digest(tests):
    return M.digest([[list(x.key), list(x.mask.hidden)] for _, t in sorted(tests.items(), key=str) for x in t])


def mask_count(families=None, seed=0, n_draws=4):
    """What the masks come to on the sense sentences, from the tokenizer and the
    marks alone (design doc D4). No state, no score."""
    fams = load() if families is None else families
    rows = [r for f in fams for r in f.rows]
    ps = [pieces(r) for r in rows]
    tests = M.fixed_tests(rows, ps, seed, n_draws, by_family=True)
    out = M.inventory(rows, ps, tests)
    size = {r.rid: p for r, p in zip(rows, ps)}

    def cuts(x):
        """Whether the mask hides some but not all WordPieces of a word."""
        at, hid = 0, set(x.mask.hidden)
        for k in size[x.row.rid]:
            if 0 < len(hid & set(range(at, at + k))) < k:
                return True
            at += k
        return False
    for rate in M.TEST_RATES:
        c3 = [(x.row, cuts(x)) for x in tests[("C3", rate)]]
        words, by_fam = {}, {}
        for r, c in c3:
            words.setdefault(r.word, []).append(c)
            by_fam.setdefault(r.family, []).append(c)
        mean = {k: sum(v) / len(v) for k, v in words.items()}
        share = [sum(v) / len(v) for v in by_fam.values()]
        out["cells"][f"C3@{rate}"].update(
            cuts_a_word=round(sum(c for _, c in c3) / len(c3), 4),
            cuts_a_word_by_word={k: round(v, 3) for k, v in sorted(mean.items())},
            families_where_no_mask_cuts_a_word=sum(s == 0 for s in share))
    by = {f.fid: f for f in fams}
    for (c, rate), ts in tests.items():
        if c in ("C3", "C4", "C5", "C6"):
            e = [evidence(by[x.row.family], x.row, x.mask) for x in ts]
            out["cells"][c if rate is None else f"{c}@{rate}"]["evidence"] = {k: e.count(k) for k in EVIDENCE}
    h1 = M.h1_manifest(tests, delta=0.05, layers=range(1, 13), n_layers=13)
    out["designed_pairs"] = {}
    for kind in ("differing", "context"):
        x = [(len(h), len(e["input_ids"]) - 3) for (_, k), (h, e) in designed_pairs(fams).items() if k == kind]
        share = sorted(h / n for h, n in x)
        out["designed_pairs"][kind] = {"families": len(x), "share_of_context_hidden": {
            "lowest": round(share[0], 3), "median": round(share[len(share) // 2], 3), "highest": round(share[-1], 3)}}
    out["test_masks_sha256"] = mask_digest(tests)
    out["eligible_families"] = len(h1["families"])
    out["ineligible_families"] = h1["ineligible"]
    out["c3_and_c4_stay_separate"] = out["cells"][f"C3@{M.RATE}"]["cuts_a_word"] >= 0.5
    return out


if __name__ == "__main__":
    print(json.dumps({"pool": check(), "masks": mask_count()}, indent=1))
