# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Dictionary check: step 2 of LAYERWISE_WORD_SENSE_PROJECTIONS.md.

Reads the tokenizer and BERT's input embedding table, and nothing else. No
sentence is run through the model. It reports

  1. which words are one WordPiece, and the resulting entries;
  2. the temperature: the largest value in the grid at which a query sitting
     exactly on any entry of the halfway dictionary gives it at least 0.9;
  3. each entry's nearest neighbour from another word;
  4. the spread of alpha per concept, for the present words and for the
     candidates, and how far one shared angle is from one shared weight;
  5. how often the words of the finished corpora split into several WordPieces,
     which decides whether token and whole-word masking differ.

    # Smoke test, random vectors (no download; not evidence):
    python3 examples/layerwise_word_sense/dictionary_check.py --tiny --out /tmp/dictionary_check.json
    # Pinned run (CPU):
    python3 examples/layerwise_word_sense/dictionary_check.py \\
        --model bert-base-uncased --revision 86b5e0934494bd15c9632b12f734a8a67f723594 \\
        --out examples/layerwise_word_sense/results/dictionary_check_v1.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "masked_sense_mapping"))

import corpus_v2 as C  # noqa: E402
import crossed_v4 as X  # noqa: E402
import dictionary as D  # noqa: E402
import geometry as G  # noqa: E402
import words as W  # noqa: E402

FORMAT = "layerwise_dictionary_check/1"
TAU_GRID = (0.1, 0.05, 0.025)
TAU_FLOOR = 0.9
MASK_RATE = 0.15
PINNED = {"model": "bert-base-uncased", "revision": "86b5e0934494bd15c9632b12f734a8a67f723594"}


def sha(x):
    if isinstance(x, np.ndarray):
        return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def senses():
    return {w: rows for w, rows in C.INVENTORY.items() if w not in C.TOKENIZER_EXCLUDED}


def split_words(text):
    """The words and punctuation marks BERT's basic tokenizer would split at."""
    return re.findall(r"[^\W_]+|[^\w\s]|_", text.lower())


def corpus_texts():
    """(text, target word) of the finished corpora: corpus_v2 and the crossed set."""
    out = [(i.text, i.word) for i in C.build_corpus_v2()] + [(s.text, s.word) for s in X.sentences()]
    return sorted(set(out))


def input_sha():
    return sha([sorted(senses().items()), sorted(C.CONCEPT_ANCHOR.items()), list(W.OTHER_WORDS),
                sorted((k, list(v)) for k, v in W.CONCEPT_CANDIDATES.items()),
                [list(t) for t in corpus_texts()], list(TAU_GRID), TAU_FLOOR])


def all_words():
    out = set(senses()) | set(C.CONCEPT_ANCHOR.values()) | set(W.OTHER_WORDS)
    for v in W.CONCEPT_CANDIDATES.values():
        out |= set(v)
    return sorted(out)


def pieces_of(tok, words):
    out = {}
    for w in words:
        p = tok.tokenize(w)
        i = tok.convert_tokens_to_ids(p[0]) if len(p) == 1 else None
        out[w] = {"pieces": p, "id": None if i is None or i == tok.unk_token_id else int(i)}
    return out


def spread(lex, anchor, words):
    """alpha of each word to the anchor, and the largest gap in degrees between
    one shared lambda = 1 and the best single shared angle for these words."""
    al = {w: math.degrees(G.angle(lex[w], lex[anchor])) for w in words if w in lex and w != anchor}
    if not al:
        return {"n": 0}
    half = [math.degrees(D.lam_to_theta(1.0, math.radians(a))) for a in al.values()]
    return {"n": len(al), "min": round(min(al.values()), 3), "max": round(max(al.values()), 3),
            "shared_angle_gap_at_lambda_1_deg": round((max(half) - min(half)) / 2, 3),
            "alpha_deg": {w: round(a, 3) for w, a in sorted(al.items(), key=lambda t: t[1])}}


def neighbours(dic, K):
    S = np.clip(K @ K.T, -1.0, 1.0)
    S[dic.word_of[:, None] == dic.word_of[None, :]] = -np.inf
    out = {}
    for i, e in enumerate(dic.entries):
        j = int(np.argmax(S[i]))
        out[e.eid] = {"nearest": dic.entries[j].eid, "deg": round(math.degrees(math.acos(S[i, j])), 3)}
    return out


def split_report(tok, items):
    """How the context words of the finished corpora split into WordPieces."""
    n_words = n_split = n_sent = 0
    masks, lengths, examples = Counter(), [], Counter()
    for text, word in items:
        ws = split_words(text)
        if ws.count(word) != 1:
            raise ValueError(f"{word!r} is not exactly one word of {text!r}")
        ctx = [w for w in ws if w != word]
        p = [len(tok.tokenize(w)) for w in ctx]
        n_words += len(ctx)
        n_split += sum(k > 1 for k in p)
        n_sent += any(k > 1 for k in p)
        examples.update(w for w, k in zip(ctx, p) if k > 1)
        lengths.append(sum(p) + 1)
        masks[max(1, round(MASK_RATE * sum(p)))] += 1
    return {"sentences": len(items), "context_words": n_words, "split_words": n_split,
            "split_word_share": round(n_split / n_words, 4), "sentences_with_a_split_word": n_sent,
            "split_sentence_share": round(n_sent / len(items), 4),
            "wordpieces_median": float(np.median(lengths)), "wordpieces_max": int(max(lengths)),
            "masked_at_15_percent": {str(k): v for k, v in sorted(masks.items())},
            "most_common_split_words": examples.most_common(20)}


def run(tok, E, meta):
    wp = pieces_of(tok, all_words())
    lex = {w: np.asarray(E[v["id"]], dtype=np.float64) for w, v in wp.items() if v["id"] is not None}
    need = sorted((set(senses()) | set(C.CONCEPT_ANCHOR.values())) - set(lex))
    if need:
        raise SystemExit(f"inventory words that are not one WordPiece: {need}")
    others = [w for w in W.OTHER_WORDS if w in lex]
    entries = D.make_entries(senses(), C.CONCEPT_ANCHOR, others)
    dic = D.Dictionary(entries, lex, C.CONCEPT_ANCHOR, "halfway")
    K = dic.keys({})
    tau, rows = D.choose_tau(K, dic.n_senses, TAU_GRID, TAU_FLOOR)
    for r in rows:
        p = D.sitting_probability(K, dic.n_senses, r["tau"])
        order = sorted(r.pop("below"), key=lambda i: p[i])
        r["lowest"] = [[dic.entries[i].eid, round(float(p[i]), 4)] for i in order[:15]]
        r["min"] = round(r["min"], 4)
        r["min_uncorrected"] = round(float(D.sitting_probability(K, dic.n_senses, r["tau"],
                                                                 corrected=False).min()), 4)
    nb = neighbours(dic, K)
    present = {c: [w for w, r in senses().items() if any(cc == c for _, cc in r)] for c in C.CONCEPT_ANCHOR}
    anchored = {}
    for kind in ("halfway", "anchor"):
        k2 = D.Dictionary(entries, lex, C.CONCEPT_ANCHOR, kind).keys({})
        al = D.aliases(k2)
        anchored[kind] = sorted([dic.entries[i].eid, dic.entries[j].eid] for i, j in enumerate(al) if i != j)
    return {"format": FORMAT, **meta, "input_sha256": input_sha(),
            "n_entries": len(entries), "n_words": len(dic.words),
            "n_sense_entries": int(len(dic.sense_rows)), "other_words_kept": len(others),
            "other_words_dropped": {w: wp[w]["pieces"] for w in W.OTHER_WORDS if w not in lex},
            "candidates_not_single": {c: [w for w in v if w not in lex] for c, v in W.CONCEPT_CANDIDATES.items()},
            "tau": {"grid": list(TAU_GRID), "floor": TAU_FLOOR, "chosen": tau, "rows": rows},
            "neighbours": {"sense_entries": {dic.entries[i].eid: nb[dic.entries[i].eid] for i in dic.sense_rows},
                           "closest_pairs": sorted(([k, v["nearest"], v["deg"]] for k, v in nb.items()),
                                                   key=lambda r: r[2])[:25],
                           "median_deg": round(float(np.median([v["deg"] for v in nb.values()])), 3)},
            "identical_entries": anchored,
            "alpha": {c: {"anchor": a, "present": spread(lex, a, present[c]),
                          "candidates": spread(lex, a, W.CONCEPT_CANDIDATES[c])}
                      for c, a in sorted(C.CONCEPT_ANCHOR.items())},
            "splitting": split_report(tok, corpus_texts())}


def tiny_vocab(seed=0, dim=64):
    """Every word one piece except a few split by hand, plus random rows (tests only)."""
    import os
    import tempfile
    from transformers import BertTokenizerFast
    ws = set(all_words())
    for t, _ in corpus_texts():
        ws.update(split_words(t))
    ws -= {"trail"}
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "tra", "##il"] + sorted(ws - {"tra"})
    tok = BertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)}, do_lower_case=True)
    if len(tok) != len(vocab):
        path = os.path.join(tempfile.mkdtemp(prefix="dictcheck_"), "vocab.txt")
        with open(path, "w") as f:
            f.write("\n".join(vocab) + "\n")
        tok = BertTokenizerFast(vocab_file=path, do_lower_case=True)
    if len(tok) != len(vocab):
        raise RuntimeError("tiny tokenizer did not load its vocabulary")
    return tok, np.random.default_rng(seed).standard_normal((len(vocab), dim))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model")
    ap.add_argument("--revision")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.tiny:
        tok, E = tiny_vocab()
        meta = {"model": "tiny-random", "revision": None, "evidence": False}
    else:
        if {"model": a.model, "revision": a.revision} != PINNED:
            ap.error(f"only the pinned model is accepted: {PINNED}")
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
        model = AutoModel.from_pretrained(a.model, revision=a.revision)
        E = model.get_input_embeddings().weight.detach().float().cpu().numpy()
        meta = {**PINNED, "resolved_commit": getattr(model.config, "_commit_hash", None),
                "vocab_sha256": sha(sorted(tok.get_vocab().items())), "evidence": True}
    meta["embedding_shape"] = list(E.shape)
    meta["embedding_sha256"] = sha(np.asarray(E))
    out = run(tok, E, meta)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"{out['n_entries']} entries, {out['n_words']} words; other words dropped: "
          f"{sorted(out['other_words_dropped'])}")
    print(f"tau: {out['tau']['chosen']}; " + "; ".join(
        f"{r['tau']}: min {r['min']}, {r['n_below']} below" for r in out["tau"]["rows"]))
    for c, r in out["alpha"].items():
        for k in ("present", "candidates"):
            print(f"alpha {c} {k}: {r[k].get('min')} to {r[k].get('max')} deg, n {r[k]['n']}, "
                  f"gap {r[k].get('shared_angle_gap_at_lambda_1_deg')} deg")
    s = out["splitting"]
    print(f"split context words: {s['split_words']} of {s['context_words']}; "
          f"sentences with one: {s['sentences_with_a_split_word']} of {s['sentences']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
