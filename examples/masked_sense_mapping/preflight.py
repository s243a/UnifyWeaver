# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Tokenizer, anchor and key-angle preflight for the fresh corpus (corpus_v2).

dot's order: run this before any fitting, record it, and never use these
geometry numbers to rewrite the corpus. It checks that every inventory word,
every concept anchor and the secondary anchor control is one WordPiece in the
pinned vocabulary, then reports from the frozen input embedding rows E:

  * alpha: the angle between each sense's word and its concept anchor,
  * the plane status (ok, near_parallel, antipodal, no_anchor ...),
  * phi: the angle between each word's two halfway keys, and the pairwise
    confidence ceiling 2 sin(phi/2)/tau at the head's default tau.

No sentence is encoded, no model state beyond the embedding matrix is read.

Usage (needs torch + transformers for the tokenizer and E):
    # CPU smoke run on a tiny random-weight vocabulary (no download; not evidence):
    python3 examples/masked_sense_mapping/preflight.py --tiny --out /tmp/preflight.json
    # Pinned run on John's PC (CPU only):
    python3 examples/masked_sense_mapping/preflight.py \\
        --model bert-base-uncased --revision 86b5e0934494bd15c9632b12f734a8a67f723594 \\
        --out examples/masked_sense_mapping/results/preflight_v2.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import corpus_v2 as C  # noqa: E402
import geometry as G  # noqa: E402

FORMAT = "masked_sense_preflight/1"
DEFAULT_TAU = 0.1  # head.SenseHead's default


def words_to_check():
    """Inventory words, concept anchors and the secondary anchor control."""
    out = set(C.INVENTORY) | set(C.CONCEPT_ANCHOR.values()) | set(C.SECONDARY_ANCHOR_CONTROLS.values())
    return sorted(out - set(C.TOKENIZER_EXCLUDED))


def excluded_to_record():
    """Words and anchors withdrawn on the tokenizer rule; checked and recorded only."""
    return sorted(set(C.TOKENIZER_EXCLUDED) | {a for a, _ in C.RETIRED_ANCHORS.values()})


def wordpieces(tok, words):
    """-> {word: {"pieces": [...], "single": bool, "id": int | None}}."""
    out = {}
    for w in words:
        pieces = tok.tokenize(w)
        single = len(pieces) == 1 and tok.convert_tokens_to_ids(pieces[0]) != tok.unk_token_id
        out[w] = {"pieces": pieces, "single": single,
                  "id": int(tok.convert_tokens_to_ids(pieces[0])) if single else None}
    return out


def geometry_report(lex, tau=DEFAULT_TAU):
    """lex: word -> embedding row (inventory words and anchors). NumPy only."""
    senses = {}
    halfway = {}
    for word, rows in C.INVENTORY.items():
        if word in C.TOKENIZER_EXCLUDED:
            continue
        for sense, concept in rows:
            anchor = C.CONCEPT_ANCHOR.get(concept)
            if word not in lex or (anchor is not None and anchor not in lex):
                senses[f"{word}/{sense}"] = {"concept": concept, "anchor": anchor, "status": "missing_row"}
                continue
            pl = G.plane(lex[word], None if anchor is None else lex[anchor], same_word=(anchor == word))
            t, reason = G.target(pl, "halfway")
            halfway[(word, sense)] = t
            row = {"concept": concept, "anchor": anchor, "status": pl.status, "halfway_reason": reason}
            if anchor is not None:
                row["alpha_deg"] = round(math.degrees(G.angle(lex[word], lex[anchor])), 3)
            senses[f"{word}/{sense}"] = row
    words = {}
    for word, rows in C.INVENTORY.items():
        if word in C.TOKENIZER_EXCLUDED:
            continue
        ks = [halfway.get((word, s)) for s, _ in rows]
        if any(k is None for k in ks) or len(ks) != 2:
            words[word] = {"status": "incomplete"}
            continue
        phi = G.angle(ks[0], ks[1])
        words[word] = {"senses": [s for s, _ in rows], "phi_deg": round(math.degrees(phi), 3),
                       "pair_ceiling_logit_gap": round(2 * math.sin(phi / 2) / tau, 4),
                       "role": C.role_of(word), "collision": bool(phi < 1e-9)}
    concepts = {}
    for c, a in sorted(C.CONCEPT_ANCHOR.items()):
        al = [v["alpha_deg"] for v in senses.values() if v.get("concept") == c and "alpha_deg" in v]
        concepts[c] = {"anchor": a, "n_senses": len(al),
                       "mean_alpha_deg": round(float(np.mean(al)), 3) if al else None,
                       "prereg_theta_init_deg": round(float(np.mean(al)) / 2, 3) if al else None}
    return {"tau": tau, "senses": senses, "words": words, "concepts": concepts}


def tiny_vocab(seed=0, dim=32):
    """A tokenizer over exactly the words to check, plus random rows (CI only)."""
    import os
    import tempfile
    from transformers import BertTokenizerFast
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words_to_check()  # excluded words stay unknown
    # Same two-step build as observed_sense.tiny_bert: transformers 5 takes the
    # vocab dict, 4.x wants a vocab file.
    tok = BertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)}, do_lower_case=True)
    if len(tok) != len(vocab) or tok.tokenize(vocab[-1]) != [vocab[-1]]:
        path = os.path.join(tempfile.mkdtemp(prefix="preflight_"), "vocab.txt")
        with open(path, "w") as f:
            f.write("\n".join(vocab) + "\n")
        tok = BertTokenizerFast(vocab_file=path, do_lower_case=True)
    if any(tok.tokenize(w) != [w] for w in vocab[5:]):
        raise RuntimeError("tiny tokenizer did not take its vocabulary")
    E = np.random.default_rng(seed).standard_normal((len(vocab), dim))
    return tok, E


def inventory_sha():
    """Hash of everything the preflight's result depends on in corpus_v2."""
    return hashlib.sha256(json.dumps(
        [sorted(C.INVENTORY.items()), sorted(C.CONCEPT_ANCHOR.items()),
         sorted(C.SECONDARY_ANCHOR_CONTROLS.items()), sorted(C.RETIRED_ANCHORS.items()),
         sorted(C.TOKENIZER_EXCLUDED.items())]).encode()).hexdigest()


def run(tok, E, meta):
    wp = wordpieces(tok, words_to_check())
    excluded = wordpieces(tok, excluded_to_record())
    lex = {w: np.asarray(E[v["id"]], dtype=np.float64) for w, v in wp.items() if v["single"]}
    rep = geometry_report(lex)
    multi = sorted(w for w, v in wp.items() if not v["single"])
    return {"format": FORMAT, **meta, "wordpieces": wp, "multi_piece_or_unknown": multi,
            "excluded_wordpieces": excluded,
            "collisions": sorted(w for w, v in rep["words"].items() if v.get("collision")),
            "all_single": not multi, **rep,
            "inventory_sha256": inventory_sha()}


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
        if not (a.model and a.revision):
            ap.error("--model and --revision are required unless --tiny")
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
        model = AutoModel.from_pretrained(a.model, revision=a.revision)
        E = model.get_input_embeddings().weight.detach().cpu().numpy()
        meta = {"model": a.model, "revision": a.revision, "evidence": True}
    meta["embedding_shape"] = list(E.shape)
    out = run(tok, E, meta)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print(f"all single WordPiece: {out['all_single']}; multi/unknown: {out['multi_piece_or_unknown']}")
    print(f"excluded (recorded only): { {w: v['pieces'] for w, v in out['excluded_wordpieces'].items()} }")
    print(f"collisions (identical keys): {out['collisions']}")
    for w, v in sorted(out["words"].items()):
        print(f"  {w:8s} phi {v.get('phi_deg')} ceiling {v.get('pair_ceiling_logit_gap')}")
    return 0 if out["all_single"] else 2


if __name__ == "__main__":
    sys.exit(main())
